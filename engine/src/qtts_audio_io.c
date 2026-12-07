/* WAV 读取与采样率转换（voice clone 的参考音频入口）。
 *
 * 参考音频来源不可控：可能是 16 kHz 录音、44.1 kHz 音乐、单声道或立体声，
 * 位深可能是 PCM16 / PCM24 / PCM32 / IEEE float32。speaker encoder 只接受
 * 24 kHz mono float32，因此这里负责解码 + 下混 + 重采样。
 *
 * 重采样是 16 抽头 Blackman 窗 sinc 插值，权重按点归一化（直流增益恒为 1），
 * 因此边界外插自动衰减、不会引入增益漂移。24 kHz 输入直接透传，不经过滤波器。
 */
#include "qtts.h"
#include "qtts_path.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------ 小端读取 */
static uint32_t rd_u32(const unsigned char* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t rd_u16(const unsigned char* p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

/* BMP 不是 WAV；这里只按 chunk 顺序扫，遇到未知 chunk 直接跳过，
 * 这样 LIST / fact / bext 之类都能安全略过。 */
qtts_status_t qtts_wav_read(const char* path, qtts_audio_t* out)
{
    if (!path || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    FILE* f = qtts_path_fopen(path, "rb");
    if (!f) return QTTS_E_IO;

    unsigned char hdr[12];
    if (fread(hdr, 1, 12, f) != 12) { fclose(f); return QTTS_E_PARSE; }
    if (memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fclose(f);
        return QTTS_E_PARSE;
    }

    int format = 0;          /* 1 = PCM, 3 = IEEE float */
    int channels = 0;
    int bits = 0;
    uint32_t sample_rate = 0;
    long data_off = -1;
    uint32_t data_bytes = 0;

    for (;;) {
        unsigned char ch[8];
        if (fread(ch, 1, 8, f) != 8) break;
        uint32_t size = rd_u32(ch + 4);
        long next = ftell(f) + (long)size + (long)(size & 1);   /* chunk 按偶数字节对齐 */

        if (memcmp(ch, "fmt ", 4) == 0) {
            unsigned char fmt[40];
            uint32_t want = size < sizeof(fmt) ? size : (uint32_t)sizeof(fmt);
            if (fread(fmt, 1, want, f) != want) { fclose(f); return QTTS_E_PARSE; }
            format = (int)rd_u16(fmt);
            channels = (int)rd_u16(fmt + 2);
            sample_rate = rd_u32(fmt + 4);
            bits = (int)rd_u16(fmt + 14);
            if (format == 0xFFFE && want >= 26) {
                /* WAVE_FORMAT_EXTENSIBLE：真正的格式在 SubFormat GUID 前两字节 */
                format = (int)rd_u16(fmt + 24);
            }
        } else if (memcmp(ch, "data", 4) == 0) {
            data_off = ftell(f);
            data_bytes = size;
            if (fseek(f, next, SEEK_SET) != 0) { fclose(f); return QTTS_E_PARSE; }
            break;
        }
        if (fseek(f, next, SEEK_SET) != 0) break;
    }

    if (data_off < 0 || channels <= 0 || sample_rate == 0 || bits <= 0) {
        fclose(f);
        return QTTS_E_PARSE;
    }
    if (fseek(f, data_off, SEEK_SET) != 0) { fclose(f); return QTTS_E_PARSE; }

    const int bytes_per_sample = bits / 8;
    const size_t frame_bytes = (size_t)bytes_per_sample * (size_t)channels;
    if (frame_bytes == 0) { fclose(f); return QTTS_E_PARSE; }
    size_t frames = data_bytes / frame_bytes;
    if (frames == 0) { fclose(f); return QTTS_E_PARSE; }

    unsigned char* raw = (unsigned char*)malloc(frame_bytes * frames);
    if (!raw) { fclose(f); return QTTS_E_OOM; }
    size_t got = fread(raw, frame_bytes, frames, f);
    fclose(f);
    if (got == 0) { free(raw); return QTTS_E_IO; }
    frames = got;

    float* mono = (float*)malloc(sizeof(float) * frames);
    if (!mono) { free(raw); return QTTS_E_OOM; }

    for (size_t i = 0; i < frames; ++i) {
        const unsigned char* p = raw + i * frame_bytes;
        double acc = 0.0;
        for (int c = 0; c < channels; ++c, p += bytes_per_sample) {
            double v = 0.0;
            if (format == 3) {
                if (bits == 32) {
                    uint32_t u = rd_u32(p);
                    float fv;
                    memcpy(&fv, &u, sizeof(fv));
                    v = (double)fv;
                } else if (bits == 64) {
                    uint64_t u = (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
                    double dv;
                    memcpy(&dv, &u, sizeof(dv));
                    v = dv;
                } else {
                    free(mono); free(raw); return QTTS_E_UNSUPPORTED;
                }
            } else if (format == 1) {
                if (bits == 16) {
                    v = (double)(int16_t)rd_u16(p) / 32768.0;
                } else if (bits == 24) {
                    int32_t s = (int32_t)((uint32_t)p[0] << 8 | (uint32_t)p[1] << 16 |
                                          (uint32_t)p[2] << 24) >> 8;
                    v = (double)s / 8388608.0;
                } else if (bits == 32) {
                    v = (double)(int32_t)rd_u32(p) / 2147483648.0;
                } else if (bits == 8) {
                    v = ((double)p[0] - 128.0) / 128.0;
                } else {
                    free(mono); free(raw); return QTTS_E_UNSUPPORTED;
                }
            } else {
                free(mono); free(raw); return QTTS_E_UNSUPPORTED;
            }
            acc += v;
        }
        mono[i] = (float)(acc / channels);
    }
    free(raw);

    out->samples = mono;
    out->count = frames;
    out->sample_rate = (int)sample_rate;
    return QTTS_OK;
}

/* ------------------------------------------------------------ 重采样 */
static double sinc_norm(double x)
{
    if (x == 0.0) return 1.0;
    double a = M_PI * x;
    return sin(a) / a;
}

static double blackman(double u)   /* |u| <= 1 */
{
    if (u <= -1.0 || u >= 1.0) return 0.0;
    return 0.42 + 0.5 * cos(M_PI * u) + 0.08 * cos(2.0 * M_PI * u);
}

#define QTTS_SINC_HALF 8    /* 单侧抽头数，总 17 点 */

qtts_status_t qtts_resample_mono(const float* in, size_t n_in, int sr_in,
                                 int sr_out, float** out, size_t* n_out)
{
    if (!in || n_in == 0 || sr_in <= 0 || sr_out <= 0 || !out || !n_out) {
        return QTTS_E_INVALID_ARG;
    }
    *out = NULL;
    *n_out = 0;

    if (sr_in == sr_out) {
        float* cp = (float*)malloc(sizeof(float) * n_in);
        if (!cp) return QTTS_E_OOM;
        memcpy(cp, in, sizeof(float) * n_in);
        *out = cp;
        *n_out = n_in;
        return QTTS_OK;
    }

    const double ratio = (double)sr_out / (double)sr_in;
    /* 输出长度按总时长取整；至少 1 个样本 */
    size_t n = (size_t)((double)n_in * ratio);
    if (n == 0) n = 1;

    float* dst = (float*)malloc(sizeof(float) * n);
    if (!dst) return QTTS_E_OOM;

    /* 降采样时截止放在目标 Nyquist，升采样时保持在输入 Nyquist */
    const double fc = ratio < 1.0 ? ratio : 1.0;

    for (size_t j = 0; j < n; ++j) {
        /* 中心对齐映射：样本中心 (j+0.5) 对应输入时间 (j+0.5)/ratio */
        double x = ((double)j + 0.5) / ratio - 0.5;
        long i0 = (long)floor(x);
        double acc = 0.0, wsum = 0.0;
        for (int k = -QTTS_SINC_HALF + 1; k <= QTTS_SINC_HALF; ++k) {
            long idx = i0 + k;
            if (idx < 0) idx = 0;
            if (idx >= (long)n_in) idx = (long)n_in - 1;
            double d = x - (double)idx;                 /* 以输入样本为单位 */
            double w = sinc_norm(fc * d) * blackman(d / (double)QTTS_SINC_HALF);
            acc += (double)in[idx] * w;
            wsum += w;
        }
        dst[j] = (float)(wsum != 0.0 ? acc / wsum : 0.0);
    }

    *out = dst;
    *n_out = n;
    return QTTS_OK;
}
