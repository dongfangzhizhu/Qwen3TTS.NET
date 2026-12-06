/* 24 kHz log-mel 谱（speaker encoder 输入）。
 *
 * 严格对齐上游 modeling_qwen3_tts.mel_spectrogram 的默认调用：
 *   n_fft = 1024, win = 1024（torch.hann_window 周期窗）, hop = 256,
 *   n_mels = 128, sr = 24000, fmin = 0, fmax = 12000,
 *   center = False，但先做 (n_fft - hop) / 2 = 384 的 reflect 填充,
 *   幅度 = sqrt(re^2 + im^2 + 1e-9),
 *   mel 基 = librosa.filters.mel(htk=False, norm='slaney'),
 *   压缩 = log(clamp(x, min=1e-5))。
 *
 * 全部在 host 侧完成：780 帧 × 1024 点 FFT 在 CPU 上约数毫秒，
 * 没必要为它引入 cuFFT 依赖。
 */
#include "qtts_speaker.h"

#define _USE_MATH_DEFINES   /* MSVC 下 M_PI 需要显式开启 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MEL_N_FFT 1024
#define MEL_HOP 256
#define MEL_N_MELS 128
#define MEL_SR 24000
#define MEL_FMIN 0.0
#define MEL_FMAX 12000.0
#define MEL_PAD ((MEL_N_FFT - MEL_HOP) / 2)   /* 384 */
#define MEL_BINS (MEL_N_FFT / 2 + 1)          /* 513 */

/* ------------------------------------------------------------ mel 刻度 */
/* librosa 的 Slaney 刻度（htk=False） */
static double hz_to_mel(double f)
{
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (f >= min_log_hz) {
        return min_log_mel + log(f / min_log_hz) / logstep;
    }
    return f / f_sp;
}

static double mel_to_hz(double m)
{
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (m >= min_log_mel) {
        return min_log_hz * exp(logstep * (m - min_log_mel));
    }
    return f_sp * m;
}

/* ------------------------------------------------------------ 预计算表 */
typedef struct {
    float* hann;        /* [MEL_N_FFT] */
    float* basis;       /* [MEL_N_MELS, MEL_BINS] 行主序 */
    int* bitrev;        /* [MEL_N_FFT] */
    double* cos_tab;    /* [MEL_N_FFT/2] 旋转因子 cos */
    double* sin_tab;
} mel_tables_t;

static mel_tables_t g_tables;
static int g_tables_ready = 0;

static void build_bitrev(int* bitrev, int n)
{
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b) {
            if (i & (1 << b)) r |= 1 << (bits - 1 - b);
        }
        bitrev[i] = r;
    }
}

static int mel_tables_init(void)
{
    if (g_tables_ready) return 0;

    g_tables.hann = (float*)malloc(sizeof(float) * MEL_N_FFT);
    g_tables.basis = (float*)malloc(sizeof(float) * MEL_N_MELS * MEL_BINS);
    g_tables.bitrev = (int*)malloc(sizeof(int) * MEL_N_FFT);
    g_tables.cos_tab = (double*)malloc(sizeof(double) * (MEL_N_FFT / 2));
    g_tables.sin_tab = (double*)malloc(sizeof(double) * (MEL_N_FFT / 2));
    if (!g_tables.hann || !g_tables.basis || !g_tables.bitrev ||
        !g_tables.cos_tab || !g_tables.sin_tab) {
        return -1;
    }

    /* torch.hann_window(N, periodic=True)：w[i] = 0.5 - 0.5*cos(2πi/N) */
    for (int i = 0; i < MEL_N_FFT; ++i) {
        g_tables.hann[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)MEL_N_FFT));
    }
    for (int k = 0; k < MEL_N_FFT / 2; ++k) {
        double ang = -2.0 * M_PI * (double)k / (double)MEL_N_FFT;
        g_tables.cos_tab[k] = cos(ang);
        g_tables.sin_tab[k] = sin(ang);
    }
    build_bitrev(g_tables.bitrev, MEL_N_FFT);

    /* librosa.filters.mel(n_mels=128, n_fft=1024, sr=24000, fmin=0, fmax=12000,
     *                     htk=False, norm='slaney') */
    double mel_f[MEL_N_MELS + 2];
    {
        double lo = hz_to_mel(MEL_FMIN);
        double hi = hz_to_mel(MEL_FMAX);
        for (int i = 0; i < MEL_N_MELS + 2; ++i) {
            double t = (double)i / (double)(MEL_N_MELS + 1);
            mel_f[i] = mel_to_hz(lo + (hi - lo) * t);
        }
    }
    double fdiff[MEL_N_MELS + 1];
    for (int i = 0; i < MEL_N_MELS + 1; ++i) fdiff[i] = mel_f[i + 1] - mel_f[i];

    for (int m = 0; m < MEL_N_MELS; ++m) {
        double enorm = 2.0 / (mel_f[m + 2] - mel_f[m]);   /* norm='slaney' */
        for (int k = 0; k < MEL_BINS; ++k) {
            double freq = (double)k * (double)MEL_SR / (double)MEL_N_FFT;  /* rfftfreq */
            double lower = (freq - mel_f[m]) / fdiff[m];
            double upper = (mel_f[m + 2] - freq) / fdiff[m + 1];
            double w = lower < upper ? lower : upper;
            if (w < 0.0) w = 0.0;
            g_tables.basis[(size_t)m * MEL_BINS + k] = (float)(w * enorm);
        }
    }

    g_tables_ready = 1;
    return 0;
}

/* --------------------------------------------------------------- FFT */
static void fft_radix2(const float* in, double* re, double* im)
{
    const int n = MEL_N_FFT;
    const double* cos_tab = g_tables.cos_tab;
    const double* sin_tab = g_tables.sin_tab;

    for (int i = 0; i < n; ++i) {
        int j = g_tables.bitrev[i];
        re[j] = (double)in[i];
        im[j] = 0.0;
    }

    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; ++k) {
                double wr = cos_tab[k * step];
                double wi = sin_tab[k * step];
                int a = i + k;
                int b = a + half;
                double xr = re[b] * wr - im[b] * wi;
                double xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }
}

/* ------------------------------------------------------------- 主入口 */
qtts_status_t qtts_mel_compute(const float* samples, int n_samples, int sample_rate,
                               float** out_mel, int* out_n_mels, int* out_n_frames)
{
    if (!samples || n_samples <= 0 || !out_mel || !out_n_mels || !out_n_frames) {
        return QTTS_E_INVALID_ARG;
    }
    if (sample_rate != MEL_SR) return QTTS_E_INVALID_ARG;   /* 上游只支持 24 kHz */
    if (mel_tables_init() != 0) return QTTS_E_OOM;

    const int n_pad = n_samples + 2 * MEL_PAD;
    if (n_pad < MEL_N_FFT) return QTTS_E_INVALID_ARG;
    const int n_frames = 1 + (n_pad - MEL_N_FFT) / MEL_HOP;

    float* mel = (float*)malloc(sizeof(float) * (size_t)MEL_N_MELS * n_frames);
    float* padded = (float*)malloc(sizeof(float) * (size_t)n_pad);
    double* re = (double*)malloc(sizeof(double) * MEL_N_FFT);
    double* im = (double*)malloc(sizeof(double) * MEL_N_FFT);
    float* frame = (float*)malloc(sizeof(float) * MEL_N_FFT);
    if (!mel || !padded || !re || !im || !frame) {
        free(mel); free(padded); free(re); free(im); free(frame);
        return QTTS_E_OOM;
    }

    /* reflect 填充：j < 0 → -j；j >= n → 2n-2-j（单次反射足够，pad < n） */
    for (int i = 0; i < n_pad; ++i) {
        int j = i - MEL_PAD;
        if (j < 0) j = -j;
        if (j >= n_samples) j = 2 * n_samples - 2 - j;
        padded[i] = samples[j];
    }

    double mag[MEL_BINS];
    for (int t = 0; t < n_frames; ++t) {
        const float* src = padded + (size_t)t * MEL_HOP;
        for (int i = 0; i < MEL_N_FFT; ++i) frame[i] = src[i] * g_tables.hann[i];
        fft_radix2(frame, re, im);
        for (int k = 0; k < MEL_BINS; ++k) {
            mag[k] = sqrt(re[k] * re[k] + im[k] * im[k] + 1e-9);
        }
        for (int m = 0; m < MEL_N_MELS; ++m) {
            const float* row = g_tables.basis + (size_t)m * MEL_BINS;
            double acc = 0.0;
            for (int k = 0; k < MEL_BINS; ++k) acc += (double)row[k] * mag[k];
            /* dynamic_range_compression: log(clamp(x, min=1e-5) * 1) */
            if (acc < 1e-5) acc = 1e-5;
            mel[(size_t)m * n_frames + t] = (float)log(acc);
        }
    }

    free(padded);
    free(re);
    free(im);
    free(frame);

    *out_mel = mel;
    *out_n_mels = MEL_N_MELS;
    *out_n_frames = n_frames;
    return QTTS_OK;
}

void qtts_mel_free(float* mel)
{
    free(mel);
}
