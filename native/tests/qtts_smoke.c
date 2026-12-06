/* C ABI 冒烟测试：不经过 .NET，直接验证动态库本身。
 *
 * 覆盖：
 *   1. qtts_version / qtts_create / qtts_doctor 基本通路
 *   2. custom_voice：预置音色合成
 *   3. voice_design：指令式音色设计
 *   4. clone：参考音频音色复制（需要一份 24 kHz 或任意采样率的 WAV）
 *   5. 错误路径：空 text / 不存在的模型目录，必须返回非 0 而不是崩溃
 *
 * 用法：
 *   qtts_smoke <model_root> <out_dir> [ref_wav]
 * 退出码 0 表示全部通过。
 */
#include "qtts_native.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#  include <windows.h>
static double now_s(void)
{
    static LARGE_INTEGER f;
    static int init = 0;
    LARGE_INTEGER c;
    if (!init) { QueryPerformanceFrequency(&f); init = 1; }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#  include <sys/stat.h>
static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

static int failures = 0;

static void check(int cond, const char* what)
{
    printf("  [%s] %s\n", cond ? " OK " : "FAIL", what);
    if (!cond) ++failures;
}

static long file_size(const char* path)
{
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

/* 读 WAV 的采样率与时长（仅支持 16-bit PCM，够校验用）。 */
static int wav_info(const char* path, int* sr, double* dur)
{
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    unsigned char h[44];
    if (fread(h, 1, 44, f) != 44) { fclose(f); return 0; }
    if (memcmp(h, "RIFF", 4) != 0 || memcmp(h + 8, "WAVE", 4) != 0) { fclose(f); return 0; }
    int channels = h[22] | (h[23] << 8);
    *sr = h[24] | (h[25] << 8) | (h[26] << 16) | (h[27] << 24);
    int bits = h[34] | (h[35] << 8);
    fseek(f, 0, SEEK_END);
    long total = ftell(f);
    fclose(f);
    if (*sr <= 0 || channels <= 0 || bits <= 0) return 0;
    *dur = (double)(total - 44) / (*sr * channels * (bits / 8));
    return 1;
}

static int synth(QttsHandle* h, const char* req, const char* out, const char* tag)
{
    double t0 = now_s();
    int rc = qtts_synthesize(h, req, out);
    double dt = now_s() - t0;
    if (rc != 0) {
        const char* e = qtts_last_error();
        printf("  [FAIL] %s: rc=%d err=%s\n", tag, rc, e ? e : "(null)");
        qtts_free_string(e);
        ++failures;
        return 0;
    }
    int sr = 0;
    double dur = 0.0;
    if (!wav_info(out, &sr, &dur)) {
        printf("  [FAIL] %s: 输出 WAV 不可解析\n", tag);
        ++failures;
        return 0;
    }
    printf("  [ OK ] %-12s wall=%.3fs dur=%.2fs sr=%d RTF=%.3f size=%ld\n",
           tag, dt, dur, sr, dur > 0 ? dt / dur : 0.0, file_size(out));
    check(sr == 24000, "采样率 24 kHz");
    check(dur > 0.3, "时长 > 0.3s");
    return 1;
}

/* JSON 字符串里反斜杠是转义符。Windows 路径（D:\AI\...）直接拼进去会变成
 * 非法转义 \A \c，qtts_create 只会回一句 "invalid config JSON"。这里转义。
 * 同一个坑也适用于 ref_audio。 */
static void json_escape(const char* in, char* out, size_t cap)
{
    size_t o = 0;
    for (size_t i = 0; in[i] != '\0' && o + 2 < cap; ++i) {
        char c = in[i];
        if (c == '\\' || c == '"') { out[o++] = '\\'; }
        out[o++] = c;
    }
    out[o] = '\0';
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "用法: %s <model_root> <out_dir> [ref_wav]\n", argv[0]);
        return 2;
    }
    const char* model_root = argv[1];
    const char* out_dir = argv[2];
    const char* ref_wav = argc > 3 ? argv[3] : NULL;

    char model_root_esc[1024];
    char ref_esc[1024];
    json_escape(model_root, model_root_esc, sizeof(model_root_esc));
    json_escape(ref_wav ? ref_wav : "", ref_esc, sizeof(ref_esc));

    printf("=== qtts_smoke ===\n");
    const char* ver = qtts_version();
    printf("version: %s\n", ver ? ver : "(null)");
    check(ver && ver[0] == '{', "qtts_version 返回 JSON");
    qtts_free_string(ver);

    /* ---- 错误路径：空 text ---- */
    {
        char cfg[1024];
        snprintf(cfg, sizeof(cfg), "{\"model_root\":\"%s\",\"model_key\":\"custom_voice\"}", model_root_esc);
        double t0 = now_s();
        QttsHandle* h = qtts_create(cfg);
        printf("create: %.2fs\n", now_s() - t0);
        if (!h) {
            const char* e = qtts_last_error();
            printf("  [FAIL] qtts_create: %s\n", e ? e : "(null)");
            qtts_free_string(e);
            return 1;
        }
        check(1, "qtts_create(custom_voice)");

        const char* doc = qtts_doctor(h);
        printf("doctor: %.400s\n", doc ? doc : "(null)");
        check(doc && doc[0] == '{', "qtts_doctor 返回 JSON");
        qtts_free_string(doc);

        char path[1024];
        snprintf(path, sizeof(path), "%s/smoke_bad.wav", out_dir);
        int rc = qtts_synthesize(h, "{\"text\":\"\"}", path);
        check(rc != 0, "空 text 返回非 0 而不是崩溃");
        const char* e = qtts_last_error();
        printf("  空 text 的 error: %s\n", e ? e : "(null)");
        qtts_free_string(e);

        /* ---- custom_voice 预置音色 ---- */
        {
            char req[1024];
            snprintf(req, sizeof(req),
                     "{\"text\":\"这是原生推理引擎的冒烟测试，用来确认整条链路可用。\","
                     "\"language\":\"Chinese\",\"speaker\":\"serena\",\"temperature\":0.0,"
                     "\"max_new_tokens\":600}");
            snprintf(path, sizeof(path), "%s/smoke_custom.wav", out_dir);
            synth(h, req, path, "custom_voice");
        }
        /* ---- custom_voice + instruct ---- */
        {
            char req[1024];
            snprintf(req, sizeof(req),
                     "{\"text\":\"这句话用略快一点的语速念出来。\",\"language\":\"Chinese\","
                     "\"speaker\":\"serena\",\"instruct\":\"语速稍快，语气平静\","
                     "\"temperature\":0.0,\"max_new_tokens\":600}");
            snprintf(path, sizeof(path), "%s/smoke_instruct.wav", out_dir);
            synth(h, req, path, "custom+instr");
        }
        qtts_destroy(h);
    }

    /* ---- voice_design ---- */
    {
        char cfg[1024];
        snprintf(cfg, sizeof(cfg), "{\"model_root\":\"%s\",\"model_key\":\"voice_design\"}", model_root_esc);
        QttsHandle* h = qtts_create(cfg);
        if (!h) {
            const char* e = qtts_last_error();
            printf("  [SKIP] voice_design 不可用: %s\n", e ? e : "(null)");
            qtts_free_string(e);
        } else {
            char path[1024];
            char req[1024];
            snprintf(req, sizeof(req),
                     "{\"text\":\"音色设计的冒烟测试。\",\"language\":\"Chinese\","
                     "\"instruct\":\"一位年轻女性，声音清亮，语速适中\","
                     "\"temperature\":0.0,\"max_new_tokens\":600}");
            snprintf(path, sizeof(path), "%s/smoke_design.wav", out_dir);
            synth(h, req, path, "voice_design");
            qtts_destroy(h);
        }
    }

    /* ---- clone（需要参考音频） ---- */
    if (ref_wav) {
        char cfg[1024];
        snprintf(cfg, sizeof(cfg), "{\"model_root\":\"%s\",\"model_key\":\"base\"}", model_root_esc);
        QttsHandle* h = qtts_create(cfg);
        if (!h) {
            const char* e = qtts_last_error();
            printf("  [SKIP] base 不可用: %s\n", e ? e : "(null)");
            qtts_free_string(e);
        } else {
            char path[1024];
            char req[2048];
            snprintf(req, sizeof(req),
                     "{\"text\":\"这是音色复制的冒烟测试。\",\"language\":\"Chinese\","
                     "\"ref_audio\":\"%s\",\"temperature\":0.0,\"max_new_tokens\":600}",
                     ref_esc);
            snprintf(path, sizeof(path), "%s/smoke_clone.wav", out_dir);
            synth(h, req, path, "clone");
            qtts_destroy(h);
        }
    } else {
        printf("  [SKIP] 未提供参考音频，跳过 clone\n");
    }

    /* ---- 错误路径：模型目录不存在 ---- */
    {
        QttsHandle* h = qtts_create("{\"model_root\":\"/nonexistent/path\",\"model_key\":\"custom_voice\"}");
        check(h == NULL, "不存在的模型目录返回 NULL");
        if (h) qtts_destroy(h);
    }

    printf("=== %s（失败 %d 项）===\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
