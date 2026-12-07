/* C ABI 功能测试：subtalker_* 采样参数必须独立于 talker 生效。
 *
 * 验证方法：talker 固定为 greedy（temperature=0），用 QTTS_DUMP_CODES 导出 codec
 * 码流。以「不设 subtalker 参数」的 greedy 码流为基线：
 *   1. dosample=false 覆盖 temperature=0.9 → 仍为 greedy，码流与基线相同
 *   2. dosample=true + temperature=0.9     → 采样生效，码流与基线不同
 *   3. dosample=true + top_k=1             → 退化为 argmax，码流与基线相同
 * predictor 的设备端采样使用显存计数器，与 request seed 无关，另有一项验证。
 *
 * 用法：qtts_subtalker_test <model_root> <out_dir>
 * 退出码 0 表示全部通过。
 */
#include "qtts_native.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
/* UCRT 会缓存环境变量；SetEnvironmentVariable 只改进程环境块，DLL 内的
 * getenv 看不到。必须用 CRT 自己的 _putenv_s 同步缓存。 */
static void set_dump_path(const char* path)
{
    _putenv_s("QTTS_DUMP_CODES", path);
}
#else
static void set_dump_path(const char* path)
{
    setenv("QTTS_DUMP_CODES", path, 1);
}
#endif

static int failures = 0;

static void check(int cond, const char* what)
{
    printf("  [%s] %s\n", cond ? " OK " : "FAIL", what);
    if (!cond) ++failures;
}

static void json_escape(const char* in, char* out, size_t cap)
{
    size_t o = 0;
    for (size_t i = 0; in[i] != '\0' && o + 2 < cap; ++i) {
        char c = in[i];
        if (c == '\\' || c == '"') out[o++] = '\\';
        out[o++] = c;
    }
    out[o] = '\0';
}

/* 读取 dump 文件：[frames, groups, frames*groups 个 int] */
static int read_codes(const char* path, int** out, int* out_frames, int* out_groups)
{
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    int header[2];
    if (fread(header, sizeof(int), 2, f) != 2) { fclose(f); return 0; }
    int frames = header[0], groups = header[1];
    if (frames <= 0 || groups <= 0 || frames > 8192 || groups > 64) { fclose(f); return 0; }
    int* codes = (int*)malloc((size_t)frames * groups * sizeof(int));
    if (!codes || fread(codes, sizeof(int), (size_t)frames * groups, f) != (size_t)(frames * groups)) {
        free(codes);
        fclose(f);
        return 0;
    }
    fclose(f);
    *out = codes;
    *out_frames = frames;
    *out_groups = groups;
    return 1;
}

static int run_one(QttsHandle* h, const char* out_dir, const char* tag,
                   unsigned long seed, const char* extra_json,
                   int** codes, int* frames, int* groups)
{
    char req[2048];
    snprintf(req, sizeof(req),
             "{\"text\":\"采样参数独立性测试。\",\"language\":\"Chinese\","
             "\"speaker\":\"serena\",\"temperature\":0.0,\"max_new_tokens\":300,"
             "\"seed\":%lu%s}", seed, extra_json ? extra_json : "");

    char dump[1024], wav[1024];
    snprintf(dump, sizeof(dump), "%s/%s.codes", out_dir, tag);
    snprintf(wav, sizeof(wav), "%s/%s.wav", out_dir, tag);
    set_dump_path(dump);

    int rc = qtts_synthesize(h, req, wav);
    if (rc != 0) {
        const char* e = qtts_last_error();
        printf("  [FAIL] %s synth rc=%d err=%s\n", tag, rc, e ? e : "(null)");
        qtts_free_string(e);
        ++failures;
        return 0;
    }
    if (!read_codes(dump, codes, frames, groups)) {
        printf("  [FAIL] %s 无法读取 codec dump\n", tag);
        ++failures;
        return 0;
    }
    printf("  [ OK ] %-22s frames=%d groups=%d\n", tag, *frames, *groups);
    return 1;
}

static int codes_equal(const int* a, const int* b, int n)
{
    return a && b && memcmp(a, b, (size_t)n * sizeof(int)) == 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "用法: %s <model_root> <out_dir>\n", argv[0]);
        return 2;
    }
    char root_esc[1024];
    json_escape(argv[1], root_esc, sizeof(root_esc));
    char cfg[1200];
    snprintf(cfg, sizeof(cfg), "{\"model_root\":\"%s\",\"model_key\":\"custom_voice\"}", root_esc);

    QttsHandle* h = qtts_create(cfg);
    if (!h) {
        const char* e = qtts_last_error();
        printf("[FAIL] qtts_create: %s\n", e ? e : "(null)");
        qtts_free_string(e);
        return 1;
    }

    printf("=== subtalker 采样参数测试 ===\n");

    /* 基线：talker greedy 且不设 subtalker 参数 → predictor 继承为 greedy。 */
    int *base = NULL, *alt = NULL, fb = 0, gb = 0, fa = 0, ga = 0;
    if (!run_one(h, argv[2], "baseline", 1ul, NULL, &base, &fb, &gb)) return 1;

    struct {
        const char* name;
        const char* extra;
        int expect_same;
    } cases[] = {
        /* dosample=false 必须覆盖 0.9 的 temperature，仍走 greedy */
        { "forced_greedy", ",\"subtalker_dosample\":false,\"subtalker_temperature\":0.9", 1 },
        /* dosample=true 且 temperature=0.9 必须真正采样，码流与 greedy 不同 */
        { "forced_sample", ",\"subtalker_dosample\":true,\"subtalker_temperature\":0.9",  0 },
        /* top_k=1 使采样退化为 argmax，码流回到 greedy */
        { "top_k_1", ",\"subtalker_dosample\":true,\"subtalker_temperature\":0.9,\"subtalker_top_k\":1", 1 },
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char tag[64];
        snprintf(tag, sizeof(tag), "%s_seed1", cases[i].name);
        int ok = run_one(h, argv[2], tag, 1ul, cases[i].extra, &alt, &fa, &ga);
        if (ok) {
            check(fa == fb && ga == gb, "帧数/分组数与基线一致");
            int same = (fa == fb && ga == gb) && codes_equal(base, alt, fa * ga);
            check(same == cases[i].expect_same, cases[i].expect_same
                  ? "码流应与 greedy 基线相同" : "码流应与 greedy 基线不同");
        }
        free(alt);
        alt = NULL;
    }

    /* device 端 predictor 采样用显存计数器推进，与 request seed 无关；
     * 因此同一配置换 seed 仍应得到相同码流（greedy 与采样两条路径都验证）。 */
    {
        int *a = NULL, *b = NULL;
        int f1 = 0, f2 = 0, g1 = 0, g2 = 0;
        const char* extra = ",\"subtalker_dosample\":true,\"subtalker_temperature\":0.9";
        int ok1 = run_one(h, argv[2], "sample_seed1", 1ul, extra, &a, &f1, &g1);
        int ok2 = run_one(h, argv[2], "sample_seed2", 2ul, extra, &b, &f2, &g2);
        if (ok1 && ok2) {
            check(f1 == f2 && g1 == g2 && codes_equal(a, b, f1 * g1),
                  "采样路径不同 seed 码流一致（device 计数器独立于 seed）");
        }
        free(a);
        free(b);
    }
    free(base);

    qtts_destroy(h);
    set_dump_path("");
    printf("=== %s（失败 %d 项）===\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
