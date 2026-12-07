/* C ABI 功能测试：min_new_tokens 必须在前 N 帧屏蔽 EOS。
 *
 * 对同一段极短文本，分别以 min_new_tokens=0 与 48 生成：
 *   - 0：上游默认行为，短句应在 48 帧内自然 EOS
 *   - 48：前 48 帧不能出现 EOS，且输出帧数至少 48
 * 用法：qtts_min_tokens_test <model_root> <out_dir>
 */
#include "qtts_native.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

#if defined(_WIN32)
static void set_dump_path(const char* path) { _putenv_s("QTTS_DUMP_CODES", path); }
#else
static void set_dump_path(const char* path) { setenv("QTTS_DUMP_CODES", path, 1); }
#endif

/* 读取 dump：[frames, groups, frames*groups 个 int] */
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
        free(codes); fclose(f); return 0;
    }
    fclose(f);
    *out = codes; *out_frames = frames; *out_groups = groups;
    return 1;
}

static int run(QttsHandle* h, const char* out_dir, const char* tag,
               int min_new_tokens, int** codes, int* frames, int* groups)
{
    char req[1024], dump[1024], wav[1024];
    snprintf(req, sizeof(req),
             "{\"text\":\"你好。\",\"language\":\"Chinese\",\"speaker\":\"serena\","
             "\"temperature\":0.0,\"max_new_tokens\":200,\"min_new_tokens\":%d}",
             min_new_tokens);
    snprintf(dump, sizeof(dump), "%s/%s.codes", out_dir, tag);
    snprintf(wav, sizeof(wav), "%s/%s.wav", out_dir, tag);
    set_dump_path(dump);
    int rc = qtts_synthesize(h, req, wav);
    if (rc != 0) {
        const char* e = qtts_last_error();
        printf("  [FAIL] %s rc=%d err=%s\n", tag, rc, e ? e : "(null)");
        qtts_free_string(e);
        ++failures;
        return 0;
    }
    if (!read_codes(dump, codes, frames, groups)) {
        printf("  [FAIL] %s 无法读取 codec dump\n", tag);
        ++failures;
        return 0;
    }
    printf("  [ OK ] %-18s frames=%d groups=%d\n", tag, *frames, *groups);
    return 1;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "用法: %s <model_root> <out_dir>\n", argv[0]);
        return 2;
    }
    char root_esc[1024], cfg[1200];
    json_escape(argv[1], root_esc, sizeof(root_esc));
    snprintf(cfg, sizeof(cfg), "{\"model_root\":\"%s\",\"model_key\":\"custom_voice\"}", root_esc);

    QttsHandle* h = qtts_create(cfg);
    if (!h) {
        const char* e = qtts_last_error();
        printf("[FAIL] qtts_create: %s\n", e ? e : "(null)");
        qtts_free_string(e);
        return 1;
    }

    printf("=== min_new_tokens 测试 ===\n");
    int *a = NULL, *b = NULL, fa = 0, fb = 0, ga = 0, gb = 0;
    int ok1 = run(h, argv[2], "min0", 0, &a, &fa, &ga);
    int ok2 = run(h, argv[2], "min48", 48, &b, &fb, &gb);

    if (ok1 && ok2) {
        /* 1.7B CustomVoice 的 codec_eos_token_id = 2150（见 config.json） */
        const int eos = 2150;
        check(fa < 48, "min_new_tokens=0 时短句应在 48 帧内 EOS");
        check(fb >= 48, "min_new_tokens=48 时至少生成 48 帧");
        check(ga == 16 && gb == 16, "分组数一致");
        int early_eos = 0;
        for (int f = 0; f < fb && f < 48; ++f) {
            if (b[f * gb] == eos) { early_eos = 1; break; }
        }
        check(!early_eos, "前 48 帧的 codebook 0 不出现 EOS");
    }

    free(a); free(b);
    qtts_destroy(h);
    set_dump_path("");
    printf("=== %s（失败 %d 项）===\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
