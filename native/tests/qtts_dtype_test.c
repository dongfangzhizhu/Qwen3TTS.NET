/* C ABI 功能测试：dtype 配置项决定权重驻留精度，且各精度都能合成有效音频。
 *
 * 用法：qtts_dtype_test <model_root> <out_dir>
 * 校验：doctor 回显 weight_dtype；bf16/fp16/fp32 各生成一段可解析 WAV；
 *       非法 dtype 必须返回 NULL 而不是静默回退。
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

static int wav_duration(const char* path, double* dur)
{
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    unsigned char h[44];
    if (fread(h, 1, 44, f) != 44 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) {
        fclose(f); return 0;
    }
    int sr = h[24] | (h[25] << 8) | (h[26] << 16) | (h[27] << 24);
    int bits = h[34] | (h[35] << 8);
    fseek(f, 0, SEEK_END);
    long total = ftell(f);
    fclose(f);
    if (sr <= 0 || bits <= 0) return 0;
    *dur = (double)(total - 44) / (sr * (bits / 8));
    return 1;
}

static QttsHandle* create(const char* root_esc, const char* dtype)
{
    char cfg[1400];
    snprintf(cfg, sizeof(cfg),
             "{\"model_root\":\"%s\",\"model_key\":\"custom_voice\",\"dtype\":\"%s\"}",
             root_esc, dtype);
    QttsHandle* h = qtts_create(cfg);
    if (!h) {
        const char* e = qtts_last_error();
        printf("  [FAIL] create(%s): %s\n", dtype, e ? e : "(null)");
        qtts_free_string(e);
        ++failures;
    }
    return h;
}

static void run_dtype(QttsHandle* h, const char* out_dir, const char* dtype)
{
    char doc_needle[64];
    snprintf(doc_needle, sizeof(doc_needle), "\"weight_dtype\":\"%s\"", dtype);
    const char* doc = qtts_doctor(h);
    check(doc && strstr(doc, doc_needle) != NULL, "doctor 回显 weight_dtype");
    qtts_free_string(doc);

    char req[512], wav[1024];
    snprintf(req, sizeof(req),
             "{\"text\":\"这是权重精度测试。\",\"language\":\"Chinese\","
             "\"speaker\":\"serena\",\"temperature\":0.0,\"max_new_tokens\":400}");
    snprintf(wav, sizeof(wav), "%s/dtype_%s.wav", out_dir, dtype);
    int rc = qtts_synthesize(h, req, wav);
    if (rc != 0) {
        const char* e = qtts_last_error();
        printf("  [FAIL] %s synthesize rc=%d err=%s\n", dtype, rc, e ? e : "(null)");
        qtts_free_string(e);
        ++failures;
        return;
    }
    double dur = 0.0;
    check(wav_duration(wav, &dur) && dur > 0.3, "输出 WAV 可解析且时长 > 0.3s");
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "用法: %s <model_root> <out_dir>\n", argv[0]);
        return 2;
    }
    char root_esc[1024];
    json_escape(argv[1], root_esc, sizeof(root_esc));

    printf("=== dtype 权重精度测试 ===\n");
    const char* dtypes[] = { "bf16", "fp16", "fp32" };
    for (size_t i = 0; i < sizeof(dtypes) / sizeof(dtypes[0]); ++i) {
        printf("-- dtype=%s --\n", dtypes[i]);
        QttsHandle* h = create(root_esc, dtypes[i]);
        if (!h) continue;
        run_dtype(h, argv[2], dtypes[i]);
        qtts_destroy(h);
    }

    printf("-- 非法 dtype --\n");
    char cfg[1400];
    snprintf(cfg, sizeof(cfg),
             "{\"model_root\":\"%s\",\"model_key\":\"custom_voice\",\"dtype\":\"int8\"}", root_esc);
    check(qtts_create(cfg) == NULL, "非法 dtype 返回 NULL");

    printf("=== %s（失败 %d 项）===\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
