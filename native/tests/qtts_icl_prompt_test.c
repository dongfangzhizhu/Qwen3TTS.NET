/* ICL prompt 构造对拍测试。
 *
 * 用固定文本 + golden ref_code 调用内部 qtts_decode_build_prompt 的 ICL 路径，
 * 落盘：prompt embedding（QTTS_DUMP_PROMPT）、ids、ref_ids。
 * 随后由 scripts/export_icl_prompt_golden.py 读取同一份 ids/ref_ids/ref_code，
 * 按上游公式算 golden prompt，逐元素比对（容差由 Python 侧给出）。
 *
 * 用法：
 *   qtts_icl_prompt_test <model_dir> <codes.bin> <out_dir> [text] [ref_text]
 */
#include "qtts.h"
#include "qtts_decode.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define QTTS_MKDIR(p) _mkdir(p)
/* UCRT 会缓存环境变量；必须用 CRT 自己的 _putenv_s 同步缓存，
 * 否则 DLL 内的 getenv 看不到本次设置。 */
#define QTTS_SETENV(k, v) _putenv_s((k), (v))
#else
#include <sys/stat.h>
#define QTTS_MKDIR(p) mkdir((p), 0777)
#define QTTS_SETENV(k, v) setenv((k), (v), 1)
#endif

static int read_codes_bin(const char* path, int** out, int* out_frames, int* out_groups)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) return -1;
    int ndim = 0;
    if (fread(&ndim, sizeof(int), 1, fp) != 1 || ndim < 1 || ndim > 4) { fclose(fp); return -1; }
    int shape[4] = {0};
    if (fread(shape, sizeof(int), (size_t)ndim, fp) != (size_t)ndim) { fclose(fp); return -1; }
    int frames = shape[0], groups = shape[1];
    if (frames <= 0 || groups != QTTS_MAX_CODE_GROUPS) { fclose(fp); return -1; }
    int* codes = (int*)malloc((size_t)frames * groups * sizeof(int));
    if (!codes || fread(codes, sizeof(int), (size_t)frames * groups, fp) != (size_t)frames * groups) {
        free(codes); fclose(fp); return -1;
    }
    fclose(fp);
    *out = codes; *out_frames = frames; *out_groups = groups;
    return 0;
}

static void write_i32(const char* path, const int* v, int n)
{
    FILE* fp = fopen(path, "wb");
    if (!fp) return;
    fwrite(v, sizeof(int), (size_t)n, fp);
    fclose(fp);
}

int main(int argc, char** argv)
{
    if (argc < 4) {
        printf("usage: qtts_icl_prompt_test <model_dir> <codes.bin> <out_dir> [text] [ref_text]\n");
        return 2;
    }
    const char* model_dir = argv[1];
    const char* codes_path = argv[2];
    const char* out_dir = argv[3];
    const char* text = argc > 4 ? argv[4] : "Hello, this is a native inference test.";
    const char* ref_text = argc > 5 ? argv[5] : "This is the reference voice.";
    QTTS_MKDIR(out_dir);

    extern int qtts_bpe_encode(const char* utf8, int* out, int cap);

    char dump_prompt[1200];
    snprintf(dump_prompt, sizeof(dump_prompt), "%s/prompt.bin", out_dir);
    QTTS_SETENV("QTTS_DUMP_PROMPT", dump_prompt);

    qtts_gpu_t* gpu = NULL;
    qtts_model_t* model = NULL;
    qtts_decode_ctx_t* ctx = NULL;
    int* codes = NULL;
    int n_frames = 0, n_groups = 0;
    int rc = 1;

    qtts_status_t st = qtts_gpu_init(&gpu, 0);
    if (st != QTTS_OK) { printf("FAIL gpu init: %s\n", qtts_status_name(st)); goto done; }
    st = qtts_model_load(&model, gpu, model_dir);
    if (st != QTTS_OK) { printf("FAIL model load: %s\n", qtts_status_name(st)); goto done; }
    st = qtts_decode_ctx_create(&ctx, model, gpu);
    if (st != QTTS_OK) { printf("FAIL ctx create: %s\n", qtts_status_name(st)); goto done; }
    if (read_codes_bin(codes_path, &codes, &n_frames, &n_groups) != 0) {
        printf("FAIL read codes\n"); goto done;
    }

    /* 构造完整 assistant 模板 token（与 pipeline.build_prompt_tokens 一致）。 */
    const qtts_model_cfg_t* cfg = qtts_model_config(model);
    int ids[768];
    int n = 0;
#define PUSH(t) do { if (n < 768) ids[n++] = (t); } while (0)
    PUSH(cfg->im_start_token_id);
    PUSH(cfg->assistant_token_id);
    PUSH(198);
    {
        int m = qtts_bpe_encode(text, ids + n, 768 - n);
        if (m <= 0) { printf("FAIL bpe text\n"); goto done; }
        n += m;
    }
    PUSH(cfg->im_end_token_id);
    PUSH(198);
    PUSH(cfg->im_start_token_id);
    PUSH(cfg->assistant_token_id);
    PUSH(198);
#undef PUSH

    int ref_ids[768];
    int n_ref = qtts_bpe_encode(ref_text, ref_ids, 768);
    if (n_ref <= 0) { printf("FAIL bpe ref_text\n"); goto done; }

    char pids[1200], prids[1200];
    snprintf(pids, sizeof(pids), "%s/ids.bin", out_dir);
    snprintf(prids, sizeof(prids), "%s/ref_ids.bin", out_dir);
    write_i32(pids, ids, n);
    write_i32(prids, ref_ids, n_ref);

    /* 无 x-vector、无语言、无预置音色：segB 走最简 nothink 路径，
     * 便于 golden 侧精确复现（x-vector 覆盖逻辑已由既有 clone 测试覆盖）。 */
    const float* embeds = NULL;
    int n_pos = 0;
    st = qtts_decode_build_prompt(ctx, ids, n, -1, -1, NULL,
                                  NULL, 0, ref_ids, n_ref, codes, n_frames,
                                  &embeds, &n_pos);
    if (st != QTTS_OK) { printf("FAIL build_prompt: %s\n", qtts_status_name(st)); goto done; }
    printf("PASS ICL prompt build: positions=%d ref_frames=%d\n", n_pos, n_frames);
    rc = 0;

done:
    free(codes);
    qtts_decode_ctx_destroy(ctx);
    qtts_model_free(model);
    qtts_gpu_free(gpu);
    return rc;
}
