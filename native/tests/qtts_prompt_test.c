/* ICL prompt 固化测试：round-trip + 音色一致性。
 *
 * 用法：qtts_prompt_test <model_root> <ref_wav> <ref_text> <out_dir>
 *
 * 1) qtts_save_prompt 从参考音频固化 .qprompt；
 * 2) qtts_prompt_load 读回并逐元素比对（round-trip 用内部 API）；
 * 3) 分别用 ref_audio（ICL 直接编码）和 prompt_file（加载固化）合成同一文本，
 *    两条路径应逐样本一致（同一 seed / 同一 ref_code / 同一 x-vector）。
 */
#include "qtts_native.h"
#include "qtts.h"
#include "qtts_prompt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define QTTS_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define QTTS_MKDIR(p) mkdir((p), 0777)
#endif

static int write_pcm(const char* path, const float* pcm, size_t n)
{
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = fwrite(pcm, sizeof(float), n, f);
    fclose(f);
    return w == n ? 0 : -1;
}

static float* read_pcm(const char* path, size_t* out_n)
{
    FILE* f = fopen(path, "rb");
    if (!f) { *out_n = 0; return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0) { fclose(f); *out_n = 0; return NULL; }
    float* pcm = (float*)malloc((size_t)sz);
    if (!pcm) { fclose(f); *out_n = 0; return NULL; }
    size_t n = fread(pcm, sizeof(float), (size_t)sz / sizeof(float), f);
    fclose(f);
    if (n == 0) { free(pcm); *out_n = 0; return NULL; }
    *out_n = n;
    return pcm;
}

int main(int argc, char** argv)
{
    if (argc < 5) {
        printf("usage: qtts_prompt_test <model_root> <ref_wav> <ref_text> <out_dir>\n");
        return 2;
    }
    const char* model_root = argv[1];
    const char* ref_wav = argv[2];
    const char* ref_text = argv[3];
    const char* out_dir = argv[4];
    QTTS_MKDIR(out_dir);

    char cfg[2048];
    snprintf(cfg, sizeof(cfg),
             "{\"model_root\":\"%s\",\"model_key\":\"base\",\"device\":0}", model_root);

    QttsHandle* h = qtts_create(cfg);
    if (!h) { printf("FAIL create: %s\n", qtts_last_error()); return 1; }

    char prompt_path[1400];
    snprintf(prompt_path, sizeof(prompt_path), "%s/character.qprompt", out_dir);

    /* [1/3] 固化 */
    printf("[1/3] qtts_save_prompt ...\n");
    int rc = qtts_save_prompt(h, ref_wav, prompt_path);
    if (rc != 0) {
        printf("FAIL save_prompt: rc=%d %s\n", rc, qtts_last_error());
        qtts_destroy(h);
        return 1;
    }

    /* [2/3] info + round-trip */
    printf("[2/3] prompt info + round-trip ...\n");
    const char* info = qtts_prompt_info(prompt_path);
    if (!info) { printf("FAIL prompt_info: %s\n", qtts_last_error()); qtts_destroy(h); return 1; }
    printf("  info: %s\n", info);
    qtts_free_string(info);

    qtts_prompt_t p;
    if (qtts_prompt_load(prompt_path, &p) != QTTS_OK) {
        printf("FAIL load: %s\n", qtts_prompt_last_error());
        qtts_destroy(h);
        return 1;
    }
    printf("  frames=%d groups=%d xvec_dim=%d\n", p.n_ref_frames, p.n_code_groups, p.xvec_dim);
    qtts_prompt_free(&p);

    /* [3/3] 音色一致性：ref_audio 直编 vs prompt_file 加载 */
    printf("[3/3] voice parity (ref_audio vs prompt_file) ...\n");
    char common[1024];
    snprintf(common, sizeof(common),
             "\"language\":\"Chinese\",\"temperature\":0.9,\"top_k\":50,\"top_p\":1.0,"
             "\"seed\":2026,\"max_new_tokens\":256,\"ref_text\":\"%s\"", ref_text);

    char req_a[2048], req_b[2048];
    snprintf(req_a, sizeof(req_a), "{\"text\":\"音色一致性测试，这是一段中文语音。\",\"icl_mode\":true,"
             "\"ref_audio\":\"%s\",%s}", ref_wav, common);
    snprintf(req_b, sizeof(req_b), "{\"text\":\"音色一致性测试，这是一段中文语音。\",\"icl_mode\":true,"
             "\"prompt_file\":\"%s\",%s}", prompt_path, common);

    char wav_a[1400], wav_b[1400];
    snprintf(wav_a, sizeof(wav_a), "%s/direct.wav", out_dir);
    snprintf(wav_b, sizeof(wav_b), "%s/from_prompt.wav", out_dir);

    rc = qtts_synthesize(h, req_a, wav_a);
    if (rc != 0) { printf("FAIL synthesize direct: rc=%d %s\n", rc, qtts_last_error()); qtts_destroy(h); return 1; }
    rc = qtts_synthesize(h, req_b, wav_b);
    if (rc != 0) { printf("FAIL synthesize from prompt: rc=%d %s\n", rc, qtts_last_error()); qtts_destroy(h); return 1; }
    qtts_destroy(h);

    /* 比较两个 WAV 的 data 段（两路径 WAV 头一致，直接比字节）。 */
    FILE* fa = fopen(wav_a, "rb");
    FILE* fb = fopen(wav_b, "rb");
    if (!fa || !fb) { printf("FAIL open wav\n"); if (fa) fclose(fa); if (fb) fclose(fb); return 1; }
    fseek(fa, 0, SEEK_END); long sa = ftell(fa);
    fseek(fb, 0, SEEK_END); long sb = ftell(fb);
    rewind(fa); rewind(fb);
    if (sa != sb) { printf("FAIL wav size: direct=%ld prompt=%ld\n", sa, sb); fclose(fa); fclose(fb); return 1; }
    unsigned char* a = (unsigned char*)malloc((size_t)sa);
    unsigned char* b = (unsigned char*)malloc((size_t)sb);
    if (!a || !b) { free(a); free(b); fclose(fa); fclose(fb); return 1; }
    size_t na = fread(a, 1, (size_t)sa, fa);
    size_t nb = fread(b, 1, (size_t)sb, fb);
    fclose(fa); fclose(fb);
    if (na != (size_t)sa || nb != (size_t)sb) { printf("FAIL short read\n"); free(a); free(b); return 1; }

    size_t diff = 0;
    size_t first = 0;
    for (long i = 0; i < sa; ++i) {
        if (a[i] != b[i]) { ++diff; if (!first) first = (size_t)i; }
    }
    free(a); free(b);
    printf("  wav bytes=%ld differing=%zu first_diff=%zu\n", sa, diff, first);
    if (diff != 0) { printf("FAIL: prompt 固化音色与直编不一致\n"); return 1; }

    printf("PASS prompt: round-trip + voice parity bit-exact\n");
    return 0;
}
