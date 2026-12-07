/* ICL codec encoder parity test.
 *
 * 将 native encoder 的中间张量与 ref_code 与 Python golden 逐项对拍：
 *   encoder_hidden / transformer_hidden / downsample_hidden / codes
 *
 * 用法：
 *   qtts_codec_test <model_dir> <ref_wav> <golden_dir> <out_dir>
 */
#include "qtts_codec_encoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#define QTTS_SETENV(k, v) _putenv_s((k), (v))
#define QTTS_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define QTTS_SETENV(k, v) setenv((k), (v), 1)
#define QTTS_MKDIR(p) mkdir((p), 0777)
#endif

typedef struct {
    int ndim;
    int shape[4];
    size_t count;
    float* f;
    int* i;
} qtts_test_bin_t;

static void bin_free(qtts_test_bin_t* b)
{
    free(b->f);
    free(b->i);
    memset(b, 0, sizeof(*b));
}

static int read_bin(const char* path, int is_int, qtts_test_bin_t* out)
{
    memset(out, 0, sizeof(*out));
    FILE* fp = fopen(path, "rb");
    if (!fp) { printf("FAIL: cannot open %s\n", path); return -1; }
    if (fread(&out->ndim, sizeof(int), 1, fp) != 1 || out->ndim < 1 || out->ndim > 4) {
        printf("FAIL: bad ndim in %s\n", path); fclose(fp); return -1;
    }
    if (fread(out->shape, sizeof(int), (size_t)out->ndim, fp) != (size_t)out->ndim) {
        printf("FAIL: bad shape in %s\n", path); fclose(fp); return -1;
    }
    out->count = 1;
    for (int d = 0; d < out->ndim; ++d) out->count *= (size_t)out->shape[d];
    if (is_int) {
        out->i = (int*)malloc(out->count * sizeof(int));
        if (!out->i || fread(out->i, sizeof(int), out->count, fp) != out->count) {
            printf("FAIL: bad int data in %s\n", path); fclose(fp); return -1;
        }
    } else {
        out->f = (float*)malloc(out->count * sizeof(float));
        if (!out->f || fread(out->f, sizeof(float), out->count, fp) != out->count) {
            printf("FAIL: bad float data in %s\n", path); fclose(fp); return -1;
        }
    }
    fclose(fp);
    return 0;
}

static int same_shape(const qtts_test_bin_t* a, const qtts_test_bin_t* b)
{
    if (a->ndim != b->ndim) return 0;
    for (int d = 0; d < a->ndim; ++d) if (a->shape[d] != b->shape[d]) return 0;
    return 1;
}

static int cmp_float(const char* name, const char* golden_dir,
                     const char* native_prefix, float tol)
{
    char p1[1200], p2[1200];
    snprintf(p1, sizeof(p1), "%s/%s", golden_dir, "encoder_hidden.bin");
    snprintf(p2, sizeof(p2), "%s.%s", native_prefix, "encoder_hidden.bin");
    if (strcmp(name, "transformer_hidden") == 0) {
        snprintf(p1, sizeof(p1), "%s/%s", golden_dir, "transformer_hidden.bin");
        snprintf(p2, sizeof(p2), "%s.%s", native_prefix, "transformer_hidden.bin");
    } else if (strcmp(name, "downsample_hidden") == 0) {
        snprintf(p1, sizeof(p1), "%s/%s", golden_dir, "downsample_hidden.bin");
        snprintf(p2, sizeof(p2), "%s.%s", native_prefix, "downsample_hidden.bin");
    }

    qtts_test_bin_t g = {0}, n = {0};
    if (read_bin(p1, 0, &g) != 0 || read_bin(p2, 0, &n) != 0) goto fail;
    if (!same_shape(&g, &n)) {
        printf("FAIL %s: shape mismatch golden=(%d,%d) native=(%d,%d)\n", name,
               g.ndim > 1 ? g.shape[0] : 0, g.ndim > 1 ? g.shape[1] : 0,
               n.ndim > 1 ? n.shape[0] : 0, n.ndim > 1 ? n.shape[1] : 0);
        goto fail;
    }
    float maxd = 0.0f;
    double sum2 = 0.0;
    for (size_t i = 0; i < g.count; ++i) {
        float d = fabsf(g.f[i] - n.f[i]);
        if (d > maxd) maxd = d;
        sum2 += (double)d * d;
    }
    float rms = (float)sqrt(sum2 / (double)g.count);
    printf("%s: n=%zu maxdiff=%.3e rmsdiff=%.3e tol=%.3e\n", name, g.count, maxd, rms, tol);
    bin_free(&g); bin_free(&n);
    return maxd <= tol ? 0 : 1;
fail:
    bin_free(&g); bin_free(&n);
    return 1;
}

static int cmp_codes(const char* golden_dir, const char* native_prefix)
{
    char p1[1200], p2[1200];
    snprintf(p1, sizeof(p1), "%s/codes.bin", golden_dir);
    snprintf(p2, sizeof(p2), "%s.codes.bin", native_prefix);
    qtts_test_bin_t g = {0}, n = {0};
    if (read_bin(p1, 1, &g) != 0 || read_bin(p2, 1, &n) != 0) goto fail;
    if (!same_shape(&g, &n) || g.count != n.count) {
        printf("FAIL codes: shape/count mismatch golden=%zu native=%zu\n", g.count, n.count);
        goto fail;
    }
    size_t bad = 0;
    for (size_t i = 0; i < g.count; ++i) {
        if (g.i[i] != n.i[i]) {
            if (bad < 8) printf("  code[%zu] golden=%d native=%d\n", i, g.i[i], n.i[i]);
            ++bad;
        }
    }
    printf("codes: n=%zu mismatch=%zu\n", g.count, bad);
    bin_free(&g); bin_free(&n);
    return bad == 0 ? 0 : 1;
fail:
    bin_free(&g); bin_free(&n);
    return 1;
}

int main(int argc, char** argv)
{
    if (argc != 5) {
        printf("usage: qtts_codec_test <model_dir> <ref_wav> <golden_dir> <out_dir>\n");
        return 2;
    }
    const char* model_dir = argv[1];
    const char* wav_path = argv[2];
    const char* golden_dir = argv[3];
    const char* out_dir = argv[4];
    QTTS_MKDIR(out_dir);

    char dump_prefix[1200];
    snprintf(dump_prefix, sizeof(dump_prefix), "%s/native", out_dir);
    QTTS_SETENV("QTTS_DUMP_CODEC", dump_prefix);

    qtts_gpu_t* gpu = NULL;
    qtts_codec_encoder_t* enc = NULL;
    qtts_audio_t wav = {0};
    float* pcm = NULL;
    int* codes = NULL;
    int rc = 1;

    qtts_status_t st = qtts_gpu_init(&gpu, 0);
    if (st != QTTS_OK) { printf("FAIL gpu init: %s\n", qtts_status_name(st)); goto done; }
    st = qtts_codec_encoder_load(&enc, gpu, model_dir);
    if (st != QTTS_OK) {
        printf("FAIL encoder load: %s (%s)\n", qtts_status_name(st), qtts_codec_encoder_last_error());
        goto done;
    }
    st = qtts_wav_read(wav_path, &wav);
    if (st != QTTS_OK) { printf("FAIL wav read: %s\n", qtts_status_name(st)); goto done; }

    pcm = wav.samples;
    if (wav.sample_rate != 24000) {
        size_t n2 = 0;
        st = qtts_resample_mono(pcm, wav.count, wav.sample_rate, 24000, &pcm, &n2);
        if (st != QTTS_OK) { printf("FAIL resample: %s\n", qtts_status_name(st)); goto done; }
        free(wav.samples);
        wav.samples = NULL;
        wav.count = n2;
        wav.sample_rate = 24000;
    }

    {
        int max_frames = (int)(wav.count / 1920) + 8;
        codes = (int*)malloc((size_t)max_frames * QTTS_CODEC_NQ * sizeof(int));
        if (!codes) { printf("FAIL OOM\n"); goto done; }
        int frames = 0, groups = 0;
        st = qtts_codec_encode(enc, pcm, (int)wav.count, codes, &frames, &groups);
        if (st != QTTS_OK) {
            printf("FAIL encode: %s (%s)\n", qtts_status_name(st), qtts_codec_encoder_last_error());
            goto done;
        }
        printf("encode: frames=%d groups=%d samples=%d\n", frames, groups, (int)wav.count);
        if (frames * groups > max_frames * QTTS_CODEC_NQ) { printf("FAIL frame overflow\n"); goto done; }
    }

    if (cmp_float("encoder_hidden", golden_dir, dump_prefix, 5e-3f) != 0) goto done;
    if (cmp_float("transformer_hidden", golden_dir, dump_prefix, 5e-3f) != 0) goto done;
    if (cmp_float("downsample_hidden", golden_dir, dump_prefix, 5e-3f) != 0) goto done;
    if (cmp_codes(golden_dir, dump_prefix) != 0) goto done;

    printf("PASS codec encoder parity\n");
    rc = 0;

done:
    free(codes);
    if (pcm && pcm != wav.samples) free(pcm);  /* 重采样缓冲区独占；否则由 qtts_audio_free 释放 */
    qtts_audio_free(&wav);
    qtts_codec_encoder_free(enc);
    qtts_gpu_free(gpu);
    return rc;
}
