/* 流式端到端对拍：增量 PCM 回调 vs 已验证的 qtts_vocoder_decode_chunked。
 *
 * 同一 GPU/声码器上下文内：
 *   1) 用 qtts_generate_clone + on_pcm_chunk 回调跑生成，逐块落盘；
 *   2) 读取 QTTS_DUMP_CODES 导出的 codes，用 qtts_vocoder_decode_chunked
 *      解码出参考 chunk；
 *   3) 逐样本比对。两条路径都走 native 声码器，增量逻辑正确时应一致。
 *
 * 用法：qtts_stream_e2e_test <model_root> <out_dir> [chunk_size] [context]
 */
#include "qtts.h"
#include "qtts_stream.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define QTTS_MKDIR(p) _mkdir(p)
#define SETENV(k, v) _putenv_s((k), (v))
#else
#include <sys/stat.h>
#define QTTS_MKDIR(p) mkdir((p), 0777)
#define SETENV(k, v) setenv((k), (v), 1)
#endif

#define MAX_CHUNKS 256

typedef struct {
    char dir[1024];
    int count;
    size_t counts[MAX_CHUNKS];
} chunk_sink_t;

static qtts_status_t sink_cb(const float* pcm, size_t n, int sample_rate, void* ud)
{
    chunk_sink_t* sink = (chunk_sink_t*)ud;
    (void)sample_rate;
    if (sink->count >= MAX_CHUNKS) return QTTS_E_CANCELLED;
    char path[1400];
    snprintf(path, sizeof(path), "%s/chunk_%03d.bin", sink->dir, sink->count);
    FILE* f = fopen(path, "wb");
    if (!f) return QTTS_E_IO;
    if (n) fwrite(pcm, sizeof(float), n, f);
    fclose(f);
    sink->counts[sink->count] = n;
    ++sink->count;
    return QTTS_OK;
}

static int read_codes(const char* path, int eos_id, int** out, int* out_frames, int groups)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) return -1;
    int hdr[2];
    if (fread(hdr, sizeof(int), 2, fp) != 2) { fclose(fp); return -1; }
    int frames = hdr[0];
    if (frames <= 0 || hdr[1] != groups) { fclose(fp); return -1; }
    int* codes = (int*)malloc((size_t)frames * groups * sizeof(int));
    if (!codes || fread(codes, sizeof(int), (size_t)frames * groups, fp) != (size_t)frames * groups) {
        free(codes); fclose(fp); return -1;
    }
    fclose(fp);
    if (codes[(size_t)(frames - 1) * groups] == eos_id) --frames;
    *out = codes; *out_frames = frames;
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        printf("usage: qtts_stream_e2e_test <model_root> <out_dir> [chunk_size] [context]\n");
        return 2;
    }
    const char* model_root = argv[1];
    const char* out_dir = argv[2];
    int chunk_size = argc > 3 ? atoi(argv[3]) : 8;
    int context = argc > 4 ? atoi(argv[4]) : 25;
    QTTS_MKDIR(out_dir);

    char model_dir[1500];
    snprintf(model_dir, sizeof(model_dir), "%s/Qwen3-TTS-12Hz-1.7B-Base", model_root);
    char dump[1400];
    snprintf(dump, sizeof(dump), "%s/codes.bin", out_dir);
    SETENV("QTTS_DUMP_CODES", dump);

    qtts_gpu_t* gpu = NULL;
    qtts_model_t* model = NULL;
    qtts_vocoder_t* voc = NULL;
    int* codes = NULL;
    int frames = 0;
    int result = 1;
    qtts_chunked_audio_t ref = {0};

    qtts_model_set_weight_dtype(QTTS_DTYPE_BF16);
    if (qtts_gpu_init(&gpu, 0) != QTTS_OK) { printf("FAIL gpu init\n"); goto done; }
    if (qtts_model_load(&model, gpu, model_dir) != QTTS_OK) { printf("FAIL model load\n"); goto done; }
    if (qtts_vocoder_load(&voc, gpu, model_dir) != QTTS_OK) { printf("FAIL vocoder load\n"); goto done; }

    qtts_generate_request_t req;
    memset(&req, 0, sizeof(req));
    req.text = "流式合成端到端测试，这是一段用于验证分块音频一致性的中文语音。";
    req.language = "Chinese";
    req.temperature = 0.9f;
    req.top_k = 50;
    req.top_p = 1.0f;
    req.repetition_penalty = 1.05f;
    req.max_new_tokens = 256;
    req.min_new_tokens = 2;
    req.seed = 2026;
    req.subtalker_dosample = -1;
    req.subtalker_top_k = -1;
    req.subtalker_top_p = -1.0f;
    req.subtalker_temperature = -1.0f;
    req.stream_chunk_size = chunk_size;
    req.stream_context = context;
    req.on_pcm_chunk = sink_cb;

    chunk_sink_t sink = {0};
    snprintf(sink.dir, sizeof(sink.dir), "%s", out_dir);
    req.on_pcm_chunk_ud = &sink;
    printf("[1/2] incremental stream decode chunk=%d context=%d ...\n", chunk_size, context);
    qtts_audio_t empty = {0};
    qtts_status_t st = qtts_generate_clone(model, voc, gpu, &req, &empty);
    if (st != QTTS_OK) { printf("FAIL generate_clone: %s\n", qtts_status_name(st)); goto done; }
    printf("  callback chunks=%d\n", sink.count);

    printf("[2/2] reference chunked decode ...\n");
    if (read_codes(dump, 2150, &codes, &frames, QTTS_VOC_NQ) != 0) { printf("FAIL read codes\n"); goto done; }
    st = qtts_vocoder_decode_chunked(voc, codes, frames, chunk_size, context, &ref);
    if (st != QTTS_OK) { printf("FAIL decode_chunked: %s\n", qtts_status_name(st)); goto done; }
    if (ref.n_chunks != sink.count) {
        printf("FAIL chunk count: callback=%d reference=%d\n", sink.count, ref.n_chunks);
        goto done;
    }

    double worst = 0.0;
    for (int i = 0; i < sink.count; ++i) {
        if (sink.counts[i] != ref.counts[i]) {
            printf("FAIL chunk %d samples: callback=%zu reference=%zu\n",
                   i, sink.counts[i], ref.counts[i]);
            goto done;
        }
        char path[1400];
        snprintf(path, sizeof(path), "%s/chunk_%03d.bin", out_dir, i);
        FILE* f = fopen(path, "rb");
        if (!f) { printf("FAIL open %s\n", path); goto done; }
        float* pcm = (float*)malloc(sink.counts[i] * sizeof(float));
        if (!pcm || fread(pcm, sizeof(float), sink.counts[i], f) != sink.counts[i]) {
            free(pcm); fclose(f); printf("FAIL read %s\n", path); goto done;
        }
        fclose(f);
        for (size_t j = 0; j < sink.counts[i]; ++j) {
            double d = fabs((double)pcm[j] - (double)ref.chunks[i][j]);
            if (d > worst) worst = d;
        }
        free(pcm);
    }
    printf("PASS e2e: chunks=%d maxdiff=%.3e\n", sink.count, worst);
    result = worst <= 1e-6 ? 0 : 1;

done:
    qtts_chunked_audio_free(&ref);
    free(codes);
    qtts_vocoder_free(voc);
    qtts_model_free(model);
    qtts_gpu_free(gpu);
    return result;
}
