/* 流式声码器分块对拍测试。
 *
 * 读 native dump 的 codes.bin（frames, groups, codes...），去掉末尾 EOS 帧，
 * 调 qtts_vocoder_decode_chunked，把各 chunk 的 PCM 落盘（裸 float32），
 * 再由 scripts/verify_streaming.py 与 Python golden 逐元素比对。
 *
 * 用法：qtts_stream_test <model_dir> <codes.bin> <out_dir> [chunk_size] [context]
 */
#include "qtts_stream.h"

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

static int read_codes(const char* path, int eos_id, int** out, int* out_frames)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) return -1;
    int hdr[2];
    if (fread(hdr, sizeof(int), 2, fp) != 2) { fclose(fp); return -1; }
    int frames = hdr[0], groups = hdr[1];
    if (frames <= 0 || groups != QTTS_VOC_NQ) { fclose(fp); return -1; }
    int* codes = (int*)malloc((size_t)frames * groups * sizeof(int));
    if (!codes || fread(codes, sizeof(int), (size_t)frames * groups, fp) != (size_t)frames * groups) {
        free(codes); fclose(fp); return -1;
    }
    fclose(fp);
    if (codes[(size_t)(frames - 1) * groups] == eos_id) --frames;  /* 去 EOS 帧 */
    *out = codes; *out_frames = frames;
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 4) {
        printf("usage: qtts_stream_test <model_dir> <codes.bin> <out_dir> [chunk_size] [context]\n");
        return 2;
    }
    const char* model_dir = argv[1];
    const char* codes_path = argv[2];
    const char* out_dir = argv[3];
    int chunk_size = argc > 4 ? atoi(argv[4]) : 8;
    int context = argc > 5 ? atoi(argv[5]) : 25;
    QTTS_MKDIR(out_dir);

    /* EOS id 从 config.json 读取（简单解析，避免引入 cJSON 依赖）。 */
    char cfg_path[1200];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    FILE* cf = fopen(cfg_path, "rb");
    int eos_id = 2150;  /* Qwen3-TTS-12Hz 默认值 */
    if (cf) {
        char buf[65536];
        size_t n = fread(buf, 1, sizeof(buf) - 1, cf);
        buf[n] = '\0';
        fclose(cf);
        const char* p = strstr(buf, "\"codec_eos_token_id\"");
        if (p) {
            p = strchr(p, ':');
            if (p) eos_id = atoi(p + 1);
        }
    }

    qtts_gpu_t* gpu = NULL;
    qtts_vocoder_t* voc = NULL;
    int* codes = NULL;
    int frames = 0;
    int rc = 1;

    qtts_status_t st = qtts_gpu_init(&gpu, 0);
    if (st != QTTS_OK) { printf("FAIL gpu init: %s\n", qtts_status_name(st)); goto done; }
    st = qtts_vocoder_load(&voc, gpu, model_dir);
    if (st != QTTS_OK) { printf("FAIL vocoder load: %s\n", qtts_status_name(st)); goto done; }
    if (read_codes(codes_path, eos_id, &codes, &frames) != 0) {
        printf("FAIL read codes\n"); goto done;
    }
    printf("codes: frames=%d (eos=%d) chunk=%d context=%d\n", frames, eos_id, chunk_size, context);

    qtts_chunked_audio_t chunks = {0};
    st = qtts_vocoder_decode_chunked(voc, codes, frames, chunk_size, context, &chunks);
    if (st != QTTS_OK) { printf("FAIL decode_chunked: %s\n", qtts_status_name(st)); goto done; }

    size_t total = 0;
    for (int i = 0; i < chunks.n_chunks; ++i) {
        char p[1200];
        snprintf(p, sizeof(p), "%s/chunk_%03d.bin", out_dir, i);
        FILE* fp = fopen(p, "wb");
        if (fp) { fwrite(chunks.chunks[i], sizeof(float), chunks.counts[i], fp); fclose(fp); }
        printf("  chunk %d: samples=%zu\n", i, chunks.counts[i]);
        total += chunks.counts[i];
    }
    printf("PASS stream decode: chunks=%d total_samples=%zu\n", chunks.n_chunks, total);
    rc = 0;
    qtts_chunked_audio_free(&chunks);

done:
    free(codes);
    qtts_vocoder_free(voc);
    qtts_gpu_free(gpu);
    return rc;
}
