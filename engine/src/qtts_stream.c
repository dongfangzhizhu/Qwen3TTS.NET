/* 流式声码器分块解码（host 编排）。见 qtts_stream.h。 */
#include "qtts_stream.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void qtts_chunked_audio_free(qtts_chunked_audio_t* a)
{
    if (!a) return;
    for (int i = 0; i < a->n_chunks; ++i) free(a->chunks[i]);
    free(a->chunks);
    free(a->counts);
    memset(a, 0, sizeof(*a));
}

static int push_chunk(qtts_chunked_audio_t* out, const float* src, size_t n)
{
    float** nc = (float**)realloc(out->chunks, (size_t)(out->n_chunks + 1) * sizeof(float*));
    if (!nc) return -1;
    out->chunks = nc;
    size_t* nn = (size_t*)realloc(out->counts, (size_t)(out->n_chunks + 1) * sizeof(size_t));
    if (!nn) return -1;
    out->counts = nn;
    float* buf = (float*)malloc((n ? n : 1) * sizeof(float));
    if (!buf) return -1;
    if (n) memcpy(buf, src, n * sizeof(float));
    out->chunks[out->n_chunks] = buf;
    out->counts[out->n_chunks] = n;
    ++out->n_chunks;
    return 0;
}

qtts_status_t qtts_vocoder_decode_chunked(qtts_vocoder_t* voc,
                                          const int* codes, int n_frames,
                                          int chunk_size, int context,
                                          qtts_chunked_audio_t* out)
{
    if (!voc || !codes || n_frames <= 0 || chunk_size <= 0 || context < 0 || !out)
        return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    const int calibration = context > chunk_size ? context : chunk_size;
    qtts_status_t st = QTTS_OK;  /* goto fail 需要在循环外可见 */
    /* 累积 codes：n_frames 上限，直接引用输入前 end 帧即可（无需拷贝）。 */
    size_t spf_valid = 0;
    double spf = 0.0;
    size_t prev_gen_len = 0;

    int start = 0;
    while (start < n_frames) {
        int end = start + chunk_size;
        if (end > n_frames) end = n_frames;
        const int n_new = end - start;
        const int n_total = end;

        float* audio = NULL;
        size_t naudio = 0;
        float* new_audio = NULL;
        size_t n_new_audio = 0;

        if (!spf_valid) {
            /* 阶段1：全量累积解码。 */
            st = qtts_vocoder_decode(voc, codes, n_total, &audio, &naudio);
            if (st != QTTS_OK) goto fail;
            if (prev_gen_len > naudio) prev_gen_len = naudio;
            new_audio = audio + prev_gen_len;
            n_new_audio = naudio - prev_gen_len;
            prev_gen_len = naudio;
            if (n_total >= calibration && naudio > 0) {
                spf = (double)naudio / (double)n_total;
                spf_valid = 1;
            }
        } else {
            /* 阶段2：滑动窗口解码，裁掉左上下文样本。 */
            int ctx_start = n_total - n_new - context;
            if (ctx_start < 0) ctx_start = 0;
            const int win_len = n_total - ctx_start;
            st = qtts_vocoder_decode(voc, codes + (size_t)ctx_start * QTTS_VOC_NQ,
                                     win_len, &audio, &naudio);
            if (st != QTTS_OK) goto fail;
            int n_ctx = win_len - n_new;
            if (n_ctx > 0) {
                size_t ctx_samples = (size_t)llround((double)n_ctx * spf);
                if (ctx_samples > naudio) ctx_samples = naudio;
                new_audio = audio + ctx_samples;
                n_new_audio = naudio - ctx_samples;
            } else {
                new_audio = audio;
                n_new_audio = naudio;
            }
        }

        if (push_chunk(out, new_audio, n_new_audio) != 0) {
            free(audio);
            st = QTTS_E_OOM;
            goto fail;
        }
        free(audio);
        start = end;
    }
    return QTTS_OK;

fail:
    qtts_chunked_audio_free(out);
    return st;
}
