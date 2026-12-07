/* 流式声码器分块解码（host 编排，复用 qtts_vocoder_decode）。
 *
 * 对齐 FasterQwen3TTS.generate_*_streaming 的混合策略：
 *   - 前 max(context, chunk_size) 帧：累积全量解码并标定 samples_per_frame；
 *   - 之后每 chunk：取 [n_total - n_new - context :] 滑动窗口解码，
 *     裁掉左上下文对应的样本，只保留新增部分。
 * decoder 全 causal，窗口起点不影响结果，因此无需新 CUDA 算子。
 */
#ifndef QTTS_STREAM_H
#define QTTS_STREAM_H

#include "qtts.h"
#include "qtts_vocoder.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float** chunks;     /* 每个 chunk 的 host PCM float32 */
    size_t* counts;     /* 每个 chunk 的样本数 */
    int n_chunks;
} qtts_chunked_audio_t;

/* codes: [n_frames][QTTS_VOC_NQ] 主机端 int 矩阵（行连续）。
 * chunk_size: 每 chunk 的 codec 帧数（如 8）；context: 左上下文帧数（上游 25）。
 * 成功后 out->chunks[i] 需由 qtts_chunked_audio_free 释放。 */
qtts_status_t qtts_vocoder_decode_chunked(qtts_vocoder_t* voc,
                                          const int* codes, int n_frames,
                                          int chunk_size, int context,
                                          qtts_chunked_audio_t* out);
void qtts_chunked_audio_free(qtts_chunked_audio_t* a);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_STREAM_H */
