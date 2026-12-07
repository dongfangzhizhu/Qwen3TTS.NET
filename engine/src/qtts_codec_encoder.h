/* Native 12Hz speech tokenizer encoder (audio -> 16-group ref_code).
 *
 * 规格来源：Qwen3TTSTokenizerV2Encoder（MimiModel encoder 分支）+ split RVQ。
 * 实现位于 qtts_codec_encoder.cu；本头只声明内部 API，不暴露到公共 C ABI。
 */
#ifndef QTTS_CODEC_ENCODER_H
#define QTTS_CODEC_ENCODER_H

#include "qtts.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QTTS_CODEC_NQ 16
#define QTTS_CODEC_DOWNSAMPLE 1920

typedef struct qtts_codec_encoder_s qtts_codec_encoder_t;

qtts_status_t qtts_codec_encoder_load(qtts_codec_encoder_t** out,
                                      qtts_gpu_t* gpu,
                                      const char* model_dir);
void qtts_codec_encoder_free(qtts_codec_encoder_t* enc);
const char* qtts_codec_encoder_last_error(void);

/* pcm: 主机端 24 kHz mono float32，n_samples 个采样。
 * out_codes: 调用方分配的 [frames][16] int 矩阵；
 * out_frames / out_quantizers 返回实际帧数与组数（固定 16）。 */
qtts_status_t qtts_codec_encode(qtts_codec_encoder_t* enc,
                                const float* pcm, int n_samples,
                                int* out_codes, int* out_frames,
                                int* out_quantizers);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_CODEC_ENCODER_H */
