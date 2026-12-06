#ifndef QTTS_DECODE_H
#define QTTS_DECODE_H

#include "qtts.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qtts_decode_ctx_s qtts_decode_ctx_t;

qtts_status_t qtts_decode_ctx_create(qtts_decode_ctx_t** out,
                                     qtts_model_t* model, qtts_gpu_t* gpu);
void qtts_decode_ctx_destroy(qtts_decode_ctx_t* ctx);
const char* qtts_decode_last_error(qtts_decode_ctx_t* ctx);

/* Prefill the talker with text token embeddings. Produces the first codec
 * token (argmax of codec_head) and fills the KV cache. */
qtts_status_t qtts_decode_prefill(qtts_decode_ctx_t* ctx,
                                  const int* token_ids, int n_tokens,
                                  const qtts_device_tensor_t* text_embedding,
                                  int* out_first_token);

/* One autoregressive step: predictor emits 16 codebook ids, talker consumes
 * them and emits the next token. */
qtts_status_t qtts_decode_codes(qtts_decode_ctx_t* ctx, int* out_codes,
                                int n_groups, int* out_token);
qtts_status_t qtts_decode_step(qtts_decode_ctx_t* ctx, int* out_token);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_DECODE_H */
