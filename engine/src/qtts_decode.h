/* 自回归 decode 引擎接口（qwen-tts 12Hz talker + code predictor）。
 *
 * 与上游 Qwen3TTSTalkerForConditionalGeneration.forward 的对应关系：
 *   prefill  : 整段 prompt embedding 逐位置过 talker，末位取 codec_head → 首 token
 *   frame    : predictor 独立 KV cache 生成 15 个 codebook，
 *              与当前 token 的 embedding 求和 + tts_pad 作为 talker 下一步输入
 *
 * 只支持 non_streaming_mode（custom_voice / voice_design 的默认路径），
 * 即文本整段预填、每步只补 tts_pad；streaming 文本模式尚未实现。
 */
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

/* 采样参数。temperature <= 0 表示 greedy（逐 token 对齐测试用）；
 * 默认值对齐上游 talker：T=0.9 / top_k=50 / top_p=1.0。 */
void qtts_decode_set_sampling(qtts_decode_ctx_t* ctx, float temperature,
                              int top_k, float top_p, uint64_t seed);

/* 重复惩罚（对齐上游 repetition_penalty，默认 1.05，greedy 下同样生效）。
 * 作用于已生成的 codec token0 历史，prefill 时重置。 */
/* code predictor 的独立采样参数。任何参数为负表示继承 talker 对应值；
 * dosample = 0 表示 predictor 走 greedy。修改后会使已捕获的 CUDA graph 失效，
 * 下一帧自动按新参数重建。 */
void qtts_decode_set_subtalker_sampling(qtts_decode_ctx_t* ctx,
                                        int dosample, int top_k,
                                        float top_p, float temperature);

/* 前 min_new_tokens 帧屏蔽 EOS；0 表示不限制。 */
void qtts_decode_set_min_new_tokens(qtts_decode_ctx_t* ctx, int min_new_tokens);

void qtts_decode_set_penalty(qtts_decode_ctx_t* ctx, float repetition_penalty);

/* 构造 talker 的 prompt embedding 矩阵（设备端 [n_pos, hidden] 行主序）。
 * ids 为完整 chat template token 序列：3 个前缀 + 正文 + 5 个后缀。
 * language_id >= 0 时走带语言 id 的 think 提示（5 个 codec 位置），
 * 否则走 language=None 的 nothink 提示（4 个）。
 * speaker_id >= 0 时在 codec 提示段插入一个预置音色位置（CustomVoice 模型）。
 * speaker_embed 非空时同一位置改用该向量（voice clone 的 x-vector），
 * 指向 host 端 talker.hidden_size 个 float，由调用方保证生命周期覆盖本次调用；
 * 二者同时给出时 speaker_embed 优先。
 * instruct_ids 非空时，整段作为「instruct 文本提示」放在最前面（无 codec 叠加）：
 *   token 序列为 <|im_start|>user\n{instruct}<|im_end|>\n，长度不定。
 * ref_ids/ref_codes 非空时走 ICL（non_streaming）路径：正文后追加
 *   [ref_text + text + eos] + [codec_bos + ref_code] 两组并行位置，
 * 并且不再追加普通路径末尾的 codec_bos。
 * 成功时 *out_embeds 指向引擎内部缓冲区，生命周期到 ctx 销毁。 */
qtts_status_t qtts_decode_build_prompt(qtts_decode_ctx_t* ctx,
                                       const int* ids, int n_ids,
                                       int language_id, int speaker_id,
                                       const float* speaker_embed,
                                       const int* instruct_ids, int n_instruct,
                                       const int* ref_ids, int n_ref_ids,
                                       const int* ref_codes, int n_ref_frames,
                                       const float** out_embeds,
                                       int* out_positions);

/* 以 prompt embedding 做 prefill，返回首个 codec token（codebook 0）。 */
qtts_status_t qtts_decode_prefill(qtts_decode_ctx_t* ctx,
                                  const float* device_embeds,
                                  int n_positions, int* out_first_token);

/* 生成一帧：写入 n_groups 组 codec token，并推进到下一帧的 codebook 0。 */
qtts_status_t qtts_decode_frame(qtts_decode_ctx_t* ctx, int* out_codes,
                                int n_groups);

/* 把一帧内的 predictor 段固化成 CUDA graph（首帧前调用一次）。
 * 该段每帧约 1400 次内核启动且位置/地址全固定，固化成图后整帧只提交一次。
 * 建图失败不致命：调用方可以照常走逐 kernel 路径。 */
qtts_status_t qtts_decode_prepare_graph(qtts_decode_ctx_t* ctx, int n_groups);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_DECODE_H */
