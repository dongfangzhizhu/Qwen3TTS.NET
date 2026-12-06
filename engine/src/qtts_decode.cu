/* 自回归 decode 引擎实现（Qwen3-TTS 12Hz talker + code predictor）。
 *
 * 对齐规格：engine/reference/modeling_qwen3_tts.py
 *   Qwen3TTSTalkerForConditionalGeneration.forward  —— 单步推理分支
 *   Qwen3TTSTalkerCodePredictorModelForConditionalGeneration.forward
 *   Qwen3TTSTalkerForConditionalGeneration.generate —— prompts 构造
 *
 * 全部计算在 CUDA 上完成，只有标量循环控制回主机。
 */
#include "qtts.h"
#include "qtts_decode.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

/* ------------------------------------------------------------- 外部算子 */
extern qtts_status_t qtts_gpu_rmsnorm(const float* x, const float* w, float* out,
                                      int rows, int hidden, float eps, cudaStream_t stream);
extern qtts_status_t qtts_gpu_argmax(const float* logits, int vocab, int* out,
                                     cudaStream_t stream);
extern qtts_status_t qtts_gpu_copy_embedding_row(const float* embedding, int vocab,
                                                 int hidden, int token_id, float* dst,
                                                 cudaStream_t stream);
extern void qtts_gpu_rope_half_launch(float* q, float* k, int head_dim, int n_heads,
                                      int n_kv_heads, int position, float theta,
                                      cudaStream_t stream);
extern void qtts_gpu_add_inplace(float* dst, const float* src, int n, cudaStream_t stream);
extern void qtts_gpu_add_bias(float* x, const float* bias, int rows, int hidden,
                              cudaStream_t stream);
extern void qtts_gpu_silu_inplace(float* x, int n, cudaStream_t stream);
extern void qtts_gpu_suppress(float* logits, int vocab, int from, int eos,
                              cudaStream_t stream);
extern qtts_status_t qtts_gpu_sample(const float* logits, int vocab, float temperature,
                                     int top_k, float top_p, uint64_t seed, int* out,
                                     cudaStream_t stream);
extern void qtts_gpu_rep_penalty(float* logits, int vocab, const unsigned char* seen,
                                 float penalty, cudaStream_t stream);
extern void qtts_gpu_mark_seen(unsigned char* seen, int token, cudaStream_t stream);
extern void qtts_kernel_swiglu_launch(const float* gate, const float* up, float* out,
                                      int n, cudaStream_t stream);

#define CUDA_CHECK(call, label)                                             \
    do {                                                                    \
        cudaError_t e_ = (call);                                            \
        if (e_ != cudaSuccess) {                                            \
            snprintf(ctx->error, sizeof(ctx->error), "%s: %s", label,       \
                     cudaGetErrorString(e_));                               \
            return QTTS_E_CUDA;                                             \
        }                                                                   \
    } while (0)

/* ------------------------------------------------------------- cuBLAS 封装 */
/* 线性层：y[rows, out] = x[rows, in] * W^T，W 按 safetensors 布局为 [out, in] 行主序。
 *
 * cuBLAS 是列主序，按 y^T = W * x^T 计算：
 *   m=out, n=rows, k=in
 *   op(A)=W^T  → A=W 以列主序视为 (in, out) 存储，lda=in，取 trans='T'
 *   op(B)=x^T  → B=x 以列主序视为 (in, rows) 存储，ldb=in，取 trans='N'
 *   C=y^T 列主序 (out, rows) 与 y 行主序逐元素相同，ldc=out
 * 注意：不能把 W 直接当作 [in, out] 传入，那会算成 x*W（权重被转置）。
 */
static void linear(cublasHandle_t handle, const float* W, const float* x, float* y,
                   int rows, int out_dim, int in_dim, cudaStream_t stream)
{
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return;
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                out_dim, rows, in_dim, &alpha,
                W, in_dim, x, in_dim, &beta, y, out_dim);
}

/* ---------------------------------------------------------------- KV cache */
struct kv_cache {
    float* k;          /* [layers, tokens, kv_heads, head_dim] */
    float* v;
    int tokens;
    int capacity;
};

static qtts_status_t kv_init(kv_cache* c, int layers, int capacity,
                             int kv_heads, int head_dim)
{
    size_t bytes = (size_t)layers * capacity * kv_heads * head_dim * sizeof(float);
    if (cudaMalloc(&c->k, bytes) != cudaSuccess) return QTTS_E_OOM;
    if (cudaMalloc(&c->v, bytes) != cudaSuccess) { cudaFree(c->k); c->k = NULL; return QTTS_E_OOM; }
    c->tokens = 0;
    c->capacity = capacity;
    return QTTS_OK;
}

static void kv_free(kv_cache* c)
{
    if (c->k) cudaFree(c->k);
    if (c->v) cudaFree(c->v);
    memset(c, 0, sizeof(*c));
}

/* ------------------------------------------------------------- 上下文结构 */
#define QTTS_PROMPT_CAP 1024   /* 最大 prompt 位置数 */
#define QTTS_TALKER_KV_CAP 2048
#define QTTS_PRED_KV_CAP 32

struct qtts_decode_ctx_s {
    qtts_model_t* model;
    qtts_gpu_t* gpu;    cublasHandle_t cublas;
    cudaStream_t stream;
    char error[1024];

    /* talker / predictor 共用的单 token 工作区（取两者较大者） */
    float* h;        /* 当前隐状态 [max_hidden] */
    float* hn;       /* 归一化中间缓冲 [max_hidden] */
    float* q;        /* [max(NH*D, NHp*D)] */
    float* k;        /* [max(NKV*D, NKVp*D)] */
    float* v;
    float* attn;     /* [max(NH*D, NHp*D)] */
    float* pout;     /* o_proj / down_proj 输出 [max_hidden] */
    float* gate;     /* [max_inter] */
    float* up;

    float* past_hidden;   /* talker 归一化后隐状态 [H]，predictor 的第一个位置 */
    float* codec_acc;     /* 16 组 codec embedding 求和 [H] */
    float* logits;        /* [max(vocab, pred_vocab)] */
    int* token;

    kv_cache talker_kv;
    kv_cache pred_kv;

    /* prompt 构造缓冲 */
    float* prompt_embeds; /* [QTTS_PROMPT_CAP, H] */
    float* tmp_a;         /* [QTTS_PROMPT_CAP, max(H,Th)] */
    float* tmp_b;
    float* specials;      /* [3, H] = tts_bos / tts_eos / tts_pad */

    int max_hidden;
    int max_inter;
    int max_vocab;
    int cur_token;        /* 当前帧的 codebook 0 */
    int prompt_pos;       /* prompt 占用的位置数 */
    int frame_index;      /* 已生成的帧序号 */

    /* 采样参数：temperature <= 0 走 greedy（逐 token 对齐测试用） */
    float temperature;
    int top_k;
    float top_p;
    uint64_t seed;
    uint64_t sample_step; /* 每次采样递增，用于派生确定性随机数 */

    /* 重复惩罚：seen 为已生成的 token0 掩码（[max_vocab] 字节） */
    float repetition_penalty;
    unsigned char* seen;
};

/* 每次采样前调用，派生与调用序号绑定的确定性种子。 */
static uint64_t next_seed(qtts_decode_ctx_t* ctx)
{
    ctx->sample_step += 1u;
    return ctx->seed + ctx->sample_step * 0x9E3779B97F4A7C15ULL;
}

/* ---------------------------------------------------------------- 内存分配 */
static qtts_status_t alloc_f32(float** p, size_t count)
{
    return cudaMalloc(p, count * sizeof(float)) == cudaSuccess ? QTTS_OK : QTTS_E_OOM;
}

qtts_status_t qtts_decode_ctx_create(qtts_decode_ctx_t** out,
                                     qtts_model_t* model, qtts_gpu_t* gpu)
{
    if (!out || !model || !gpu) return QTTS_E_INVALID_ARG;
    *out = NULL;

    qtts_decode_ctx_t* ctx = new (std::nothrow) qtts_decode_ctx_t();
    if (!ctx) return QTTS_E_OOM;
    memset(ctx, 0, sizeof(*ctx));
    ctx->model = model;
    ctx->gpu = gpu;
    /* 默认与上游 talker 一致：do_sample=True / top_k=50 / top_p=1.0 / T=0.9 */
    ctx->temperature = 0.9f;
    ctx->top_k = 50;
    ctx->top_p = 1.0f;
    ctx->seed = 2026u;
    ctx->repetition_penalty = 1.05f;

    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) { delete ctx; return QTTS_E_CUDA; }
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) { cublasDestroy(ctx->cublas); delete ctx; return QTTS_E_CUDA; }

    const qtts_model_cfg_t* mcfg = qtts_model_config(model);
    const qtts_talker_cfg_t* tc = &mcfg->talker;
    const qtts_talker_cfg_t* pc = &mcfg->predictor;

    ctx->max_hidden = tc->hidden_size > pc->hidden_size ? tc->hidden_size : pc->hidden_size;
    ctx->max_inter = tc->intermediate_size > pc->intermediate_size
                         ? tc->intermediate_size : pc->intermediate_size;
    ctx->max_vocab = tc->vocab_size > pc->vocab_size ? tc->vocab_size : pc->vocab_size;

    int H = tc->hidden_size;
    int Th = mcfg->text_hidden_size > 0 ? mcfg->text_hidden_size : H;
    int row_dim = H > Th ? H : Th;

    qtts_status_t st = QTTS_OK;
    if ((st = alloc_f32(&ctx->h, ctx->max_hidden)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->hn, ctx->max_hidden)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->q, tc->num_attention_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->k, tc->num_key_value_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->v, tc->num_key_value_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->attn, tc->num_attention_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->pout, ctx->max_hidden)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->gate, ctx->max_inter)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->up, ctx->max_inter)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->past_hidden, H)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->codec_acc, H)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->logits, ctx->max_vocab)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->prompt_embeds, (size_t)QTTS_PROMPT_CAP * H)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->tmp_a, (size_t)QTTS_PROMPT_CAP * row_dim)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->tmp_b, (size_t)QTTS_PROMPT_CAP * row_dim)) != QTTS_OK) goto fail;
    if ((st = alloc_f32(&ctx->specials, 3 * (size_t)H)) != QTTS_OK) goto fail;
    if (cudaMalloc(&ctx->token, sizeof(int)) != cudaSuccess) { st = QTTS_E_OOM; goto fail; }
    if (cudaMalloc(&ctx->seen, (size_t)ctx->max_vocab) != cudaSuccess) { st = QTTS_E_OOM; goto fail; }

    if ((st = kv_init(&ctx->talker_kv, tc->num_hidden_layers, QTTS_TALKER_KV_CAP,
                      tc->num_key_value_heads, tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = kv_init(&ctx->pred_kv, pc->num_hidden_layers, QTTS_PRED_KV_CAP,
                      pc->num_key_value_heads, pc->head_dim)) != QTTS_OK) goto fail;

    *out = ctx;
    return QTTS_OK;

fail:
    qtts_decode_ctx_destroy(ctx);
    return st;
}

void qtts_decode_set_sampling(qtts_decode_ctx_t* ctx, float temperature,
                              int top_k, float top_p, uint64_t seed)
{
    if (!ctx) return;
    ctx->temperature = temperature;
    ctx->top_k = top_k;
    ctx->top_p = top_p;
    ctx->seed = seed;
    ctx->sample_step = 0;
}

void qtts_decode_set_penalty(qtts_decode_ctx_t* ctx, float repetition_penalty)
{
    if (!ctx) return;
    ctx->repetition_penalty = (repetition_penalty > 0.0f) ? repetition_penalty : 1.0f;
}

void qtts_decode_ctx_destroy(qtts_decode_ctx_t* ctx){
    if (!ctx) return;
    kv_free(&ctx->talker_kv);
    kv_free(&ctx->pred_kv);
    cudaFree(ctx->h);
    cudaFree(ctx->hn);
    cudaFree(ctx->q);
    cudaFree(ctx->k);
    cudaFree(ctx->v);
    cudaFree(ctx->attn);
    cudaFree(ctx->pout);
    cudaFree(ctx->gate);
    cudaFree(ctx->up);
    cudaFree(ctx->past_hidden);
    cudaFree(ctx->codec_acc);
    cudaFree(ctx->logits);
    cudaFree(ctx->token);
    cudaFree(ctx->seen);
    cudaFree(ctx->prompt_embeds);
    cudaFree(ctx->tmp_a);
    cudaFree(ctx->tmp_b);
    cudaFree(ctx->specials);
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

const char* qtts_decode_last_error(qtts_decode_ctx_t* ctx)
{
    return ctx ? ctx->error : "invalid decode context";
}

/* 调试导出：设置环境变量 QTTS_DUMP_PROMPT / QTTS_DUMP_LOGITS 为文件路径时，
 * 把对应设备缓冲区落盘为 float32，用于与 Python 参考实现逐层对齐。 */
static void dbg_dump_f32(const char* env, const float* dptr, size_t n)
{
    const char* path = getenv(env);
    if (!path || !*path || !dptr || n == 0) return;
    float* host = (float*)malloc(n * sizeof(float));
    if (!host) return;
    if (cudaMemcpy(host, dptr, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
        FILE* f = fopen(path, "wb");
        if (f) { fwrite(host, sizeof(float), n, f); fclose(f); }
    }
    free(host);
}

/* ------------------------------------------------------- 单层 transformer */
/* 对单 token 跑一个 decoder 层。h 既是输入也是输出（残差累积）。
 * 与 Qwen3TTSDecoderLayer.forward 完全一致：两次残差加、QK RMSNorm、RoPE。 */
static qtts_status_t layer_forward(qtts_decode_ctx_t* ctx, const qtts_layer_t* L,
                                   const qtts_talker_cfg_t* c, int layer_idx,
                                   kv_cache* cache, int pos, float* h)
{
    const int H = c->hidden_size;
    const int D = c->head_dim;
    const int NH = c->num_attention_heads;
    const int NKV = c->num_key_value_heads;

    qtts_status_t st = qtts_gpu_rmsnorm(h, (const float*)L->input_norm.dptr, ctx->hn,
                                        1, H, c->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;

    linear(ctx->cublas, (const float*)L->q_proj.dptr, ctx->hn, ctx->q, 1, NH * D, H, ctx->stream);
    linear(ctx->cublas, (const float*)L->k_proj.dptr, ctx->hn, ctx->k, 1, NKV * D, H, ctx->stream);
    linear(ctx->cublas, (const float*)L->v_proj.dptr, ctx->hn, ctx->v, 1, NKV * D, H, ctx->stream);

    qtts_gpu_rmsnorm(ctx->q, (const float*)L->q_norm.dptr, ctx->q, NH, D,
                     c->rms_norm_eps, ctx->stream);
    qtts_gpu_rmsnorm(ctx->k, (const float*)L->k_norm.dptr, ctx->k, NKV, D,
                     c->rms_norm_eps, ctx->stream);

    qtts_gpu_rope_half_launch(ctx->q, ctx->k, D, NH, NKV, pos, c->rope_theta, ctx->stream);

    size_t kv_off = ((size_t)layer_idx * cache->capacity + (size_t)pos) * NKV * D;
    CUDA_CHECK(cudaMemcpyAsync((float*)cache->k + kv_off, ctx->k,
                               (size_t)NKV * D * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx->stream), "kv k");
    CUDA_CHECK(cudaMemcpyAsync((float*)cache->v + kv_off, ctx->v,
                               (size_t)NKV * D * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx->stream), "kv v");

    extern qtts_status_t qtts_gpu_gqa_decode(
        const float* q, const float* kcache, const float* vcache, float* out,
        int n_heads, int n_kv_heads, int head_dim, int cache_len,
        int layer_idx, int capacity, cudaStream_t stream);
    st = qtts_gpu_gqa_decode(ctx->q, cache->k, cache->v, ctx->attn,
                             NH, NKV, D, pos + 1, layer_idx, cache->capacity, ctx->stream);
    if (st != QTTS_OK) return st;

    linear(ctx->cublas, (const float*)L->o_proj.dptr, ctx->attn, ctx->pout, 1, H, NH * D, ctx->stream);
    qtts_gpu_add_inplace(h, ctx->pout, H, ctx->stream);

    st = qtts_gpu_rmsnorm(h, (const float*)L->post_norm.dptr, ctx->hn,
                          1, H, c->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;

    const int I = c->intermediate_size;
    linear(ctx->cublas, (const float*)L->gate_proj.dptr, ctx->hn, ctx->gate, 1, I, H, ctx->stream);
    linear(ctx->cublas, (const float*)L->up_proj.dptr, ctx->hn, ctx->up, 1, I, H, ctx->stream);
    qtts_kernel_swiglu_launch(ctx->gate, ctx->up, ctx->gate, I, ctx->stream);
    linear(ctx->cublas, (const float*)L->down_proj.dptr, ctx->gate, ctx->pout, 1, H, I, ctx->stream);
    qtts_gpu_add_inplace(h, ctx->pout, H, ctx->stream);
    return QTTS_OK;
}

/* 把一个 token 的 embedding 送进 ctx->h，再跑完整层栈。 */
static qtts_status_t stack_forward(qtts_decode_ctx_t* ctx, const qtts_talker_cfg_t* c,
                                   int n_layers, const qtts_layer_t* (*layer_at)(const qtts_model_t*, int),
                                   kv_cache* cache, int pos)
{
    for (int i = 0; i < n_layers; ++i) {
        const qtts_layer_t* L = layer_at(ctx->model, i);
        if (!L) return QTTS_E_MODEL;
        qtts_status_t st = layer_forward(ctx, L, c, i, cache, pos, ctx->h);
        if (st != QTTS_OK) return st;
    }
    return QTTS_OK;
}

static const qtts_layer_t* talker_layer_at(const qtts_model_t* m, int i)
{ return qtts_model_talker_layer(m, i); }

static const qtts_layer_t* pred_layer_at(const qtts_model_t* m, int i)
{ return qtts_model_predictor_layer(m, i); }

/* ------------------------------------------------------------ prompt 构造 */
/* 取 embedding 表若干行到 dst（行主序 [n, hidden]）。 */
static qtts_status_t gather_rows(qtts_decode_ctx_t* ctx, const qtts_device_tensor_t* table,
                                 int vocab, int hidden, const int* ids, int n, float* dst)
{
    for (int i = 0; i < n; ++i) {
        qtts_status_t st = qtts_gpu_copy_embedding_row((const float*)table->dptr, vocab,
                                                       hidden, ids[i],
                                                       dst + (size_t)i * hidden, ctx->stream);
        if (st != QTTS_OK) return st;
    }
    return QTTS_OK;
}

/* text_projection = fc2(silu(fc1(x) + b1)) + b2，x 为文本 embedding 行。 */
static qtts_status_t text_project(qtts_decode_ctx_t* ctx, const int* ids, int n, float* dst)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const int H = mcfg->talker.hidden_size;
    const int Th = mcfg->text_hidden_size > 0 ? mcfg->text_hidden_size : H;

    qtts_status_t st = gather_rows(ctx, qtts_model_text_embedding(ctx->model),
                                   mcfg->text_vocab_size, Th, ids, n, ctx->tmp_a);
    if (st != QTTS_OK) return st;

    linear(ctx->cublas, (const float*)qtts_model_text_proj_fc1_w(ctx->model)->dptr,
           ctx->tmp_a, ctx->tmp_b, n, Th, Th, ctx->stream);
    qtts_gpu_add_bias(ctx->tmp_b, (const float*)qtts_model_text_proj_fc1_b(ctx->model)->dptr,
                      n, Th, ctx->stream);
    qtts_gpu_silu_inplace(ctx->tmp_b, n * Th, ctx->stream);
    linear(ctx->cublas, (const float*)qtts_model_text_proj_fc2_w(ctx->model)->dptr,
           ctx->tmp_b, dst, n, H, Th, ctx->stream);
    qtts_gpu_add_bias(dst, (const float*)qtts_model_text_proj_fc2_b(ctx->model)->dptr,
                      n, H, ctx->stream);
    return QTTS_OK;
}

/* 单个 codec token 的 talker embedding 行。 */
static qtts_status_t codec_embed_row(qtts_decode_ctx_t* ctx, int token_id, float* dst)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    return qtts_gpu_copy_embedding_row((const float*)qtts_model_codec_embedding(ctx->model)->dptr,
                                       mcfg->talker.vocab_size, mcfg->talker.hidden_size,
                                       token_id, dst, ctx->stream);
}

qtts_status_t qtts_decode_build_prompt(qtts_decode_ctx_t* ctx,
                                       const int* ids, int n_ids,
                                       int language_id, int speaker_id,
                                       const float* speaker_embed,
                                       const int* instruct_ids, int n_instruct,
                                       const float** out_embeds, int* out_positions)
{
    if (!ctx || !ids || !out_embeds || !out_positions) return QTTS_E_INVALID_ARG;
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const int H = mcfg->talker.hidden_size;

    /* 模板：<im_start><assistant>\n | 正文 T 个 | <im_end>\n<im_start><assistant>\n */
    const int n_text = n_ids - 8;
    if (n_text <= 0) return QTTS_E_INVALID_ARG;

    /* codec 提示段：语义 token（language=None 时 3 个否则 4 个）
     * + 可选预置音色 1 个 + codec_pad 1 个 */
    const int has_lang = (language_id >= 0);
    const int has_spk = (speaker_id >= 0) || (speaker_embed != nullptr);
    const int segB = (has_lang ? 4 : 3) + (has_spk ? 1 : 0) + 1;
    const int n_ins = (instruct_ids && n_instruct > 0) ? n_instruct : 0;
    const int base_off = n_ins;             /* instruct 段之后的起始位置 */
    const int text_off = base_off + 3 + segB;   /* 正文段起始位置 */
    const int n_pos = text_off + (n_text + 1) + 1;
    if (n_pos > QTTS_PROMPT_CAP) return QTTS_E_INVALID_ARG;

    qtts_status_t st;
    /* specials = [tts_bos, tts_eos, tts_pad]，均经 text_projection */
    int sp_ids[3] = { mcfg->tts_bos_token_id, mcfg->tts_eos_token_id, mcfg->tts_pad_token_id };
    if ((st = text_project(ctx, sp_ids, 3, ctx->specials)) != QTTS_OK) return st;

    /* 0. instruct 段：纯 text_projection，不与任何 codec embedding 相加。
     *    对应上游 generate() 里的 talker_input_embeds[index].append(instruct 投影)。 */
    if (n_ins > 0) {
        if ((st = text_project(ctx, instruct_ids, n_ins, ctx->prompt_embeds)) != QTTS_OK) return st;
    }

    /* A. 角色前缀 3 个位置 */
    if ((st = text_project(ctx, ids, 3, ctx->prompt_embeds + (size_t)base_off * H)) != QTTS_OK) return st;

    /* B. codec 提示段：语义 token 与 tts 占位 embedding 相加 */
    {
        int cids[8];
        int n_sem = 0;
        if (has_lang) {
            cids[n_sem++] = mcfg->codec_think_id;
            cids[n_sem++] = mcfg->codec_think_bos_id;
            cids[n_sem++] = language_id;
            cids[n_sem++] = mcfg->codec_think_eos_id;
        } else {
            cids[n_sem++] = mcfg->codec_nothink_id;
            cids[n_sem++] = mcfg->codec_think_bos_id;
            cids[n_sem++] = mcfg->codec_think_eos_id;
        }
        if (has_spk) cids[n_sem++] = (speaker_id >= 0) ? speaker_id : 0;  /* 占位，x-vector 会覆盖 */
        cids[n_sem++] = mcfg->codec_pad_id;       /* 最后一个位置配 tts_bos */
        if ((st = gather_rows(ctx, qtts_model_codec_embedding(ctx->model),
                              mcfg->talker.vocab_size, H, cids, segB, ctx->tmp_a)) != QTTS_OK) return st;

        /* voice clone：speaker 位换成参考音频的 x-vector（host → device 覆盖） */
        if (speaker_embed && has_spk) {
            if (H != mcfg->speaker_enc_dim) {
                fprintf(stderr, "[qtts_decode] x-vector 维度 %d 与 talker 隐维度 %d 不一致\n",
                        mcfg->speaker_enc_dim, H);
                return QTTS_E_MODEL;
            }
            CUDA_CHECK(cudaMemcpyAsync(ctx->tmp_a + (size_t)(segB - 2) * H, speaker_embed,
                                       (size_t)H * sizeof(float),
                                       cudaMemcpyHostToDevice, ctx->stream), "spk xvec");
        }

        for (int i = 0; i < segB - 1; ++i)
            CUDA_CHECK(cudaMemcpyAsync(ctx->tmp_b + (size_t)i * H, ctx->specials + 2 * H,
                                       (size_t)H * sizeof(float),
                                       cudaMemcpyDeviceToDevice, ctx->stream), "pad copy");
        CUDA_CHECK(cudaMemcpyAsync(ctx->tmp_b + (size_t)(segB - 1) * H, ctx->specials,
                                   (size_t)H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "bos copy");
        qtts_gpu_add_inplace(ctx->tmp_a, ctx->tmp_b, segB * H, ctx->stream);
        CUDA_CHECK(cudaMemcpyAsync(ctx->prompt_embeds + (size_t)(base_off + 3) * H, ctx->tmp_a,
                                   (size_t)segB * H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "seg B");
    }

    /* C. 正文 T 个位置 + tts_eos 1 个，每个都叠加 codec_pad 的 embedding */
    {
        if ((st = text_project(ctx, ids + 3, n_text, ctx->tmp_a)) != QTTS_OK) return st;
        CUDA_CHECK(cudaMemcpyAsync(ctx->tmp_a + (size_t)n_text * H, ctx->specials + H,
                                   (size_t)H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "eos row");
        if ((st = codec_embed_row(ctx, mcfg->codec_pad_id, ctx->tmp_b)) != QTTS_OK) return st;
        for (int i = 0; i <= n_text; ++i)
            qtts_gpu_add_inplace(ctx->tmp_a + (size_t)i * H, ctx->tmp_b, H, ctx->stream);
        CUDA_CHECK(cudaMemcpyAsync(ctx->prompt_embeds + (size_t)text_off * H, ctx->tmp_a,
                                   (size_t)(n_text + 1) * H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "seg C");
    }

    /* D. 末位：tts_pad + codec_bos */
    {
        if ((st = codec_embed_row(ctx, mcfg->codec_bos_id, ctx->tmp_a)) != QTTS_OK) return st;
        qtts_gpu_add_inplace(ctx->tmp_a, ctx->specials + 2 * H, H, ctx->stream);
        CUDA_CHECK(cudaMemcpyAsync(ctx->prompt_embeds + (size_t)(n_pos - 1) * H, ctx->tmp_a,
                                   (size_t)H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "seg D");
    }

    *out_embeds = ctx->prompt_embeds;
    *out_positions = n_pos;
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "prompt sync");
    dbg_dump_f32("QTTS_DUMP_PROMPT", ctx->prompt_embeds, (size_t)n_pos * H);
    return QTTS_OK;
}

/* ------------------------------------------------------------- prefill */
qtts_status_t qtts_decode_prefill(qtts_decode_ctx_t* ctx, const float* device_embeds,
                                  int n_positions, int* out_first_token)
{
    if (!ctx || !device_embeds || !out_first_token || n_positions <= 0) return QTTS_E_INVALID_ARG;
    if (n_positions > ctx->talker_kv.capacity) return QTTS_E_INVALID_ARG;

    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_talker_cfg_t* tc = &mcfg->talker;
    const int H = tc->hidden_size;

    for (int pos = 0; pos < n_positions; ++pos) {
        CUDA_CHECK(cudaMemcpyAsync(ctx->h, device_embeds + (size_t)pos * H,
                                   (size_t)H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "prompt row");
        qtts_status_t st = stack_forward(ctx, tc, tc->num_hidden_layers, talker_layer_at,
                                         &ctx->talker_kv, pos);
        if (st != QTTS_OK) return st;
    }
    ctx->talker_kv.tokens = n_positions;
    ctx->prompt_pos = n_positions;
    ctx->frame_index = 0;
    /* 重复惩罚只统计本次生成产生的 token，prefill 前清空历史掩码 */
    CUDA_CHECK(cudaMemsetAsync(ctx->seen, 0, (size_t)ctx->max_vocab, ctx->stream), "seen reset");

    qtts_status_t st = qtts_gpu_rmsnorm(ctx->h,
        (const float*)qtts_model_talker_norm(ctx->model)->dptr, ctx->past_hidden,
        1, H, tc->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;
    linear(ctx->cublas, (const float*)qtts_model_codec_head(ctx->model)->dptr,
           ctx->past_hidden, ctx->logits, 1, tc->vocab_size, H, ctx->stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "logits sync");
    dbg_dump_f32("QTTS_DUMP_LOGITS", ctx->logits, (size_t)tc->vocab_size);
    dbg_dump_f32("QTTS_DUMP_PAST", ctx->past_hidden, (size_t)H);
    /* talker 侧：重复惩罚 → 屏蔽词表尾部 1024 个非音频 id（保留 eos）→ 采样 */
    qtts_gpu_rep_penalty(ctx->logits, tc->vocab_size, ctx->seen,
                         ctx->repetition_penalty, ctx->stream);
    qtts_gpu_suppress(ctx->logits, tc->vocab_size, tc->vocab_size - 1024,
                      mcfg->codec_eos_token_id, ctx->stream);
    st = qtts_gpu_sample(ctx->logits, tc->vocab_size, ctx->temperature, ctx->top_k,
                         ctx->top_p, next_seed(ctx), ctx->token, ctx->stream);
    if (st != QTTS_OK) return st;
    CUDA_CHECK(cudaMemcpyAsync(&ctx->cur_token, ctx->token, sizeof(int),
                               cudaMemcpyDeviceToHost, ctx->stream), "read token");
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "prefill sync");
    qtts_gpu_mark_seen(ctx->seen, ctx->cur_token, ctx->stream);
    *out_first_token = ctx->cur_token;
    return QTTS_OK;
}

/* --------------------------------------------------------- predictor 单步 */
/* 在预测器 KV cache 的 pos 位置跑一个 token，返回 codebook 输出。 */
static qtts_status_t pred_step(qtts_decode_ctx_t* ctx, const float* input_row,
                               int pos, int lm_head_index, int* out_code)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_talker_cfg_t* pc = &mcfg->predictor;
    const int Hp = pc->hidden_size;

    CUDA_CHECK(cudaMemcpyAsync(ctx->h, input_row, (size_t)Hp * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx->stream), "pred input");
    qtts_status_t st = stack_forward(ctx, pc, pc->num_hidden_layers, pred_layer_at,
                                     &ctx->pred_kv, pos);
    if (st != QTTS_OK) return st;

    st = qtts_gpu_rmsnorm(ctx->h, (const float*)qtts_model_predictor_norm(ctx->model)->dptr,
                          ctx->hn, 1, Hp, pc->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;

    const qtts_device_tensor_t* lm = qtts_model_predictor_lm_head(ctx->model, lm_head_index);
    if (!lm) return QTTS_E_MODEL;
    linear(ctx->cublas, (const float*)lm->dptr, ctx->hn, ctx->logits, 1, pc->vocab_size, Hp, ctx->stream);
    /* 预测器词表 2048 全部是合法 codec 码，不做屏蔽 */
    st = qtts_gpu_sample(ctx->logits, pc->vocab_size, ctx->temperature, ctx->top_k,
                         ctx->top_p, next_seed(ctx), ctx->token, ctx->stream);
    if (st != QTTS_OK) return st;
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "pred sync");
    CUDA_CHECK(cudaMemcpy(out_code, ctx->token, sizeof(int), cudaMemcpyDeviceToHost), "read code");
    return QTTS_OK;
}

/* 把 row 经 small_to_mtp_projection 投到预测器隐维度。 */
static qtts_status_t small_to_pred(qtts_decode_ctx_t* ctx, const float* src, float* dst)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const int H = mcfg->talker.hidden_size;
    const int Hp = mcfg->predictor.hidden_size;
    linear(ctx->cublas, (const float*)qtts_model_small_to_mtp_w(ctx->model)->dptr,
           src, dst, 1, Hp, H, ctx->stream);
    qtts_gpu_add_bias(dst, (const float*)qtts_model_small_to_mtp_b(ctx->model)->dptr,
                      1, Hp, ctx->stream);
    return QTTS_OK;
}

/* --------------------------------------------------------------- 一帧生成 */
qtts_status_t qtts_decode_frame(qtts_decode_ctx_t* ctx, int* out_codes, int n_groups)
{
    if (!ctx || !out_codes) return QTTS_E_INVALID_ARG;
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_talker_cfg_t* tc = &mcfg->talker;
    const qtts_talker_cfg_t* pc = &mcfg->predictor;
    const int H = tc->hidden_size;
    const int Hp = pc->hidden_size;
    if (n_groups > QTTS_MAX_CODE_GROUPS) n_groups = QTTS_MAX_CODE_GROUPS;

    out_codes[0] = ctx->cur_token;

    /* 预测器 prefill：位置 0 = talker 末位归一化隐状态，位置 1 = 当前 token 的 embedding。
     * 两者都要过 small_to_mtp_projection。 */
    qtts_status_t st = codec_embed_row(ctx, ctx->cur_token, ctx->tmp_a);
    if (st != QTTS_OK) return st;
    if ((st = small_to_pred(ctx, ctx->past_hidden, ctx->tmp_b)) != QTTS_OK) return st;
    if ((st = small_to_pred(ctx, ctx->tmp_a, ctx->tmp_b + Hp)) != QTTS_OK) return st;

    ctx->pred_kv.tokens = 0;
    int code = 0;
    if ((st = pred_step(ctx, ctx->tmp_b, 0, 0, &code)) != QTTS_OK) return st;
    if ((st = pred_step(ctx, ctx->tmp_b + Hp, 1, 0, &code)) != QTTS_OK) return st;
    out_codes[1] = code;

    /* codec embedding 累加：talker 的 codec_embedding(code0) + 预测器 codebook g 的 embedding */
    if ((st = codec_embed_row(ctx, out_codes[0], ctx->codec_acc)) != QTTS_OK) return st;
    {
        const qtts_device_tensor_t* e0 = qtts_model_predictor_codec_embedding(ctx->model, 0);
        if (!e0) return QTTS_E_MODEL;
        if ((st = qtts_gpu_copy_embedding_row((const float*)e0->dptr, pc->vocab_size, H,
                                              out_codes[1], ctx->tmp_a, ctx->stream)) != QTTS_OK) return st;
        qtts_gpu_add_inplace(ctx->codec_acc, ctx->tmp_a, H, ctx->stream);
    }

    for (int g = 1; g < n_groups - 1; ++g) {
        const qtts_device_tensor_t* eg = qtts_model_predictor_codec_embedding(ctx->model, g - 1);
        if (!eg) return QTTS_E_MODEL;
        if ((st = qtts_gpu_copy_embedding_row((const float*)eg->dptr, pc->vocab_size, H,
                                              out_codes[g], ctx->tmp_a, ctx->stream)) != QTTS_OK) return st;
        if ((st = small_to_pred(ctx, ctx->tmp_a, ctx->tmp_b)) != QTTS_OK) return st;
        if ((st = pred_step(ctx, ctx->tmp_b, g + 1, g, &code)) != QTTS_OK) return st;
        out_codes[g + 1] = code;

        const qtts_device_tensor_t* en = qtts_model_predictor_codec_embedding(ctx->model, g);
        if (!en) return QTTS_E_MODEL;
        if ((st = qtts_gpu_copy_embedding_row((const float*)en->dptr, pc->vocab_size, H,
                                              code, ctx->tmp_a, ctx->stream)) != QTTS_OK) return st;
        qtts_gpu_add_inplace(ctx->codec_acc, ctx->tmp_a, H, ctx->stream);
    }

    /* talker 下一步输入 = 16 组 embedding 求和 + tts_pad（non_streaming_mode） */
    qtts_gpu_add_inplace(ctx->codec_acc, ctx->specials + 2 * H, H, ctx->stream);

    const int pos = ctx->prompt_pos + ctx->frame_index;
    if (pos >= ctx->talker_kv.capacity) return QTTS_E_INVALID_ARG;
    CUDA_CHECK(cudaMemcpyAsync(ctx->h, ctx->codec_acc, (size_t)H * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx->stream), "talker input");
    if ((st = stack_forward(ctx, tc, tc->num_hidden_layers, talker_layer_at,
                            &ctx->talker_kv, pos)) != QTTS_OK) return st;
    ctx->talker_kv.tokens = pos + 1;
    ++ctx->frame_index;

    st = qtts_gpu_rmsnorm(ctx->h, (const float*)qtts_model_talker_norm(ctx->model)->dptr,
                          ctx->past_hidden, 1, H, tc->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;
    linear(ctx->cublas, (const float*)qtts_model_codec_head(ctx->model)->dptr,
           ctx->past_hidden, ctx->logits, 1, tc->vocab_size, H, ctx->stream);
    qtts_gpu_rep_penalty(ctx->logits, tc->vocab_size, ctx->seen,
                         ctx->repetition_penalty, ctx->stream);
    qtts_gpu_suppress(ctx->logits, tc->vocab_size, tc->vocab_size - 1024,
                      mcfg->codec_eos_token_id, ctx->stream);
    st = qtts_gpu_sample(ctx->logits, tc->vocab_size, ctx->temperature, ctx->top_k,
                         ctx->top_p, next_seed(ctx), ctx->token, ctx->stream);
    if (st != QTTS_OK) return st;
    CUDA_CHECK(cudaMemcpyAsync(&ctx->cur_token, ctx->token, sizeof(int),
                               cudaMemcpyDeviceToHost, ctx->stream), "next token");
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "frame sync");
    qtts_gpu_mark_seen(ctx->seen, ctx->cur_token, ctx->stream);
    return QTTS_OK;
}
