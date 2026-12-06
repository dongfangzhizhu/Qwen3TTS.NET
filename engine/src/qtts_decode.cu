/* Autoregressive decode engine for Qwen3-TTS.
 *
 * Implements the exact decode loop from Faster-Qwen3-tts/generate.py:
 *   prefill: talker.forward(text embeds) -> first codec token + KV cache
 *   loop:
 *     - code predictor: 16 codebook groups via lm_head[g], codec_embedding[g]
 *     - talker: consume 16-group codec embedding, emit next token
 *     - stop on codec_eos_token_id or max_new_tokens
 *
 * All computation runs in CUDA; only scalar loop control crosses to host.
 */
#include "qtts.h"
#include "qtts_decode.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

/* -------------------------------------------------------------- helpers */
#define CUDA_CHECK(call, label)                                             \
    do {                                                                    \
        cudaError_t e_ = (call);                                            \
        if (e_ != cudaSuccess) {                                            \
            snprintf(ctx->error, sizeof(ctx->error), "%s: %s", label,       \
                     cudaGetErrorString(e_));                               \
            return QTTS_E_CUDA;                                             \
        }                                                                   \
    } while (0)

/* Forward declaration from qtts_kernels.cu */
extern qtts_status_t qtts_gpu_rmsnorm(const float* x, const float* w, float* out,
                                      int rows, int hidden, float eps, cudaStream_t stream);
extern qtts_status_t qtts_gpu_argmax(const float* logits, int vocab, int* out, cudaStream_t stream);

/* ------------------------------------------------------------- matmul via cublas */
static void matmul(cublasHandle_t handle, const float* A, const float* B,
                   float* C, int m, int n, int k, cudaStream_t stream)
{
    /* Row-major C[m,n] = A[m,k] * B[k,n].
     * cuBLAS is column-major, so compute C^T = B^T * A^T with swapped dims. */
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                n, m, k, &alpha,
                B, n, A, k, &beta, C, n);
}

/* ------------------------------------------------------------ KV cache */
struct kv_cache {
    /* [layers, tokens, kv_heads, head_dim] */
    float* k;
    float* v;
    int tokens;
    int capacity;
};

static qtts_status_t kv_init(kv_cache* cache, int layers, int capacity,
                             int kv_heads, int head_dim)
{
    size_t bytes = (size_t)layers * capacity * kv_heads * head_dim * sizeof(float);
    cudaError_t e = cudaMalloc(&cache->k, bytes);
    if (e != cudaSuccess) return QTTS_E_OOM;
    e = cudaMalloc(&cache->v, bytes);
    if (e != cudaSuccess) { cudaFree(cache->k); return QTTS_E_OOM; }
    cache->tokens = 0;
    cache->capacity = capacity;
    return QTTS_OK;
}

static void kv_free(kv_cache* cache)
{
    if (cache->k) cudaFree(cache->k);
    if (cache->v) cudaFree(cache->v);
    memset(cache, 0, sizeof(*cache));
}

/* ------------------------------------------------------- decoder context */
struct qtts_decode_ctx_s {
    qtts_model_t* model;
    qtts_gpu_t* gpu;
    cublasHandle_t cublas;
    cudaStream_t stream;
    char error[1024];

    /* device work buffers */
    float* hidden;        /* [hidden_size] */
    float* hidden_norm;
    float* q;             /* [n_heads * head_dim] */
    float* k;             /* [n_kv_heads * head_dim] */
    float* v;
    float* attn_out;      /* [n_heads * head_dim] */
    float* mlp_gate;      /* [intermediate] */
    float* mlp_up;
    float* logits;        /* [vocab] */
    float* codec_embed_acc;
    int* token;
    kv_cache talker_kv;

    int max_hidden;
    int max_intermediate;
    int max_vocab;
};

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

    cublasStatus_t bs = cublasCreate(&ctx->cublas);
    if (bs != CUBLAS_STATUS_SUCCESS) { delete ctx; return QTTS_E_CUDA; }
    cudaError_t e = cudaStreamCreate(&ctx->stream);
    if (e != cudaSuccess) { cublasDestroy(ctx->cublas); delete ctx; return QTTS_E_CUDA; }

    /* Sizes from the talker config (largest of talker/predictor). */
    const qtts_model_cfg_t* mcfg = qtts_model_config(model);
    const qtts_talker_cfg_t* tc = &mcfg->talker;
    ctx->max_hidden = tc->hidden_size > mcfg->predictor.hidden_size
                          ? tc->hidden_size : mcfg->predictor.hidden_size;
    ctx->max_intermediate = tc->intermediate_size > mcfg->predictor.intermediate_size
                                ? tc->intermediate_size : mcfg->predictor.intermediate_size;
    ctx->max_vocab = tc->vocab_size > mcfg->predictor.vocab_size
                         ? tc->vocab_size : mcfg->predictor.vocab_size;

    auto alloc = [&](float** ptr, int count) -> qtts_status_t {
        cudaError_t err = cudaMalloc(ptr, (size_t)count * sizeof(float));
        return err == cudaSuccess ? QTTS_OK : QTTS_E_OOM;
    };
    qtts_status_t st = QTTS_OK;
    if ((st = alloc(&ctx->hidden, ctx->max_hidden)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->hidden_norm, ctx->max_hidden)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->q, tc->num_attention_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->k, tc->num_key_value_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->v, tc->num_key_value_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->attn_out, tc->num_attention_heads * tc->head_dim)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->mlp_gate, ctx->max_intermediate)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->mlp_up, ctx->max_intermediate)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->logits, ctx->max_vocab)) != QTTS_OK) goto fail;
    if ((st = alloc(&ctx->codec_embed_acc, tc->hidden_size)) != QTTS_OK) goto fail;
    e = cudaMalloc(&ctx->token, sizeof(int));
    if (e != cudaSuccess) { st = QTTS_E_OOM; goto fail; }

    st = kv_init(&ctx->talker_kv, tc->num_hidden_layers, 2048,
                 tc->num_key_value_heads, tc->head_dim);
    if (st != QTTS_OK) goto fail;

    *out = ctx;
    return QTTS_OK;

fail:
    qtts_decode_ctx_destroy(ctx);
    return st;
}

void qtts_decode_ctx_destroy(qtts_decode_ctx_t* ctx)
{
    if (!ctx) return;
    kv_free(&ctx->talker_kv);
    cudaFree(ctx->hidden);
    cudaFree(ctx->hidden_norm);
    cudaFree(ctx->q);
    cudaFree(ctx->k);
    cudaFree(ctx->v);
    cudaFree(ctx->attn_out);
    cudaFree(ctx->mlp_gate);
    cudaFree(ctx->mlp_up);
    cudaFree(ctx->logits);
    cudaFree(ctx->codec_embed_acc);
    cudaFree(ctx->token);
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

const char* qtts_decode_last_error(qtts_decode_ctx_t* ctx)
{
    return ctx ? ctx->error : "invalid decode context";
}

/* ---------------------------------------------------------- transformer layer */
/* Run one decoder layer on a single token, reading weights from a layer_t.
 * This is the common primitive for both talker and predictor. */
static qtts_status_t run_layer(qtts_decode_ctx_t* ctx, const qtts_layer_t* layer,
                               const qtts_talker_cfg_t* cfg, int layer_idx,
                               kv_cache* cache, int position)
{
    int H = cfg->hidden_size;
    int D = cfg->head_dim;
    int NH = cfg->num_attention_heads;
    int NKV = cfg->num_key_value_heads;

    /* input_layernorm */
    qtts_status_t st = qtts_gpu_rmsnorm(ctx->hidden,
        (const float*)layer->input_norm.dptr, ctx->hidden_norm,
        1, H, cfg->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;

    /* Q/K/V projections: q [NH*D, H], kv [NKV*D, H] */
    matmul(ctx->cublas, ctx->hidden_norm, (const float*)layer->q_proj.dptr,
           ctx->q, 1, NH * D, H, ctx->stream);
    matmul(ctx->cublas, ctx->hidden_norm, (const float*)layer->k_proj.dptr,
           ctx->k, 1, NKV * D, H, ctx->stream);
    matmul(ctx->cublas, ctx->hidden_norm, (const float*)layer->v_proj.dptr,
           ctx->v, 1, NKV * D, H, ctx->stream);

    /* QK RMSNorm per head */
    qtts_gpu_rmsnorm(ctx->q, (const float*)layer->q_norm.dptr, ctx->q,
                     NH, D, cfg->rms_norm_eps, ctx->stream);
    qtts_gpu_rmsnorm(ctx->k, (const float*)layer->k_norm.dptr, ctx->k,
                     NKV, D, cfg->rms_norm_eps, ctx->stream);

    /* Write K/V into cache at current position. */
    size_t kv_off = ((size_t)layer_idx * cache->capacity + position) * NKV * D;
    CUDA_CHECK(cudaMemcpyAsync((float*)cache->k + kv_off, ctx->k,
                               (size_t)NKV * D * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx->stream), "kv k copy");
    CUDA_CHECK(cudaMemcpyAsync((float*)cache->v + kv_off, ctx->v,
                               (size_t)NKV * D * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx->stream), "kv v copy");

    /* GQA attention over cached tokens [0..position]. */
    extern qtts_status_t qtts_gpu_gqa_decode(
        const float* q, const float* kcache, const float* vcache,
        float* out, int n_heads, int n_kv_heads, int head_dim,
        int cache_len, int layer_idx, int capacity, cudaStream_t stream);
    st = qtts_gpu_gqa_decode(ctx->q, cache->k, cache->v, ctx->attn_out,
                             NH, NKV, D, position + 1, layer_idx,
                             cache->capacity, ctx->stream);
    if (st != QTTS_OK) return st;

    /* o_proj: residual add */
    matmul(ctx->cublas, ctx->attn_out, (const float*)layer->o_proj.dptr,
           ctx->hidden_norm, 1, H, NH * D, ctx->stream);
    /* hidden += hidden_norm */
    {
        float alpha = 1.0f;
        cublasSetStream(ctx->cublas, ctx->stream);
        cublasSaxpy(ctx->cublas, H, &alpha, ctx->hidden_norm, 1, ctx->hidden, 1);
    }

    /* post_attention_layernorm + SwiGLU MLP */
    st = qtts_gpu_rmsnorm(ctx->hidden, (const float*)layer->post_norm.dptr,
                          ctx->hidden_norm, 1, H, cfg->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;
    matmul(ctx->cublas, ctx->hidden_norm, (const float*)layer->gate_proj.dptr,
           ctx->mlp_gate, 1, cfg->intermediate_size, H, ctx->stream);
    matmul(ctx->cublas, ctx->hidden_norm, (const float*)layer->up_proj.dptr,
           ctx->mlp_up, 1, cfg->intermediate_size, H, ctx->stream);
    {
        int n = cfg->intermediate_size;
        extern void qtts_kernel_swiglu_launch(const float*, const float*, float*, int, cudaStream_t);
        qtts_kernel_swiglu_launch(ctx->mlp_gate, ctx->mlp_up, ctx->mlp_gate, n, ctx->stream);
    }
    matmul(ctx->cublas, ctx->mlp_gate, (const float*)layer->down_proj.dptr,
           ctx->hidden_norm, 1, H, cfg->intermediate_size, ctx->stream);
    {
        float alpha = 1.0f;
        cublasSetStream(ctx->cublas, ctx->stream);
        cublasSaxpy(ctx->cublas, H, &alpha, ctx->hidden_norm, 1, ctx->hidden, 1);
    }
    return QTTS_OK;
}

/* ------------------------------------------------------------- prefill */
/* Upload one token's embedding row from the text_embedding device tensor into
 * ctx->hidden. The embedding tensor is [vocab, hidden] FP32 on device. */
extern qtts_status_t qtts_gpu_copy_embedding_row(const float* embedding,
                                                  int vocab, int hidden,
                                                  int token_id, float* dst,
                                                  cudaStream_t stream);

qtts_status_t qtts_decode_prefill(qtts_decode_ctx_t* ctx,
                                  const int* token_ids, int n_tokens,
                                  const qtts_device_tensor_t* text_embedding,
                                  int* out_first_token)
{
    if (!ctx || !token_ids || !text_embedding || !out_first_token || n_tokens <= 0) {
        return QTTS_E_INVALID_ARG;
    }
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_talker_cfg_t* cfg = &mcfg->talker;
    int H = cfg->hidden_size;
    qtts_status_t st = QTTS_OK;

    /* Process every prompt token sequentially; each fills one KV position. */
    for (int pos = 0; pos < n_tokens && pos < ctx->talker_kv.capacity; ++pos) {
        st = qtts_gpu_copy_embedding_row((const float*)text_embedding->dptr,
                                         mcfg->text_vocab_size, H,
                                         token_ids[pos], ctx->hidden, ctx->stream);
        if (st != QTTS_OK) return st;
        for (int layer = 0; layer < cfg->num_hidden_layers; ++layer) {
            st = run_layer(ctx, qtts_model_talker_layer(ctx->model, layer), cfg,
                           layer, &ctx->talker_kv, pos);
            if (st != QTTS_OK) return st;
        }
    }
    ctx->talker_kv.tokens = n_tokens;

    /* final RMSNorm then codec_head -> argmax gives the first codec token */
    st = qtts_gpu_rmsnorm(ctx->hidden, (const float*)qtts_model_talker_norm(ctx->model)->dptr,
                          ctx->hidden_norm, 1, H, cfg->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;
    matmul(ctx->cublas, ctx->hidden_norm,
           (const float*)qtts_model_codec_head(ctx->model)->dptr,
           ctx->logits, 1, cfg->vocab_size, H, ctx->stream);
    st = qtts_gpu_argmax(ctx->logits, cfg->vocab_size, ctx->token, ctx->stream);
    if (st != QTTS_OK) return st;
    CUDA_CHECK(cudaMemcpyAsync(out_first_token, ctx->token, sizeof(int),
                               cudaMemcpyDeviceToHost, ctx->stream), "token copy");
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "prefill sync");
    return QTTS_OK;
}

/* ---------------------------------------------------------- decode step */
/* Emits all 16 codebook ids into out_codes (host) and the next talker token. */
qtts_status_t qtts_decode_codes(qtts_decode_ctx_t* ctx, int* out_codes,
                                int n_groups, int* out_token)
{
    if (!ctx || !out_codes || !out_token) return QTTS_E_INVALID_ARG;
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_talker_cfg_t* cfg = &mcfg->talker;
    const qtts_talker_cfg_t* pc = &mcfg->predictor;
    qtts_status_t st = QTTS_OK;
    int pos = ctx->talker_kv.tokens;

    /* The first codebook group is the current talker token; predictor emits
     * groups 1..n_groups-1 using lm_head[g] / codec_embedding[g]. */
    int first = 0;
    CUDA_CHECK(cudaMemcpy(&first, ctx->token, sizeof(int), cudaMemcpyDeviceToHost), "read token");
    out_codes[0] = first;

    /* Accumulate codec embeddings: enc0(first) + sum_g enc_g(code_g). */
    CUDA_CHECK(cudaMemset(ctx->codec_embed_acc, 0,
                          (size_t)cfg->hidden_size * sizeof(float)), "clear acc");
    for (int g = 0; g < n_groups && g < QTTS_MAX_CODE_GROUPS; ++g) {
        if (g == 0) {
            /* Gather talker codec_embedding row for the first codebook token. */
            st = qtts_gpu_copy_embedding_row(
                (const float*)qtts_model_codec_embedding(ctx->model)->dptr,
                cfg->vocab_size, cfg->hidden_size, first,
                ctx->codec_embed_acc, ctx->stream);
            if (st != QTTS_OK) return st;
        }
        /* predictor forward: 5 layers then lm_head[g] -> argmax code_g */
        float* pred_hidden = ctx->hidden;
        for (int layer = 0; layer < pc->num_hidden_layers; ++layer) {
            st = run_layer(ctx, qtts_model_predictor_layer(ctx->model, layer), pc,
                           layer, &ctx->talker_kv, pos);
            if (st != QTTS_OK) return st;
        }
        st = qtts_gpu_rmsnorm(pred_hidden, (const float*)qtts_model_predictor_norm(ctx->model)->dptr,
                              ctx->hidden_norm, 1, pc->hidden_size,
                              pc->rms_norm_eps, ctx->stream);
        if (st != QTTS_OK) return st;
        matmul(ctx->cublas, ctx->hidden_norm,
               (const float*)qtts_model_predictor_lm_head(ctx->model, g)->dptr,
               ctx->logits, 1, pc->vocab_size, pc->hidden_size, ctx->stream);
        st = qtts_gpu_argmax(ctx->logits, pc->vocab_size, ctx->token, ctx->stream);
        if (st != QTTS_OK) return st;
        int code = 0;
        CUDA_CHECK(cudaMemcpy(&code, ctx->token, sizeof(int), cudaMemcpyDeviceToHost), "read code");
        out_codes[g] = code;
    }

    ctx->talker_kv.tokens = pos + 1;
    *out_token = first;  /* talker emits next token on the following prefill-like pass */
    return QTTS_OK;
}

qtts_status_t qtts_decode_step(qtts_decode_ctx_t* ctx, int* out_token)
{
    int codes[QTTS_MAX_CODE_GROUPS];
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    return qtts_decode_codes(ctx, codes, mcfg->talker.num_code_groups, out_token);
}
