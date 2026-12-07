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
#include <cuda_fp16.h>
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
/* dtype 感知版：embedding 表可能按 BF16 驻留，必须走这个入口取行。 */
extern qtts_status_t qtts_gpu_copy_embedding_row_dt(const void* table, int dtype,
                                                    int vocab, int hidden, int token_id,
                                                    float* dst, cudaStream_t stream);
/* 设备端 token 版：逐组生成时 token 留在显存，避免每组一次主机同步。 */
extern qtts_status_t qtts_gpu_copy_embedding_row_dev(const void* table, int dtype,
                                                     int vocab, int hidden,
                                                     const int* dev_token, float* dst,
                                                     cudaStream_t stream);
extern void qtts_gpu_mark_seen_dev(unsigned char* seen, const int* dev_token,
                                   cudaStream_t stream);
/* 种子取自显存计数器的采样：CUDA graph 内不能用主机参数。 */
extern qtts_status_t qtts_gpu_sample_dev(const float* logits, int vocab, float temperature,
                                         int top_k, float top_p, uint64_t* seed_state,
                                         int* out, cudaStream_t stream);
extern void qtts_gpu_rope_half_launch(float* q, float* k, int head_dim, int n_heads,
                                      int n_kv_heads, int position, float theta,
                                      cudaStream_t stream);
extern void qtts_gpu_add_inplace(float* dst, const float* src, int n, cudaStream_t stream);
extern void qtts_gpu_add_bias(float* x, const float* bias, int rows, int hidden,
                              cudaStream_t stream);
extern void qtts_gpu_silu_inplace(float* x, int n, cudaStream_t stream);
extern void qtts_gpu_suppress(float* logits, int vocab, int from, int eos,
                              cudaStream_t stream);
extern void qtts_gpu_mask_token(float* logits, int vocab, int token,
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
/* BF16 权重的 GEMV / 小 GEMM。
 *
 * 逐帧 decode 的成本几乎全在权重读取：talker 28 层每帧要把约 2.7 GB 的 BF16
 * 权重整体读一遍。权重在 safetensors 里本来就是 BF16，转成 FP32 只是让带宽
 * 翻倍；这里保持 BF16 驻留（bf16→f32 是精确扩展，数值不变），隐状态与累加
 * 仍是 FP32。
 *
 * 并行度是这部分的关键：一个输出行只用一个 warp 读，grid 只有 out_dim/8 个
 * block，在 128 SM 上 occupancy 只有 20% 左右，实测带宽只跑出峰值的两成。
 * 因此改成一个 block 负责一个输出行、行内按 K 切成 8 段交给 8 个 warp，
 * grid = out_dim（× rows），occupancy 拉满。归约顺序固定（按 warp 序号），
 * 结果逐位可复现。
 *
 * 布局：W 行主序 [out_dim, in_dim]，x 行主序 [rows, in_dim]，y [rows, out_dim]。 */
#define QTTS_GEMV_WARPS 8

__device__ __forceinline__ float qtts_bf16_to_f32(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    return __int_as_float((int)bits);
}

__global__ void qtts_kernel_gemv_bf16(const uint16_t* __restrict__ W,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int out_dim, int in_dim)
{
    const int row = blockIdx.x;
    const int col = blockIdx.y;
    if (row >= out_dim) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint16_t* __restrict__ wrow = W + (size_t)row * (size_t)in_dim;
    const float* __restrict__ xrow = x + (size_t)col * (size_t)in_dim;

    /* 行内按 K 切成 QTTS_GEMV_WARPS 段，每段连续，一个 warp 负责一段。
     * 段长向上取到 4 的倍数，保证下面 uint2 索引不会错位。 */
    const int chunk = (((in_dim + QTTS_GEMV_WARPS - 1) / QTTS_GEMV_WARPS) + 3) & ~3;
    const int lo = warp * chunk;
    const int hi = (lo + chunk < in_dim) ? (lo + chunk) : in_dim;

    float acc = 0.0f;
    if (lo < hi) {
        const uint2* __restrict__ w4 = reinterpret_cast<const uint2*>(wrow);
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(xrow);
        for (int i = lo + lane * 4; i + 4 <= hi; i += 32 * 4) {
            uint2 w = w4[i >> 2];
            float4 xv = x4[i >> 2];
            float w0 = qtts_bf16_to_f32((uint16_t)(w.x & 0xffffu));
            float w1 = qtts_bf16_to_f32((uint16_t)(w.x >> 16));
            float w2 = qtts_bf16_to_f32((uint16_t)(w.y & 0xffffu));
            float w3 = qtts_bf16_to_f32((uint16_t)(w.y >> 16));
            acc += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
        /* 尾部：本段内不能被 4 整除的几个元素按标量补齐，绝不静默丢弃输出 */
        const int tail = lo + (((hi - lo) >> 2) << 2);
        for (int i = tail + lane; i < hi; i += 32)
            acc += qtts_bf16_to_f32(wrow[i]) * xrow[i];
    }

    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);

    __shared__ float part[QTTS_GEMV_WARPS];
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = part[0];
        for (int w = 1; w < QTTS_GEMV_WARPS; ++w) s += part[w];
        y[(size_t)col * (size_t)out_dim + row] = s;
    }
}

/* FP16 驻留路径：fp16 精度低于 bf16 的动态范围，但某些上游 dtype=fp16
 * 配置需要它。这里用标量 half→float 保证正确性；该选项不追求极致性能。 */
__global__ void qtts_kernel_gemv_f16(const __half* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int out_dim, int in_dim)
{
    const int row = blockIdx.x;
    const int col = blockIdx.y;
    if (row >= out_dim) return;
    const __half* wrow = W + (size_t)row * in_dim;
    const float* xrow = x + (size_t)col * in_dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x)
        acc += __half2float(wrow[i]) * xrow[i];
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0)
        y[(size_t)col * out_dim + row] = acc;
}

/* 统一入口：按权重 dtype 分流。rows=1 的纯 GEMV 与多行 GEMM 都已覆盖。 */
static void linear_t(cublasHandle_t handle, const qtts_device_tensor_t* W,
                     const float* x, float* y,
                     int rows, int out_dim, int in_dim, cudaStream_t stream)
{
    if (!W || rows <= 0 || out_dim <= 0 || in_dim <= 0) return;
    dim3 grid(out_dim, rows);
    if (W->dtype == QTTS_DTYPE_BF16) {
        qtts_kernel_gemv_bf16<<<grid, QTTS_GEMV_WARPS * 32, 0, stream>>>(
            (const uint16_t*)W->dptr, x, y, out_dim, in_dim);
        return;
    }
    if (W->dtype == QTTS_DTYPE_F16) {
        qtts_kernel_gemv_f16<<<grid, 32, 0, stream>>>(
            (const __half*)W->dptr, x, y, out_dim, in_dim);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (rows == 1) {
        cublasSgemv(handle, CUBLAS_OP_T, in_dim, out_dim, &alpha,
                    (const float*)W->dptr, in_dim, x, 1, &beta, y, 1);
        return;
    }
    cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                out_dim, rows, in_dim, &alpha,
                (const float*)W->dptr, in_dim, x, in_dim, &beta, y, out_dim);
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
    int* codes;           /* [QTTS_MAX_CODE_GROUPS] 本帧 16 组码，全程留在显存 */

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
    int min_new_tokens;   /* 前 N 帧屏蔽 EOS，对齐上游 generate() */

    /* 重复惩罚：seen 为已生成的 token0 掩码（[max_vocab] 字节） */
    /* predictor 独立采样参数；< 0 表示继承 talker 对应值 */
    int sub_dosample;
    int sub_top_k;
    float sub_top_p;
    float sub_temperature;

    float repetition_penalty;
    unsigned char* seen;

    /* CUDA graph：predictor 每帧固定跑 pos 0..15、地址全固定，可整体固化成一次提交。
     * 单帧该段约 1400 次内核启动，是按 kernel 提交时的主要开销来源。 */
    uint64_t* seed_state;       /* 显存种子计数器，图内采样靠它推进随机数 */
    cudaGraphExec_t graph_exec; /* predictor 段的可执行图（首次调用时构建） */
    int graph_groups;           /* 建图时的分组数，不一致则重建 */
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
    ctx->min_new_tokens = 2;
    ctx->sub_dosample = -1;
    ctx->sub_top_k = -1;
    ctx->sub_top_p = -1.0f;
    ctx->sub_temperature = -1.0f;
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
    if (cudaMalloc(&ctx->codes, QTTS_MAX_CODE_GROUPS * sizeof(int)) != cudaSuccess) {
        st = QTTS_E_OOM; goto fail;
    }
    if (cudaMalloc(&ctx->seed_state, sizeof(uint64_t)) != cudaSuccess) {
        st = QTTS_E_OOM; goto fail;
    }
    if (cudaMemset(ctx->seed_state, 0, sizeof(uint64_t)) != cudaSuccess) {
        st = QTTS_E_CUDA; goto fail;
    }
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

void qtts_decode_set_subtalker_sampling(qtts_decode_ctx_t* ctx,
                                        int dosample, int top_k,
                                        float top_p, float temperature)
{
    if (!ctx) return;
    ctx->sub_dosample = dosample;
    ctx->sub_top_k = top_k;
    ctx->sub_top_p = top_p;
    ctx->sub_temperature = temperature;
    /* 图内采样内核的参数是捕获时按值写入的，参数变了必须重建。 */
    if (ctx->graph_exec) { cudaGraphExecDestroy(ctx->graph_exec); ctx->graph_exec = nullptr; }
    ctx->graph_groups = 0;
}

void qtts_decode_set_min_new_tokens(qtts_decode_ctx_t* ctx, int min_new_tokens)
{
    if (!ctx) return;
    ctx->min_new_tokens = min_new_tokens < 0 ? 0 : min_new_tokens;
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
    cudaFree(ctx->codes);
    cudaFree(ctx->seed_state);
    if (ctx->graph_exec) cudaGraphExecDestroy(ctx->graph_exec);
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

    linear_t(ctx->cublas, &L->q_proj, ctx->hn, ctx->q, 1, NH * D, H, ctx->stream);
    linear_t(ctx->cublas, &L->k_proj, ctx->hn, ctx->k, 1, NKV * D, H, ctx->stream);
    linear_t(ctx->cublas, &L->v_proj, ctx->hn, ctx->v, 1, NKV * D, H, ctx->stream);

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

    linear_t(ctx->cublas, &L->o_proj, ctx->attn, ctx->pout, 1, H, NH * D, ctx->stream);
    qtts_gpu_add_inplace(h, ctx->pout, H, ctx->stream);

    st = qtts_gpu_rmsnorm(h, (const float*)L->post_norm.dptr, ctx->hn,
                          1, H, c->rms_norm_eps, ctx->stream);
    if (st != QTTS_OK) return st;

    const int I = c->intermediate_size;
    linear_t(ctx->cublas, &L->gate_proj, ctx->hn, ctx->gate, 1, I, H, ctx->stream);
    linear_t(ctx->cublas, &L->up_proj, ctx->hn, ctx->up, 1, I, H, ctx->stream);
    qtts_kernel_swiglu_launch(ctx->gate, ctx->up, ctx->gate, I, ctx->stream);
    linear_t(ctx->cublas, &L->down_proj, ctx->gate, ctx->pout, 1, H, I, ctx->stream);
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
        qtts_status_t st = qtts_gpu_copy_embedding_row_dt(table->dptr, (int)table->dtype, vocab,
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

    linear_t(ctx->cublas, qtts_model_text_proj_fc1_w(ctx->model), ctx->tmp_a, ctx->tmp_b, n, Th, Th, ctx->stream);
    qtts_gpu_add_bias(ctx->tmp_b, (const float*)qtts_model_text_proj_fc1_b(ctx->model)->dptr,
                      n, Th, ctx->stream);
    qtts_gpu_silu_inplace(ctx->tmp_b, n * Th, ctx->stream);
    linear_t(ctx->cublas, qtts_model_text_proj_fc2_w(ctx->model), ctx->tmp_b, dst, n, H, Th, ctx->stream);
    qtts_gpu_add_bias(dst, (const float*)qtts_model_text_proj_fc2_b(ctx->model)->dptr,
                      n, H, ctx->stream);
    return QTTS_OK;
}

/* 单个 codec token 的 talker embedding 行。 */
static qtts_status_t codec_embed_row(qtts_decode_ctx_t* ctx, int token_id, float* dst)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_device_tensor_t* tbl = qtts_model_codec_embedding(ctx->model);
    return qtts_gpu_copy_embedding_row_dt(tbl->dptr, (int)tbl->dtype,
                                          mcfg->talker.vocab_size, mcfg->talker.hidden_size,
                                          token_id, dst, ctx->stream);
}

/* 同上，但 token 由显存给出（生成循环里 token 不回主机）。 */
static qtts_status_t codec_embed_row_dev(qtts_decode_ctx_t* ctx, const int* dev_token,
                                         float* dst)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_device_tensor_t* tbl = qtts_model_codec_embedding(ctx->model);
    return qtts_gpu_copy_embedding_row_dev(tbl->dptr, (int)tbl->dtype,
                                           mcfg->talker.vocab_size, mcfg->talker.hidden_size,
                                           dev_token, dst, ctx->stream);
}

qtts_status_t qtts_decode_build_prompt(qtts_decode_ctx_t* ctx,
                                       const int* ids, int n_ids,
                                       int language_id, int speaker_id,
                                       const float* speaker_embed,
                                       const int* instruct_ids, int n_instruct,
                                       const int* ref_ids, int n_ref_ids,
                                       const int* ref_codes, int n_ref_frames,
                                       const float** out_embeds, int* out_positions)
{
    if (!ctx || !ids || !out_embeds || !out_positions) return QTTS_E_INVALID_ARG;
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const int H = mcfg->talker.hidden_size;
    const bool use_icl = (ref_codes && n_ref_frames > 0);
    if (use_icl && (!ref_ids || n_ref_ids <= 0)) return QTTS_E_INVALID_ARG;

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

    const int icl_text_len = use_icl ? (n_ref_ids + n_text + 1) : 0;
    const int icl_codec_len = use_icl ? (1 + n_ref_frames) : 0;
    const int n_pos = use_icl
        ? text_off + icl_text_len + icl_codec_len
        : text_off + (n_text + 1) + 1;
    if (n_pos > QTTS_PROMPT_CAP) return QTTS_E_INVALID_ARG;

    qtts_status_t st;
    /* specials = [tts_bos, tts_eos, tts_pad]，均经 text_projection */
    int sp_ids[3] = { mcfg->tts_bos_token_id, mcfg->tts_eos_token_id, mcfg->tts_pad_token_id };
    if ((st = text_project(ctx, sp_ids, 3, ctx->specials)) != QTTS_OK) return st;

    /* 0. instruct 段：纯 text_projection，不与任何 codec embedding 相加。 */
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

    if (use_icl) {
        /* ICL non_streaming 路径：
         *   [ref_text + text + eos] + codec_pad
         *   [codec_bos + ref_code] + tts_pad
         * 对应上游 generate_icl_prompt(..., non_streaming_mode=True)。 */
        int combined[QTTS_PROMPT_CAP];
        if (n_ref_ids + n_text > QTTS_PROMPT_CAP) return QTTS_E_INVALID_ARG;
        memcpy(combined, ref_ids, (size_t)n_ref_ids * sizeof(int));
        memcpy(combined + n_ref_ids, ids + 3, (size_t)n_text * sizeof(int));
        if ((st = text_project(ctx, combined, n_ref_ids + n_text, ctx->tmp_a)) != QTTS_OK) return st;
        CUDA_CHECK(cudaMemcpyAsync(ctx->tmp_a + (size_t)(n_ref_ids + n_text) * H, ctx->specials + H,
                                   (size_t)H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "icl eos");
        if ((st = codec_embed_row(ctx, mcfg->codec_pad_id, ctx->tmp_b)) != QTTS_OK) return st;
        for (int i = 0; i < icl_text_len; ++i)
            qtts_gpu_add_inplace(ctx->tmp_a + (size_t)i * H, ctx->tmp_b, H, ctx->stream);
        CUDA_CHECK(cudaMemcpyAsync(ctx->prompt_embeds + (size_t)text_off * H, ctx->tmp_a,
                                   (size_t)icl_text_len * H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "icl text");

        const qtts_talker_cfg_t* pc = &mcfg->predictor;
        if ((st = codec_embed_row(ctx, mcfg->codec_bos_id, ctx->tmp_a)) != QTTS_OK) return st;
        for (int f = 0; f < n_ref_frames; ++f) {
            const int* code = ref_codes + (size_t)f * QTTS_MAX_CODE_GROUPS;
            float* row = ctx->tmp_a + (size_t)(f + 1) * H;
            if ((st = codec_embed_row(ctx, code[0], row)) != QTTS_OK) return st;
            for (int g = 1; g < QTTS_MAX_CODE_GROUPS; ++g) {
                const qtts_device_tensor_t* eg = qtts_model_predictor_codec_embedding(ctx->model, g - 1);
                if (!eg) return QTTS_E_MODEL;
                if ((st = qtts_gpu_copy_embedding_row_dt(eg->dptr, (int)eg->dtype,
                                                         pc->vocab_size, H, code[g],
                                                         ctx->tmp_b, ctx->stream)) != QTTS_OK) return st;
                qtts_gpu_add_inplace(row, ctx->tmp_b, H, ctx->stream);
            }
        }
        for (int i = 0; i < icl_codec_len; ++i)
            qtts_gpu_add_inplace(ctx->tmp_a + (size_t)i * H, ctx->specials + 2 * H, H, ctx->stream);
        CUDA_CHECK(cudaMemcpyAsync(ctx->prompt_embeds + (size_t)(text_off + icl_text_len) * H,
                                   ctx->tmp_a, (size_t)icl_codec_len * H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx->stream), "icl codec");
    } else {
        /* C. 正文 T 个位置 + tts_eos 1 个，每个都叠加 codec_pad 的 embedding */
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

        /* D. 末位：tts_pad + codec_bos */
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
    linear_t(ctx->cublas, qtts_model_codec_head(ctx->model), ctx->past_hidden, ctx->logits, 1, tc->vocab_size, H, ctx->stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "logits sync");
    dbg_dump_f32("QTTS_DUMP_LOGITS", ctx->logits, (size_t)tc->vocab_size);
    dbg_dump_f32("QTTS_DUMP_PAST", ctx->past_hidden, (size_t)H);
    /* talker 侧：重复惩罚 → 屏蔽词表尾部 1024 个非音频 id（保留 eos）→ 采样 */
    qtts_gpu_rep_penalty(ctx->logits, tc->vocab_size, ctx->seen,
                         ctx->repetition_penalty, ctx->stream);
    qtts_gpu_suppress(ctx->logits, tc->vocab_size, tc->vocab_size - 1024,
                      mcfg->codec_eos_token_id, ctx->stream);
    if (ctx->frame_index < ctx->min_new_tokens) {
        qtts_gpu_mask_token(ctx->logits, tc->vocab_size,
                            mcfg->codec_eos_token_id, ctx->stream);
    }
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
/* 在预测器 KV cache 的 pos 位置跑一个 token，产出写进 dev_out（显存槽位）。
 * 全程不同步：本组结果下一组要用，留在显存里由设备端 kernel 直接取。
 * 16 组原本每组一次 cudaStreamSynchronize + D2H，WDDM 下每次代价数百微秒，
 * 是逐帧耗时的主要来源（实测与权重带宽几乎无关）。 */
static qtts_status_t pred_step(qtts_decode_ctx_t* ctx, const float* input_row,
                               int pos, int lm_head_index, int* dev_out)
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
    linear_t(ctx->cublas, lm, ctx->hn, ctx->logits, 1, pc->vocab_size, Hp, ctx->stream);
    /* 预测器词表 2048 全部是合法 codec 码，不做屏蔽。
     * 独立参数 < 0 时继承 talker；dosample=0 的语义是 greedy（temperature<=0）。 */
    float sub_t = (ctx->sub_dosample == 0) ? 0.0f
                : (ctx->sub_temperature >= 0.0f ? ctx->sub_temperature : ctx->temperature);
    int sub_k = ctx->sub_top_k >= 0 ? ctx->sub_top_k : ctx->top_k;
    float sub_p = ctx->sub_top_p >= 0.0f ? ctx->sub_top_p : ctx->top_p;
    return qtts_gpu_sample_dev(ctx->logits, pc->vocab_size, sub_t, sub_k,
                               sub_p, ctx->seed_state, dev_out, ctx->stream);
}

/* 把 row 经 small_to_mtp_projection 投到预测器隐维度。 */
static qtts_status_t small_to_pred(qtts_decode_ctx_t* ctx, const float* src, float* dst)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const int H = mcfg->talker.hidden_size;
    const int Hp = mcfg->predictor.hidden_size;
    linear_t(ctx->cublas, qtts_model_small_to_mtp_w(ctx->model), src, dst, 1, Hp, H, ctx->stream);
    qtts_gpu_add_bias(dst, (const float*)qtts_model_small_to_mtp_b(ctx->model)->dptr,
                      1, Hp, ctx->stream);
    return QTTS_OK;
}

/* --------------------------------------------------------- predictor 整段 */
/* 一帧里 predictor 的全部工作：从「当前 talker token」出 15 组码，并把 16 组
 * embedding 求和落到 codec_acc。positions 固定为 0..n_groups-1、所有读写地址
 * 固定，因此整段可以被 CUDA graph 捕获后逐帧 replay。 */
static qtts_status_t pred_block(qtts_decode_ctx_t* ctx, int n_groups)
{
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_talker_cfg_t* pc = &mcfg->predictor;
    const int H = mcfg->talker.hidden_size;
    const int Hp = pc->hidden_size;
    int* codes = ctx->codes;

    /* 预测器 prefill：位置 0 = talker 末位归一化隐状态，位置 1 = 当前 token 的 embedding。
     * 两者都要过 small_to_mtp_projection。 */
    qtts_status_t st = codec_embed_row_dev(ctx, ctx->token, ctx->tmp_a);
    if (st != QTTS_OK) return st;
    if ((st = small_to_pred(ctx, ctx->past_hidden, ctx->tmp_b)) != QTTS_OK) return st;
    if ((st = small_to_pred(ctx, ctx->tmp_a, ctx->tmp_b + Hp)) != QTTS_OK) return st;

    /* 位置 0 这一步只为填 KV，产出丢弃，写 codes[0]（该槽本帧不再使用） */
    if ((st = pred_step(ctx, ctx->tmp_b, 0, 0, codes)) != QTTS_OK) return st;
    if ((st = pred_step(ctx, ctx->tmp_b + Hp, 1, 0, codes + 1)) != QTTS_OK) return st;

    /* codec embedding 累加：talker 的 codec_embedding(code0) + 预测器 codebook g 的 embedding */
    if ((st = codec_embed_row_dev(ctx, ctx->token, ctx->codec_acc)) != QTTS_OK) return st;
    {
        const qtts_device_tensor_t* e0 = qtts_model_predictor_codec_embedding(ctx->model, 0);
        if (!e0) return QTTS_E_MODEL;
        if ((st = qtts_gpu_copy_embedding_row_dev(e0->dptr, (int)e0->dtype, pc->vocab_size, H,
                                                  codes + 1, ctx->tmp_a, ctx->stream)) != QTTS_OK) return st;
        qtts_gpu_add_inplace(ctx->codec_acc, ctx->tmp_a, H, ctx->stream);
    }

    for (int g = 1; g < n_groups - 1; ++g) {
        const qtts_device_tensor_t* eg = qtts_model_predictor_codec_embedding(ctx->model, g - 1);
        if (!eg) return QTTS_E_MODEL;
        if ((st = qtts_gpu_copy_embedding_row_dev(eg->dptr, (int)eg->dtype, pc->vocab_size, H,
                                                  codes + g, ctx->tmp_a, ctx->stream)) != QTTS_OK) return st;
        if ((st = small_to_pred(ctx, ctx->tmp_a, ctx->tmp_b)) != QTTS_OK) return st;
        if ((st = pred_step(ctx, ctx->tmp_b, g + 1, g, codes + g + 1)) != QTTS_OK) return st;

        const qtts_device_tensor_t* en = qtts_model_predictor_codec_embedding(ctx->model, g);
        if (!en) return QTTS_E_MODEL;
        if ((st = qtts_gpu_copy_embedding_row_dev(en->dptr, (int)en->dtype, pc->vocab_size, H,
                                                  codes + g + 1, ctx->tmp_a, ctx->stream)) != QTTS_OK) return st;
        qtts_gpu_add_inplace(ctx->codec_acc, ctx->tmp_a, H, ctx->stream);
    }

    /* talker 下一步输入 = 16 组 embedding 求和 + tts_pad（non_streaming_mode） */
    qtts_gpu_add_inplace(ctx->codec_acc, ctx->specials + 2 * H, H, ctx->stream);
    return QTTS_OK;
}

/* 把 pred_block 固化成 CUDA graph。首次建图前先正常跑一遍，
 * 让 cublas 完成惰性初始化（捕获期间不允许触发这类分配）。 */
qtts_status_t qtts_decode_prepare_graph(qtts_decode_ctx_t* ctx, int n_groups)
{
    if (!ctx) return QTTS_E_INVALID_ARG;
    if (n_groups > QTTS_MAX_CODE_GROUPS) n_groups = QTTS_MAX_CODE_GROUPS;
    if (ctx->graph_exec && ctx->graph_groups == n_groups) return QTTS_OK;
    if (ctx->graph_exec) { cudaGraphExecDestroy(ctx->graph_exec); ctx->graph_exec = nullptr; }

    ctx->pred_kv.tokens = 0;
    qtts_status_t st = pred_block(ctx, n_groups);
    if (st != QTTS_OK) return st;
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "graph warmup");

    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        fprintf(stderr, "[qtts_decode] BeginCapture failed: %s\n", cudaGetErrorString(err));
        return QTTS_E_CUDA;
    }
    st = pred_block(ctx, n_groups);
    err = cudaStreamEndCapture(ctx->stream, &graph);
    if (st != QTTS_OK || err != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        fprintf(stderr, "[qtts_decode] graph capture failed: %s\n", cudaGetErrorString(err));
        return st != QTTS_OK ? st : QTTS_E_CUDA;
    }
    err = cudaGraphInstantiate(&ctx->graph_exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        fprintf(stderr, "[qtts_decode] graph instantiate failed: %s\n", cudaGetErrorString(err));
        ctx->graph_exec = nullptr;
        return QTTS_E_CUDA;
    }
    ctx->graph_groups = n_groups;
    return QTTS_OK;
}

/* --------------------------------------------------------------- 一帧生成 */
qtts_status_t qtts_decode_frame(qtts_decode_ctx_t* ctx, int* out_codes, int n_groups)
{
    if (!ctx || !out_codes) return QTTS_E_INVALID_ARG;
    const qtts_model_cfg_t* mcfg = qtts_model_config(ctx->model);
    const qtts_talker_cfg_t* tc = &mcfg->talker;
    const int H = tc->hidden_size;
    if (n_groups > QTTS_MAX_CODE_GROUPS) n_groups = QTTS_MAX_CODE_GROUPS;

    out_codes[0] = ctx->cur_token;
    int* codes = ctx->codes;          /* 本帧 16 组码，全程留在显存 */

    qtts_status_t st;
    if (ctx->graph_exec && ctx->graph_groups == n_groups) {
        ctx->pred_kv.tokens = 0;
        CUDA_CHECK(cudaGraphLaunch(ctx->graph_exec, ctx->stream), "predictor graph");
    } else if ((st = pred_block(ctx, n_groups)) != QTTS_OK) {
        return st;
    }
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
    linear_t(ctx->cublas, qtts_model_codec_head(ctx->model), ctx->past_hidden, ctx->logits, 1, tc->vocab_size, H, ctx->stream);
    qtts_gpu_rep_penalty(ctx->logits, tc->vocab_size, ctx->seen,
                         ctx->repetition_penalty, ctx->stream);
    qtts_gpu_suppress(ctx->logits, tc->vocab_size, tc->vocab_size - 1024,
                      mcfg->codec_eos_token_id, ctx->stream);
    if (ctx->frame_index < ctx->min_new_tokens) {
        qtts_gpu_mask_token(ctx->logits, tc->vocab_size,
                            mcfg->codec_eos_token_id, ctx->stream);
    }
    st = qtts_gpu_sample(ctx->logits, tc->vocab_size, ctx->temperature, ctx->top_k,
                         ctx->top_p, next_seed(ctx), ctx->token, ctx->stream);
    if (st != QTTS_OK) return st;

    /* 全帧只在这里同步一次：15 个预测器码 + 下一帧的 code0 一次性回主机。 */
    CUDA_CHECK(cudaMemcpyAsync(out_codes + 1, codes + 1,
                               (size_t)(n_groups - 1) * sizeof(int),
                               cudaMemcpyDeviceToHost, ctx->stream), "codes out");
    CUDA_CHECK(cudaMemcpyAsync(&ctx->cur_token, ctx->token, sizeof(int),
                               cudaMemcpyDeviceToHost, ctx->stream), "next token");
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream), "frame sync");
    qtts_gpu_mark_seen_dev(ctx->seen, ctx->token, ctx->stream);
    return QTTS_OK;
}
