/* CUDA kernels for Qwen3-TTS inference.
 *
 * Implements the primitives used by the talker / code predictor:
 *   - bf16 <-> fp32 conversion (IEEE 754 round-to-nearest-even)
 *   - RMSNorm (Qwen3TTSRMSNorm)
 *   - RoPE with interleaved layout and mrope section, matching
 *     Qwen3TTSTalkerRotaryEmbedding.forward
 *   - grouped-query attention (GQA) with causal mask + KV cache
 *   - SiLU SwiGLU MLP
 *   - top-k/top-p/temperature sampling helpers
 *
 * All kernels are templated on a single query position for decode and on a
 * sequence for prefill. Weight layout follows the safetensors names from
 * Qwen3-TTS-12Hz-1.7B-*.
 */
#include "qtts.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>

/* ------------------------------------------------------------------ bf16 */
__device__ __forceinline__ float qtts_bf16_to_f32(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    return __int_as_float((int)bits);
}

__device__ __forceinline__ uint16_t qtts_f32_to_bf16(float f)
{
    uint32_t bits = __float_as_uint(f);
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding = 0x7fffu + lsb;
    bits += rounding;
    return (uint16_t)(bits >> 16);
}

__global__ void qtts_kernel_bf16_to_f32(const uint16_t* __restrict__ in,
                                        float* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = qtts_bf16_to_f32(in[i]);
}

__global__ void qtts_kernel_f32_to_bf16(const float* __restrict__ in,
                                        uint16_t* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = qtts_f32_to_bf16(in[i]);
}

/* ---------------------------------------------------------------- RMSNorm */
/* Qwen3TTSRMSNorm: x * weight / sqrt(mean(x^2) + eps) */
__global__ void qtts_kernel_rmsnorm_f32(const float* __restrict__ x,
                                        const float* __restrict__ weight,
                                        float* __restrict__ out,
                                        int hidden, float eps)
{
    __shared__ float s_warp[32];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;

    float local = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[(size_t)row * hidden + i];
        local += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xffffffff, local, offset);
    }
    if (lane == 0) s_warp[warp] = local;
    __syncthreads();

    int nwarps = blockDim.x / 32;
    if (warp == 0) {
        float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) s_warp[0] = v;
    }
    __syncthreads();
    float inv_rms = rsqrtf(s_warp[0] / (float)hidden + eps);

    for (int i = tid; i < hidden; i += blockDim.x) {
        out[(size_t)row * hidden + i] = x[(size_t)row * hidden + i] * inv_rms * weight[i];
    }
}

/* -------------------------------------------------------------------- RoPE */
/* Interleaved RoPE matching Qwen3's default rotary:
 *   for i in 0..dim/2: cos/sin from position and rope_theta^(-2i/dim)
 *   x[2i]   = x[2i]*cos - x[2i+1]*sin
 *   x[2i+1] = x[2i+1]*cos + x[2i]*sin
 * mrope_section splits dim into [24,20,20] for the 3 position components.
 */
__global__ void qtts_kernel_rope_interleaved(float* __restrict__ q,
                                             float* __restrict__ k,
                                             int head_dim, int n_heads, int n_kv_heads,
                                             int position, float theta,
                                             const int* __restrict__ mrope_section,
                                             int n_sections)
{
    int token = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    bool is_q = (head < n_heads);
    int kv_head = is_q ? head : (head - n_heads);
    float* base = is_q ? q : k;
    int heads = is_q ? n_heads : n_kv_heads;
    int stride = heads * head_dim;

    for (int i = tid * 2; i < head_dim; i += blockDim.x * 2) {
        int pos = position; /* mrope: all sections share the audio position */
        (void)n_sections;
        (void)mrope_section;
        int dim_idx = i / 2;
        float freq = powf(theta, -2.0f * (float)dim_idx / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        size_t idx0 = (size_t)token * stride + (size_t)kv_head * head_dim + i;
        float x0 = base[idx0];
        float x1 = base[idx0 + 1];
        base[idx0]     = x0 * c - x1 * s;
        base[idx0 + 1] = x1 * c + x0 * s;
    }
}

/* -------------------------------------------------------------------- GQA */
/* Single-query decode attention over a KV cache.
 * q: [n_heads, head_dim], kcache/vcache: [cache_tokens, n_kv_heads, head_dim]
 * out: [n_heads, head_dim]
 */
__global__ void qtts_kernel_gqa_decode(
    const float* __restrict__ q,
    const float* __restrict__ kcache,
    const float* __restrict__ vcache,
    float* __restrict__ out,
    int n_heads, int n_kv_heads, int head_dim, int cache_len,
    int layer_idx, int capacity)
{
    int head = blockIdx.x;
    int kv_head = head / (n_heads / n_kv_heads);
    /* offset this layer's KV block: [layer, token, kv_head, dim] */
    const size_t layer_off = (size_t)layer_idx * capacity * n_kv_heads * head_dim;
    kcache += layer_off;
    vcache += layer_off;
    int tid = threadIdx.x;
    extern __shared__ float s_scores[];  /* sized to cache_len by the caller */

    /* Stage 1: every thread computes its share of scores into shared memory. */
    for (int t = tid; t < cache_len; t += blockDim.x) {
        float score = 0.0f;
        size_t qoff = (size_t)head * head_dim;
        size_t koff = (size_t)t * n_kv_heads * head_dim + (size_t)kv_head * head_dim;
        for (int d = 0; d < head_dim; ++d) score += q[qoff + d] * kcache[koff + d];
        s_scores[t] = score * rsqrtf((float)head_dim);
    }
    __syncthreads();

    /* Stage 2: block-wide max via warp shuffle + shared warp maxima. */
    __shared__ float s_warp_max[32];
    float local_max = -INFINITY;
    for (int t = tid; t < cache_len; t += blockDim.x) {
        local_max = fmaxf(local_max, s_scores[t]);
    }
    int lane = tid & 31, warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, off));
    }
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();

    float block_max = -INFINITY;
    int nwarps = blockDim.x >> 5;
    if (tid < 32) {
        float v = (tid < nwarps) ? s_warp_max[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        }
        block_max = v;
    }
    /* Broadcast through shared memory (all warps need it). */
    __shared__ float s_block_max;
    if (tid == 0) s_block_max = block_max;
    __syncthreads();
    block_max = s_block_max;

    /* Stage 3: exp, then block-wide sum of exponentials. */
    for (int t = tid; t < cache_len; t += blockDim.x) {
        s_scores[t] = expf(s_scores[t] - block_max);
    }
    __syncthreads();

    __shared__ float s_warp_sum[32];
    float local_sum = 0.0f;
    for (int t = tid; t < cache_len; t += blockDim.x) local_sum += s_scores[t];
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    }
    if (lane == 0) s_warp_sum[warp] = local_sum;
    __syncthreads();

    __shared__ float s_block_sum;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < nwarps; ++w) total += s_warp_sum[w];
        s_block_sum = total;
    }
    __syncthreads();
    float inv = 1.0f / s_block_sum;

    /* Stage 4: weighted sum of V. Each thread owns a subset of head_dim. */
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int t = 0; t < cache_len; ++t) {
            size_t voff = (size_t)t * n_kv_heads * head_dim + (size_t)kv_head * head_dim;
            sum += s_scores[t] * vcache[voff + d];
        }
        out[(size_t)head * head_dim + d] = sum * inv;
    }
}

/* --------------------------------------------------------------- SwiGLU MLP */
/* SiLU(gate) * up, elementwise. */
__global__ void qtts_kernel_swiglu(const float* __restrict__ gate,
                                   const float* __restrict__ up,
                                   float* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/* ------------------------------------------------------------------ sample */
/* Unrolled top-k over vocab using a small per-block reduction. Writes the
 * sampled token id into `out_token`. Uses cuRAND-free Philox-style hashing so
 * the caller can pass an explicit seed for deterministic parity tests. */
__global__ void qtts_kernel_argmax(const float* __restrict__ logits,
                                   int vocab, int* __restrict__ out_token)
{
    __shared__ float best_val[32];
    __shared__ int best_idx[32];
    int lane = threadIdx.x;
    best_val[lane] = -INFINITY;
    best_idx[lane] = -1;
    for (int i = lane; i < vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_val[lane]) { best_val[lane] = v; best_idx[lane] = i; }
    }
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride && best_val[lane + stride] > best_val[lane]) {
            best_val[lane] = best_val[lane + stride];
            best_idx[lane] = best_idx[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) *out_token = best_idx[0];
}

/* Temperature scaling + repetition penalty, applied in-place. */__global__ void qtts_kernel_logits_process(float* __restrict__ logits,
                                           int vocab, float temperature,
                                           float repetition_penalty,
                                           const int64_t* __restrict__ history,
                                           int history_len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab) return;
    float v = logits[i] / temperature;
    if (repetition_penalty != 1.0f) {
        for (int h = 0; h < history_len; ++h) {
            if (history[h] == i) { v = (v > 0) ? v / repetition_penalty : v * repetition_penalty; }
        }
    }
    logits[i] = v;
}

/* ------------------------------------------------------------- suppress */
/* 把 [from, vocab) 区间内除 eos 之外的 logits 置为 -inf。
 * 对应上游 generate(suppress_tokens=[vocab-1024 .. vocab-1] \ {eos})：
 * talker 词表后 1024 个 id 是 pad/bos/think/language/speaker 等非音频 token，
 * 不屏蔽的话 greedy 会直接输出这些 id，声码器解出静音（实测尾部长时间静音）。 */
__global__ void qtts_kernel_suppress(float* __restrict__ logits, int vocab,
                                     int from, int eos)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < from || i >= vocab || i == eos) return;
    logits[i] = -INFINITY;
}

/* 重复惩罚：历史出现过的 token 按 HF RepetitionPenaltyLogitsProcessor 处理一次。
 * seen 为 0/1 掩码（每帧把新产生的 token0 置 1），避免 O(vocab*history) 的线性查找。 */
__global__ void qtts_kernel_rep_penalty(float* __restrict__ logits, int vocab,
                                        const unsigned char* __restrict__ seen,
                                        float penalty)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab || !seen[i]) return;
    float v = logits[i];
    logits[i] = (v > 0.0f) ? v / penalty : v * penalty;
}

/* 单线程：把 token 位置的历史掩码置 1。 */
__global__ void qtts_kernel_mark_seen(unsigned char* __restrict__ seen, int token)
{
    seen[token] = 1;
}

/* 设备端 token 版：token 由采样结果直接写在显存里，无需回主机。 */
__global__ void qtts_kernel_mark_seen_dev(unsigned char* __restrict__ seen,
                                          const int* __restrict__ dev_token)
{
    seen[*dev_token] = 1;
}

/* --------------------------------------------------------------- sample */
/* 单 block 内的 bitonic sort + top-k/top-p 核采样。
 * 词表最大 3072，按 4096 补齐；keys/idx 各 4096 项放共享内存（32 KB）。 */
#define QTTS_SAMPLE_PAD 4096

__device__ __forceinline__ uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__global__ void qtts_kernel_sample(const float* __restrict__ logits, int vocab,
                                   float inv_temp, int top_k, float top_p,
                                   uint64_t seed, uint64_t* __restrict__ seed_state,
                                   int* __restrict__ out_token)
{
    __shared__ float vbuf[QTTS_SAMPLE_PAD];
    __shared__ int ibuf[QTTS_SAMPLE_PAD];
    const int N = QTTS_SAMPLE_PAD;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = (i < vocab) ? logits[i] * inv_temp : -INFINITY;
        vbuf[i] = v;
        ibuf[i] = i;
    }
    __syncthreads();

    /* bitonic sort：整体降序，最大值落在 vbuf[0] */
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj <= i) continue;
                bool desc = ((i & k) == 0);
                float a = vbuf[i], b = vbuf[ixj];
                if ((desc && a < b) || (!desc && a > b)) {
                    vbuf[i] = b; vbuf[ixj] = a;
                    int t = ibuf[i]; ibuf[i] = ibuf[ixj]; ibuf[ixj] = t;
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x != 0) return;

    int k = (top_k > 0 && top_k < vocab) ? top_k : vocab;
    if (k > N) k = N;
    float mx = vbuf[0];
    if (!isfinite(mx)) { *out_token = 0; return; }

    /* 先算 top-k 内的 softmax 归一化常数 */
    double total = 0.0;
    for (int i = 0; i < k; ++i) total += exp((double)(vbuf[i] - mx));
    if (total <= 0.0) { *out_token = ibuf[0]; return; }

    /* top-p：保留累计概率刚好越过 p 的最短前缀 */
    double acc = 0.0;
    double limit = (top_p > 0.0f && top_p < 1.0f) ? (double)top_p * total : total;
    int n_keep = k;
    for (int i = 0; i < k; ++i) {
        acc += exp((double)(vbuf[i] - mx));
        if (acc >= limit) { n_keep = i + 1; break; }
    }
    if (n_keep < 1) n_keep = 1;

    /* 在保留集合内做多项式采样。
     * seed_state 非空时从显存计数器取种子并原子推进：CUDA graph 内不能带主机参数，
     * 靠这个计数器让每次 replay 都拿到不同的随机数序列。 */
    uint64_t s = seed;
    if (seed_state) s = atomicAdd((unsigned long long*)seed_state, 0x9E3779B97F4A7C15ULL);
    double r = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    double target = r * acc;   /* acc 恰为 n_keep 项的累计概率 */
    double c = 0.0;
    int pick = ibuf[n_keep - 1];
    for (int i = 0; i < n_keep; ++i) {
        c += exp((double)(vbuf[i] - mx));
        if (c >= target) { pick = ibuf[i]; break; }
    }
    *out_token = pick;
}

/* ------------------------------------------------------------- host wrappers */
qtts_status_t qtts_gpu_bf16_to_f32(void* d_dst, const void* d_src, size_t count, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (int)((count + threads - 1) / threads);
    qtts_kernel_bf16_to_f32<<<blocks, threads, 0, stream>>>(
        (const uint16_t*)d_src, (float*)d_dst, (int)count);
    return QTTS_OK;
}

qtts_status_t qtts_gpu_rmsnorm(const float* x, const float* weight, float* out,
                               int rows, int hidden, float eps, cudaStream_t stream)
{
    int threads = hidden <= 1024 ? 256 : 512;
    qtts_kernel_rmsnorm_f32<<<rows, threads, 0, stream>>>(x, weight, out, hidden, eps);
    return QTTS_OK;
}

qtts_status_t qtts_gpu_argmax(const float* logits, int vocab, int* out, cudaStream_t stream)
{
    qtts_kernel_argmax<<<1, 32, 0, stream>>>(logits, vocab, out);
    return QTTS_OK;
}

/* min_new_tokens：只屏蔽 EOS 这一个 token（suppress 区间版做不到）。 */
__global__ void qtts_kernel_mask_token(float* __restrict__ logits, int token)
{
    logits[token] = -INFINITY;
}

void qtts_gpu_mask_token(float* logits, int vocab, int token, cudaStream_t stream)
{
    if (!logits || token < 0 || token >= vocab) return;
    qtts_kernel_mask_token<<<1, 1, 0, stream>>>(logits, token);
}

void qtts_gpu_suppress(float* logits, int vocab, int from, int eos, cudaStream_t stream){
    if (from <= 0 || from >= vocab) return;
    int threads = 256;
    int span = vocab - from;
    int blocks = (span + threads - 1) / threads;
    qtts_kernel_suppress<<<blocks, threads, 0, stream>>>(logits, vocab, from, eos);
}

qtts_status_t qtts_gpu_sample(const float* logits, int vocab, float temperature,
                              int top_k, float top_p, uint64_t seed, int* out,
                              cudaStream_t stream)
{
    if (temperature <= 0.0f) return qtts_gpu_argmax(logits, vocab, out, stream);
    if (vocab > QTTS_SAMPLE_PAD) return QTTS_E_INVALID_ARG;
    qtts_kernel_sample<<<1, 512, 0, stream>>>(logits, vocab, 1.0f / temperature,
                                              top_k, top_p, seed, nullptr, out);
    return QTTS_OK;
}

/* 同上，但种子来自显存计数器：可被 CUDA graph 捕获后重复 replay 而不重复随机数。 */
qtts_status_t qtts_gpu_sample_dev(const float* logits, int vocab, float temperature,
                                  int top_k, float top_p, uint64_t* seed_state,
                                  int* out, cudaStream_t stream)
{
    if (temperature <= 0.0f) return qtts_gpu_argmax(logits, vocab, out, stream);
    if (vocab > QTTS_SAMPLE_PAD) return QTTS_E_INVALID_ARG;
    qtts_kernel_sample<<<1, 512, 0, stream>>>(logits, vocab, 1.0f / temperature,
                                              top_k, top_p, 0u, seed_state, out);
    return QTTS_OK;
}

void qtts_gpu_rep_penalty(float* logits, int vocab, const unsigned char* seen,
                          float penalty, cudaStream_t stream)
{
    if (penalty == 1.0f || !seen) return;
    int threads = 256;
    int blocks = (vocab + threads - 1) / threads;
    qtts_kernel_rep_penalty<<<blocks, threads, 0, stream>>>(logits, vocab, seen, penalty);
}

void qtts_gpu_mark_seen(unsigned char* seen, int token, cudaStream_t stream)
{
    qtts_kernel_mark_seen<<<1, 1, 0, stream>>>(seen, token);
}

void qtts_gpu_mark_seen_dev(unsigned char* seen, const int* dev_token, cudaStream_t stream)
{
    qtts_kernel_mark_seen_dev<<<1, 1, 0, stream>>>(seen, dev_token);
}

qtts_status_t qtts_gpu_gqa_decode(
    const float* q, const float* kcache, const float* vcache,
    float* out, int n_heads, int n_kv_heads, int head_dim,
    int cache_len, int layer_idx, int capacity, cudaStream_t stream)
{
    if (cache_len <= 0) return QTTS_E_INVALID_ARG;
    size_t shared = (size_t)cache_len * sizeof(float);
    qtts_kernel_gqa_decode<<<n_heads, 128, shared, stream>>>(
        q, kcache, vcache, out, n_heads, n_kv_heads, head_dim,
        cache_len, layer_idx, capacity);
    return QTTS_OK;
}

void qtts_kernel_swiglu_launch(const float* gate, const float* up, float* out,
                               int n, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    qtts_kernel_swiglu<<<blocks, threads, 0, stream>>>(gate, up, out, n);
}

__global__ void qtts_kernel_gather_row(const float* __restrict__ table,
                                       float* __restrict__ dst, int hidden,
                                       int token_id)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) dst[i] = table[(size_t)token_id * hidden + i];
}

/* BF16 驻留的 embedding 表：bf16→f32 是精确扩展，取一行到 FP32 工作区。 */
__global__ void qtts_kernel_gather_row_bf16(const uint16_t* __restrict__ table,
                                            float* __restrict__ dst, int hidden,
                                            int token_id)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        uint32_t bits = (uint32_t)table[(size_t)token_id * hidden + i] << 16;
        dst[i] = __int_as_float((int)bits);
    }
}

/* FP16 驻留的 embedding 表：half→float 后再进入 FP32 工作区。 */
__global__ void qtts_kernel_gather_row_f16(const __half* __restrict__ table,
                                           float* __restrict__ dst, int hidden,
                                           int token_id)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) dst[i] = __half2float(table[(size_t)token_id * hidden + i]);
}

/* dtype 感知版：按表的实际存储类型取行。embedding 表按 BF16 驻留能省一半显存，
 * 必须用这个入口；按 float* 强转读 BF16 表只会拿到错位字节。 */
qtts_status_t qtts_gpu_copy_embedding_row_dt(const void* table, int dtype, int vocab,
                                             int hidden, int token_id, float* dst,
                                             cudaStream_t stream)
{
    (void)vocab;
    if (!table || !dst || token_id < 0) return QTTS_E_INVALID_ARG;
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    if (dtype == (int)QTTS_DTYPE_BF16)
        qtts_kernel_gather_row_bf16<<<blocks, threads, 0, stream>>>(
            (const uint16_t*)table, dst, hidden, token_id);
    else if (dtype == (int)QTTS_DTYPE_F16)
        qtts_kernel_gather_row_f16<<<blocks, threads, 0, stream>>>(
            (const __half*)table, dst, hidden, token_id);
    else
        qtts_kernel_gather_row<<<blocks, threads, 0, stream>>>(
            (const float*)table, dst, hidden, token_id);
    return QTTS_OK;
}

qtts_status_t qtts_gpu_copy_embedding_row(const float* embedding, int vocab,
                                          int hidden, int token_id, float* dst,
                                          cudaStream_t stream)
{
    return qtts_gpu_copy_embedding_row_dt(embedding, (int)QTTS_DTYPE_F32, vocab,
                                          hidden, token_id, dst, stream);
}

/* 设备端 token 版：token 就是上一组采样的结果，留在显存里不回主机，
 * 这样逐组生成不必每步同步一次（WDDM 下单次同步代价可达数百微秒）。 */
__global__ void qtts_kernel_gather_row_dev(const float* __restrict__ table,
                                           float* __restrict__ dst, int hidden,
                                           const int* __restrict__ dev_token)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) dst[i] = table[(size_t)(*dev_token) * hidden + i];
}

__global__ void qtts_kernel_gather_row_bf16_dev(const uint16_t* __restrict__ table,
                                                float* __restrict__ dst, int hidden,
                                                const int* __restrict__ dev_token)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        uint32_t bits = (uint32_t)table[(size_t)(*dev_token) * hidden + i] << 16;
        dst[i] = __int_as_float((int)bits);
    }
}

__global__ void qtts_kernel_gather_row_f16_dev(const __half* __restrict__ table,
                                               float* __restrict__ dst, int hidden,
                                               const int* __restrict__ dev_token)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) dst[i] = __half2float(table[(size_t)(*dev_token) * hidden + i]);
}

qtts_status_t qtts_gpu_copy_embedding_row_dev(const void* table, int dtype, int vocab,
                                              int hidden, const int* dev_token, float* dst,
                                              cudaStream_t stream)
{
    (void)vocab;
    if (!table || !dst || !dev_token) return QTTS_E_INVALID_ARG;
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    if (dtype == (int)QTTS_DTYPE_BF16)
        qtts_kernel_gather_row_bf16_dev<<<blocks, threads, 0, stream>>>(
            (const uint16_t*)table, dst, hidden, dev_token);
    else if (dtype == (int)QTTS_DTYPE_F16)
        qtts_kernel_gather_row_f16_dev<<<blocks, threads, 0, stream>>>(
            (const __half*)table, dst, hidden, dev_token);
    else
        qtts_kernel_gather_row_dev<<<blocks, threads, 0, stream>>>(
            (const float*)table, dst, hidden, dev_token);
    return QTTS_OK;
}

/* ------------------------------------------------- HF 风格 RoPE（rotate_half） */
/* HF 的 Qwen3 / Qwen2 系 rotate_half 配对方式是 (d, d + head_dim/2)，
 * 不是相邻对 (2i, 2i+1)。talker 与 predictor 都用这个布局：
 *   out[d]        = x[d]        * cos[d] - x[d + half] * sin[d]
 *   out[d + half] = x[d + half] * cos[d] + x[d]        * sin[d]
 *   cos[d] = cos(pos * theta^(-2d/head_dim))
 * 三个 mrope 轴在纯文本序列上位置完全相同，故简化为单一位置。 */
__global__ void qtts_kernel_rope_half(float* __restrict__ q,
                                      float* __restrict__ k,
                                      int head_dim, int n_heads, int n_kv_heads,
                                      int position, float theta)
{
    int half = head_dim >> 1;
    int head = blockIdx.y;              /* 0..n_heads-1 => q, 之后为 k */
    int tid = threadIdx.x;
    if (head >= n_heads + n_kv_heads) return;   /* 越界保护，grid.y 正常即等于总数 */
    bool is_q = (head < n_heads);
    int slot = is_q ? head : (head - n_heads);
    float* base = is_q ? q : k;
    size_t row = (size_t)slot * head_dim;

    for (int d = tid; d < half; d += blockDim.x) {
        float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
        float angle = (float)position * freq;
        float c = cosf(angle), s = sinf(angle);
        size_t i0 = row + d;
        size_t i1 = i0 + half;
        float x0 = base[i0], x1 = base[i1];
        base[i0] = x0 * c - x1 * s;
        base[i1] = x1 * c + x0 * s;
    }
}

void qtts_gpu_rope_half_launch(float* q, float* k, int head_dim, int n_heads,
                               int n_kv_heads, int position, float theta,
                               cudaStream_t stream)
{
    dim3 grid(1, n_heads + n_kv_heads, 1);
    qtts_kernel_rope_half<<<grid, 128, 0, stream>>>(
        q, k, head_dim, n_heads, n_kv_heads, position, theta);
}

/* -------------------------------------------------------- 逐元素辅助算子 */
/* dst[i] += src[i]（行主序连续，长度 n） */
__global__ void qtts_kernel_add_inplace(float* __restrict__ dst,
                                        const float* __restrict__ src, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void qtts_gpu_add_inplace(float* dst, const float* src, int n, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    qtts_kernel_add_inplace<<<blocks, threads, 0, stream>>>(dst, src, n);
}

/* x[row, :] += bias[:] */
__global__ void qtts_kernel_add_bias(float* __restrict__ x,
                                     const float* __restrict__ bias,
                                     int rows, int hidden)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * hidden;
    if (i < total) x[i] += bias[i % hidden];
}

void qtts_gpu_add_bias(float* x, const float* bias, int rows, int hidden,
                       cudaStream_t stream)
{
    if (!bias) return;
    int total = rows * hidden;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qtts_kernel_add_bias<<<blocks, threads, 0, stream>>>(x, bias, rows, hidden);
}

/* SiLU，原地 */
__global__ void qtts_kernel_silu(float* __restrict__ x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

void qtts_gpu_silu_inplace(float* x, int n, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    qtts_kernel_silu<<<blocks, threads, 0, stream>>>(x, n);
}
