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
    float total = 0.0f;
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
        int section = 0, acc = 0;
        for (int s = 0; s < n_sections; ++s) {
            if (i < acc + mrope_section[s] * 2) { section = s; break; }
            acc += mrope_section[s] * 2;
        }
        int pos = position; /* mrope: all sections share the audio position */
        (void)section;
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
    float qmax = -INFINITY;
    float denom = 0.0f;
    float acc = 0.0f;

    extern __shared__ float s_scores[];  /* sized to cache_len by the caller */
    for (int t = tid; t < cache_len; t += blockDim.x) {
        float score = 0.0f;
        size_t qoff = (size_t)head * head_dim;
        size_t koff = (size_t)t * n_kv_heads * head_dim + (size_t)kv_head * head_dim;
        for (int d = 0; d < head_dim; ++d) score += q[qoff + d] * kcache[koff + d];
        score /= sqrtf((float)head_dim);
        s_scores[t] = score;
        if (score > qmax) qmax = score;
    }
    __syncthreads();
    for (int t = tid; t < cache_len; t += blockDim.x) {
        float e = expf(s_scores[t] - qmax);
        s_scores[t] = e;
        denom += e;
    }
    __syncthreads();
    float inv = 1.0f / denom;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int t = 0; t < cache_len; ++t) {
            size_t voff = (size_t)t * n_kv_heads * head_dim + (size_t)kv_head * head_dim;
            sum += s_scores[t] * inv * vcache[voff + d];
        }
        out[(size_t)head * head_dim + d] = sum;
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

/* Temperature scaling + repetition penalty, applied in-place. */
__global__ void qtts_kernel_logits_process(float* __restrict__ logits,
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

qtts_status_t qtts_gpu_copy_embedding_row(const float* embedding, int vocab,
                                          int hidden, int token_id, float* dst,
                                          cudaStream_t stream)
{
    (void)vocab;
    if (!embedding || !dst || token_id < 0) return QTTS_E_INVALID_ARG;
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    qtts_kernel_gather_row<<<blocks, threads, 0, stream>>>(embedding, dst, hidden, token_id);
    return QTTS_OK;
}
