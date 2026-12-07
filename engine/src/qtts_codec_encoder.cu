/* Qwen3-TTS 12Hz speech tokenizer encoder.
 *
 * 这是一条纯 C++/CUDA 前向路径，覆盖上游 Qwen3TTSTokenizerV2Encoder
 * （即 transformers MimiModel 的 encoder 分支）：
 *   causal Conv1d + ResNet 下采样栈 -> encoder_transformer -> downsample
 *   -> split residual vector quantizer -> 16 组 codec code。
 *
 * 权重来自 <model_dir>/speech_tokenizer/model.safetensors 的 encoder.* 前缀。
 * 该模块只生成 ICL 需要的 ref_code，不参与普通 TTS/克隆 x-vector 路径。
 */
#include "qtts_codec_encoder.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* ---------------------------------------------------------------- error */
static char g_codec_err[512] = {0};

static void codec_err(const char* fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_codec_err, sizeof(g_codec_err), fmt, ap);
    va_end(ap);
}

const char* qtts_codec_encoder_last_error(void)
{
    return g_codec_err[0] ? g_codec_err : "unknown codec encoder error";
}

#define CK(call, what)                                                        \
    do {                                                                      \
        cudaError_t e_ = (call);                                              \
        if (e_ != cudaSuccess) {                                              \
            codec_err("%s: %s", (what), cudaGetErrorString(e_));              \
            return QTTS_E_CUDA;                                               \
        }                                                                     \
    } while (0)

/* ---------------------------------------------------------------- structs */
typedef struct {
    qtts_device_tensor_t w, b;
    int in_ch, out_ch, k, stride, dilation;
    int pad_mode;   /* 0 = constant/zero, 1 = replicate */
} codec_conv_t;

typedef struct {
    qtts_device_tensor_t ln0_w, ln0_b;
    qtts_device_tensor_t q, k, v, o;
    qtts_device_tensor_t ln1_w, ln1_b;
    qtts_device_tensor_t fc1, fc2;
    qtts_device_tensor_t scale0, scale1;
} codec_tf_layer_t;

typedef struct {
    qtts_device_tensor_t embed;   /* [2048, 256] */
} codec_rvq_layer_t;

typedef struct {
    codec_conv_t input_proj;
    codec_rvq_layer_t layers[31];
    int n_layers;
} codec_rvq_t;

struct qtts_codec_encoder_s {
    qtts_gpu_t* gpu;
    cublasHandle_t cublas;
    codec_conv_t conv[14];        /* 0..13: encoder conv stack */
    codec_conv_t downsample;      /* 512 -> 512, k=4, s=2 */
    codec_tf_layer_t tf[8];
    codec_rvq_t semantic;         /* 1 codebook */
    codec_rvq_t acoustic;         /* 15 codebooks used (31 available) */
};

/* ------------------------------------------------------------- kernels */
__global__ void kernel_elu_inplace(float* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = x[i] > 0.0f ? x[i] : (__expf(x[i]) - 1.0f);
}

__global__ void kernel_add_inplace(float* dst, const float* src, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += src[i];
}

/* in: [C,T] row-major (channel-major), out: [T,C] */
__global__ void kernel_transpose_ct(const float* in, float* out, int C, int T)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= T || row >= C) return;
    out[(size_t)col * C + row] = in[(size_t)row * T + col];
}

/* in: [T,C] row-major, out: [C,T] */
__global__ void kernel_transpose_tc(const float* in, float* out, int T, int C)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= T || row >= C) return;
    out[(size_t)row * T + col] = in[(size_t)col * C + row];
}

/* Causal Conv1d with constant/zero padding. Weight layout [out,in,k];
 * input/output tensor layout is [channels, length]. */
__global__ void kernel_conv1d_causal(const float* __restrict__ in,
                                     const float* __restrict__ w,
                                     const float* __restrict__ b,
                                     float* __restrict__ out,
                                     int in_ch, int out_ch, int in_len,
                                     int k, int stride, int dilation,
                                     int pad_left, int out_len, int pad_mode)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = out_ch * out_len;
    if (idx >= total) return;
    int o = idx / out_ch;
    int oc = idx - o * out_ch;
    int base = o * stride - pad_left;
    float acc = b ? b[oc] : 0.0f;
    for (int ic = 0; ic < in_ch; ++ic) {
        const float* in_row = in + (size_t)ic * in_len;
        const float* wrow = w + ((size_t)oc * in_ch + ic) * k;
        for (int t = 0; t < k; ++t) {
            int pos = base + t * dilation;
            if (pos < 0 || pos >= in_len) {
                if (pad_mode != 1) continue;
                pos = pos < 0 ? 0 : in_len - 1;
            }
            acc += in_row[pos] * wrow[t];
        }
    }
    out[(size_t)oc * out_len + o] = acc;
}

__global__ void kernel_layer_norm(const float* __restrict__ in,
                                  const float* __restrict__ w,
                                  const float* __restrict__ b,
                                  float* __restrict__ out,
                                  int T, int D, float eps)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += in[(size_t)t * D + d];
    smem[tid] = sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    float mean = smem[0] / (float)D;
    if (tid == 0) smem[blockDim.x] = 0.0f;
    __syncthreads();
    float var_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = in[(size_t)t * D + d] - mean;
        var_sum += v * v;
    }
    smem[tid] = var_sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)D + eps);
    for (int d = tid; d < D; d += blockDim.x) {
        float v = (in[(size_t)t * D + d] - mean) * inv;
        out[(size_t)t * D + d] = v * w[d] + b[d];
    }
}

/* Halfl-split RoPE，与 transformers.apply_rotary_pos_emb 一致。 */
__global__ void kernel_rope(float* q, float* k, int T, int heads, int head_dim,
                            float theta)
{
    int t = blockIdx.x;
    int h = blockIdx.y;
    int pair = threadIdx.x;
    int half = head_dim / 2;
    if (pair >= half) return;
    float inv = powf(theta, -2.0f * (float)pair / (float)head_dim);
    float ang = (float)t * inv;
    float c = cosf(ang), s = sinf(ang);
    size_t base = ((size_t)t * heads + h) * head_dim;
    float q0 = q[base + pair], q1 = q[base + half + pair];
    q[base + pair] = q0 * c - q1 * s;
    q[base + half + pair] = q0 * s + q1 * c;
    float k0 = k[base + pair], k1 = k[base + half + pair];
    k[base + pair] = k0 * c - k1 * s;
    k[base + half + pair] = k0 * s + k1 * c;
}

/* 单 head 的 causal softmax attention；q/k/v 布局均为 [T, heads*head_dim]。 */
__global__ void kernel_causal_attention(const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        float* __restrict__ out,
                                        int T, int heads, int head_dim)
{
    int t = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    float* scores = smem;
    float* probs = smem + T;
    float* qv = smem + 2 * T;
    int H = heads * head_dim;

    if (tid < head_dim) qv[tid] = q[((size_t)t * heads + h) * head_dim + tid];
    __syncthreads();

    if (tid == 0) {
        float scale = 1.0f / sqrtf((float)head_dim);
        float mx = -1e30f;
        for (int j = 0; j <= t; ++j) {
            float dot = 0.0f;
            const float* kj = k + ((size_t)j * heads + h) * head_dim;
            for (int d = 0; d < head_dim; ++d) dot += qv[d] * kj[d];
            scores[j] = dot * scale;
            if (scores[j] > mx) mx = scores[j];
        }
        float den = 0.0f;
        for (int j = 0; j <= t; ++j) {
            probs[j] = __expf(scores[j] - mx);
            den += probs[j];
        }
        float inv = 1.0f / den;
        for (int j = 0; j <= t; ++j) probs[j] *= inv;
    }
    __syncthreads();

    if (tid < head_dim) {
        float acc = 0.0f;
        for (int j = 0; j <= t; ++j)
            acc += probs[j] * v[((size_t)j * heads + h) * head_dim + tid];
        out[((size_t)t * heads + h) * head_dim + tid] = acc;
    }
}

__global__ void kernel_gelu_inplace(float* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
}

__global__ void kernel_scale_add_inplace(float* residual, const float* x,
                                         const float* scale, int T, int D)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    for (int d = tid; d < D; d += blockDim.x) {
        size_t i = (size_t)t * D + d;
        residual[i] += scale[d] * x[i];
    }
}

__global__ void kernel_codebook_div(const float* sum, const float* usage,
                                    float* embed, int n, int dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float u = usage[i / dim];   /* usage 是每个 codebook 行一个标量 */
    if (u < 1e-5f) u = 1e-5f;
    embed[i] = sum[i] / u;
}

/* 单层 Euclidean RVQ。residual/next 布局 [D,T]，codes 为步长 stride 的列。 */
__global__ void kernel_rvq_step(const float* __restrict__ residual,
                                const float* __restrict__ embed,
                                float* __restrict__ next,
                                int* __restrict__ codes, int codes_stride,
                                int T, int D, int K)
{
    int f = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sbest[];
    int* sidx = (int*)(sbest + blockDim.x);

    float best = 1e30f;
    int best_i = 0;
    for (int c = tid; c < K; c += blockDim.x) {
        float dist = 0.0f;
        const float* e = embed + (size_t)c * D;
        for (int d = 0; d < D; ++d) {
            float diff = residual[(size_t)d * T + f] - e[d];
            dist += diff * diff;
        }
        if (dist < best) { best = dist; best_i = c; }
    }
    sbest[tid] = best;
    sidx[tid] = best_i;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off && sbest[tid + off] < sbest[tid]) {
            sbest[tid] = sbest[tid + off];
            sidx[tid] = sidx[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        codes[f * codes_stride] = sidx[0];
        best_i = sidx[0];
    }
    __syncthreads();
    const float* chosen = embed + (size_t)sidx[0] * D;
    for (int d = tid; d < D; d += blockDim.x)
        next[(size_t)d * T + f] = residual[(size_t)d * T + f] - chosen[d];
}

/* ------------------------------------------------------------- helpers */
static qtts_status_t dev_alloc(float** out, size_t count)
{
    if (cudaMalloc((void**)out, count * sizeof(float)) != cudaSuccess) {
        codec_err("cudaMalloc failed (%zu floats)", count);
        return QTTS_E_OOM;
    }
    return QTTS_OK;
}

static qtts_status_t load_f32(qtts_codec_encoder_t* e, qtts_safetensors_t* st,
                              qtts_device_tensor_t* dst, const char* name)
{
    qtts_status_t s = qtts_gpu_upload(e->gpu, dst, st, name, QTTS_DTYPE_F32);
    if (s != QTTS_OK) codec_err("缺少 encoder 权重: %s", name);
    return s;
}

static qtts_status_t load_conv_ex(qtts_codec_encoder_t* e, qtts_safetensors_t* st,
                                  codec_conv_t* c, const char* prefix,
                                  int in_ch, int out_ch, int k, int stride, int dilation,
                                  int has_bias)
{
    char name[256];
    snprintf(name, sizeof(name), "%s.weight", prefix);
    qtts_status_t s = load_f32(e, st, &c->w, name);
    if (s != QTTS_OK) return s;
    if (has_bias) {
        snprintf(name, sizeof(name), "%s.bias", prefix);
        s = load_f32(e, st, &c->b, name);
        if (s != QTTS_OK) return s;
    }
    c->in_ch = in_ch;
    c->out_ch = out_ch;
    c->k = k;
    c->stride = stride;
    c->dilation = dilation;
    return QTTS_OK;
}

static qtts_status_t load_conv(qtts_codec_encoder_t* e, qtts_safetensors_t* st,
                               codec_conv_t* c, const char* prefix,
                               int in_ch, int out_ch, int k, int stride, int dilation)
{
    return load_conv_ex(e, st, c, prefix, in_ch, out_ch, k, stride, dilation, 1);
}

static int conv_out_len(int L, const codec_conv_t* c)
{
    int k_eff = (c->k - 1) * c->dilation + 1;
    int padding = k_eff - c->stride;
    float raw = (float)(L - k_eff + padding) / (float)c->stride + 1.0f;
    int frames = (int)ceilf(raw) - 1;
    int ideal = frames * c->stride + k_eff - padding;
    int extra = ideal - L;
    int padded = L + padding + extra;
    return (padded - k_eff) / c->stride + 1;
}

static qtts_status_t conv_forward(qtts_codec_encoder_t* e, const codec_conv_t* c,
                                  const float* in, int in_len,
                                  float** out, int* out_len)
{
    int n = conv_out_len(in_len, c);
    if (n <= 0) { codec_err("conv 输出长度非法: %d", n); return QTTS_E_MODEL; }
    qtts_status_t s = dev_alloc(out, (size_t)c->out_ch * n);
    if (s != QTTS_OK) return s;
    int k_eff = (c->k - 1) * c->dilation + 1;
    int pad_left = k_eff - c->stride;
    int total = c->out_ch * n;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    kernel_conv1d_causal<<<blocks, threads>>>(
        in, (const float*)c->w.dptr, (const float*)c->b.dptr, *out,
        c->in_ch, c->out_ch, in_len, c->k, c->stride, c->dilation,
        pad_left, n, c->pad_mode);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        codec_err("conv kernel (%d->%d k=%d L=%d n=%d): %s", c->in_ch, c->out_ch,
                  c->k, in_len, n, cudaGetErrorString(ce));
        return QTTS_E_CUDA;
    }
    *out_len = n;
    return QTTS_OK;
}

static void elu_inplace(float* x, int n)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_elu_inplace<<<blocks, threads>>>(x, n);
}

static void add_inplace(float* dst, const float* src, int n)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_add_inplace<<<blocks, threads>>>(dst, src, n);
}

static void linear(qtts_codec_encoder_t* e, const qtts_device_tensor_t* W,
                   const float* x, float* y, int rows, int out_dim, int in_dim)
{
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(e->cublas, 0);
    if (rows == 1) {
        cublasSgemv(e->cublas, CUBLAS_OP_T, in_dim, out_dim, &alpha,
                    (const float*)W->dptr, in_dim, x, 1, &beta, y, 1);
        return;
    }
    cublasSgemm(e->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                out_dim, rows, in_dim, &alpha,
                (const float*)W->dptr, in_dim, x, in_dim, &beta, y, out_dim);
}

static void layer_norm(const float* in, const float* w, const float* b,
                       float* out, int T, int D, float eps)
{
    int smem = (256 + 2) * sizeof(float);
    kernel_layer_norm<<<T, 256, smem>>>(in, w, b, out, T, D, eps);
}

static void dump_f32(const char* prefix, const char* suffix,
                     const float* d, const int* shape, int ndim)
{
    if (!prefix || !*prefix) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s.%s", prefix, suffix);
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(&ndim, sizeof(int), 1, f);
    fwrite(shape, sizeof(int), ndim, f);
    size_t count = 1;
    for (int i = 0; i < ndim; ++i) count *= (size_t)shape[i];
    std::vector<float> host(count);
    cudaMemcpy(host.data(), d, count * sizeof(float), cudaMemcpyDeviceToHost);
    fwrite(host.data(), sizeof(float), count, f);
    fclose(f);
}

static void dump_i32(const char* prefix, const char* suffix,
                     const int* d, const int* shape, int ndim)
{
    if (!prefix || !*prefix) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s.%s", prefix, suffix);
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(&ndim, sizeof(int), 1, f);
    fwrite(shape, sizeof(int), ndim, f);
    size_t count = 1;
    for (int i = 0; i < ndim; ++i) count *= (size_t)shape[i];
    std::vector<int> host(count);
    cudaMemcpy(host.data(), d, count * sizeof(int), cudaMemcpyDeviceToHost);
    fwrite(host.data(), sizeof(int), count, f);
    fclose(f);
}

/* ---------------------------------------------------------------- load */
static qtts_status_t load_codebook(qtts_codec_encoder_t* e,
                                   qtts_safetensors_t* st,
                                   const char* base, int layer,
                                   qtts_device_tensor_t* out)
{
    char name[320];
    qtts_device_tensor_t sum = {0}, usage = {0};
    snprintf(name, sizeof(name), "%s.layers.%d.codebook.embed_sum", base, layer);
    qtts_status_t s = load_f32(e, st, &sum, name);
    if (s != QTTS_OK) return s;
    snprintf(name, sizeof(name), "%s.layers.%d.codebook.cluster_usage", base, layer);
    s = load_f32(e, st, &usage, name);
    if (s != QTTS_OK) { qtts_gpu_tensor_free(e->gpu, &sum); return s; }

    const int K = 2048, D = 256;
    float* d_embed = NULL;
    s = dev_alloc(&d_embed, (size_t)K * D);
    if (s != QTTS_OK) {
        qtts_gpu_tensor_free(e->gpu, &sum);
        qtts_gpu_tensor_free(e->gpu, &usage);
        return s;
    }
    kernel_codebook_div<<<(K * D + 255) / 256, 256>>>(
        (const float*)sum.dptr, (const float*)usage.dptr, d_embed, K * D, D);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) codec_err("codebook kernel: %s", cudaGetErrorString(ce));
    out->dptr = d_embed;
    out->bytes = (size_t)K * D * sizeof(float);
    out->shape[0] = K; out->shape[1] = D; out->ndim = 2; out->dtype = QTTS_DTYPE_F32;

    qtts_gpu_tensor_free(e->gpu, &sum);
    qtts_gpu_tensor_free(e->gpu, &usage);
    return ce == cudaSuccess ? QTTS_OK : QTTS_E_CUDA;
}

qtts_status_t qtts_codec_encoder_load(qtts_codec_encoder_t** out,
                                      qtts_gpu_t* gpu, const char* model_dir)
{
    if (!out || !gpu || !model_dir || !*model_dir) return QTTS_E_INVALID_ARG;
    *out = NULL;
    g_codec_err[0] = '\0';

    char path[1200];
    snprintf(path, sizeof(path), "%s/speech_tokenizer/model.safetensors", model_dir);
    qtts_safetensors_t st = {0};
    qtts_status_t s = qtts_safetensors_open(&st, path);
    if (s != QTTS_OK) {
        codec_err("无法打开 %s", path);
        return s;
    }

    qtts_codec_encoder_t* e = (qtts_codec_encoder_t*)calloc(1, sizeof(*e));
    if (!e) { qtts_safetensors_close(&st); return QTTS_E_OOM; }
    e->gpu = gpu;

    if (cublasCreate(&e->cublas) != CUBLAS_STATUS_SUCCESS) {
        codec_err("cublasCreate 失败");
        free(e); qtts_safetensors_close(&st);
        return QTTS_E_CUDA;
    }

#define LCONV(slot, layer, key, ic, oc, k, st_, dil)                            \
    do {                                                                       \
        char p_[200];                                                          \
        snprintf(p_, sizeof(p_), "encoder.encoder.layers.%d.%s", layer, key);   \
        s = load_conv(e, &st, &e->conv[slot], p_, ic, oc, k, st_, dil);         \
        if (s != QTTS_OK) goto fail;                                           \
    } while (0)

    enum {
        NCONV_0 = 0, NCONV_1, NCONV_2, NCONV_3, NCONV_4, NCONV_5, NCONV_6,
        NCONV_7, NCONV_8, NCONV_9, NCONV_10, NCONV_11, NCONV_12,
        NCONV_14 = 13
    };
    LCONV(NCONV_0,  0,  "conv",         1,   64,  7,  1, 1);
    LCONV(NCONV_1,  1,  "block.1.conv",64,   32,  3,  1, 1);
    LCONV(NCONV_2,  1,  "block.3.conv",32,   64,  1,  1, 1);
    LCONV(NCONV_3,  3,  "conv",        64,  128,  8,  4, 1);
    LCONV(NCONV_4,  4,  "block.1.conv",128,  64,  3,  1, 1);
    LCONV(NCONV_5,  4,  "block.3.conv", 64, 128,  1,  1, 1);
    LCONV(NCONV_6,  6,  "conv",       128,  256, 10,  5, 1);
    LCONV(NCONV_7,  7,  "block.1.conv",256, 128,  3,  1, 1);
    LCONV(NCONV_8,  7,  "block.3.conv",128, 256,  1,  1, 1);
    LCONV(NCONV_9,  9,  "conv",       256,  512, 12,  6, 1);
    LCONV(NCONV_10,10,  "block.1.conv",512, 256,  3,  1, 1);
    LCONV(NCONV_11,10,  "block.3.conv",256, 512,  1,  1, 1);
    LCONV(NCONV_12,12,  "conv",       512,1024, 16,  8, 1);
    LCONV(NCONV_14,14,  "conv",      1024, 512,  3,  1, 1);
#undef LCONV

    s = load_conv_ex(e, &st, &e->downsample, "encoder.downsample.conv", 512, 512, 4, 2, 1, 0);
    if (s != QTTS_OK) goto fail;
    e->downsample.pad_mode = 1;   /* MimiModel 的 downsample 固定 replicate padding */

    for (int l = 0; l < 8; ++l) {
        char p[240];
        codec_tf_layer_t* t = &e->tf[l];
#define TLOAD(field, suffix)                                                   \
        do {                                                                  \
            snprintf(p, sizeof(p),                                            \
                     "encoder.encoder_transformer.layers.%d.%s", l, suffix);  \
            s = load_f32(e, &st, &t->field, p);                               \
            if (s != QTTS_OK) goto fail;                                      \
        } while (0)
        TLOAD(ln0_w, "input_layernorm.weight");
        TLOAD(ln0_b, "input_layernorm.bias");
        TLOAD(q, "self_attn.q_proj.weight");
        TLOAD(k, "self_attn.k_proj.weight");
        TLOAD(v, "self_attn.v_proj.weight");
        TLOAD(o, "self_attn.o_proj.weight");
        TLOAD(ln1_w, "post_attention_layernorm.weight");
        TLOAD(ln1_b, "post_attention_layernorm.bias");
        TLOAD(fc1, "mlp.fc1.weight");
        TLOAD(fc2, "mlp.fc2.weight");
        TLOAD(scale0, "self_attn_layer_scale.scale");
        TLOAD(scale1, "mlp_layer_scale.scale");
#undef TLOAD
    }

    s = load_conv_ex(e, &st, &e->semantic.input_proj,
                     "encoder.quantizer.semantic_residual_vector_quantizer.input_proj",
                     512, 256, 1, 1, 1, 0);
    if (s != QTTS_OK) goto fail;
    e->semantic.n_layers = 1;
    s = load_codebook(e, &st,
                      "encoder.quantizer.semantic_residual_vector_quantizer",
                      0, &e->semantic.layers[0].embed);
    if (s != QTTS_OK) goto fail;

    s = load_conv_ex(e, &st, &e->acoustic.input_proj,
                     "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj",
                     512, 256, 1, 1, 1, 0);
    if (s != QTTS_OK) goto fail;
    e->acoustic.n_layers = 15;
    for (int l = 0; l < e->acoustic.n_layers; ++l) {
        s = load_codebook(e, &st,
                          "encoder.quantizer.acoustic_residual_vector_quantizer",
                          l, &e->acoustic.layers[l].embed);
        if (s != QTTS_OK) goto fail;
    }

    qtts_safetensors_close(&st);
    *out = e;
    return QTTS_OK;

fail:
    qtts_safetensors_close(&st);
    qtts_codec_encoder_free(e);
    return s;
}

void qtts_codec_encoder_free(qtts_codec_encoder_t* e)
{
    if (!e) return;
    for (int l = 0; l < e->semantic.n_layers; ++l)
        cudaFree(e->semantic.layers[l].embed.dptr);
    for (int l = 0; l < e->acoustic.n_layers; ++l)
        cudaFree(e->acoustic.layers[l].embed.dptr);
    if (e->cublas) cublasDestroy(e->cublas);
    free(e);
}

/* ---------------------------------------------------------------- encode */
qtts_status_t qtts_codec_encode(qtts_codec_encoder_t* e,
                                const float* pcm, int n_samples,
                                int* out_codes, int* out_frames,
                                int* out_quantizers)
{
    if (!e || !pcm || n_samples <= 0 || !out_codes || !out_frames || !out_quantizers)
        return QTTS_E_INVALID_ARG;
    g_codec_err[0] = '\0';
    std::vector<float*> scratch;
    float* cur = NULL;
    int cur_len = 0;
    const char* dump = getenv("QTTS_DUMP_CODEC");
    int shp_enc[2] = {512, 0};
    float* x = NULL;
    cudaError_t ce = cudaSuccess;
    int* d_codes = NULL;

    auto alloc = [&](float** p, size_t n) -> qtts_status_t {
        qtts_status_t s = dev_alloc(p, n);
        if (s == QTTS_OK) scratch.push_back(*p);
        return s;
    };
    qtts_status_t s = alloc(&cur, (size_t)n_samples);
    if (s != QTTS_OK) goto cleanup;
    cudaMemcpy(cur, pcm, (size_t)n_samples * sizeof(float), cudaMemcpyHostToDevice);
    cur_len = n_samples;

    /* ------------------------------------------ causal conv / ResNet stack */
    {
        float* a = NULL; int n = 0;
        s = conv_forward(e, &e->conv[0], cur, cur_len, &a, &n);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(a);
        { int shp0[2] = {64, n}; dump_f32(dump, "stage0.bin", a, shp0, 2); }
        cur = a; cur_len = n;   /* 残差分支保留 conv 原始输出 */
    }
    for (int stage = 0; stage < 4; ++stage) {
        int base = 1 + stage * 3;
        float *act = NULL, *r1 = NULL, *r2 = NULL, *down = NULL;
        int n1 = 0, n2 = 0, nd = 0;

        /* ResNetBlock 第一层是 ELU，但它不修改残差分支。 */
        s = alloc(&act, (size_t)e->conv[base].in_ch * cur_len);
        if (s != QTTS_OK) goto cleanup;
        cudaMemcpy(act, cur, (size_t)e->conv[base].in_ch * cur_len * sizeof(float),
                   cudaMemcpyDeviceToDevice);
        elu_inplace(act, e->conv[base].in_ch * cur_len);
        if (stage == 0) {
            int shp[2] = {e->conv[base].in_ch, cur_len};
            dump_f32(dump, "res1_in.bin", act, shp, 2);
        }

        s = conv_forward(e, &e->conv[base], act, cur_len, &r1, &n1);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(r1);
        if (stage == 0) {
            int shp[2] = {e->conv[base].out_ch, n1};
            dump_f32(dump, "res1_c1.bin", r1, shp, 2);
        }
        elu_inplace(r1, e->conv[base].out_ch * n1);
        if (stage == 0) {
            int shp[2] = {e->conv[base].out_ch, n1};
            dump_f32(dump, "res1_c1e.bin", r1, shp, 2);
        }

        s = conv_forward(e, &e->conv[base + 1], r1, n1, &r2, &n2);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(r2);
        if (stage == 0) {
            int shp[2] = {e->conv[base + 1].out_ch, n2};
            dump_f32(dump, "res1_c2.bin", r2, shp, 2);
        }
        add_inplace(r2, cur, e->conv[base + 1].out_ch * n2);
        {
            char name[64]; int shp[2] = {e->conv[base + 1].out_ch, n2};
            snprintf(name, sizeof(name), "stage%d.bin", 1 + stage * 3);
            dump_f32(dump, name, r2, shp, 2);
        }
        elu_inplace(r2, e->conv[base + 1].out_ch * n2);
        {
            char name[64]; int shp[2] = {e->conv[base + 1].out_ch, n2};
            snprintf(name, sizeof(name), "stage%d.bin", 2 + stage * 3);
            dump_f32(dump, name, r2, shp, 2);
        }

        s = conv_forward(e, &e->conv[base + 2], r2, n2, &down, &nd);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(down);
        {
            char name[64]; int shp[2] = {e->conv[base + 2].out_ch, nd};
            snprintf(name, sizeof(name), "stage%d.bin", 3 + stage * 3);
            dump_f32(dump, name, down, shp, 2);
        }
        cur = down; cur_len = nd;
    }
    {
        float* a = NULL; int n = 0;
        elu_inplace(cur, e->conv[12].out_ch * cur_len);
        { int shp13[2] = {e->conv[12].out_ch, cur_len}; dump_f32(dump, "stage13.bin", cur, shp13, 2); }
        s = conv_forward(e, &e->conv[13], cur, cur_len, &a, &n);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(a);
        cur = a; cur_len = n;   /* [512, T] */
        { int shp14[2] = {e->conv[13].out_ch, cur_len}; dump_f32(dump, "stage14.bin", cur, shp14, 2); }
    }

    shp_enc[1] = cur_len;
    dump_f32(dump, "encoder_hidden.bin", cur, shp_enc, 2);

    /* ------------------------------------------ encoder transformer */
    s = alloc(&x, (size_t)512 * cur_len);
    if (s != QTTS_OK) goto cleanup;
    {
        dim3 grid((cur_len + 255) / 256, 512);
        kernel_transpose_ct<<<grid, 256>>>(cur, x, 512, cur_len);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) { codec_err("transpose: %s", cudaGetErrorString(ce)); s = QTTS_E_CUDA; goto cleanup; }

    {
        const int T = cur_len, H = 512, HD = 64, heads = 8;
        float *ln = NULL, *q = NULL, *k = NULL, *v = NULL, *att = NULL;
        float *o = NULL, *ln2 = NULL, *h1 = NULL, *h2 = NULL;
        s = alloc(&ln, (size_t)T * H);  if (s != QTTS_OK) goto cleanup;
        s = alloc(&q,  (size_t)T * H);  if (s != QTTS_OK) goto cleanup;
        s = alloc(&k,  (size_t)T * H);  if (s != QTTS_OK) goto cleanup;
        s = alloc(&v,  (size_t)T * H);  if (s != QTTS_OK) goto cleanup;
        s = alloc(&att,(size_t)T * H);  if (s != QTTS_OK) goto cleanup;
        s = alloc(&o,  (size_t)T * H);  if (s != QTTS_OK) goto cleanup;
        s = alloc(&ln2,(size_t)T * H);  if (s != QTTS_OK) goto cleanup;
        s = alloc(&h1, (size_t)T * 2048); if (s != QTTS_OK) goto cleanup;
        s = alloc(&h2, (size_t)T * H);  if (s != QTTS_OK) goto cleanup;

        for (int l = 0; l < 8; ++l) {
            const codec_tf_layer_t* t = &e->tf[l];
            layer_norm(x, (const float*)t->ln0_w.dptr, (const float*)t->ln0_b.dptr,
                       ln, T, H, 1e-5f);
            linear(e, &t->q, ln, q, T, H, H);
            linear(e, &t->k, ln, k, T, H, H);
            linear(e, &t->v, ln, v, T, H, H);

            kernel_rope<<<dim3(T, heads), HD / 2>>>(q, k, T, heads, HD, 10000.0f);

            dim3 ag(T, heads);
            size_t smem = (2 * (size_t)T + HD) * sizeof(float);
            kernel_causal_attention<<<ag, 256, smem>>>(q, k, v, att, T, heads, HD);
            linear(e, &t->o, att, o, T, H, H);
            kernel_scale_add_inplace<<<T, 256>>>(x, o,
                (const float*)t->scale0.dptr, T, H);

            layer_norm(x, (const float*)t->ln1_w.dptr, (const float*)t->ln1_b.dptr,
                       ln2, T, H, 1e-5f);
            linear(e, &t->fc1, ln2, h1, T, 2048, H);
            kernel_gelu_inplace<<<(T * 2048 + 255) / 256, 256>>>(h1, T * 2048);
            linear(e, &t->fc2, h1, h2, T, H, 2048);
            kernel_scale_add_inplace<<<T, 256>>>(x, h2,
                (const float*)t->scale1.dptr, T, H);
        }
        ce = cudaGetLastError();
        if (ce != cudaSuccess) { codec_err("transformer: %s", cudaGetErrorString(ce)); s = QTTS_E_CUDA; goto cleanup; }
        {
            int shp_tf[2] = {cur_len, 512};
            dump_f32(dump, "transformer_hidden.bin", x, shp_tf, 2);
        }
    }

    /* ------------------------------------------ downsample + split RVQ */
    {
        float* back = NULL; int nback = 0;
        s = alloc(&back, (size_t)512 * cur_len);
        if (s != QTTS_OK) goto cleanup;
        kernel_transpose_tc<<<dim3((cur_len + 255) / 256, 512), 256>>>(
            x, back, cur_len, 512);
        { int shp[2] = {512, cur_len}; dump_f32(dump, "downsample_input.bin", back, shp, 2); }
        s = conv_forward(e, &e->downsample, back, cur_len, &cur, &nback);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(cur);
        cur_len = nback;
    }
    {
        int shp_down[2] = {512, cur_len};
        dump_f32(dump, "downsample_hidden.bin", cur, shp_down, 2);
    }

    if (cudaMalloc((void**)&d_codes, (size_t)cur_len * QTTS_CODEC_NQ * sizeof(int)) != cudaSuccess) {
        codec_err("cudaMalloc codes failed"); s = QTTS_E_OOM; goto cleanup;
    }
    cudaMemset(d_codes, 0, (size_t)cur_len * QTTS_CODEC_NQ * sizeof(int));

    {
        const int T = cur_len, D = 256, K = 2048;
        float *sp = NULL, *ap = NULL, *res = NULL, *next = NULL;
        int splen = 0, aplen = 0;
        s = alloc(&sp,   (size_t)D * T); if (s != QTTS_OK) goto cleanup;
        s = alloc(&ap,   (size_t)D * T); if (s != QTTS_OK) goto cleanup;
        s = alloc(&res,  (size_t)D * T); if (s != QTTS_OK) goto cleanup;
        s = alloc(&next, (size_t)D * T); if (s != QTTS_OK) goto cleanup;

        s = conv_forward(e, &e->semantic.input_proj, cur, T, &sp, &splen);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(sp);
        { int shp[2] = {D, splen}; dump_f32(dump, "sem_proj.bin", sp, shp, 2); }
        { int shp_cb[2] = {2048, 256};
          dump_f32(dump, "sem_codebook.bin",
                   (const float*)e->semantic.layers[0].embed.dptr, shp_cb, 2); }
        cudaMemcpy(res, sp, (size_t)D * T * sizeof(float), cudaMemcpyDeviceToDevice);
        kernel_rvq_step<<<T, 256, (256 * 2) * sizeof(float)>>>(
            res, (const float*)e->semantic.layers[0].embed.dptr, next,
            d_codes, QTTS_CODEC_NQ, T, D, K);

        s = conv_forward(e, &e->acoustic.input_proj, cur, T, &ap, &aplen);
        if (s != QTTS_OK) goto cleanup;
        scratch.push_back(ap);
        { int shp[2] = {D, aplen}; dump_f32(dump, "ac_proj.bin", ap, shp, 2); }
        cudaMemcpy(res, ap, (size_t)D * T * sizeof(float), cudaMemcpyDeviceToDevice);
        for (int l = 0; l < e->acoustic.n_layers; ++l) {
            kernel_rvq_step<<<T, 256, (256 * 2) * sizeof(float)>>>(
                res, (const float*)e->acoustic.layers[l].embed.dptr, next,
                d_codes + l + 1, QTTS_CODEC_NQ, T, D, K);
            cudaMemcpy(res, next, (size_t)D * T * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        ce = cudaGetLastError();
        if (ce != cudaSuccess) { codec_err("rvq: %s", cudaGetErrorString(ce)); s = QTTS_E_CUDA; goto cleanup; }
    }

    cudaMemcpy(out_codes, d_codes,
               (size_t)cur_len * QTTS_CODEC_NQ * sizeof(int),
               cudaMemcpyDeviceToHost);
    {
        int shp_codes[2] = {cur_len, QTTS_CODEC_NQ};
        dump_i32(dump, "codes.bin", d_codes, shp_codes, 2);
    }
    *out_frames = cur_len;
    *out_quantizers = QTTS_CODEC_NQ;
    s = QTTS_OK;

cleanup:
    for (float* p : scratch) cudaFree(p);
    if (d_codes) cudaFree(d_codes);
    cudaGetLastError();  /* 清掉非致命错误，避免影响后续调用 */
    return s;
}
