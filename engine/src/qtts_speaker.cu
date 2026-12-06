/* ECAPA-TDNN 说话人编码器（voice clone 的 x-vector）。
 *
 * 上游：qwen_tts.core.models.modeling_qwen3_tts.Qwen3TTSSpeakerEncoder
 *   blocks[0]  : TimeDelayNetBlock(128 → 512, k=5, d=1) + ReLU
 *   blocks[1..3]: SqueezeExcitationRes2NetBlock(512 → 512)
 *                 tdnn1(k=1) → Res2Net(scale=8) → tdnn2(k=1) → SE → + residual
 *   mfa        : cat(blocks[1..3]) [1536, T] → TimeDelayNetBlock(1536,1536,k=1) + ReLU
 *   asp        : AttentiveStatisticsPooling(1536, attn=128) → [3072, 1]
 *   fc         : Conv1d(3072 → 2048, k=1) → squeeze(-1) → 2048 维 x-vector
 *
 * 所有 Conv1d 都是 padding="same" + padding_mode="reflect"，stride=1。
 * 权重从 model.safetensors 的 speaker_encoder.* 加载（仅 Base 模型带这 76 个张量），
 * 统一转 FP32 驻留显存；整条前向约 9 GFLOP，RTX 4090 上 10 ms 量级。
 */
#include "qtts_speaker.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

/* ------------------------------------------------------- 结构常量 */
#define SPK_MEL_DIM 128        /* config.mel_dim */
#define SPK_SEG_CH 512         /* enc_channels[1..3] */
#define SPK_SEG_N 3            /* 3 个 SE-Res2Net 块 */
#define SPK_SCALE 8            /* enc_res2net_scale */
#define SPK_SUB_CH (SPK_SEG_CH / SPK_SCALE)   /* 64 */
#define SPK_SE_CH 128          /* enc_se_channels */
#define SPK_MFA_CH 1536        /* enc_channels[4] */
#define SPK_ATTN_CH 128        /* enc_attention_channels */
#define SPK_ENC_DIM 2048       /* enc_dim */
#define SPK_ASP_IN (SPK_MFA_CH * 3)           /* 4608 */
#define SPK_ASP_EPS 1e-12f

/* enc_dilations = [1, 2, 3, 4, 1]：初始 TDNN 与 mfa 都是 1，
 * 三个 SE-Res2Net 块依次是 2 / 3 / 4（Res2Net 内部子块共用该值）。
 * 上游 k=3 时 same padding 因此是 2*(3-1) = 4，左右各 2。 */
static const int SPK_SEG_DIL[SPK_SEG_N] = { 2, 3, 4 };

#define SPK_BLK 256

/* ------------------------------------------------------------ 缓冲 */
typedef struct {
    float* p;
    size_t cap;   /* 容量（元素数） */
} spk_buf_t;

static float* buf_reserve(spk_buf_t* b, size_t n)
{
    if (b->p && b->cap >= n) return b->p;
    if (b->p) { cudaFree(b->p); b->p = nullptr; b->cap = 0; }
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) return nullptr;
    b->p = (float*)p;
    b->cap = n;
    return b->p;
}

/* ------------------------------------------------------------ kernel */
__global__ void k_im2col_reflect(const float* __restrict__ x, float* __restrict__ col,
                                 int C, int T, int K, int dilation, int pad_l)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * K * T;
    if (idx >= total) return;
    int t = (int)(idx % T);
    int r = (int)((idx / T) % K);
    int c = (int)(idx / ((size_t)T * K));
    int src = t + r * dilation - pad_l;
    if (src < 0) src = -src;
    if (src >= T) src = 2 * T - 2 - src;
    if (src < 0) src = 0;
    if (src >= T) src = T - 1;
    col[idx] = x[(size_t)c * T + src];
}

__global__ void k_add_bias_relu(float* __restrict__ y, const float* __restrict__ b,
                                int O, int T, int relu)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)O * T;
    if (idx >= total) return;
    int o = (int)(idx / T);
    float v = y[idx];
    if (b) v += b[o];
    if (relu && v < 0.0f) v = 0.0f;
    y[idx] = v;
}

__global__ void k_channel_mean(const float* __restrict__ x, float* __restrict__ out,
                               int C, int T)
{
    int c = blockIdx.x;
    const float* row = x + (size_t)c * T;
    __shared__ float red[SPK_BLK];
    float s = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) s += row[t];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[c] = red[0] / (float)T;
}

/* dst[c*T+t] = src[(src_off + c)*T + t]，c ∈ [0, n) */
__global__ void k_copy_chunk(const float* __restrict__ src, float* __restrict__ dst,
                             int T, int n, int src_off)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n * T;
    if (idx >= total) return;
    int c = (int)(idx / T);
    int t = (int)(idx % T);
    dst[idx] = src[(size_t)(src_off + c) * T + t];
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void k_sigmoid(float* __restrict__ v, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) v[idx] = 1.0f / (1.0f + expf(-v[idx]));
}

__global__ void k_scale_channel(float* __restrict__ x, const float* __restrict__ g,
                                int C, int T)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * T;
    if (idx >= total) return;
    x[idx] *= g[(size_t)(idx / T)];
}

__global__ void k_tanh(float* __restrict__ v, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) v[idx] = tanhf(v[idx]);
}

/* 全局统计（掩码恒为全 1）：mean / std，std 先 clamp(1e-12) 再开方 */
__global__ void k_asp_stats(const float* __restrict__ x, float* __restrict__ mean,
                            float* __restrict__ stdv, int C, int T)
{
    int c = blockIdx.x;
    const float* row = x + (size_t)c * T;
    __shared__ float red[SPK_BLK];
    float s = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) s += row[t];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    float m = red[0] / (float)T;
    if (threadIdx.x == 0) mean[c] = m;
    __syncthreads();

    float v = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float d = row[t] - m;
        v += d * d;
    }
    red[threadIdx.x] = v;
    __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float var = red[0] / (float)T;
        if (var < SPK_ASP_EPS) var = SPK_ASP_EPS;
        stdv[c] = sqrtf(var);
    }
}

/* [3C, T] = cat(x, mean 复制 T 份, std 复制 T 份) */
__global__ void k_asp_fill(const float* __restrict__ x, const float* __restrict__ mean,
                           const float* __restrict__ stdv, float* __restrict__ out,
                           int C, int T)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * 3 * T;
    if (idx >= total) return;
    int t = (int)(idx % T);
    int c = (int)((idx / T) % C);
    int part = (int)(idx / ((size_t)T * C));
    float v;
    if (part == 0) v = x[(size_t)c * T + t];
    else if (part == 1) v = mean[c];
    else v = stdv[c];
    out[idx] = v;
}

/* 每通道沿时间维 softmax（原地） */
__global__ void k_softmax_time(float* __restrict__ a, int C, int T)
{
    int c = blockIdx.x;
    float* row = a + (size_t)c * T;
    __shared__ float red[SPK_BLK];

    float m = -3.0e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, row[t]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + step]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();

    float s = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float e = expf(row[t] - m);
        row[t] = e;
        s += e;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    float inv = 1.0f / red[0];
    for (int t = threadIdx.x; t < T; t += blockDim.x) row[t] *= inv;
}

/* 注意力加权均值：out[c] = sum_t a[c,t] * x[c,t] */
__global__ void k_attn_mean(const float* __restrict__ a, const float* __restrict__ x,
                            float* __restrict__ out, int C, int T)
{
    int c = blockIdx.x;
    const float* ar = a + (size_t)c * T;
    const float* xr = x + (size_t)c * T;
    __shared__ float red[SPK_BLK];
    float s = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) s += ar[t] * xr[t];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[c] = red[0];
}

/* 注意力加权标准差：out[c] = sqrt(sum_t a*(x-mean)^2 + 1e-12) */
__global__ void k_attn_std(const float* __restrict__ a, const float* __restrict__ x,
                           const float* __restrict__ mean, float* __restrict__ out,
                           int C, int T)
{
    int c = blockIdx.x;
    const float* ar = a + (size_t)c * T;
    const float* xr = x + (size_t)c * T;
    float mu = mean[c];
    __shared__ float red[SPK_BLK];
    float s = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float d = xr[t] - mu;
        s += ar[t] * d * d;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float var = red[0];
        if (var < SPK_ASP_EPS) var = SPK_ASP_EPS;
        out[c] = sqrtf(var);
    }
}

/* ------------------------------------------------------- 对象定义 */
typedef struct {
    qtts_device_tensor_t tdnn1_w, tdnn1_b, tdnn2_w, tdnn2_b;
    qtts_device_tensor_t r2_w[SPK_SCALE - 1], r2_b[SPK_SCALE - 1];
    qtts_device_tensor_t se1_w, se1_b, se2_w, se2_b;
} spk_seg_t;

struct qtts_speaker_s {
    qtts_gpu_t* gpu;
    cudaStream_t stream;
    cublasHandle_t cublas;
    char dump_dir[512];

    qtts_device_tensor_t b0_w, b0_b;
    spk_seg_t seg[SPK_SEG_N];
    qtts_device_tensor_t mfa_w, mfa_b;
    qtts_device_tensor_t asp_tdnn_w, asp_tdnn_b, asp_conv_w, asp_conv_b;
    qtts_device_tensor_t fc_w, fc_b;

    spk_buf_t buf_a, buf_b, buf_c, buf_col, buf_asp;
};

/* ------------------------------------------------------------ 工具 */
static void spk_dump(const qtts_speaker_t* spk, const char* tag,
                     const float* dsrc, size_t count)
{
    if (!spk->dump_dir[0] || !dsrc || !count) return;
    float* host = (float*)malloc(count * sizeof(float));
    if (!host) return;
    if (cudaMemcpy(host, dsrc, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        free(host);
        return;
    }
    char path[768];
    snprintf(path, sizeof(path), "%s/spk_%s.f32", spk->dump_dir, tag);
    FILE* f = fopen(path, "wb");
    if (f) {
        fwrite(host, sizeof(float), count, f);
        fclose(f);
    }
    free(host);
}

#define CU_CHECK(expr)                                                                 \
    do {                                                                               \
        cudaError_t e_ = (expr);                                                       \
        if (e_ != cudaSuccess) {                                                       \
            fprintf(stderr, "[qtts_spk] %s:%d %s -> %s\n", __FILE__, __LINE__,          \
                    #expr, cudaGetErrorString(e_));                                    \
            return QTTS_E_CUDA;                                                        \
        }                                                                              \
    } while (0)

static inline int nblocks(size_t n) { return (int)((n + SPK_BLK - 1) / SPK_BLK); }

/* Conv1d same+reflect + 可选 bias/ReLU。x/y 为设备行主序 [C,T] / [O,T]。 */
static qtts_status_t spk_conv(qtts_speaker_t* spk,
                              const float* x, int C,
                              const qtts_device_tensor_t* w,
                              const qtts_device_tensor_t* bias,
                              float* y, int O, int K, int T,
                              int dilation, int relu, float* col)
{
    const int CK = C * K;
    const float* src = x;

    if (K > 1) {
        if (!col) return QTTS_E_INVALID_ARG;
        const int pad_l = ((K - 1) * dilation) / 2;
        const size_t total = (size_t)CK * T;
        k_im2col_reflect<<<nblocks(total), SPK_BLK, 0, spk->stream>>>(
            x, col, C, T, K, dilation, pad_l);
        src = col;
    }

    const float one = 1.0f, zero = 0.0f;
    cublasSetStream(spk->cublas, spk->stream);
    cublasStatus_t cs = cublasSgemm(spk->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   T, O, CK, &one,
                                   src, T,
                                   (const float*)w->dptr, CK,
                                   &zero, y, T);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[qtts_spk] cublasSgemm failed: %d (C=%d O=%d K=%d T=%d)\n",
                (int)cs, C, O, K, T);
        return QTTS_E_CUDA;
    }

    CU_CHECK(cudaGetLastError());
    k_add_bias_relu<<<nblocks((size_t)O * T), SPK_BLK, 0, spk->stream>>>(
        y, bias ? (const float*)bias->dptr : nullptr, O, T, relu);
    CU_CHECK(cudaGetLastError());
    return QTTS_OK;
}

/* --------------------------------------------------------- 权重加载 */
static qtts_status_t load_t(qtts_speaker_t* spk, qtts_device_tensor_t* t,
                            const qtts_safetensors_t* st, const char* name)
{
    qtts_status_t s = qtts_gpu_upload(spk->gpu, t, st, name, QTTS_DTYPE_F32);
    if (s != QTTS_OK) {
        fprintf(stderr, "[qtts_spk] 权重缺失或上传失败: %s\n", name);
        return s;
    }
    return QTTS_OK;
}

#define LOAD(dst, fmt, ...)                                                       \
    do {                                                                          \
        char nm_[192];                                                            \
        snprintf(nm_, sizeof(nm_), fmt, __VA_ARGS__);                             \
        qtts_status_t s_ = load_t(spk, &(dst), &st, nm_);                         \
        if (s_ != QTTS_OK) { qtts_safetensors_close(&st); return s_; }            \
    } while (0)

qtts_status_t qtts_speaker_load(qtts_speaker_t** out, qtts_gpu_t* gpu,
                                const char* model_dir)
{
    if (!out || !gpu || !model_dir) return QTTS_E_INVALID_ARG;
    *out = nullptr;

    qtts_speaker_t* spk = new (std::nothrow) qtts_speaker_t();
    if (!spk) return QTTS_E_OOM;
    memset(spk, 0, sizeof(*spk));
    spk->gpu = gpu;

    cudaStreamCreate(&spk->stream);
    if (cublasCreate(&spk->cublas) != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(spk->stream);
        delete spk;
        return QTTS_E_CUDA;
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/model.safetensors", model_dir);

    qtts_safetensors_t st;
    memset(&st, 0, sizeof(st));
    qtts_status_t s = qtts_safetensors_open(&st, path);
    if (s != QTTS_OK) {
        fprintf(stderr, "[qtts_spk] 打开 %s 失败: %s\n", path, qtts_status_name(s));
        qtts_speaker_free(spk);
        return s;
    }

    if (!qtts_safetensors_find(&st, "speaker_encoder.blocks.0.conv.weight")) {
        fprintf(stderr, "[qtts_spk] %s 不含 speaker_encoder（Base 模型才有）\n", path);
        qtts_safetensors_close(&st);
        qtts_speaker_free(spk);
        return QTTS_E_MODEL;
    }

    LOAD(spk->b0_w, "%s", "speaker_encoder.blocks.0.conv.weight");
    LOAD(spk->b0_b, "%s", "speaker_encoder.blocks.0.conv.bias");

    for (int i = 0; i < SPK_SEG_N; ++i) {
        spk_seg_t* g = &spk->seg[i];
        int bi = i + 1;
        LOAD(g->tdnn1_w, "speaker_encoder.blocks.%d.tdnn1.conv.weight", bi);
        LOAD(g->tdnn1_b, "speaker_encoder.blocks.%d.tdnn1.conv.bias", bi);
        LOAD(g->tdnn2_w, "speaker_encoder.blocks.%d.tdnn2.conv.weight", bi);
        LOAD(g->tdnn2_b, "speaker_encoder.blocks.%d.tdnn2.conv.bias", bi);
        for (int k = 0; k < SPK_SCALE - 1; ++k) {
            LOAD(g->r2_w[k], "speaker_encoder.blocks.%d.res2net_block.blocks.%d.conv.weight", bi, k);
            LOAD(g->r2_b[k], "speaker_encoder.blocks.%d.res2net_block.blocks.%d.conv.bias", bi, k);
        }
        LOAD(g->se1_w, "speaker_encoder.blocks.%d.se_block.conv1.weight", bi);
        LOAD(g->se1_b, "speaker_encoder.blocks.%d.se_block.conv1.bias", bi);
        LOAD(g->se2_w, "speaker_encoder.blocks.%d.se_block.conv2.weight", bi);
        LOAD(g->se2_b, "speaker_encoder.blocks.%d.se_block.conv2.bias", bi);
    }

    LOAD(spk->mfa_w, "%s", "speaker_encoder.mfa.conv.weight");
    LOAD(spk->mfa_b, "%s", "speaker_encoder.mfa.conv.bias");
    LOAD(spk->asp_tdnn_w, "%s", "speaker_encoder.asp.tdnn.conv.weight");
    LOAD(spk->asp_tdnn_b, "%s", "speaker_encoder.asp.tdnn.conv.bias");
    LOAD(spk->asp_conv_w, "%s", "speaker_encoder.asp.conv.weight");
    LOAD(spk->asp_conv_b, "%s", "speaker_encoder.asp.conv.bias");
    LOAD(spk->fc_w, "%s", "speaker_encoder.fc.weight");
    LOAD(spk->fc_b, "%s", "speaker_encoder.fc.bias");

    qtts_safetensors_close(&st);
    *out = spk;
    return QTTS_OK;
}

void qtts_speaker_free(qtts_speaker_t* spk)
{
    if (!spk) return;

    qtts_device_tensor_t* ts[] = {
        &spk->b0_w, &spk->b0_b, &spk->mfa_w, &spk->mfa_b,
        &spk->asp_tdnn_w, &spk->asp_tdnn_b, &spk->asp_conv_w, &spk->asp_conv_b,
        &spk->fc_w, &spk->fc_b,
    };
    for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); ++i) {
        if (ts[i]->dptr) cudaFree(ts[i]->dptr);
        memset(ts[i], 0, sizeof(*ts[i]));
    }
    for (int i = 0; i < SPK_SEG_N; ++i) {
        spk_seg_t* g = &spk->seg[i];
        qtts_device_tensor_t* seg_ts[] = {
            &g->tdnn1_w, &g->tdnn1_b, &g->tdnn2_w, &g->tdnn2_b,
            &g->se1_w, &g->se1_b, &g->se2_w, &g->se2_b,
        };
        for (size_t k = 0; k < sizeof(seg_ts) / sizeof(seg_ts[0]); ++k) {
            if (seg_ts[k]->dptr) cudaFree(seg_ts[k]->dptr);
            memset(seg_ts[k], 0, sizeof(*seg_ts[k]));
        }
        for (int k = 0; k < SPK_SCALE - 1; ++k) {
            if (g->r2_w[k].dptr) cudaFree(g->r2_w[k].dptr);
            if (g->r2_b[k].dptr) cudaFree(g->r2_b[k].dptr);
            memset(&g->r2_w[k], 0, sizeof(qtts_device_tensor_t));
            memset(&g->r2_b[k], 0, sizeof(qtts_device_tensor_t));
        }
    }

    spk_buf_t* bufs[] = { &spk->buf_a, &spk->buf_b, &spk->buf_c, &spk->buf_col, &spk->buf_asp };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
        if (bufs[i]->p) cudaFree(bufs[i]->p);
    }

    if (spk->cublas) cublasDestroy(spk->cublas);
    if (spk->stream) cudaStreamDestroy(spk->stream);
    delete spk;
}

const char* qtts_speaker_set_dump_dir(qtts_speaker_t* spk, const char* dir)
{
    static char prev[512];
    if (!spk) return prev;
    memcpy(prev, spk->dump_dir, sizeof(prev));
    if (dir) snprintf(spk->dump_dir, sizeof(spk->dump_dir), "%s", dir);
    else spk->dump_dir[0] = '\0';
    return prev;
}

/* 一层 SE-Res2Net：tdnn1 → res2net → tdnn2 → SE → + residual */
static qtts_status_t spk_seg_forward(qtts_speaker_t* spk, int seg, int T,
                                     float* in, float* out,
                                     float* t1, float* col, float* ch_in, float* ch_out,
                                     float* se_mid, float* se_out)
{
    const spk_seg_t* g = &spk->seg[seg];
    qtts_status_t s;
    const int dbg = (spk->dump_dir[0] && seg == 0);

    s = spk_conv(spk, in, SPK_SEG_CH, &g->tdnn1_w, &g->tdnn1_b,
                 t1, SPK_SEG_CH, 1, T, 1, 1, col);
    if (s != QTTS_OK) return s;
    if (dbg) spk_dump(spk, "seg0_tdnn1", t1, (size_t)SPK_SEG_CH * T);

    /* Res2Net：块 0 直通，块 i(>=1) 输入 = x_i + out_{i-1}，原地演进 t1 */
    for (int i = 1; i < SPK_SCALE; ++i) {
        const int off = i * SPK_SUB_CH;
        size_t total = (size_t)SPK_SUB_CH * T;
        k_copy_chunk<<<nblocks(total), SPK_BLK, 0, spk->stream>>>(
            t1, ch_in, T, SPK_SUB_CH, off);
        if (i >= 2) {
            const float* prev = t1 + (size_t)(off - SPK_SUB_CH) * T;
            k_add_inplace<<<nblocks(total), SPK_BLK, 0, spk->stream>>>(ch_in, prev, total);
        }
        CU_CHECK(cudaGetLastError());
        s = spk_conv(spk, ch_in, SPK_SUB_CH, &g->r2_w[i - 1], &g->r2_b[i - 1],
                     ch_out, SPK_SUB_CH, 3, T, SPK_SEG_DIL[seg], 1, col);
        if (s != QTTS_OK) return s;
        k_copy_chunk<<<nblocks(total), SPK_BLK, 0, spk->stream>>>(
            ch_out, t1 + (size_t)off * T, T, SPK_SUB_CH, 0);
        CU_CHECK(cudaGetLastError());
    }
    if (dbg) {
        spk_dump(spk, "seg0_res2net", t1, (size_t)SPK_SEG_CH * T);
        for (int i = 0; i < SPK_SCALE; ++i) {
            char tag[24];
            snprintf(tag, sizeof(tag), "seg0_r2_chunk%d", i);
            spk_dump(spk, tag, t1 + (size_t)i * SPK_SUB_CH * T,
                     (size_t)SPK_SUB_CH * T);
        }
    }

    s = spk_conv(spk, t1, SPK_SEG_CH, &g->tdnn2_w, &g->tdnn2_b,
                 out, SPK_SEG_CH, 1, T, 1, 1, col);
    if (s != QTTS_OK) return s;
    if (dbg) spk_dump(spk, "seg0_tdnn2", out, (size_t)SPK_SEG_CH * T);

    /* SE：时间维均值 → conv1(512→128)+ReLU → conv2(128→512) → sigmoid → 逐通道乘 */
    k_channel_mean<<<SPK_SEG_CH, SPK_BLK, 0, spk->stream>>>(out, se_mid, SPK_SEG_CH, T);
    CU_CHECK(cudaGetLastError());
    if (dbg) spk_dump(spk, "seg0_se_mean", se_mid, SPK_SEG_CH);
    s = spk_conv(spk, se_mid, SPK_SEG_CH, &g->se1_w, &g->se1_b,
                 se_out, SPK_SE_CH, 1, 1, 1, 1, col);
    if (s != QTTS_OK) return s;
    s = spk_conv(spk, se_out, SPK_SE_CH, &g->se2_w, &g->se2_b,
                 se_mid, SPK_SEG_CH, 1, 1, 1, 0, col);
    if (s != QTTS_OK) return s;
    k_sigmoid<<<nblocks(SPK_SEG_CH), SPK_BLK, 0, spk->stream>>>(se_mid, SPK_SEG_CH);
    k_scale_channel<<<nblocks((size_t)SPK_SEG_CH * T), SPK_BLK, 0, spk->stream>>>(
        out, se_mid, SPK_SEG_CH, T);
    CU_CHECK(cudaGetLastError());
    if (dbg) spk_dump(spk, "seg0_se", out, (size_t)SPK_SEG_CH * T);

    k_add_inplace<<<nblocks((size_t)SPK_SEG_CH * T), SPK_BLK, 0, spk->stream>>>(
        out, in, (size_t)SPK_SEG_CH * T);
    CU_CHECK(cudaGetLastError());
    if (dbg) spk_dump(spk, "seg0_segout", out, (size_t)SPK_SEG_CH * T);
    return QTTS_OK;
}

qtts_status_t qtts_speaker_embed(qtts_speaker_t* spk,
                                 const float* samples, int n_samples,
                                 float* out_emb)
{
    if (!spk || !samples || n_samples <= 0 || !out_emb) return QTTS_E_INVALID_ARG;

    /* 1) host 侧 log-mel */
    float* mel = nullptr;
    int n_mels = 0, T = 0;
    qtts_status_t s = qtts_mel_compute(samples, n_samples, 24000, &mel, &n_mels, &T);
    if (s != QTTS_OK) return s;
    if (n_mels != SPK_MEL_DIM) { qtts_mel_free(mel); return QTTS_E_MODEL; }

    /* 2) 工作区 */
    const size_t need_c = (size_t)SPK_MFA_CH * T;
    const size_t need_col = (size_t)SPK_SEG_CH * 5 * T;    /* 最大 im2col: k=5, C=128→640，留足 */
    const size_t need_ch = (size_t)SPK_SUB_CH * T;
    const size_t need_asp = (size_t)SPK_ASP_IN * T;
    /* 尾部小张量：mean/std/attn_mean/attn_std(4×1536) + se_mid(512) + se_out(128)
     *               + pool(3072) + fc(2048) = 12288 */
    const size_t need_small = 16384;

    float* d_x = buf_reserve(&spk->buf_a, need_c);
    float* d_b = buf_reserve(&spk->buf_b, need_c);
    float* d_t = buf_reserve(&spk->buf_c, need_c + 2 * need_ch + need_small);
    float* d_col = buf_reserve(&spk->buf_col, need_col);
    float* d_asp = buf_reserve(&spk->buf_asp, need_asp);
    if (!d_x || !d_b || !d_t || !d_col || !d_asp) {
        qtts_mel_free(mel);
        return QTTS_E_OOM;
    }

    float* d_ch_in = d_t + need_c;
    float* d_ch_out = d_ch_in + need_ch;
    float* d_mean = d_ch_out + need_ch;              /* [1536] */
    float* d_std = d_mean + SPK_MFA_CH;              /* [1536] */
    float* d_se_mid = d_std + SPK_MFA_CH;            /* [512] */
    float* d_se_out = d_se_mid + SPK_SEG_CH;         /* [128] */
    float* d_attn_mean = d_se_out + SPK_SE_CH;       /* [1536] */
    float* d_attn_std = d_attn_mean + SPK_MFA_CH;    /* [1536] */
    float* d_pool = d_attn_std + SPK_MFA_CH;         /* [3072] */
    float* d_fc = d_pool + SPK_MFA_CH * 2;           /* [2048] */

    /* 3) mel → device（[128, T] 行主序） */
    cudaError_t ce = cudaMemcpyAsync(d_x, mel, sizeof(float) * (size_t)n_mels * T,
                                     cudaMemcpyHostToDevice, spk->stream);
    if (ce != cudaSuccess) {
        qtts_mel_free(mel);
        fprintf(stderr, "[qtts_spk] mel 上传失败: %s\n", cudaGetErrorString(ce));
        return QTTS_E_CUDA;
    }
    if (spk->dump_dir[0]) spk_dump(spk, "mel", d_x, (size_t)n_mels * T);

    /* 4) blocks[0]：128 → 512，k=5 */
    s = spk_conv(spk, d_x, SPK_MEL_DIM, &spk->b0_w, &spk->b0_b,
                 d_b, SPK_SEG_CH, 5, T, 1, 1, d_col);
    qtts_mel_free(mel);
    if (s != QTTS_OK) return s;
    if (spk->dump_dir[0]) spk_dump(spk, "b0", d_b, (size_t)SPK_SEG_CH * T);

    /* 5) blocks[1..3]：三个块的输出必须同时存活（mfa 要 cat），
     * 直接写进 d_asp 的前 1536 通道区——那正是 mfa 的输入布局。
     * 块 i 的输出即块 i+1 的残差输入，区段互不重叠。 */
    float* cur_in = d_b;
    qtts_status_t ss = QTTS_OK;
    for (int i = 0; i < SPK_SEG_N; ++i) {
        float* dst = d_asp + (size_t)i * SPK_SEG_CH * T;
        ss = spk_seg_forward(spk, i, T, cur_in, dst, d_t, d_col,
                             d_ch_in, d_ch_out, d_se_mid, d_se_out);
        if (ss != QTTS_OK) break;
        if (spk->dump_dir[0]) {
            char tag[16];
            snprintf(tag, sizeof(tag), "b%d", i + 1);
            spk_dump(spk, tag, dst, (size_t)SPK_SEG_CH * T);
        }
        cur_in = dst;
    }
    if (ss != QTTS_OK) return ss;

    /* 6) mfa：cat → 1536 通道，k=1 */
    {
        float* mfa_out = d_x;   /* 复用 d_x（mel 已释放） */
        s = spk_conv(spk, d_asp, SPK_MFA_CH, &spk->mfa_w, &spk->mfa_b,
                     mfa_out, SPK_MFA_CH, 1, T, 1, 1, d_col);
        if (s != QTTS_OK) return s;
        if (spk->dump_dir[0]) spk_dump(spk, "mfa", mfa_out, (size_t)SPK_MFA_CH * T);

        /* 7) ASP */
        k_asp_stats<<<SPK_MFA_CH, SPK_BLK, 0, spk->stream>>>(mfa_out, d_mean, d_std,
                                                             SPK_MFA_CH, T);
        CU_CHECK(cudaGetLastError());
        k_asp_fill<<<nblocks((size_t)SPK_ASP_IN * T), SPK_BLK, 0, spk->stream>>>(
            mfa_out, d_mean, d_std, d_asp, SPK_MFA_CH, T);
        CU_CHECK(cudaGetLastError());

        /* tdnn(4608→128) + ReLU → tanh → conv(128→1536) */
        s = spk_conv(spk, d_asp, SPK_ASP_IN, &spk->asp_tdnn_w, &spk->asp_tdnn_b,
                     d_b, SPK_ATTN_CH, 1, T, 1, 1, d_col);
        if (s != QTTS_OK) return s;
        k_tanh<<<nblocks((size_t)SPK_ATTN_CH * T), SPK_BLK, 0, spk->stream>>>(
            d_b, (size_t)SPK_ATTN_CH * T);
        CU_CHECK(cudaGetLastError());
        s = spk_conv(spk, d_b, SPK_ATTN_CH, &spk->asp_conv_w, &spk->asp_conv_b,
                     d_t, SPK_MFA_CH, 1, T, 1, 0, d_col);
        if (s != QTTS_OK) return s;

        k_softmax_time<<<SPK_MFA_CH, SPK_BLK, 0, spk->stream>>>(d_t, SPK_MFA_CH, T);
        CU_CHECK(cudaGetLastError());
        k_attn_mean<<<SPK_MFA_CH, SPK_BLK, 0, spk->stream>>>(d_t, mfa_out, d_attn_mean,
                                                             SPK_MFA_CH, T);
        k_attn_std<<<SPK_MFA_CH, SPK_BLK, 0, spk->stream>>>(d_t, mfa_out, d_attn_mean,
                                                            d_attn_std, SPK_MFA_CH, T);
        CU_CHECK(cudaGetLastError());

        cudaMemcpyAsync(d_pool, d_attn_mean, sizeof(float) * SPK_MFA_CH,
                        cudaMemcpyDeviceToDevice, spk->stream);
        cudaMemcpyAsync(d_pool + SPK_MFA_CH, d_attn_std, sizeof(float) * SPK_MFA_CH,
                        cudaMemcpyDeviceToDevice, spk->stream);
        if (spk->dump_dir[0]) spk_dump(spk, "asp", d_pool, (size_t)SPK_MFA_CH * 2);

        /* 8) fc：3072 → 2048，k=1 */
        s = spk_conv(spk, d_pool, SPK_MFA_CH * 2, &spk->fc_w, &spk->fc_b,
                     d_fc, SPK_ENC_DIM, 1, 1, 1, 0, d_col);
        if (s != QTTS_OK) return s;
        if (spk->dump_dir[0]) spk_dump(spk, "fc", d_fc, SPK_ENC_DIM);
    }

    CU_CHECK(cudaMemcpyAsync(out_emb, d_fc, sizeof(float) * SPK_ENC_DIM,
                             cudaMemcpyDeviceToHost, spk->stream));
    CU_CHECK(cudaStreamSynchronize(spk->stream));
    if (spk->dump_dir[0]) {
        /* host 侧已拿到结果，落盘 emb 便于与上游比对 */
        char path[768];
        snprintf(path, sizeof(path), "%s/spk_emb.f32", spk->dump_dir);
        FILE* f = fopen(path, "wb");
        if (f) { fwrite(out_emb, sizeof(float), SPK_ENC_DIM, f); fclose(f); }
    }
    return QTTS_OK;
}

qtts_status_t qtts_spk_conv1d(qtts_gpu_t* gpu, void* cublas_handle,
                              const qtts_device_tensor_t* x,
                              const qtts_device_tensor_t* w,
                              const qtts_device_tensor_t* bias,
                              qtts_device_tensor_t* y,
                              int dilation, int relu)
{
    (void)gpu;
    if (!cublas_handle || !x || !w || !y) return QTTS_E_INVALID_ARG;
    if (x->ndim != 2 || w->ndim != 3 || y->ndim != 2) return QTTS_E_INVALID_ARG;

    const int C = (int)x->shape[0], T = (int)x->shape[1];
    const int O = (int)w->shape[0];
    const int K = (int)w->shape[2];
    if ((int)w->shape[1] != C || (int)y->shape[0] != O || (int)y->shape[1] != T) {
        return QTTS_E_INVALID_ARG;
    }

    qtts_speaker_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.cublas = (cublasHandle_t)cublas_handle;
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    tmp.stream = st;

    float* col = nullptr;
    if (K > 1) {
        const size_t need = (size_t)C * K * T;
        if (cudaMalloc((void**)&col, need * sizeof(float)) != cudaSuccess) {
            cudaStreamDestroy(st);
            return QTTS_E_OOM;
        }
    }
    qtts_status_t s = spk_conv(&tmp, (const float*)x->dptr, C, w, bias,
                               (float*)y->dptr, O, K, T, dilation, relu, col);
    if (col) cudaFree(col);
    cudaStreamSynchronize(st);
    cudaStreamDestroy(st);
    return s;
}
