/* Qwen3-TTS 12Hz 声码器 CUDA 前向实现。
 * 张量统一采用 channel-first [C,T] 布局；transformer 段采用 [T,D]；
 * 注意力 Q/K/V 采用 [H,T,D]。所有算子为手写 CUDA，不依赖 libtorch。
 */
#include "qtts_vocoder.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define VOCS_CHECK(call, msg)                                               \
    do {                                                                    \
        cudaError_t e_ = (call);                                            \
        if (e_ != cudaSuccess) {                                            \
            snprintf(err, err_size, "%s: %s", msg, cudaGetErrorString(e_)); \
            return QTTS_E_CUDA;                                             \
        }                                                                   \
    } while (0)

struct VocBufPool {
    std::vector<void*> ptrs;
    float* alloc(size_t n, char* err, size_t err_size) {
        float* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(float));
        if (e != cudaSuccess) {
            snprintf(err, err_size, "cudaMalloc(%zu floats): %s", n, cudaGetErrorString(e));
            return nullptr;
        }
        ptrs.push_back(p);
        return p;
    }
    ~VocBufPool() { for (void* p : ptrs) cudaFree(p); }
};

/* 仅在 QTTS_VOC_DUMP_DIR 设置时导出中间张量，用于与离线 golden 对齐。 */
static void voc_dump(const char* name, const float* d, size_t n)
{
    const char* dir = getenv("QTTS_VOC_DUMP_DIR");
    if (!dir || !*dir || !d) return;
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE* f = fopen(path, "wb");
    if (f) { fwrite(h.data(), sizeof(float), n, f); fclose(f); }
}

/* ------------------------------------------------------------------ 基础算子 */

/* Y[M,T] = W[M,K] * X[K,T] */
__global__ void k_matmul(const float* __restrict__ W, const float* __restrict__ X,
                         float* __restrict__ Y, int M, int K, int T)
{
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || t >= T) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += W[(size_t)m * K + k] * X[(size_t)k * T + t];
    Y[(size_t)m * T + t] = acc;
}

static void matmul(const float* W, const float* X, float* Y,
                   int M, int K, int T)
{
    dim3 th(16, 16);
    dim3 gr((T + 15) / 16, (M + 15) / 16);
    k_matmul<<<gr, th>>>(W, X, Y, M, K, T);
}

__global__ void k_add_bias(float* __restrict__ Y, const float* __restrict__ B,
                           int M, int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < M * T) Y[idx] += B[idx / T];
}

/* [C,T] -> [T,C] */
__global__ void k_transpose(const float* __restrict__ X, float* __restrict__ Y,
                            int C, int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = idx % C, t = idx / C;
    if (t < T) Y[(size_t)t * C + c] = X[(size_t)c * T + t];
}

static void transpose(const float* X, float* Y, int C, int T)
{
    k_transpose<<<((size_t)C * T + 255) / 256, 256>>>(X, Y, C, T);
}

/* [T,C] -> [C,T]，与上面的 k_transpose 方向相反。 */
__global__ void k_transpose_tc(const float* __restrict__ X, float* __restrict__ Y,
                               int T, int C)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = idx % C, t = idx / C;
    if (t < T) Y[(size_t)c * T + t] = X[(size_t)t * C + c];
}

static void transpose_tc(const float* X, float* Y, int T, int C)
{
    k_transpose_tc<<<((size_t)T * C + 255) / 256, 256>>>(X, Y, T, C);
}

/* 因果卷积：X[C,T] -> Y[OC,T]，左侧补 (K-1)*dilation 个 0。 */
__global__ void k_conv1d(const float* __restrict__ X, const float* __restrict__ W,
                         const float* __restrict__ B, float* __restrict__ Y,
                         int T, int OC, int K, int cin, int groups, int dilation)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int oc = idx / T, t = idx % T;
    if (oc >= OC) return;
    float acc = B ? B[oc] : 0.f;
    const float* wrow = W + (size_t)oc * cin * K;
    int ic0 = (oc / (OC / groups)) * cin;
    for (int j = 0; j < cin; ++j) {
        int ic = ic0 + j;
        const float* xrow = X + (size_t)ic * T;
        const float* w = wrow + (size_t)j * K;
        for (int k = 0; k < K; ++k) {
            int src = t - (K - 1 - k) * dilation;
            if (src >= 0) acc += w[k] * xrow[src];
        }
    }
    Y[(size_t)oc * T + t] = acc;
}

static void conv1d(const float* X, int T,
                   const qtts_device_tensor_t* Wt, const qtts_device_tensor_t* Bt,
                   int OC, int groups, int dilation, float* Y)
{
    const float* W = (const float*)Wt->dptr;
    const float* B = Bt && Bt->dptr ? (const float*)Bt->dptr : nullptr;
    int K = (int)Wt->shape[2];
    int C = (int)Wt->shape[1] * groups;
    k_conv1d<<<((size_t)OC * T + 255) / 256, 256>>>(
        X, W, B, Y, T, OC, K, C / groups, groups, dilation);
}

/* ConvTranspose1d：X[IC,T] -> Y[OC,T*S]，核宽 K，裁掉右 padding(K-S)。 */
__global__ void k_convtrans(const float* __restrict__ X, const float* __restrict__ W,
                            const float* __restrict__ B, float* __restrict__ Y,
                            int IC, int T, int OC, int K, int S)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int ot = idx % (T * S), oc = idx / (T * S);
    if (oc >= OC) return;
    float acc = B ? B[oc] : 0.f;
    for (int ic = 0; ic < IC; ++ic) {
        const float* xrow = X + (size_t)ic * T;
        const float* wrow = W + ((size_t)ic * OC + oc) * K;
        for (int k = 0; k < K; ++k) {
            int pos = ot - k;
            if (pos < 0 || pos % S != 0) continue;
            int src = pos / S;
            if (src < T) acc += xrow[src] * wrow[k];
        }
    }
    Y[(size_t)oc * (T * S) + ot] = acc;
}

static void convtrans(const float* X, int IC, int T,
                      const qtts_device_tensor_t* Wt, const qtts_device_tensor_t* Bt,
                      int OC, int S, float* Y)
{
    const float* W = (const float*)Wt->dptr;
    const float* B = Bt && Bt->dptr ? (const float*)Bt->dptr : nullptr;
    int K = (int)Wt->shape[2];
    k_convtrans<<<((size_t)OC * T * S + 255) / 256, 256>>>(
        X, W, B, Y, IC, T, OC, K, S);
}

__global__ void k_snake(float* __restrict__ X, const float* __restrict__ A,
                        const float* __restrict__ B, int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = idx / T;
    float a = expf(A[c]), b = expf(B[c]);
    float& x = X[idx];
    float s = sinf(x * a);
    x += (1.f / (b + 1e-9f)) * s * s;
}

static void snake(float* X, const qtts_device_tensor_t* At,
                  const qtts_device_tensor_t* Bt, int C, int T)
{
    k_snake<<<((size_t)C * T + 255) / 256, 256>>>(
        X, (const float*)At->dptr, (const float*)Bt->dptr, T);
}

__global__ void k_rms_norm(const float* __restrict__ X, const float* __restrict__ W,
                           float* __restrict__ Y, int D, float eps)
{
    int t = blockIdx.x;
    extern __shared__ float smem[];
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = X[(size_t)t * D + d];
        ss += val * val;
    }
    smem[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        Y[(size_t)t * D + d] = X[(size_t)t * D + d] * inv * W[d];
}

static void rms_norm(const float* X, const qtts_device_tensor_t* Wt,
                     float* Y, int T, int D, float eps)
{
    k_rms_norm<<<T, 256, 256 * sizeof(float)>>>(
        X, (const float*)Wt->dptr, Y, D, eps);
}

__global__ void k_layer_norm(const float* __restrict__ X,
                             const float* __restrict__ W, const float* __restrict__ B,
                             float* __restrict__ Y, int D, float eps)
{
    int t = blockIdx.x;
    extern __shared__ float smem[];
    float ss = 0.f, sq = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = X[(size_t)t * D + d];
        ss += val; sq += val * val;
    }
    smem[threadIdx.x] = ss;
    smem[256 + threadIdx.x] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem[threadIdx.x] += smem[threadIdx.x + s];
            smem[256 + threadIdx.x] += smem[256 + threadIdx.x + s];
        }
        __syncthreads();
    }
    float mean = smem[0] / D;
    float var = smem[256] / D - mean * mean;
    float inv = rsqrtf(var + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = (X[(size_t)t * D + d] - mean) * inv;
        Y[(size_t)t * D + d] = val * W[d] + B[d];
    }
}

static void layer_norm(const float* X, const qtts_device_tensor_t* Wt,
                       const qtts_device_tensor_t* Bt, float* Y,
                       int T, int D, float eps)
{
    k_layer_norm<<<T, 256, 512 * sizeof(float)>>>(
        X, (const float*)Wt->dptr, (const float*)Bt->dptr, Y, D, eps);
}

__global__ void k_gelu(float* __restrict__ X, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = X[i];
        X[i] = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    }
}

__global__ void k_silu_mul(const float* __restrict__ G, const float* __restrict__ U,
                           float* __restrict__ Y, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) Y[i] = (G[i] / (1.f + expf(-G[i]))) * U[i];
}

__global__ void k_res_scale(const float* __restrict__ R, const float* __restrict__ V,
                            const float* __restrict__ S, float* __restrict__ Y,
                            int T, int D)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < T * D) Y[idx] = R[idx] + V[idx] * S[idx % D];
}

__global__ void k_add_res(float* __restrict__ X, const float* __restrict__ R, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] += R[i];
}

__global__ void k_mul_gamma(float* __restrict__ X, const float* __restrict__ G,
                            int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < 1024 * T) X[idx] *= G[idx / T];
}

__global__ void k_scale_clamp(float* __restrict__ X, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = X[i];
        X[i] = v > 1.f ? 1.f : (v < -1.f ? -1.f : v);
    }
}

/* 源 [T,H*D] -> 目标 [H,T,D]，mode 0=Q/1=K 施加 RoPE，2=V 仅重排。 */
__global__ void k_qkv_rope(const float* __restrict__ Src, float* __restrict__ Dst,
                           int T, int H, int D, int mode, float scale)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int d = idx % D;
    int hd = idx / D;
    int t = hd % T, h = hd / T;
    if (h >= H) return;
    int half = D / 2;
    int inv_idx = d % half;
    float freq = (float)t * powf(10000.f, -2.f * (float)inv_idx / (float)D) * scale;
    float c = cosf(freq), s = sinf(freq);
    /* 源是 matmul 的 channel-first 输出 [HD,T]。 */
    size_t cb = (size_t)(h * D) * T + t;
    float v = Src[cb + (size_t)d * T];
    if (mode == 2) {
        Dst[idx] = v;
    } else {
        int other = d < half ? d + half : d - half;
        float vo = Src[cb + (size_t)other * T];
        float rot = d < half ? -vo : vo;
        Dst[idx] = v * c + rot * s;
    }
}

/* 滑动窗口因果注意力：Q/K/V [H,T,D] -> O [T,H*D] */
__global__ void k_attention(const float* __restrict__ Q, const float* __restrict__ K,
                            const float* __restrict__ V, float* __restrict__ O,
                            int T, int D, int window)
{
    constexpr int H = 16;
    int h = blockIdx.x, i = blockIdx.y;
    extern __shared__ float sh[];
    float* scores = sh;             /* [T+2] */
    float* out = sh + T + 2;        /* [D] */

    for (int j = 0; j < T; ++j) {
        float s = 0.f;
        if (j <= i && i - j < window) {
            for (int d = threadIdx.x; d < D; d += blockDim.x)
                s += Q[((size_t)h * T + i) * D + d] * K[((size_t)h * T + j) * D + d];
        }
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_down_sync(0xffffffff, s, off);
        __shared__ float warp_s[8];
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        if (lane == 0) warp_s[wid] = s;
        __syncthreads();
        if (wid == 0) {
            float wv = threadIdx.x < 8 ? warp_s[threadIdx.x] : 0.f;
            for (int off = 16; off > 0; off >>= 1)
                wv += __shfl_down_sync(0xffffffff, wv, off);
            if (threadIdx.x == 0)
                scores[j] = (j <= i && i - j < window)
                          ? wv * rsqrtf((float)D) : -1e9f;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mx = -1e9f;
        for (int j = 0; j < T; ++j) mx = fmaxf(mx, scores[j]);
        scores[T] = mx;
    }
    __syncthreads();
    float mx = scores[T];
    if (threadIdx.x == 0) {
        float den = 0.f;
        for (int j = 0; j < T; ++j) {
            float e = expf(scores[j] - mx);
            scores[j] = e;
            den += e;
        }
        scores[T + 1] = den;
    }
    __syncthreads();
    float den = scores[T + 1];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < T; ++j)
            acc += (scores[j] / den) * V[((size_t)h * T + j) * D + d];
        out[d] = acc;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        O[((size_t)i * H + h) * D + d] = out[d];
}

/* RVQ：codes[T,16] -> hidden[512,T] */
__global__ void k_rvq(const int* __restrict__ Codes,
                      const float* __restrict__ S0, const float* __restrict__ U0,
                      const float* __restrict__ S1, const float* __restrict__ U1,
                      const float* __restrict__ P0, const float* __restrict__ P1,
                      float* __restrict__ Y, int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int oc = idx / T, t = idx % T;
    if (oc >= 512) return;
    const float* W0 = P0 + (size_t)oc * 256;
    const float* W1 = P1 + (size_t)oc * 256;
    int c0 = Codes[t * 16];
    const float* e0 = S0 + (size_t)c0 * 256;
    float u0 = fmaxf(U0[c0], 1e-5f);
    float acc0 = 0.f, acc1 = 0.f;
    for (int d = 0; d < 256; ++d) {
        float lat0 = e0[d] / u0;
        float lat1 = 0.f;
        for (int l = 1; l < 16; ++l) {
            int code = Codes[t * 16 + l];
            size_t li = (size_t)(l - 1) * 2048 + code;
            lat1 += S1[li * 256 + d] / fmaxf(U1[li], 1e-5f);
        }
        acc0 += W0[d] * lat0;
        acc1 += W1[d] * lat1;
    }
    Y[(size_t)oc * T + t] = acc0 + acc1;
}

void* qtts_voc_cublas(qtts_vocoder_t*) { return nullptr; }

/* ---------------------------------------------------------------- 前向编排 */

qtts_status_t qtts_voc_forward_cuda(qtts_vocoder_t* v, const int* codes,
                                    int n_frames, float** out_device,
                                    size_t* out_count, char* err, size_t err_size)
{
    if (!v || !codes || n_frames <= 0 || !out_device || !err || err_size == 0)
        return QTTS_E_INVALID_ARG;
    err[0] = '\0';
    VocBufPool pool;
    const int H = 16, D = 64, HD = H * D, Dhidden = 512;
    const int T0 = n_frames;

    int* d_codes = nullptr;
    VOCS_CHECK(cudaMalloc(&d_codes, (size_t)T0 * QTTS_VOC_NQ * sizeof(int)), "codes alloc");
    VOCS_CHECK(cudaMemcpy(d_codes, codes, (size_t)T0 * QTTS_VOC_NQ * sizeof(int),
                          cudaMemcpyHostToDevice), "codes copy");

    /* 1. RVQ -> [512,T0] */
    int T = T0;
    float* h = pool.alloc((size_t)512 * T, err, err_size); if (!h) return QTTS_E_OOM;
    const qtts_voc_rvq_t* rvq = qtts_voc_rvq(v);
    k_rvq<<<((size_t)512 * T + 255) / 256, 256>>>(
        d_codes,
        (const float*)rvq->sums[0].dptr, (const float*)rvq->usages[0].dptr,
        (const float*)rvq->sums[1].dptr, (const float*)rvq->usages[1].dptr,
        (const float*)rvq->first_out_proj.dptr, (const float*)rvq->rest_out_proj.dptr,
        h, T);
    voc_dump("01_quantized", h, (size_t)512 * T);

    /* 2. pre_conv 512->1024 k=3 -> [1024,T] */
    float* feat = pool.alloc((size_t)1024 * T, err, err_size); if (!feat) return QTTS_E_OOM;
    conv1d(h, T, qtts_voc_pre_conv(v, 0), qtts_voc_pre_conv(v, 1), 1024, 1, 1, feat);
    voc_dump("02_pre_conv", feat, (size_t)1024 * T);

    /* 3. pre_transformer: input_proj [1024->512] */
    float* src_t = pool.alloc((size_t)1024 * T, err, err_size); if (!src_t) return QTTS_E_OOM;
    float* x = pool.alloc((size_t)T * Dhidden, err, err_size); if (!x) return QTTS_E_OOM;
    float* scratch = pool.alloc((size_t)4096 * T, err, err_size); if (!scratch) return QTTS_E_OOM;
    /* feat 已是 [1024,T]；matmul 输出 [512,T]，转置成下游需要的 [T,512]。 */
    matmul((const float*)qtts_voc_tf_in(v, 0)->dptr, feat, scratch, 512, 1024, T);
    k_add_bias<<<((size_t)512 * T + 255) / 256, 256>>>(
        scratch, (const float*)qtts_voc_tf_in(v, 1)->dptr, 512, T);
    transpose(scratch, x, 512, T);
    voc_dump("08_input_proj", x, (size_t)T * 512);

    float* xn = pool.alloc((size_t)T * 512, err, err_size); if (!xn) return QTTS_E_OOM;
    float* qh = pool.alloc((size_t)H * T * D, err, err_size); if (!qh) return QTTS_E_OOM;
    float* kh = pool.alloc((size_t)H * T * D, err, err_size); if (!kh) return QTTS_E_OOM;
    float* vh = pool.alloc((size_t)H * T * D, err, err_size); if (!vh) return QTTS_E_OOM;
    float* outs = pool.alloc((size_t)T * HD, err, err_size); if (!outs) return QTTS_E_OOM;
    float* ytmp = pool.alloc((size_t)T * 512, err, err_size); if (!ytmp) return QTTS_E_OOM;
    float* gate = pool.alloc((size_t)1024 * T, err, err_size); if (!gate) return QTTS_E_OOM;
    float* up = pool.alloc((size_t)1024 * T, err, err_size); if (!up) return QTTS_E_OOM;

    for (int li = 0; li < QTTS_VOC_TF_LAYERS; ++li) {
        const qtts_voc_tf_layer_t* L = qtts_voc_tf_layer(v, li);

        rms_norm(x, &L->in_norm, xn, T, 512, 1e-5f);
        if (li == 0) voc_dump("09_in_norm", xn, (size_t)T * 512);
        transpose_tc(xn, scratch, T, 512);
        if (li == 0) voc_dump("09b_src_tf", scratch, (size_t)512 * T);
        matmul((const float*)L->q_proj.dptr, scratch, scratch + (size_t)512 * T, HD, 512, T);
        matmul((const float*)L->k_proj.dptr, scratch, scratch + (size_t)1536 * T, HD, 512, T);
        matmul((const float*)L->v_proj.dptr, scratch, scratch + (size_t)2560 * T, HD, 512, T);
        if (li == 0) {
            voc_dump("10a_qraw", scratch + (size_t)512 * T, (size_t)HD * T);
            voc_dump("11a_kraw", scratch + (size_t)1536 * T, (size_t)HD * T);
            voc_dump("12a_vraw", scratch + (size_t)2560 * T, (size_t)HD * T);
        }
        /* scratch 前 512*T 是输入，之后三段各 HD*T。用独立偏移避免覆盖。 */
        const float* qsrc = scratch + (size_t)512 * T;
        const float* ksrc = scratch + (size_t)1536 * T;
        const float* vsrc = scratch + (size_t)2560 * T;
        k_qkv_rope<<<((size_t)H * T * D + 255) / 256, 256>>>(
            qsrc, qh, T, H, D, 0, 1.f);
        k_qkv_rope<<<((size_t)H * T * D + 255) / 256, 256>>>(
            ksrc, kh, T, H, D, 1, 1.f);
        k_qkv_rope<<<((size_t)H * T * D + 255) / 256, 256>>>(
            vsrc, vh, T, H, D, 2, 1.f);
        if (li == 0) {
            voc_dump("10_q", qh, (size_t)H * T * D);
            voc_dump("11_k", kh, (size_t)H * T * D);
            voc_dump("12_v", vh, (size_t)H * T * D);
        }

        dim3 ag(H, T);
        k_attention<<<ag, 256, (T + 2 + D) * sizeof(float)>>>(
            qh, kh, vh, outs, T, D, 72);
        if (li == 0) voc_dump("13_att", outs, (size_t)T * HD);

        transpose_tc(outs, scratch, T, HD);
        matmul((const float*)L->o_proj.dptr, scratch, scratch + (size_t)HD * T, 512, HD, T);
        transpose(scratch + (size_t)HD * T, ytmp, 512, T);
        if (li == 0) voc_dump("14_o_proj", ytmp, (size_t)T * 512);
        k_res_scale<<<((size_t)T * 512 + 255) / 256, 256>>>(
            x, ytmp, (const float*)L->attn_scale.dptr, x, T, 512);

        rms_norm(x, &L->post_norm, xn, T, 512, 1e-5f);
        if (li == 0) voc_dump("15_post_norm", xn, (size_t)T * 512);
        transpose_tc(xn, scratch, T, 512);
        matmul((const float*)L->gate_proj.dptr, scratch, gate, 1024, 512, T);
        matmul((const float*)L->up_proj.dptr, scratch, up, 1024, 512, T);
        k_silu_mul<<<((size_t)1024 * T + 255) / 256, 256>>>(gate, up, gate, (size_t)1024 * T);
        if (li == 0) voc_dump("17_act", gate, (size_t)1024 * T);
        matmul((const float*)L->down_proj.dptr, gate, scratch, 512, 1024, T);
        if (li == 0) voc_dump("16_down", scratch, (size_t)512 * T);
        transpose(scratch, ytmp, 512, T);
        k_res_scale<<<((size_t)T * 512 + 255) / 256, 256>>>(
            x, ytmp, (const float*)L->mlp_scale.dptr, x, T, 512);
        char dname[64];
        snprintf(dname, sizeof(dname), "03_tf_layer_%d", li);
        voc_dump(dname, x, (size_t)T * 512);
    }

    /* 4. transformer norm + output_proj -> [1024,T] */
    rms_norm(x, qtts_voc_tf_norm(v), xn, T, 512, 1e-5f);
    transpose_tc(xn, scratch, T, 512);
    matmul((const float*)qtts_voc_tf_out(v, 0)->dptr, scratch, feat, 1024, 512, T);
    k_add_bias<<<((size_t)1024 * T + 255) / 256, 256>>>(
        feat, (const float*)qtts_voc_tf_out(v, 1)->dptr, 1024, T);
    voc_dump("04_transformer_out", feat, (size_t)1024 * T);

    /* 5. upsample: ConvTranspose(2) + ConvNeXt，做两次 */
    float* cur = feat;
    int curT = T;
    for (int gi = 0; gi < QTTS_VOC_UP_GROUPS; ++gi) {
        const qtts_voc_upgroup_t* U = qtts_voc_upgroup(v, gi);
        int newT = curT * 2;
        float* upout = pool.alloc((size_t)1024 * newT, err, err_size); if (!upout) return QTTS_E_OOM;
        convtrans(cur, 1024, curT, &U->trans_w, &U->trans_b, 1024, 2, upout);
        char tname[64];
        snprintf(tname, sizeof(tname), "18_up%d_trans", gi);
        voc_dump(tname, upout, (size_t)1024 * newT);

        float* dw = pool.alloc((size_t)1024 * newT, err, err_size); if (!dw) return QTTS_E_OOM;
        conv1d(upout, newT, &U->dw_w, &U->dw_b, 1024, 1024, 1, dw);
        snprintf(tname, sizeof(tname), "18_up%d_dw", gi);
        voc_dump(tname, dw, (size_t)1024 * newT);
        float* dwt = pool.alloc((size_t)newT * 1024, err, err_size); if (!dwt) return QTTS_E_OOM;
        transpose(dw, dwt, 1024, newT);
        layer_norm(dwt, &U->norm_w, &U->norm_b, dwt, newT, 1024, 1e-6f);
        snprintf(tname, sizeof(tname), "18_up%d_ln", gi);
        voc_dump(tname, dwt, (size_t)newT * 1024);
        transpose_tc(dwt, dw, newT, 1024);

        float* p1 = pool.alloc((size_t)4096 * newT, err, err_size); if (!p1) return QTTS_E_OOM;
        float* p2 = pool.alloc((size_t)1024 * newT, err, err_size); if (!p2) return QTTS_E_OOM;
        matmul((const float*)U->pw1_w.dptr, dw, p1, 4096, 1024, newT);
        k_add_bias<<<((size_t)4096 * newT + 255) / 256, 256>>>(
            p1, (const float*)U->pw1_b.dptr, 4096, newT);
        k_gelu<<<((size_t)4096 * newT + 255) / 256, 256>>>(p1, (size_t)4096 * newT);
        snprintf(tname, sizeof(tname), "18_up%d_p1", gi);
        voc_dump(tname, p1, (size_t)4096 * newT);
        matmul((const float*)U->pw2_w.dptr, p1, p2, 1024, 4096, newT);
        k_add_bias<<<((size_t)1024 * newT + 255) / 256, 256>>>(
            p2, (const float*)U->pw2_b.dptr, 1024, newT);
        k_mul_gamma<<<((size_t)1024 * newT + 255) / 256, 256>>>(
            p2, (const float*)U->gamma.dptr, newT);
        snprintf(tname, sizeof(tname), "18_up%d_p2", gi);
        voc_dump(tname, p2, (size_t)1024 * newT);
        k_add_res<<<((size_t)1024 * newT + 255) / 256, 256>>>(
            upout, p2, (size_t)1024 * newT);
        cur = upout;
        curT = newT;
        char uname[64];
        snprintf(uname, sizeof(uname), "05_upsample_%d", gi);
        voc_dump(uname, cur, (size_t)1024 * curT);
    }

    /* 6. decoder conv0 1024->1536 k=7 */
    static const int rates[4] = {8, 5, 4, 3};
    static const int channels[5] = {1536, 768, 384, 192, 96};
    float* dec = pool.alloc((size_t)1536 * curT, err, err_size); if (!dec) return QTTS_E_OOM;
    conv1d(cur, curT, qtts_voc_dec_conv0(v, 0), qtts_voc_dec_conv0(v, 1), 1536, 1, 1, dec);
    voc_dump("06_decoder_conv0", dec, (size_t)1536 * curT);

    for (int bi = 0; bi < QTTS_VOC_DEC_LAYERS; ++bi) {
        const qtts_voc_decblock_t* B = qtts_voc_decblock(v, bi);
        int inC = channels[bi], outC = channels[bi + 1], rate = rates[bi];
        int newT = curT * rate;
        snake(dec, &B->snake_alpha, &B->snake_beta, inC, curT);
        float* nd = pool.alloc((size_t)outC * newT, err, err_size); if (!nd) return QTTS_E_OOM;
        convtrans(dec, inC, curT, &B->trans_w, &B->trans_b, outC, rate, nd);

        float* res = pool.alloc((size_t)outC * newT, err, err_size); if (!res) return QTTS_E_OOM;
        float* nd2 = pool.alloc((size_t)outC * newT, err, err_size); if (!nd2) return QTTS_E_OOM;
        static const int dilations[3] = {1, 3, 9};
        for (int ui = 0; ui < 3; ++ui) {
            const qtts_voc_resunit_t* R = &B->units[ui];
            cudaMemcpy(res, nd, (size_t)outC * newT * sizeof(float), cudaMemcpyDeviceToDevice);
            snake(nd, &R->alpha, &R->beta, outC, newT);
            conv1d(nd, newT, &R->conv1_w, &R->conv1_b, outC, 1, dilations[ui], nd2);
            snake(nd2, &R->act2_alpha, &R->act2_beta, outC, newT);
            conv1d(nd2, newT, &R->conv2_w, &R->conv2_b, outC, 1, 1, nd);
            k_add_res<<<((size_t)outC * newT + 255) / 256, 256>>>(
                nd, res, (size_t)outC * newT);
        }
        dec = nd;
        curT = newT;
        char bname[64];
        snprintf(bname, sizeof(bname), "07_decoder_block_%d", bi);
        voc_dump(bname, dec, (size_t)outC * curT);
    }

    snake(dec, qtts_voc_dec_final(v, 0), qtts_voc_dec_final(v, 1), 96, curT);
    /* 独立分配：buffer 池在函数返回时析构，不能让它释放返回值。 */
    float* wav = nullptr;
    VOCS_CHECK(cudaMalloc(&wav, (size_t)curT * sizeof(float)), "wav alloc");
    conv1d(dec, curT, qtts_voc_dec_final(v, 2), qtts_voc_dec_final(v, 3), 1, 1, 1, wav);
    k_scale_clamp<<<((size_t)curT + 255) / 256, 256>>>(wav, (size_t)curT);
    voc_dump("08_wav", wav, (size_t)curT);

    cudaFree(d_codes);
    *out_device = wav;
    *out_count = (size_t)curT;
    return QTTS_OK;
}

qtts_status_t qtts_vocoder_decode(qtts_vocoder_t* v, const int* codes,
                                  int n_frames, float** out_samples,
                                  size_t* out_count)
{
    if (!v || !codes || n_frames <= 0 || !out_samples || !out_count)
        return QTTS_E_INVALID_ARG;
    *out_samples = nullptr;
    *out_count = 0;
    char err[256] = "";
    float* d = nullptr;
    size_t n = 0;
    qtts_status_t st = qtts_voc_forward_cuda(v, codes, n_frames, &d, &n, err, sizeof(err));
    if (st != QTTS_OK) return st;
    float* h = (float*)malloc(n * sizeof(float));
    if (!h) { cudaFree(d); return QTTS_E_OOM; }
    cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d);
    *out_samples = h;
    *out_count = n;
    return QTTS_OK;
}
