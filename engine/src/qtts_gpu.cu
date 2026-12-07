/* GPU device management and tensor upload. Implemented in CUDA C++ so the
 * host-side C modules can call it through the extern "C" qtts.h API. */
#include "qtts.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

struct qtts_gpu_s {
    int device_index;
    char name[256];
    size_t vram_bytes;
    cudaStream_t stream;
};

__device__ __forceinline__ float qtts_bf16_to_f32_dev(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    return __int_as_float((int)bits);
}

__global__ void qtts_upload_bf16_to_f32(const uint16_t* __restrict__ src,
                                        float* __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = qtts_bf16_to_f32_dev(src[i]);
}

__global__ void qtts_upload_f32_to_f32(const float* __restrict__ src,
                                       float* __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void qtts_upload_f16_to_f32(const __half* __restrict__ src,
                                       float* __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

qtts_status_t qtts_gpu_init(qtts_gpu_t** out, int device_index)
{
    if (!out) return QTTS_E_INVALID_ARG;
    *out = nullptr;

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) return QTTS_E_CUDA;
    if (device_index < 0 || device_index >= count) device_index = 0;

    err = cudaSetDevice(device_index);
    if (err != cudaSuccess) return QTTS_E_CUDA;

    qtts_gpu_t* gpu = new (std::nothrow) qtts_gpu_t();
    if (!gpu) return QTTS_E_OOM;
    memset(gpu, 0, sizeof(*gpu));

    struct cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device_index);
    if (err != cudaSuccess) { delete gpu; return QTTS_E_CUDA; }
    snprintf(gpu->name, sizeof(gpu->name), "%s", prop.name);
    gpu->vram_bytes = (size_t)prop.totalGlobalMem;
    gpu->device_index = device_index;

    err = cudaStreamCreate(&gpu->stream);
    if (err != cudaSuccess) { delete gpu; return QTTS_E_CUDA; }

    *out = gpu;
    return QTTS_OK;
}

void qtts_gpu_free(qtts_gpu_t* gpu)
{
    if (!gpu) return;
    if (gpu->stream) cudaStreamDestroy(gpu->stream);
    delete gpu;
}

const char* qtts_gpu_name(const qtts_gpu_t* gpu)
{
    return gpu ? gpu->name : "";
}

size_t qtts_gpu_vram_bytes(const qtts_gpu_t* gpu)
{
    return gpu ? gpu->vram_bytes : 0;
}

static size_t elem_count(const qtts_tensor_meta_t* meta)
{
    size_t n = 1;
    for (int i = 0; i < meta->ndim; ++i) {
        if (meta->shape[i] > 0) n *= (size_t)meta->shape[i];
    }
    return n;
}

qtts_status_t qtts_gpu_upload(qtts_gpu_t* gpu, qtts_device_tensor_t* dst,
                              const qtts_safetensors_t* st, const char* name,
                              qtts_dtype_t want_dtype)
{
    if (!gpu || !dst || !st || !name) return QTTS_E_INVALID_ARG;
    memset(dst, 0, sizeof(*dst));

    const qtts_tensor_meta_t* meta = qtts_safetensors_find(st, name);
    if (!meta) return QTTS_E_MODEL;

    /* BF16 直传只接受本来就是 BF16 的源张量（bf16→bf16 是逐位拷贝）。
     * FP32 源转 BF16 会引入舍入，权重路径上不允许，直接报不支持。 */
    if (want_dtype == QTTS_DTYPE_BF16 && meta->dtype != QTTS_DTYPE_BF16) {
        fprintf(stderr, "[qtts_gpu] %s: 期望 BF16 源，实际 dtype=%d\n",
                name, (int)meta->dtype);
        return QTTS_E_MODEL;
    }

    size_t count = elem_count(meta);
    size_t elem_size = (want_dtype == QTTS_DTYPE_F32) ? 4 : 2;
    size_t bytes = count * elem_size;

    void* dptr = nullptr;
    cudaError_t err = cudaMalloc(&dptr, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[qtts_gpu] cudaMalloc(%s, %zu) failed: %s\n",
                name, bytes, cudaGetErrorString(err));
        return QTTS_E_OOM;
    }

    const unsigned char* host = st->data + meta->offset;
    cudaError_t copy_err = cudaSuccess;

    /* FP16 驻留：源为 FP32/BF16 时先在主机侧量化成 half，再按 2 字节上传。
     * 与 BF16 直传不同，FP16 需要真正的数值转换，不能逐位拷贝。 */
    if (want_dtype == QTTS_DTYPE_F16 && meta->dtype != QTTS_DTYPE_F16) {
        uint16_t* host_f16 = (uint16_t*)malloc(count * sizeof(uint16_t));
        if (!host_f16) { cudaFree(dptr); return QTTS_E_OOM; }
        for (size_t i = 0; i < count; ++i) {
            float v;
            if (meta->dtype == QTTS_DTYPE_F32) {
                memcpy(&v, host + i * sizeof(float), sizeof(float));
            } else if (meta->dtype == QTTS_DTYPE_BF16) {
                uint32_t bits = (uint32_t)((const uint16_t*)host)[i] << 16;
                memcpy(&v, &bits, sizeof(float));
            } else {
                free(host_f16);
                cudaFree(dptr);
                return QTTS_E_MODEL;
            }
            __half h = __float2half_rn(v);
            memcpy(&host_f16[i], &h, sizeof(uint16_t));
        }
        copy_err = cudaMemcpy(dptr, host_f16, bytes, cudaMemcpyHostToDevice);
        free(host_f16);
    }
    /* A device kernel cannot dereference an mmap'd host pointer. Doing so
     * corrupts the CUDA context and the NEXT cudaMalloc fails with a
     * misleading OOM. Convert on the host, then upload a plain FP32 buffer. */
    else if (want_dtype == QTTS_DTYPE_F32 && meta->dtype != QTTS_DTYPE_F32) {
        float* host_f32 = (float*)malloc(count * sizeof(float));
        if (!host_f32) { cudaFree(dptr); return QTTS_E_OOM; }
        if (meta->dtype == QTTS_DTYPE_BF16) {
            const uint16_t* src = (const uint16_t*)host;
            for (size_t i = 0; i < count; ++i) {
                uint32_t bits = (uint32_t)src[i] << 16;
                memcpy(&host_f32[i], &bits, sizeof(float));
            }
        } else if (meta->dtype == QTTS_DTYPE_F16) {
            const __half* src = (const __half*)host;
            for (size_t i = 0; i < count; ++i)
                host_f32[i] = __half2float(src[i]);
        } else {
            free(host_f32);
            cudaFree(dptr);
            return QTTS_E_MODEL;
        }
        copy_err = cudaMemcpy(dptr, host_f32, bytes, cudaMemcpyHostToDevice);
        free(host_f32);
    } else {
        copy_err = cudaMemcpy(dptr, host, bytes, cudaMemcpyHostToDevice);
    }

    if (copy_err != cudaSuccess) {
        fprintf(stderr, "[qtts_gpu] upload %s failed: %s\n",
                name, cudaGetErrorString(copy_err));
        cudaFree(dptr);
        return QTTS_E_CUDA;
    }

    dst->dptr = dptr;
    dst->bytes = bytes;
    dst->ndim = meta->ndim;
    for (int i = 0; i < meta->ndim; ++i) dst->shape[i] = meta->shape[i];
    dst->dtype = want_dtype;
    return QTTS_OK;
}

void qtts_gpu_tensor_free(qtts_gpu_t* gpu, qtts_device_tensor_t* t)
{
    (void)gpu;
    if (!t || !t->dptr) return;
    cudaFree(t->dptr);
    memset(t, 0, sizeof(*t));
}
