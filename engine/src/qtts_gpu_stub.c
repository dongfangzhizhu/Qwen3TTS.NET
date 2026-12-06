/* Stub GPU backend used when no CUDA compiler is available at configure time.
 * Allows the C ABI / tokenizer / config code to compile and be unit-tested
 * without a GPU. All generation calls return QTTS_E_UNSUPPORTED. */
#include "qtts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct qtts_gpu_s {
    char name[64];
};

qtts_status_t qtts_gpu_init(qtts_gpu_t** out, int device_index)
{
    (void)device_index;
    if (!out) return QTTS_E_INVALID_ARG;
    qtts_gpu_t* gpu = (qtts_gpu_t*)calloc(1, sizeof(*gpu));
    if (!gpu) return QTTS_E_OOM;
    snprintf(gpu->name, sizeof(gpu->name), "stub-no-cuda");
    *out = gpu;
    return QTTS_OK;
}

void qtts_gpu_free(qtts_gpu_t* gpu) { free(gpu); }
const char* qtts_gpu_name(const qtts_gpu_t* gpu) { return gpu ? gpu->name : ""; }
size_t qtts_gpu_vram_bytes(const qtts_gpu_t* gpu) { (void)gpu; return 0; }

qtts_status_t qtts_gpu_upload(qtts_gpu_t* gpu, qtts_device_tensor_t* dst,
                              const qtts_safetensors_t* st, const char* name,
                              qtts_dtype_t want_dtype)
{
    (void)gpu; (void)dst; (void)st; (void)name; (void)want_dtype;
    return QTTS_E_UNSUPPORTED;
}

void qtts_gpu_tensor_free(qtts_gpu_t* gpu, qtts_device_tensor_t* t)
{
    (void)gpu; (void)t;
}
