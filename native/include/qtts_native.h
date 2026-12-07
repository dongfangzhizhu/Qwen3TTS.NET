#ifndef QTTS_NATIVE_H
#define QTTS_NATIVE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define QTTS_API __declspec(dllexport)
#else
#  define QTTS_API __attribute__((visibility("default")))
#endif

/* Opaque engine handle. One process holds one engine (GPU is serialized). */
typedef struct QttsHandle QttsHandle;

/* Version / capability probe. No engine required. Returns a JSON string
 * that must be released with qtts_free_string(). */
QTTS_API const char* qtts_version(void);

/* Create the engine.
 *   config_json: UTF-8 JSON object with keys:
 *     model_root  - directory containing Qwen3-TTS-12Hz-* subdirectories
 *     model_key   - "base" | "voice_design" | "custom_voice" | "base_small"
 *     device      - CUDA device index (integer, default 0)
 *     dtype       - "bf16" (default) | "fp16" | "fp32": weight residency dtype;
 *                   computation is always FP32
 * Returns NULL on failure; call qtts_last_error() for details. */
QTTS_API QttsHandle* qtts_create(const char* config_json);

/* Destroy the engine and free all GPU memory. */
QTTS_API void qtts_destroy(QttsHandle* handle);

/* Diagnostics: GPU name, VRAM, model path, loaded tensor count.
 * Returns JSON, must be freed with qtts_free_string(). */
QTTS_API const char* qtts_doctor(QttsHandle* handle);

/* Synthesize speech.
 *   request_json: UTF-8 JSON object with keys:
 *     text, language, ref_audio, ref_text, instruct, speaker,
 *     temperature, top_k, top_p, repetition_penalty, max_new_tokens, seed,
 *     min_new_tokens, subtalker_dosample/top_k/top_p/temperature,
 *     icl_mode (bool): true 时在 ref_audio + ref_text 上启用 ICL ref_code
 *                      音色复刻（需 base 模型含 speech_tokenizer encoder）；
 *                      false（默认）为 x-vector 克隆
 *   ref_text 在 icl_mode=true 时必填。
 *   out_wav_path: absolute path for the 16-bit PCM WAV file to write
 * Returns 0 on success, non-zero error code on failure. */
QTTS_API int qtts_synthesize(QttsHandle* handle,
                             const char* request_json,
                             const char* out_wav_path);

/* Streaming synthesis: PCM chunks are delivered through cb as codec frames
 * are generated, without waiting for the full utterance to finish.
 *   pcm        - host float32 mono samples, valid only during the callback
 *   n_samples  - number of float samples in this chunk
 *   sample_rate- always 24000
 *   user_data  - opaque pointer passed through
 * cb returns 0 to continue, non-zero to cancel generation (rc = 8).
 * chunk_size <= 0 uses 8 codec frames; context <= 0 uses 25 left-context frames.
 * Returns 0 on success, non-zero error code on failure. */
typedef int (*qtts_native_pcm_cb)(const float* pcm, size_t n_samples,
                                  int sample_rate, void* user_data);
QTTS_API int qtts_synthesize_stream(QttsHandle* handle,
                                    const char* request_json,
                                    int chunk_size, int context,
                                    qtts_native_pcm_cb cb, void* user_data);

/* Last error text (thread-local). Returns a string to free with qtts_free_string(). */
QTTS_API const char* qtts_last_error(void);

/* Free any UTF-8 string returned by this library. */
QTTS_API void qtts_free_string(const char* s);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_NATIVE_H */
