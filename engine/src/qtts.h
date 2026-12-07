/* Qwen3-TTS native engine -- internal API.
 *
 * Pure C + CUDA. No Python, no libtorch. Layout mirrors the vendored
 * QwenZImage.NET engine (qzen.h) so the same build/ABI conventions apply.
 *
 * All symbols here are internal to the shared library; only the qtts_* C ABI
 * declared in native/include/qtts_native.h is exported.
 */
#ifndef QTTS_H
#define QTTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- error */
typedef enum {
    QTTS_OK = 0,
    QTTS_E_INVALID_ARG = 1,
    QTTS_E_IO = 2,
    QTTS_E_PARSE = 3,
    QTTS_E_CUDA = 4,
    QTTS_E_MODEL = 5,
    QTTS_E_UNSUPPORTED = 6,
    QTTS_E_OOM = 7,
    QTTS_E_CANCELLED = 8, /* 流式回调请求中止 */
} qtts_status_t;

const char* qtts_status_name(qtts_status_t status);

/* ---------------------------------------------------------------- tensor */
/* bf16 is stored as raw uint16_t (IEEE 754 binary16 with bf16 exponent). */
typedef enum {
    QTTS_DTYPE_F32 = 0,
    QTTS_DTYPE_BF16 = 1,
    QTTS_DTYPE_F16 = 2,
    QTTS_DTYPE_I64 = 3,
} qtts_dtype_t;

typedef struct {
    char name[160];
    qtts_dtype_t dtype;
    int64_t shape[4];
    int ndim;
    size_t offset;   /* byte offset in the safetensors data block */
    size_t nbytes;
} qtts_tensor_meta_t;

typedef struct {
    qtts_tensor_meta_t* items;
    size_t count;
    unsigned char* data;     /* memory-mapped safetensors data block (host) */
    size_t data_size;
    unsigned char* map_base; /* exact mapping base returned by mmap/MapViewOfFile */
    size_t map_len;          /* exact mapped length */
} qtts_safetensors_t;

qtts_status_t qtts_safetensors_open(qtts_safetensors_t* out, const char* path);
void qtts_safetensors_close(qtts_safetensors_t* st);
const qtts_tensor_meta_t* qtts_safetensors_find(const qtts_safetensors_t* st, const char* name);

/* ---------------------------------------------------------------- config */
#define QTTS_MAX_LAYERS 32
#define QTTS_MAX_CODE_GROUPS 16

typedef struct {
    int hidden_size;
    int intermediate_size;
    int num_attention_heads;
    int num_key_value_heads;
    int head_dim;
    int num_hidden_layers;
    int vocab_size;
    int max_position_embeddings;
    float rms_norm_eps;
    float rope_theta;
    int rope_interleaved;
    int mrope_section[3];
    int num_code_groups;
} qtts_talker_cfg_t;

typedef struct {
    qtts_talker_cfg_t talker;
    qtts_talker_cfg_t predictor;
    /* 语言 → codec 语言 token id（config.json 的 codec_language_id） */
    struct { char name[24]; int id; } codec_language_id[16];
    int n_codec_languages;
    /* 预置音色名 → codec_embedding 行号（config.json 的 spk_id，CustomVoice 模型） */
    struct { char name[24]; int id; } spk_id[64];
    int n_spk_ids;
    /* codec 特殊 token（talker 词表内） */
    int codec_eos_token_id;
    int codec_pad_id;
    int codec_bos_id;
    int codec_nothink_id;
    int codec_think_id;
    int codec_think_bos_id;
    int codec_think_eos_id;
    /* TTS 特殊 token（文本词表内，需经 text_projection 投影） */
    int tts_bos_token_id;
    int tts_eos_token_id;
    int tts_pad_token_id;
    /* chat template 边界 token（顶层配置） */
    int im_start_token_id;
    int im_end_token_id;
    int assistant_token_id;
    int text_vocab_size;
    int text_hidden_size;
    int speaker_enc_dim;
    int speaker_sample_rate;
    int output_sample_rate;   /* 24000 */
    int codec_frame_rate;     /* 12 */
} qtts_model_cfg_t;

qtts_status_t qtts_config_load(qtts_model_cfg_t* out, const char* config_json_path);
/* 语言名（不区分大小写）→ codec 语言 token id；无法识别时返回 -1，
 * 调用方据此退化为 language=None 的 nothink 提示。 */
int qtts_config_language_id(const qtts_model_cfg_t* cfg, const char* language);
/* 预置音色名（不区分大小写）→ codec_embedding 行号；未找到返回 -1。 */
int qtts_config_speaker_id(const qtts_model_cfg_t* cfg, const char* speaker);

/* ---------------------------------------------------------------- gpu tensor */
/* Device tensor: contiguous, row-major, owned by the engine. */
typedef struct {
    void* dptr;
    size_t bytes;
    int64_t shape[4];
    int ndim;
    qtts_dtype_t dtype;
} qtts_device_tensor_t;

typedef struct qtts_gpu_s qtts_gpu_t;

qtts_status_t qtts_gpu_init(qtts_gpu_t** out, int device_index);
void qtts_gpu_free(qtts_gpu_t* gpu);
const char* qtts_gpu_name(const qtts_gpu_t* gpu);
size_t qtts_gpu_vram_bytes(const qtts_gpu_t* gpu);

/* Load a safetensors host tensor onto the GPU (dtype conversion if needed). */
qtts_status_t qtts_gpu_upload(qtts_gpu_t* gpu, qtts_device_tensor_t* dst,
                              const qtts_safetensors_t* st, const char* name,
                              qtts_dtype_t want_dtype);
void qtts_gpu_tensor_free(qtts_gpu_t* gpu, qtts_device_tensor_t* t);

/* ---------------------------------------------------------------- model */
typedef struct qtts_model_s qtts_model_t;

/* One transformer decoder layer's weights (loaded on GPU as FP32). */
typedef struct {
    qtts_device_tensor_t q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
    qtts_device_tensor_t gate_proj, up_proj, down_proj;
    qtts_device_tensor_t input_norm, post_norm;
} qtts_layer_t;

/* 选择大模型权重的驻留精度；在 qtts_model_load 之前调用。
 * 未显式设置时读环境变量 QTTS_WEIGHT_DTYPE（bf16/fp16/fp32），
 * 再兼容旧的 QTTS_WEIGHT_F32。小向量（norm/bias）始终是 FP32。 */
void qtts_model_set_weight_dtype(qtts_dtype_t dtype);

qtts_status_t qtts_model_load(qtts_model_t** out, qtts_gpu_t* gpu,
                              const char* model_dir);
void qtts_model_free(qtts_model_t* model);

/* Accessors used by the decode engine (keeps the model struct opaque). */
const qtts_model_cfg_t* qtts_model_config(const qtts_model_t* model);
/* 模型目录（voice clone 需要据此定位 speaker_encoder 权重与分词器资源） */
const char* qtts_model_dir(const qtts_model_t* model);
const qtts_layer_t* qtts_model_talker_layer(const qtts_model_t* model, int index);
const qtts_layer_t* qtts_model_predictor_layer(const qtts_model_t* model, int index);
const qtts_device_tensor_t* qtts_model_talker_norm(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_predictor_norm(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_codec_head(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_codec_embedding(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_text_embedding(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_predictor_lm_head(const qtts_model_t* model, int index);
const qtts_device_tensor_t* qtts_model_predictor_codec_embedding(const qtts_model_t* model, int index);
/* text_projection: 2 层 MLP + SiLU，把文本 embedding 投到 talker 隐维度 */
const qtts_device_tensor_t* qtts_model_text_proj_fc1_w(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_text_proj_fc1_b(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_text_proj_fc2_w(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_text_proj_fc2_b(const qtts_model_t* model);
/* small_to_mtp_projection：talker 隐维度 → 预测器隐维度（含 bias） */
const qtts_device_tensor_t* qtts_model_small_to_mtp_w(const qtts_model_t* model);
const qtts_device_tensor_t* qtts_model_small_to_mtp_b(const qtts_model_t* model);

/* ---------------------------------------------------------------- pipeline */
/* 流式 PCM 回调：返回 QTTS_OK 继续，非 0 中止生成。pcm 仅在回调期间有效。 */
typedef qtts_status_t (*qtts_pcm_chunk_cb)(const float* pcm, size_t n_samples,
                                           int sample_rate, void* user_data);

typedef struct {
    const char* text;
    const char* language;
    const char* ref_audio_path;   /* NULL for CustomVoice / VoiceDesign */
    const char* ref_text;   /* ICL 模式下必填：参考音频的逐字稿 */
    int icl_mode;           /* 1 = ICL ref_code 提示；0 = x-vector 克隆 */
    const char* instruct;
    const char* speaker;
    const char* prompt_file; /* 固化的 ICL prompt（.qprompt）；非空时跳过 ref_audio 提取 */
    float temperature;
    int top_k;
    float top_p;
    float repetition_penalty;
    int max_new_tokens;
    int min_new_tokens;   /* 前 N 帧禁止 EOS；缺省 2 与上游一致 */
    uint64_t seed;
    /* code predictor 的独立采样参数；负值表示继承 talker 的同名参数，
     * subtalker_dosample = 0 表示 predictor 走 greedy。 */
    int subtalker_dosample;
    int subtalker_top_k;
    float subtalker_top_p;
    float subtalker_temperature;
    /* 流式输出：on_pcm_chunk 非空且 chunk_size>0 时，每生成 chunk_size 帧
     * 即解码并通过回调吐出新增 PCM（不等整段生成结束）。context 为滑窗
     * 左上下文帧数，缺省 25；回调返回非 0 表示调用方请求中止。 */
    int stream_chunk_size;
    int stream_context;
    qtts_pcm_chunk_cb on_pcm_chunk;
    void* on_pcm_chunk_ud;
} qtts_generate_request_t;

typedef struct {
    float* samples;     /* host PCM float32, mono */
    size_t count;
    int sample_rate;
} qtts_audio_t;

typedef struct qtts_vocoder_s qtts_vocoder_t;

qtts_status_t qtts_generate_clone(qtts_model_t* model,
                                  qtts_vocoder_t* voc, qtts_gpu_t* gpu,
                                  const qtts_generate_request_t* req,
                                  qtts_audio_t* out);
qtts_status_t qtts_generate_custom_voice(qtts_model_t* model,
                                         qtts_vocoder_t* voc, qtts_gpu_t* gpu,
                                         const qtts_generate_request_t* req,
                                         qtts_audio_t* out);
qtts_status_t qtts_generate_voice_design(qtts_model_t* model,
                                         qtts_vocoder_t* voc, qtts_gpu_t* gpu,
                                         const qtts_generate_request_t* req,
                                         qtts_audio_t* out);
void qtts_audio_free(qtts_audio_t* audio);

/* 从参考音频提取 ICL prompt（x-vector + ref_code）并固化为 .qprompt 文件。
 * 供角色档案使用：后续合成直接加载该文件，无需重新跑 codec/speaker encoder。 */
qtts_status_t qtts_capture_prompt(qtts_model_t* model, qtts_gpu_t* gpu,
                                  const char* ref_audio_path, const char* out_path);

/* 上一次生成的统计：总帧数与是否命中 EOS。
 * 没命中 EOS 说明帧数被 max_new_tokens 截断，音频大概率是"跑到上限的乱码"，
 * 上层需要把这种情况明确告知用户，而不是当作正常结果。 */
void qtts_pipeline_last_stats(int* out_frames, int* out_hit_eos);

/* 释放 speaker/codec encoder 缓存。二者按 (gpu, model_dir) 缓存在进程级静态变量里，
 * 但它们是 host handle 的附庸：handle 销毁后若继续保留，既泄漏显存，又会让
 * 重建 handle 时的显存布局与首次不同（实测同一 seed 会得到不同音频）。
 * 因此 qtts_destroy 必须调用本函数，让每次 handle 重建都回到同一起点。 */
void qtts_pipeline_release_caches(void);

/* 上一次 pipeline 失败的可读原因（含具体路径与系统错误码）。
 * native 层只把状态码拼进 qtts_last_error（如 "generation failed: EIO"），
 * 该码本身无法指导排查；这里补充"哪个文件打不开、为什么打不开"。
 * 成功调用时清空。 */
const char* qtts_pipeline_last_error(void);

/* WAV encoding (host side, 16-bit PCM). */
qtts_status_t qtts_write_wav(const char* path, const qtts_audio_t* audio);

/* WAV decoding（PCM 8/16/24/32 与 IEEE float32/64，任意声道下混为 mono）。
 * 采样率保持原样，需自行调用 qtts_resample_mono 转到模型采样率。
 * 成功后用 qtts_audio_free 释放。 */
qtts_status_t qtts_wav_read(const char* path, qtts_audio_t* out);

/* 单声道重采样：16 抽头 Blackman 窗 sinc 插值，权重逐点归一化。
 * sr_in == sr_out 时直接拷贝（bit-exact）。 */
qtts_status_t qtts_resample_mono(const float* in, size_t n_in, int sr_in,
                                 int sr_out, float** out, size_t* n_out);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_H */
