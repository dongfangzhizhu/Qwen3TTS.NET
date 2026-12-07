/* Qwen3TTS native C ABI -- thin wrapper over engine/. */
#include "qtts_native.h"
#include "qtts.h"
#include "qtts_prompt.h"
#include "qtts_vocoder.h"

#include "../src/cJSON.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define PATH_SEP '\\'
#else
#  define PATH_SEP '/'
#endif

static char g_last_error[2048] = "";

static void set_error(const char* message)
{
    snprintf(g_last_error, sizeof(g_last_error), "%s", message ? message : "");
}

/* 生成失败：状态码 + pipeline 记下的可读细节（哪个路径打不开、Win32 错误码）。
 * 只报 "EIO" 对用户毫无价值，必须把细节带出来。 */
static void set_generate_error(const char* what, qtts_status_t st)
{
    const char* detail = qtts_pipeline_last_error();
    if (detail && detail[0]) {
        snprintf(g_last_error, sizeof(g_last_error), "%s: %s (%s)",
                 what, qtts_status_name(st), detail);
    } else {
        snprintf(g_last_error, sizeof(g_last_error), "%s: %s",
                 what, qtts_status_name(st));
    }
}

static const char* dup_string(const char* s)
{
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char* out = (char*)malloc(n);
    if (out) memcpy(out, s, n);
    return out;
}

/* 把字符串按 JSON 规则转义后写入 dst。
 * Windows 路径里的反斜杠必须转成 \\，否则前端 JSON 解析直接失败
 * （例如 D:\AI\... 中的 \A 是非法转义）。 */
static void json_escape_into(char* dst, size_t cap, const char* src)
{
    size_t o = 0;
    if (!src) src = "";
    for (size_t i = 0; src[i] && o + 2 < cap; ++i) {
        unsigned char ch = (unsigned char)src[i];
        switch (ch) {
            case '"':  dst[o++] = '\\'; dst[o++] = '"';  break;
            case '\\': dst[o++] = '\\'; dst[o++] = '\\'; break;
            case '\n': dst[o++] = '\\'; dst[o++] = 'n';  break;
            case '\r': dst[o++] = '\\'; dst[o++] = 'r';  break;
            case '\t': dst[o++] = '\\'; dst[o++] = 't';  break;
            default:
                if (ch < 0x20) {
                    if (o + 6 >= cap) { dst[o] = '\0'; return; }
                    o += (size_t)snprintf(dst + o, cap - o, "\\u%04x", ch);
                } else {
                    dst[o++] = (char)ch;
                }
                break;
        }
    }
    dst[o] = '\0';
}

struct QttsHandle {
    qtts_gpu_t* gpu;
    qtts_model_t* model;
    qtts_vocoder_t* voc;
    char model_dir[1024];
    char model_key[64];
    char weight_dtype[16];
};

const char* qtts_version(void)
{
    return dup_string(
        "{\"ok\":true,\"version\":\"1.0.0\",\"abi\":1,"
        "\"description\":\"Qwen3TTS pure C/CUDA native engine\","
        "\"python\":false}");
}

QttsHandle* qtts_create(const char* config_json)
{
    set_error("");
    if (!config_json) { set_error("config_json is NULL"); return NULL; }

    cJSON* root = cJSON_Parse(config_json);
    if (!root) { set_error("invalid config JSON"); return NULL; }

    const cJSON* model_root = cJSON_GetObjectItemCaseSensitive(root, "model_root");
    const cJSON* model_key = cJSON_GetObjectItemCaseSensitive(root, "model_key");
    const cJSON* device_node = cJSON_GetObjectItemCaseSensitive(root, "device");
    if (!model_root || !cJSON_IsString(model_root) ||
        !model_key || !cJSON_IsString(model_key)) {
        cJSON_Delete(root);
        set_error("config requires string model_root and model_key");
        return NULL;
    }

    int device = 0;
    if (device_node && cJSON_IsNumber(device_node)) device = (int)device_node->valuedouble;

    qtts_dtype_t weight_dtype = QTTS_DTYPE_BF16;
    const char* dtype_name = "bf16";
    const cJSON* dtype = cJSON_GetObjectItemCaseSensitive(root, "dtype");
    if (dtype && cJSON_IsString(dtype)) {
        if (!strcmp(dtype->valuestring, "fp16") || !strcmp(dtype->valuestring, "f16")) {
            weight_dtype = QTTS_DTYPE_F16;
            dtype_name = "fp16";
        } else if (!strcmp(dtype->valuestring, "fp32") || !strcmp(dtype->valuestring, "f32")) {
            weight_dtype = QTTS_DTYPE_F32;
            dtype_name = "fp32";
        } else if (strcmp(dtype->valuestring, "bf16") && strcmp(dtype->valuestring, "bfloat16")) {
            cJSON_Delete(root);
            set_error("unknown dtype (use bf16/fp16/fp32)");
            return NULL;
        }
    }

    /* Map internal keys to official model directory names. */
    const char* dir_name = NULL;
    const char* key = model_key->valuestring;
    if (!strcmp(key, "base")) dir_name = "Qwen3-TTS-12Hz-1.7B-Base";
    else if (!strcmp(key, "voice_design")) dir_name = "Qwen3-TTS-12Hz-1.7B-VoiceDesign";
    else if (!strcmp(key, "custom_voice")) dir_name = "Qwen3-TTS-12Hz-1.7B-CustomVoice";
    else if (!strcmp(key, "base_small")) dir_name = "Qwen3-TTS-12Hz-0.6B-Base";
    else if (!strcmp(key, "custom_voice_small")) dir_name = "Qwen3-TTS-12Hz-0.6B-CustomVoice";
    if (!dir_name) {
        cJSON_Delete(root);
        set_error("unknown model_key");
        return NULL;
    }
    char model_dir[1024];
    snprintf(model_dir, sizeof(model_dir), "%s%c%s",
             model_root->valuestring, PATH_SEP, dir_name);

    QttsHandle* handle = (QttsHandle*)calloc(1, sizeof(*handle));
    if (!handle) { cJSON_Delete(root); set_error("out of memory"); return NULL; }
    snprintf(handle->model_dir, sizeof(handle->model_dir), "%s", model_dir);
    snprintf(handle->model_key, sizeof(handle->model_key), "%s", model_key->valuestring);
    snprintf(handle->weight_dtype, sizeof(handle->weight_dtype), "%s", dtype_name);
    cJSON_Delete(root);

    qtts_model_set_weight_dtype(weight_dtype);
    qtts_status_t st = qtts_gpu_init(&handle->gpu, device);
    if (st != QTTS_OK) {
        snprintf(g_last_error, sizeof(g_last_error), "GPU init failed: %s", qtts_status_name(st));
        free(handle);
        return NULL;
    }

    st = qtts_model_load(&handle->model, handle->gpu, model_dir);
    if (st != QTTS_OK) {
        snprintf(g_last_error, sizeof(g_last_error), "model load failed: %s (%s)",
                 qtts_status_name(st), model_dir);
        qtts_gpu_free(handle->gpu);
        free(handle);
        return NULL;
    }

    st = qtts_vocoder_load(&handle->voc, handle->gpu, model_dir);
    if (st != QTTS_OK) {
        const char* ve = qtts_vocoder_last_error();
        snprintf(g_last_error, sizeof(g_last_error), "vocoder load failed: %s (%s)",
                 ve ? ve : qtts_status_name(st), model_dir);
        qtts_model_free(handle->model);
        qtts_gpu_free(handle->gpu);
        free(handle);
        return NULL;
    }
    return handle;
}

void qtts_destroy(QttsHandle* handle)
{
    if (!handle) return;
    qtts_vocoder_free(handle->voc);
    qtts_model_free(handle->model);
    qtts_gpu_free(handle->gpu);
    /* speaker/codec encoder 缓存在进程级静态变量里，必须随 handle 一起释放：
     * 否则既泄漏显存，也会让下一次 handle 重建的显存布局与首次不同，
     * 同一 seed 生成出不同波形（"切模型后第一次合成偶发乱音频"的来源）。 */
    qtts_pipeline_release_caches();
    free(handle);
}

const char* qtts_doctor(QttsHandle* handle)
{
    if (!handle) { set_error("invalid handle"); return NULL; }
    char buffer[2048];
    char dir_esc[1400];
    char key_esc[128];
    char dtype_esc[32];
    json_escape_into(dir_esc, sizeof(dir_esc), handle->model_dir);
    json_escape_into(key_esc, sizeof(key_esc), handle->model_key);
    json_escape_into(dtype_esc, sizeof(dtype_esc), handle->weight_dtype);
    snprintf(buffer, sizeof(buffer),
             "{\"ok\":true,\"gpu\":\"%s\",\"vram_bytes\":%llu,"
             "\"model_dir\":\"%s\",\"model_key\":\"%s\",\"weight_dtype\":\"%s\"}",
             qtts_gpu_name(handle->gpu),
             (unsigned long long)qtts_gpu_vram_bytes(handle->gpu),
             dir_esc, key_esc, dtype_esc);
    return dup_string(buffer);
}

/* request JSON → 生成请求。结果里的字符串指针指向 root，调用方须在 root 存活期间使用。 */
static qtts_status_t parse_request(cJSON* root, qtts_generate_request_t* req)
{
    memset(req, 0, sizeof(*req));
    /* 独立采样参数缺省为「继承 talker」，不能用 0 填充。 */
    req->subtalker_dosample = -1;
    req->subtalker_top_k = -1;
    req->subtalker_top_p = -1.0f;
    req->subtalker_temperature = -1.0f;
    req->min_new_tokens = 2;
    const cJSON* n;

#define GET_STR(field, key)                                                    \
    do {                                                                       \
        n = cJSON_GetObjectItemCaseSensitive(root, key);                        \
        req->field = (n && cJSON_IsString(n)) ? n->valuestring : NULL;           \
    } while (0)
#define GET_NUM(field, key, default_value)                                     \
    do {                                                                       \
        n = cJSON_GetObjectItemCaseSensitive(root, key);                        \
        req->field = (n && cJSON_IsNumber(n)) ? (float)n->valuedouble            \
                                             : (default_value);                 \
    } while (0)

    GET_STR(text, "text");
    GET_STR(language, "language");
    GET_STR(ref_audio_path, "ref_audio");
    GET_STR(ref_text, "ref_text");
    /* ICL 音色复刻：需要 ref_audio + ref_text，走 ref_code 语义 token 提示。 */
    n = cJSON_GetObjectItemCaseSensitive(root, "icl_mode");
    req->icl_mode = (n && cJSON_IsBool(n) && cJSON_IsTrue(n)) ? 1 : 0;
    GET_STR(instruct, "instruct");
    GET_STR(speaker, "speaker");
    GET_STR(prompt_file, "prompt_file");
    GET_NUM(temperature, "temperature", 0.9f);
    n = cJSON_GetObjectItemCaseSensitive(root, "top_k");
    req->top_k = (n && cJSON_IsNumber(n)) ? (int)n->valuedouble : 50;
    GET_NUM(top_p, "top_p", 1.0f);
    GET_NUM(repetition_penalty, "repetition_penalty", 1.05f);
    n = cJSON_GetObjectItemCaseSensitive(root, "max_new_tokens");
    req->max_new_tokens = (n && cJSON_IsNumber(n)) ? (int)n->valuedouble : 2048;
    n = cJSON_GetObjectItemCaseSensitive(root, "seed");
    req->seed = (n && cJSON_IsNumber(n)) ? (uint64_t)n->valuedouble : 2026u;
    n = cJSON_GetObjectItemCaseSensitive(root, "min_new_tokens");
    if (n && cJSON_IsNumber(n)) req->min_new_tokens = (int)n->valuedouble;
    n = cJSON_GetObjectItemCaseSensitive(root, "subtalker_dosample");
    if (n && cJSON_IsBool(n)) req->subtalker_dosample = cJSON_IsTrue(n) ? 1 : 0;
    n = cJSON_GetObjectItemCaseSensitive(root, "subtalker_top_k");
    if (n && cJSON_IsNumber(n)) req->subtalker_top_k = (int)n->valuedouble;
    GET_NUM(subtalker_top_p, "subtalker_top_p", -1.0f);
    GET_NUM(subtalker_temperature, "subtalker_temperature", -1.0f);
#undef GET_STR
#undef GET_NUM

    if (!req->text || !*req->text) { set_error("text is required"); return QTTS_E_INVALID_ARG; }
    if (!req->language) req->language = "Chinese";
    return QTTS_OK;
}

/* 按 model_key 分发到对应生成路线。 */
static qtts_status_t run_generate(QttsHandle* handle, qtts_generate_request_t* req,
                                  qtts_audio_t* audio)
{
    if (!strcmp(handle->model_key, "voice_design")) {
        return qtts_generate_voice_design(handle->model, handle->voc,
                                          handle->gpu, req, audio);
    }
    if (!strcmp(handle->model_key, "custom_voice") ||
        !strcmp(handle->model_key, "custom_voice_small")) {
        return qtts_generate_custom_voice(handle->model, handle->voc,
                                          handle->gpu, req, audio);
    }
    return qtts_generate_clone(handle->model, handle->voc, handle->gpu, req, audio);
}

int qtts_synthesize(QttsHandle* handle, const char* request_json, const char* out_wav_path)
{
    if (!handle || !request_json || !out_wav_path) {
        set_error("synthesize requires handle, request_json and out_wav_path");
        return QTTS_E_INVALID_ARG;
    }
    set_error("");

    cJSON* root = cJSON_Parse(request_json);
    if (!root) { set_error("invalid request JSON"); return QTTS_E_PARSE; }

    qtts_generate_request_t req;
    qtts_status_t st = parse_request(root, &req);
    if (st != QTTS_OK) { cJSON_Delete(root); return st; }

    /* Select the pipeline by model key until voice-design weights are loaded. */
    qtts_audio_t audio = {0};
    st = run_generate(handle, &req, &audio);
    cJSON_Delete(root);
    if (st != QTTS_OK) {
        set_generate_error("generation failed", st);
        return st;
    }

    st = qtts_write_wav(out_wav_path, &audio);
    qtts_audio_free(&audio);
    if (st != QTTS_OK) {
        snprintf(g_last_error, sizeof(g_last_error), "WAV write failed: %s", qtts_status_name(st));
    }
    return st;
}

typedef struct {
    qtts_native_pcm_cb cb;
    void* user_data;
} stream_cb_ctx_t;

static qtts_status_t stream_cb_adapter(const float* pcm, size_t n_samples,
                                       int sample_rate, void* ud)
{
    stream_cb_ctx_t* ctx = (stream_cb_ctx_t*)ud;
    int rc = ctx->cb(pcm, n_samples, sample_rate, ctx->user_data);
    return rc == 0 ? QTTS_OK : QTTS_E_CANCELLED;
}

int qtts_synthesize_stream(QttsHandle* handle, const char* request_json,
                           int chunk_size, int context,
                           qtts_native_pcm_cb cb, void* user_data)
{
    if (!handle || !request_json || !cb) {
        set_error("stream synthesize requires handle, request_json and cb");
        return QTTS_E_INVALID_ARG;
    }
    set_error("");
    cJSON* root = cJSON_Parse(request_json);
    if (!root) { set_error("invalid request JSON"); return QTTS_E_PARSE; }

    qtts_generate_request_t req;
    qtts_status_t st = parse_request(root, &req);
    if (st != QTTS_OK) { cJSON_Delete(root); return st; }

    req.stream_chunk_size = chunk_size > 0 ? chunk_size : 8;
    req.stream_context = context > 0 ? context : 25;
    stream_cb_ctx_t ctx = { cb, user_data };
    req.on_pcm_chunk = stream_cb_adapter;
    req.on_pcm_chunk_ud = &ctx;

    /* 流式路径音频全部经回调交付，audio 保持为空。 */
    qtts_audio_t audio = {0};
    st = run_generate(handle, &req, &audio);
    cJSON_Delete(root);
    if (st != QTTS_OK) {
        set_generate_error("stream generation failed", st);
    }
    return st;
}

int qtts_save_prompt(QttsHandle* handle, const char* ref_audio,
                     const char* out_prompt_path)
{
    if (!handle || !ref_audio || !*ref_audio || !out_prompt_path || !*out_prompt_path) {
        set_error("save_prompt requires handle, ref_audio and out_prompt_path");
        return QTTS_E_INVALID_ARG;
    }
    set_error("");
    qtts_status_t st = qtts_capture_prompt(handle->model, handle->gpu,
                                           ref_audio, out_prompt_path);
    if (st != QTTS_OK) {
        snprintf(g_last_error, sizeof(g_last_error), "prompt capture failed: %s (%s)",
                 qtts_status_name(st), qtts_prompt_last_error());
    }
    return st;
}

const char* qtts_prompt_info(const char* prompt_path)
{
    set_error("");
    qtts_prompt_t p;
    qtts_status_t st = qtts_prompt_load(prompt_path, &p);
    if (st != QTTS_OK) {
        snprintf(g_last_error, sizeof(g_last_error), "prompt info failed: %s (%s)",
                 qtts_status_name(st), qtts_prompt_last_error());
        return NULL;
    }
    char buf[256];
    snprintf(buf, sizeof(buf),
             "{\"ok\":true,\"ref_frames\":%d,\"code_groups\":%d,\"xvec_dim\":%d}",
             p.n_ref_frames, p.n_code_groups, p.xvec_dim);
    qtts_prompt_free(&p);
    return dup_string(buf);
}

const char* qtts_last_stats(void)
{
    int frames = 0, hit_eos = 1;
    qtts_pipeline_last_stats(&frames, &hit_eos);
    char buf[128];
    snprintf(buf, sizeof(buf), "{\"ok\":true,\"frames\":%d,\"hit_eos\":%s}",
             frames, hit_eos ? "true" : "false");
    return dup_string(buf);
}

const char* qtts_last_error(void)
{
    return dup_string(g_last_error);
}

void qtts_free_string(const char* s)
{
    if (s) free((void*)s);
}
