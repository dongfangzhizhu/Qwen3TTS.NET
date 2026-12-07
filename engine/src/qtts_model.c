/* Model weight loading: talker (28 layers) + code predictor (5 layers).
 * Weights are read from safetensors and uploaded to GPU as FP32 for numerical
 * stability in the hand-written kernels (bf16 inputs are converted on upload).
 */
#include "qtts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct qtts_model_s {
    qtts_gpu_t* gpu;
    qtts_model_cfg_t cfg;
    qtts_safetensors_t st;
    char model_dir[1024];

    qtts_layer_t* talker_layers;
    qtts_layer_t* predictor_layers;
    qtts_device_tensor_t talker_norm;
    qtts_device_tensor_t predictor_norm;
    qtts_device_tensor_t text_embedding;
    qtts_device_tensor_t codec_embedding;
    qtts_device_tensor_t codec_head;
    qtts_device_tensor_t text_proj_fc1_w, text_proj_fc1_b;
    qtts_device_tensor_t text_proj_fc2_w, text_proj_fc2_b;
    qtts_device_tensor_t small_to_mtp_w, small_to_mtp_b;
    qtts_device_tensor_t predictor_lm_head[QTTS_MAX_CODE_GROUPS];
    qtts_device_tensor_t predictor_codec_embed[QTTS_MAX_CODE_GROUPS];
};

/* Tokenizer resource directory (set on model load, read by qtts_tokenizer.c). */
static char g_tokenizer_dir[1024] = "";

const char* qtts_tokenizer_dir(void)
{
    return g_tokenizer_dir[0] ? g_tokenizer_dir : NULL;
}

#define LOAD_TENSOR(field, fmt, ...)                                        \
    do {                                                                    \
        char qtts_name[256];                                                \
        snprintf(qtts_name, sizeof(qtts_name), fmt, ##__VA_ARGS__);         \
        qtts_status_t qtts_st_ = qtts_gpu_upload(model->gpu, &field,        \
                                                  &model->st, qtts_name,     \
                                                  QTTS_DTYPE_F32);          \
        if (qtts_st_ != QTTS_OK) {                                          \
            if (err_name && err_size)                                       \
                snprintf(err_name, err_size, "%s", qtts_name);              \
            status = qtts_st_;                                              \
            goto fail;                                                      \
        }                                                                   \
    } while (0)

static void free_layer(qtts_gpu_t* gpu, qtts_layer_t* layer)
{
    qtts_gpu_tensor_free(gpu, &layer->q_proj);
    qtts_gpu_tensor_free(gpu, &layer->k_proj);
    qtts_gpu_tensor_free(gpu, &layer->v_proj);
    qtts_gpu_tensor_free(gpu, &layer->o_proj);
    qtts_gpu_tensor_free(gpu, &layer->q_norm);
    qtts_gpu_tensor_free(gpu, &layer->k_norm);
    qtts_gpu_tensor_free(gpu, &layer->gate_proj);
    qtts_gpu_tensor_free(gpu, &layer->up_proj);
    qtts_gpu_tensor_free(gpu, &layer->down_proj);
    qtts_gpu_tensor_free(gpu, &layer->input_norm);
    qtts_gpu_tensor_free(gpu, &layer->post_norm);
}

/* 矩阵权重按 BF16 驻留：safetensors 里本来就是 BF16，bf16→f32 扩展是精确的，
 * 因此数值与上游完全一致；而每帧 decode 都要把权重整体读一遍，
 * 保持 BF16 直接把权重带宽减半（FP32 下每帧约 12 GB）。
 * 小向量（norm / bias）仍是 FP32，量级可以忽略。
 *
 * 诊断开关：QTTS_WEIGHT_F32=1 时退回 FP32 驻留（显存翻倍、带宽翻倍），
 * 用于在同一份二进制上做 FP32/BF16 逐 token 轨迹对拍，非调试场景不要开。 */
static qtts_dtype_t g_weight_dtype = QTTS_DTYPE_BF16;
static int g_weight_dtype_set = 0;

void qtts_model_set_weight_dtype(qtts_dtype_t dtype)
{
    g_weight_dtype = dtype;
    g_weight_dtype_set = 1;
}

static qtts_dtype_t preferred_weight_dtype(void)
{
    if (g_weight_dtype_set) return g_weight_dtype;
    const char* env = getenv("QTTS_WEIGHT_DTYPE");
    if (env && *env) {
        if (!strcmp(env, "fp16") || !strcmp(env, "f16")) return QTTS_DTYPE_F16;
        if (!strcmp(env, "fp32") || !strcmp(env, "f32")) return QTTS_DTYPE_F32;
        if (!strcmp(env, "bf16") || !strcmp(env, "bfloat16")) return QTTS_DTYPE_BF16;
    }
    const char* legacy = getenv("QTTS_WEIGHT_F32");
    if (legacy && *legacy && *legacy != '0') return QTTS_DTYPE_F32;
    return QTTS_DTYPE_BF16;
}

#define LOAD_TENSOR_BF16(field, fmt, ...)                                   \
    do {                                                                    \
        char qtts_name[256];                                                \
        snprintf(qtts_name, sizeof(qtts_name), fmt, ##__VA_ARGS__);         \
        qtts_status_t qtts_st_ = qtts_gpu_upload(model->gpu, &field,        \
                                                  &model->st, qtts_name,     \
                                                  preferred_weight_dtype()); \
        if (qtts_st_ != QTTS_OK) {                                          \
            if (err_name && err_size)                                       \
                snprintf(err_name, err_size, "%s", qtts_name);              \
            status = qtts_st_;                                              \
            goto fail;                                                      \
        }                                                                   \
    } while (0)

static qtts_status_t load_layer(qtts_model_t* model, qtts_layer_t* layer,
                                const char* prefix, char* err_name, size_t err_size)
{
    qtts_status_t status = QTTS_OK;
    LOAD_TENSOR_BF16(layer->q_proj, "%s.self_attn.q_proj.weight", prefix);
    LOAD_TENSOR_BF16(layer->k_proj, "%s.self_attn.k_proj.weight", prefix);
    LOAD_TENSOR_BF16(layer->v_proj, "%s.self_attn.v_proj.weight", prefix);
    LOAD_TENSOR_BF16(layer->o_proj, "%s.self_attn.o_proj.weight", prefix);
    LOAD_TENSOR(layer->q_norm, "%s.self_attn.q_norm.weight", prefix);
    LOAD_TENSOR(layer->k_norm, "%s.self_attn.k_norm.weight", prefix);
    LOAD_TENSOR_BF16(layer->gate_proj, "%s.mlp.gate_proj.weight", prefix);
    LOAD_TENSOR_BF16(layer->up_proj, "%s.mlp.up_proj.weight", prefix);
    LOAD_TENSOR_BF16(layer->down_proj, "%s.mlp.down_proj.weight", prefix);
    LOAD_TENSOR(layer->input_norm, "%s.input_layernorm.weight", prefix);
    LOAD_TENSOR(layer->post_norm, "%s.post_attention_layernorm.weight", prefix);
    return QTTS_OK;
fail:
    return status;
}

qtts_status_t qtts_model_load(qtts_model_t** out, qtts_gpu_t* gpu, const char* model_dir)
{
    if (!out || !gpu || !model_dir) return QTTS_E_INVALID_ARG;
    *out = NULL;

    qtts_model_t* model = (qtts_model_t*)calloc(1, sizeof(*model));
    if (!model) return QTTS_E_OOM;
    model->gpu = gpu;

    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    qtts_status_t status = qtts_config_load(&model->cfg, path);
    if (status != QTTS_OK) { free(model); return status; }
    snprintf(g_tokenizer_dir, sizeof(g_tokenizer_dir), "%s", model_dir);
    snprintf(model->model_dir, sizeof(model->model_dir), "%s", model_dir);

    snprintf(path, sizeof(path), "%s/model.safetensors", model_dir);
    status = qtts_safetensors_open(&model->st, path);
    if (status != QTTS_OK) { free(model); return status; }

    char err_name[256] = "";
    size_t err_size = sizeof(err_name);
    int n_talker = model->cfg.talker.num_hidden_layers;
    int n_pred = model->cfg.predictor.num_hidden_layers;
    if (n_talker <= 0 || n_talker > QTTS_MAX_LAYERS ||
        n_pred <= 0 || n_pred > QTTS_MAX_LAYERS) {
        status = QTTS_E_MODEL; goto fail;
    }

    model->talker_layers = (qtts_layer_t*)calloc((size_t)n_talker, sizeof(qtts_layer_t));
    model->predictor_layers = (qtts_layer_t*)calloc((size_t)n_pred, sizeof(qtts_layer_t));
    if (!model->talker_layers || !model->predictor_layers) {
        status = QTTS_E_OOM; goto fail;
    }

    for (int i = 0; i < n_talker; ++i) {
        char prefix[128];
        snprintf(prefix, sizeof(prefix), "talker.model.layers.%d", i);
        status = load_layer(model, &model->talker_layers[i], prefix, err_name, sizeof(err_name));
        if (status != QTTS_OK) goto fail;
    }
    for (int i = 0; i < n_pred; ++i) {
        char prefix[128];
        snprintf(prefix, sizeof(prefix), "talker.code_predictor.model.layers.%d", i);
        status = load_layer(model, &model->predictor_layers[i], prefix, err_name, sizeof(err_name));
        if (status != QTTS_OK) goto fail;
    }

    LOAD_TENSOR(model->talker_norm, "talker.model.norm.weight");
    LOAD_TENSOR(model->predictor_norm, "talker.code_predictor.model.norm.weight");
    LOAD_TENSOR(model->text_embedding, "talker.model.text_embedding.weight");
    LOAD_TENSOR(model->codec_embedding, "talker.model.codec_embedding.weight");
    LOAD_TENSOR(model->codec_head, "talker.codec_head.weight");
    LOAD_TENSOR(model->text_proj_fc1_w, "talker.text_projection.linear_fc1.weight");
    LOAD_TENSOR(model->text_proj_fc1_b, "talker.text_projection.linear_fc1.bias");
    LOAD_TENSOR(model->text_proj_fc2_w, "talker.text_projection.linear_fc2.weight");
    LOAD_TENSOR(model->text_proj_fc2_b, "talker.text_projection.linear_fc2.bias");
    LOAD_TENSOR(model->small_to_mtp_w, "talker.code_predictor.small_to_mtp_projection.weight");
    LOAD_TENSOR(model->small_to_mtp_b, "talker.code_predictor.small_to_mtp_projection.bias");

    for (int i = 0; i < model->cfg.talker.num_code_groups - 1; ++i) {
        char name[160];
        snprintf(name, sizeof(name), "talker.code_predictor.lm_head.%d.weight", i);
        status = qtts_gpu_upload(model->gpu, &model->predictor_lm_head[i],
                                 &model->st, name, QTTS_DTYPE_BF16);
        if (status != QTTS_OK) { snprintf(err_name, sizeof(err_name), "%s", name); goto fail; }
        snprintf(name, sizeof(name), "talker.code_predictor.model.codec_embedding.%d.weight", i);
        status = qtts_gpu_upload(model->gpu, &model->predictor_codec_embed[i],
                                 &model->st, name, QTTS_DTYPE_BF16);
        if (status != QTTS_OK) { snprintf(err_name, sizeof(err_name), "%s", name); goto fail; }
    }

    *out = model;
    return QTTS_OK;

fail:
    fprintf(stderr, "[qtts_model] failed to load tensor: %s (%s)\n",
            err_name, qtts_status_name(status));
    qtts_model_free(model);
    return status;
}

const qtts_model_cfg_t* qtts_model_config(const qtts_model_t* model)
{ return model ? &model->cfg : NULL; }
const char* qtts_model_dir(const qtts_model_t* model)
{ return (model && model->model_dir[0]) ? model->model_dir : NULL; }
const qtts_layer_t* qtts_model_talker_layer(const qtts_model_t* model, int index)
{ return (model && model->talker_layers && index >= 0 &&
          index < model->cfg.talker.num_hidden_layers) ? &model->talker_layers[index] : NULL; }
const qtts_layer_t* qtts_model_predictor_layer(const qtts_model_t* model, int index)
{ return (model && model->predictor_layers && index >= 0 &&
          index < model->cfg.predictor.num_hidden_layers) ? &model->predictor_layers[index] : NULL; }
const qtts_device_tensor_t* qtts_model_talker_norm(const qtts_model_t* model)
{ return model ? &model->talker_norm : NULL; }
const qtts_device_tensor_t* qtts_model_predictor_norm(const qtts_model_t* model)
{ return model ? &model->predictor_norm : NULL; }
const qtts_device_tensor_t* qtts_model_codec_head(const qtts_model_t* model)
{ return model ? &model->codec_head : NULL; }
const qtts_device_tensor_t* qtts_model_codec_embedding(const qtts_model_t* model)
{ return model ? &model->codec_embedding : NULL; }
const qtts_device_tensor_t* qtts_model_text_embedding(const qtts_model_t* model)
{ return model ? &model->text_embedding : NULL; }
const qtts_device_tensor_t* qtts_model_predictor_lm_head(const qtts_model_t* model, int index)
{ return (model && index >= 0 && index < QTTS_MAX_CODE_GROUPS)
        ? &model->predictor_lm_head[index] : NULL; }
const qtts_device_tensor_t* qtts_model_predictor_codec_embedding(const qtts_model_t* model, int index)
{ return (model && index >= 0 && index < QTTS_MAX_CODE_GROUPS)
        ? &model->predictor_codec_embed[index] : NULL; }
const qtts_device_tensor_t* qtts_model_text_proj_fc1_w(const qtts_model_t* model)
{ return model ? &model->text_proj_fc1_w : NULL; }
const qtts_device_tensor_t* qtts_model_text_proj_fc1_b(const qtts_model_t* model)
{ return model ? &model->text_proj_fc1_b : NULL; }
const qtts_device_tensor_t* qtts_model_text_proj_fc2_w(const qtts_model_t* model)
{ return model ? &model->text_proj_fc2_w : NULL; }
const qtts_device_tensor_t* qtts_model_text_proj_fc2_b(const qtts_model_t* model)
{ return model ? &model->text_proj_fc2_b : NULL; }
const qtts_device_tensor_t* qtts_model_small_to_mtp_w(const qtts_model_t* model)
{ return model ? &model->small_to_mtp_w : NULL; }
const qtts_device_tensor_t* qtts_model_small_to_mtp_b(const qtts_model_t* model)
{ return model ? &model->small_to_mtp_b : NULL; }

void qtts_model_free(qtts_model_t* model)
{
    if (!model) return;
    qtts_gpu_t* gpu = model->gpu;
    if (model->talker_layers) {
        for (int i = 0; i < model->cfg.talker.num_hidden_layers; ++i)
            free_layer(gpu, &model->talker_layers[i]);
        free(model->talker_layers);
    }
    if (model->predictor_layers) {
        for (int i = 0; i < model->cfg.predictor.num_hidden_layers; ++i)
            free_layer(gpu, &model->predictor_layers[i]);
        free(model->predictor_layers);
    }
    qtts_gpu_tensor_free(gpu, &model->talker_norm);
    qtts_gpu_tensor_free(gpu, &model->predictor_norm);
    qtts_gpu_tensor_free(gpu, &model->text_embedding);
    qtts_gpu_tensor_free(gpu, &model->codec_embedding);
    qtts_gpu_tensor_free(gpu, &model->codec_head);
    qtts_gpu_tensor_free(gpu, &model->text_proj_fc1_w);
    qtts_gpu_tensor_free(gpu, &model->text_proj_fc1_b);
    qtts_gpu_tensor_free(gpu, &model->text_proj_fc2_w);
    qtts_gpu_tensor_free(gpu, &model->text_proj_fc2_b);
    qtts_gpu_tensor_free(gpu, &model->small_to_mtp_w);
    qtts_gpu_tensor_free(gpu, &model->small_to_mtp_b);
    for (int i = 0; i < QTTS_MAX_CODE_GROUPS; ++i) {
        qtts_gpu_tensor_free(gpu, &model->predictor_lm_head[i]);
        qtts_gpu_tensor_free(gpu, &model->predictor_codec_embed[i]);
    }
    qtts_safetensors_close(&model->st);
    free(model);
}
