/* 声码器权重加载与访问器。权重文件为 speech_tokenizer/model.safetensors，
 * 全部为 F32，共 496 个张量，本实现只加载 decoder 分支。 */
#include "qtts_vocoder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define QTTS_PATH_SEP '\\'
#else
#define QTTS_PATH_SEP '/'
#endif

static char g_last_error[512] = "";

struct qtts_vocoder_s {
    qtts_gpu_t* gpu;
    qtts_safetensors_t st;
    qtts_voc_rvq_t rvq;
    qtts_device_tensor_t pre_conv_w, pre_conv_b;
    qtts_device_tensor_t tf_in_w, tf_in_b, tf_norm, tf_out_w, tf_out_b;
    qtts_voc_tf_layer_t tf[QTTS_VOC_TF_LAYERS];
    qtts_voc_upgroup_t up[QTTS_VOC_UP_GROUPS];
    qtts_device_tensor_t dec_conv0_w, dec_conv0_b;
    qtts_voc_decblock_t dec[QTTS_VOC_DEC_LAYERS];
    qtts_device_tensor_t dec_snake_alpha, dec_snake_beta;
    qtts_device_tensor_t out_conv_w, out_conv_b;
};

#define LD(dst, ...)                                                       \
    do {                                                                   \
        char nm_[192];                                                     \
        snprintf(nm_, sizeof(nm_), __VA_ARGS__);                           \
        qtts_status_t s_ = qtts_gpu_upload(v->gpu, dst, &v->st, nm_,       \
                                           QTTS_DTYPE_F32);                \
        if (s_ != QTTS_OK) {                                               \
            snprintf(g_last_error, sizeof(g_last_error),                   \
                     "load %s: %s", nm_, qtts_status_name(s_));            \
            goto fail;                                                     \
        }                                                                  \
    } while (0)

qtts_status_t qtts_vocoder_load(qtts_vocoder_t** out, qtts_gpu_t* gpu,
                                const char* model_dir)
{
    if (!out || !gpu || !model_dir) return QTTS_E_INVALID_ARG;
    *out = NULL;
    g_last_error[0] = '\0';

    qtts_vocoder_t* v = (qtts_vocoder_t*)calloc(1, sizeof(*v));
    if (!v) return QTTS_E_OOM;
    v->gpu = gpu;

    char path[1024];
    snprintf(path, sizeof(path), "%s%cspeech_tokenizer%cmodel.safetensors",
             model_dir, QTTS_PATH_SEP, QTTS_PATH_SEP);
    qtts_status_t st = qtts_safetensors_open(&v->st, path);
    if (st != QTTS_OK) {
        snprintf(g_last_error, sizeof(g_last_error), "open %s: %s",
                 path, qtts_status_name(st));
        free(v);
        return st;
    }

    /* RVQ：first = 语义层 1 路，rest = 声学层 15 路；decode 只用 output_proj。 */
    LD(&v->rvq.sums[0], "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum");
    LD(&v->rvq.usages[0], "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage");
    LD(&v->rvq.first_out_proj, "decoder.quantizer.rvq_first.output_proj.weight");
    for (int i = 0; i < QTTS_VOC_NQ - 1; ++i) {
        LD(&v->rvq.sums[i + 1],
           "decoder.quantizer.rvq_rest.vq.layers.%d._codebook.embedding_sum", i);
        LD(&v->rvq.usages[i + 1],
           "decoder.quantizer.rvq_rest.vq.layers.%d._codebook.cluster_usage", i);
    }
    LD(&v->rvq.rest_out_proj, "decoder.quantizer.rvq_rest.output_proj.weight");

    LD(&v->pre_conv_w, "decoder.pre_conv.conv.weight");
    LD(&v->pre_conv_b, "decoder.pre_conv.conv.bias");
    LD(&v->tf_in_w, "decoder.pre_transformer.input_proj.weight");
    LD(&v->tf_in_b, "decoder.pre_transformer.input_proj.bias");
    LD(&v->tf_norm, "decoder.pre_transformer.norm.weight");
    LD(&v->tf_out_w, "decoder.pre_transformer.output_proj.weight");
    LD(&v->tf_out_b, "decoder.pre_transformer.output_proj.bias");

    for (int i = 0; i < QTTS_VOC_TF_LAYERS; ++i) {
        qtts_voc_tf_layer_t* L = &v->tf[i];
        char p[96];
        snprintf(p, sizeof(p), "decoder.pre_transformer.layers.%d", i);
        LD(&L->in_norm, "%s.input_layernorm.weight", p);
        LD(&L->post_norm, "%s.post_attention_layernorm.weight", p);
        LD(&L->q_proj, "%s.self_attn.q_proj.weight", p);
        LD(&L->k_proj, "%s.self_attn.k_proj.weight", p);
        LD(&L->v_proj, "%s.self_attn.v_proj.weight", p);
        LD(&L->o_proj, "%s.self_attn.o_proj.weight", p);
        LD(&L->gate_proj, "%s.mlp.gate_proj.weight", p);
        LD(&L->up_proj, "%s.mlp.up_proj.weight", p);
        LD(&L->down_proj, "%s.mlp.down_proj.weight", p);
        LD(&L->attn_scale, "%s.self_attn_layer_scale.scale", p);
        LD(&L->mlp_scale, "%s.mlp_layer_scale.scale", p);
    }

    for (int i = 0; i < QTTS_VOC_UP_GROUPS; ++i) {
        qtts_voc_upgroup_t* U = &v->up[i];
        LD(&U->trans_w, "decoder.upsample.%d.0.conv.weight", i);
        LD(&U->trans_b, "decoder.upsample.%d.0.conv.bias", i);
        LD(&U->dw_w, "decoder.upsample.%d.1.dwconv.conv.weight", i);
        LD(&U->dw_b, "decoder.upsample.%d.1.dwconv.conv.bias", i);
        LD(&U->norm_w, "decoder.upsample.%d.1.norm.weight", i);
        LD(&U->norm_b, "decoder.upsample.%d.1.norm.bias", i);
        LD(&U->pw1_w, "decoder.upsample.%d.1.pwconv1.weight", i);
        LD(&U->pw1_b, "decoder.upsample.%d.1.pwconv1.bias", i);
        LD(&U->pw2_w, "decoder.upsample.%d.1.pwconv2.weight", i);
        LD(&U->pw2_b, "decoder.upsample.%d.1.pwconv2.bias", i);
        LD(&U->gamma, "decoder.upsample.%d.1.gamma", i);
    }

    LD(&v->dec_conv0_w, "decoder.decoder.0.conv.weight");
    LD(&v->dec_conv0_b, "decoder.decoder.0.conv.bias");

    static const int rates[QTTS_VOC_DEC_LAYERS] = {8, 5, 4, 3};
    static const int dilations[3] = {1, 3, 9};
    for (int i = 0; i < QTTS_VOC_DEC_LAYERS; ++i) {
        qtts_voc_decblock_t* B = &v->dec[i];
        char p[96];
        snprintf(p, sizeof(p), "decoder.decoder.%d", i + 1);
        (void)rates[i];
        LD(&B->snake_alpha, "%s.block.0.alpha", p);
        LD(&B->snake_beta, "%s.block.0.beta", p);
        LD(&B->trans_w, "%s.block.1.conv.weight", p);
        LD(&B->trans_b, "%s.block.1.conv.bias", p);
        for (int u = 0; u < 3; ++u) {
            qtts_voc_resunit_t* R = &B->units[u];
            char q[112];
            snprintf(q, sizeof(q), "%s.block.%d", p, u + 2);
            LD(&R->alpha, "%s.act1.alpha", q);
            LD(&R->beta, "%s.act1.beta", q);
            LD(&R->conv1_w, "%s.conv1.conv.weight", q);
            LD(&R->conv1_b, "%s.conv1.conv.bias", q);
            LD(&R->act2_alpha, "%s.act2.alpha", q);
            LD(&R->act2_beta, "%s.act2.beta", q);
            LD(&R->conv2_w, "%s.conv2.conv.weight", q);
            LD(&R->conv2_b, "%s.conv2.conv.bias", q);
            (void)dilations[u];
        }
    }

    LD(&v->dec_snake_alpha, "decoder.decoder.5.alpha");
    LD(&v->dec_snake_beta, "decoder.decoder.5.beta");
    LD(&v->out_conv_w, "decoder.decoder.6.conv.weight");
    LD(&v->out_conv_b, "decoder.decoder.6.conv.bias");

    *out = v;
    return QTTS_OK;

fail:
    qtts_vocoder_free(v);
    return st;
}

const char* qtts_vocoder_last_error(void)
{
    return g_last_error[0] ? g_last_error : NULL;
}

void qtts_vocoder_free(qtts_vocoder_t* v)
{
    if (!v) return;
    /* 张量显存由 qtts_gpu_tensor_free 释放；进程退出时 CUDA 上下文统一回收。 */
    qtts_safetensors_close(&v->st);
    free(v);
}

const qtts_voc_rvq_t* qtts_voc_rvq(const qtts_vocoder_t* v) { return v ? &v->rvq : NULL; }
const qtts_device_tensor_t* qtts_voc_pre_conv(const qtts_vocoder_t* v, int is_bias)
{ return v ? (is_bias ? &v->pre_conv_b : &v->pre_conv_w) : NULL; }
const qtts_device_tensor_t* qtts_voc_tf_norm(const qtts_vocoder_t* v)
{ return v ? &v->tf_norm : NULL; }
const qtts_device_tensor_t* qtts_voc_tf_in(const qtts_vocoder_t* v, int which)
{ return v ? (which ? &v->tf_in_b : &v->tf_in_w) : NULL; }
const qtts_device_tensor_t* qtts_voc_tf_out(const qtts_vocoder_t* v, int which)
{ return v ? (which ? &v->tf_out_b : &v->tf_out_w) : NULL; }
const qtts_voc_tf_layer_t* qtts_voc_tf_layer(const qtts_vocoder_t* v, int index)
{ return (v && index >= 0 && index < QTTS_VOC_TF_LAYERS) ? &v->tf[index] : NULL; }
const qtts_voc_upgroup_t* qtts_voc_upgroup(const qtts_vocoder_t* v, int index)
{ return (v && index >= 0 && index < QTTS_VOC_UP_GROUPS) ? &v->up[index] : NULL; }
const qtts_device_tensor_t* qtts_voc_dec_conv0(const qtts_vocoder_t* v, int is_bias)
{ return v ? (is_bias ? &v->dec_conv0_b : &v->dec_conv0_w) : NULL; }
const qtts_voc_decblock_t* qtts_voc_decblock(const qtts_vocoder_t* v, int index)
{ return (v && index >= 0 && index < QTTS_VOC_DEC_LAYERS) ? &v->dec[index] : NULL; }
const qtts_device_tensor_t* qtts_voc_dec_final(const qtts_vocoder_t* v, int kind)
{
    if (!v) return NULL;
    switch (kind) {
        case 0: return &v->dec_snake_alpha;
        case 1: return &v->dec_snake_beta;
        case 2: return &v->out_conv_w;
        default: return &v->out_conv_b;
    }
}
