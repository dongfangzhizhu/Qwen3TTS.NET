/* Native 12Hz speech tokenizer decoder (codec -> 24 kHz waveform).
 * 规格来源：qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
 * 本文件只声明接口；实现位于 qtts_vocoder.c / qtts_vocoder_kernels.cu。
 */
#ifndef QTTS_VOCODER_H
#define QTTS_VOCODER_H

#include "qtts.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QTTS_VOC_NQ          16
#define QTTS_VOC_TF_LAYERS   8
#define QTTS_VOC_UP_GROUPS   2
#define QTTS_VOC_DEC_LAYERS  4
#define QTTS_VOC_UPSAMPLE    1920

typedef struct {
    qtts_device_tensor_t in_norm, post_norm;
    qtts_device_tensor_t q_proj, k_proj, v_proj, o_proj;
    qtts_device_tensor_t gate_proj, up_proj, down_proj;
    qtts_device_tensor_t attn_scale, mlp_scale;
} qtts_voc_tf_layer_t;

typedef struct {
    qtts_device_tensor_t alpha, beta;
    qtts_device_tensor_t conv1_w, conv1_b;
    qtts_device_tensor_t conv2_w, conv2_b;
    qtts_device_tensor_t act1_alpha, act1_beta;
    qtts_device_tensor_t act2_alpha, act2_beta;
} qtts_voc_resunit_t;

typedef struct {
    qtts_device_tensor_t snake_alpha, snake_beta;
    qtts_device_tensor_t trans_w, trans_b;
    qtts_voc_resunit_t units[3];
} qtts_voc_decblock_t;

typedef struct {
    qtts_device_tensor_t trans_w, trans_b;
    qtts_device_tensor_t dw_w, dw_b, norm_w, norm_b;
    qtts_device_tensor_t pw1_w, pw1_b, pw2_w, pw2_b;
    qtts_device_tensor_t gamma;
} qtts_voc_upgroup_t;

typedef struct {
    qtts_device_tensor_t sums[QTTS_VOC_NQ];
    qtts_device_tensor_t usages[QTTS_VOC_NQ];
    qtts_device_tensor_t first_out_proj;
    qtts_device_tensor_t rest_out_proj;
} qtts_voc_rvq_t;

typedef struct qtts_vocoder_s qtts_vocoder_t;

qtts_status_t qtts_vocoder_load(qtts_vocoder_t** out, qtts_gpu_t* gpu,
                                const char* model_dir);
void          qtts_vocoder_free(qtts_vocoder_t* voc);
const char*   qtts_vocoder_last_error(void);

/* codes: [n_frames][QTTS_VOC_NQ] 的 int 矩阵（主机内存，行连续）。
 * 返回主机端 float 波形，调用方用 free() 释放。 */
qtts_status_t qtts_vocoder_decode(qtts_vocoder_t* voc, const int* codes,
                                  int n_frames, float** out_samples,
                                  size_t* out_count);

/* 供 CUDA 翻译单元访问的权重访问器。 */
const qtts_voc_rvq_t* qtts_voc_rvq(const qtts_vocoder_t* v);
const qtts_device_tensor_t* qtts_voc_pre_conv(const qtts_vocoder_t* v, int is_bias);
const qtts_device_tensor_t* qtts_voc_tf_norm(const qtts_vocoder_t* v);
const qtts_device_tensor_t* qtts_voc_tf_in(const qtts_vocoder_t* v, int which);
const qtts_device_tensor_t* qtts_voc_tf_out(const qtts_vocoder_t* v, int which);
const qtts_voc_tf_layer_t* qtts_voc_tf_layer(const qtts_vocoder_t* v, int index);
const qtts_voc_upgroup_t* qtts_voc_upgroup(const qtts_vocoder_t* v, int index);
const qtts_device_tensor_t* qtts_voc_dec_conv0(const qtts_vocoder_t* v, int is_bias);
const qtts_voc_decblock_t* qtts_voc_decblock(const qtts_vocoder_t* v, int index);
const qtts_device_tensor_t* qtts_voc_dec_final(const qtts_vocoder_t* v, int kind);
void* qtts_voc_cublas(qtts_vocoder_t* v);

/* CUDA 侧前向入口，返回设备指针；长度 = n_frames * QTTS_VOC_UPSAMPLE。 */
qtts_status_t qtts_voc_forward_cuda(qtts_vocoder_t* v, const int* codes,
                                    int n_frames, float** out_device,
                                    size_t* out_count, char* err, size_t err_size);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_VOCODER_H */
