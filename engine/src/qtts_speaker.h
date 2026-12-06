/* 说话人编码器（ECAPA-TDNN）内部接口。
 *
 * 上游对应 Qwen3TTSSpeakerEncoder：把 24 kHz 参考音频压成 2048 维 x-vector，
 * 用于 voice clone（复制音色）模式替换 codec 提示段的音色位置。
 *
 * 分工：
 *   qtts_mel.c     — 纯 C，host 侧 log-mel 前端（780 帧级别，CPU 数毫秒）
 *   qtts_speaker.cu — CUDA，卷积主干（TDNN / Res2Net / SE / ASP / fc）
 *
 * 权重只在 Base / CustomVoice 模型里（前缀 speaker_encoder.*，76 个张量）。
 */
#ifndef QTTS_SPEAKER_H
#define QTTS_SPEAKER_H

#include "qtts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------ mel 前端 */
/* 输入 mono float32 @ 24 kHz，输出 log-mel。
 * 布局：out_mel[m * n_frames + t]，即 [128, n_frames] 行主序（帧在末维），
 * 与上游 mel_spectrogram(...).transpose(1,2) 后的 [B, n_mels, T] 一致。
 * 调用方负责 qtts_mel_free()。 */
qtts_status_t qtts_mel_compute(const float* samples, int n_samples, int sample_rate,
                               float** out_mel, int* out_n_mels, int* out_n_frames);
void qtts_mel_free(float* mel);

/* --------------------------------------------------- Conv1d（设备侧） */
/* 与 nn.Conv1d(padding="same", padding_mode="reflect") 等价：
 *   T_out = T，左 pad = ((K-1)*dilation) / 2，右 pad = 余数，
 *   越界索引按 reflect（不含边界点）取：j < 0 → -j，j >= T → 2T-2-j。
 *   y[o, t] = bias[o] + sum_{c,k} w[o, c, k] * xp[c, t + k*dilation]
 *
 * x:    设备张量 [C, T] 行主序（= 上游 [B, C, T] 的 B=1 切片）
 * w:    设备张量 [O, C, K] 行主序（safetensors 里 nn.Conv1d 的原生布局）
 * bias: 设备张量 [O] 或 NULL
 * y:    输出，调用方提供已分配的 [O, T] 设备缓冲
 * relu: 非 0 时在 gemm 之后就地套 ReLU
 *
 * 额外要求 x/base_y 都是 FP32 连续内存；实现内部用一次 im2col + cublas SGEMM。
 * 允许 x == y（C == O 的就地残差场景），其余情况不得别名。 */
qtts_status_t qtts_spk_conv1d(qtts_gpu_t* gpu, void* cublas_handle,
                              const qtts_device_tensor_t* x,
                              const qtts_device_tensor_t* w,
                              const qtts_device_tensor_t* bias,
                              qtts_device_tensor_t* y,
                              int dilation, int relu);

/* ------------------------------------------------- 说话人编码器对象 */
typedef struct qtts_speaker_s qtts_speaker_t;

/* model_dir 是含 model.safetensors 的模型目录（Base / CustomVoice）。 */
qtts_status_t qtts_speaker_load(qtts_speaker_t** out, qtts_gpu_t* gpu,
                                const char* model_dir);
void qtts_speaker_free(qtts_speaker_t* spk);

/* 参考音频 → 2048 维 x-vector。samples 为 mono float32 @ 24 kHz。
 * out_emb 由调用方提供，长度 2048。 */
qtts_status_t qtts_speaker_embed(qtts_speaker_t* spk,
                                 const float* samples, int n_samples,
                                 float* out_emb);

/* 调试：把 mel / b0..b3 / mfa / asp / fc / emb 以 float32 raw 落盘到 dir，
 * 供 native 与上游 golden 逐层比对。dir 为 NULL 关闭。返回旧值。 */
const char* qtts_speaker_set_dump_dir(qtts_speaker_t* spk, const char* dir);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_SPEAKER_H */
