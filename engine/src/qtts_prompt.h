/* ICL 音色 prompt 的二进制固化格式。
 *
 * 对齐上游 characters.py 的 prompt.pt（ref_code + speaker embedding），
 * 但用原生可读的小端二进制，避免 native 依赖 PyTorch 序列化格式。
 *
 * 布局（全部小端，无对齐填充）：
 *   offset  size  field
 *   0       8     magic "QTTSPRM1"
 *   8       4     version (uint32) = 1
 *   12      4     n_ref_frames (int32)
 *   16      4     n_code_groups (int32)
 *   20      4     xvec_dim (int32)
 *   24      ...   ref_codes [n_ref_frames][n_code_groups] int32
 *   ...     ...   x-vector [xvec_dim] float32
 */
#ifndef QTTS_PROMPT_H
#define QTTS_PROMPT_H

#include "qtts.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QTTS_PROMPT_MAGIC "QTTSPRM1"
#define QTTS_PROMPT_VERSION 1u

typedef struct {
    int n_ref_frames;
    int n_code_groups;
    int xvec_dim;
    int* codes;   /* [n_ref_frames][n_code_groups]，调用方释放 */
    float* xvec;  /* [xvec_dim]，调用方释放 */
} qtts_prompt_t;

/* 写盘。codes 为 [n_frames][n_groups] 主机 int 矩阵，xvec 为 float 向量。 */
qtts_status_t qtts_prompt_save(const char* path,
                               const int* codes, int n_frames, int n_groups,
                               const float* xvec, int xvec_dim);

/* 读盘并校验 magic / version / 维度；成功后 out 需由 qtts_prompt_free 释放。 */
qtts_status_t qtts_prompt_load(const char* path, qtts_prompt_t* out);
void qtts_prompt_free(qtts_prompt_t* p);

/* 最近一次读写错误文本（线程局部语义与引擎一致）。 */
const char* qtts_prompt_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_PROMPT_H */
