/* BPE 分词：UTF-8 文本 -> token id（读模型目录下的 vocab.json）。
 *
 * 为什么单独成头：原先各调用点写的是块作用域的 `extern int qtts_bpe_encode(...);`，
 * 一旦在块外使用就成了隐式声明。GCC 14 起把 -Wimplicit-function-declaration
 * 升级为 **error**（CI 的 ubuntu-latest 已是 GCC 15），于是同一份代码在
 * MSVC / GCC 12 上能过、在 CI 上直接编译失败。头文件里声明一次，所有 .c 共用。
 */
#ifndef QTTS_TOKENIZER_H
#define QTTS_TOKENIZER_H

#ifdef __cplusplus
extern "C" {
#endif

/* 把 utf8 编码成 token id 写入 out（最多 cap 个）。
 * 返回写入个数；模型目录未设置、词表打不开或参数非法时返回 0。 */
int qtts_bpe_encode(const char* utf8, int* out, int cap);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_TOKENIZER_H */
