/* UTF-8 路径的文件 / 目录操作（纯 host C）。
 *
 * 为什么需要这一层：MSVC 的 fopen 按 **ANSI 代码页**（中文环境是 CP936/GBK）
 * 解释 char* 路径。而本项目对外暴露的所有路径都是 UTF-8（C ABI、.NET 的
 * Encoding.UTF8、JSON 请求体）。两者不一致时会出现两种灾难：
 *
 *   1) fopen 把 UTF-8 字节按 GBK 配对解码，产生完全不同的文件名；
 *   2) 更坏的是双字节配对会**吞掉紧随其后的路径分隔符**，于是文件被写进
 *      上一级目录（实测 characters/二十五岁女性/prompt.qprompt 变成
 *      characters/浜屽崄浜斿瞾濂虫€\xE2\x82\xACprompt.qprompt）。
 *
 * 结果是"保存看起来成功、读回却 EIO"。修复方式：Windows 下把 UTF-8 转成
 * UTF-16 后走 _wfopen / _wmkdir，Linux/macOS 下 UTF-8 本来就是文件系统编码，
 * 直接用 POSIX API。
 */
#ifndef QTTS_PATH_H
#define QTTS_PATH_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 以 UTF-8 路径打开文件；mode 用 "rb"/"wb" 这类纯 ASCII 字面量。
 * 失败返回 NULL，并把含路径与系统错误码的原因写入 qtts_path_last_error()。 */
FILE* qtts_path_fopen(const char* path, const char* mode);

/* 只建最后一级目录；目录已存在视为成功。返回 0 表示成功。 */
int qtts_path_mkdir(const char* path);

/* 逐级创建 path 的父目录（不含最后一段文件名）。
 * 单段路径（无分隔符）、相对路径都安全跳过。 */
void qtts_path_ensure_parent(const char* path);

/* 取 path 的父目录写入 out（不含末尾分隔符）；无父目录时 out 为空串。 */
void qtts_path_dirname(const char* path, char* out, size_t cap);

/* 最近一次失败的 UTF-8 描述（静态缓冲，下次成功调用时清空）。 */
const char* qtts_path_last_error(void);

/* 供调用方补充上下文时手动清空。 */
void qtts_path_clear_error(void);

/* 写入一条自定义错误（例如 fopen 成功但读到半截文件）。 */
void qtts_path_set_error(const char* msg);

#ifdef __cplusplus
}
#endif

#endif /* QTTS_PATH_H */
