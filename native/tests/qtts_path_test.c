/* UTF-8 路径回归测试（不需要 GPU / 模型）。
 *
 * 用法：qtts_path_test [base_dir]
 *
 * 这是 "保存成功但复用报 EIO" 那个缺陷的护栏。根因是 MSVC 的 fopen 按 ANSI
 * 代码页（中文环境 CP936）解释 UTF-8 路径：`characters/二十五岁女性/prompt.qprompt`
 * 的字节被两两配成 GBK 汉字，末字节还把 `\` 吞掉，于是文件落到了上一级目录，
 * 读回时目标路径不存在 → fopen 返回 NULL → QTTS_E_IO。
 *
 * 判据：
 *   1) 含中文 + 空格的目录下保存 .qprompt，文件必须真的落在该目录；
 *      再读回，codes / x-vector 逐元素一致；
 *   2) 含中文路径写 WAV 再读回，采样率与样本数一致；
 *   3) 打开不存在的文件必须失败，且错误串带上具体路径（便于排查）。
 */
#include "qtts.h"
#include "qtts_path.h"
#include "qtts_prompt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static void check(int cond, const char* what)
{
    printf("%s %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) ++g_failures;
}

int main(int argc, char** argv)
{
    const char* base = (argc > 1) ? argv[1] : "artifacts/output/path_test_utf8";

    /* 目录名刻意带上中文、空格、全角括号与数字，覆盖最容易踩坑的组合。 */
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s/角色 测试（2026）", base);
    qtts_path_ensure_parent(dir);
    /* 只看"不崩溃"等于没测（`== 0 || 1` 恒真）。改成：建目录后必须能真的打开
     * 一个文件，否则后面的 round-trip 也是在错的目录里做。 */
    qtts_path_mkdir(dir);
    {
        char probe[1200];
        snprintf(probe, sizeof(probe), "%s/.dir_probe", dir);
        FILE* pf = qtts_path_fopen(probe, "wb");
        check(pf != NULL, "中文目录可写（mkdir 后能建文件）");
        /* 不删：Windows 的 remove() 同样按 ANSI 解释 UTF-8 路径，会删失败；
         * 探针文件留在测试目录里无害。 */
        if (pf) fclose(pf);
    }

    char prompt_path[1200];
    snprintf(prompt_path, sizeof(prompt_path), "%s/子目录/prompt.qprompt", dir);

    /* ---------------------------------------------------------- [1/3] prompt */
    printf("\n[1/3] .qprompt 在中文路径下 round-trip ...\n");
    {
        const int frames = 9;
        const int groups = 16;
        const int dim = 32;
        int codes[9 * 16];
        float xvec[32];
        for (int i = 0; i < frames * groups; ++i) codes[i] = 100 + i;
        for (int i = 0; i < dim; ++i) xvec[i] = (float)i * 0.25f - 3.0f;

        qtts_status_t st = qtts_prompt_save(prompt_path, codes, frames, groups, xvec, dim);
        if (st != QTTS_OK) printf("  save: %s\n", qtts_prompt_last_error());
        check(st == QTTS_OK, "保存带中文路径的 .qprompt");

        qtts_prompt_t back;
        st = qtts_prompt_load(prompt_path, &back);
        if (st != QTTS_OK) printf("  load: %s\n", qtts_prompt_last_error());
        check(st == QTTS_OK, "读回带中文路径的 .qprompt");
        if (st == QTTS_OK) {
            check(back.n_ref_frames == frames && back.n_code_groups == groups
                      && back.xvec_dim == dim,
                  "读回的维度与写入一致");
            int codes_ok = 1;
            for (int i = 0; i < frames * groups; ++i)
                if (back.codes[i] != codes[i]) codes_ok = 0;
            check(codes_ok, "ref_codes 逐元素一致");
            int xvec_ok = 1;
            for (int i = 0; i < dim; ++i)
                if (fabsf(back.xvec[i] - xvec[i]) > 1e-6f) xvec_ok = 0;
            check(xvec_ok, "x-vector 逐元素一致");
            qtts_prompt_free(&back);
        }
    }

    /* ------------------------------------------------------------- [2/3] WAV */
    printf("\n[2/3] WAV 在中文路径下 round-trip ...\n");
    {
        char wav_path[1200];
        snprintf(wav_path, sizeof(wav_path), "%s/参考 音频.wav", dir);

        qtts_audio_t a;
        memset(&a, 0, sizeof(a));
        a.sample_rate = 24000;
        a.count = 2400;
        a.samples = (float*)malloc(sizeof(float) * a.count);
        for (size_t i = 0; i < a.count; ++i)
            a.samples[i] = 0.5f * sinf((float)i * 0.01f);

        qtts_status_t st = qtts_write_wav(wav_path, &a);
        if (st != QTTS_OK) printf("  write: %s\n", qtts_pipeline_last_error());
        check(st == QTTS_OK, "写带中文路径的 WAV");

        qtts_audio_t r;
        st = qtts_wav_read(wav_path, &r);
        if (st != QTTS_OK) printf("  read: %s\n", qtts_path_last_error());
        check(st == QTTS_OK, "读带中文路径的 WAV");
        if (st == QTTS_OK) {
            check(r.sample_rate == 24000, "采样率保持 24 kHz");
            check(r.count == a.count, "样本数一致");
            qtts_audio_free(&r);
        }
        free(a.samples);
    }

    /* ------------------------------------------------- [3/3] 错误串必须可操作 */
    printf("\n[3/3] 打不开时错误串带上具体路径 ...\n");
    {
        char missing[1200];
        snprintf(missing, sizeof(missing), "%s/不存在/prompt.qprompt", dir);
        qtts_prompt_t p;
        qtts_status_t st = qtts_prompt_load(missing, &p);
        const char* err = qtts_prompt_last_error();
        check(st == QTTS_E_IO, "不存在的 .qprompt 返回 EIO");
        check(err && strstr(err, "不存在") != NULL, "错误串包含出错的路径");
        printf("  error: %s\n", err ? err : "(null)");
    }

    printf("\n%s (%d failure(s))\n", g_failures ? "FAILED" : "ALL PASSED", g_failures);
    return g_failures ? 1 : 0;
}
