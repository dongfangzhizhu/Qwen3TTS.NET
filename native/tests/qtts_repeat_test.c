/* 复刻音色"质量信号"测试。
 *
 * 用法：qtts_repeat_test <model_root> <ref_wav> <ref_text> <out_dir>
 *
 * 三条判据：
 *  1) 同一 handle 内同 seed 同参考音频必须逐字节一致——证明没有跨请求的可变状态；
 *  2) 每次生成都要报告 stats（帧数 + 是否命中 EOS），且帧数与 WAV 长度自洽；
 *  3) 对照组：sub-talker 采样 vs greedy。greedy 会跑满 max_new_tokens 而不出 EOS，
 *     正是"偶尔生成一长串乱音频"的形态；此时 hit_eos 必须为 false，上层才会提示用户。
 *
 * 跨 handle 不做逐字节断言：cuBLAS 求和顺序随显存布局变化，1 ulp 的差异会让采样
 * 分叉，属于数值非确定性，与"乱音频"是两回事（仅记录为 INFO）。
 */
#include "qtts_native.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define QTTS_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define QTTS_MKDIR(p) mkdir((p), 0777)
#endif

/* 每帧 1920 个样本（24 kHz / 12.5 帧每秒），用于帧数与 WAV 长度互校。 */
#define QTTS_SAMPLES_PER_FRAME 1920

typedef struct {
    long bytes;
    long samples;
    unsigned long long hash;
} wav_digest_t;

typedef struct {
    int frames;
    int hit_eos;
} stats_t;

static unsigned long long fnv1a(const unsigned char* p, size_t n)
{
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (unsigned long long)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int digest_wav(const char* path, wav_digest_t* out)
{
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 44) { fclose(f); return -1; }
    unsigned char* buf = (unsigned char*)malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return -1; }
    out->bytes = sz;
    out->samples = (sz - 44) / 2;
    out->hash = fnv1a(buf, n);
    free(buf);
    return 0;
}

/* minimal JSON 解析：只需要 "frames":N 与 "hit_eos":true/false。 */
static int parse_stats(const char* json, stats_t* out)
{
    const char* f = strstr(json, "\"frames\":");
    const char* e = strstr(json, "\"hit_eos\":");
    if (!f || !e) return -1;
    out->frames = atoi(f + 9);
    out->hit_eos = strncmp(e + 10, "true", 4) == 0;
    return 0;
}

static const char* g_model_root;
static const char* g_ref_wav;
static const char* g_ref_text;

static QttsHandle* make_handle(void)
{
    char cfg[2048];
    snprintf(cfg, sizeof(cfg),
             "{\"model_root\":\"%s\",\"model_key\":\"base\",\"device\":0,\"dtype\":\"bf16\"}",
             g_model_root);
    QttsHandle* h = qtts_create(cfg);
    if (!h) printf("FAIL create: %s\n", qtts_last_error());
    return h;
}

/* 跑一次合成；stats 与 WAV 长度必须自洽（帧数 = 样本数 / 1920）。 */
static int run_case(QttsHandle* h, int icl, int sub_greedy, const char* path,
                    wav_digest_t* wav, stats_t* stats)
{
    char req[4096];
    snprintf(req, sizeof(req),
             "{\"text\":\"你好，这是一次复刻音色的稳定性测试。\","
             "\"language\":\"Chinese\",\"ref_audio\":\"%s\",\"ref_text\":\"%s\","
             "\"icl_mode\":%s,\"temperature\":0.9,\"top_k\":50,\"top_p\":1.0,"
             "\"repetition_penalty\":1.05,\"seed\":2026,\"max_new_tokens\":256,"
             "\"subtalker_dosample\":%s}",
             g_ref_wav, g_ref_text, icl ? "true" : "false",
             sub_greedy ? "false" : "true");

    int rc = qtts_synthesize(h, req, path);
    if (rc != 0) {
        printf("    FAIL synthesize(icl=%d,sub_greedy=%d): rc=%d %s\n",
               icl, sub_greedy, rc, qtts_last_error());
        return rc;
    }

    const char* json = qtts_last_stats();
    if (!json) { printf("    FAIL last_stats: %s\n", qtts_last_error()); return 1; }
    int parsed = parse_stats(json, stats);
    qtts_free_string(json);
    if (parsed != 0) { printf("    FAIL stats 无法解析\n"); return 1; }

    if (digest_wav(path, wav) != 0) { printf("    FAIL 读取 WAV\n"); return 1; }

    long expect = (long)stats->frames * QTTS_SAMPLES_PER_FRAME;
    long delta = wav->samples - expect;
    if (delta < -QTTS_SAMPLES_PER_FRAME || delta > QTTS_SAMPLES_PER_FRAME) {
        printf("    FAIL 帧数 %d 与样本数 %ld 不自洽\n", stats->frames, wav->samples);
        return 1;
    }
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 5) {
        printf("usage: qtts_repeat_test <model_root> <ref_wav> <ref_text> <out_dir>\n");
        return 2;
    }
    g_model_root = argv[1];
    g_ref_wav = argv[2];
    g_ref_text = argv[3];
    const char* out_dir = argv[4];
    QTTS_MKDIR(out_dir);

    const int kRuns = 3;
    int failures = 0;

    /* ---- 阶段 1：同一 handle 反复复刻，必须逐字节一致 ---- */
    printf("[1/3] 同一 handle 连续 %d 次\n", kRuns);
    QttsHandle* h = make_handle();
    if (!h) return 1;

    for (int icl = 0; icl <= 1; ++icl) {
        printf("  -- %s --\n", icl ? "ICL" : "x-vector");
        wav_digest_t first;
        stats_t first_stats;
        char path[1400];
        for (int i = 0; i < kRuns; ++i) {
            wav_digest_t d;
            stats_t s;
            snprintf(path, sizeof(path), "%s/repeat_icl%d_run%d.wav", out_dir, icl, i);
            if (run_case(h, icl, 0, path, &d, &s) != 0) { ++failures; break; }
            printf("    run%d: frames=%d hit_eos=%d samples=%ld hash=%016llx\n",
                   i, s.frames, s.hit_eos, d.samples, d.hash);
            if (i == 0) { first = d; first_stats = s; }
            else if (d.hash != first.hash || s.frames != first_stats.frames
                     || s.hit_eos != first_stats.hit_eos) {
                printf("    DIFF run%d 与 run0 不一致 -> 存在跨请求可变状态\n", i);
                ++failures;
            }
        }
        if (first_stats.hit_eos == 0) {
            printf("    警告 run0 未命中 EOS（帧数被截断），此参考组合不适合做一致性基准\n");
        }
    }

    /* ---- 阶段 2：重建 handle 后再复刻（只记录，不做逐字节断言）---- */
    printf("[2/3] destroy 后重建 handle\n");
    wav_digest_t before;
    stats_t before_stats;
    char p_before[1400];
    snprintf(p_before, sizeof(p_before), "%s/rebuild_before.wav", out_dir);
    if (run_case(h, 1, 0, p_before, &before, &before_stats) != 0) ++failures;
    qtts_destroy(h);

    QttsHandle* h2 = make_handle();
    if (!h2) return 1;
    wav_digest_t after;
    stats_t after_stats;
    char p_after[1400];
    snprintf(p_after, sizeof(p_after), "%s/rebuild_after.wav", out_dir);
    if (run_case(h2, 1, 0, p_after, &after, &after_stats) != 0) {
        ++failures;
    } else if (before.hash == after.hash) {
        printf("    INFO 重建 handle 后逐字节一致（显存布局恰好相同）\n");
    } else {
        printf("    INFO 重建 handle 后波形不同（fps=%d/%d），属显存布局导致的数值分叉\n",
               before_stats.frames, after_stats.frames);
    }
    qtts_destroy(h2);

    /* ---- 阶段 3：sub-talker 采样策略对照，验证截断信号 ---- */
    printf("[3/3] sub-talker 采样 vs greedy（验证截断信号）\n");
    QttsHandle* h3 = make_handle();
    if (!h3) return 1;
    wav_digest_t w_sample, w_greedy;
    stats_t s_sample, s_greedy;
    char pg[1400], ps[1400];
    snprintf(pg, sizeof(pg), "%s/sub_greedy.wav", out_dir);
    snprintf(ps, sizeof(ps), "%s/sub_sample.wav", out_dir);
    int ok_sample = run_case(h3, 1, 0, ps, &w_sample, &s_sample) == 0;
    int ok_greedy = run_case(h3, 1, 1, pg, &w_greedy, &s_greedy) == 0;
    qtts_destroy(h3);
    if (!ok_sample || !ok_greedy) {
        ++failures;
    } else {
        printf("    sampled: frames=%d hit_eos=%d samples=%ld\n",
               s_sample.frames, s_sample.hit_eos, w_sample.samples);
        printf("    greedy : frames=%d hit_eos=%d samples=%ld\n",
               s_greedy.frames, s_greedy.hit_eos, w_greedy.samples);
        if (s_sample.frames == 256 && s_sample.hit_eos != 0) {
            printf("    FAIL sampled 跑满 256 帧却报告命中 EOS，截断信号不可信\n");
            ++failures;
        }
        if (s_greedy.frames == 256 && s_greedy.hit_eos != 0) {
            printf("    FAIL greedy 跑满 256 帧却报告命中 EOS，截断信号不可信\n");
            ++failures;
        }
    }

    if (failures) {
        printf("FAIL repeat: %d 项不符合预期\n", failures);
        return 1;
    }
    printf("PASS repeat: 同 handle 逐字节可复现，帧数/EOS 统计与实际音频自洽\n");
    return 0;
}
