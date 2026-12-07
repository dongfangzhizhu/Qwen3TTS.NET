/* Qwen3-TTS 端到端合成 pipeline。
 *
 * 路线（对齐 qwen-tts 的 non_streaming_mode）：
 *   1. 按 chat template 分词：
 *        <|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n
 *   2. qtts_decode_build_prompt 构造 talker 的 prompt embedding 矩阵
 *   3. qtts_decode_prefill 跑完 prompt，得到首个 codec token
 *   4. qtts_decode_frame 逐帧生成 16 组 codec token
 *   5. 声码器解码成 24 kHz PCM
 */
#include "qtts.h"
#include "qtts_codec_encoder.h"
#include "qtts_decode.h"
#include "qtts_path.h"
#include "qtts_prompt.h"
#include "qtts_speaker.h"
#include "qtts_vocoder.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* 失败细节通道：native 层只会拿到状态码（如 EIO），而"哪个路径打不开、系统
 * 错误码是多少"才是可操作的诊断信息，必须能一路透出到 .NET / WebUI。 */
static char g_pipeline_error[768] = "";

const char* qtts_pipeline_last_error(void)
{
    return g_pipeline_error;
}

static void pipeline_clear_error(void)
{
    g_pipeline_error[0] = '\0';
}

static void pipeline_set_error(const char* fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_pipeline_error, sizeof(g_pipeline_error), fmt, ap);
    va_end(ap);
}

/* 输出目录不存在时 fopen 直接 EIO。C ABI 的调用方（含 shell 脚本、其他语言）
 * 通常不会预建目录，所以这里逐级创建父目录；已存在则忽略返回值。 */
static void ensure_parent_dir(const char* path)
{
    qtts_path_ensure_parent(path);
}

/* ---------------------------------------------------------- chat template */
/* 模板边界 token id 取自 config.json（im_start_token_id / im_end_token_id /
 * assistant_token_id），均已与 HF Qwen2Tokenizer 实测核对。 */
static int build_prompt_tokens(const qtts_model_cfg_t* cfg, const char* text,
                               int* out, int cap)
{
    extern int qtts_bpe_encode(const char* utf8, int* out, int cap);

    const int IM_START = cfg->im_start_token_id;
    const int IM_END = cfg->im_end_token_id;
    const int ASSISTANT = cfg->assistant_token_id;
    const int NL = 198; /* "\n" 在 Qwen2 词表中固定为 198 */

    int n = 0;
#define PUSH(tok) do { if (n < cap) out[n++] = (tok); } while (0)
    PUSH(IM_START);
    PUSH(ASSISTANT);
    PUSH(NL);
    {
        int room = cap - n;
        if (room <= 0) return -1;
        int m = qtts_bpe_encode(text, out + n, room);
        if (m <= 0) return -1;
        n += m;
    }
    PUSH(IM_END);
    PUSH(NL);
    PUSH(IM_START);
    PUSH(ASSISTANT);
    PUSH(NL);
#undef PUSH
    return n;
}

/* ---------------------------------------------------------- instruct 模板 */
/* VoiceDesign / CustomVoice 的 instruct 文本，上游按
 *   f"<|im_start|>user\n{instruct}<|im_end|>\n"
 * 分词后整段投影进 prompt（见 qwen3_tts_model._build_instruct_text）。
 * "user" = 872，已用 HF Qwen2Tokenizer 实测核对（.instr_truth.py）。 */
static int build_instruct_tokens(const qtts_model_cfg_t* cfg, const char* instruct,
                                 int* out, int cap)
{
    extern int qtts_bpe_encode(const char* utf8, int* out, int cap);

    const int IM_START = cfg->im_start_token_id;
    const int IM_END = cfg->im_end_token_id;
    const int USER = 872;
    const int NL = 198;

    int n = 0;
#define PUSH(tok) do { if (n < cap) out[n++] = (tok); } while (0)
    PUSH(IM_START);
    PUSH(USER);
    PUSH(NL);
    {
        int room = cap - n;
        if (room <= 0) return -1;
        int m = qtts_bpe_encode(instruct, out + n, room);
        if (m < 0) return -1;
        n += m;
    }
    PUSH(IM_END);
    PUSH(NL);
#undef PUSH
    return n;
}

/* ------------------------------------------------------------ generation */
/* 调试钩子：设置环境变量 QTTS_DUMP_CODES=<路径> 时，把本次生成的 token 序列
 * 落盘（int32: frames, groups, codes...；同目录 .ids 文件写 prompt token）。
 * 仅供与参考实现逐 token 对齐，正常运行不产生任何 IO。 */
static void maybe_dump_codes(const char* path, const int* codes, int frames,
                             int groups, const int* ids, int n_ids,
                             const int* ins_ids, int n_ins)
{
    if (!path || !*path) return;
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(&frames, sizeof(int), 1, f);
    fwrite(&groups, sizeof(int), 1, f);
    fwrite(codes, sizeof(int), (size_t)frames * groups, f);
    fclose(f);

    char p2[1200];
    snprintf(p2, sizeof(p2), "%s.ids", path);
    f = fopen(p2, "wb");
    if (!f) return;
    fwrite(&n_ids, sizeof(int), 1, f);
    fwrite(ids, sizeof(int), (size_t)n_ids, f);
    fclose(f);

    /* instruct token 单独落盘：参考实现用 HF 分词器自行分词，
     * 因此在比对上同时覆盖 native BPE 对 instruct 文本的正确性。 */
    if (n_ins > 0) {
        snprintf(p2, sizeof(p2), "%s.ins", path);
        f = fopen(p2, "wb");
        if (f) {
            fwrite(&n_ins, sizeof(int), 1, f);
            fwrite(ins_ids, sizeof(int), (size_t)n_ins, f);
            fclose(f);
        }
    }
}

/* ---------------------------------------------------------- 流式 PCM 吐出 */
/* 上一次生成的统计（不含 EOS 的帧数 + 是否命中 EOS）。
 * 未命中意味着帧数被 max_new_tokens 截断，上层据此提示用户音频可能异常。 */
static int g_last_gen_frames = 0;
static int g_last_hit_eos = 1;

void qtts_pipeline_last_stats(int* out_frames, int* out_hit_eos)
{
    if (out_frames) *out_frames = g_last_gen_frames;
    if (out_hit_eos) *out_hit_eos = g_last_hit_eos;
}

/* 与 qtts_vocoder_decode_chunked 同一混合策略，但按「已生成帧数」增量调用，
 * 使音频在生成过程中即可吐出。dec_codes 含 ICL 参考段前缀（n_ref 帧）。 */
typedef struct {
    qtts_vocoder_t* voc;
    const int* dec_codes;
    int groups;
    int n_ref;          /* ICL 参考段帧数，非 ICL 为 0 */
    int chunk;          /* 每块新增帧数 */
    int context;        /* 左上下文帧数 */
    int calibration;    /* max(chunk, context) */
    int emitted;        /* 已吐出的生成帧数 */
    size_t prev_gen_len;/* 阶段1 已吐出的样本位置（含参考段偏移） */
    double spf;         /* 每生成帧样本数 */
    int spf_valid;
    qtts_pcm_chunk_cb cb;
    void* ud;
    int sample_rate;
} qtts_stream_state_t;

static qtts_status_t stream_emit(qtts_stream_state_t* s, int frames_now, int n_new)
{
    const int n_total_dec = s->n_ref + frames_now;
    float* audio = NULL;
    size_t naudio = 0;
    const float* new_audio = NULL;
    size_t n_new_audio = 0;
    qtts_status_t st;

    if (!s->spf_valid) {
        /* 阶段1：累积全量解码，吐出相对上次的新增尾部。 */
        st = qtts_vocoder_decode(s->voc, s->dec_codes, n_total_dec, &audio, &naudio);
        if (st != QTTS_OK) return st;
        size_t ref_samples = 0;
        if (s->n_ref > 0 && n_total_dec > 0) {
            ref_samples = (size_t)((double)s->n_ref / (double)n_total_dec * (double)naudio);
        }
        if (s->prev_gen_len < ref_samples) s->prev_gen_len = ref_samples;
        if (s->prev_gen_len > naudio) s->prev_gen_len = naudio;
        new_audio = audio + s->prev_gen_len;
        n_new_audio = naudio - s->prev_gen_len;
        s->prev_gen_len = naudio;
        if (frames_now >= s->calibration && naudio > ref_samples) {
            s->spf = (double)(naudio - ref_samples) / (double)frames_now;
            s->spf_valid = 1;
        }
    } else {
        /* 阶段2：滑窗解码，裁掉左上下文对应样本。 */
        int ctx_start = n_total_dec - n_new - s->context;
        if (ctx_start < 0) ctx_start = 0;
        const int win_len = n_total_dec - ctx_start;
        st = qtts_vocoder_decode(s->voc,
                                 s->dec_codes + (size_t)ctx_start * (size_t)s->groups,
                                 win_len, &audio, &naudio);
        if (st != QTTS_OK) return st;
        const int n_ctx = win_len - n_new;
        if (n_ctx > 0) {
            size_t ctx_samples = (size_t)llround((double)n_ctx * s->spf);
            if (ctx_samples > naudio) ctx_samples = naudio;
            new_audio = audio + ctx_samples;
            n_new_audio = naudio - ctx_samples;
        } else {
            new_audio = audio;
            n_new_audio = naudio;
        }
    }

    int cb_rc = 0;
    if (n_new_audio > 0) {
        cb_rc = s->cb(new_audio, n_new_audio, s->sample_rate, s->ud);
    }
    free(audio);
    if (cb_rc != 0) return (qtts_status_t)cb_rc;
    return QTTS_OK;
}

static qtts_status_t generate_base(qtts_model_t* model, qtts_vocoder_t* voc,
                                   qtts_gpu_t* gpu,
                                   const qtts_generate_request_t* req,
                                   const float* speaker_embed,
                                   const int* ref_codes, int n_ref_frames,
                                   const int* ref_ids, int n_ref_ids,
                                   qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !req->text || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    const qtts_model_cfg_t* cfg = qtts_model_config(model);

    int ids[768];
    int n_ids = build_prompt_tokens(cfg, req->text, ids, 768);
    if (n_ids <= 8) return QTTS_E_INVALID_ARG;

    /* instruct 段（可选）：VoiceDesign 必需，CustomVoice 可作为风格提示 */
    int ins_ids[512];
    int n_ins = 0;
    if (req->instruct && *req->instruct) {
        n_ins = build_instruct_tokens(cfg, req->instruct, ins_ids, 512);
        if (n_ins <= 4) n_ins = 0;   /* 分词失败则按无 instruct 处理 */
    }

    qtts_decode_ctx_t* ctx = NULL;
    qtts_status_t st = qtts_decode_ctx_create(&ctx, model, gpu);
    if (st != QTTS_OK) return st;

    /* 采样参数：请求里 temperature<=0 表示 greedy（逐 token 对齐测试用） */
    qtts_decode_set_sampling(ctx, req->temperature, req->top_k, req->top_p, req->seed);
    qtts_decode_set_min_new_tokens(ctx, req->min_new_tokens);
    qtts_decode_set_subtalker_sampling(ctx, req->subtalker_dosample,
                                       req->subtalker_top_k,
                                       req->subtalker_top_p,
                                       req->subtalker_temperature);
    qtts_decode_set_penalty(ctx, req->repetition_penalty);

    const float* embeds = NULL;
    int n_pos = 0;
    /* 指定语言/音色时分别走带语言 id 的 think 提示与预置音色位置；
     * speaker_embed 非空时（voice clone）音色位改用参考音频的 x-vector。 */
    const int lang_id = qtts_config_language_id(cfg, req->language);
    const int spk_id = qtts_config_speaker_id(cfg, req->speaker);
    st = qtts_decode_build_prompt(ctx, ids, n_ids, lang_id, spk_id, speaker_embed,
                                  n_ins > 0 ? ins_ids : NULL, n_ins,
                                  ref_ids, n_ref_ids, ref_codes, n_ref_frames,
                                  &embeds, &n_pos);
    if (st != QTTS_OK) { qtts_decode_ctx_destroy(ctx); return st; }

    int first = 0;
    st = qtts_decode_prefill(ctx, embeds, n_pos, &first);
    if (st != QTTS_OK) { qtts_decode_ctx_destroy(ctx); return st; }

    const int groups = cfg->talker.num_code_groups;
    /* 逐帧路径下 predictor 段每帧约 1400 次内核提交，占了大半帧时间；
     * 固化成 CUDA graph 后整段只需一次提交。建图失败则退回逐 kernel 路径。 */
    qtts_decode_prepare_graph(ctx, groups);
    int max_frames = req->max_new_tokens > 0 ? req->max_new_tokens : 200;
    if (max_frames > 4096) max_frames = 4096;
    int* codes = (int*)malloc((size_t)max_frames * groups * sizeof(int));
    if (!codes) { qtts_decode_ctx_destroy(ctx); return QTTS_E_OOM; }

    /* 流式准备：dec_codes 前缀放 ICL 参考码，生成帧逐帧追加；
     * 非 ICL 时直接复用 codes，零额外拷贝。 */
    const int streaming = req->on_pcm_chunk && req->stream_chunk_size > 0;
    qtts_stream_state_t stream_state;
    int* dec_codes = NULL;
    if (streaming) {
        if (n_ref_frames > 0 && ref_codes) {
            dec_codes = (int*)malloc((size_t)(n_ref_frames + max_frames) * groups * sizeof(int));
            if (!dec_codes) { free(codes); qtts_decode_ctx_destroy(ctx); return QTTS_E_OOM; }
            memcpy(dec_codes, ref_codes, (size_t)n_ref_frames * groups * sizeof(int));
        }
        const int context = req->stream_context > 0 ? req->stream_context : 25;
        memset(&stream_state, 0, sizeof(stream_state));
        stream_state.voc = voc;
        stream_state.dec_codes = dec_codes ? dec_codes : codes;
        stream_state.groups = groups;
        stream_state.n_ref = dec_codes ? n_ref_frames : 0;
        stream_state.chunk = req->stream_chunk_size;
        stream_state.context = context;
        stream_state.calibration = context > req->stream_chunk_size
                                   ? context : req->stream_chunk_size;
        stream_state.cb = req->on_pcm_chunk;
        stream_state.ud = req->on_pcm_chunk_ud;
        stream_state.sample_rate = cfg->output_sample_rate > 0 ? cfg->output_sample_rate : 24000;
    }

    int frames = 0;      /* 含 EOS 帧，供 codes dump 与既有非流式路径使用 */
    int gen_frames = 0;  /* 不含 EOS，流式解码只吐出这些帧 */
    int hit_eos = 0;     /* 未命中说明被 max_new_tokens 截断 */
    clock_t t_frames = clock();
    for (int f = 0; f < max_frames; ++f) {
        int* row = codes + (size_t)f * groups;
        st = qtts_decode_frame(ctx, row, groups);
        if (st != QTTS_OK) break;
        ++frames;
        if (row[0] == cfg->codec_eos_token_id) { hit_eos = 1; break; }  /* EOS 帧不参与解码 */
        ++gen_frames;

        if (streaming) {
            if (dec_codes) {
                memcpy(dec_codes + (size_t)(stream_state.n_ref + f) * groups,
                       row, (size_t)groups * sizeof(int));
            }
            if (gen_frames - stream_state.emitted >= stream_state.chunk) {
                st = stream_emit(&stream_state, gen_frames, gen_frames - stream_state.emitted);
                if (st != QTTS_OK) break;
                stream_state.emitted = gen_frames;
            }
        }
    }
    double frames_s = (double)(clock() - t_frames) / CLOCKS_PER_SEC;
    qtts_decode_ctx_destroy(ctx);

    /* 截断是"乱音频"最常见的成因（跑到帧上限也没有 EOS，听起来像一长串噪声），
     * 因此在这里落一份统计供上层显式提示，而不是让它静默通过。 */
    g_last_gen_frames = gen_frames;
    g_last_hit_eos = hit_eos;
    if (!hit_eos && st == QTTS_OK) {
        fprintf(stderr, "[qtts_pipeline] 警告：未生成 EOS，已跑满 max_new_tokens=%d 帧\n",
                max_frames);
    }

    if (st != QTTS_OK || frames <= 0) {
        free(dec_codes); free(codes);
        return st != QTTS_OK ? st : QTTS_E_MODEL;
    }

    maybe_dump_codes(getenv("QTTS_DUMP_CODES"), codes, frames, groups, ids, n_ids,
                     n_ins > 0 ? ins_ids : NULL, n_ins);

    if (streaming) {
        /* 尾块：EOS 或帧上限处吐出不足 chunk 的剩余帧。 */
        if (gen_frames > stream_state.emitted) {
            st = stream_emit(&stream_state, gen_frames, gen_frames - stream_state.emitted);
        }
        free(dec_codes);
        free(codes);
        if (st != QTTS_OK) return st;
        out->samples = NULL;
        out->count = 0;
        out->sample_rate = stream_state.sample_rate;
        return QTTS_OK;
    }

    /* 非流式：整段解码，行为与改动前完全一致。 */
    dec_codes = codes;
    int dec_frames = frames;
    if (n_ref_frames > 0 && ref_codes) {
        dec_frames = n_ref_frames + frames;
        dec_codes = (int*)malloc((size_t)dec_frames * groups * sizeof(int));
        if (!dec_codes) { free(codes); return QTTS_E_OOM; }
        memcpy(dec_codes, ref_codes, (size_t)n_ref_frames * groups * sizeof(int));
        memcpy(dec_codes + (size_t)n_ref_frames * groups, codes,
               (size_t)frames * groups * sizeof(int));
    }

    float* samples = NULL;
    size_t ns = 0;
    clock_t t_voc = clock();
    st = qtts_vocoder_decode(voc, dec_codes, dec_frames, &samples, &ns);
    if (getenv("QTTS_PROFILE_TIME")) {
        fprintf(stderr, "[profile] frames=%d frame_loop=%.3fs (%.2f ms/frame) vocoder=%.3fs\n",
                frames, frames_s, frames > 0 ? frames_s * 1000.0 / frames : 0.0,
                (double)(clock() - t_voc) / CLOCKS_PER_SEC);
    }
    if (dec_codes != codes) free(dec_codes); /* ICL 时是独立缓冲，否则与 codes 同一块 */
    free(codes);
    if (st != QTTS_OK) return st;

    /* 裁掉参考音频段：cut = ref_len / total_len * wav_len（上游整数截断）。 */
    if (n_ref_frames > 0 && dec_frames > 0) {
        size_t cut = (size_t)((double)n_ref_frames / (double)dec_frames * (double)ns);
        if (cut >= ns) cut = ns ? ns - 1 : 0;
        memmove(samples, samples + cut, (ns - cut) * sizeof(float));
        ns -= cut;
    }

    out->samples = samples;
    out->count = ns;
    out->sample_rate = 24000;
    return QTTS_OK;
}

/* ------------------------------------------------ speaker encoder 缓存 */
/* x-vector 提取要加载 76 个张量（约 30 MB）。单个引擎进程内模型目录固定，
 * 因此按 (gpu, model_dir) 缓存一份，避免每次合成都重读 safetensors。 */
static qtts_speaker_t* g_spk = NULL;
static qtts_gpu_t* g_spk_gpu = NULL;
static char g_spk_dir[1024] = "";

static qtts_speaker_t* speaker_for(qtts_gpu_t* gpu, const char* dir)
{
    if (!dir || !dir[0]) return NULL;
    if (g_spk && g_spk_gpu == gpu && strcmp(g_spk_dir, dir) == 0) return g_spk;

    if (g_spk) {
        qtts_speaker_free(g_spk);
        g_spk = NULL;
        g_spk_gpu = NULL;
        g_spk_dir[0] = '\0';
    }
    if (qtts_speaker_load(&g_spk, gpu, dir) != QTTS_OK) {
        g_spk = NULL;
        return NULL;
    }
    g_spk_gpu = gpu;
    snprintf(g_spk_dir, sizeof(g_spk_dir), "%s", dir);
    return g_spk;
}

/* 参考音频 → 24 kHz mono → 2048 维 x-vector。
 * 只接受 WAV（PCM 8/16/24/32、IEEE float32/64），其余格式由上层转换。 */
/* ------------------------------------------------ codec encoder 缓存 */
/* ICL 的 ref_code 提取需加载 speech_tokenizer encoder（约 4M 参数）。
 * 与 speaker encoder 同理：单进程内模型目录固定，按 (gpu, model_dir) 缓存。 */
static qtts_codec_encoder_t* g_codec = NULL;
static qtts_gpu_t* g_codec_gpu = NULL;
static char g_codec_dir[1024] = "";

static qtts_codec_encoder_t* codec_for(qtts_gpu_t* gpu, const char* dir)
{
    if (!dir || !dir[0]) return NULL;
    if (g_codec && g_codec_gpu == gpu && strcmp(g_codec_dir, dir) == 0) return g_codec;

    if (g_codec) {
        qtts_codec_encoder_free(g_codec);
        g_codec = NULL;
        g_codec_gpu = NULL;
        g_codec_dir[0] = '\0';
    }
    if (qtts_codec_encoder_load(&g_codec, gpu, dir) != QTTS_OK) {
        g_codec = NULL;
        return NULL;
    }
    g_codec_gpu = gpu;
    snprintf(g_codec_dir, sizeof(g_codec_dir), "%s", dir);
    return g_codec;
}

/* handle 销毁时必须调用：缓存属于该 handle 的 GPU 上下文，
 * 留着会泄漏显存，也会让下一次 handle 重建的显存布局不同于首次。 */
void qtts_pipeline_release_caches(void)
{
    if (g_spk) {
        qtts_speaker_free(g_spk);
        g_spk = NULL;
    }
    g_spk_gpu = NULL;
    g_spk_dir[0] = '\0';
    if (g_codec) {
        qtts_codec_encoder_free(g_codec);
        g_codec = NULL;
    }
    g_codec_gpu = NULL;
    g_codec_dir[0] = '\0';
}

/* 参考音频 → 24 kHz mono → [frames][16] ref_code。
 * 帧数上界 ceil(n / 1920)，与 export_icl_golden.py 的 expected_frames 一致。 */static qtts_status_t encode_ref_codes(qtts_model_t* model, qtts_gpu_t* gpu,
                                      const char* wav_path,
                                      int** out_codes, int* out_frames)
{
    *out_codes = NULL;
    *out_frames = 0;
    qtts_codec_encoder_t* enc = codec_for(gpu, qtts_model_dir(model));
    if (!enc) {
        fprintf(stderr, "[qtts_pipeline] 无法加载 speech_tokenizer encoder (%s)\n",
                qtts_codec_encoder_last_error());
        return QTTS_E_MODEL;
    }

    qtts_audio_t ref;
    qtts_status_t st = qtts_wav_read(wav_path, &ref);
    if (st != QTTS_OK) {
        fprintf(stderr, "[qtts_pipeline] 读取参考音频失败 (%s): %s\n",
                wav_path, qtts_status_name(st));
        pipeline_set_error("read reference audio %s: %s", wav_path,
                           st == QTTS_E_IO ? qtts_path_last_error()
                                           : qtts_status_name(st));
        return st;
    }

    float* mono = ref.samples;
    size_t n = ref.count;
    float* resampled = NULL;
    if (ref.sample_rate != 24000) {
        size_t n2 = 0;
        st = qtts_resample_mono(mono, n, ref.sample_rate, 24000, &resampled, &n2);
        if (st != QTTS_OK) { qtts_audio_free(&ref); return st; }
        free(mono);
        mono = resampled;
        n = n2;
    }
    if (n < 1920) {   /* 至少一帧参考音频 */
        fprintf(stderr, "[qtts_pipeline] 参考音频过短，无法提取 ref_code\n");
        if (mono != ref.samples) free(mono);
        qtts_audio_free(&ref);
        return QTTS_E_INVALID_ARG;
    }

    int max_frames = (int)(n / 1920) + 8;
    int* codes = (int*)malloc((size_t)max_frames * QTTS_CODEC_NQ * sizeof(int));
    if (!codes) {
        if (mono != ref.samples) free(mono);
        qtts_audio_free(&ref);
        return QTTS_E_OOM;
    }
    int frames = 0, quantizers = 0;
    st = qtts_codec_encode(enc, mono, (int)n, codes, &frames, &quantizers);
    if (mono != ref.samples) free(mono);
    qtts_audio_free(&ref);
    if (st != QTTS_OK) {
        fprintf(stderr, "[qtts_pipeline] ref_code 编码失败: %s (%s)\n",
                qtts_status_name(st), qtts_codec_encoder_last_error());
        free(codes);
        return st;
    }
    if (quantizers != QTTS_CODEC_NQ) {
        fprintf(stderr, "[qtts_pipeline] ref_code 组数异常: %d\n", quantizers);
        free(codes);
        return QTTS_E_MODEL;
    }

    *out_codes = codes;
    *out_frames = frames;
    return QTTS_OK;
}

static qtts_status_t extract_speaker_embed(qtts_model_t* model, qtts_gpu_t* gpu,
                                           const char* wav_path,
                                           float* out_emb, int emb_dim)
{
    const qtts_model_cfg_t* cfg = qtts_model_config(model);
    qtts_speaker_t* spk = speaker_for(gpu, qtts_model_dir(model));
    if (!spk) {
        fprintf(stderr, "[qtts_pipeline] 该模型不含 speaker_encoder 权重，无法复刻音色\n");
        return QTTS_E_MODEL;
    }

    qtts_audio_t ref;
    qtts_status_t st = qtts_wav_read(wav_path, &ref);
    if (st != QTTS_OK) {
        fprintf(stderr, "[qtts_pipeline] 读取参考音频失败 (%s): %s\n",
                wav_path, qtts_status_name(st));
        pipeline_set_error("read reference audio %s: %s", wav_path,
                           st == QTTS_E_IO ? qtts_path_last_error()
                                           : qtts_status_name(st));
        return st;
    }

    const int want_sr = cfg->speaker_sample_rate > 0 ? cfg->speaker_sample_rate : 24000;
    float* mono = ref.samples;
    size_t n = ref.count;
    float* resampled = NULL;
    if (ref.sample_rate != want_sr) {
        size_t n2 = 0;
        st = qtts_resample_mono(mono, n, ref.sample_rate, want_sr, &resampled, &n2);
        if (st != QTTS_OK) { qtts_audio_free(&ref); return st; }
        free(mono);
        mono = resampled;
        n = n2;
    }

    if (n < (size_t)(want_sr / 10)) {   /* 至少 100 ms，否则统计量不可靠 */
        fprintf(stderr, "[qtts_pipeline] 参考音频过短：%.3f s\n", (double)n / want_sr);
        free(mono);
        return QTTS_E_INVALID_ARG;
    }

    st = qtts_speaker_embed(spk, mono, (int)n, out_emb);
    free(mono);
    if (st != QTTS_OK) return st;
    if (emb_dim != cfg->talker.hidden_size) {
        fprintf(stderr, "[qtts_pipeline] x-vector 维度 %d 与 talker 隐维度 %d 不一致\n",
                emb_dim, cfg->talker.hidden_size);
        return QTTS_E_MODEL;
    }
    return QTTS_OK;
}

/* 从参考音频提取 ICL prompt 并固化为 .qprompt（角色档案使用）。
 * 与 qtts_generate_clone 的 ICL 路径共用同一组提取器，保证音色一致。 */
qtts_status_t qtts_capture_prompt(qtts_model_t* model, qtts_gpu_t* gpu,
                                  const char* ref_audio_path, const char* out_path)
{
    if (!model || !gpu || !ref_audio_path || !out_path) return QTTS_E_INVALID_ARG;
    pipeline_clear_error();
    const qtts_model_cfg_t* cfg = qtts_model_config(model);
    const int dim = cfg->speaker_enc_dim > 0 ? cfg->speaker_enc_dim : 2048;
    if (dim > 4096) return QTTS_E_MODEL;

    float xvec[4096];
    qtts_status_t st = extract_speaker_embed(model, gpu, ref_audio_path, xvec, dim);
    if (st != QTTS_OK) return st;

    int* codes = NULL;
    int frames = 0;
    st = encode_ref_codes(model, gpu, ref_audio_path, &codes, &frames);
    if (st != QTTS_OK) return st;

    st = qtts_prompt_save(out_path, codes, frames, QTTS_CODEC_NQ, xvec, dim);
    free(codes);
    if (st != QTTS_OK) {
        fprintf(stderr, "[qtts_pipeline] 固化 prompt 失败: %s\n", qtts_prompt_last_error());
    }
    return st;
}

qtts_status_t qtts_generate_clone(qtts_model_t* model, qtts_vocoder_t* voc,
                                  qtts_gpu_t* gpu,
                                  const qtts_generate_request_t* req,
                                  qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    pipeline_clear_error();

    /* 固化 prompt 路径：直接加载 ref_code + x-vector，跳过 codec/speaker encoder。
     * ref_text 仍必填（ICL prompt 的文本段由它在合成时分词）。 */
    if (req->prompt_file && req->prompt_file[0]) {
        if (!req->ref_text || !req->ref_text[0]) {
            fprintf(stderr, "[qtts_pipeline] 固化 prompt 模式必须提供 ref_text\n");
            return QTTS_E_INVALID_ARG;
        }
        qtts_prompt_t prompt;
        qtts_status_t ps = qtts_prompt_load(req->prompt_file, &prompt);
        if (ps != QTTS_OK) {
            fprintf(stderr, "[qtts_pipeline] 加载 prompt 失败 (%s): %s\n",
                    req->prompt_file, qtts_prompt_last_error());
            pipeline_set_error("load prompt %s: %s", req->prompt_file,
                               qtts_prompt_last_error());
            return ps;
        }
        int* ref_ids = (int*)malloc(768 * sizeof(int));
        if (!ref_ids) { qtts_prompt_free(&prompt); return QTTS_E_OOM; }
        extern int qtts_bpe_encode(const char* utf8, int* out, int cap);
        int n_ref_ids = qtts_bpe_encode(req->ref_text, ref_ids, 768);
        if (n_ref_ids <= 0) {
            free(ref_ids); qtts_prompt_free(&prompt);
            return QTTS_E_INVALID_ARG;
        }
        qtts_status_t gs = generate_base(model, voc, gpu, req, prompt.xvec,
                                         prompt.codes, prompt.n_ref_frames,
                                         ref_ids, n_ref_ids, out);
        free(ref_ids);
        qtts_prompt_free(&prompt);
        return gs;
    }

    /* 没有参考音频时退化为 Base 纯文本合成（与上游 x_vector 缺失行为一致） */
    if (!req->ref_audio_path || !req->ref_audio_path[0]) {
        return generate_base(model, voc, gpu, req, NULL, NULL, 0, NULL, 0, out);
    }

    const qtts_model_cfg_t* cfg = qtts_model_config(model);
    const int dim = cfg->speaker_enc_dim > 0 ? cfg->speaker_enc_dim : 2048;
    if (dim > 4096) return QTTS_E_MODEL;

    float xvec[4096];
    memset(xvec, 0, sizeof(float) * (size_t)dim);
    qtts_status_t     st = extract_speaker_embed(model, gpu, req->ref_audio_path, xvec, dim);
    if (st != QTTS_OK) return st;

    /* ICL 模式：额外编码参考音频为 ref_code，并分词 ref_text。
     * 上游 ICL 同时保留 x-vector，因此 xvec 仍作为 speaker_embed 传入。 */
    int* ref_codes = NULL;
    int n_ref_frames = 0;
    int* ref_ids = NULL;
    int n_ref_ids = 0;
    if (req->icl_mode) {
        if (!req->ref_text || !req->ref_text[0]) {
            fprintf(stderr, "[qtts_pipeline] ICL 模式必须提供 ref_text\n");
            return QTTS_E_INVALID_ARG;
        }
        st = encode_ref_codes(model, gpu, req->ref_audio_path,
                              &ref_codes, &n_ref_frames);
        if (st != QTTS_OK) return st;

        ref_ids = (int*)malloc(768 * sizeof(int));
        if (!ref_ids) { free(ref_codes); return QTTS_E_OOM; }
        n_ref_ids = qtts_bpe_encode(req->ref_text, ref_ids, 768);
        if (n_ref_ids <= 0) {
            free(ref_ids); free(ref_codes);
            return QTTS_E_INVALID_ARG;
        }
    }

    qtts_status_t gs = generate_base(model, voc, gpu, req, xvec,
                                     ref_codes, n_ref_frames, ref_ids, n_ref_ids, out);
    free(ref_ids);
    free(ref_codes);
    return gs;
}

qtts_status_t qtts_generate_custom_voice(qtts_model_t* model, qtts_vocoder_t* voc,
                                         qtts_gpu_t* gpu,
                                         const qtts_generate_request_t* req,
                                         qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (!req->speaker || !*req->speaker) return QTTS_E_INVALID_ARG;
    return generate_base(model, voc, gpu, req, NULL, NULL, 0, NULL, 0, out);
}

qtts_status_t qtts_generate_voice_design(qtts_model_t* model, qtts_vocoder_t* voc,
                                         qtts_gpu_t* gpu,
                                         const qtts_generate_request_t* req,
                                         qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (!req->instruct || !*req->instruct) return QTTS_E_INVALID_ARG;
    return generate_base(model, voc, gpu, req, NULL, NULL, 0, NULL, 0, out);
}

void qtts_audio_free(qtts_audio_t* audio)
{
    if (!audio) return;
    free(audio->samples);
    memset(audio, 0, sizeof(*audio));
}

/* ------------------------------------------------------------- WAV writer */
static void write_u32_le(FILE* f, uint32_t v)
{
    unsigned char b[4] = {
        (unsigned char)(v & 0xff), (unsigned char)((v >> 8) & 0xff),
        (unsigned char)((v >> 16) & 0xff), (unsigned char)((v >> 24) & 0xff)
    };
    fwrite(b, 1, 4, f);
}
static void write_u16_le(FILE* f, uint16_t v)
{
    unsigned char b[2] = { (unsigned char)(v & 0xff), (unsigned char)((v >> 8) & 0xff) };
    fwrite(b, 1, 2, f);
}

qtts_status_t qtts_write_wav(const char* path, const qtts_audio_t* audio)
{
    if (!path || !audio || !audio->samples || audio->count == 0) return QTTS_E_INVALID_ARG;
    ensure_parent_dir(path);
    FILE* f = qtts_path_fopen(path, "wb");
    if (!f) {
        pipeline_set_error("%s", qtts_path_last_error());
        return QTTS_E_IO;
    }

    uint32_t data_bytes = (uint32_t)(audio->count * 2u);
    fwrite("RIFF", 1, 4, f);
    write_u32_le(f, 36u + data_bytes);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    write_u32_le(f, 16);            /* PCM chunk size */
    write_u16_le(f, 1);             /* PCM */
    write_u16_le(f, 1);             /* mono */
    write_u32_le(f, (uint32_t)audio->sample_rate);
    write_u32_le(f, (uint32_t)audio->sample_rate * 2u);
    write_u16_le(f, 2);             /* block align */
    write_u16_le(f, 16);            /* bits per sample */
    fwrite("data", 1, 4, f);
    write_u32_le(f, data_bytes);

    for (size_t i = 0; i < audio->count; ++i) {
        float v = audio->samples[i];
        /* NaN/Inf 会让 (int16_t) 转换进入未定义行为，落盘成爆音。
         * 声码器偶发数值发散时宁可静音，也不要输出整段噪声。 */
        if (!isfinite(v)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        int16_t s = (int16_t)(v * 32767.0f);
        write_u16_le(f, (uint16_t)s);
    }
    int failed = ferror(f);
    if (fclose(f) != 0) failed = 1;
    if (failed) {
        pipeline_set_error("cannot finish writing %s", path);
        return QTTS_E_IO;
    }
    return QTTS_OK;
}
