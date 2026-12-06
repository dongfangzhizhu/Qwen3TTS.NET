/* End-to-end generation pipeline for Qwen3-TTS.
 *
 * Flow (Base / voice clone, matching qwen-tts + Faster-Qwen3-tts):
 *   1. Build token ids from the chat template:
 *        <|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n
 *   2. talker prefill over text embeddings + codec prompt embeddings
 *   3. autoregressive decode:
 *        - predictor generates 15 codebook tokens (CUDA-graphed in Faster)
 *        - talker consumes the 16-group codec and emits the next token
 *   4. speech_tokenizer decoder converts codec codes to 24 kHz PCM
 *
 * Text BPE uses the vendored tokenizer tables (vocab.json + merges.txt).
 */
#include "qtts.h"
#include "qtts_decode.h"
#include "qtts_vocoder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------- chat template */
/* Currently used by the decode stage; mark as potentially unused until the
 * autoregressive loop is wired in. */
#if defined(__GNUC__)
__attribute__((unused))
#endif
static int build_prompt_tokens(const char* text, int* out, int cap)
{
    /* The special token ids come from config.json. For the native engine we
     * encode the template boundary tokens as reserved ids from the tokenizer;
     * the full BPE is implemented in qtts_tokenizer.c. This helper emits the
     * template scaffolding and delegates the body to qtts_bpe_encode(). */
    extern int qtts_bpe_encode(const char* utf8, int* out, int cap);

    static const int IM_START = 151644;
    static const int IM_END = 151645;
    static const int ASSISTANT = 78482;  /* token id of "assistant" in Qwen vocab */

    int n = 0;
#define PUSH(tok) do { if (n < cap) out[n++] = (tok); } while (0)
    PUSH(IM_START);
    PUSH(ASSISTANT);
    PUSH(198);  /* \n */
    n += qtts_bpe_encode(text, out + n, cap - n);
    PUSH(IM_END);
    PUSH(198);
    PUSH(IM_START);
    PUSH(ASSISTANT);
    PUSH(198);
#undef PUSH
    return n;
}

/* ------------------------------------------------------------ generation */
static qtts_status_t generate_base(qtts_model_t* model, qtts_vocoder_t* voc,
                                   qtts_gpu_t* gpu,
                                   const qtts_generate_request_t* req,
                                   qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !req->text || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    int prompt[512];
    int n = build_prompt_tokens(req->text, prompt, 512);
    if (n <= 0) return QTTS_E_INVALID_ARG;

    qtts_decode_ctx_t* ctx = NULL;
    qtts_status_t st = qtts_decode_ctx_create(&ctx, model, gpu);
    if (st != QTTS_OK) return st;

    int first = 0;
    st = qtts_decode_prefill(ctx, prompt, n, qtts_model_text_embedding(model), &first);
    if (st != QTTS_OK) { qtts_decode_ctx_destroy(ctx); return st; }

    const qtts_model_cfg_t* cfg = qtts_model_config(model);
    int max_frames = req->max_new_tokens > 0 ? req->max_new_tokens : 200;
    if (max_frames > 4096) max_frames = 4096;
    int* codes = (int*)malloc((size_t)max_frames * cfg->talker.num_code_groups * sizeof(int));
    if (!codes) { qtts_decode_ctx_destroy(ctx); return QTTS_E_OOM; }

    int frames = 0;
    int token = first;
    for (int f = 0; f < max_frames; ++f) {
        int step[QTTS_MAX_CODE_GROUPS] = {0};
        st = qtts_decode_codes(ctx, step, cfg->talker.num_code_groups, &token);
        if (st != QTTS_OK) break;
        memcpy(codes + (size_t)f * cfg->talker.num_code_groups, step,
               (size_t)cfg->talker.num_code_groups * sizeof(int));
        ++frames;
        if (step[0] == cfg->codec_eos_token_id) break;
    }
    qtts_decode_ctx_destroy(ctx);
    if (st != QTTS_OK) { free(codes); return st; }
    if (frames <= 0) { free(codes); return QTTS_E_MODEL; }

    float* samples = NULL;
    size_t ns = 0;
    st = qtts_vocoder_decode(voc, codes, frames, &samples, &ns);
    free(codes);
    if (st != QTTS_OK) return st;
    out->samples = samples;
    out->count = ns;
    out->sample_rate = 24000;
    return QTTS_OK;
}

qtts_status_t qtts_generate_clone(qtts_model_t* model, qtts_vocoder_t* voc,
                                  qtts_gpu_t* gpu,
                                  const qtts_generate_request_t* req,
                                  qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    /* 无参考音频时退化为 Base 文本转语音；ICL 提示构造尚未接入。 */
    return generate_base(model, voc, gpu, req, out);
}

qtts_status_t qtts_generate_custom_voice(qtts_model_t* model, qtts_vocoder_t* voc,
                                         qtts_gpu_t* gpu,
                                         const qtts_generate_request_t* req,
                                         qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (!req->speaker || !*req->speaker) return QTTS_E_INVALID_ARG;
    return generate_base(model, voc, gpu, req, out);
}

qtts_status_t qtts_generate_voice_design(qtts_model_t* model, qtts_vocoder_t* voc,
                                         qtts_gpu_t* gpu,
                                         const qtts_generate_request_t* req,
                                         qtts_audio_t* out)
{
    if (!model || !voc || !gpu || !req || !out) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (!req->instruct || !*req->instruct) return QTTS_E_INVALID_ARG;
    return generate_base(model, voc, gpu, req, out);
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
    FILE* f = fopen(path, "wb");
    if (!f) return QTTS_E_IO;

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
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        int16_t s = (int16_t)(v * 32767.0f);
        write_u16_le(f, (uint16_t)s);
    }
    fclose(f);
    return QTTS_OK;
}
