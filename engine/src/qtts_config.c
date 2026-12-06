/* config.json parser for Qwen3-TTS. Uses vendored cJSON. */
#include "qtts.h"
#include "cJSON.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int get_int(const cJSON* obj, const char* path, int fallback)
{
    const cJSON* node = cJSON_GetObjectItemCaseSensitive(obj, path);
    return (node && cJSON_IsNumber(node)) ? (int)node->valuedouble : fallback;
}

static float get_float(const cJSON* obj, const char* path, float fallback)
{
    const cJSON* node = cJSON_GetObjectItemCaseSensitive(obj, path);
    return (node && cJSON_IsNumber(node)) ? (float)node->valuedouble : fallback;
}

static void load_talker_cfg(const cJSON* obj, qtts_talker_cfg_t* cfg)
{
    cfg->hidden_size = get_int(obj, "hidden_size", 2048);
    cfg->intermediate_size = get_int(obj, "intermediate_size", 6144);
    cfg->num_attention_heads = get_int(obj, "num_attention_heads", 16);
    cfg->num_key_value_heads = get_int(obj, "num_key_value_heads", 8);
    cfg->head_dim = get_int(obj, "head_dim", 128);
    cfg->num_hidden_layers = get_int(obj, "num_hidden_layers", 28);
    cfg->vocab_size = get_int(obj, "vocab_size", 3072);
    cfg->max_position_embeddings = get_int(obj, "max_position_embeddings", 32768);
    cfg->rms_norm_eps = get_float(obj, "rms_norm_eps", 1e-6f);
    cfg->rope_theta = get_float(obj, "rope_theta", 1000000.0f);
    cfg->num_code_groups = get_int(obj, "num_code_groups", 16);

    const cJSON* scaling = cJSON_GetObjectItemCaseSensitive(obj, "rope_scaling");
    if (scaling && cJSON_IsObject(scaling)) {
        const cJSON* interleaved = cJSON_GetObjectItemCaseSensitive(scaling, "interleaved");
        cfg->rope_interleaved = (interleaved && cJSON_IsBool(interleaved) && cJSON_IsTrue(interleaved)) ? 1 : 0;
        const cJSON* sections = cJSON_GetObjectItemCaseSensitive(scaling, "mrope_section");
        if (sections && cJSON_IsArray(sections)) {
            int i = 0;
            const cJSON* item = NULL;
            cJSON_ArrayForEach(item, sections) {
                if (i < 3 && cJSON_IsNumber(item)) cfg->mrope_section[i++] = (int)item->valuedouble;
            }
        }
    }
}

qtts_status_t qtts_config_load(qtts_model_cfg_t* out, const char* config_json_path)
{
    if (!out || !config_json_path) return QTTS_E_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    FILE* f = fopen(config_json_path, "rb");
    if (!f) return QTTS_E_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return QTTS_E_IO; }
    long size = ftell(f);
    if (size <= 0) { fclose(f); return QTTS_E_IO; }
    rewind(f);
    char* text = (char*)malloc((size_t)size + 1);
    if (!text) { fclose(f); return QTTS_E_OOM; }
    if (fread(text, 1, (size_t)size, f) != (size_t)size) {
        free(text); fclose(f); return QTTS_E_IO;
    }
    text[size] = '\0';
    fclose(f);

    cJSON* root = cJSON_Parse(text);
    free(text);
    if (!root) return QTTS_E_PARSE;

    const cJSON* talker = cJSON_GetObjectItemCaseSensitive(root, "talker_config");
    if (!talker || !cJSON_IsObject(talker)) { cJSON_Delete(root); return QTTS_E_PARSE; }
    load_talker_cfg(talker, &out->talker);

    const cJSON* pred = cJSON_GetObjectItemCaseSensitive(talker, "code_predictor_config");
    if (pred && cJSON_IsObject(pred)) {
        load_talker_cfg(pred, &out->predictor);
    } else {
        out->predictor = out->talker;
        out->predictor.hidden_size = 1024;
        out->predictor.intermediate_size = 3072;
        out->predictor.num_hidden_layers = 5;
        out->predictor.vocab_size = 2048;
        out->predictor.max_position_embeddings = 65536;
    }

    out->codec_eos_token_id = get_int(talker, "codec_eos_token_id", 2150);
    out->codec_pad_id = get_int(talker, "codec_pad_id", 2148);
    out->codec_bos_id = get_int(talker, "codec_bos_id", 2149);
    out->codec_nothink_id = get_int(talker, "codec_nothink_id", 2155);
    out->codec_think_bos_id = get_int(talker, "codec_think_bos_id", 2156);
    out->codec_think_eos_id = get_int(talker, "codec_think_eos_id", 2157);
    /* TTS 特殊 token 位于 config.json 顶层，不在 talker_config 内 */
    out->tts_bos_token_id = get_int(root, "tts_bos_token_id", 151672);
    out->tts_eos_token_id = get_int(root, "tts_eos_token_id", 151673);
    out->tts_pad_token_id = get_int(root, "tts_pad_token_id", 151671);
    /* chat template 边界 token 位于 config.json 顶层 */
    out->im_start_token_id = get_int(root, "im_start_token_id", 151644);
    out->im_end_token_id = get_int(root, "im_end_token_id", 151645);
    out->assistant_token_id = get_int(root, "assistant_token_id", 77091);
    out->text_vocab_size = get_int(talker, "text_vocab_size", 151936);
    out->text_hidden_size = get_int(talker, "text_hidden_size", 2048);
    out->codec_frame_rate = get_int(talker, "position_id_per_seconds", 13);
    out->output_sample_rate = 24000;

    const cJSON* spk = cJSON_GetObjectItemCaseSensitive(root, "speaker_encoder_config");
    if (spk && cJSON_IsObject(spk)) {
        out->speaker_enc_dim = get_int(spk, "enc_dim", 2048);
        out->speaker_sample_rate = get_int(spk, "sample_rate", 24000);
    } else {
        out->speaker_enc_dim = 2048;
        out->speaker_sample_rate = 24000;
    }

    cJSON_Delete(root);
    return QTTS_OK;
}

const char* qtts_status_name(qtts_status_t status)
{
    switch (status) {
        case QTTS_OK: return "OK";
        case QTTS_E_INVALID_ARG: return "EINVAL";
        case QTTS_E_IO: return "EIO";
        case QTTS_E_PARSE: return "EPARSE";
        case QTTS_E_CUDA: return "ECUDA";
        case QTTS_E_MODEL: return "EMODEL";
        case QTTS_E_UNSUPPORTED: return "EUNSUPPORTED";
        case QTTS_E_OOM: return "EOOM";
        default: return "EUNKNOWN";
    }
}
