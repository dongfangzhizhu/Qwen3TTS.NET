/* Qwen2-style BPE tokenizer for Qwen3-TTS.
 * Reads vocab.json + merges.txt from the model directory and implements:
 *   - UTF-8 codepoint segmentation with Qwen byte-level fallback
 *   - BPE merges by rank until no pair can be merged
 *   - special tokens (<|im_start|>, <|im_end|>, etc.) handled by caller
 * No ICU dependency: CJK is handled as raw UTF-8 bytes through the byte map.
 */
#include "qtts.h"

#include "../src/cJSON.h"
#include "qtts_path.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QTTS_VOCAB_BUCKETS 65536

typedef struct qtts_map_node {
    char* key;
    int value;
    struct qtts_map_node* next;
} map_node;

typedef struct {
    map_node** buckets;
    size_t count;
} hash_map;

static void map_init(hash_map* m)
{
    m->buckets = (map_node**)calloc(QTTS_VOCAB_BUCKETS, sizeof(map_node*));
    m->count = 0;
}

static void map_free(hash_map* m)
{
    if (!m->buckets) return;
    for (size_t i = 0; i < QTTS_VOCAB_BUCKETS; ++i) {
        map_node* n = m->buckets[i];
        while (n) { map_node* next = n->next; free(n->key); free(n); n = next; }
    }
    free(m->buckets);
    m->buckets = NULL;
}

static uint32_t hash_str(const char* s)
{
    uint32_t h = 2166136261u;
    for (; *s; ++s) { h ^= (unsigned char)*s; h *= 16777619u; }
    return h;
}

static void map_set(hash_map* m, const char* key, int value)
{
    uint32_t idx = hash_str(key) & (QTTS_VOCAB_BUCKETS - 1);
    for (map_node* n = m->buckets[idx]; n; n = n->next) {
        if (!strcmp(n->key, key)) { n->value = value; return; }
    }
    map_node* n = (map_node*)malloc(sizeof(*n));
    if (!n) return;
    n->key = (char*)malloc(strlen(key) + 1);
    if (!n->key) { free(n); return; }
    strcpy(n->key, key);
    n->value = value;
    n->next = m->buckets[idx];
    m->buckets[idx] = n;
    m->count++;
}

static int map_get(const hash_map* m, const char* key, int fallback)
{
    if (!m->buckets) return fallback;
    uint32_t idx = hash_str(key) & (QTTS_VOCAB_BUCKETS - 1);
    for (const map_node* n = m->buckets[idx]; n; n = n->next) {
        if (!strcmp(n->key, key)) return n->value;
    }
    return fallback;
}

/* Qwen byte encoder: maps byte 0..255 to a printable Unicode codepoint, then
 * to UTF-8. The GPT-2 style mapping is reproduced here without ICU. */
/* GPT-2 bytes_to_unicode: keep 33..126, 161..172, 174..255 literal;
 * remap the remaining bytes to 256, 257, ... in ascending byte order. */
static int byte_to_codepoint(int b)
{
    static int map[256];
    static int initialized = 0;
    if (!initialized) {
        int n = 0;
        for (int i = 0; i < 256; ++i) {
            int keep = (i >= 33 && i <= 126) ||
                       (i >= 161 && i <= 172) ||
                       (i >= 174 && i <= 255);
            map[i] = keep ? i : 256 + n++;
        }
        initialized = 1;
    }
    return map[b];
}

static void byte_to_utf8(int b, char* out, size_t cap)
{
    int cp = byte_to_codepoint(b);
    if (cp < 0x80) {
        snprintf(out, cap, "%c", cp);
    } else if (cp < 0x800) {
        snprintf(out, cap, "%c%c", 0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
    } else {
        snprintf(out, cap, "%c%c%c", 0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    }
}

typedef struct {
    char* text;
    int id;
} piece_t;

/* Encode one byte of UTF-8 through the byte map, look up its vocab id. */
static int encode_byte(const hash_map* vocab, unsigned char byte, char** out_piece)
{
    char mapped[16];
    byte_to_utf8(byte, mapped, sizeof(mapped));
    *out_piece = (char*)malloc(strlen(mapped) + 1);
    strcpy(*out_piece, mapped);
    return map_get(vocab, mapped, -1);
}

int qtts_bpe_encode(const char* utf8, int* out, int cap)
{
    if (!utf8 || !out || cap <= 0) return 0;

    /* Locate the model directory through the engine-wide configured path.
     * qtts_tokenizer_set_dir() is called by qtts_model_load(); fall back to
     * a static path set by the native host. */
    extern const char* qtts_tokenizer_dir(void);
    const char* dir = qtts_tokenizer_dir();
    if (!dir) return 0;

    char path[1024];
    snprintf(path, sizeof(path), "%s/vocab.json", dir);
    FILE* f = qtts_path_fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long size = ftell(f);
    rewind(f);
    char* text = (char*)malloc((size_t)size + 1);
    if (!text) { fclose(f); return 0; }
    if (fread(text, 1, (size_t)size, f) != (size_t)size) { free(text); fclose(f); return 0; }
    text[size] = '\0';
    fclose(f);

    cJSON* root = cJSON_Parse(text);
    free(text);
    if (!root) return 0;

    hash_map vocab;
    map_init(&vocab);
    const cJSON* item = NULL;
    cJSON_ArrayForEach(item, root) {
        if (cJSON_IsNumber(item)) map_set(&vocab, item->string, (int)item->valuedouble);
    }
    cJSON_Delete(root);

    /* UTF-8 -> byte pieces */
    size_t len = strlen(utf8);
    piece_t* pieces = (piece_t*)calloc(len + 1, sizeof(piece_t));
    if (!pieces) { map_free(&vocab); return 0; }
    size_t np = 0;
    for (size_t i = 0; i < len && np < (size_t)cap; ++i) {
        char* piece = NULL;
        int id = encode_byte(&vocab, (unsigned char)utf8[i], &piece);
        if (piece) { pieces[np].text = piece; pieces[np].id = id; np++; }
    }

    /* BPE: load merges.txt, merge lowest-rank adjacent pair repeatedly. */
    snprintf(path, sizeof(path), "%s/merges.txt", dir);
    f = qtts_path_fopen(path, "r");
    if (f) {
        hash_map ranks;
        map_init(&ranks);
        char line[1024];
        int rank = 0;
        while (fgets(line, sizeof(line), f)) {
            if (line[0] == '#') continue;
            line[strcspn(line, "\r\n")] = '\0';
            if (!*line) continue;
            map_set(&ranks, line, rank++);
        }
        fclose(f);

        int changed = 1;
        while (changed) {
            changed = 0;
            int best_rank = 0x7fffffff;
            int best_pos = -1;
            for (size_t i = 0; i + 1 < np; ++i) {
                char pair[2048];
                snprintf(pair, sizeof(pair), "%s %s", pieces[i].text, pieces[i + 1].text);
                int r = map_get(&ranks, pair, 0x7fffffff);
                if (r < best_rank) { best_rank = r; best_pos = (int)i; }
            }
            if (best_pos >= 0 && best_rank != 0x7fffffff) {
                char merged[2048];
                snprintf(merged, sizeof(merged), "%s%s", pieces[best_pos].text, pieces[best_pos + 1].text);
                int id = map_get(&vocab, merged, -1);
                char* copy = (char*)malloc(strlen(merged) + 1);
                if (copy) {
                    strcpy(copy, merged);
                    free(pieces[best_pos].text);
                    pieces[best_pos].text = copy;
                    pieces[best_pos].id = id;
                    for (size_t j = (size_t)best_pos + 1; j + 1 < np; ++j) pieces[j] = pieces[j + 1];
                    np--;
                    changed = 1;
                }
            }
        }
        map_free(&ranks);
    }

    int n = 0;
    for (size_t i = 0; i < np && n < cap; ++i) out[n++] = pieces[i].id;
    for (size_t i = 0; i < np; ++i) free(pieces[i].text);
    free(pieces);
    map_free(&vocab);
    return n;
}
