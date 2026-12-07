/* Minimal safetensors reader for Qwen3-TTS weights.
 * Cross-platform: POSIX mmap() / Win32 CreateFileMapping().
 * Only reads the JSON header and maps the data block; no full-file copy.
 */
#include "qtts.h"
#include "qtts_path.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#define QTTS_ST_MAX_HEADER (16u * 1024u * 1024u)

typedef struct {
    const char* at;
    const char* end;
} cursor_t;

static void skip_ws(cursor_t* c)
{
    while (c->at < c->end && (*c->at == ' ' || *c->at == '\n' ||
                             *c->at == '\r' || *c->at == '\t')) {
        c->at++;
    }
}

static int take(cursor_t* c, char expected)
{
    skip_ws(c);
    if (c->at >= c->end || *c->at != expected) return 0;
    c->at++;
    return 1;
}

static int hex_digit(char ch)
{
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

/* Returns a heap-allocated UTF-8 string. */
static char* parse_string(cursor_t* c)
{
    skip_ws(c);
    if (c->at >= c->end || *c->at != '"') return NULL;
    c->at++;
    size_t cap = (size_t)(c->end - c->at) + 1;
    char* out = (char*)malloc(cap);
    if (!out) return NULL;
    size_t len = 0;
    while (c->at < c->end && *c->at != '"') {
        unsigned char ch = (unsigned char)*c->at++;
        if (ch == '\\') {
            if (c->at >= c->end) { free(out); return NULL; }
            ch = (unsigned char)*c->at++;
            switch (ch) {
                case '"': out[len++] = '"'; break;
                case '\\': out[len++] = '\\'; break;
                case '/': out[len++] = '/'; break;
                case 'b': out[len++] = '\b'; break;
                case 'f': out[len++] = '\f'; break;
                case 'n': out[len++] = '\n'; break;
                case 'r': out[len++] = '\r'; break;
                case 't': out[len++] = '\t'; break;
                case 'u': {
                    if (c->end - c->at < 4) { free(out); return NULL; }
                    int cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        int d = hex_digit(c->at[i]);
                        if (d < 0) { free(out); return NULL; }
                        cp = cp * 16 + d;
                    }
                    c->at += 4;
                    if (cp < 0x80) {
                        out[len++] = (char)cp;
                    } else if (cp < 0x800) {
                        out[len++] = (char)(0xc0 | (cp >> 6));
                        out[len++] = (char)(0x80 | (cp & 0x3f));
                    } else {
                        out[len++] = (char)(0xe0 | (cp >> 12));
                        out[len++] = (char)(0x80 | ((cp >> 6) & 0x3f));
                        out[len++] = (char)(0x80 | (cp & 0x3f));
                    }
                    break;
                }
                default: free(out); return NULL;
            }
        } else {
            out[len++] = (char)ch;
        }
    }
    if (c->at >= c->end) { free(out); return NULL; }
    c->at++;
    out[len] = '\0';
    char* shrunk = (char*)realloc(out, len + 1);
    return shrunk ? shrunk : out;
}

static int parse_uint(cursor_t* c, uint64_t* out)
{
    skip_ws(c);
    if (c->at >= c->end || *c->at < '0' || *c->at > '9') return 0;
    uint64_t value = 0;
    while (c->at < c->end && *c->at >= '0' && *c->at <= '9') {
        value = value * 10u + (uint64_t)(*c->at - '0');
        c->at++;
    }
    *out = value;
    return 1;
}

static void skip_value(cursor_t* c)
{
    skip_ws(c);
    if (c->at >= c->end) return;
    if (*c->at == '"') {
        char* s = parse_string(c);
        free(s);
        return;
    }
    if (*c->at == '{' || *c->at == '[') {
        char open = *c->at, close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (c->at < c->end) {
            if (*c->at == open) depth++;
            else if (*c->at == close) { depth--; if (depth == 0) { c->at++; break; } }
            else if (*c->at == '"') { char* s = parse_string(c); free(s); continue; }
            c->at++;
        }
        return;
    }
    while (c->at < c->end && *c->at != ',' && *c->at != '}' && *c->at != ']') c->at++;
}

static qtts_dtype_t dtype_from_name(const char* s)
{
    if (!strcmp(s, "F32") || !strcmp(s, "float32")) return QTTS_DTYPE_F32;
    if (!strcmp(s, "BF16") || !strcmp(s, "bfloat16")) return QTTS_DTYPE_BF16;
    if (!strcmp(s, "F16") || !strcmp(s, "float16")) return QTTS_DTYPE_F16;
    if (!strcmp(s, "I64") || !strcmp(s, "int64")) return QTTS_DTYPE_I64;
    return QTTS_DTYPE_F32;
}

static size_t dtype_size(qtts_dtype_t dtype)
{
    switch (dtype) {
        case QTTS_DTYPE_F32: return 4;
        case QTTS_DTYPE_BF16: return 2;
        case QTTS_DTYPE_F16: return 2;
        case QTTS_DTYPE_I64: return 8;
        default: return 4;
    }
}

/* 顶层 "__metadata__":{...} 不是张量，必须跳过。
 * HF / torch 导出的 safetensors 常带此项（Base 模型没有，CustomVoice 有），
 * 早期实现把它当张量解析，因缺 dtype/shape/data_offsets 直接返回 EPARSE。 */
static int try_skip_metadata(cursor_t* c)
{
    const char* save = c->at;
    char* key = parse_string(c);
    if (!key) { c->at = save; return 0; }
    int is_meta = (strcmp(key, "__metadata__") == 0);
    free(key);
    if (!is_meta) { c->at = save; return 0; }
    if (!take(c, ':')) { c->at = save; return 0; }
    skip_value(c);
    return 1;
}

/* Parse one tensor entry: "name":{"dtype":"BF16","shape":[...],"data_offsets":[a,b]} */
static int parse_tensor(cursor_t* c, qtts_tensor_meta_t* meta)
{
    char* name = parse_string(c);
    if (!name) return 0;
    snprintf(meta->name, sizeof(meta->name), "%s", name);
    free(name);

    if (!take(c, ':')) return 0;
    if (!take(c, '{')) return 0;

    int have_dtype = 0, have_shape = 0, have_offsets = 0;
    uint64_t begin = 0, end = 0;

    for (;;) {
        char* key = parse_string(c);
        if (!key) return 0;
        if (!take(c, ':')) { free(key); return 0; }

        if (!strcmp(key, "dtype")) {
            char* value = parse_string(c);
            if (!value) { free(key); return 0; }
            meta->dtype = dtype_from_name(value);
            free(value);
            have_dtype = 1;
        } else if (!strcmp(key, "shape")) {
            if (!take(c, '[')) { free(key); return 0; }
            int n = 0;
            while (n < 4) {
                uint64_t v = 0;
                skip_ws(c);
                if (c->at < c->end && *c->at == ']') break;
                if (!parse_uint(c, &v)) { free(key); return 0; }
                meta->shape[n++] = (int64_t)v;
                skip_ws(c);
                if (c->at < c->end && *c->at == ',') c->at++;
            }
            if (!take(c, ']')) { free(key); return 0; }
            meta->ndim = n;
            have_shape = 1;
        } else if (!strcmp(key, "data_offsets")) {
            if (!take(c, '[')) { free(key); return 0; }
            if (!parse_uint(c, &begin)) { free(key); return 0; }
            skip_ws(c);
            if (c->at < c->end && *c->at == ',') c->at++;
            if (!parse_uint(c, &end)) { free(key); return 0; }
            if (!take(c, ']')) { free(key); return 0; }
            have_offsets = 1;
        } else {
            skip_value(c);
        }
        free(key);

        skip_ws(c);
        if (c->at < c->end && *c->at == ',') { c->at++; continue; }
        break;
    }
    if (!take(c, '}')) return 0;
    if (!have_dtype || !have_shape || !have_offsets) return 0;
    meta->offset = (size_t)begin;
    meta->nbytes = (size_t)(end - begin);
    (void)dtype_size;
    return 1;
}

qtts_status_t qtts_safetensors_open(qtts_safetensors_t* out, const char* path)
{
    memset(out, 0, sizeof(*out));
    FILE* f = qtts_path_fopen(path, "rb");
    if (!f) return QTTS_E_IO;

    uint64_t header_len = 0;
    if (fread(&header_len, sizeof(header_len), 1, f) != 1) { fclose(f); return QTTS_E_IO; }
    if (header_len == 0 || header_len > QTTS_ST_MAX_HEADER) { fclose(f); return QTTS_E_PARSE; }

    char* header = (char*)malloc((size_t)header_len + 1);
    if (!header) { fclose(f); return QTTS_E_OOM; }
    if (fread(header, 1, (size_t)header_len, f) != header_len) {
        free(header); fclose(f); return QTTS_E_IO;
    }
    header[header_len] = '\0';
    fclose(f);

    cursor_t c = { header, header + header_len };
    if (!take(&c, '{')) { free(header); return QTTS_E_PARSE; }

    size_t cap = 512, count = 0;
    qtts_tensor_meta_t* items = (qtts_tensor_meta_t*)malloc(cap * sizeof(*items));
    if (!items) { free(header); return QTTS_E_OOM; }

    for (;;) {
        skip_ws(&c);
        if (c.at < c.end && *c.at == '}') { c.at++; break; }
        if (count == cap) {
            cap *= 2;
            qtts_tensor_meta_t* grown = (qtts_tensor_meta_t*)realloc(items, cap * sizeof(*items));
            if (!grown) { free(items); free(header); return QTTS_E_OOM; }
            items = grown;
        }
        memset(&items[count], 0, sizeof(items[count]));
        if (try_skip_metadata(&c)) {
            skip_ws(&c);
            if (c.at < c.end && *c.at == ',') { c.at++; continue; }
            if (c.at < c.end && *c.at == '}') { c.at++; break; }
            free(items); free(header); return QTTS_E_PARSE;
        }
        if (!parse_tensor(&c, &items[count])) {
            free(items); free(header); return QTTS_E_PARSE;
        }
        count++;
        skip_ws(&c);
        if (c.at < c.end && *c.at == ',') { c.at++; continue; }
        if (c.at < c.end && *c.at == '}') { c.at++; break; }
        free(items); free(header); return QTTS_E_PARSE;
    }
    free(header);

    out->items = items;
    out->count = count;
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t end = items[i].offset + items[i].nbytes;
        if (end > total) total = end;
    }
    out->data_size = total;

#if defined(_WIN32)
    /* 模型目录也可能落在中文路径下，必须走 CreateFileW（CreateFileA 是 ANSI，
     * 和 fopen 一样会把 UTF-8 路径按 GBK 误解，甚至吞掉分隔符）。 */
    HANDLE fh = INVALID_HANDLE_VALUE;
    {
        int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
        if (n > 0) {
            wchar_t* wp = (wchar_t*)malloc((size_t)n * sizeof(wchar_t));
            if (wp && MultiByteToWideChar(CP_UTF8, 0, path, -1, wp, n) > 0) {
                fh = CreateFileW(wp, GENERIC_READ, FILE_SHARE_READ, NULL,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            }
            free(wp);
        }
    }
    if (fh == INVALID_HANDLE_VALUE) { free(items); memset(out, 0, sizeof(*out)); return QTTS_E_IO; }
    HANDLE map = CreateFileMappingW(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!map) { CloseHandle(fh); free(items); memset(out, 0, sizeof(*out)); return QTTS_E_IO; }
    unsigned char* base = (unsigned char*)MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(map);
    CloseHandle(fh);
    if (!base) { free(items); memset(out, 0, sizeof(*out)); return QTTS_E_IO; }
    out->map_base = base;
    out->map_len = 0; /* MapViewOfFile maps the whole file; size is not required to unmap. */
    out->data = base + 8 + (size_t)header_len;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { free(items); memset(out, 0, sizeof(*out)); return QTTS_E_IO; }
    size_t map_len = 8 + (size_t)header_len + total;
    void* map = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { free(items); memset(out, 0, sizeof(*out)); return QTTS_E_IO; }
    out->map_base = (unsigned char*)map;
    out->map_len = map_len;
    out->data = (unsigned char*)map + 8 + (size_t)header_len;
#endif

    return QTTS_OK;
}

void qtts_safetensors_close(qtts_safetensors_t* st)
{
    if (!st) return;
    if (st->map_base) {
#if defined(_WIN32)
        UnmapViewOfFile(st->map_base);
#else
        munmap(st->map_base, st->map_len);
#endif
    }
    free(st->items);
    memset(st, 0, sizeof(*st));
}

const qtts_tensor_meta_t* qtts_safetensors_find(const qtts_safetensors_t* st, const char* name)
{
    if (!st || !name) return NULL;
    for (size_t i = 0; i < st->count; ++i) {
        if (!strcmp(st->items[i].name, name)) return &st->items[i];
    }
    return NULL;
}
