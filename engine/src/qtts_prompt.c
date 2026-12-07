/* ICL prompt 二进制读写（纯 host C，见 qtts_prompt.h）。 */
#include "qtts_prompt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define QTTS_PROMPT_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define QTTS_PROMPT_MKDIR(p) mkdir((p), 0777)
#endif

static char g_prompt_error[512] = "";

static void set_prompt_error(const char* msg)
{
    snprintf(g_prompt_error, sizeof(g_prompt_error), "%s", msg ? msg : "");
}

const char* qtts_prompt_last_error(void)
{
    return g_prompt_error;
}

/* 显式小端读写，避免依赖主机字节序（格式与平台无关）。 */
static void put_u32(unsigned char* p, uint32_t v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
    p[2] = (unsigned char)((v >> 16) & 0xff);
    p[3] = (unsigned char)((v >> 24) & 0xff);
}

static uint32_t get_u32(const unsigned char* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void put_f32(unsigned char* p, float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    put_u32(p, bits);
}

static float get_f32(const unsigned char* p)
{
    uint32_t bits = get_u32(p);
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static void ensure_parent_dir(const char* path)
{
    char buf[1024];
    size_t n = strlen(path);
    if (n == 0 || n >= sizeof(buf)) return;
    memcpy(buf, path, n + 1);
    size_t cut = 0;
    for (size_t i = 0; i < n; ++i) {
        if (buf[i] == '/' || buf[i] == '\\') cut = i;
    }
    if (cut == 0) return;
    for (size_t i = 1; i <= cut; ++i) {
        char c = buf[i];
        if (c != '/' && c != '\\' && c != '\0') continue;
        buf[i] = '\0';
        QTTS_PROMPT_MKDIR(buf);
        buf[i] = c;
    }
}

qtts_status_t qtts_prompt_save(const char* path,
                               const int* codes, int n_frames, int n_groups,
                               const float* xvec, int xvec_dim)
{
    set_prompt_error("");
    if (!path || !*path || !codes || n_frames <= 0 || n_groups <= 0 ||
        !xvec || xvec_dim <= 0) {
        set_prompt_error("prompt save: invalid argument");
        return QTTS_E_INVALID_ARG;
    }

    const size_t n_codes = (size_t)n_frames * (size_t)n_groups;
    const size_t total = 24 + n_codes * 4 + (size_t)xvec_dim * 4;
    unsigned char* buf = (unsigned char*)malloc(total);
    if (!buf) { set_prompt_error("prompt save: out of memory"); return QTTS_E_OOM; }

    memcpy(buf, QTTS_PROMPT_MAGIC, 8);
    put_u32(buf + 8, QTTS_PROMPT_VERSION);
    put_u32(buf + 12, (uint32_t)n_frames);
    put_u32(buf + 16, (uint32_t)n_groups);
    put_u32(buf + 20, (uint32_t)xvec_dim);
    for (size_t i = 0; i < n_codes; ++i) put_u32(buf + 24 + i * 4, (uint32_t)codes[i]);
    unsigned char* xb = buf + 24 + n_codes * 4;
    for (int i = 0; i < xvec_dim; ++i) put_f32(xb + (size_t)i * 4, xvec[i]);

    ensure_parent_dir(path);
    FILE* f = fopen(path, "wb");
    if (!f) {
        free(buf);
        snprintf(g_prompt_error, sizeof(g_prompt_error), "prompt save: cannot write %s", path);
        return QTTS_E_IO;
    }
    size_t written = fwrite(buf, 1, total, f);
    fclose(f);
    free(buf);
    if (written != total) { set_prompt_error("prompt save: short write"); return QTTS_E_IO; }
    return QTTS_OK;
}

qtts_status_t qtts_prompt_load(const char* path, qtts_prompt_t* out)
{
    set_prompt_error("");
    if (!path || !*path || !out) {
        set_prompt_error("prompt load: invalid argument");
        return QTTS_E_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));

    FILE* f = fopen(path, "rb");
    if (!f) {
        snprintf(g_prompt_error, sizeof(g_prompt_error), "prompt load: cannot read %s", path);
        return QTTS_E_IO;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); set_prompt_error("prompt load: seek failed"); return QTTS_E_IO; }
    long size = ftell(f);
    if (size < 24) { fclose(f); set_prompt_error("prompt load: file too small"); return QTTS_E_PARSE; }
    rewind(f);
    unsigned char* buf = (unsigned char*)malloc((size_t)size);
    if (!buf) { fclose(f); set_prompt_error("prompt load: out of memory"); return QTTS_E_OOM; }
    if (fread(buf, 1, (size_t)size, f) != (size_t)size) {
        free(buf); fclose(f); set_prompt_error("prompt load: short read"); return QTTS_E_IO;
    }
    fclose(f);

    if (memcmp(buf, QTTS_PROMPT_MAGIC, 8) != 0) {
        free(buf); set_prompt_error("prompt load: bad magic (not a .qprompt file)"); return QTTS_E_PARSE;
    }
    uint32_t version = get_u32(buf + 8);
    if (version != QTTS_PROMPT_VERSION) {
        free(buf); set_prompt_error("prompt load: unsupported version"); return QTTS_E_PARSE;
    }
    int n_frames = (int)get_u32(buf + 12);
    int n_groups = (int)get_u32(buf + 16);
    int xvec_dim = (int)get_u32(buf + 20);
    if (n_frames <= 0 || n_frames > 65536 || n_groups != 16 || xvec_dim <= 0 || xvec_dim > 4096) {
        free(buf); set_prompt_error("prompt load: bad dimensions"); return QTTS_E_PARSE;
    }
    size_t n_codes = (size_t)n_frames * (size_t)n_groups;
    size_t expected = 24 + n_codes * 4 + (size_t)xvec_dim * 4;
    if ((size_t)size != expected) {
        free(buf); set_prompt_error("prompt load: size mismatch (truncated or corrupted)"); return QTTS_E_PARSE;
    }

    int* codes = (int*)malloc(n_codes * sizeof(int));
    float* xvec = (float*)malloc((size_t)xvec_dim * sizeof(float));
    if (!codes || !xvec) {
        free(codes); free(xvec); free(buf);
        set_prompt_error("prompt load: out of memory");
        return QTTS_E_OOM;
    }
    for (size_t i = 0; i < n_codes; ++i) codes[i] = (int)get_u32(buf + 24 + i * 4);
    const unsigned char* xb = buf + 24 + n_codes * 4;
    for (int i = 0; i < xvec_dim; ++i) xvec[i] = get_f32(xb + (size_t)i * 4);
    free(buf);

    out->n_ref_frames = n_frames;
    out->n_code_groups = n_groups;
    out->xvec_dim = xvec_dim;
    out->codes = codes;
    out->xvec = xvec;
    return QTTS_OK;
}

void qtts_prompt_free(qtts_prompt_t* p)
{
    if (!p) return;
    free(p->codes);
    free(p->xvec);
    memset(p, 0, sizeof(*p));
}
