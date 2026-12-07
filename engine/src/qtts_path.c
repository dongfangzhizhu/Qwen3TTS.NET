/* UTF-8 路径的文件 / 目录操作，见 qtts_path.h。 */
#include "qtts_path.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

static char g_path_error[768] = "";

const char* qtts_path_last_error(void)
{
    return g_path_error;
}

void qtts_path_clear_error(void)
{
    g_path_error[0] = '\0';
}

void qtts_path_set_error(const char* msg)
{
    snprintf(g_path_error, sizeof(g_path_error), "%s", msg ? msg : "");
}

#ifdef _WIN32

/* UTF-8 -> UTF-16LE。失败返回 NULL（此时 errno 由调用方设置）。 */
static wchar_t* utf8_to_wide(const char* s)
{
    if (!s) return NULL;
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t* w = (wchar_t*)malloc((size_t)n * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n) <= 0) { free(w); return NULL; }
    return w;
}

static void set_open_error(const char* path, int err, DWORD win_err)
{
    if (win_err != 0 && err != 0)
        snprintf(g_path_error, sizeof(g_path_error),
                 "cannot open %s (errno=%d, Win32 error %lu)", path, err,
                 (unsigned long)win_err);
    else if (win_err != 0)
        snprintf(g_path_error, sizeof(g_path_error),
                 "cannot open %s (Win32 error %lu)", path, (unsigned long)win_err);
    else
        snprintf(g_path_error, sizeof(g_path_error),
                 "cannot open %s (errno=%d)", path, err);
}

FILE* qtts_path_fopen(const char* path, const char* mode)
{
    qtts_path_clear_error();
    if (!path || !*path || !mode) {
        errno = EINVAL;
        qtts_path_set_error("cannot open: empty path or mode");
        return NULL;
    }

    wchar_t* wp = utf8_to_wide(path);
    if (!wp) {
        errno = EINVAL;
        snprintf(g_path_error, sizeof(g_path_error),
                 "cannot open %s (path is not valid UTF-8)", path);
        return NULL;
    }
    wchar_t* wm = utf8_to_wide(mode);
    if (!wm) {
        free(wp);
        errno = EINVAL;
        snprintf(g_path_error, sizeof(g_path_error),
                 "cannot open %s (bad mode string)", path);
        return NULL;
    }

    errno = 0;
    SetLastError(0);
    FILE* f = _wfopen(wp, wm);
    int err = errno;
    DWORD win_err = f ? 0 : GetLastError();
    free(wp);
    free(wm);
    if (!f) set_open_error(path, err, win_err);
    return f;
}

int qtts_path_mkdir(const char* path)
{
    if (!path || !*path) { errno = EINVAL; return -1; }
    wchar_t* wp = utf8_to_wide(path);
    if (!wp) { errno = EINVAL; return -1; }
    int rc = _wmkdir(wp);
    free(wp);
    return rc;
}

#else  /* POSIX：文件系统原生就是 UTF-8，直接用即可 */

FILE* qtts_path_fopen(const char* path, const char* mode)
{
    qtts_path_clear_error();
    if (!path || !*path || !mode) {
        errno = EINVAL;
        qtts_path_set_error("cannot open: empty path or mode");
        return NULL;
    }
    errno = 0;
    FILE* f = fopen(path, mode);
    if (!f) {
        snprintf(g_path_error, sizeof(g_path_error), "cannot open %s (errno=%d: %s)",
                 path, errno, strerror(errno));
    }
    return f;
}

int qtts_path_mkdir(const char* path)
{
    if (!path || !*path) { errno = EINVAL; return -1; }
    return mkdir(path, 0777);
}

#endif /* _WIN32 */

void qtts_path_dirname(const char* path, char* out, size_t cap)
{
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!path) return;
    size_t cut = 0;
    for (size_t i = 0; path[i]; ++i) {
        if (path[i] == '/' || path[i] == '\\') cut = i + 1;
    }
    if (cut == 0 || cut >= cap) return;
    memcpy(out, path, cut);
    out[cut] = '\0';   /* 保留末尾分隔符，调用方拼子项更方便 */
}

void qtts_path_ensure_parent(const char* path)
{
    char buf[1024];
    size_t n = strlen(path ? path : "");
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
        qtts_path_mkdir(buf);   /* 已存在时失败是预期的，忽略 */
        buf[i] = c;
    }
}
