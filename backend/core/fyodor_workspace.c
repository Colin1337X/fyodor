#include "fyodor_workspace.h"
#include <stdlib.h>
#include <string.h>

/* Keep the desktop data location stable across UI changes. */
#ifdef _WIN32
#include <windows.h>
#include <wchar.h>

static char *utf8_path(const wchar_t *path)
{
    int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, path, -1, NULL, 0, NULL, NULL);
    if (size <= 0) return NULL;
    char *bytes = malloc((size_t)size);
    if (bytes && !WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, path, -1, bytes, size, NULL, NULL)) {
        free(bytes);
        return NULL;
    }
    return bytes;
}

char *fyodor_workspace_path(void)
{
    const wchar_t *override = _wgetenv(L"FYODOR_STORE_PATH");
    if (override && *override) return utf8_path(override);
    const wchar_t *base = _wgetenv(L"APPDATA");
    if (!base || !*base) return NULL;
    const wchar_t folder[] = L"\\ai.fyodor.desktop", file[] = L"\\workspace.db";
    size_t len = wcslen(base);
    wchar_t *path = malloc(len * sizeof(*path) + sizeof(folder) + sizeof(file));
    if (!path) return NULL;
    memcpy(path, base, len * sizeof(*path));
    memcpy(path + len, folder, sizeof(folder));
    char *result = NULL;
    if (CreateDirectoryW(path, NULL) || GetLastError() == ERROR_ALREADY_EXISTS) {
        memcpy(path + wcslen(path), file, sizeof(file));
        result = utf8_path(path);
    }
    free(path);
    return result;
}
#else
#include <errno.h>
#include <sys/stat.h>

char *fyodor_workspace_path(void)
{
    const char *override = getenv("FYODOR_STORE_PATH");
    if (override && *override) return strdup(override);
    const char *base = getenv("HOME");
#ifdef __APPLE__
    const char *suffix = "/Library/Application Support/ai.fyodor.desktop/workspace.db";
#else
    const char *suffix = "/.local/share/ai.fyodor.desktop/workspace.db";
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && *xdg == '/') {
        base = xdg;
        suffix = "/ai.fyodor.desktop/workspace.db";
    }
#endif
    if (!base || *base != '/') return NULL;
    char *path = malloc(strlen(base) + strlen(suffix) + 1);
    if (!path) return NULL;
    strcpy(path, base);
    strcat(path, suffix);
    for (char *p = path + 1; *p; ++p) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(path, 0700) && errno != EEXIST) {
            free(path);
            return NULL;
        }
        *p = '/';
    }
    return path;
}
#endif
