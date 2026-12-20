/* Read-only Windows telemetry for decode_monitor.mjs. CUDA is dynamically
 * loaded for adapter identity only. The collector uses PDH in its own process
 * to keep the GPU sampling cadence independent of the benchmark and Node. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wctype.h>

static uint64_t ticks(FILETIME t) {
    return ((uint64_t)t.dwHighDateTime << 32) | t.dwLowDateTime;
}

static int cpu_snapshot(void) {
    FILETIME idle, kernel, user;
    if (!GetSystemTimes(&idle, &kernel, &user)) {
        printf("{\"error\":%lu}\n", GetLastError());
    } else {
        printf("{\"idle_ticks\":%llu,\"total_ticks\":%llu}\n",
               (unsigned long long)ticks(idle), (unsigned long long)(ticks(kernel) + ticks(user)));
    }
    return 0;
}

static double qpc(void) {
    LARGE_INTEGER count, frequency;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&frequency);
    return count.QuadPart / (double)frequency.QuadPart;
}

static void timestamp(void) {
    SYSTEMTIME t;
    GetSystemTime(&t);
    printf("\"%04u-%02u-%02uT%02u:%02u:%02u.%03u+00:00\"",
           t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
}

static void escaped(unsigned c) {
    if (c < 32 || c > 126 || c == '"' || c == '\\') printf("\\u%04x", c);
    else putchar(c);
}

static void string(const char *s) {
    putchar('"');
    while (*s) escaped((unsigned char)*s++);
    putchar('"');
}

static int identity(void) {
    HMODULE cuda = LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!cuda) {
        fprintf(stderr, "Loading nvcuda.dll failed (%lu)\n", GetLastError());
        return 1;
    }
    /* Only the small stable subset of the CUDA Driver API needed for LUIDs. */
    int (WINAPI *cuInit)(unsigned);
    int (WINAPI *cuDriverGetVersion)(int *);
    int (WINAPI *cuDeviceGetCount)(int *);
    int (WINAPI *cuDeviceGet)(int *, int);
    int (WINAPI *cuDeviceGetName)(char *, int, int);
    int (WINAPI *cuDeviceGetPCIBusId)(char *, int, int);
    int (WINAPI *cuDeviceGetLuid)(char *, unsigned *, int);
#define LOAD(name) do { \
    FARPROC address = GetProcAddress(cuda, #name); \
    if (!address) { fprintf(stderr, "CUDA export %s unavailable\n", #name); return 1; } \
    memcpy(&name, &address, sizeof(name)); \
} while (0)
#define CALL(name, ...) do { \
    int rc = name(__VA_ARGS__); \
    if (rc) { fprintf(stderr, "%s: CUDA status %d\n", #name, rc); return 1; } \
} while (0)
    LOAD(cuInit);
    LOAD(cuDriverGetVersion);
    LOAD(cuDeviceGetCount);
    LOAD(cuDeviceGet);
    LOAD(cuDeviceGetName);
    LOAD(cuDeviceGetPCIBusId);
    LOAD(cuDeviceGetLuid);
    int version, count;
    CALL(cuInit, 0);
    CALL(cuDriverGetVersion, &version);
    CALL(cuDeviceGetCount, &count);
    printf("{\"timestamp\":");
    timestamp();
    printf(",\"accepted_benchmark\":false,\"driver_version\":%d,\"devices\":[", version);
    for (int i = 0; i < count; i++) {
        int device;
        char name[256] = {0}, bus[64] = {0};
        unsigned mask;
        LUID luid;
        CALL(cuDeviceGet, &device, i);
        CALL(cuDeviceGetName, name, sizeof(name), device);
        CALL(cuDeviceGetPCIBusId, bus, sizeof(bus), device);
        CALL(cuDeviceGetLuid, (char *)&luid, &mask, device);
        if (i) putchar(',');
        printf("{\"ordinal\":%d,\"name\":", i);
        string(name);
        printf(",\"pci_bus_id\":");
        string(bus);
        printf(",\"luid_bytes_hex\":\"");
        for (size_t j = 0; j < sizeof(luid); j++) printf("%02x", ((unsigned char *)&luid)[j]);
        printf("\",\"device_node_mask\":%u,\"counter_luid\":\"luid_0x%08lx_0x%08lx\"}",
               mask, (DWORD)luid.HighPart, luid.LowPart);
    }
    puts("]}");
    FreeLibrary(cuda);
    return 0;
}

static void error_row(const char *message) {
    printf("{\"kind\":\"error\",\"message\":");
    string(message);
    puts("}");
}

static BOOL pdh_ok(PDH_STATUS status, const char *operation) {
    if (!status) return TRUE;
    char message[128];
    snprintf(message, sizeof(message), "%s: PDH status 0x%08lx", operation, (DWORD)status);
    error_row(message);
    return FALSE;
}

static PDH_FMT_COUNTERVALUE_ITEM_W *collect(PDH_HCOUNTER counter, DWORD *count) {
    const DWORD format = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100;
    for (int attempt = 0; attempt < 4; attempt++) {
        DWORD size = 0;
        PDH_STATUS status = PdhGetFormattedCounterArrayW(counter, format, &size, count, NULL);
        if (status != (PDH_STATUS)PDH_MORE_DATA && !pdh_ok(status, "PDH array size")) return NULL;
        if (!size) { error_row("Empty PDH array sizing result"); return NULL; }
        const DWORD bytes = size;
        PDH_FMT_COUNTERVALUE_ITEM_W *rows = malloc(bytes);
        if (!rows) { error_row("Cannot allocate PDH array"); return NULL; }
        status = PdhGetFormattedCounterArrayW(counter, format, &size, count, rows);
        if (status == (PDH_STATUS)PDH_MORE_DATA) { free(rows); continue; }
        if (!pdh_ok(status, "PDH array data")) { free(rows); return NULL; }
        if (*count > bytes / sizeof(*rows)) {
            free(rows);
            error_row("PDH array count exceeds allocation");
            return NULL;
        }
        return rows;
    }
    error_row("PDH instance array repeatedly changed size");
    return NULL;
}

static void engines(PDH_FMT_COUNTERVALUE_ITEM_W *rows, DWORD count, const wchar_t *luid, BOOL target) {
    BOOL first = TRUE;
    putchar('[');
    for (DWORD i = 0; i < count; i++) {
        const wchar_t *name = rows[i].szName;
        PDH_FMT_COUNTERVALUE v = rows[i].FmtValue;
        const BOOL valid = v.CStatus == PDH_CSTATUS_VALID_DATA || v.CStatus == PDH_CSTATUS_NEW_DATA;
        if ((wcsstr(name, luid) != NULL) != target) continue;
        if (!target && (!valid || !isfinite(v.doubleValue) || v.doubleValue <= 0)) continue;
        if (!first) putchar(',');
        first = FALSE;
        printf("{\"instance\":\"");
        for (const wchar_t *c = name; *c; c++) escaped(*c);
        printf("\",\"status\":%lu,\"engine_percent\":", v.CStatus);
        if (!valid) printf("null");
        else if (!isfinite(v.doubleValue)) printf("null,\"nonfinite_value\":true");
        else printf("%.17g", v.doubleValue);
        printf(",\"process_id\":");
        wchar_t *end = NULL;
        if (wcsncmp(name, L"pid_", 4) == 0 && iswdigit(name[4])) {
            unsigned long pid = wcstoul(name+4, &end, 10);
            if (*end == L'_') printf("%lu", pid);
            else printf("null");
        } else printf("null");
        putchar('}');
    }
    putchar(']');
}

static BOOL stopped(const wchar_t *stop) {
    return GetFileAttributesW(stop) != INVALID_FILE_ATTRIBUTES;
}

static BOOL sample(PDH_HQUERY query, PDH_HCOUNTER counter, unsigned index, const wchar_t *luid) {
    DWORD count = 0;
    double before = qpc();
    if (!pdh_ok(PdhCollectQueryData(query), "PdhCollectQueryData")) return FALSE;
    PDH_FMT_COUNTERVALUE_ITEM_W *rows = collect(counter, &count);
    if (!rows) return FALSE;
    for (DWORD i = 0; i < count; i++) {
        for (wchar_t *c = rows[i].szName; *c; c++) *c = towlower(*c);
    }
    double after = qpc();
    FILETIME start, end, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &start, &end, &kernel, &user)) {
        free(rows);
        error_row("GetProcessTimes failed");
        return FALSE;
    }
    printf("{\"kind\":\"sample\",\"index\":%u,\"timestamp\":", index);
    timestamp();
    printf(",\"qpc_before_collect\":%.9f,\"qpc_observed_seconds\":%.9f,\"collection_seconds\":%.9f,"
           "\"observer_cpu_seconds\":%.7f,\"all_counter_count\":%lu,\"target_counters\":",
           before, after, after-before, (ticks(kernel) + ticks(user)) / 1e7, count);
    engines(rows, count, luid, TRUE);
    printf(",\"other_positive_engines\":");
    engines(rows, count, luid, FALSE);
    puts("}");
    free(rows);
    return fflush(stdout) == 0 && !ferror(stdout);
}

static int capture(const wchar_t *luid, const wchar_t *stop) {
    unsigned high, low;
    wchar_t check[32];
    if (swscanf(luid, L"luid_0x%8x_0x%8x", &high, &low) != 2) return 2;
    swprintf(check, 32, L"luid_0x%08x_0x%08x", high, low);
    if (wcscmp(check, luid) || stopped(stop)) return 2;
    PDH_HQUERY query = NULL;
    PDH_HCOUNTER counter = NULL;
    unsigned samples = 0;
    double started = qpc();
    BOOL success =
        pdh_ok(PdhOpenQueryW(NULL, 0, &query), "PdhOpenQueryW") &&
        pdh_ok(PdhAddEnglishCounterW(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &counter),
               "PdhAddEnglishCounterW") &&
        pdh_ok(PdhCollectQueryData(query), "PdhCollectQueryData");
    if (success) {
        printf("{\"kind\":\"header\",\"schema\":1,\"adapter_luid\":\"luid_0x%08x_0x%08x\","
               "\"provider\":\"PDH wildcard array\",\"accepted_benchmark\":false}\n", high, low);
        fflush(stdout);
        while (samples < 3600) {
            Sleep(1000);
            success = sample(query, counter, ++samples, luid);
            if (!success || stopped(stop)) break;
        }
    }
    if (query && !pdh_ok(PdhCloseQuery(query), "PdhCloseQuery")) success = FALSE;
    printf("{\"kind\":\"end\",\"samples\":%u,\"requested_stop\":%s,\"failed\":%s,\"elapsed_seconds\":%.9f}\n",
           samples, stopped(stop) ? "true" : "false", success ? "false" : "true", qpc()-started);
    return success && fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}

int wmain(int argc, wchar_t **argv) {
    if (argc == 2 && !wcscmp(argv[1], L"--cpu")) return cpu_snapshot();
    if (argc == 2 && !wcscmp(argv[1], L"--identity")) return identity();
    if (argc == 4 && !wcscmp(argv[1], L"--capture")) return capture(argv[2], argv[3]);
    return 2;
}
