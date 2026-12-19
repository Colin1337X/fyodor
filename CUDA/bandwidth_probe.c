/* Standalone Windows calibration. No model, provider or inference code. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BYTES = 128 * 1024 * 1024, TRIALS = 5 };
static LARGE_INTEGER frequency;

static double seconds(void)
{
    LARGE_INTEGER now;
    if (!QueryPerformanceCounter(&now)) exit(2);
    return (double)now.QuadPart / (double)frequency.QuadPart;
}

static uint64_t read_sum(const uint64_t *data)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < BYTES/sizeof(*data); ++i) sum += data[i];
    return sum;
}

/* Each measurement must traverse the entire input again. */
static uint64_t (*volatile scan)(const uint64_t *) = read_sum;

#define STR_INNER(x) #x
#define STR(x) STR_INNER(x)
#define LOAD(name) typeof(&name) api_##name; do { \
    FARPROC fn = GetProcAddress(driver, STR(name)); \
    if (!fn) { fprintf(stderr, "Missing %s\n", STR(name)); return 2; } \
    static_assert(sizeof(fn) == sizeof(api_##name)); \
    memcpy(&api_##name, &fn, sizeof(fn)); \
} while (0)
#define CALL(name, ...) do { CUresult rc = api_##name(__VA_ARGS__); \
    if (rc != CUDA_SUCCESS) { fprintf(stderr, "%s failed with CUDA status %d\n", #name, (int)rc); goto done; } \
} while (0)

int main(void)
{
    if (!QueryPerformanceFrequency(&frequency)) return 2;
    HMODULE driver = LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!driver) { fputs("CUDA driver unavailable\n", stderr); return 2; }
    LOAD(cuInit); LOAD(cuDeviceGet); LOAD(cuDeviceGetName); LOAD(cuDriverGetVersion);
    LOAD(cuDevicePrimaryCtxRetain); LOAD(cuDevicePrimaryCtxRelease);
    LOAD(cuCtxPushCurrent); LOAD(cuCtxPopCurrent); LOAD(cuMemGetInfo);
    LOAD(cuMemHostAlloc); LOAD(cuMemFreeHost); LOAD(cuMemAlloc); LOAD(cuMemFree);
    LOAD(cuStreamCreate); LOAD(cuStreamDestroy); LOAD(cuStreamSynchronize);
    LOAD(cuEventCreate); LOAD(cuEventRecord); LOAD(cuEventElapsedTime); LOAD(cuEventDestroy);
    LOAD(cuMemcpyHtoDAsync); LOAD(cuMemcpyDtoHAsync); LOAD(cuMemcpyDtoDAsync);
    LOAD(cuMemsetD8Async);
    CUdevice device = 0;
    CUcontext ctx = NULL;
    CUdeviceptr a = 0, b = 0;
    CUstream stream = NULL;
    CUevent start = NULL, stop = NULL;
    void *buf = NULL;
    int pushed = 0, status = 1, version = 0;
    char gpu[128] = {0};
    size_t available = 0, total = 0;
    CALL(cuInit, 0);
    CALL(cuDriverGetVersion, &version);
    CALL(cuDeviceGet, &device, 0);
    CALL(cuDeviceGetName, gpu, (int)sizeof(gpu), device);
    CALL(cuDevicePrimaryCtxRetain, &ctx, device);
    CALL(cuCtxPushCurrent, ctx);
    pushed = 1;
    CALL(cuMemGetInfo, &available, &total);
    if (available < 4u * BYTES) { fputs("Insufficient VRAM headroom\n", stderr); goto done; }
    CALL(cuMemHostAlloc, &buf, BYTES, 0);
    CALL(cuMemAlloc, &a, BYTES);
    CALL(cuMemAlloc, &b, BYTES);
    CALL(cuStreamCreate, &stream, CU_STREAM_NON_BLOCKING);
    CALL(cuEventCreate, &start, CU_EVENT_DEFAULT);
    CALL(cuEventCreate, &stop, CU_EVENT_DEFAULT);

    uint64_t *words = buf, seed = UINT64_C(0xabc23951dc), expect = 0;
    for (size_t i = 0; i < BYTES/sizeof(*words); ++i) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        words[i] = seed;
        expect += seed;
    }
    for (size_t i = 0; gpu[i]; ++i)
        if (gpu[i] == '"' || gpu[i] == '\\' || (unsigned char)gpu[i] < 32) gpu[i] = '_';
    printf("{\"device\":\"%s\",\"driver_api\":%d,\"device_total\":%zu,\"device_free\":%zu,"
           "\"bytes_per_copy\":%u,\"warmup_batches\":1,\"checksum\":\"%016" PRIx64 "\",\"trials\":[\n",
           gpu, version, total, available, BYTES, expect);
    const char *modes[] = {"cpu_read", "h2d", "d2d", "d2h"};
    const unsigned repeats[] = {4, 12, 32, 12};
    for (unsigned mode = 0; mode < 4; ++mode) {
        for (unsigned trial = 0; trial <= TRIALS; ++trial) {
            if (mode == 1) CALL(cuMemsetD8Async, a, 0, BYTES, stream);
            if (mode == 2) CALL(cuMemsetD8Async, b, 0, BYTES, stream);
            if (mode == 3) memset(buf, 0, BYTES);
            CALL(cuStreamSynchronize, stream);
            uint64_t check = 0;
            double begin = seconds();
            if (mode) CALL(cuEventRecord, start, stream);
            for (unsigned i = 0; i < repeats[mode]; ++i) {
                if (!mode) check += scan(words);
                else if (mode == 1) CALL(cuMemcpyHtoDAsync, a, buf, BYTES, stream);
                else if (mode == 2) CALL(cuMemcpyDtoDAsync, b, a, BYTES, stream);
                else CALL(cuMemcpyDtoHAsync, buf, b, BYTES, stream);
            }
            if (mode) {
                CALL(cuEventRecord, stop, stream);
                CALL(cuStreamSynchronize, stream);
            }
            double wall = seconds() - begin;
            float ms = 0;
            if (mode) CALL(cuEventElapsedTime, &ms, start, stop);
            if (mode == 1 || mode == 2) {
                memset(buf, 0, BYTES);
                CALL(cuMemcpyDtoHAsync, buf, mode == 1 ? a : b, BYTES, stream);
                CALL(cuStreamSynchronize, stream);
            }
            if (!(wall > 0) || (mode && !(ms > 0)) ||
                (!mode ? check != expect * repeats[mode] : scan(words) != expect)) {
                fputs("Invalid timing or checksum\n", stderr); goto done;
            }
            if (!trial) continue;
            double rate = (double)BYTES * repeats[mode] / wall / 1e9;
            printf("%s{\"mode\":\"%s\",\"trial\":%u,\"copies\":%u,\"wall_ms\":%.6f,"
                   "\"payload_GB_s\":%.6f,\"traffic_GB_s\":%.6f",
                   mode || trial > 1 ? ",\n" : "", modes[mode], trial, repeats[mode], wall*1000,
                   rate, mode == 2 ? 2*rate : rate);
            if (mode) printf(",\"event_ms\":%.6f", (double)ms);
            putchar('}');
        }
    }
    puts("\n],\"verified\":true}");
    status = 0;
done:
    if (stream) api_cuStreamSynchronize(stream);
    if (start) api_cuEventDestroy(start);
    if (stop) api_cuEventDestroy(stop);
    if (stream) api_cuStreamDestroy(stream);
    if (b) api_cuMemFree(b);
    if (a) api_cuMemFree(a);
    if (buf) api_cuMemFreeHost(buf);
    if (pushed) api_cuCtxPopCurrent(&ctx);
    if (ctx) api_cuDevicePrimaryCtxRelease(device);
    FreeLibrary(driver);
    return status;
}
