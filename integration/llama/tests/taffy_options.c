/* Exercise the packaged v1 ABI directly using a local dense TinyLlama GGUF.
   No tokenizer, model download or backend process is needed. */
#include "fyodor_companion.h"
#include "fyodor_decode.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "Failed at %d: %s\n", __LINE__, #expr); return 1; \
} } while (0)

static int32_t cancelled(void *user) { (void)user; return 0; }
static int32_t sample(void *user, float *logits, uint32_t n, uint32_t *token) {
    float best = -INFINITY;
    for (uint32_t i = 0; i < n; ++i) {
        if (logits[i] > best) {
            best = logits[i];
            *token = i;
        }
    }
    if (!isfinite(best)) return -1;
    ++*(unsigned *)user;
    return 0;
}

static int check_decode(const fy_companion_api *api, fy_companion_options_request *req,
                        int legacy, uint64_t *bytes) {
    int gpu = req->split || req->gpu_ffn;
    fy_companion_split_result res = {0};
    res.base.abi = FY_COMPANION_ABI;
    res.base.struct_size = gpu ? sizeof(res) : sizeof(res.base);
    req->base.struct_size = legacy ? sizeof(req->base) : sizeof(*req);
    unsigned samples = 0;
    req->base.user = &samples;
    int status = api->run(&req->base, &res.base);
    req->base.user = NULL;
    printf("%s KV=%u split=%u gpu_ffn=%u status=%d samples=%u KV bytes=%" PRIu64
           " device KV=%" PRIu64 " device weights=%" PRIu64 "\n",
           legacy ? "legacy" : "options", req->kv_type, req->split, req->gpu_ffn, status,
           samples, res.base.kv_bytes, res.device_kv_bytes, res.device_weights_bytes);
    CHECK(status == FY_COMPANION_OK && samples == req->base.max_tokens && res.base.kv_bytes > 0);
    CHECK((res.device_weights_bytes > 0) == gpu);
    CHECK((res.device_kv_bytes > 0) == (req->split != 0));
    *bytes = res.base.kv_bytes;
    return 0;
}

int main(int argc, char **argv) {
    int cuda = argc == 4 && !strcmp(argv[3], "--cuda");
    if (argc != 3 && !cuda) {
        fprintf(stderr, "Usage: taffy-options ABSOLUTE_MODULE_PATH TINYLLAMA_GGUF [--cuda]\n");
        return 2;
    }
#ifdef _WIN32
    HMODULE lib = LoadLibraryExA(argv[1], NULL, LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    CHECK(lib);
    fy_companion_query query = (fy_companion_query)(void *)GetProcAddress(lib, "llama_fyodor_companion_v1");
#else
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    CHECK(lib);
    fy_companion_query query = (fy_companion_query)dlsym(lib, "llama_fyodor_companion_v1");
#endif
    CHECK(query);
    const fy_companion_api *api = query();
    CHECK(api && api->abi == FY_COMPANION_ABI && api->decode_abi == FY_DECODE_ABI);
    CHECK(api->struct_size == sizeof(*api) && (api->capabilities & FY_COMPANION_GREEDY_CPU_F16));
    CHECK((api->capabilities & FY_COMPANION_OPTIONS) && (!cuda || (api->capabilities & FY_COMPANION_SPLIT_F16)));
    CHECK(api->start && api->run && api->shutdown && api->start() == FY_COMPANION_OK);
    const uint32_t prompt[] = {1, 15043, 29892, 590, 1024, 338};
    fy_companion_options_request req = {0};
    req.base.abi = FY_COMPANION_ABI;
    req.base.path = argv[2];
    req.base.prompt = prompt;
    req.base.prompt_count = sizeof(prompt) / sizeof(*prompt);
    req.base.max_tokens = 3;
    req.base.vocabulary = 32000;
    req.base.sample = sample;
    req.base.cancelled = cancelled;
    req.layers = 22;
    req.batch = 2;
    req.threads = 2;
    uint64_t legacy, bytes[4];
    CHECK(!check_decode(api, &req, 1, &legacy));
    if (cuda) {
        uint64_t ffn;
        req.gpu_ffn = 1;
        CHECK(!check_decode(api, &req, 0, &ffn));
        req.split = FY_COMPANION_HOST_FFN;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        req.kv_type = i;
        CHECK(!check_decode(api, &req, 0, &bytes[i]));
    }
    CHECK(legacy == bytes[FY_COMPANION_KV_F16]);
    CHECK(bytes[FY_COMPANION_KV_F32] > legacy && legacy > bytes[FY_COMPANION_KV_Q8_0]);
    CHECK(bytes[FY_COMPANION_KV_Q8_0] > bytes[FY_COMPANION_KV_Q4_0]);

    fy_companion_result out = {0};
    out.abi = FY_COMPANION_ABI;
    out.struct_size = sizeof(out);
    req.split = req.gpu_ffn = 0;
    req.kv_type = UINT32_MAX;
    CHECK(api->run(&req.base, &out) == FY_COMPANION_INVALID);
    req.kv_type = FY_COMPANION_KV_F16;
    req.threads = 513;
    CHECK(api->run(&req.base, &out) == FY_COMPANION_INVALID);
    req.threads = 1;
    req.batch = 8193;
    CHECK(api->run(&req.base, &out) == FY_COMPANION_INVALID);
    req.batch = 1;
    req.base.struct_size--;
    CHECK(api->run(&req.base, &out) == FY_COMPANION_INVALID);
    api->shutdown();
#ifdef _WIN32
    CHECK(FreeLibrary(lib));
#else
    CHECK(!dlclose(lib));
#endif
    return 0;
}
