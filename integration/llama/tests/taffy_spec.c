/* Direct companion test. Supply TinyLlama twice for an independent draft
   context, or a Gemma 4 GGUF and its matching assistant with --mtp. */
#include "fyodor_companion.h"
#include "fyodor_decode.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "Failed at %d: %s\n", __LINE__, #expr); return 1; \
} } while (0)

struct capture {
    uint32_t count, ids[9];
};

static int32_t cancel(void *user) { (void)user; return 0; }

static int32_t sample(void *user, float *logits, uint32_t n, uint32_t *token) {
    struct capture *c = user;
    *token = 0;
    for (uint32_t i = 1; i < n; ++i) if (logits[i] > logits[*token]) *token = i;
    if (c->count >= 9 || !isfinite(logits[*token])) return -1;
    // Deliberately force a correction in an otherwise matching self-draft.
    // Only the target callback can commit this alternative token.
    if (c->count == 1) *token = (*token + 1) % n;
    c->ids[c->count++] = *token;
    printf(" %u", *token);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: taffy-spec MODULE TARGET DRAFT [--mtp] [--cuda] [--q8|--tq3|--tq4] [--fixture] [--shared] [--test-only]\n");
        return 2;
    }
    int mtp = 0, split = 0, compare = 1, fixture = 0, shared = 0;
    uint32_t kv_type = FY_COMPANION_KV_F16;
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--mtp")) mtp = 1;
        else if (!strcmp(argv[i], "--cuda")) split = 1;
        else if (!strcmp(argv[i], "--q8")) kv_type = FY_COMPANION_KV_Q8_0;
        else if (!strcmp(argv[i], "--tq3")) kv_type = FY_COMPANION_KV_TURBOQUANT3;
        else if (!strcmp(argv[i], "--tq4")) kv_type = FY_COMPANION_KV_TURBOQUANT4;
        else if (!strcmp(argv[i], "--fixture")) fixture = 1;
        else if (!strcmp(argv[i], "--shared")) shared = 1;
        else if (!strcmp(argv[i], "--test-only")) compare = 0;
        else return 2;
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
    CHECK(api->struct_size == sizeof(*api) && (api->capabilities & FY_COMPANION_OPTIONS));
    CHECK(api->capabilities & (mtp ? FY_COMPANION_MTP : FY_COMPANION_DRAFT));
    if (kv_type >= FY_COMPANION_KV_TURBOQUANT3) CHECK(api->capabilities & (split ? FY_COMPANION_TURBOQUANT_CUDA : FY_COMPANION_TURBOQUANT));
    CHECK(!split || (api->capabilities & FY_COMPANION_SPLIT_F16));
    CHECK(api->start && api->run && api->shutdown && !api->start());
    const uint32_t tokens[] = {mtp ? 2u : 1u, 15043, 29892, 590, 1024, 338};
    const uint32_t compact[] = {1, 3, 4, 5, 3, 4};
    uint32_t long_prompt[300];
    if (shared) {
        CHECK(fixture && mtp);
        for (size_t i = 0; i < 300; ++i) long_prompt[i] = compact[i % 6];
    }
    struct capture got = {0}, reference = {0};
    fy_companion_spec_request req = {0};
    req.options.base = (fy_companion_request){
        sizeof(req), FY_COMPANION_ABI, argv[2], fixture ? compact : tokens, 6,
        mtp ? 5u : 9u, fixture ? 8u : mtp ? 262144u : 32000u,
        &got, cancel, sample
    };
    if (shared) {
        req.options.base.prompt = long_prompt;
        req.options.base.prompt_count = 300;
    }
    req.options.split = split ? FY_COMPANION_HOST_FFN : 0;
    req.options.kv_type = kv_type;
    req.options.threads = fixture ? 1 : 4;
    // More workers than query or KV heads exercises idle decode workers,
    // concurrent K/V writes and interleaved prompt rows in the CPU fixture.
    if (fixture && !split && kv_type >= FY_COMPANION_KV_TURBOQUANT3) req.options.threads = 3;
    req.options.batch = mtp ? 32 : 2;
    req.draft_path = argv[3];
    req.assistant = mtp;
    fy_companion_spec_result res = {0};
    res.target.base.struct_size = sizeof(res);
    res.target.base.abi = FY_COMPANION_ABI;
    // Bad widths must fail before loading either file or sampling a token.
    req.speculative_tokens = 33;
    CHECK(api->run(&req.options.base, &res.target.base) == FY_COMPANION_INVALID && !got.count);
    req.speculative_tokens = mtp ? 2 : 3;
    printf("%s KV=%u:", mtp ? "MTP" : "Draft", kv_type);
    int32_t status = api->run(&req.options.base, &res.target.base);
    printf("\nstatus=%d proposals=%" PRIu64 " accepted=%" PRIu64 " batches=%" PRIu64
           " target rows=%" PRIu64 " draft KV=%" PRIu64 " draft device weights=%" PRIu64
           " draft us=%" PRIu64 " verify us=%" PRIu64 " rollback us=%" PRIu64 "\n",
           status, res.draft_tokens, res.accepted_draft_tokens, res.verification_batches,
           res.target_steps, res.draft_kv_bytes, res.draft_device_weights_bytes,
           res.draft_us, res.verification_us, res.rollback_us);
    CHECK(status == FY_COMPANION_OK && got.count == req.options.base.max_tokens);
    CHECK(res.target.base.struct_size == sizeof(res) && res.target.base.abi == FY_COMPANION_ABI);
    CHECK(res.draft_tokens && res.verification_batches && res.draft_us && res.verification_us);
    CHECK(res.target_steps == req.options.base.prompt_count + res.draft_tokens + res.verification_batches);
    CHECK(res.accepted_draft_tokens <= res.draft_tokens && res.accepted_draft_tokens < got.count);
    CHECK((res.draft_device_weights_bytes > 0) == (mtp && split));
    CHECK(res.target.base.kv_bytes && (res.target.device_kv_bytes > 0) == split);
    if (split && kv_type >= FY_COMPANION_KV_TURBOQUANT3) {
        CHECK(res.target.base.kv_bytes == res.target.device_kv_bytes);
        if (mtp) CHECK(!res.draft_kv_bytes && !res.draft_device_kv_bytes);
    }
    if (shared && kv_type == FY_COMPANION_KV_F16) {
        // One sliding layer (256 rows) and one global layer (512 rows).
        CHECK(res.target.base.kv_bytes == 4u * (32u * 256u + 64u * 512u));
        CHECK(!res.draft_kv_bytes);
    }
    if (!mtp) {
        CHECK(res.draft_kv_bytes && !res.draft_device_kv_bytes);
        if (!strcmp(argv[2], argv[3])) CHECK(res.accepted_draft_tokens && res.accepted_draft_tokens < res.draft_tokens);
    }
    if (compare) {
        printf("Control:");
        req.options.base.user = &reference;
        req.options.base.struct_size = sizeof(req.options);
        res.target.base.struct_size = split ? sizeof(res.target) : sizeof(res.target.base);
        CHECK(!api->run(&req.options.base, &res.target.base));
        puts("");
        CHECK(reference.count == got.count && !memcmp(got.ids, reference.ids, got.count * sizeof(uint32_t)));
        if (fixture && mtp && !split) {
            // With one token left the target seed alone produces the reply.
            // No proposal or discarded verification row should be charged.
            struct capture tail = {0};
            req.options.base.user = &tail;
            req.options.base.struct_size = sizeof(req);
            req.options.base.max_tokens = 2;
            res.target.base.struct_size = sizeof(res);
            printf("CPU MTP tail:");
            CHECK(!api->run(&req.options.base, &res.target.base));
            puts("");
            CHECK(tail.count == 2 && !memcmp(tail.ids, reference.ids, 2 * sizeof(uint32_t)));
            CHECK(!res.draft_tokens && !res.accepted_draft_tokens && res.verification_batches == 1);
            CHECK(res.target_steps == req.options.base.prompt_count + 1);
        }
    }
    api->shutdown();
#ifdef _WIN32
    CHECK(FreeLibrary(lib));
#else
    CHECK(!dlclose(lib));
#endif
    return 0;
}
