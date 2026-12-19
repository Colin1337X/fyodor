#include "companion.h"
#include "file.h"
#include "fyodor_decode.h"
#include "llm_internal.h"
#include "placement.h"
#include "runtime.h"
#include "vendor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

static const char *configured_split(void)
{
    const char *value = getenv("FYODOR_SPLIT");
    return value && *value && strcmp(value,"0") ? value : NULL;
}

void nya_companion_open(nya_companion *c)
{
    memset(c, 0, sizeof(*c));
    c->error = "Set FYODOR_LLAMA_LIBRARY to the absolute path of the trusted Fyodor fork library and restart.";
#ifdef _WIN32
    wchar_t wide[32768];
    char path[3 * 32768];
    DWORD n = GetEnvironmentVariableW(L"FYODOR_LLAMA_LIBRARY", wide, 32768);
    if (n < 3 || n >= 32768 || wide[1] != L':' || (wide[2] != L'\\' && wide[2] != L'/')) return;
    /* LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR requires native path separators. */
    for (DWORD i = 0; i < n; ++i) if (wide[i] == L'/') wide[i] = L'\\';
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, path, sizeof(path), NULL, NULL)) return;
#else
    const char *path = getenv("FYODOR_LLAMA_LIBRARY");
    if (!path || *path != '/') return;
#endif
    c->library = nya_vendor_open(path, NULL);
    if (!c->library) {
        c->error = "The configured fork library or one of its dependencies could not be loaded.";
        return;
    }
    fy_companion_query query = NULL;
    const char *reason = "Incompatible companion. Build the Fyodor fork with LLAMA_FYODOR_DECODE and CPU support.";
    if (!nya_vendor_symbol(c->library, "llama_fyodor_companion_v1", &query, sizeof(query))) {
        const fy_companion_api *api = query();
        if (api && api->struct_size == sizeof(*api) && api->abi == FY_COMPANION_ABI &&
            api->decode_abi == fy_decode_abi() && (api->capabilities & FY_COMPANION_GREEDY_CPU_F16) &&
            api->start && api->shutdown && api->run) {
            if (configured_split() && !(api->capabilities & FY_COMPANION_SPLIT_F16)) {
                reason = "FYODOR_SPLIT requires a split-capable CUDA companion. Unset it for CPU execution.";
            } else if (!api->start()) {
                c->api = api;
                c->error = NULL;
                return;
            }
        }
    }
    nya_vendor_close(c->library);
    c->library = NULL;
    c->error = reason;
}

void nya_companion_close(nya_companion *c)
{
    if (c->api) c->api->shutdown();
    nya_vendor_close(c->library);
    memset(c, 0, sizeof(*c));
}

typedef struct companion_decode {
    const nya_llm_context *context;
    const nya_generation_request *request;
    nya_generation_response *response;
    nya_llm_output output;
    uint32_t previous;
} companion_decode;

static int32_t companion_cancelled(void *user)
{
    companion_decode *d = user;
    const nya_generation_stream *s = d->request->stream;
    return s && s->cancelled && s->cancelled(s->user);
}

static int32_t companion_sample(void *user, float *logits, uint32_t vocabulary, uint32_t *token)
{
    companion_decode *d = user;
    if (!logits || !token || vocabulary != d->context->tokenizer.vocabulary_size ||
        d->response->generated_tokens >= d->request->max_tokens) return -1;
    int result = nya_llm_commit_greedy(d->context, d->request, d->response, &d->output,
        d->previous, logits, token);
    if (result >= 0) d->previous = *token;
    return result;
}

static const char *companion_error(int32_t status)
{
    switch (status) {
        case FY_COMPANION_INVALID: return "Invalid companion settings. Select page size 0, 16, 32 or 64.";
        case FY_COMPANION_MODEL: return "The fork could not load this GGUF or its vocabulary or context differs.";
        case FY_COMPANION_CONTEXT: return "The fork could not allocate or validate the requested context.";
        case FY_COMPANION_NO_DISPATCH: return "The requested fork attention kernel did not run. Check the model and page size.";
        case FY_COMPANION_ABORT: return "Companion generation was interrupted or output validation failed.";
        default: return "Companion inference failed.";
    }
}

int nya_companion_generate(const nya_companion *companion, const nya_model *model,
    const nya_generation_request *r, nya_generation_response *out, char *error, size_t capacity)
{
    const nya_llm_context *c = model->generation_context;
    const double started = nya_runtime_monotonic_seconds();
    uint32_t *prompt = NULL;
    size_t count = 0;
    companion_decode d = {0};
    d.request = r;
    d.context = c;
    d.response = out;
    memset(out, 0, sizeof(*out));
    const char *policy = configured_split();
    int split = policy != NULL, host_ffn = split && !strcmp(policy,"host-ffn");
    if (split && (!companion->api || !(companion->api->capabilities & FY_COMPANION_SPLIT_F16))) {
        snprintf(error, capacity, "FYODOR_SPLIT requires a split-capable CUDA companion.");
        return -1;
    }
    if (!companion->api || !c || !model->generation_supported || strcmp(nya_compute_name(c->compute), "cpu") ||
        r->temperature != 0 || r->draft_model || r->soft_token_spans || !r->max_tokens ||
        !r->max_output_bytes || r->max_output_bytes == SIZE_MAX || nya_llm_output_init(&d.output, r->stream)) {
        snprintf(error, capacity, "The fork requires a CPU-loaded text model, greedy sampling, FP16 KV and no draft.");
        return -1;
    }
    uint64_t size;
    FILE *file = nya_file_open_read(model->path);
    int stale = !file || nya_file_regular_size(file, &size) || size != model->file_size;
    if (file) fclose(file);
    if (stale) {
        snprintf(error, capacity, "The model file changed or became inaccessible. Reload it before generating.");
        return -1;
    }
    if (companion_cancelled(&d) || nya_llm_tokenize(c, r->prompt, &prompt, &count, error, capacity)) goto failed;
    if (!count || count >= c->context_length || r->max_tokens > c->context_length - count) {
        snprintf(error, capacity, "The requested prompt and continuation exceed the model context.");
        goto failed;
    }
    if (nya_plan_admit_companion(c, count + r->max_tokens, error, capacity)) goto failed;
    d.previous = prompt[count - 1];
    out->text = malloc(r->max_output_bytes + 1);
    if (!out->text) {
        snprintf(error, capacity, "Companion output allocation failed.");
        goto failed;
    }
    out->text[0] = '\0';
    out->seed = r->seed;
    out->prompt_tokens = count;
    fy_companion_request input = {sizeof(input), FY_COMPANION_ABI, model->path, prompt,
        (uint32_t)count, (uint32_t)r->max_tokens, c->tokenizer.vocabulary_size, &d,
        companion_cancelled, companion_sample};
    /* Advertise the extension only on the negotiated split path. Older CPU
       libraries require an exact v1 struct_size, even with spare storage. */
    fy_companion_split_result result = {0};
    result.base.struct_size = split ? (uint32_t)sizeof(result) : (uint32_t)sizeof(result.base);
    result.base.abi = FY_COMPANION_ABI;
    int32_t status = companion->api->run(&input, &result.base);
    if (split && (status == FY_COMPANION_NO_DISPATCH || (!status &&
        (result.base.abi != FY_COMPANION_ABI || result.base.struct_size != sizeof(result) ||
         result.base.page_size || result.base.paged_heads || !result.device_weights_bytes ||
         !result.device_kv_bytes || result.device_kv_bytes > result.base.kv_bytes)))) {
        snprintf(error, capacity, "The fork did not confirm CUDA split weights and FP16 KV placement.");
        goto failed;
    }
    if (status || !out->generated_tokens || (out->stop_reason == NYA_GENERATION_STOP_LENGTH &&
        out->generated_tokens != r->max_tokens)) {
        snprintf(error, capacity, "%s", companion_error(status));
        goto failed;
    }
    if (nya_llm_output_flush(&d.output, out, 1) < 0) {
        snprintf(error, capacity, "Generated UTF-8 output is incomplete or delivery failed.");
        goto failed;
    }
    free(prompt);
    out->target_steps = count + out->generated_tokens - 1;
    nya_generation_metrics *m = &out->metrics;
    m->engine = "llama-fyodor";
    m->compute = split ? "cuda" : "cpu";
    m->execution = split ? (host_ffn ? "cuda-attn-cpu-ffn" : "cpu-cuda-layers") :
        result.base.paged_heads ? "cpu-paged" : out->generated_tokens > 1 ? "cpu-standard" : "prefill-only";
    m->kv_type = "f16";
    m->page_size = result.base.paged_heads ? result.base.page_size : 0;
    m->paged_attention_calls = result.base.paged_heads;
    m->host_kv_bytes = result.base.kv_bytes - result.device_kv_bytes;
    m->device_kv_bytes = result.device_kv_bytes;
    m->device_weights_bytes = result.device_weights_bytes;
    m->device_scratch_bytes = result.device_scratch_bytes;
    m->prompt_ms = (double)result.base.prompt_us / 1000;
    m->ttft_ms = d.output.first_commit > started ? (d.output.first_commit - started) * 1000 : 0;
    m->decode_ms = (double)result.base.decode_us / 1000;
    size_t skip = out->stop_reason == NYA_GENERATION_STOP_EOS ? 2 : 1;
    if (out->generated_tokens > skip) m->decode_tokens = out->generated_tokens - skip;
    return 0;

failed:
    free(prompt);
    nya_generation_response_free(out);
    if (companion_cancelled(&d)) snprintf(error, capacity, "Generation cancelled.");
    return -1;
}
