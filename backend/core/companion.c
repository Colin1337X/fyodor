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
#else
#include <limits.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

static const char *configured_split(void)
{
    const char *value = getenv("FYODOR_SPLIT");
    return value && *value && strcmp(value,"0") ? value : NULL;
}

int nya_companion_set_split(const char *policy)
{
#ifdef _WIN32
    /* _putenv_s updates the calling CRT and the process environment. An
       already loaded second CRT retains a separate getenv cache. Taffy
       builds can use either the MinGW MSVCRT or the MSVC Universal CRT. */
    if (_putenv_s("FYODOR_SPLIT",policy)) return -1;
    const wchar_t *const runtimes[] = {L"ucrtbase.dll", L"msvcrt.dll"};
    for (size_t i=0; i<sizeof(runtimes)/sizeof(runtimes[0]); ++i) {
        HMODULE runtime = GetModuleHandleW(runtimes[i]);
        if (!runtime) continue;
        int (__cdecl *update)(const char *,const char *);
        if (nya_vendor_symbol(runtime,"_putenv_s",&update,sizeof(update)) ||
            update("FYODOR_SPLIT",policy)) return -1;
    }
    return 0;
#else
    return setenv("FYODOR_SPLIT",policy,1);
#endif
}

/* Only resolve the bundled module beside the running executable. Never
   search the working directory, PATH or the loader's default library list.
   A bad explicit override must fail visibly, without trying another engine. */
static void *open_taffy(const char *module, int *custom, const char **error)
{
    const char *bad_path = "Set FYODOR_TAFFY_LIBRARY to an absolute path to a trusted Taffy library.";
#ifdef _WIN32
    wchar_t wide[32768];
    DWORD n = GetEnvironmentVariableW(L"FYODOR_TAFFY_LIBRARY", wide, 32768);
    if (!n) n = GetEnvironmentVariableW(L"FYODOR_LLAMA_LIBRARY", wide, 32768);
    *custom = n != 0;
    if (!n) {
        n = GetModuleFileNameW(NULL, wide, 32768);
        if (!n || n >= 32768) return NULL;
        wchar_t *leaf = wcsrchr(wide, L'\\');
        /* Windows Setup places the desktop one level above the tools. */
        if (leaf && !_wcsicmp(leaf + 1, L"fyodor-desktop.exe")) {
            if ((size_t)(leaf - wide) + 10 >= 32768) return NULL;
            memcpy(leaf + 1, L"backend\\", 8 * sizeof(wchar_t));
            leaf += 8;
        }
        if (!leaf || !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, module, -1,
                                          leaf+1, (int)(32768 - (leaf+1-wide)))) return NULL;
        n = (DWORD)wcslen(wide);
    } else {
        if (n < 3 || n >= 32768 || wide[1] != L':' || (wide[2] != L'\\' && wide[2] != L'/')) {
            *error = bad_path;
            return NULL;
        }
        *error = "The configured Taffy library or one of its dependencies could not load.";
    }
    for (DWORD i = 0; i < n; ++i) if (wide[i] == L'/') wide[i] = L'\\';
    return (void *)LoadLibraryExW(wide, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    const char *path = getenv("FYODOR_TAFFY_LIBRARY");
    if (!path || !*path) path = getenv("FYODOR_LLAMA_LIBRARY");
    *custom = path && *path;
    if (*custom) {
        if (*path != '/') {
            *error = bad_path;
            return NULL;
        }
        *error = "The configured Taffy library or one of its dependencies could not load.";
        return nya_vendor_open(path, NULL);
    }
    char file[PATH_MAX];
#ifdef __APPLE__
    char executable[PATH_MAX];
    uint32_t size = sizeof(executable);
    if (_NSGetExecutablePath(executable, &size) || !realpath(executable, file)) return NULL;
#else
    ssize_t n = readlink("/proc/self/exe", file, sizeof(file));
    if (n <= 0 || (size_t)n >= sizeof(file)) return NULL;
    file[n] = '\0';
#endif
    char *leaf = strrchr(file, '/');
    size_t bytes = strlen(module)+1;
    if (*file != '/' || !leaf || (size_t)(leaf+1-file) + bytes > sizeof(file)) return NULL;
    memcpy(leaf+1, module, bytes);
    return nya_vendor_open(file, NULL);
#endif
}

static void load_module(nya_companion *c, const char *module, int require_split, int *custom)
{
    memset(c, 0, sizeof(*c));
    c->error = require_split ?
        "The CUDA Taffy module could not load. Check the CUDA installation or unset FYODOR_SPLIT for CPU execution." :
        "The bundled Taffy engine could not load. Repair Fyodor or set FYODOR_TAFFY_LIBRARY and restart.";
    c->library = open_taffy(module, custom, &c->error);
    if (!c->library) return;
    fy_companion_query query = NULL;
    const char *reason = "Incompatible Taffy library. Install the matching Taffy build with CPU support.";
    if (!nya_vendor_symbol(c->library, "llama_fyodor_companion_v1", &query, sizeof(query))) {
        const fy_companion_api *api = query();
        if (api && api->struct_size == sizeof(*api) && api->abi == FY_COMPANION_ABI &&
            api->decode_abi == fy_decode_abi() && (api->capabilities & FY_COMPANION_GREEDY_CPU_F16) &&
            api->start && api->shutdown && api->run) {
            int split = (api->capabilities & FY_COMPANION_SPLIT_F16) && nya_plan_split_available();
            if (require_split && !split) {
                reason = "FYODOR_SPLIT requires CUDA-enabled Fyodor and Taffy, with live VRAM checks on one visible, unmapped device.";
            } else if (!api->start()) {
                c->api = api;
                c->split_available = split;
                c->error = NULL;
                return;
            }
        }
    }
    nya_vendor_close(c->library);
    c->library = NULL;
    c->error = reason;
}

void nya_companion_open(nya_companion *c)
{
    int custom = 0, selected = configured_split() != NULL;
    const char *module = NYA_TAFFY_MODULE;
#ifdef NYA_TAFFY_CUDA_MODULE
    if (selected) module = NYA_TAFFY_CUDA_MODULE;
#endif
    load_module(c, module, selected, &custom);
    c->split_active = selected && c->split_available;
#if defined(NYA_TAFFY_CUDA_MODULE) && defined(NYA_ENABLE_CUDA)
    /* The CPU library owns default requests. Probe the CUDA sibling even
       when idle so capability discovery never switches the execution path.
       A configured library is authoritative for both modes. */
    if (!selected && !custom && !c->split_available) {
        nya_companion cuda;
        load_module(&cuda, NYA_TAFFY_CUDA_MODULE, 1, &custom);
        if (!c->api && cuda.api) {
            *c = cuda; /* CUDA modules also guarantee the baseline CPU ABI. */
        } else if (cuda.api && (cuda.api->capabilities & FY_COMPANION_OPTIONS)) {
            /* Keep both modules available. CPU requests stay on the baseline
               library, while a per-request FFN suffix needs the CUDA ABI. */
            c->cuda_library = cuda.library;
            c->cuda_api = cuda.api;
            c->split_available = 1;
        } else {
            c->split_available = cuda.split_available;
            nya_companion_close(&cuda);
        }
    }
#endif
}

void nya_companion_close(nya_companion *c)
{
    if (c->cuda_api) c->cuda_api->shutdown();
    nya_vendor_close(c->cuda_library);
    if (c->api) c->api->shutdown();
    nya_vendor_close(c->library);
    memset(c, 0, sizeof(*c));
}

typedef struct companion_decode {
    const nya_llm_context *context;
    const nya_generation_request *request;
    nya_generation_response *response;
    nya_llm_output output;
    nya_llm_sampler sampler;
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
    int result = nya_llm_sampler_commit(&d->sampler, d->context, d->request, d->response, &d->output,
        d->previous, logits, token);
    if (result >= 0) d->previous = *token;
    return result;
}

static const char *companion_error(int32_t status)
{
    switch (status) {
        case FY_COMPANION_INVALID: return "Invalid Taffy settings. Check KV format, placement, batch, threads and page size.";
        case FY_COMPANION_MODEL: return "Taffy could not load this GGUF or its vocabulary or context differs.";
        case FY_COMPANION_CONTEXT: return "Taffy could not allocate or validate the requested context.";
        case FY_COMPANION_NO_DISPATCH: return "The requested Taffy attention kernel did not run. Check the model and page size.";
        case FY_COMPANION_ABORT: return "Taffy generation was interrupted or output validation failed.";
        default: return "Taffy inference failed.";
    }
}

const char *nya_companion_kv(const nya_generation_request *r)
{
    /* Preserve the original F16 default and existing page-table installs.
       NYA_KV_TYPE selects the native provider's default. */
    return r && r->kv_type ? r->kv_type : "f16";
}

static const fy_companion_api *request_api(const nya_companion *c, const nya_generation_request *r)
{
    return r->gpu_ffn_layers && c->cuda_api ? c->cuda_api : c->api;
}

uint32_t nya_companion_controls(const nya_companion *c, const nya_generation_request *r)
{
    const fy_companion_api *api = r ? request_api(c,r) : c->api;
    if (!api || !(api->capabilities & FY_COMPANION_OPTIONS)) return 0;
    uint32_t flags = api->capabilities;
    /* A split uses the selected library. FFN-only placement can select a
       separate CUDA sibling while default requests stay on CPU. */
    const fy_companion_api *gpu = c->cuda_api ? c->cuda_api : c->api;
    if (c->split_available && (gpu->capabilities & FY_COMPANION_TURBOQUANT_CUDA))
        flags |= FY_COMPANION_TURBOQUANT_CUDA;
    else flags &= ~FY_COMPANION_TURBOQUANT_CUDA;
    const char *page = getenv("FYODOR_LLAMA_PAGE_SIZE");
    if (page && *page && strcmp(page,"0"))
        flags &= ~(FY_COMPANION_MTP | FY_COMPANION_DRAFT | FY_COMPANION_TURBOQUANT | FY_COMPANION_TURBOQUANT_CUDA);
    if ((c->split_active || (r && r->gpu_ffn_layers)) && !(flags & FY_COMPANION_TURBOQUANT_CUDA))
        flags &= ~FY_COMPANION_TURBOQUANT;
    return flags;
}

/* Decide before emitting any tokens. Never retry a failed module run on a
   different engine after the client may have received part of the reply. */
const char *nya_companion_fallback(const nya_companion *c, const char *compute,
    const nya_generation_request *r)
{
    const char *kv = nya_companion_kv(r);
    if (r->soft_token_spans) return "Projected media tokens use nya.";
    if (compute && strcmp(compute,"cpu")) return "The selected base provider uses nya.";
    const uint32_t flags = nya_companion_controls(c,r);
    if (r->draft_model) {
        const nya_llm_context *draft = r->draft_model->generation_context;
        if (!draft || !r->draft_model->draft_supported) return "Choose a supported draft model.";
        if (strcmp(nya_compute_name(draft->compute),"cpu")) return "The selected draft provider uses nya.";
        if (!(flags & (draft->is_assistant ? FY_COMPANION_MTP : FY_COMPANION_DRAFT)))
            return "This Taffy configuration lacks the selected draft or MTP support.";
    }
    if (!strncmp(kv,"turboquant",10) && !(flags & FY_COMPANION_TURBOQUANT))
        return "TurboQuant requires a compatible Taffy module for the selected placement with paging disabled.";
    const fy_companion_api *api = request_api(c,r);
    if (r->gpu_ffn_layers && (!c->split_available || !api || !(api->capabilities & FY_COMPANION_SPLIT_F16)))
        return "The installed Taffy module lacks CUDA FFN placement.";
    if (!(flags & FY_COMPANION_OPTIONS) && (r->gpu_ffn_layers || strcmp(kv,"f16")))
        return "The installed Taffy module lacks configurable KV or FFN placement.";
    return NULL;
}

static int stale_model(const nya_model *model)
{
    uint64_t size;
    FILE *file = nya_file_open_read(model->path);
    int stale = !file || nya_file_regular_size(file, &size) || size != model->file_size;
    if (file) fclose(file);
    return stale;
}

static const char *const cache_names[] = {
    [FY_COMPANION_KV_F16]="f16", [FY_COMPANION_KV_F32]="f32",
    [FY_COMPANION_KV_Q8_0]="q8_0", [FY_COMPANION_KV_Q4_0]="q4_0",
    [FY_COMPANION_KV_TURBOQUANT3]="turboquant3", [FY_COMPANION_KV_TURBOQUANT4]="turboquant4"
};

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
    if (!companion->api || !c || !model->generation_supported || !r->prompt ||
        !r->max_tokens || !r->max_output_bytes || r->max_output_bytes == SIZE_MAX ||
        (!r->draft_model && r->speculative_tokens) || r->speculative_tokens > 32 || r->taffy_threads > 512 || r->taffy_batch > 8192 ||
        !nya_generation_kv_type_valid(nya_companion_kv(r))) {
        snprintf(error,capacity,"Invalid Taffy request or unsupported text model.");
        return -1;
    }
    const char *fallback = nya_companion_fallback(companion,nya_compute_name(c->compute),r);
    const fy_companion_api *api = request_api(companion,r);
    int options = (api->capabilities & FY_COMPANION_OPTIONS) != 0;
    if ((fallback || !options) && (r->taffy_threads || r->taffy_batch)) {
        snprintf(error,capacity,"Taffy threads and batch require direct execution on a configurable Taffy module.");
        return -1;
    }
    if (fallback) {
        if (r->draft_model && (r->presence_penalty || r->frequency_penalty)) {
            snprintf(error,capacity,"%s Remove penalties or the draft to use nya.",fallback);
            return -1;
        }
        nya_model snapshot = *model;
        int rc = nya_generation_run(&snapshot,r,out,error,capacity);
        if (!rc) {
            out->metrics.requested_engine = NYA_TAFFY_ENGINE;
            out->metrics.fallback_reason = fallback;
        }
        return rc;
    }
    const char *policy = configured_split();
    int split = policy != NULL, host_ffn = split && !strcmp(policy,"host-ffn");
    if (split != companion->split_active) {
        snprintf(error, capacity, "Restart Fyodor after changing FYODOR_SPLIT.");
        return -1;
    }
    if (nya_llm_output_init(&d.output,r->stream)) {
        snprintf(error,capacity,"Invalid generation stream options.");
        return -1;
    }
    if (stale_model(model) || (r->draft_model && stale_model(r->draft_model))) {
        snprintf(error, capacity, "The model file changed or became inaccessible. Reload it before generating.");
        return -1;
    }
    const nya_llm_context *draft = r->draft_model ? r->draft_model->generation_context : NULL;
    if (draft && nya_llm_validate_draft(c,draft,NULL,error,capacity)) return -1;
    size_t context_limit = draft && draft->context_length < c->context_length ?
        draft->context_length : c->context_length;
    if (companion_cancelled(&d) || nya_llm_tokenize(c, r->prompt, &prompt, &count, error, capacity)) goto failed;
    if (!count || count >= context_limit) {
        snprintf(error, capacity, "The tokenized prompt fills or exceeds the model context.");
        goto failed;
    }
    size_t limit = context_limit - count;
    if (limit > r->max_tokens) limit = r->max_tokens;
    if (limit < r->max_tokens) out->stop_reason = NYA_GENERATION_STOP_CONTEXT;
    if (nya_plan_admit_companion(c, count + limit, r, error, capacity) ||
        nya_llm_sampler_init(&d.sampler,c,r,error,capacity)) goto failed;
    d.previous = prompt[count - 1];
    out->text = malloc(r->max_output_bytes + 1);
    if (!out->text) {
        snprintf(error, capacity, "Taffy output allocation failed.");
        goto failed;
    }
    out->text[0] = '\0';
    out->seed = r->seed;
    out->prompt_tokens = count;
    const char *kv = nya_companion_kv(r);
    fy_companion_options_request input = {0};
    input.base = (fy_companion_request){options ? sizeof(input) : sizeof(input.base), FY_COMPANION_ABI, model->path, prompt,
        (uint32_t)count, (uint32_t)limit, c->tokenizer.vocabulary_size, &d, companion_cancelled, companion_sample};
    uint32_t type = 0;
    while (type < sizeof(cache_names)/sizeof(cache_names[0]) && strcmp(kv,cache_names[type])) ++type;
    if (type >= sizeof(cache_names)/sizeof(cache_names[0])) {
        snprintf(error,capacity,"Unsupported Taffy cache type.");
        goto failed;
    }
    input.kv_type = type;
    input.threads = r->taffy_threads;
    input.batch = r->taffy_batch;
    input.gpu_ffn = r->gpu_ffn_layers;
    input.layers = c->block_count;
    input.split = host_ffn ? FY_COMPANION_HOST_FFN : split ? (uint32_t)strtoul(policy,NULL,10) : 0;
    int gpu = split || input.gpu_ffn;
    /* New requests keep the original structures at offset zero. Only pass
       the larger sizes after checking the specific module capability. */
    fy_companion_spec_request spec = {0};
    fy_companion_spec_result stats = {0};
    const uint32_t result_size = draft ? (uint32_t)sizeof(stats) : gpu ?
        (uint32_t)sizeof(stats.target) : (uint32_t)sizeof(stats.target.base);
    stats.target.base.struct_size = result_size;
    stats.target.base.abi = FY_COMPANION_ABI;
    if (draft) {
        input.base.struct_size = (uint32_t)sizeof(spec);
        spec.draft_path = r->draft_model->path;
        spec.assistant = draft->is_assistant != 0;
        spec.speculative_tokens = r->speculative_tokens ? (uint32_t)r->speculative_tokens : 4u;
    }
    spec.options = input;
    int32_t status = api->run(&spec.options.base, &stats.target.base);
    const fy_companion_split_result result = stats.target;
    if (!status && (result.base.abi != FY_COMPANION_ABI || result.base.struct_size != result_size ||
        stats.accepted_draft_tokens > stats.draft_tokens || stats.accepted_draft_tokens > out->generated_tokens ||
        (draft && stats.target_steps < count))) {
        snprintf(error,capacity,"Taffy returned invalid verification metrics.");
        goto failed;
    }
    if (gpu && (status == FY_COMPANION_NO_DISPATCH || (!status &&
        (result.base.page_size || result.base.paged_heads || !result.device_weights_bytes ||
         (split != (result.device_kv_bytes != 0)) || result.device_kv_bytes > result.base.kv_bytes)))) {
        snprintf(error, capacity, "Taffy did not confirm CUDA weight and KV placement.");
        goto failed;
    }
    if (status || !out->generated_tokens || ((out->stop_reason == NYA_GENERATION_STOP_LENGTH ||
        out->stop_reason == NYA_GENERATION_STOP_CONTEXT) && out->generated_tokens != limit)) {
        snprintf(error, capacity, "%s", companion_error(status));
        goto failed;
    }
    if (nya_llm_output_flush(&d.output, out, 1) < 0) {
        snprintf(error, capacity, "Generated UTF-8 output is incomplete or delivery failed.");
        goto failed;
    }
    free(prompt);
    nya_llm_sampler_free(&d.sampler);
    out->target_steps = count + out->generated_tokens - 1;
    nya_generation_metrics *m = &out->metrics;
    m->engine = NYA_TAFFY_ENGINE;
    m->compute = split ? "cuda" : "cpu";
    m->execution = split ? (host_ffn ? input.gpu_ffn ? "cuda-attn-split-ffn" : "cuda-attn-cpu-ffn" : "cpu-cuda-layers") :
        input.gpu_ffn ? "cpu-cuda-ffn" :
        result.base.paged_heads ? "cpu-paged" : out->generated_tokens > 1 ? "cpu-standard" : "prefill-only";
    m->gpu_ffn_layers = input.gpu_ffn;
    m->taffy_threads = input.threads;
    m->taffy_batch = input.batch;
    m->kv_type = cache_names[input.kv_type];
    if (draft) {
        m->draft_mode = draft->is_assistant ? "mtp" : "draft";
        out->draft_tokens = (size_t)stats.draft_tokens;
        out->accepted_draft_tokens = (size_t)stats.accepted_draft_tokens;
        out->target_steps = (size_t)stats.target_steps;
        m->verification_batches = (size_t)stats.verification_batches;
        m->draft_ms = (double)stats.draft_us/1000;
        m->verification_ms = (double)stats.verification_us/1000;
        m->rollback_ms = (double)stats.rollback_us/1000;
        m->draft_kv_bytes = stats.draft_kv_bytes;
        m->draft_device_kv_bytes = stats.draft_device_kv_bytes;
        m->draft_device_weights_bytes = stats.draft_device_weights_bytes;
    }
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
    nya_llm_sampler_free(&d.sampler);
    nya_generation_response_free(out);
    if (companion_cancelled(&d)) snprintf(error, capacity, "Generation cancelled.");
    return -1;
}
