#include "placement.h"
#include "companion.h"
#include "fyodor_decode.h"
#include "file.h"
#include "format.h"
#include "turboquant.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#define MIB UINT64_C(1048576)

typedef struct {
    uint64_t weights, kv, scratch, overhead, reserve, available, total, required;
} budget;

typedef struct {
    budget host, device;
    uint64_t weights, allocated, active, inactive_experts, types[32];
    uint64_t draft_weights, draft_kv;
    uint32_t local, global, page, gpu_layers, ffn_layers;
    int host_ffn, cuda_vocab, experts_only;
    const char *problem;
} placement;

#ifdef NYA_ENABLE_CUDA
int nya_cuda_memory_snapshot(uint64_t *available, uint64_t *total);
#endif

int nya_plan_split_available(void)
{
#ifdef NYA_ENABLE_CUDA
    uint64_t available = 0, total = 0;
    return !nya_cuda_memory_snapshot(&available,&total) && total && available <= total;
#else
    return 0;
#endif
}

static void host_memory(budget *b)
{
#ifdef _WIN32
    MEMORYSTATUSEX m = {0};
    m.dwLength = sizeof(m);
    if (GlobalMemoryStatusEx(&m)) {
        b->available = m.ullAvailPhys;
        b->total = m.ullTotalPhys;
    }
#elif defined(__linux__)
    long page = sysconf(_SC_PAGESIZE), pages = sysconf(_SC_PHYS_PAGES);
    FILE *f = fopen("/proc/meminfo","r");
    char line[256];
    if (!f) return;
    while (fgets(line,sizeof(line),f)) {
        uint64_t kb;
        if (sscanf(line,"MemAvailable: %" SCNu64 " kB",&kb) == 1 && kb <= UINT64_MAX/1024 &&
            page > 0 && pages > 0 && (uint64_t)pages <= UINT64_MAX/(uint64_t)page) {
            b->total = (uint64_t)pages * (uint64_t)page;
            b->available = kb * 1024;
            break;
        }
    }
    fclose(f);
#else
    (void)b;
#endif
}

#ifdef _WIN32
typedef struct { size_t first, end; } tensor_pages;

static int page_order(const void *a, const void *b)
{
    size_t x = ((const tensor_pages *)a)->first, y = ((const tensor_pages *)b)->first;
    return (x > y) - (x < y);
}

/* GlobalMemoryStatusEx excludes pages already in this process's working set.
   Count only full pages of actual tensor payload within the live read-only
   mapping. Querying residency does not fault cold weights into memory. */
static uint64_t resident_weights(const nya_llm_context *c, int shared_only)
{
    enum { BATCH = 8192 };
    typedef BOOL (WINAPI *query_fn)(HANDLE, PVOID, DWORD);
    query_fn query;
    HMODULE kernel = GetModuleHandleW(L"kernel32.dll");
    FARPROC address = kernel ? GetProcAddress(kernel, "K32QueryWorkingSetEx") : NULL;
    if (!address || sizeof(query) != sizeof(address) || !c->mapping.data || !c->mapping.mapping_handle ||
        !c->tensor_count || c->tensor_count > SIZE_MAX / sizeof(tensor_pages)) return 0;
    memcpy(&query, &address, sizeof(query));
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    size_t page = info.dwPageSize;
    uintptr_t base = (uintptr_t)c->mapping.data;
    if (!page || base % page || c->mapping.size > UINTPTR_MAX - base) return 0;
    tensor_pages *ranges = malloc(c->tensor_count * sizeof(*ranges));
    PSAPI_WORKING_SET_EX_INFORMATION *batch = malloc(BATCH * sizeof(*batch));
    uint64_t resident = 0;
    if (!ranges || !batch) goto cleanup;
    size_t count = 0;
    for (size_t i = 0; i < c->tensor_count; ++i) {
        const nya_llm_tensor *t = &c->tensors[i];
        /* The cold-expert estimate covers only rank-three expert banks.
           Count resident vectors and matrices separately so that no bank
           receives both a residency credit and an inactive-expert credit. */
        if (shared_only && t->dimension_count >= 3) continue;
        uintptr_t data = (uintptr_t)t->data;
        if (data < base || data - base >= c->mapping.size) continue;
        size_t offset = data - base;
        if (t->data_size > c->mapping.size - offset) continue;
        size_t first = offset / page + (offset % page != 0);
        size_t end = (offset + t->data_size) / page;
        if (first < end) ranges[count++] = (tensor_pages){first, end};
    }
    /* Directory order need not match file order. Never count alias pages twice. */
    qsort(ranges, count, sizeof(*ranges), page_order);
    size_t cursor = 0;
    for (size_t i = 0; i < count; ++i) {
        if (cursor < ranges[i].first) cursor = ranges[i].first;
        while (cursor < ranges[i].end) {
            size_t n = ranges[i].end - cursor;
            if (n > BATCH) n = BATCH;
            for (size_t j = 0; j < n; ++j)
                batch[j].VirtualAddress = c->mapping.data + (cursor + j) * page;
            if (!query(GetCurrentProcess(), batch, (DWORD)(n * sizeof(*batch)))) {
                resident = 0;
                goto cleanup;
            }
            for (size_t j = 0; j < n; ++j)
                if (batch[j].VirtualAttributes.Valid) resident += page;
            cursor += n;
        }
    }
cleanup:
    free(batch);
    free(ranges);
    return resident;
}
#endif

static int add(uint64_t *dst, uint64_t n, uint64_t stride)
{
    if (stride && n > (UINT64_MAX - *dst)/stride) return -1;
    *dst += n * stride;
    return 0;
}

static int sum_budget(budget *b)
{
    b->required = b->weights;
    return add(&b->required,b->kv,1) || add(&b->required,b->scratch,1) ||
           add(&b->required,b->overhead,1) || add(&b->required,b->reserve,1);
}

static uint64_t reserve_bytes(void)
{
    const char *setting = getenv("NYA_RESERVE_MIB");
    if (setting && *setting >= '0' && *setting <= '9') {
        char *end;
        unsigned long n = strtoul(setting,&end,10);
        if (!*end && n <= 65536) return n * MIB;
    }
    return 512 * MIB;
}

/* Only the companion opts into this policy. Metadata and bound tensor roles
   are enough to check the split without loading the fork or touching weights. */
static const char *companion_split(const nya_llm_context *c, placement *p)
{
    const char *value = getenv("FYODOR_SPLIT");
    if (!value || !*value || !strcmp(value,"0")) return NULL;
    const char *page = getenv("FYODOR_LLAMA_PAGE_SIZE"), *batch = getenv("FYODOR_UBATCH");
    if (page && *page && strcmp(page,"0")) return "FYODOR_SPLIT requires FYODOR_LLAMA_PAGE_SIZE=0 or unset.";
    if (batch && *batch && strcmp(batch,"512")) return "FYODOR_SPLIT requires FYODOR_UBATCH=512 or unset.";
    p->host_ffn = !strcmp(value,"host-ffn");
    if (p->host_ffn) p->gpu_layers = c->block_count;
    else {
        char *end;
        unsigned long layers = strtoul(value,&end,10);
        if (*value<'1' || *value>'9' || *end || layers>c->block_count)
            return "Set FYODOR_SPLIT to host-ffn or a positive number of repeating layers up to the model depth.";
        p->gpu_layers = (uint32_t)layers;
    }
    if (c->is_assistant || c->per_layer_embedding_length || c->shared_kv_layers)
        return "FYODOR_SPLIT requires a target with independent KV layers and no per-layer embeddings.";
    /* The 26B A4B host-ffn policy retains both shared and routed experts.
       A numeric suffix places whole expert banks in VRAM. */
    int moe = c->is_gemma && c->block_count==30 && c->embedding_length==2816 &&
        c->tensor_count==658 && c->expert_count==128 && c->experts_used==8;
    if (c->expert_count && !moe)
        return "FYODOR_SPLIT supports MoE only on Gemma 4 26B A4B.";
    if (c->is_gemma) {
        const char *unsupported = "FYODOR_SPLIT requires a supported Gemma 4 12B, 26B A4B or 31B tensor layout.";
        int small = c->block_count==48 && c->embedding_length==3840 && c->tensor_count==667;
        int large = c->block_count==60 && c->embedding_length==5376 && c->tensor_count==833;
        if ((!small && !large && !moe) || c->tokenizer.vocabulary_size!=262144 ||
            c->tensor_alignment!=32 || c->output!=c->token_embedding) return unsupported;
        for (uint32_t i=0; i<c->block_count; ++i) {
            const nya_llm_layer *w = &c->layers[i];
            int local = i%6!=5;
            uint32_t kv_heads = local ? (large?16u:8u) : (large?4u:moe?2u:1u);
            if (w->sliding_window!=(local?1024u:0u) || w->head_dimension!=(local?256u:512u) ||
                w->kv_head_count!=kv_heads || w->head_count!=(large?32u:16u) ||
                w->hidden_length!=(moe?2112u:small?15360u:21504u) ||
                !w->output_scale || (!local && w->value)) return unsupported;
            if (moe && (w->expert_hidden_length!=704 || !w->expert_gate_up || !w->expert_down ||
                        !w->router || !w->router_scale || !w->expert_scale)) return unsupported;
        }
        for (size_t i=0; i<c->tensor_count; ++i) {
            uint32_t type = c->tensors[i].type;
            if (moe && (type==NYA_LLM_TENSOR_Q5_0 || type==NYA_LLM_TENSOR_Q8_0)) continue;
            if (type!=NYA_LLM_TENSOR_F32 && type!=NYA_LLM_TENSOR_Q4_K && type!=NYA_LLM_TENSOR_Q6_K)
                return unsupported;
        }
        const char *vocab = getenv("FYODOR_CUDA_VOCAB");
        p->cuda_vocab = moe && !p->host_ffn && vocab && !strcmp(vocab,"1");
        const char *experts = getenv("FYODOR_CUDA_EXPERTS_ONLY");
        p->experts_only = p->cuda_vocab && p->gpu_layers<c->block_count &&
            experts && !strcmp(experts,"1");
    }
    return NULL;
}

static int split_weight(const nya_llm_context *c, placement *p, const nya_llm_tensor *t)
{
    uint32_t first = c->block_count - p->gpu_layers;
    if (t==c->token_embedding || t==c->output || t==c->output_norm) {
        /* Taffy's CUDA override assigns the tied input and output to the
           same buffer type. The loader reuses that tensor by name. Keep
           the existing conservative host allowance for other policies. */
        if (p->cuda_vocab) return add(&p->device.weights,t->data_size,1);
        return add(&p->host.weights,t->data_size,t==c->token_embedding && t==c->output ? 2u : 1u);
    }
    /* Each backend with a global layer needs its own shared RoPE tensor. */
    if (t==c->layers[c->block_count-1].rope_factors) {
        if (add(&p->device.weights,t->data_size,1)) return -1;
        if (p->experts_only) return 0;
        for (uint32_t i=0; i<first; ++i)
            if (c->layers[i].rope_factors==t) return add(&p->host.weights,t->data_size,1);
        return 0;
    }
    /* Mirror Taffy's host-ffn tensor overrides. FFN norms remain with
       their block. The router and its scales follow the expert banks. */
    if (strncmp(t->name,"blk.",4)) return -1;
    char *end;
    unsigned long i = strtoul(t->name+4,&end,10);
    if (end==t->name+4 || *end!='.' || i>=c->block_count) return -1;
    const nya_llm_layer *w = &c->layers[i];
    /* On this 26B layout the routed experts have one merged gate/up tensor,
       the down tensor and its per-expert scale. The router, shared FFN and
       attention stay on CUDA even before the suffix of complete blocks. */
    if (p->experts_only) {
        int bank = t==w->expert_gate_up || t==w->expert_down || t==w->expert_scale;
        budget *owner = i<first && bank ? &p->host : &p->device;
        return add(&owner->weights,t->data_size,1);
    }
    int ffn = t==w->feed_forward_gate || t==w->feed_forward_up || t==w->feed_forward_down ||
        t==w->router || t==w->router_scale || t==w->expert_scale || t==w->expert_gate_up ||
        t==w->expert_gate || t==w->expert_up || t==w->expert_down;
    budget *owner = i<first || (p->host_ffn && ffn && i<c->block_count-p->ffn_layers) ? &p->host : &p->device;
    return add(&owner->weights,t->data_size,1);
}

/* The optional split keeps a suffix of dense FFNs on device. Only activation
   vectors cross the boundary once the provider has cached those weights. */
int nya_plan_ffn_layers(const nya_llm_context *model, const nya_generation_request *r, uint32_t *layers, uint64_t *bytes)
{
    if (!model || !layers || !bytes) return -1;
    const char *value = getenv("NYA_DECODE_FFN_LAYERS");
    *layers = 0;
    *bytes = 0;
    unsigned long count = 0;
    if (r && r->gpu_ffn_layers_set) count = r->gpu_ffn_layers;
    else if (value && *value && strcmp(value,"0")) {
        char *end;
        count = strtoul(value,&end,10);
        if (*value<'1' || *value>'9' || *end) return -1;
    }
    if (!count) return 0;
    if (!model->layers || count>model->block_count ||
        model->expert_count || model->is_assistant || model->per_layer_embedding_length) return -1;
    *layers = (uint32_t)count;
    for (uint32_t i=model->block_count-*layers; i<model->block_count; ++i) {
        const nya_llm_layer *w = &model->layers[i];
        if (!w->feed_forward_gate || !w->feed_forward_up || !w->feed_forward_down ||
            add(bytes,w->feed_forward_gate->data_size,1) || add(bytes,w->feed_forward_up->data_size,1) ||
            add(bytes,w->feed_forward_down->data_size,1)) return -1;
    }
    return 0;
}

/* Native MoE reads individual mapped slices one token at a time. Budget
   two top-k sets for changing routes, plus up to two 64 KiB page edges per
   slice. All shared weights, scratch, KV and the normal reserve still count.
   The full model remains mapped and is reported as the preferred budget. */
static uint64_t inactive_expert_bytes(const nya_llm_context *c)
{
    if (!c->is_gemma || !c->mapping.data || !c->experts_used ||
        c->experts_used > c->expert_count / 2) return 0;
    uint64_t used = (uint64_t)c->experts_used * 2, inactive = 0;
    for (uint32_t i = 0; i < c->block_count; ++i) {
        const nya_llm_layer *w = &c->layers[i];
        const nya_llm_tensor *banks[] = {
            w->expert_gate_up, w->expert_gate, w->expert_up, w->expert_down
        };
        for (size_t j = 0; j < sizeof(banks) / sizeof(banks[0]); ++j) {
            const nya_llm_tensor *t = banks[j];
            if (!t) continue;
            if (t->dimension_count != 3 || t->dimensions[2] != c->expert_count ||
                t->data_size % c->expert_count) return 0;
            uint64_t cold = (t->data_size / c->expert_count) * (c->expert_count - used);
            uint64_t edges = used * 2 * 65536;
            if (cold > edges && add(&inactive, cold - edges, 1)) return 0;
        }
    }
    return inactive;
}

/* The quantized cache owns F32 Hadamard matrices even when an assistant
   shares its target's token storage. Budget the per-layer upper bound. */
static int rotation_bytes(uint32_t dimension, uint64_t *bytes)
{
    const char *disable = getenv("LLAMA_ATTN_ROT_DISABLE");
    *bytes = 0;
    if (dimension%64 || (disable && atoi(disable))) return 0;
    uint64_t width = dimension & (0u-dimension);
    *bytes = 4u*64u*64u;
    return add(bytes,width,width*4u);
}

static int estimate_model(const nya_llm_context *c, uint32_t n, int device, int companion,
    const nya_generation_request *r, placement *p, int cpu_draft)
{
    const char *kv = companion ? nya_companion_kv(r) : r && r->kv_type ? r->kv_type : getenv("NYA_KV_TYPE");
    int compressed = !companion && kv && *kv && strcmp(kv,"f32");
    if (compressed && (!nya_generation_kv_type_valid(kv) || device || nya_llm_page_size())) {
        p->problem = "Compressed KV requires native CPU execution with paging disabled.";
        return -1;
    }
    if (device && r && r->gpu_ffn_layers_set && r->gpu_ffn_layers) {
        p->problem = "FFN offloading requires a native CPU target.";
        return -1;
    }
    budget *h = &p->host, *v = &p->device;
    uint32_t batch = nya_llm_prefill_batch(n), heads = 0;
    uint64_t ffn_bytes = 0;
    uint64_t d = c->embedding_length, q = c->maximum_query_length, hidden = c->maximum_hidden_length;
    uint64_t widths = 2*d + (d>q?d:q) + q + 2*hidden;
    p->page = device || companion ? 0 : nya_llm_page_size();
    if (companion) {
        if (!cpu_draft) p->problem = companion_split(c,p);
        if (p->problem) return -1;
        batch = r && r->taffy_batch ? r->taffy_batch : 512;
        if (r && r->draft_model) {
            uint32_t verify = (uint32_t)(r->speculative_tokens ? r->speculative_tokens : 4) + 1;
            if (verify > batch) batch = verify;
        }
        if (batch > n) batch = n;
        if (r && r->gpu_ffn_layers) {
            if (p->gpu_layers && !p->host_ffn) {
                p->problem = "Choose host-ffn or CPU attention before selecting a separate Taffy FFN suffix.";
                return -1;
            }
            if (c->block_count>256 || nya_plan_ffn_layers(c,r,&p->ffn_layers,&ffn_bytes) ||
                p->ffn_layers!=r->gpu_ffn_layers) {
                p->problem = "Choose a valid FFN suffix on a dense model with at most 256 layers.";
                return -1;
            }
        }
        const char *setting = getenv("FYODOR_LLAMA_PAGE_SIZE");
        if (setting && *setting && strcmp(setting,"0")) {
            if (!strcmp(setting,"16")) p->page = 16;
            else if (!strcmp(setting,"32")) p->page = 32;
            else if (!strcmp(setting,"64")) p->page = 64;
            else return -1;
            if (p->ffn_layers || strcmp(kv,"f16")) {
                p->problem = "Taffy paging requires CPU F16 KV. Unset FYODOR_LLAMA_PAGE_SIZE to use this configuration.";
                return -1;
            }
        }
    }
    if (!n || p->page == UINT32_MAX) return -1;
    for (size_t i=0; i<c->tensor_count; ++i) {
        const nya_llm_tensor *t = &c->tensors[i];
        if (add(&p->weights,t->data_size,1) || (p->gpu_layers && split_weight(c,p,t))) return -1;
        if (t->type < 32) p->types[t->type] += t->data_size;
    }
    if (!p->gpu_layers) {
        if (ffn_bytes > p->weights) return -1;
        h->weights = p->weights - ffn_bytes;
        v->weights = ffn_bytes;
    }
    if (!companion && !device && c->expert_count) {
        p->inactive_experts = inactive_expert_bytes(c);
        if (p->inactive_experts > h->weights) return -1;
    }
    for (uint32_t i=0; i<c->block_count; ++i) {
        const nya_llm_layer *w = &c->layers[i];
        uint32_t window = w->sliding_window;
        if (window) ++p->local;
        else ++p->global;
        if (w->head_count > heads) heads = w->head_count;
        if (w->kv_source != i) continue;
        uint64_t rows = p->page && !companion ? fy_pages_rows(n,window,p->page,batch) : n;
        if (companion) {
            /* Unified=false, one sequence, llama-kv-cache-iswa.cpp.
               Round the base and the sliding pool to 256 cells separately. */
            rows = ((uint64_t)n+255u)/256u*256u;
            uint64_t limit = (uint64_t)window + batch;
            if (window && rows > limit) rows = (limit+255u)/256u*256u;
        }
        uint64_t stride = (uint64_t)w->kv_head_count * w->head_dimension;
        if (!rows || stride > UINT64_MAX/8) return -1;
        budget *owner = p->experts_only || i >= c->block_count-p->gpu_layers ? v : h;
        if (companion && !strncmp(kv,"turboquant",10)) {
            unsigned bits = !strcmp(kv,"turboquant3") ? 3u : 4u;
            /* Packed attention is on one device for the entire sequence,
               including CPU-weight layers in a numeric CUDA split. */
            budget *packed = p->gpu_layers ? v : h;
            size_t bytes;
            if (!p->gpu_layers)
                bytes = nya_turboquant_required_bytes(w->head_dimension,w->kv_head_count,n,bits);
            else if (nya_turboquant_cuda_fast_enabled(w->head_dimension,bits))
                bytes = nya_turboquant_fast_device_bytes(w->head_dimension,w->kv_head_count,n,bits);
            else
                bytes = nya_turboquant_device_bytes(w->head_dimension,w->kv_head_count,n,bits);
            if (!bytes || p->page || add(&packed->kv,bytes,1) ||
                add(&p->allocated,bytes,1) || add(&p->active,bytes,1)) {
                p->problem = "Taffy TurboQuant needs paging disabled and head widths of 32 to 512.";
                return -1;
            }
            continue;
        }
        if (companion && (!strcmp(kv,"q8_0") || !strcmp(kv,"q4_0"))) {
            if (w->head_dimension%32) {
                p->problem = "Taffy quantized KV requires head dimensions divisible by 32.";
                return -1;
            }
            stride = stride/32u * (!strcmp(kv,"q8_0") ? 68u : 36u);
            uint64_t rotations;
            if (rotation_bytes(w->head_dimension,&rotations) || add(&p->allocated,rotations,1) ||
                add(&owner->kv,rotations,1)) return -1;
        } else stride *= companion && !strcmp(kv,"f16") ? 4u : 8u;
        if (compressed) {
            size_t bytes = nya_llm_kv_bytes(w->head_dimension, w->kv_head_count, (size_t)rows, kv);
            size_t active = window && window < n ?
                nya_llm_kv_bytes(w->head_dimension, w->kv_head_count, window, kv) : bytes;
            if (!bytes || !active || add(&p->active,active,1) ||
                add(&p->allocated,bytes,1) || add(&owner->kv,bytes,1)) {
                p->problem = "Unsupported KV dimensions or compressed cache size overflow.";
                return -1;
            }
            continue;
        }
        if (add(&p->active,window && window<n ? window:n,stride) ||
            add(&p->allocated,rows,stride) || add(&owner->kv,rows,stride)) return -1;
    }
    h->reserve = reserve_bytes();
    if (p->gpu_layers || (companion && p->ffn_layers)) {
        /* Match scripts/split_budget.mjs. These allowances already include
           scratch, metadata, staging and driver headroom for ubatch 512. */
        v->reserve = h->reserve > 2048*MIB ? h->reserve : 2048*MIB;
        if (h->reserve < 1536*MIB) h->reserve = 1536*MIB;
        if (p->gpu_layers && !strncmp(kv,"turboquant",10) && add(&v->scratch,16,MIB)) return -1;
        if (batch>512 && (add(&v->scratch,widths,4u*(batch-512)) ||
                          add(&h->scratch,widths,4u*(batch-512)))) return -1;
        return sum_budget(h) || sum_budget(v);
    }
    h->overhead = companion ? 128*MIB : 16*MIB;
    if (add(&h->overhead,c->metadata_end,2) ||
        add(&h->overhead,c->tokenizer.vocabulary_size,64) ||
        add(&h->scratch,widths,4*(1+(uint64_t)batch)) ||
        add(&h->scratch,c->tokenizer.vocabulary_size,16) || add(&h->scratch,n,8)) return -1;
    if (!companion) {
        if (nya_plan_ffn_layers(c,r,&p->ffn_layers,&v->weights)) {
            p->problem = "Choose at most the target depth in FFN layers on a dense non-PLE model.";
            return -1;
        }
        if (p->ffn_layers) {
            if (device) {
                p->problem = "FFN offloading requires a native CPU target.";
                return -1;
            }
            v->reserve = h->reserve;
            v->overhead = 64*MIB;
            if (add(&v->scratch,d+hidden,8)) return -1;
        }
    }
    if (device) {
        /* Resident sessions also keep a host replay allocation. The mapping is
           file-backed. Count it on the host for the CPU fallback peak. */
        uint32_t tile = n < 512 ? n : 512;
        v->weights = h->weights;
        v->kv = h->kv;
        v->overhead = 64*MIB;
        v->reserve = h->reserve;
        if (v->available/10 > v->reserve) v->reserve = v->available/10;
        if (add(&v->scratch,widths,4*tile) || add(&v->scratch,c->tokenizer.vocabulary_size,16) ||
            add(&v->scratch,(uint64_t)heads*n,4*tile)) return -1;
    }
    return sum_budget(h) || sum_budget(v);
}

/* Count the target and draft in one admission decision. A Gemma assistant
   shares target KV and may own separate rotation matrices. An ordinary
   draft owns an independent CPU cache, even with CUDA target attention. */
static int estimate(const nya_llm_context *c, uint32_t n, int device, int companion,
    const nya_generation_request *r, placement *p)
{
    if (estimate_model(c,n,device,companion,r,p,0)) return -1;
    if (!companion || !r || !r->draft_model) return 0;
    const nya_llm_context *draft = r->draft_model->generation_context;
    if (!draft || !r->draft_model->draft_supported || n > draft->context_length) {
        p->problem = "Check the draft model and its context limit.";
        return -1;
    }
    size_t window = r->speculative_tokens ? r->speculative_tokens : 4;
    if (window>32) return -1;
    uint64_t rows = window+1;
    /* Logits for all verification positions, plus the hidden states used by MTP. */
    if (add(&p->host.scratch,c->tokenizer.vocabulary_size,rows*4) ||
        add(&p->host.scratch,c->embedding_length,rows*4)) return -1;
    if (draft->is_assistant) {
        budget *owner = p->gpu_layers ? &p->device : &p->host;
        const char *type = nya_companion_kv(r);
        /* The companion binds local/global KV through the last two layers,
           including aliases of earlier owners on shared-tail Gemma models. */
        if (c->block_count < 2 || c->sliding_window != draft->sliding_window) {
            p->problem = "Taffy MTP needs a matching Gemma 4 attention window.";
            return -1;
        }
        for (uint32_t i=0; i<draft->block_count; ++i) {
            const nya_llm_layer *w = &draft->layers[i];
            const nya_llm_layer *alias = &c->layers[c->block_count - (w->sliding_window ? 2 : 1)];
            uint32_t source = alias->kv_source;
            if (source >= c->block_count || c->layers[source].kv_source != source ||
                alias->sliding_window != w->sliding_window || c->layers[source].sliding_window != w->sliding_window ||
                c->layers[source].head_dimension != w->head_dimension ||
                c->layers[source].kv_head_count != w->kv_head_count) {
                p->problem = "Taffy MTP needs compatible local and global KV layers at the end of the target.";
                return -1;
            }
            if (!strcmp(type,"q8_0") || !strcmp(type,"q4_0")) {
                uint64_t rotations;
                budget *where = p->experts_only || source >= c->block_count-p->gpu_layers ? &p->device : &p->host;
                if (rotation_bytes(w->head_dimension,&rotations) || add(&p->draft_kv,rotations,1) ||
                    add(&where->kv,rotations,1)) return -1;
            }
        }
        for (size_t i=0; i<draft->tensor_count; ++i)
            if (add(&p->draft_weights,draft->tensors[i].data_size,1)) return -1;
        if (add(&owner->weights,p->draft_weights,1) ||
            add(&owner->scratch,draft->tokenizer.vocabulary_size,16) ||
            add(&owner->scratch,draft->maximum_hidden_length,8*rows) ||
            add(&p->host.overhead,draft->metadata_end,2)) return -1;
    } else {
        nya_generation_request other = {0};
        const char *type = nya_companion_kv(r);
        other.kv_type = !strncmp(type,"turboquant",10) ? "f16" : type;
        other.taffy_batch = r->taffy_batch && r->taffy_batch < rows ? (uint32_t)rows : r->taffy_batch;
        placement d = {0};
        if (estimate_model(draft,n,0,1,&other,&d,1)) {
            p->problem = d.problem ? d.problem : "Cannot size the draft model.";
            return -1;
        }
        p->draft_weights = d.host.weights;
        p->draft_kv = d.host.kv;
        if (add(&p->host.weights,d.host.weights,1) || add(&p->host.kv,d.host.kv,1) ||
            add(&p->host.scratch,d.host.scratch,1) || add(&p->host.overhead,d.host.overhead,1)) return -1;
    }
    return sum_budget(&p->host) || sum_budget(&p->device);
}

static const char *split_issue(const placement *p)
{
    if (!nya_compute_backend_compiled("cuda")) return "FYODOR_SPLIT requires a CUDA build with live VRAM checks.";
    if (!p->host.total || p->host.available > p->host.total)
        return "FYODOR_SPLIT requires a valid free RAM snapshot.";
    if (!p->device.total || p->device.available > p->device.total)
        return "FYODOR_SPLIT requires live VRAM from a single visible, unmapped CUDA device.";
    if (p->device.required > p->device.available)
        return "Insufficient VRAM for the selected Taffy split, cache and reserve.";
    if (p->host.required > p->host.available)
        return "Insufficient RAM for the selected Taffy split, cache and reserve.";
    return NULL;
}

/* Match CUDA/cuda.c cache_limit and CUDA/assisted_ffn.inc. The cache cap
   covers matrices and the input/output buffers. The planner's extra driver
   allowance and reserve count against free VRAM, outside that cache cap. */
static const char *ffn_issue(placement *p)
{
    if (!p->ffn_layers) return NULL;
    if (!nya_compute_backend_compiled("cuda")) return "Selected FFN split requires a CUDA build.";
    budget *v = &p->device;
    uint64_t reserve = v->available / 10;
    if (reserve < 256*MIB) reserve = 256*MIB;
    if (v->reserve < reserve) v->reserve = reserve;
    if (sum_budget(v)) return "FFN device memory estimate exceeds supported limits.";
    const char *value = getenv("NYA_CUDA_MEMORY_MIB");
    if (value) {
        char *end;
        unsigned long long mib = strtoull(value, &end, 10);
        if (*value < '0' || *value > '9' || *end || mib > SIZE_MAX/MIB)
            return "NYA_CUDA_MEMORY_MIB must be a nonnegative integer within the device address range.";
        if (v->weights + v->scratch > mib*MIB)
            return "Selected FFN weights and scratch exceed NYA_CUDA_MEMORY_MIB.";
    }
    if (v->total && v->required > v->available)
        return "Insufficient VRAM for selected FFN layers, scratch and reserve.";
    return NULL;
}

static int admit(const nya_llm_context *c, size_t capacity, int companion, const nya_generation_request *r, char *error, size_t length)
{
    if (!c || !c->layers || !c->block_count || (c->tensor_count && !c->tensors)) {
        if (error && length) snprintf(error,length,"A bound model is required for placement.");
        return -1;
    }
    placement p = {0};
    host_memory(&p.host);
    int device = !companion && strcmp(nya_compute_name(c->compute),"cpu")!=0;
    if (capacity > c->context_length || estimate(c,(uint32_t)capacity,device,companion,r,&p)) {
        if (error && length) snprintf(error,length,"%s",p.problem ? p.problem : "Cannot size this KV layout safely.");
        return -1;
    }
    if (p.gpu_layers || p.ffn_layers) {
#ifdef NYA_ENABLE_CUDA
        nya_cuda_memory_snapshot(&p.device.available,&p.device.total);
#endif
        const char *issue = companion ? split_issue(&p) : ffn_issue(&p);
        if (issue && error && length) snprintf(error,length,"%s",issue);
        if (issue) return -1;
        if (companion) return 0;
    }
    budget *h = &p.host;
    /* A GPU plan still owns a host replay buffer. On CPU, include the mapped
       weights as a working set so a cold load cannot force sustained paging. */
    uint64_t peak = h->required - (device ? h->weights : p.inactive_experts);
#ifdef _WIN32
    /* Admission for an already-loaded CPU model can differ from a cold file
       preview. Never discount KV, scratch, reserve or another model's mapping. */
    if (!device && !companion && h->total && peak > h->available && h->required - h->weights <= h->available) {
        uint64_t resident = resident_weights(c, p.inactive_experts != 0);
        if (resident <= h->weights - p.inactive_experts) peak -= resident;
    }
#endif
    if (h->total && peak > h->available) {
        if (error && length) snprintf(error,length,"Insufficient RAM for %zu positions. Estimated %" PRIu64 " MiB including reserve, %" PRIu64 " MiB available.",capacity,peak/MIB,h->available/MIB);
        return -1;
    }
    return 0;
}

int nya_plan_admit(const nya_llm_context *c, size_t capacity, char *error, size_t length)
{
    return admit(c,capacity,0,NULL,error,length);
}

int nya_plan_admit_request(const nya_llm_context *c, size_t capacity,
    const nya_generation_request *r, char *error, size_t length)
{
    return admit(c,capacity,0,r,error,length);
}

int nya_plan_admit_companion(const nya_llm_context *c, size_t capacity,
    const nya_generation_request *r, char *error, size_t length)
{
    return admit(c,capacity,1,r,error,length);
}

static void memory_json(char out[512], const budget *b)
{
    char available[32] = "null", total[32] = "null";
    if (b->total) {
        snprintf(total,sizeof(total),"%" PRIu64,b->total);
        snprintf(available,sizeof(available),"%" PRIu64,b->available);
    }
    snprintf(out,512,"{\"weights\":%" PRIu64 ",\"kv\":%" PRIu64 ",\"scratch\":%" PRIu64
        ",\"overhead\":%" PRIu64 ",\"reserve\":%" PRIu64 ",\"free\":%s,\"total\":%s,\"required\":%" PRIu64 "}",
        b->weights,b->kv,b->scratch,b->overhead,b->reserve,available,total,b->required);
}

/* Keep parser diagnostics and display names out of JSON syntax. */
static void printable(char *text)
{
    for (; *text; ++text) if ((unsigned char)*text < 32 || (unsigned char)*text > 126 ||
        *text == '"' || *text == '\\') *text = '?';
}

int nya_plan_json(const char *path, uint32_t n, const char *compute,
    char *out, size_t length, char *error, size_t error_capacity)
{
    return nya_plan_json_request(path,n,compute,NULL,NULL,out,length,error,error_capacity);
}

int nya_plan_json_request(const char *path, uint32_t n, const char *compute,
    const nya_generation_request *r, const char *fallback_reason,
    char *out, size_t length, char *error, size_t error_capacity)
{
    if (!error) error_capacity = 0;
    if (!path || !*path || !out || !length) {
        if (error_capacity) snprintf(error,error_capacity,"A model path and output buffer are required.");
        return -1;
    }
    nya_format_info info;
    uint64_t size;
    FILE *file = nya_file_open_read(path);
    int bad = !file || nya_file_regular_size(file,&size);
    if (file) fclose(file);
    if (bad || nya_format_inspect(path,size,&info) != NYA_FORMAT_OK || info.format != NYA_FORMAT_GGUF) {
        snprintf(error,error_capacity,"Choose a readable, structurally valid GGUF file.");
        return -1;
    }
    placement p = {0};
    host_memory(&p.host);
#ifdef NYA_ENABLE_CUDA
    nya_cuda_memory_snapshot(&p.device.available,&p.device.total);
#endif
    char reason[512] = "", host[512], device[512];
    if (!compute || !*compute) compute = getenv("NYA_COMPUTE");
    if (!compute || !*compute) compute = "cpu";
    int companion = nya_companion_engine(compute);
    const char *fit = "null", *quant = "Unknown";
    const char *kv = companion ? nya_companion_kv(r) : r && r->kv_type ? r->kv_type : getenv("NYA_KV_TYPE");
    if (!kv || !*kv) kv = "f32";
    if (!nya_generation_kv_type_valid(kv)) {
        snprintf(error,error_capacity,"Unknown KV format.");
        return -1;
    }
    if (r && r->gpu_ffn_layers_set && r->gpu_ffn_layers && strcmp(compute,"cpu") && !nya_companion_engine(compute)) {
        snprintf(error,error_capacity,"FFN offloading requires a native CPU target.");
        return -1;
    }
    if (companion) compute = "cpu";
    int fallback = !nya_compute_backend_compiled(compute);
    if (fallback) compute = "cpu";
    int gpu = strcmp(compute,"cpu") != 0;
    int cuda = !strcmp(compute,"cuda");
    if (gpu && !cuda) p.device.total = p.device.available = 0;
    nya_llm_context *c = NULL;
    int supported = !nya_llm_inspect(path,size,&c,reason,sizeof(reason));
    if (supported) {
        if (!n) n = c->context_length < 4096 ? c->context_length : 4096;
        if (companion && r && r->draft_model &&
            nya_llm_validate_draft(c,r->draft_model->generation_context,NULL,error,error_capacity)) {
            nya_llm_free(c);
            return -1;
        }
        if (estimate(c,n,gpu,companion,r,&p)) {
            nya_llm_free(c);
            snprintf(error,error_capacity,"%s",p.problem ? p.problem : "Invalid page size or memory estimate overflow.");
            return -1;
        }
        static const char *const types[32] = {[0]="F32",[1]="F16",[2]="Q4_0",[6]="Q5_0",[8]="Q8_0",[12]="Q4_K",[14]="Q6_K",[30]="BF16"};
        uint64_t largest = 0;
        for (size_t i=0;i<32;i++) if (types[i] && p.types[i]>largest) {
            largest = p.types[i];
            quant = types[i];
        }
        if (p.types[12] && p.types[14]) quant = p.types[6] ? "Q4_K + Q5_0 + Q6_K" : "Q4_K + Q6_K";
        const char *ffn_problem = companion ? NULL : ffn_issue(&p);
        if (c->is_assistant) {
            supported = 0;
            strcpy(reason,"This is a draft assistant. Pair it with a compatible target.");
        } else if (n > c->context_length) {
            fit = "false";
            strcpy(reason,"Requested capacity exceeds the model context limit.");
        } else if (p.gpu_layers || (companion && p.ffn_layers)) {
            const char *issue = split_issue(&p);
            fit = issue ? "false" : "true";
            strcpy(reason,issue ? issue : "Estimated split fits. RAM and VRAM reserves include scratch and staging.");
        } else if (ffn_problem) {
            fit = "false";
            strcpy(reason,ffn_problem);
        } else if (gpu && nya_llm_page_size()) {
            fit = "false";
            strcpy(reason,"Native paging requires CPU and F32 KV. Disable NYA_PAGE_SIZE for GPU execution.");
        } else if (gpu && (!cuda || c->expert_count || c->per_layer_embedding_length)) {
            strcpy(reason,"Resident placement for this provider or graph is unverified.");
        } else if (p.device.weights && p.device.total && p.device.required > p.device.available) {
            fit = "false";
            strcpy(reason,"The resident estimate exceeds free VRAM. Preview CPU placement.");
        } else if (p.inactive_experts && p.host.total && p.host.required > p.host.available &&
                   p.host.required - p.inactive_experts <= p.host.available) {
            snprintf(reason,sizeof(reason),"The full model exceeds free RAM. CPU routing can use memory-mapped experts (estimated %" PRIu64 " MiB working set). Disk reads may slow generation.",
                     (p.host.required - p.inactive_experts - 1) / MIB + 1);
        } else if (p.host.total && p.host.required > p.host.available) {
            fit = "false";
            strcpy(reason,"The estimated working set exceeds free RAM. Free memory or preview a smaller capacity.");
        } else if (!p.host.total || (p.device.weights && !p.device.total)) {
            strcpy(reason,"Live memory is unavailable. Check available capacity before running.");
        } else {
            fit = "true";
            strcpy(reason,"Estimated to fit with reserve. Actual allocation depends on the request.");
        }
    }
    if (!*reason) strcpy(reason,"No native generation provider for this architecture.");
    printable(reason);
    printable(info.architecture);
    memory_json(host,&p.host);
    memory_json(device,&p.device);
    const char *base = path;
    for (const char *s = path; *s; ++s) if (*s == '/' || *s == '\\') base = s+1;
    /* The input path is UTF-8. Avoid splitting a code point on long names. */
    char name[1024];
    size_t bytes = strlen(base);
    if (bytes >= sizeof(name)) {
        bytes = sizeof(name)-1;
        while (bytes && ((unsigned char)base[bytes] & 0xc0) == 0x80) --bytes;
    }
    for (size_t i=0;i<bytes;++i) {
        char ch = base[i];
        name[i] = (unsigned char)ch<32 || ch=='"' || ch=='\\' ? '?' : ch;
    }
    name[bytes] = '\0';
    char policy[192] = "", delegation[240] = "";
    /* These reasons are closed, static strings from nya_companion_fallback. */
    if (fallback_reason)
        snprintf(delegation,sizeof(delegation),"\"requested_engine\":\"taffy\",\"fallback_reason\":\"%s\",",fallback_reason);
    else if (companion && r && r->draft_model && r->draft_model->generation_context) {
        const nya_llm_context *draft = r->draft_model->generation_context;
        snprintf(delegation,sizeof(delegation),"\"draft_mode\":\"%s\",\"draft_weights_bytes\":%" PRIu64
            ",\"draft_kv_bytes\":%" PRIu64 ",",draft->is_assistant?"mtp":"draft",p.draft_weights,p.draft_kv);
    }
    if (p.ffn_layers)
        snprintf(policy,sizeof(policy),"\"gpu_ffn_layers\":%u,\"execution\":\"cpu-cuda-ffn\",",p.ffn_layers);
    if (p.gpu_layers) {
        char layers[16];
        snprintf(layers,sizeof(layers),"%u",p.gpu_layers);
        snprintf(policy,sizeof(policy),"\"split\":\"%s\",\"gpu_layers\":%u,\"gpu_ffn_layers\":%u,\"ubatch\":%u,\"execution\":\"%s\",",
            p.host_ffn ? "host-ffn" : layers,p.gpu_layers,p.ffn_layers,r && r->taffy_batch ? r->taffy_batch : 512,
            p.host_ffn ? p.ffn_layers ? "cuda-attn-split-ffn" : "cuda-attn-cpu-ffn" : "cpu-cuda-layers");
    }
    int used = snprintf(out,length,
        "{\"version\":1,\"ok\":true,\"engine\":\"%s\",\"compute\":\"%s\",%s%s\"architecture\":\"%s\","
        "\"name\":\"%s\",\"quantization\":\"%s\",\"context_limit\":%u,\"context_length\":%u,"
        "\"local_layers\":%u,\"global_layers\":%u,\"window\":%u,\"page_size\":%u,\"kv_type\":\"%s\","
        "\"file_bytes\":%" PRIu64 ",\"weights_bytes\":%" PRIu64 ",\"kv_bytes\":%" PRIu64
        ",\"active_kv_bytes\":%" PRIu64 ",\"scratch_bytes\":%" PRIu64 ",\"vocabulary\":%u,"
        "\"tensors\":%" PRIu64 ",\"q4_k_bytes\":%" PRIu64 ",\"q6_k_bytes\":%" PRIu64
        ",\"q5_0_bytes\":%" PRIu64 ",\"ram_working_set_bytes\":%" PRIu64
        ",\"ram\":%s,\"vram\":%s,\"supported\":%s,\"fit\":%s,\"reason\":\"%s%s\"}",
        companion?NYA_TAFFY_ENGINE:"nya",p.gpu_layers?"cuda":compute,policy,delegation,info.architecture,name,quant,c?c->context_length:0,n,
        p.local,p.global,c?c->sliding_window:0,p.page,kv,
        size,p.weights,p.allocated,p.active,p.host.scratch+p.device.scratch,c?c->tokenizer.vocabulary_size:0,
        info.tensor_count,p.types[12],p.types[14],p.types[6],p.host.required-p.inactive_experts,host,device,supported?"true":"false",fit,
        fallback?"Provider unavailable in this build. Showing CPU. ":"",reason);
    nya_llm_free(c);
    if (used < 0 || (size_t)used >= length) {
        snprintf(error,error_capacity,"Plan exceeds response limit.");
        return -1;
    }
    return 0;
}
