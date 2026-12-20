#include "placement.h"
#include "fyodor_decode.h"
#include "file.h"
#include "format.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#define MIB UINT64_C(1048576)

typedef struct {
    uint64_t weights, kv, scratch, overhead, reserve, available, total, required;
} budget;

typedef struct {
    budget host, device;
    uint64_t weights, allocated, active, types[32];
    uint32_t local, global, page, gpu_layers;
    int host_ffn;
    const char *problem;
} placement;

#ifdef NYA_ENABLE_CUDA
int nya_cuda_memory_snapshot(uint64_t *available, uint64_t *total);
#endif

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
    if (c->is_assistant || c->expert_count || c->per_layer_embedding_length || c->shared_kv_layers)
        return "FYODOR_SPLIT requires a dense model with independent KV layers.";
    if (c->is_gemma) {
        const char *unsupported = "FYODOR_SPLIT requires the supported dense Gemma 4 31B tensor layout.";
        if (c->block_count!=60 || c->embedding_length!=5376 || c->tokenizer.vocabulary_size!=262144 ||
            c->tensor_count!=833 || c->tensor_alignment!=32 || c->output!=c->token_embedding) return unsupported;
        for (uint32_t i=0; i<c->block_count; ++i) {
            const nya_llm_layer *w = &c->layers[i];
            int local = i%6!=5;
            if (w->sliding_window!=(local?1024u:0u) || w->head_dimension!=(local?256u:512u) ||
                w->kv_head_count!=(local?16u:4u) || w->hidden_length!=21504 || w->head_count!=32 ||
                !w->output_scale || (!local && w->value)) return unsupported;
        }
        for (size_t i=0; i<c->tensor_count; ++i) {
            uint32_t type = c->tensors[i].type;
            if (type!=NYA_LLM_TENSOR_F32 && type!=NYA_LLM_TENSOR_Q4_K && type!=NYA_LLM_TENSOR_Q6_K)
                return unsupported;
        }
    }
    return NULL;
}

static int split_weight(const nya_llm_context *c, placement *p, const nya_llm_tensor *t)
{
    uint32_t first = c->block_count - p->gpu_layers;
    /* The fork materializes a separate output even for a tied token table.
       Each backend with a global layer also needs its own shared RoPE tensor. */
    if (t==c->token_embedding || t==c->output || t==c->output_norm)
        return add(&p->host.weights,t->data_size,t==c->token_embedding && t==c->output ? 2u : 1u);
    if (t==c->layers[c->block_count-1].rope_factors) {
        if (add(&p->device.weights,t->data_size,1)) return -1;
        for (uint32_t i=0; i<first; ++i)
            if (c->layers[i].rope_factors==t) return add(&p->host.weights,t->data_size,1);
        return 0;
    }
    /* Both supported binders validate every block name and shape. Keep the
       FFN norms with the block, overriding just the three projection matrices. */
    if (strncmp(t->name,"blk.",4)) return -1;
    char *end;
    unsigned long i = strtoul(t->name+4,&end,10);
    if (end==t->name+4 || *end!='.' || i>=c->block_count) return -1;
    const nya_llm_layer *w = &c->layers[i];
    int ffn = t==w->feed_forward_gate || t==w->feed_forward_up || t==w->feed_forward_down;
    budget *owner = i<first || (p->host_ffn && ffn) ? &p->host : &p->device;
    return add(&owner->weights,t->data_size,1);
}

/* The optional split keeps a suffix of dense FFNs on device. Only activation
   vectors cross the boundary once the provider has cached those weights. */
int nya_plan_ffn_layers(const nya_llm_context *model, uint32_t *layers, uint64_t *bytes)
{
    const char *value = getenv("NYA_DECODE_FFN_LAYERS");
    *layers = 0;
    *bytes = 0;
    if (!value || !*value || !strcmp(value,"0")) return 0;
    char *end;
    unsigned long count = strtoul(value,&end,10);
    if (*value<'1' || *value>'9' || *end || count>model->block_count ||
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

static int estimate(const nya_llm_context *c, uint32_t n, int device, int companion, placement *p)
{
    budget *h = &p->host, *v = &p->device;
    uint32_t batch = nya_llm_prefill_batch(n), heads = 0;
    uint64_t d = c->embedding_length, q = c->maximum_query_length, hidden = c->maximum_hidden_length;
    uint64_t widths = 2*d + (d>q?d:q) + q + 2*hidden;
    p->page = device || companion ? 0 : nya_llm_page_size();
    if (companion) {
        p->problem = companion_split(c,p);
        if (p->problem) return -1;
        batch = n < 512 ? n : 512;
        const char *setting = getenv("FYODOR_LLAMA_PAGE_SIZE");
        if (setting && *setting && strcmp(setting,"0")) {
            if (!strcmp(setting,"16")) p->page = 16;
            else if (!strcmp(setting,"32")) p->page = 32;
            else if (!strcmp(setting,"64")) p->page = 64;
            else return -1;
        }
    }
    if (!n || p->page == UINT32_MAX) return -1;
    for (size_t i=0; i<c->tensor_count; ++i) {
        const nya_llm_tensor *t = &c->tensors[i];
        if (add(&p->weights,t->data_size,1) || (p->gpu_layers && split_weight(c,p,t))) return -1;
        if (t->type < 32) p->types[t->type] += t->data_size;
    }
    if (!p->gpu_layers) h->weights = p->weights;
    for (uint32_t i=0; i<c->block_count; ++i) {
        const nya_llm_layer *w = &c->layers[i];
        uint32_t window = w->sliding_window;
        if (window) ++p->local;
        else ++p->global;
        if (w->head_count > heads) heads = w->head_count;
        if (w->kv_source != i) continue;
        uint64_t rows = p->page && !companion ? fy_pages_rows(n,window,p->page,batch) : n;
        if (companion) {
            /* Unified=false, one sequence, FP16, llama-kv-cache-iswa.cpp.
               Round the base and the sliding pool to 256 cells separately. */
            rows = ((uint64_t)n+255u)/256u*256u;
            uint64_t limit = (uint64_t)window + 512u;
            if (window && rows > limit) rows = (limit+255u)/256u*256u;
        }
        uint64_t stride = (uint64_t)w->kv_head_count * w->head_dimension;
        if (!rows || stride > UINT64_MAX/8) return -1;
        stride *= companion ? 4u : 8u;
        budget *owner = i >= c->block_count-p->gpu_layers ? v : h;
        if (add(&p->active,window && window<n ? window:n,stride) ||
            add(&p->allocated,rows,stride) || add(&owner->kv,rows,stride)) return -1;
    }
    h->reserve = reserve_bytes();
    if (p->gpu_layers) {
        /* Match scripts/split_budget.mjs. These allowances already include
           scratch, metadata, staging and driver headroom for ubatch 512. */
        v->reserve = h->reserve > 2048*MIB ? h->reserve : 2048*MIB;
        if (h->reserve < 1536*MIB) h->reserve = 1536*MIB;
        return sum_budget(h) || sum_budget(v);
    }
    h->overhead = companion ? 128*MIB : 16*MIB;
    if (add(&h->overhead,c->metadata_end,2) ||
        add(&h->overhead,c->tokenizer.vocabulary_size,64) ||
        add(&h->scratch,widths,4*(1+(uint64_t)batch)) ||
        add(&h->scratch,c->tokenizer.vocabulary_size,16) || add(&h->scratch,n,8)) return -1;
    if (!device && !companion) {
        uint32_t layers;
        if (nya_plan_ffn_layers(c,&layers,&v->weights)) return -1;
        if (layers) {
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

static const char *split_issue(const placement *p)
{
    if (!nya_compute_backend_compiled("cuda")) return "FYODOR_SPLIT requires a CUDA build with live VRAM checks.";
    if (!p->host.total || p->host.available > p->host.total)
        return "FYODOR_SPLIT requires a valid free RAM snapshot.";
    if (!p->device.total || p->device.available > p->device.total)
        return "FYODOR_SPLIT requires live VRAM from a single visible, unmapped CUDA device.";
    if (p->device.required > p->device.available)
        return "Insufficient VRAM for the selected llama-fyodor split, FP16 KV and reserve.";
    if (p->host.required > p->host.available)
        return "Insufficient RAM for the selected llama-fyodor split, FP16 KV and reserve.";
    return NULL;
}

static int admit(const nya_llm_context *c, size_t capacity, int companion, char *error, size_t length)
{
    placement p = {0};
    host_memory(&p.host);
    int device = !companion && strcmp(nya_compute_name(c->compute),"cpu")!=0;
    if (capacity > c->context_length || estimate(c,(uint32_t)capacity,device,companion,&p)) {
        if (error && length) snprintf(error,length,"%s",p.problem ? p.problem : "Cannot size this KV layout safely.");
        return -1;
    }
    if (p.gpu_layers) {
#ifdef NYA_ENABLE_CUDA
        nya_cuda_memory_snapshot(&p.device.available,&p.device.total);
#endif
        const char *issue = split_issue(&p);
        if (issue && error && length) snprintf(error,length,"%s",issue);
        return issue ? -1 : 0;
    }
    budget *h = &p.host;
#ifdef NYA_ENABLE_CUDA
    if (!device && p.device.weights && !nya_cuda_memory_snapshot(&p.device.available,&p.device.total) &&
        p.device.required > p.device.available) {
        if (error && length) snprintf(error,length,"Insufficient VRAM for selected FFN layers and reserve.");
        return -1;
    }
#endif
    /* A GPU plan still owns a host replay buffer. On CPU, include the mapped
       weights as a working set so a cold load cannot force sustained paging. */
    uint64_t peak = h->required - (device ? h->weights : 0);
    if (h->total && peak > h->available) {
        if (error && length) snprintf(error,length,"Insufficient RAM for %zu positions. Estimated %" PRIu64 " MiB including reserve, %" PRIu64 " MiB available.",capacity,peak/MIB,h->available/MIB);
        return -1;
    }
    return 0;
}

int nya_plan_admit(const nya_llm_context *c, size_t capacity, char *error, size_t length)
{
    return admit(c,capacity,0,error,length);
}

int nya_plan_admit_companion(const nya_llm_context *c, size_t capacity, char *error, size_t length)
{
    return admit(c,capacity,1,error,length);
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
    const char *fit = "null", *quant = "Unknown", *kv = getenv("NYA_KV_TYPE");
    if (!compute || !*compute) compute = getenv("NYA_COMPUTE");
    if (!compute || !*compute) compute = "cpu";
    int companion = !strcmp(compute,"llama-fyodor");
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
        if (estimate(c,n,gpu,companion,&p)) {
            nya_llm_free(c);
            snprintf(error,error_capacity,"%s",p.problem ? p.problem : "Invalid page size or memory estimate overflow.");
            return -1;
        }
        static const char *const types[32] = {[0]="F32",[1]="F16",[2]="Q4_0",[8]="Q8_0",[12]="Q4_K",[14]="Q6_K",[30]="BF16"};
        uint64_t largest = 0;
        for (size_t i=0;i<32;i++) if (types[i] && p.types[i]>largest) {
            largest = p.types[i];
            quant = types[i];
        }
        if (p.types[12] && p.types[14]) quant = "Q4_K + Q6_K";
        if (c->is_assistant) {
            supported = 0;
            strcpy(reason,"This is a draft assistant. Pair it with a compatible target.");
        } else if (n > c->context_length) {
            fit = "false";
            strcpy(reason,"Requested capacity exceeds the model context limit.");
        } else if (p.gpu_layers) {
            const char *issue = split_issue(&p);
            fit = issue ? "false" : "true";
            strcpy(reason,issue ? issue : "Estimated split fits. RAM and VRAM reserves include scratch and staging.");
        } else if (!gpu && p.device.weights && !nya_compute_backend_compiled("cuda")) {
            fit = "false";
            strcpy(reason,"Selected FFN split requires a CUDA build.");
        } else if (gpu && nya_llm_page_size()) {
            fit = "false";
            strcpy(reason,"Native paging requires CPU and F32 KV. Disable NYA_PAGE_SIZE for GPU execution.");
        } else if (!companion && kv && *kv && strcmp(kv,"f32")) {
            strcpy(reason,"The active KV format differs. This is an F32 reference estimate only.");
        } else if (gpu && (!cuda || c->expert_count || c->per_layer_embedding_length)) {
            strcpy(reason,"Resident placement for this provider or graph is unverified.");
        } else if (p.device.weights && p.device.total && p.device.required > p.device.available) {
            fit = "false";
            strcpy(reason,"The resident estimate exceeds free VRAM. Preview CPU placement.");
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
    char policy[160] = "";
    if (p.gpu_layers) {
        char layers[16];
        snprintf(layers,sizeof(layers),"%u",p.gpu_layers);
        snprintf(policy,sizeof(policy),"\"split\":\"%s\",\"gpu_layers\":%u,\"ubatch\":512,\"execution\":\"%s\",",
            p.host_ffn ? "host-ffn" : layers,p.gpu_layers,p.host_ffn ? "cuda-attn-cpu-ffn" : "cpu-cuda-layers");
    }
    int used = snprintf(out,length,
        "{\"version\":1,\"ok\":true,\"engine\":\"%s\",\"compute\":\"%s\",%s\"architecture\":\"%s\","
        "\"name\":\"%s\",\"quantization\":\"%s\",\"context_limit\":%u,\"context_length\":%u,"
        "\"local_layers\":%u,\"global_layers\":%u,\"window\":%u,\"page_size\":%u,\"kv_type\":\"%s\","
        "\"file_bytes\":%" PRIu64 ",\"weights_bytes\":%" PRIu64 ",\"kv_bytes\":%" PRIu64
        ",\"active_kv_bytes\":%" PRIu64 ",\"scratch_bytes\":%" PRIu64 ",\"vocabulary\":%u,"
        "\"tensors\":%" PRIu64 ",\"q4_k_bytes\":%" PRIu64 ",\"q6_k_bytes\":%" PRIu64
        ",\"ram\":%s,\"vram\":%s,\"supported\":%s,\"fit\":%s,\"reason\":\"%s%s\"}",
        companion?"llama-fyodor":"nya",p.gpu_layers?"cuda":compute,policy,info.architecture,name,quant,c?c->context_length:0,n,
        p.local,p.global,c?c->sliding_window:0,p.page,companion?"f16":"f32",
        size,p.weights,p.allocated,p.active,p.host.scratch+p.device.scratch,c?c->tokenizer.vocabulary_size:0,
        info.tensor_count,p.types[12],p.types[14],host,device,supported?"true":"false",fit,
        fallback?"Provider unavailable in this build. Showing CPU. ":"",reason);
    nya_llm_free(c);
    if (used < 0 || (size_t)used >= length) {
        snprintf(error,error_capacity,"Plan exceeds response limit.");
        return -1;
    }
    return 0;
}
