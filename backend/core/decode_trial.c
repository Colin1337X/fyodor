/* Same greedy timing boundary for the native and optional llama.cpp drivers.
   stdin contains decimal model token IDs, including BOS and the chat template. */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
#ifdef FY_LLAMA
#include "llama.h"
#ifdef FY_SPLIT
#include "ggml-backend.h"
static ggml_backend_dev_t gpu;
static size_t vram0, vram1, vram2;
static uint32_t gpu_layers, ubatch;
static uint32_t rounds_left;
static int host_ffn;
#ifdef FY_FORK
#include "fyodor_companion.h"
extern int32_t llama_fyodor_split_stats(const struct llama_context *, fy_companion_split_result *);
#endif
static struct llama_model_tensor_buft_override overrides[2];
static void split_log(enum ggml_log_level level, const char *text, void *data)
{
    (void)data;
    if (level!=GGML_LOG_LEVEL_DEBUG || strstr(text,"assigned to device") ||
        strstr(text,"buffer type overridden")) fputs(text,stderr);
}

static size_t free_vram(void)
{
    size_t available=0,total=0;
    ggml_backend_dev_memory(gpu,&available,&total);
    return available;
}

static int split_options(struct llama_model_params *mp)
{
    gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu || strncmp(ggml_backend_dev_name(gpu),"CUDA",4)) return -1;
    vram0 = free_vram();
    const char *plan=getenv("FYODOR_SPLIT");
    const char *batch_env=getenv("FYODOR_UBATCH");
    char *end;
    long size=batch_env ? strtol(batch_env,&end,10):512;
    if ((batch_env && *end) || (size!=128 && size!=256 && size!=512 && size!=1024)) return -1;
    ubatch=(uint32_t)size;
    if (!plan) return -1;
    host_ffn = !strcmp(plan,"host-ffn");
    long layers=host_ffn ? 0 : strtol(plan,&end,10);
    if (!host_ffn && (*end || *plan<'1' || *plan>'9' || layers<1 || layers>256)) return -1;
    gpu_layers=(uint32_t)layers;
    /* The output slot counts as a layer. The tied output stays on CPU
       with the token table. No second device copy of the vocabulary. */
    mp->n_gpu_layers=host_ffn ? -1 : (int32_t)layers+1;
    mp->load_mode=LLAMA_LOAD_MODE_NONE;
    mp->no_host=true;
    overrides[0].pattern=host_ffn ?
        "^(token_embd|output|output_norm|blk\\.[0-9]+\\.ffn_(gate|up|down))\\.weight$" :
        "^(token_embd|output|output_norm)\\.weight$";
    overrides[0].buft=ggml_backend_cpu_buffer_type();
    mp->tensor_buft_overrides=overrides;
    fprintf(stderr,"FY_SPLIT device=%s free=%zu policy=%s ubatch=%u\n",
        ggml_backend_dev_name(gpu),vram0,plan,ubatch);
    return 0;
}
#endif
#ifdef FY_FORK
extern uint32_t llama_fyodor_abi(void);
extern uint64_t llama_fyodor_heads(void);
#endif
#else
#include "llm_internal.h"
#include "file.h"
#endif

#define MAX_INPUT 65536u
#define MAX_OUTPUT 512u

static double seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER now, freq;
    if (!QueryPerformanceFrequency(&freq) || !QueryPerformanceCounter(&now)) return -1;
    return (double)now.QuadPart/(double)freq.QuadPart;
#else
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) return -1;
    return (double)t.tv_sec + (double)t.tv_nsec*1e-9;
#endif
}

static void memory(void)
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS m = {0};
    if (GetProcessMemoryInfo(GetCurrentProcess(),&m,sizeof(m)))
        printf(",\"peak_rss_bytes\":%zu,\"page_faults\":%lu",(size_t)m.PeakWorkingSetSize,m.PageFaultCount);
#elif defined(__linux__)
    struct rusage m;
    if (!getrusage(RUSAGE_SELF,&m))
        printf(",\"peak_rss_bytes\":%ld,\"page_faults\":%ld",m.ru_maxrss*1024,m.ru_minflt+m.ru_majflt);
#endif
}

static uint32_t vocabulary;
static uint32_t ids[MAX_INPUT], generated[MAX_OUTPUT+1];
static double gaps[MAX_OUTPUT];
static const char *engine, *execution, *kv;
static uint64_t calls, device_kv, device_weights, device_scratch;
static uint64_t ffn_calls;
#ifdef FY_LLAMA
static struct llama_model *model;
static struct llama_context *context;
#ifndef FY_LLAMA_10809
static struct llama_batch_ext *batch;
#endif
static uint32_t position;

static int open_model(const char *path, uint32_t capacity)
{
#ifdef FY_FORK
    if (llama_fyodor_abi()!=1) return -1;
    engine = "llama-fyodor";
#else
    engine = "llama-stock";
#endif
#ifdef FY_LLAMA_10809
    engine = "llama-b10809";
    const char *plugins=getenv("FYODOR_GGML_PLUGINS");
    if (plugins && *plugins) ggml_backend_load_all_from_path(plugins);
    else ggml_backend_load_all();
#endif
#ifdef FY_SPLIT
    llama_log_set(split_log,NULL);
#endif
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.vocab_only = !capacity;
#ifdef FY_SPLIT
    if (capacity && split_options(&mp)) return -1;
#endif
    model = llama_model_load_from_file(path,mp);
    if (!model) return -1;
    vocabulary = (uint32_t)llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (!capacity) return 0;
    if (capacity > (uint32_t)llama_model_n_ctx_train(model)) return -1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    const char *setting = getenv("NYA_CPU_THREADS");
    char *end;
    long threads = setting ? strtol(setting,&end,10) : 6;
    if (threads<1 || threads>64 || (setting && *end)) return -1;
    cp.n_threads = cp.n_threads_batch = (int32_t)threads;
    cp.n_seq_max = 1;
    cp.kv_unified = false;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = false;
#ifdef FY_SPLIT
    vram1=free_vram();
    if (vram1>=vram0 || (uint32_t)llama_model_n_layer(model)<gpu_layers) return -1;
    if (host_ffn) gpu_layers=(uint32_t)llama_model_n_layer(model);
    cp.offload_kqv = true;
    cp.op_offload = true;
    cp.swa_full = false;
    cp.n_batch=cp.n_ubatch=ubatch;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=1;
#endif
    context = llama_init_from_model(model,cp);
    if (!context || llama_n_ctx_seq(context)<capacity) return -1;
    execution = "cpu";
    kv = "f16";
#ifdef FY_SPLIT
    vram2=free_vram();
    execution = host_ffn ? "cuda-attn-cpu-ffn" : "cpu-cuda-layers";
    fprintf(stderr,"FY_SPLIT ready layers=%u ctx=%u after_weights=%zu after_context=%zu\n",
        gpu_layers,llama_n_ctx_seq(context),vram1,vram2);
    if (vram2>=vram1 || vram2<256u*1024u*1024u) return -1;
#ifdef FY_FORK
    fy_companion_split_result stats={0};
    stats.base.abi=FY_COMPANION_ABI;
    stats.base.struct_size=sizeof(stats);
    if (llama_fyodor_split_stats(context,&stats)) return -1;
    device_weights=stats.device_weights_bytes;
    device_kv=stats.device_kv_bytes;
    device_scratch=stats.device_scratch_bytes;
#endif
#endif
#ifdef FY_LLAMA_10809
    return 0;
#else
    batch = llama_batch_ext_init(context);
    return batch ? 0:-1;
#endif
}

static int encode(const char *text, size_t bytes)
{
    llama_token *tokens = malloc((MAX_INPUT+1)*sizeof(*tokens));
    if (!tokens) return -1;
    int count = llama_tokenize(llama_model_get_vocab(model),text,(int32_t)bytes,tokens,MAX_INPUT+1,true,true);
    if (count > 0 && count <= (int)MAX_INPUT)
        for (int i=0;i<count;i++) printf("%d\n",tokens[i]);
    free(tokens);
    return count <= 0 || count > (int)MAX_INPUT;
}

static int consume(const uint32_t *tokens, uint32_t n)
{
#ifdef FY_SPLIT
    const uint32_t limit=ubatch;
    const int prefill=n>1;
#else
    const uint32_t limit=512;
#endif
    while (n) {
        uint32_t chunk = n > limit ? limit : n;
#ifdef FY_LLAMA_10809
        llama_token input[1024];
        for (uint32_t i=0;i<chunk;i++) input[i]=(llama_token)tokens[i];
        if (llama_decode(context,llama_batch_get_one(input,(int32_t)chunk))) return -1;
#else
        llama_batch_ext_clear(batch);
        for (uint32_t j=0;j<chunk;j++) {
            int32_t i = llama_batch_ext_add_token(batch,0,(llama_token)tokens[j]);
            llama_pos pos = (llama_pos)(position+j);
            if (i < 0 || !llama_batch_ext_set_pos(batch,i,&pos) ||
                !llama_batch_ext_set_output_logits(batch,i,j+1==chunk)) return -1;
        }
        if (llama_process(context,LLAMA_PROCESS_TYPE_DECODE,batch)) return -1;
#endif
        n -= chunk;
        tokens += chunk;
        position += chunk;
#ifdef FY_SPLIT
        if (prefill && (position==chunk || position%2048==0 || !n))
            fprintf(stderr,"FY_PREFILL position=%u clock=%.6f\n",position,seconds());
#endif
    }
    return 0;
}
static void sync_model(void) { llama_synchronize(context); }
static uint32_t depth(void) { return (uint32_t)(llama_memory_seq_pos_max(llama_get_memory(context),0)+1); }
static const float *logits(void) { return llama_get_logits_ith(context,-1); }
static void counters(void)
{
#ifdef FY_FORK
    calls = llama_fyodor_heads();
    if (calls) execution = "cpu-paged";
#endif
}
static void close_model(void)
{
#ifndef FY_LLAMA_10809
    if (batch) llama_batch_ext_free(batch);
#endif
    if (context) llama_free(context);
    if (model) llama_model_free(model);
    llama_backend_free();
}
#else
static nya_llm_context *model;
static nya_llm_session *session;
static int open_model(const char *path, uint32_t capacity)
{
    uint64_t size;
    FILE *f = nya_file_open_read(path);
    if (!f) return -1;
    int result = nya_file_regular_size(f,&size);
    fclose(f);
    char error[512] = "";
    if (result || nya_llm_load(path,size,&model,error,sizeof(error))) {
        fprintf(stderr,"%s\n",error);
        return -1;
    }
    engine = "nya";
    vocabulary = model->tokenizer.vocabulary_size;
    if (!capacity) return 0;
    session = nya_llm_session_create(model,capacity,error,sizeof(error));
    if (!session) { fprintf(stderr,"%s\n",error); return -1; }
    kv = nya_llm_session_kv_type(session);
    execution = nya_llm_session_execution(session);
    return 0;
}

static int encode(const char *text, size_t bytes)
{
    char error[512] = "";
    uint32_t *tokens = NULL;
    size_t count = 0;
    if (strlen(text)!=bytes || nya_llm_tokenize(model,text,&tokens,&count,error,sizeof(error))) return -1;
    if (count <= MAX_INPUT) for (size_t i=0;i<count;i++) printf("%u\n",tokens[i]);
    free(tokens);
    return count == 0 || count>MAX_INPUT;
}

static int consume(const uint32_t *tokens, uint32_t n) { return nya_llm_session_run(session,tokens,n,n==1); }
static void sync_model(void) { /* Sessions return host logits synchronously. */ }
static uint32_t depth(void) { return (uint32_t)nya_llm_session_depth(session); }
static const float *logits(void) { return nya_llm_session_logits(session); }
static void counters(void)
{
    nya_compute_stats s = {0};
    nya_llm_session_stats(session,&s);
    calls = s.paged_attention_calls;
    ffn_calls = s.decode_ffn_calls;
    device_weights = s.weights_bytes;
    device_kv = s.kv_bytes;
    device_scratch = s.scratch_bytes;
    execution = nya_llm_session_execution(session);
}
static void close_model(void) { nya_llm_session_free(session); nya_llm_free(model); }
#endif

static int greedy(uint32_t *token)
{
    const float *v = logits();
    if (!v || !vocabulary) return -1;
    uint32_t best = 0;
    for (uint32_t i=0;i<vocabulary;i++) {
        if (isnan(v[i]) || v[i] == INFINITY) return -1;
        if (v[i] > v[best]) best = i;
    }
    if (!isfinite(v[best])) return -1;
    *token = best;
    return 0;
}

static int trial(uint32_t count, uint32_t output)
{
    for (uint32_t i=0;i<count;i++) {
        char word[16], *end;
        if (scanf("%15s",word)!=1 || *word<'0' || *word>'9') return -1;
        unsigned long id = strtoul(word,&end,10);
        if (*end || id>=vocabulary) return -1;
        ids[i] = (uint32_t)id;
    }
#ifdef FY_SPLIT
    if (!rounds_left)
#endif
    {
        char extra;
        if (scanf(" %c",&extra)==1) return -1;
    }
    double begin = seconds();
    if (consume(ids,count)) return -1;
    sync_model();
    double ready = seconds();
    if (depth()!=count || greedy(&generated[0])) return -1;
    counters();
    uint64_t before = calls;
    if (ffn_calls) return -1;
#ifdef FY_SPLIT
    fprintf(stderr,"FY_DECODE depth=%u prefill=%.3f output=%u\n",depth(),ready-begin,output);
#endif
    double start = seconds(), last = start;
    for (uint32_t i=0;i<output;i++) {
        if (consume(&generated[i],1) || greedy(&generated[i+1])) return -1;
        if (i+1==output) sync_model();
        double now = seconds();
        gaps[i] = 1000*(now-last);
        if (now<last) return -1;
        last = now;
    }
    if (begin<0 || ready<begin || start<ready || last<=start || depth()!=count+output) return -1;
    counters();
    printf("{\"engine\":\"%s\",\"execution\":\"%s\",\"kv\":\"%s\",\"depth\":%u,\"final_depth\":%u,"
           "\"committed\":%u,\"seconds\":%.9f,\"prefill_ms\":%.6f,\"handoff_ms\":%.6f,\"ttft_ms\":%.6f,"
           "\"paged_heads\":%" PRIu64 ",\"device_weights_bytes\":%" PRIu64 ",\"device_kv_bytes\":%" PRIu64
           ",\"device_scratch_bytes\":%" PRIu64,engine,execution,kv,count,depth(),output,last-start,
           (ready-begin)*1000,(start-ready)*1000,(start-begin)*1000,calls-before,device_weights,device_kv,device_scratch);
    memory();
#ifdef FY_SPLIT
    printf(",\"gpu_layers\":%u,\"ubatch\":%u,\"allocated_context\":%u,"
           "\"vram_free_before\":%zu,\"vram_free_weights\":%zu,\"vram_free_context\":%zu,\"vram_free_final\":%zu",
           gpu_layers,ubatch,llama_n_ctx_seq(context),vram0,vram1,vram2,free_vram());
#endif
    printf(",\"decode_ffn_calls\":%" PRIu64,ffn_calls);
    printf(",\"ids\":[%u",generated[0]);
    for (uint32_t i=0;i<output;i++) printf(",%u",generated[i+1]);
    fputs("],\"gaps_ms\":[",stdout);
    for (uint32_t i=0;i<output;i++) printf("%s%.6f",i?",":"",gaps[i]);
    puts("]}");
    return 0;
}

static int run(int argc, char **argv)
{
    if (argc==3 && !strcmp(argv[2],"--encode")) {
        static char text[4194305];
        size_t n = fread(text,1,sizeof(text),stdin);
        if (!n || n>=sizeof(text) || memchr(text,0,n) || ferror(stdin)) return 2;
        int result = open_model(argv[1],0) || encode(text,n);
        close_model();
        return result;
    }
    if (argc!=4) { fputs("Usage: fyodor-trial MODEL (--encode | INPUT_COUNT OUTPUT_COUNT) < input\n",stderr); return 2; }
    char *end;
    unsigned long n = strtoul(argv[2],&end,10);
    if (*end || n<1 || n>MAX_INPUT) return 2;
    unsigned long output = strtoul(argv[3],&end,10);
    if (*end || output<1 || output>MAX_OUTPUT) return 2;
    /* Tiny smoke models can have a training limit of only 32 positions.
       The qualification workload always reserves 32 extra positions. */
    unsigned long lookahead = output==MAX_OUTPUT ? 32 : 1;
    int result = open_model(argv[1],(uint32_t)(n+output+lookahead));
#ifdef FY_SPLIT
    const char *rounds=getenv("FYODOR_ROUNDS");
    unsigned long total=rounds ? strtoul(rounds,&end,10) : 1;
    if ((rounds && *end) || total<1 || total>18) result=1;
    /* Reuse resident weights only. Every trial consumes its complete input,
       with both cache metadata and all physical KV bytes cleared. */
    for (unsigned long i=0; !result && i<total; ++i) {
        rounds_left=(uint32_t)(total-i-1);
        if (i) {
            llama_memory_clear(llama_get_memory(context),true);
            sync_model();
            position=0;
        }
        fprintf(stderr,"FY_ROUND index=%lu initial_depth=%u\n",i,depth());
        result=depth()!=0 || trial((uint32_t)n,(uint32_t)output) || fflush(stdout);
    }
#else
    if (!result) result = trial((uint32_t)n,(uint32_t)output);
#endif
    if (result) fputs("Trial failed during admission, input verification or decode.\n",stderr);
    close_model();
    return result;
}

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
int wmain(int argc, wchar_t **args)
{
    char *argv[4] = {NULL};
    if (argc>4 || _setmode(_fileno(stdin),_O_BINARY)<0) return 2;
    int result = 2;
    for (int i=1;i<argc;i++) {
        int n = WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,NULL,0,NULL,NULL);
        if (!n || !(argv[i]=malloc((size_t)n)) ||
            !WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,argv[i],n,NULL,NULL)) goto done;
    }
    result = run(argc,argv);
done:
    for (int i=1;i<argc;i++) free(argv[i]);
    return result;
}
#else
int main(int argc, char **argv) { return run(argc,argv); }
#endif
