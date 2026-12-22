/* In-process chat shared by the CLI and the terminal UI. No HTTP server,
   external chat executable or working-directory library lookup is needed. */
#include "fyodor_tools.h"
#include "companion.h"
#include "runtime.h"
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#endif

#define CHAT_LIMIT (4u * 1024u * 1024u)

typedef struct {
    const char *model, *prompt, *device, *draft;
    nya_generation_request request;
    int seed_set;
    size_t context, tokens;
    int stats, raw, gemma;
} chat_options;

typedef struct {
    char *answer;
    size_t used, pending;
    int gemma, hidden;
    char prefix[sizeof("<|channel>thought")];
} chat_output;

static volatile sig_atomic_t interrupted;
static void interrupt_chat(int code) { (void)code; interrupted=1; }
static int cancelled(void *data) { (void)data; return interrupted!=0; }

/* Text callbacks contain complete UTF-8. Suppress terminal escapes, C0/C1
   controls and Unicode direction overrides without losing non-ASCII text. */
static int display(FILE *file, const char *text, size_t count)
{
    const unsigned char *p=(const unsigned char *)text;
    for(size_t i=0;i<count;) {
        unsigned c=p[i];
        size_t n=c<128?1:c<224?2:c<240?3:4;
        if(n>count-i) return -1;
        if((c<32 && c!='\t' && c!='\n') || c==127 || (c==194 && p[i+1]<160) ||
           (c==226 && ((p[i+1]==128 && p[i+2]>=170 && p[i+2]<=174) ||
                       (p[i+1]==129 && p[i+2]>=166 && p[i+2]<=169)))) {
            if(fputc('?',file)==EOF) return -1;
        } else if(fwrite(p+i,1,n,file)!=n) return -1;
        i+=n;
    }
    return fflush(file);
}

/* Gemma channel delimiters can span token boundaries. Hold a matching
   prefix until it either completes or becomes ordinary answer text. */
static int emit(void *user, const char *bytes, size_t length)
{
    chat_output *output=user;
    size_t start=output->used;
    for(size_t i=0;i<length;++i) {
        if(output->gemma) {
            const char *tag=output->hidden?"<channel|>":"<|channel>thought";
            if(bytes[i]!=tag[output->pending] && output->pending) {
                if(!output->hidden) {
                    memcpy(output->answer+output->used,output->prefix,output->pending);
                    output->used+=output->pending;
                }
                output->pending=0;
            }
            if(bytes[i]==tag[output->pending]) {
                output->prefix[output->pending++]=bytes[i];
                if(!tag[output->pending]) {
                    output->pending=0;
                    output->hidden=!output->hidden;
                }
                continue;
            }
        }
        if(!output->hidden) output->answer[output->used++]=bytes[i];
    }
    return display(stdout,output->answer+start,output->used-start);
}

static int turn(const nya_companion *engine, const nya_model *model, const chat_options *options,
                const char *line, char *history)
{
    const char *format=options->raw?"%s%s":options->gemma?
        "%s<|turn>user\n%s<turn|>\n<|turn>model\n":"%sUser: %s\nAssistant:";
    char error[512]="";
    char *prompt=malloc(CHAT_LIMIT+1);
    chat_output output={0};
    output.gemma=options->gemma && !options->raw;
    output.answer=malloc(CHAT_LIMIT+1);
    nya_generation_stream stream={0};
    stream.cancelled=cancelled;
    stream.text=emit;
    stream.user=&output;
    if(!options->raw) stream.stop[0]=options->gemma?"<turn|>":"\nUser:";
    nya_generation_request request=options->request;
    nya_generation_response response={0};
    request.prompt=prompt;
    request.max_tokens=options->tokens;
    request.max_output_bytes=CHAT_LIMIT;
    request.stream=&stream;
    int status=1;
    if(!prompt || !output.answer) { fputs("Out of memory.\n",stderr); goto finish; }
    int n=snprintf(prompt,CHAT_LIMIT+1,format,history,line);
    if(n<0 || n>(int)CHAT_LIMIT) goto too_long;
    size_t count=0,capacity=0;
    if(nya_generation_prompt_info(model,prompt,&count,&capacity,error,sizeof(error))) goto failed;
    if(options->context) {
        if(options->context>capacity) {
            fprintf(stderr,"The model supports at most %zu context tokens.\n",capacity);
            goto finish;
        }
        capacity=options->context;
    } else if(capacity>4096) capacity=4096;
    if(count>=capacity || request.max_tokens>capacity-count) goto too_long;
    if(request.temperature>0 && !options->seed_set && nya_runtime_random_bytes(&request.seed,sizeof(request.seed))) {
        fputs("Could not generate a sampling seed.\n",stderr);
        goto finish;
    }
    interrupted=0;
    if(nya_companion_generate(engine,model,&request,&response,error,sizeof(error))) goto failed;
    if(response.metrics.fallback_reason)
        fprintf(stderr,"\nTaffy requested, using %s: %s\n",response.metrics.engine,response.metrics.fallback_reason);
    if(!output.hidden && output.pending) {
        if(display(stdout,output.prefix,output.pending)) goto finish;
        memcpy(output.answer+output.used,output.prefix,output.pending);
        output.used+=output.pending;
    }
    output.answer[output.used]=0;
    putchar('\n');
    if(options->stats) {
        const nya_generation_metrics *m=&response.metrics;
        fprintf(stderr,"%s / %s / prompt %zu / generated %zu / first %.1f ms",
                m->engine && !strcmp(m->engine,"nya")?"nya":"Taffy",m->execution?m->execution:"local",
                response.prompt_tokens,response.generated_tokens,m->ttft_ms);
        fprintf(stderr," / KV %s / GPU FFN %u / seed %llu",m->kv_type?m->kv_type:"default",
                (unsigned)m->gpu_ffn_layers,(unsigned long long)request.seed);
        if(request.draft_model)
            fprintf(stderr," / %s %zu of %zu accepted / %zu verification batches",
                    m->draft_mode?m->draft_mode:"draft",response.accepted_draft_tokens,
                    response.draft_tokens,m->verification_batches);
        if(m->decode_ms>0) fprintf(stderr," / %.2f tok/s",1000.0*(double)m->decode_tokens/m->decode_ms);
        fputc('\n',stderr);
    }
    if(!options->raw && !options->prompt) {
        const char *end=options->gemma?"<turn|>\n":"\n";
        if((size_t)n+output.used+strlen(end)>CHAT_LIMIT) goto too_long;
        snprintf(history,CHAT_LIMIT+1,"%s%s%s",prompt,output.answer,end);
    }
    status=0;
    goto finish;
too_long:
    fputs("The conversation and reply exceed the context. Use /clear or reduce --tokens.\n",stderr);
    goto finish;
failed:
    if(interrupted) fputs("\nStopped.\n",stderr);
    else { display(stderr,error,strlen(error)); fputc('\n',stderr); }
finish:
    nya_generation_response_free(&response);
    free(output.answer);
    free(prompt);
    return status;
}

static int run_chat(chat_options *options)
{
    nya_companion engine;
    nya_companion_open(&engine);
    if(!engine.api) { fprintf(stderr,"%s\n",engine.error); return 1; }
    nya_model_registry models;
    nya_model_registry_init(&models);
    const nya_model *model=NULL;
    char *history=calloc(CHAT_LIMIT+1,1);
    int status=1;
    if(!history) goto finish;
    if(nya_model_load(&models,options->model,&model)!=NYA_MODEL_OK) {
        fputs("Could not open the requested GGUF model.\n",stderr);
        goto finish;
    }
    if(!model->generation_supported) {
        fputs("Choose a supported Llama or Gemma 4 text model.\n",stderr);
        goto finish;
    }
    if(options->draft) {
        const nya_model *draft=NULL;
        if(nya_model_load(&models,options->draft,&draft)!=NYA_MODEL_OK) {
            fputs("Could not open the requested draft or MTP model.\n",stderr);
            goto finish;
        }
        options->request.draft_model=(nya_model *)draft;
    }
    options->gemma=!strcmp(model->architecture,"gemma4");
    void (*previous)(int)=signal(SIGINT,interrupt_chat);
    if(options->prompt) status=turn(&engine,model,options,options->prompt,history);
    else {
        char line[8192];
        status=0;
        fputs("Fyodor / Taffy\n/clear   /stats   /quit\n",stderr);
        for(;;) {
            fputs("\nyou > ",stderr);
            if(!fgets(line,sizeof(line),stdin)) break;
            if(!strchr(line,'\n') && !feof(stdin)) {
                int ch;
                while((ch=getchar())!=EOF && ch!='\n') {}
                fputs("Input line too long.\n",stderr);
                continue;
            }
            line[strcspn(line,"\r\n")]=0;
            if(!strcmp(line,"/quit") || !strcmp(line,"/exit")) break;
            if(!strcmp(line,"/clear")) { history[0]=0; continue; }
            if(!strcmp(line,"/stats")) { options->stats=!options->stats; continue; }
            if(!*line) continue;
            fputs("fyodor > ",stderr);
            status=turn(&engine,model,options,line,history);
        }
    }
    if(previous!=SIG_ERR) signal(SIGINT,previous);
finish:
    free(history);
    nya_model_registry_shutdown(&models);
    nya_companion_close(&engine);
    return status;
}

static int configure(const char *key, const char *value)
{
#ifdef _WIN32
    return _putenv_s(key,value);
#else
    return setenv(key,value,1);
#endif
}

/* Keep the same ranges as the HTTP API. strtoull alone accepts a sign
   and saturates on overflow, including when the requested type is uint64_t. */
static int parse_uint(const char *value, uint64_t min, uint64_t max, uint64_t *out)
{
    char *end;
    if(*value<'0' || *value>'9') return -1;
    errno=0;
    uint64_t n=strtoull(value,&end,10);
    if(errno || *end || n<min || n>max) return -1;
    *out=n;
    return 0;
}

static int parse_real(const char *value, float min, float max, float *out)
{
    char *end;
    if(!*value || strspn(value,"0123456789.+-eE")!=strlen(value)) return -1;
    errno=0;
    double n=strtod(value,&end);
    if(errno || *end || !isfinite(n) || n<min || n>max) return -1;
    *out=(float)n;
    return 0;
}

static int tuning(chat_options *options, const char *key, const char *value)
{
    nya_generation_request *r=&options->request;
    uint64_t n;
    if(!strcmp(key,"--temperature")) return parse_real(value,0,5,&r->temperature);
    if(!strcmp(key,"--top-p")) return parse_real(value,0,1,&r->top_p) || r->top_p==0;
    if(!strcmp(key,"--presence-penalty")) return parse_real(value,-2,2,&r->presence_penalty);
    if(!strcmp(key,"--frequency-penalty")) return parse_real(value,-2,2,&r->frequency_penalty);
    if(!strcmp(key,"--seed")) {
        options->seed_set=1;
        return parse_uint(value,0,UINT64_MAX,&r->seed);
    }
    if(!strcmp(key,"--top-k")) {
        if(parse_uint(value,0,1000000,&n)) return -1;
        r->top_k=(size_t)n;
    } else if(!strcmp(key,"--kv-type")) {
        if(!nya_generation_kv_type_valid(value)) return -1;
        r->kv_type=value;
    } else if(!strcmp(key,"--gpu-ffn-layers")) {
        if(parse_uint(value,0,4096,&n)) return -1;
        r->gpu_ffn_layers_set=1;
        r->gpu_ffn_layers=(uint32_t)n;
    } else if(!strcmp(key,"--draft-model")) options->draft=value;
    else if(!strcmp(key,"--speculative-tokens")) {
        if(parse_uint(value,1,32,&n)) return -1;
        r->speculative_tokens=(size_t)n;
    } else if(!strcmp(key,"--threads")) {
        if(parse_uint(value,1,512,&n)) return -1;
        r->taffy_threads=(uint32_t)n;
    } else if(!strcmp(key,"--batch")) {
        if(parse_uint(value,1,8192,&n)) return -1;
        r->taffy_batch=(uint32_t)n;
    } else return -1;
    return 0;
}

int fyodor_taffy_chat(int argc,char **argv,int stock_available)
{
    chat_options options={0};
    options.tokens=256;
    options.request.top_p=1;
    int taffy_options=0;
    const char *engine=NULL;
    for(int i=2;i<argc;++i) {
        const char *key=argv[i];
        if(!strcmp(key,"--raw")) { options.raw=1; continue; }
        if(!strcmp(key,"--stats")) { options.stats=1; continue; }
        if(++i>=argc || !argv[i][0]) goto invalid;
        const char *value=argv[i];
        if(!strcmp(key,"--engine") && !engine) engine=value;
        else if(!strcmp(key,"--model")) options.model=value;
        else if(!strcmp(key,"--prompt")) options.prompt=value;
        else if(!strcmp(key,"--device")) options.device=value;
        else if(!strcmp(key,"--tokens") || !strcmp(key,"--context")) {
            char *end;
            unsigned long n=strtoul(value,&end,10);
            if(*value<'1' || *value>'9' || *end || n>262144) goto invalid;
            if(!strcmp(key,"--context") && n>=32) options.context=n;
            else if(!strcmp(key,"--tokens") && n<=65536) options.tokens=n;
            else goto invalid;
        } else {
            if(tuning(&options,key,value)) goto invalid;
            if(strcmp(key,"--threads")) taffy_options=1;
        }
    }
    if(!options.model || (options.request.speculative_tokens && !options.draft)) goto invalid;
    if(engine && !strcmp(engine,"llama.cpp") && taffy_options) {
        fputs("Select --engine taffy for these generation options.\n",stderr);
        return 2;
    }
    if((!engine && stock_available && !taffy_options) || (engine && !strcmp(engine,"llama.cpp"))) return -1;
    if(engine && !nya_companion_engine(engine)) goto invalid;
    if(options.request.gpu_ffn_layers && options.device && !strcmp(options.device,"cpu")) goto invalid;
    /* These settings apply only to the one-shot CLI process. Set them before
       loading the module so its C runtime sees exactly the same split. */
    const char *policy=NULL;
    if(options.device) {
        if(!strcmp(options.device,"cpu")) policy="0";
        else if(!strcmp(options.device,"host-ffn")) policy="host-ffn";
        else if(!strcmp(options.device,"cuda")) {
            const char *split=getenv("FYODOR_SPLIT");
            if(!split || !*split || !strcmp(split,"0")) policy="host-ffn";
        } else goto invalid;
    }
    if(configure("NYA_COMPUTE","cpu") || (policy && nya_companion_set_split(policy))) {
        fputs("Could not configure the Taffy device.\n",stderr);
        return 1;
    }
#ifdef _WIN32
    UINT in=GetConsoleCP(),out=GetConsoleOutputCP();
    if(in) SetConsoleCP(CP_UTF8);
    if(out) SetConsoleOutputCP(CP_UTF8);
    int result=run_chat(&options);
    if(in) SetConsoleCP(in);
    if(out) SetConsoleOutputCP(out);
    return result;
#else
    return run_chat(&options);
#endif
invalid:
    fputs("Use fyodor chat --model FILE [--engine taffy|llama.cpp]. See fyodor help chat.\n",stderr);
    return 2;
}
