// One target stream. The assistant uses shared KV. An independent image and
// embedding request run concurrently during each measured decode.
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "parity_aux.h"
#include "mtp_greedy.h"
#ifdef FY_FORK
#include "fyodor_companion.h"
extern "C" int32_t llama_fyodor_split_stats(const llama_context *,fy_companion_split_result *);
#endif

namespace {
double now() {
    // GGML uses QueryPerformanceCounter on Windows. This MinGW runtime
    // implements std::chrono::steady_clock via the adjustable wall clock.
    return static_cast<double>(llama_time_us())*1e-6;
}
void need(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void logs(ggml_log_level level,const char *text,void *) {
    if (level != GGML_LOG_LEVEL_DEBUG && !strstr(text,"sched_graph_realloc")) fputs(text,stderr);
}
size_t free_cuda() {
    auto device=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    need(device && !strncmp(ggml_backend_dev_name(device),"CUDA",4),"No CUDA GPU");
    size_t available=0,total=0;
    ggml_backend_dev_memory(device,&available,&total);
    return available;
}
uint64_t available_ram() {
    MEMORYSTATUSEX status={};
    status.dwLength=sizeof(status);
    need(GlobalMemoryStatusEx(&status),"Cannot read free RAM");
    return status.ullAvailPhys;
}
uint32_t depth(llama_context *ctx) {
    return uint32_t(llama_memory_seq_pos_max(llama_get_memory(ctx),0)+1);
}
uint64_t four_calls() {
    using counter=uint64_t (*)();
    const auto cpu=GetModuleHandleW(L"ggml-cpu.dll");
    const auto address=cpu?GetProcAddress(cpu,"fyodor_cpu_four_calls"):nullptr;
    counter read=nullptr;
    static_assert(sizeof(read)==sizeof(address),"Unexpected procedure pointer");
    memcpy(&read,&address,sizeof(read));
    return read?read():0;
}
struct assistant {
    fy_mtp m={};
    ~assistant() {fy_mtp_close(&m);}
};
struct engine {
    llama_model_tensor_buft_override place[2]={};
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> target{nullptr,llama_free};
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch{nullptr,llama_batch_ext_free};
    assistant helper;
    parity_aux aux;
    unsigned rounds=0;
    void open(char **args) {
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=-1;
        mp.load_mode=LLAMA_LOAD_MODE_NONE;
        mp.no_host=true;
        mp.use_extra_bufts=false;
        place[0].pattern="^(token_embd|output|output_norm|blk\\.[0-9]+\\.ffn_(gate|up|down))\\.weight$";
        place[0].buft=ggml_backend_cpu_buffer_type();
        mp.tensor_buft_overrides=place;
        fprintf(stderr,"FY_TARGET_BEGIN ram=%llu gpu=%zu\n",(unsigned long long)available_ram(),free_cuda());
        model.reset(llama_model_load_from_file(args[1],mp));
        need(model && llama_model_n_layer(model.get())==60,"31B target failed to load");
        auto cp=llama_context_default_params();
        cp.n_ctx=66080;
        cp.n_batch=cp.n_ubatch=512;
        cp.n_seq_max=1;
        cp.n_threads=cp.n_threads_batch=4;
        cp.n_outputs_max=cp.n_outputs_max_per_seq=9;
        cp.kv_unified=false;
        cp.offload_kqv=cp.op_offload=true;
        cp.type_k=cp.type_v=GGML_TYPE_F16;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.swa_full=false;
        target.reset(llama_init_from_model(model.get(),cp));
        need(target && llama_n_ctx_seq(target.get())==66304,"Unexpected target capacity");
        batch.reset(llama_batch_ext_init(target.get()));
        need(batch!=nullptr,"Cannot create prefill batch");
#ifdef FY_FORK
        fy_companion_split_result stats={};
        stats.base.struct_size=sizeof(stats);
        stats.base.abi=FY_COMPANION_ABI;
        need(!llama_fyodor_split_stats(target.get(),&stats) &&
             stats.device_weights_bytes==4916009984ULL && stats.device_kv_bytes==6689914880ULL,
             "Unexpected fork allocation");
        fprintf(stderr,"FY_FORK weights=%llu kv=%llu\n",(unsigned long long)stats.device_weights_bytes,
                (unsigned long long)stats.device_kv_bytes);
#endif
        fprintf(stderr,"FY_TARGET_END capacity=%u ram=%llu gpu=%zu\n",llama_n_ctx_seq(target.get()),
                (unsigned long long)available_ram(),free_cuda());
        need(fy_mtp_open(&helper.m,target.get(),args[3],1,4)==0,"Assistant setup failed");
        aux.load(model.get(),args[2],args[4],1,false,false);
        aux.probe("before");
        fprintf(stderr,"FY_READY ram=%llu gpu=%zu\n",(unsigned long long)available_ram(),free_cuda());
        need(free_cuda()>256*1024*1024ULL,"Less than 256 MiB free VRAM");
    }

    void prefill(const std::vector<unsigned> &input) {
        auto ctx=target.get();
        for (size_t i=0;i<input.size();i+=512) {
            const auto n=std::min<size_t>(input.size()-i,512);
            llama_batch_ext_clear(batch.get());
            for (size_t j=0;j<n;++j) {
                llama_pos p=llama_pos(i+j);
                int idx=llama_batch_ext_add_token(batch.get(),0,(llama_token)input[i+j]);
                need(idx>=0 && llama_batch_ext_set_pos(batch.get(),idx,&p) &&
                     llama_batch_ext_set_output_logits(batch.get(),idx,j+1==n),"Bad prefill row");
            }
            need(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()),"Target prefill failed");
            if ((i+n)%4096==0 || i+n==input.size())
                fprintf(stderr,"FY_PREFILL position=%zu\n",i+n);
        }
        llama_synchronize(ctx);
    }

    void trial(unsigned n,unsigned count,unsigned draft) {
        need((n==512 || n==65536) && count>=1 && count<=512 && draft<=8,"Bad round parameters");
        std::vector<unsigned> input(n),generated(count+1);
        for (auto &id:input) need(scanf("%u",&id)==1 && id<262144,"Bad prompt token");
        auto ctx=target.get();
        auto &m=helper.m;
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_synchronize(ctx);
        need(!depth(ctx),"Stale target cache");
        fprintf(stderr,"FY_ROUND index=%u initial_depth=0 n=%u outputs=%u draft=%u\n",rounds++,n,count,draft);
        std::vector<double> gaps(count);
        std::vector<unsigned> groups;
        groups.reserve(count);
        const auto begin=now();
        prefill(input);
        const auto ready=now();
        need(depth(ctx)==n,"Invalid logical depth");
        need(!fy_mtp_begin(&m),"Assistant prefill handoff failed");
        need(!fy_mtp_argmax(llama_get_logits_ith(ctx,-1),m.vocab,&generated[0]),"Cannot sample first token");
        fprintf(stderr,"FY_DECODE depth=%u prefill=%.3f\n",n,ready-begin);
        unsigned done=0;
        const auto before=four_calls();
        const auto start=now();
        double last=start;
        auto side=std::async(std::launch::async,[this](){aux.probe("during");return now();});
        while (done<count) {
            const int result=fy_mtp_step(&m,generated[done],n+done,count-done,draft,generated.data()+done+1);
            if (result<=0 || unsigned(result)>count-done) {
                fprintf(stderr,"FY_ERROR mtp_step=%d done=%u depth=%u assistant_depth=%u\n",
                        result,done,depth(ctx),depth(m.ctx));
                throw std::runtime_error("Verification or rollback failed");
            }
            groups.push_back(unsigned(result));
            const auto t=now();
            gaps[done]=1000*(t-last);
            last=t;
            done+=unsigned(result);
            if (m.cycles%32==0)
                fprintf(stderr,"FY_COMMIT done=%u accepted=%u proposed=%u elapsed=%.3f\n",
                        done,m.accepted,m.proposed,last-start);
        }
        llama_synchronize(m.ctx);
        llama_synchronize(ctx);
        const auto sync=now();
        const auto side_end=side.get();
        const auto stop=now();
        gaps.back()+=1000*(stop-last);
        const double overlap=std::min(sync,aux.overlap_end)-std::max(start,aux.overlap_start);
        need(overlap>0,"Image and embedding execution did not overlap with decode");
        need(depth(ctx)==n+count && done==m.cycles+m.accepted,"Final depth or count mismatch");
        PROCESS_MEMORY_COUNTERS pm={};
        need(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)),"Cannot measure memory");
        printf("{\"engine\":\"%s\",\"depth\":%u,\"final_depth\":%u,\"allocated_context\":%u,"
               "\"kv\":\"f16\",\"committed\":%u,\"draft\":%u,\"cycles\":%u,\"proposed\":%u,"
               "\"accepted\":%u,\"rollbacks\":%u,\"draft_s\":%.6f,\"verify_s\":%.6f,"
               "\"seconds\":%.9f,\"prefill_ms\":%.6f,\"handoff_ms\":%.6f,\"ttft_ms\":%.6f,"
               "\"aux_ms\":%.6f,\"overlap_ms\":%.6f,\"peak_rss_bytes\":%zu,"
               "\"ram_free\":%llu,\"vram_free\":%zu,\"four_calls\":%llu,\"ids\":[",
#ifdef FY_FORK
                "fyodor",
#else
                "stock",
#endif
                n,depth(ctx),llama_n_ctx_seq(ctx),count,draft,m.cycles,m.proposed,m.accepted,m.rollbacks,
                m.draft_seconds,m.verify_seconds,stop-start,1000*(ready-begin),1000*(start-ready),
                1000*(start-begin),1000*(side_end-start),1000*overlap,(size_t)pm.PeakWorkingSetSize,
                (unsigned long long)available_ram(),free_cuda(),(unsigned long long)(four_calls()-before));
        for (unsigned i=0;i<=count;++i) printf("%s%u",i?",":"",generated[i]);
        printf("],\"gaps_ms\":[");
        for (unsigned i=0;i<count;++i) printf("%s%.7f",i?",":"",gaps[i]);
        printf("],\"groups\":[");
        for (size_t i=0;i<groups.size();++i) printf("%s%u",i?",":"",groups[i]);
        puts("]}");
        fflush(stdout);
    }
};
int run(char **args) {
    engine e;
    e.open(args);
    unsigned n,count,draft;
    while(scanf("%u %u %u",&n,&count,&draft)==3) e.trial(n,count,draft);
    need(feof(stdin) && e.rounds>0,"Expected a complete schedule");
    e.aux.probe("after");
    return 0;
}
}

int wmain(int argc,wchar_t **argv) {
    if (argc!=5) return 2;
    std::vector<std::string> storage(argc);
    std::vector<char *> args(argc);
    for(int i=1;i<argc;++i) {
        int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,argv[i],-1,nullptr,0,nullptr,nullptr);
        if (n<=1) return 2;
        storage[i].resize(n);
        if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,argv[i],-1,storage[i].data(),n,nullptr,nullptr)) return 2;
        args[i]=storage[i].data();
    }
    llama_log_set(logs,nullptr);
    llama_backend_init();
    int result=1;
    try {result=run(args.data());}
    catch(const std::exception &e) {fprintf(stderr,"FY_ERROR %s\n",e.what());}
    llama_backend_free();
    return result;
}

