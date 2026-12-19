// Optional stock llama.cpp terminal mode. The resource client and trainer never link llama.
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "llama.h"
#include "ggml-backend.h"
#include "chat_channels.h"

namespace {
using std::string;
using std::vector;
using std::runtime_error;
std::atomic<bool> cancelled{false};

BOOL WINAPI interrupt(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
    cancelled.store(true);
    return TRUE;
}
void require(bool ok, const char *message) {
    if (!ok) throw runtime_error(message);
}
unsigned number(const string &s,unsigned lo,unsigned hi) {
    require(!s.empty() && s.size()<10 && s.find_first_not_of("0123456789")==string::npos,"Invalid number");
    const auto value=std::stoul(s);
    require(value>=lo && value<=hi,"Number outside permitted range");
    return unsigned(value);
}
struct options {
    string model,prompt;
    unsigned context=4096,tokens=256,threads=4;
    bool raw=false,gpu=false,stats=false,single=false,explicit_context=false;
    explicit options(const vector<string> &args) {
        for (size_t i=1;i<args.size();++i) {
            const auto &key=args[i];
            if (key=="--raw") raw=true;
            else if (key=="--stats") stats=true;
            else {
                require(i+1<args.size(),"Missing option value");
                const auto &value=args[++i];
                if (key=="--model") model=value;
                else if (key=="--prompt") {prompt=value; single=true;}
                else if (key=="--context") {context=number(value,32,262144);explicit_context=true;}
                else if (key=="--tokens") tokens=number(value,1,65536);
                else if (key=="--threads") threads=number(value,1,64);
                else if (key=="--device") {
                    require(value=="cpu" || value=="host-ffn","Use --device cpu or host-ffn");
                    gpu=value=="host-ffn";
                } else if (key=="--engine") require(value=="llama.cpp","Use --engine llama.cpp");
                else throw runtime_error("Unknown option. Use fyodor help chat.");
            }
        }
        require(!model.empty() && (!single || !prompt.empty()),"Choose --model FILE and a nonempty prompt");
    }
};

// Model output is untrusted terminal input. Buffer partial UTF-8 across pieces
// and prevent ESC, C0, DEL, C1 and directional control characters reaching the tty.
class terminal_output {
    string pending;
public:
    void emit(const string &piece,bool end=false) {
        pending+=piece;
        size_t i=0;
        while (i<pending.size()) {
            auto b=(unsigned char)pending[i];
            size_t n=b<128?1:b<194?0:b<224?2:b<240?3:b<245?4:0;
            if (i+n>pending.size() && !end) break;
            wchar_t pair[2];
            if (!n || i+n>pending.size() ||
                !MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,pending.data()+i,int(n),pair,2)) {
                std::cout<<'?'; ++i; continue;
            }
            const auto c=pair[0];
            if (c=='\n' || c=='\t' || (c>=32 && (c<127 || c>159) &&
                    !(c>=0x202a && c<=0x202e) && !(c>=0x2066 && c<=0x2069)))
                std::cout.write(pending.data()+i,std::streamsize(n));
            else std::cout<<'?';
            i+=n;
        }
        pending.erase(0,i);
        std::cout.flush();
    }
};

struct session {
    options cfg;
    llama_model_tensor_buft_override placement[2]={};
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> context{nullptr,llama_free};
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch{nullptr,llama_batch_ext_free};
    const llama_vocab *vocab=nullptr;
    vector<string> history;
    bool gemma4=false;

    explicit session(const options &arg):cfg(arg) {
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=cfg.gpu?-1:0;
        if (cfg.gpu) {
            auto gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            require(gpu && !strncmp(ggml_backend_dev_name(gpu),"CUDA",4),"CUDA unavailable for host-ffn");
            mp.no_host=true; mp.use_extra_bufts=false;
            placement[0].pattern="^(token_embd|output|output_norm|blk\\.[0-9]+\\.ffn_(gate|up|down))\\.weight$";
            placement[0].buft=ggml_backend_cpu_buffer_type();
            mp.tensor_buft_overrides=placement;
        }
        model.reset(llama_model_load_from_file(cfg.model.c_str(),mp));
        require(bool(model),"Cannot load GGUF");
        char arch[128]={};
        llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof(arch));
        gemma4=strcmp(arch,"gemma4")==0;
        const auto trained=unsigned(llama_model_n_ctx_train(model.get()));
        if (!cfg.explicit_context) cfg.context=std::min(cfg.context,trained);
        require(cfg.context<=trained && cfg.tokens<cfg.context,
                "Choose a context within the model limit and a smaller --tokens value");
        auto cp=llama_context_default_params();
        cp.n_ctx=cfg.context;
        cp.n_threads=cp.n_threads_batch=int(cfg.threads);
        cp.n_batch=cp.n_ubatch=std::min(512u,cfg.context);
        cp.n_seq_max=1;
        cp.offload_kqv=cp.op_offload=cfg.gpu;
        cp.type_k=cp.type_v=GGML_TYPE_F16;
        if (cfg.gpu) cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        context.reset(llama_init_from_model(model.get(),cp));
        require(bool(context),"Could not allocate the requested context");
        batch.reset(llama_batch_ext_init(context.get()));
        vocab=llama_model_get_vocab(model.get());
        require(batch && vocab,"Missing vocabulary or decode batch");
    }

    string render(const string &input) const {
        if (cfg.raw) return input;
        if (gemma4) {
            string prompt;
            for (size_t i=0;i<history.size();++i)
                prompt+=(i%2?"<|turn>model\n":"<|turn>user\n")+history[i]+"<turn|>\n";
            return prompt+"<|turn>user\n"+input+"<turn|>\n<|turn>model\n";
        }
        const char *tmpl=llama_model_chat_template(model.get(),nullptr);
        if (!tmpl) {
            string prompt;
            for (size_t i=0;i<history.size();++i)
                prompt+=(i%2?"Assistant: ":"User: ")+history[i]+"\n";
            return prompt+"User: "+input+"\nAssistant:";
        }
        vector<llama_chat_message> messages;
        for (size_t i=0;i<history.size();++i)
            messages.push_back({i%2?"assistant":"user",history[i].c_str()});
        messages.push_back({"user",input.c_str()});
        vector<char> out(8192);
        int n=llama_chat_apply_template(tmpl,messages.data(),messages.size(),true,out.data(),int(out.size()));
        require(n>0 && n<=16*1024*1024,"Unsupported or oversized chat template. Try --raw.");
        if (size_t(n)>=out.size()) {
            out.resize(size_t(n)+1);
            require(llama_chat_apply_template(tmpl,messages.data(),messages.size(),true,out.data(),int(out.size()))==n,
                    "Failed to render the model template");
        }
        return string(out.data(),size_t(n));
    }

    void decode(const llama_token *tokens,size_t count,size_t start) {
        llama_batch_ext_clear(batch.get());
        for (size_t j=0;j<count;++j) {
            auto p=llama_pos(start+j);
            int idx=llama_batch_ext_add_token(batch.get(),0,tokens[j]);
            require(idx>=0 && llama_batch_ext_set_pos(batch.get(),idx,&p)
                    && llama_batch_ext_set_output_logits(batch.get(),idx,j+1==count),"Invalid decoder batch");
        }
        require(!llama_process(context.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get()),"llama.cpp decode failed");
    }

    bool turn(const string &input) {
        require(input.size()<=1024*1024 && input.find('\0')==string::npos,"Prompt must be text up to 1 MiB");
        auto prompt=render(input);
        vector<llama_token> ids(cfg.context);
        const int n=llama_tokenize(vocab,prompt.data(),int(prompt.size()),ids.data(),int(ids.size()),true,!cfg.raw);
        if (n<=0 || unsigned(n)+cfg.tokens>cfg.context) {
            std::cerr<<"The turn does not fit. Use /clear, lower --tokens or increase --context.\n";
            return false;
        }
        auto *ctx=context.get();
        llama_memory_clear(llama_get_memory(ctx),true);
        auto sampler=std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)>(
                llama_sampler_init_greedy(),llama_sampler_free);
        require(bool(sampler),"Sampler initialization failed");
        cancelled=false;
        const auto begin=llama_time_us();
        for (int i=0;i<n && !cancelled;i+=512) decode(ids.data()+i,size_t(std::min(512,n-i)),size_t(i));
        terminal_output out;
        chat_channels channels;
        string answer;
        int64_t first=0;
        unsigned emitted=0;
        while (emitted<cfg.tokens && !cancelled) {
            llama_token next=llama_sampler_sample(sampler.get(),ctx,-1);
            if (llama_vocab_is_eog(vocab,next)) break;
            if (!emitted) first=llama_time_us();
            char buf[8192];
            int bytes=llama_token_to_piece(vocab,next,buf,sizeof(buf),0,false);
            require(bytes>=0,"Could not detokenize output");
            string piece(buf,size_t(bytes));
            if (gemma4 && !cfg.raw) piece=channels.accept(piece);
            out.emit(piece);
            answer+=piece;
            ++emitted;
            if (emitted<cfg.tokens && !cancelled) decode(&next,1,size_t(n)+emitted-1);
        }
        const string tail=channels.accept("",true);
        answer+=tail;
        out.emit(tail,true);
        std::cout<<std::endl;
        const auto finish=llama_time_us();
        if (cfg.stats) {
            std::cerr<<"llama.cpp / prompt "<<n<<" / generated "<<emitted;
            if (first) std::cerr<<" / first "<<double(first-begin)/1000<<" ms";
            if (emitted>1 && finish>first)
                std::cerr<<" / "<<double(emitted-1)*1e6/double(finish-first)<<" tok/s";
            std::cerr<<'\n';
        }
        if (cancelled) std::cerr<<"Stopped.\n";
        else if (!cfg.raw && !cfg.single) {history.push_back(input);history.push_back(answer);}
        return !cancelled;
    }
};

int run(const options &o) {
    session s(o);
    SetConsoleCtrlHandler(interrupt,TRUE);
    if (o.single) return s.turn(o.prompt)?0:1;
    std::cerr<<"FYODOR   /   llama.cpp   /   "<<(o.gpu?"CUDA + host FFN":"CPU")<<"   /   "<<s.cfg.context
             <<" context\n"<<(o.raw?"Raw completion. Each prompt is independent.\n":"")
             <<"/clear   /stats   /quit     Ctrl+C stops generation\n";
    string line;
    while (std::cerr<<"\nyou > " && std::getline(std::cin,line)) {
        if (line=="/quit" || line=="/exit") break;
        if (line=="/clear") {s.history.clear();std::cerr<<"Conversation cleared.\n";continue;}
        if (line=="/stats") {s.cfg.stats=!s.cfg.stats;std::cerr<<"Timing "<<(s.cfg.stats?"on":"off")<<'\n';continue;}
        if (line.empty()) continue;
        std::cerr<<"fyodor > ";
        s.turn(line);
    }
    return 0;
}
}

int wmain(int argc,wchar_t **argv) {
    UINT in=GetConsoleCP(),out=GetConsoleOutputCP();
    if (in) SetConsoleCP(CP_UTF8);
    if (out) SetConsoleOutputCP(CP_UTF8);
    int result=1;
    llama_log_set([](ggml_log_level level,const char *text,void *) {
        if (level==GGML_LOG_LEVEL_ERROR) fputs(text,stderr);
    },nullptr);
    llama_backend_init();
    try {
        vector<string> args;
        for (int i=0;i<argc;++i) {
            const int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,argv[i],-1,nullptr,0,nullptr,nullptr);
            require(n>0,"Bad command encoding");
            string s(size_t(n),0);
            require(WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,argv[i],-1,s.data(),n,nullptr,nullptr)==n,
                    "Bad command encoding");
            s.pop_back();
            args.push_back(s);
        }
        result=run(options(args));
    } catch(const std::exception &error) {std::cerr<<"Chat unavailable. "<<error.what()<<'\n';}
    llama_backend_free();
    if (in) SetConsoleCP(in);
    if (out) SetConsoleOutputCP(out);
    return result;
}
