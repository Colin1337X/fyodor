#include "fyodor_tools.h"
#include "fyodor_client.h"
#include "companion.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "fyodor_process.h"
#ifndef _WIN32
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#endif
#ifndef FYODOR_NO_COMPANIONS
#include "companion_node.h"
#endif
enum tool_id { TUI, GUI, PLAN, BENCH, TRAIN, CHAT, SERVE, TOOL_COUNT };
static const char *const tools[TOOL_COUNT]={
    "fyodor-tui","fyodor-gui","fyodor-plan","fyodor-bench","fyodor-train","llama.cpp/fyodor-llama","llama-server/llama-server"
};

static const char *locate(tool_path path,enum tool_id id)
{
    if(sibling(path,tools[id],1)) return tools[id];
#ifdef _WIN32
    /* The Windows portable archive and installed manifest keep the desktop
       at the package root and the command-line tools under backend/. */
    if(id==GUI && tool_self(path)) {
        wchar_t *leaf=wcsrchr(path,L'\\');
        if(leaf && leaf-path>=8 && !_wcsnicmp(leaf-8,L"\\backend",8) &&
           sibling(path,"../Start-Fyodor.cmd",0) && sibling(path,"../fyodor-desktop",1))
            return "../fyodor-desktop";
    }
#endif
    return NULL;
}

static int launch(enum tool_id id,char **args)
{
    tool_path path;
    if(!locate(path,id)) {
        fprintf(stderr,"Missing %s beside Fyodor. Run 'fyodor doctor' to check the installation.\n",tools[id]);
        return 1;
    }
    return execute(path,args);
}

#ifndef FYODOR_TUI_MAIN
int fyodor_interface_available(int desktop)
{
    tool_path path;
    return locate(path,desktop?GUI:TUI)!=NULL;
}

/* A prompt command gets the same input and clean process state as a one-shot
   invocation. In particular, a successful POSIX execv must not replace the
   prompt, and model-specific environment changes must not leak between runs. */
void fyodor_prompt_command(char **argv)
{
    tool_path path;
    if(!tool_self(path)) {
        fputs("Cannot locate the Fyodor executable.\n",stderr);
        return;
    }
#ifdef _WIN32
    (void)execute(path,argv);
#else
    pid_t child=fork();
    if(child<0) { perror("Cannot start Fyodor"); return; }
    if(!child) _exit(execute(path,argv));
    void (*previous)(int)=signal(SIGINT,SIG_IGN);
    int status;
    while(waitpid(child,&status,0)<0) {
        if(errno==EINTR) continue;
        perror("Cannot wait for Fyodor");
        break;
    }
    if(previous!=SIG_ERR) (void)signal(SIGINT,previous);
#endif
}
#endif

static int serve(int argc,char **argv)
{
    char *model=NULL,*port="8080",*context="4096",*device="cpu";
    for(int i=2;i<argc;i+=2) {
        if(i+1>=argc) goto invalid;
        char *value=argv[i+1];
        if(!*value) goto invalid;
        if(!strcmp(argv[i],"--model")) model=value;
        else if(!strcmp(argv[i],"--device")) device=value;
        else if(!strcmp(argv[i],"--port")) port=value;
        else if(!strcmp(argv[i],"--context")) context=value;
        else goto invalid;
    }
    if(!model || (strcmp(device,"cpu") && strcmp(device,"host-ffn")) ||
       strspn(port,"0123456789")!=strlen(port) || strlen(port)>5 || !atoi(port) || atoi(port)>65535 ||
       strspn(context,"0123456789")!=strlen(context) || strlen(context)>6 ||
       atoi(context)<64 || atoi(context)>262144) goto invalid;
    int gpu=!strcmp(device,"host-ffn");
    char *args[]={"llama-server","--host","127.0.0.1","--port",port,"--model",model,
        "--ctx-size",context,"--parallel","1","--threads","4","--no-ui","--gpu-layers",gpu?"all":"0",
        gpu?"--override-tensor":NULL,"^(token_embd|output|output_norm|blk\\.[0-9]+\\.ffn_(gate|up|down))\\.weight$=CPU",NULL};
    return launch(SERVE,args);
invalid:
    fputs("Usage: fyodor serve --model FILE [--port 8080] [--context 4096] [--device cpu|host-ffn]\n",stderr);
    return 2;
}

int fyodor_tools_run(int argc,char **argv)
{
    if(argc<2) return -1;
    const char *cmd=argv[1];
#ifndef FYODOR_NO_COMPANIONS
    if(!strcmp(cmd,"agent")) return node_companion(argc-1,argv+1,"companions/fyodor_agent.mjs");
    if(!strcmp(cmd,"neutrino")) return node_companion(argc-1,argv+1,"companions/neutrino_fyodor.mjs");
#endif
    if(strcmp(cmd,"doctor") && strcmp(cmd,"chat") && strcmp(cmd,"tui") && strcmp(cmd,"gui") && strcmp(cmd,"inspect") &&
       strcmp(cmd,"monitor") && strcmp(cmd,"train") && strcmp(cmd,"bench") && strcmp(cmd,"plan") && strcmp(cmd,"serve")) return -1;
    if(argc==3 && (!strcmp(argv[2],"--help") ||
        ((!strcmp(cmd,"tui") || !strcmp(cmd,"gui")) && !strcmp(argv[2],"-h")))) {
        char *help[]={argv[0],"help",argv[1],NULL};
        return fyodor_command_run(3,help,stdin,stdout,stderr);
    }
    if(!strcmp(cmd,"doctor")) {
        if(argc!=2) {fputs("Usage: fyodor doctor\n",stderr);return 2;}
        tool_path path;
        puts("FYODOR   /   Installed commands\n");
        const char *labels[]={"Workspace and monitor","Desktop workspace","Memory planner","Benchmark","Trainer","llama.cpp chat","llama.cpp server"};
        for(int i=0;i<TOOL_COUNT;++i) {
            const char *name=locate(path,(enum tool_id)i);
            printf("  %-23s  %-9s  %s\n",labels[i],name?"found":"missing",name?name:tools[i]);
        }
        nya_companion engine;
        nya_companion_open(&engine);
        printf("  %-23s  %-9s  %s\n","Taffy engine",engine.api?"ready":"missing",
            engine.api ? "fyodor chat --engine taffy" : engine.error);
        printf("  %-23s  %-9s  %s\n","Taffy CUDA split",engine.split_active?"active":engine.split_available?"ready":"off",
            engine.split_available ? "fyodor chat --engine taffy --device cuda" : "Requires a CUDA build and live VRAM checks");
        nya_companion_close(&engine);
        puts("\nUse 'fyodor inspect MODEL.gguf' to inspect a model.");
        return 0;
    }
    if(!strcmp(cmd,"serve")) return serve(argc,argv);
    if(!strcmp(cmd,"chat")) {
        tool_path path;
        int result=fyodor_taffy_chat(argc,argv,locate(path,CHAT)!=NULL);
        return result<0 ? launch(CHAT,argv+1) : result;
    }
    if(!strcmp(cmd,"train")) return launch(TRAIN,argv+1);
    if(!strcmp(cmd,"plan")) return launch(PLAN,argv+1);
    if(!strcmp(cmd,"bench")) return launch(BENCH,argv+1);
    if(!strcmp(cmd,"tui")) return launch(TUI,argv+1);
    if(!strcmp(cmd,"gui")) return launch(GUI,argv+1);
    if(!strcmp(cmd,"inspect")) {
        if((argc!=3 && argc!=5) || (argc==5 && strcmp(argv[3],"--theme"))) {
            fputs("Usage: fyodor inspect MODEL.gguf [--theme ID]\n",stderr);
            return 2;
        }
        char *args[]={"fyodor-tui","--monitor","--model",argv[2],"--snapshot",
                      argc==5?argv[3]:NULL,argc==5?argv[4]:NULL,NULL};
        return launch(TUI,args);
    }
    char *original=argv[1];
    argv[1]="--monitor";
    int result=launch(TUI,argv);
    argv[1]=original;
    return result;
}
