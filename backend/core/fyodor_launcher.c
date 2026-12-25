#include "fyodor_client.h"
#include "fyodor_tools.h"
#include "fyodor_workspace.h"
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <wchar.h>
#else
#include <unistd.h>
#endif

#define LINE_CAPACITY 8192
#define MAX_ARGUMENTS 96

static int interactive(void)
{
#ifdef _WIN32
    DWORD mode;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE),&mode) &&
           GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE),&mode);
#else
    return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
#endif
}

/* Read complete terminal lines only. Discard the entire line on overflow,
   including any suffix that could otherwise become a second command. */
static int read_command(char line[LINE_CAPACITY])
{
    if(fflush(stdout)) return 0;
#ifdef _WIN32
    WCHAR wide[LINE_CAPACITY];
    DWORD len;
    int overflow=0;
    do {
        if(!ReadConsoleW(GetStdHandle(STD_INPUT_HANDLE),wide,LINE_CAPACITY,&len,NULL) ||
           !len || wide[0]==26) return 0;
        if(wide[len-1]=='\n') break;
        overflow=1;
    } while(1);
    if(overflow) return -1;
    wide[--len]=0;
    if(len && wide[len-1]=='\r') wide[--len]=0;
    if(wcslen(wide)!=len || !WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,
        wide,-1,line,LINE_CAPACITY,NULL,NULL)) return -1;
#else
    int ch,overflow=0;
    size_t len=0;
    while((ch=getchar())!='\n') {
        if(ch==EOF) return 0;
        if(!ch || len>=LINE_CAPACITY-1) overflow=1;
        else line[len++]=(char)ch;
    }
    if(overflow) return -1;
    line[len]=0;
#endif
    return 1;
}

static int quit(const char *word)
{
    return !strcmp(word,"q") || !strcmp(word,"quit") || !strcmp(word,"exit");
}

static void prompt_command(int count,char **argv)
{
    char **words=argv+1;
    if(!strcmp(words[0],"cli") && count==1) {
        puts("Already at the CLI. Type help for commands or menu to switch.");
        return;
    }
    char **cmd=words+(!strcmp(words[0],"cli")?1:0);
    if(!strcmp(cmd[0],"--store") && cmd[1] && cmd[2] && !strcmp(cmd[2],"--namespace") &&
       cmd[3] && cmd[4]) cmd+=4;
    if(!strcmp(cmd[0],"resource") && cmd[1] && !strcmp(cmd[1],"import") &&
       (!cmd[2] || (strcmp(cmd[2],"--help") && strcmp(cmd[2],"-h")))) {
        fputs("Run resource import from your system shell with the package on stdin.\n",stderr);
        return;
    }
    if(!strcmp(words[0],"resource") || !strcmp(words[0],"overview") || !strcmp(words[0],"context")) {
        char *path=fyodor_workspace_path();
        if(!path) {
            fputs("Cannot locate your workspace. Set FYODOR_STORE_PATH or specify --store and --namespace.\n",stderr);
            return;
        }
        char *args[MAX_ARGUMENTS+6]={"fyodor","--store",path,"--namespace",FYODOR_DEFAULT_NAMESPACE};
        memcpy(args+5,words,((size_t)count+1)*sizeof(*words));
        fyodor_prompt_command(args);
        free(path);
    } else {
        fyodor_prompt_command(argv);
    }
}

static int session(int cli)
{
    char line[LINE_CAPACITY],*args[MAX_ARGUMENTS+2]={"fyodor"};
    for(;;) {
        if(cli)
            puts("\nFyodor  /  CLI\n\n"
                 "  Try help, doctor or overview.\n"
                 "  Workspace commands use local administrator access.\n"
                 "  Type menu to switch or exit to quit.\n");
        else
            printf("\nFyodor  /  Choose an interface\n\n"
                   "  1   CLI   Command prompt\n"
                   "  2   TUI   Terminal workspace%s\n"
                   "  3   GUI   Desktop workspace%s\n"
                   "  q         Quit\n\n",
                   fyodor_interface_available(0)?"":"  (not installed)",
                   fyodor_interface_available(1)?"":"  (not installed)");
        for(;;) {
            fputs(cli?"fyodor> ":"Choose 1-3 or q > ",stdout);
            int result=read_command(line);
            if(!result) { putchar('\n'); return 0; }
            if(result<0) { fputs("Invalid or overlong input discarded.\n",stderr); continue; }
            int count=fyodor_command_split(line,args+1,MAX_ARGUMENTS);
            if(count<0) { fputs("Check quotes and use at most 96 arguments.\n",stderr); continue; }
            if(!count) continue;
            args[count+1]=NULL;
            char *word=args[1];
            if(!cli)
                for(char *p=word;*p;++p)
                    if(*p>='A' && *p<='Z') *p=(char)(*p+'a'-'A');
            if(count==1 && quit(word)) return 0;
            if(cli) {
                if(count==1 && !strcmp(word,"menu")) { cli=0; break; }
                prompt_command(count,args);
            } else if(count==1 && (!strcmp(word,"1") || !strcmp(word,"cli"))) {
                cli=1;
                break;
            } else if(count==1 && (!strcmp(word,"2") || !strcmp(word,"tui") ||
                                   !strcmp(word,"3") || !strcmp(word,"gui"))) {
                int desktop=*word=='3' || *word=='g';
                if(!fyodor_interface_available(desktop)) {
                    puts("That interface is missing. Run doctor in the CLI to check the installation.");
                    continue;
                }
                args[1]=desktop?"gui":"tui";
                return fyodor_tools_run(2,args);
            } else {
                puts("Choose 1 (CLI), 2 (TUI), 3 (GUI) or q.");
            }
        }
    }
}

int fyodor_launcher_run(int argc,char **argv)
{
    /* Preserve the existing usage error for bare calls in scripts. */
    if(argc==1 && interactive()) return session(0);
    if(argc>=2 && !strcmp(argv[1],"cli")) {
        if(argc==2 && interactive()) return session(1);
        if(argc==2 || (argc==3 && (!strcmp(argv[2],"--help") || !strcmp(argv[2],"-h")))) {
            char *help[]={argv[0],"help","cli",NULL};
            return fyodor_command_run(3,help,stdin,stdout,stderr);
        }
        --argc;
        ++argv;
    }
    int result=fyodor_tools_run(argc,argv);
    return result<0?fyodor_command_run(argc,argv,stdin,stdout,stderr):result;
}
