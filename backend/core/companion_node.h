#ifndef FYODOR_COMPANION_NODE_H
#define FYODOR_COMPANION_NODE_H
#include "fyodor_process.h"

/* Never use Windows' current-directory executable search. Only use an
   explicit path, a bundled runtime or an absolute directory on PATH. */
static int companion_runtime(tool_path node)
{
#ifdef _WIN32
    DWORD n=GetEnvironmentVariableW(L"FYODOR_COMPANION_NODE",node,32768);
    if(n) {
        if(n>=32768 || n<4 || node[1]!=L':' || (node[2]!=L'\\' && node[2]!=L'/')) return 0;
        DWORD attrs=GetFileAttributesW(node);
        return attrs!=INVALID_FILE_ATTRIBUTES && !(attrs&FILE_ATTRIBUTE_DIRECTORY);
    }
    if(sibling(node,"companions/node",1)) return 1;
    const wchar_t *p=_wgetenv(L"PATH");
    while(p && *p) {
        size_t len=wcscspn(p,L";");
        if(len>=3 && p[1]==L':' && (p[2]==L'\\' || p[2]==L'/') && len<32758) {
            memcpy(node,p,len*sizeof(*p));
            wcscpy(node+len,L"\\node.exe");
            DWORD attrs=GetFileAttributesW(node);
            if(attrs!=INVALID_FILE_ATTRIBUTES && !(attrs&FILE_ATTRIBUTE_DIRECTORY)) return 1;
        }
        p+=len;
        if(*p) ++p;
    }
#else
    const char *configured=getenv("FYODOR_COMPANION_NODE");
    if(configured && *configured) {
        if(*configured!='/' || strlen(configured)>=sizeof(tool_path) || access(configured,X_OK)) return 0;
        strcpy(node,configured);
        return 1;
    }
    if(sibling(node,"companions/node",1)) return 1;
    const char *p=getenv("PATH");
    while(p && *p) {
        size_t len=strcspn(p,":");
        if(*p=='/' && len+6<=sizeof(tool_path)) {
            memcpy(node,p,len);
            strcpy(node+len,"/node");
            if(!access(node,X_OK)) return 1;
        }
        p+=len;
        if(*p) ++p;
    }
#endif
    return 0;
}

static int node_companion(int argc, char **argv, const char *source)
{
    tool_path node,script;
    if(!sibling(script,source,0)) {
        fprintf(stderr,"Missing companion %s beside Fyodor.\n",source);
        return 1;
    }
    if(!companion_runtime(node)) {
        fputs("Install Node.js or set FYODOR_COMPANION_NODE to the absolute path to node.\n",stderr);
        return 1;
    }
#ifdef _WIN32
    int bytes=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,script,-1,NULL,0,NULL,NULL);
    if(bytes<=0) return 1;
    char *runner=malloc((size_t)bytes);
    if(!runner) return 1;
    if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,script,-1,runner,bytes,NULL,NULL)) {
        free(runner);
        return 1;
    }
    _wputenv_s(L"NODE_OPTIONS",L"");
#else
    char *runner=strdup(script);
    if(!runner) return 1;
    unsetenv("NODE_OPTIONS");
#endif
    char **args=calloc((size_t)argc+3,sizeof(*args));
    if(!args) {free(runner);return 1;}
#ifdef _WIN32
    args[0]="node";
#else
    args[0]=node;
#endif
    args[1]="--";
    args[2]=runner;
    for(int i=1;i<argc;++i) args[i+2]=argv[i];
    int code=execute(node,args);
    free(args);
    free(runner);
    return code;
}
#endif
