#ifndef FYODOR_TRAIN_PROVIDER_H
#define FYODOR_TRAIN_PROVIDER_H
#include "fyodor_process.h"

/* Discover only the explicitly selected interpreter or a colocated venv.
   Never search the current directory or launch a shell. */
static int python_companion(int argc, char **argv, int probe, const char *source)
{
    tool_path python,script;
    char *runner=NULL;
    if(!sibling(script,source,0)) goto unavailable;
#ifdef _WIN32
    DWORD n=GetEnvironmentVariableW(L"FYODOR_TRAIN_PYTHON",python,32768);
    if(n) {
        if(n>=32768 || n<4 || python[1]!=L':' || (python[2]!=L'\\' && python[2]!=L'/') ||
            GetFileAttributesW(python)==INVALID_FILE_ATTRIBUTES) goto unavailable;
    } else if(!sibling(python,"training/venv/Scripts/python",1)) goto unavailable;
    int bytes=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,script,-1,NULL,0,NULL,NULL);
    if(bytes<=0 || !(runner=malloc((size_t)bytes))) return 1;
    if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,script,-1,runner,bytes,NULL,NULL)) {
        free(runner);
        return 1;
    }
#else
    const char *configured=getenv("FYODOR_TRAIN_PYTHON");
    if(configured && *configured) {
        if(*configured!='/' || strlen(configured)>=sizeof(python) || access(configured,X_OK)) goto unavailable;
        strcpy(python,configured);
    } else if(!sibling(python,"training/venv/bin/python",1)) goto unavailable;
    runner=strdup(script);
    if(!runner) return 1;
#endif
    char **args=calloc((size_t)argc+7,sizeof(*args));
    if(!args) {free(runner);return 1;}
    args[0]="python";args[1]="-I";args[2]="-B";args[3]="-u";args[4]="-X";args[5]="utf8";args[6]=runner;
#ifndef _WIN32
    args[0]=python;
#endif
    for(int i=1;i<argc;++i) args[i+6]=argv[i];
    int code=execute(python,args);
    free(args);
    free(runner);
    return code;
unavailable:
    if(probe) {
        puts("{\"native\":true,\"pytorch\":false,\"tensorflow\":false}");
        return 0;
    }
    fprintf(stderr,"Python companion %s or its environment is missing. Install the bundled environment or set FYODOR_TRAIN_PYTHON to an absolute interpreter path.\n",source);
    return 1;
}
#endif
