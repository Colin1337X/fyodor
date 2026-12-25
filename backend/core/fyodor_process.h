#ifndef FYODOR_PROCESS_H
#define FYODOR_PROCESS_H
#ifdef _WIN32
#include <windows.h>
#include <wchar.h>
typedef wchar_t tool_path[32768];

static int tool_self(tool_path path)
{
    DWORD n=GetModuleFileNameW(NULL,path,32768);
    return n>0 && n<32768;
}

static int sibling(tool_path path, const char *name, int exe)
{
    if(!tool_self(path)) return 0;
    wchar_t *leaf=wcsrchr(path,L'\\');
    if(!leaf) return 0;
    ++leaf;
    while(*name && leaf<path+32763) {
        *leaf++=(wchar_t)(*name=='/'?'\\':*name);
        ++name;
    }
    if(*name) return 0;
    if(exe) memcpy(leaf,L".exe",5*sizeof(wchar_t)); else *leaf=0;
    DWORD flags=GetFileAttributesW(path);
    return flags!=INVALID_FILE_ATTRIBUTES && !(flags&FILE_ATTRIBUTE_DIRECTORY);
}

/* Inverse of the Windows CRT command line parser. Escape a run of slashes
   only before a quote or at the end of a quoted argument. */
static int quote(wchar_t *line, size_t *used, const wchar_t *arg)
{
    size_t n=*used;
    if(n+4>=32768) return 0;
    if(n) line[n++]=L' ';
    line[n++]=L'"';
    for(;;) {
        size_t count=0;
        while(*arg==L'\\') {++count; ++arg;}
        if(!*arg || *arg==L'"') count=2*count+(size_t)(*arg==L'"');
        if(n+count+2>=32768) return 0;
        for(size_t i=0;i<count;++i) line[n++]=L'\\';
        if(!*arg) break;
        line[n++]=*arg++;
    }
    line[n++]=L'"';
    line[n]=0;
    *used=n;
    return 1;
}

/* Let the child handle Ctrl+C. Killing this waiter would abandon a live
   child and return the prompt to the shell while generation was active. */
static BOOL WINAPI forward_interrupt(DWORD event)
{
    return event==CTRL_C_EVENT || event==CTRL_BREAK_EVENT;
}

static int execute(const wchar_t *path,char **args)
{
    wchar_t *line=malloc(65536*sizeof(*line));
    if(!line) return 1;
    wchar_t *converted=line+32768;
    size_t n=0;
    int ok=quote(line,&n,path);
    for(size_t i=1;ok && args[i];++i) {
        ok=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,args[i],-1,converted,32768)>0
            && quote(line,&n,converted);
    }
    int result=1;
    if(!ok) {
        fputs("Arguments exceed Windows command line limits or contain invalid UTF-8.\n",stderr);
        result=2;
    } else {
        STARTUPINFOW si={0};
        si.cb=sizeof(si);
        si.dwFlags=STARTF_USESTDHANDLES;
        si.hStdInput=GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput=GetStdHandle(STD_OUTPUT_HANDLE);
        si.hStdError=GetStdHandle(STD_ERROR_HANDLE);
        PROCESS_INFORMATION pi={0};
        DWORD flags=GetConsoleWindow()?0:CREATE_NO_WINDOW;
        if(CreateProcessW(path,line,NULL,NULL,TRUE,flags,NULL,NULL,&si,&pi)) {
            SetConsoleCtrlHandler(forward_interrupt,TRUE);
            CloseHandle(pi.hThread);
            DWORD code=1;
            if(WaitForSingleObject(pi.hProcess,INFINITE)==WAIT_OBJECT_0 && GetExitCodeProcess(pi.hProcess,&code))
                result=code<=255?(int)code:1;
            CloseHandle(pi.hProcess);
            SetConsoleCtrlHandler(forward_interrupt,FALSE);
        } else fprintf(stderr,"Could not start installed tool (Windows error %lu).\n",(unsigned long)GetLastError());
    }
    free(line);
    return result;
}
#else
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
typedef char tool_path[4096];

static int tool_self(tool_path path)
{
#ifdef __APPLE__
    uint32_t len=4096;
    if(_NSGetExecutablePath(path,&len)) return 0;
#else
    ssize_t len=readlink("/proc/self/exe",path,4095);
    if(len<1 || len>=4095) return 0;
    path[len]=0;
#endif
    return 1;
}

static int sibling(tool_path path, const char *name, int exe)
{
    if(!tool_self(path)) return 0;
    (void)exe;
    char *leaf=strrchr(path,'/');
    if(!leaf || (size_t)(leaf-path)+2+strlen(name)>4096) return 0;
    strcpy(leaf+1,name);
    struct stat st;
    return !stat(path,&st) && S_ISREG(st.st_mode) && !access(path,exe?X_OK:R_OK);
}

static int execute(const char *path,char **args)
{
    execv(path,args);
    perror("Could not start installed tool");
    return 1;
}
#endif


#endif
