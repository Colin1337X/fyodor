#include "fyodor_terminal.h"
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
static HANDLE input_handle, output_handle;
static DWORD input_mode, output_mode;
static unsigned char pending_utf8[4];
static int pending_at, pending_count;
static WCHAR pending_high;
#else
#include <unistd.h>
#include <termios.h>
#include <sys/ioctl.h>
#include <poll.h>
static struct termios saved_mode;
static int pending_key=FYODOR_KEY_IDLE;
#endif
static int active;
static volatile sig_atomic_t interrupted;
static void (*saved_int)(int), (*saved_term)(int);
static void on_signal(int number) { (void)number; interrupted=1; }
void fyodor_terminal_end(void)
{
    if(!active) return;
    fputs("\033[0m\033[?25h\033[?1049l",stdout); (void)fflush(stdout);
#ifdef _WIN32
    (void)SetConsoleMode(input_handle,input_mode);
    (void)SetConsoleMode(output_handle,output_mode);
#else
    (void)tcsetattr(STDIN_FILENO,TCSANOW,&saved_mode);
#endif
    (void)signal(SIGINT,saved_int); (void)signal(SIGTERM,saved_term);
    active=0;
}
int fyodor_terminal_begin(void)
{
    if(active) return 1;
    const char *term=getenv("TERM");
    if(term && strcmp(term,"dumb")==0) return 0;
#ifdef _WIN32
    pending_at=0; pending_count=0; pending_high=0;
    input_handle=GetStdHandle(STD_INPUT_HANDLE); output_handle=GetStdHandle(STD_OUTPUT_HANDLE);
    if(!GetConsoleMode(input_handle,&input_mode)||!GetConsoleMode(output_handle,&output_mode)) return 0;
    if(!SetConsoleMode(output_handle,output_mode|ENABLE_VIRTUAL_TERMINAL_PROCESSING)) return 0;
    if(!SetConsoleMode(input_handle,(input_mode|ENABLE_WINDOW_INPUT)&
        ~(DWORD)(ENABLE_LINE_INPUT|ENABLE_ECHO_INPUT|ENABLE_PROCESSED_INPUT))) {
        (void)SetConsoleMode(output_handle,output_mode); return 0;
    }
#else
    if(!isatty(STDIN_FILENO)||!isatty(STDOUT_FILENO)||tcgetattr(STDIN_FILENO,&saved_mode)!=0) return 0;
    pending_key=FYODOR_KEY_IDLE;
    struct termios raw=saved_mode;
    raw.c_lflag &= (tcflag_t)~(ICANON|ECHO|ISIG);
    raw.c_iflag &= (tcflag_t)~(IXON|ICRNL);
    raw.c_cc[VMIN]=0; raw.c_cc[VTIME]=1;
    if(tcsetattr(STDIN_FILENO,TCSANOW,&raw)!=0) return 0;
#endif
    active=1; interrupted=0;
    saved_int=signal(SIGINT,on_signal); saved_term=signal(SIGTERM,on_signal);
    if(atexit(fyodor_terminal_end)!=0) { fyodor_terminal_end(); return 0; }
    fputs("\033[?1049h\033[?25l",stdout); (void)fflush(stdout); return 1;
}
void fyodor_terminal_size(unsigned *columns,unsigned *rows)
{
    *columns=80; *rows=24;
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO info;
    /* CONOUT$ follows the active alternate buffer; the saved stdout handle
     * may still refer to the original screen after DECSET 1049. */
    HANDLE screen=CreateFileW(L"CONOUT$",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,NULL,OPEN_EXISTING,0,NULL);
    if(screen!=INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(screen,&info)) {
        *columns=(unsigned)(info.srWindow.Right-info.srWindow.Left+1);
        *rows=(unsigned)(info.srWindow.Bottom-info.srWindow.Top+1);
    }
    if(screen!=INVALID_HANDLE_VALUE) (void)CloseHandle(screen);
#else
    struct winsize size;
    if(ioctl(STDOUT_FILENO,TIOCGWINSZ,&size)==0) { *columns=size.ws_col; *rows=size.ws_row; }
#endif
    if(*columns<1) *columns=1;
    if(*columns>300) *columns=300;
    if(*rows<1) *rows=1;
    if(*rows>100) *rows=100;
}
/* Decode terminal key sequences while keeping a quick key after Escape. */
int fyodor_terminal_decode_key(int (*reader)(void *),void *context,int *pending)
{
    int key=*pending;
    *pending=FYODOR_KEY_IDLE;
    if(key==FYODOR_KEY_IDLE) key=reader(context);
    if(key!=27) return key;
    key=reader(context);
    if(key!='[' && key!='O') {
        if(key!=FYODOR_KEY_IDLE) *pending=key;
        return 27;
    }
    unsigned parameter=0; int parameter_done=0,csi=key=='[';
    for(unsigned i=0;i<64;++i) {
        key=reader(context);
        if(key<0) return key;
        if(key>=0x40 && key<=0x7e) {
            if(key=='A') return FYODOR_KEY_UP;
            if(key=='B') return FYODOR_KEY_DOWN;
            if(key=='C') return FYODOR_KEY_RIGHT;
            if(key=='D') return FYODOR_KEY_LEFT;
            if(key=='H') return FYODOR_KEY_HOME;
            if(key=='F') return FYODOR_KEY_LAST;
            if(key=='~' && csi) {
                if(parameter==1 || parameter==7) return FYODOR_KEY_HOME;
                if(parameter==4 || parameter==8) return FYODOR_KEY_LAST;
                if(parameter==5) return FYODOR_KEY_PAGE_UP;
                if(parameter==6) return FYODOR_KEY_PAGE_DOWN;
            }
            return FYODOR_KEY_IDLE;
        }
        if(key<0x20 || key>0x3f) { *pending=key; return FYODOR_KEY_IDLE; }
        if(!parameter_done && key>='0' && key<='9') {
            if(parameter<1000) parameter=parameter*10+(unsigned)(key-'0');
        } else parameter_done=1;
    }
    return FYODOR_KEY_IDLE;
}
#ifndef _WIN32
static int terminal_byte(void *context)
{
    (void)context;
    struct pollfd fd={STDIN_FILENO,POLLIN,0};
    int ready=poll(&fd,1,100);
    if(ready<0) return interrupted?FYODOR_KEY_END:FYODOR_KEY_IDLE;
    if(ready==0) return FYODOR_KEY_IDLE;
    unsigned char byte;
    if(read(STDIN_FILENO,&byte,1)!=1) return FYODOR_KEY_END;
    return byte;
}
#endif
int fyodor_terminal_key(void)
{
    if(interrupted) return FYODOR_KEY_END;
#ifdef _WIN32
    if(pending_at<pending_count) return pending_utf8[pending_at++];
    DWORD wait=WaitForSingleObject(input_handle,100);
    if(wait==WAIT_TIMEOUT) return FYODOR_KEY_IDLE;
    if(wait!=WAIT_OBJECT_0) return FYODOR_KEY_END;
    INPUT_RECORD record; DWORD got=0;
    if(!ReadConsoleInputW(input_handle,&record,1,&got)||got==0) return FYODOR_KEY_END;
    if(record.EventType!=KEY_EVENT||!record.Event.KeyEvent.bKeyDown) return FYODOR_KEY_IDLE;
    KEY_EVENT_RECORD key=record.Event.KeyEvent;
    if(key.wVirtualKeyCode==VK_UP || key.wVirtualKeyCode==VK_DOWN ||
       key.wVirtualKeyCode==VK_LEFT || key.wVirtualKeyCode==VK_RIGHT ||
       key.wVirtualKeyCode==VK_HOME || key.wVirtualKeyCode==VK_END ||
       key.wVirtualKeyCode==VK_PRIOR || key.wVirtualKeyCode==VK_NEXT ||
       key.uChar.UnicodeChar==0) pending_high=0;
    if(key.wVirtualKeyCode==VK_UP) return FYODOR_KEY_UP;
    if(key.wVirtualKeyCode==VK_DOWN) return FYODOR_KEY_DOWN;
    if(key.wVirtualKeyCode==VK_LEFT) return FYODOR_KEY_LEFT;
    if(key.wVirtualKeyCode==VK_RIGHT) return FYODOR_KEY_RIGHT;
    if(key.wVirtualKeyCode==VK_HOME) return FYODOR_KEY_HOME;
    if(key.wVirtualKeyCode==VK_END) return FYODOR_KEY_LAST;
    if(key.wVirtualKeyCode==VK_PRIOR) return FYODOR_KEY_PAGE_UP;
    if(key.wVirtualKeyCode==VK_NEXT) return FYODOR_KEY_PAGE_DOWN;
    if(key.uChar.UnicodeChar==0) return FYODOR_KEY_IDLE;
    WCHAR c=key.uChar.UnicodeChar,units[2];
    WCHAR high=pending_high; pending_high=0;
    if(c>=0xd800 && c<=0xdbff) { pending_high=c; return FYODOR_KEY_IDLE; }
    int unit_count=1; units[0]=c;
    if(c>=0xdc00 && c<=0xdfff) {
        if(!high) return FYODOR_KEY_IDLE;
        units[0]=high; units[1]=c; unit_count=2;
    }
    pending_count=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,units,unit_count,
        (char *)pending_utf8,4,NULL,NULL);
    pending_at=0;
    if(pending_count<=0) return FYODOR_KEY_IDLE;
    return pending_utf8[pending_at++];
#else
    return fyodor_terminal_decode_key(terminal_byte,NULL,&pending_key);
#endif
}
static size_t glyph(unsigned char c,char out[4])
{
    static const char hex[]="0123456789abcdef";
    if(c>=32 && c<127) { out[0]=(char)c; return 1; }
    out[0]='\\'; out[1]='x'; out[2]=hex[c>>4]; out[3]=hex[c&15];
    return 4;
}
size_t fyodor_terminal_span(const char **text,char *buffer,size_t width)
{
    size_t used=0;
    while(**text && **text!='\n' && used<width) {
        char bytes[4];
        size_t n=glyph((unsigned char)**text,bytes);
        if(n>width-used) break;
        memcpy(buffer+used,bytes,n);
        used+=n;
        ++*text;
    }
    return used;
}
void fyodor_terminal_text(FILE *out,const char *text,size_t limit)
{
    const unsigned char *p=(const unsigned char *)text;
    size_t written=0;
    while(*p && written<limit) {
        char bytes[4];
        size_t n=glyph(*p++,bytes);
        if(n>limit-written) break;
        (void)fwrite(bytes,1,n,out);
        written+=n;
    }
}
void fyodor_terminal_text_tail(FILE *out,const char *text,size_t limit)
{
    const unsigned char *first=(const unsigned char *)text;
    const unsigned char *end=first+strlen(text),*start=end;
    size_t used=0;
    while(start>first) {
        unsigned char c=start[-1]; size_t width=c>=32&&c<127?1:4;
        if(width>limit-used) break;
        used+=width; --start;
    }
    if(start>first) {
        size_t dots=limit<3?limit:3;
        for(size_t i=0;i<dots;++i) fputc('.',out);
        limit-=dots; start=end; used=0;
        while(start>first) {
            unsigned char c=start[-1]; size_t width=c>=32&&c<127?1:4;
            if(width>limit-used) break;
            used+=width; --start;
        }
    }
    fyodor_terminal_text(out,(const char *)start,limit);
}
