#include "fyodor_tui.h"
#include "fyodor_terminal.h"
#include "fyodor_cli_internal.h"
#include "fyodor_theme.h"
#include "fyodor_workspace.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LINE_CAPACITY 8192
#define LOG_CAPACITY 65536
#define HISTORY_CAPACITY 16
#define PAGE_SIZE 20
#define MAX_WIDTH 300
#define MAX_HEIGHT 100

typedef char uri_text[FYODOR_RESOURCE_URI_CAPACITY];
typedef enum { LIST, CONTENT, METADATA, REVISIONS, OUTPUT, HELP } view;
typedef enum { IDLE, COMMAND, FILTER } edit_mode;
typedef enum { PREVIEW_AUTO, PREVIEW_ON, PREVIEW_OFF } preview_mode;
typedef struct {
    char text[LINE_CAPACITY];
    size_t length,at;
    int overflow;
} edit_line;

typedef struct {
    fyodor_store *store;
    char *path,*name_space;
    fyodor_resource_summary *items;
    size_t count,selected,page,capacity;
    uri_text *cursors;
    char filter[LINE_CAPACITY];
    fyodor_resource_kind kind;
    preview_mode preview;
    int more;
    view panel;
    uint64_t revision;
    size_t scroll;
    char status[256],log[LOG_CAPACITY];
    int failed;
    char history[HISTORY_CAPACITY][LINE_CAPACITY];
    size_t history_count,history_at;
    edit_mode editing;
    edit_line entry,draft;
    const fyodor_theme *theme;
    fyodor_color_mode colors;
} tui_state;

static const char usage[]=
    "Fyodor | Resources\n\n"
    "  fyodor-tui [--store PATH] [--namespace NAME] [options]\n"
    "    Defaults to the desktop store (or FYODOR_STORE_PATH) and " FYODOR_DEFAULT_NAMESPACE ".\n"
    "    --filter TEXT          Match title, type or URI across the namespace\n"
    "    --kind KIND            Only show this resource kind (fyodor resource kinds)\n"
    "    --preview auto|on|off  Auto uses a wide split. On also stacks on narrow screens.\n"
    "    --plain                Use line commands without terminal escapes\n"
    "    --snapshot             Print one plain workspace frame and exit\n"
    "    --size COLSxROWS       Snapshot dimensions (default 108x24, max 300x100)\n"
    "    --theme ID             Choose a session theme\n"
    "    --color MODE           auto, truecolor, 256, 16 or none\n\n"
    "  fyodor-tui --themes | --licenses\n"
    "  fyodor-tui chat --model MODEL.gguf [--tokens N] [--engine taffy|llama.cpp] [--device cpu|cuda|host-ffn]\n"
    "      [--temperature F] [--top-p F] [--top-k N] [--seed N] [--kv-type TYPE]\n"
    "      [--gpu-ffn-layers N] [--threads N] [--batch N] [--draft-model FILE] [--stats]\n"
    "  fyodor-tui --monitor [--model PATH] [--metrics CSV] [--snapshot]\n\n"
    "Use / to filter resources, Enter to read, : to run a command and ? for keys.\n";

static const char help[]=
    "Browse: j/k or arrows move, Enter opens, b or Esc goes back.\n"
    "n / p       Next or previous page of 20 resources\n"
    "r           Reload from the first page with the current filter\n"
    "/           Find by title, type or URI in this namespace\n"
    "f           Limit to the selected kind or remove the kind filter\n"
    "Esc         Clear all filters from the list\n"
    "v           Toggle the live preview in the list\n"
    "            It appears beside or below the list with 14+ rows.\n"
    "Home / End  Jump to first or last row. PgUp / PgDn move by screen.\n"
    "h           Revision history, newest first\n"
    "[ / ]       Read an older or newer revision\n"
    "m           Inspect metadata and provenance, or return to content\n"
    "e           Prepare export for the displayed revision\n"
    "a           Start a note. Supply a title and optional text in quotes.\n"
    ":           Run a native command. Try :overview or :help resource\n"
    "Tab         Insert the selected URI while editing a command\n"
    "Up / Down   Recall 16 session entries and return to your draft\n"
    "Left / Right, Home / End move the cursor. Ctrl-U clears, Ctrl-W erases a word.\n"
    "t           Next color theme for this session\n"
    "q           Quit. While editing, Escape cancels the entry.\n\n"
    "Commands already have the store and namespace. Quotes group arguments.\n"
    "Backslashes are literal. Local administrator access applies.\n"
    "Launch chat with fyodor-tui chat --model MODEL.gguf\n"
    "Launch telemetry with fyodor-tui --monitor --metrics CSV\n"
    "Generation is synchronous.";

static const char plain_help[]=
    "list                 Reload the first page\n"
    "next / prev / back   Next page, previous page or show current page\n"
    "filter TEXT          Find by title, type or URI\n"
    "kind KIND / kind all Filter by type or remove that restriction\n"
    "clear                Remove all filters\n"
    "open N [REVISION]    Read a resource on this page\n"
    "meta N [REVISION]    Inspect metadata and provenance\n"
    "history N            Show the latest 20 revisions\n"
    ":COMMAND             Run a native command such as :overview\n"
    "quit                 Exit the local administrator workspace\n";

int fyodor_tui_split(char *line,char **argv,size_t capacity)
{
    return fyodor_command_split(line,argv,capacity);
}

static int parse_kind(const char *name,fyodor_resource_kind *kind)
{
    *kind=fy_cli_kind(name);
    return *kind || !strcmp(name,"all");
}

static void change_view(tui_state *state,view panel)
{
    state->panel=panel;
    state->scroll=0;
    state->revision=0;
    state->failed=0;
    state->status[0]=0;
}
static void failure(tui_state *state,const char *message)
{
    change_view(state,OUTPUT);
    state->failed=1;
    (void)snprintf(state->log,sizeof(state->log),"%s",message);
}
static int store_error(tui_state *state,fyodor_store_result result)
{
    const char *message;
    switch(result) {
        case FYODOR_STORE_NOT_FOUND: message="Resource or revision not found. Press r to reload."; break;
        case FYODOR_STORE_BUSY: message="Workspace is busy. Try again shortly."; break;
        case FYODOR_STORE_NOMEM: message="Out of memory reading this page."; break;
        case FYODOR_STORE_INVALID: message="Check the namespace, resource and revision."; break;
        default: message="Cannot read this workspace. Check the store file."; break;
    }
    failure(state,message);
    return 0;
}
static void uri_for(const fyodor_resource_summary *item,uri_text uri)
{
    (void)fyodor_resource_format(&item->ref,uri,FYODOR_RESOURCE_URI_CAPACITY);
}
static char lower_ascii(char c)
{
    return c>='A' && c<='Z'?(char)(c-'A'+'a'):c;
}
static int contains(const char *value,const char *query)
{
    if(!*query) return 1;
    for(;*value;++value) {
        size_t i=0;
        while(query[i] && lower_ascii(value[i])==lower_ascii(query[i])) ++i;
        if(!query[i]) return 1;
    }
    return 0;
}

/* The cursor before each visited page is small. Keep only one page of
 * summaries, even when a sparse filter spans a large namespace. One extra
 * matching row tells us whether a next page exists. */
static int load_page(tui_state *state,size_t index,const char *query,fyodor_resource_kind kind)
{
    uri_text after={0};
    if(index>state->page) uri_for(&state->items[state->count-1],after);
    else if(index) strcpy(after,state->cursors[index]);
    if(index>=state->capacity) {
        size_t capacity=state->capacity?2*state->capacity:16;
        if(capacity<=index || capacity>SIZE_MAX/sizeof(uri_text)) return store_error(state,FYODOR_STORE_NOMEM);
        uri_text *cursors=realloc(state->cursors,capacity*sizeof(*cursors));
        if(!cursors) return store_error(state,FYODOR_STORE_NOMEM);
        state->cursors=cursors;
        state->capacity=capacity;
    }
    uri_text cursor;
    strcpy(cursor,after);
    fyodor_resource_summary *items=calloc(PAGE_SIZE,sizeof(*items));
    if(!items) return store_error(state,FYODOR_STORE_NOMEM);
    size_t count=0,limit=*query || kind?100:PAGE_SIZE+1;
    int more=0;
    for(;;) {
        fyodor_resource_summary *batch=NULL;
        size_t n=0;
        fyodor_store_result result=fyodor_store_list(state->store,state->name_space,
            *cursor?cursor:NULL,limit,&batch,&n);
        if(result!=FYODOR_STORE_OK) {
            fyodor_resource_summaries_free(items,count);
            return store_error(state,result);
        }
        for(size_t i=0;i<n;++i) {
            uri_for(&batch[i],cursor);
            if(kind && batch[i].ref.kind!=kind) continue;
            if(!contains(batch[i].title,query) && !contains(cursor,query) &&
               !contains(fyodor_resource_kind_name(batch[i].ref.kind),query)) continue;
            if(count==PAGE_SIZE) { more=1; break; }
            items[count++]=batch[i];
            batch[i].title=NULL; /* ownership moves with the summary */
        }
        fyodor_resource_summaries_free(batch,n);
        if(more || n<limit) break;
    }
    if(index && !count) {
        fyodor_resource_summaries_free(items,count);
        return load_page(state,0,query,kind);
    }
    size_t selected=0;
    if(state->panel==OUTPUT && state->count && index==state->page && query==state->filter) {
        const fyodor_resource_ref *old=&state->items[state->selected].ref;
        for(size_t i=0;i<count;++i) {
            if(fyodor_resource_equal(old,&items[i].ref)) { selected=i; break; }
        }
    }
    fyodor_resource_summaries_free(state->items,state->count);
    state->items=items;
    state->count=count;
    state->more=more;
    state->kind=kind;
    state->page=index;
    state->selected=selected;
    strcpy(state->cursors[index],after);
    if(query!=state->filter) strcpy(state->filter,query);
    change_view(state,LIST);
    return 1;
}
static void turn_page(tui_state *state,int next)
{
    change_view(state,LIST);
    if(next && !state->more) strcpy(state->status,"End of resources. Press r for the first page.");
    else if(!next && !state->page) strcpy(state->status,"Already on the first page.");
    else (void)load_page(state,next?state->page+1:state->page-1,state->filter,state->kind);
}
static void timestamp(int64_t ms,char *out,size_t capacity)
{
    time_t seconds=(time_t)(ms/1000);
    const struct tm *utc=gmtime(&seconds);
    if(!utc || !strftime(out,capacity,"%Y-%m-%d %H:%M UTC",utc)) (void)snprintf(out,capacity,"Time unavailable");
}
static int has_selection(tui_state *state)
{
    if(state->count) return 1;
    change_view(state,LIST);
    strcpy(state->status,"Select a resource first.");
    return 0;
}
static void inspect(tui_state *state,view panel,uint64_t revision)
{
    if(!has_selection(state)) return;
    const fyodor_resource_summary *item=&state->items[state->selected];
    fyodor_resource_record record={0};
    fyodor_store_result result=fyodor_store_get(state->store,state->name_space,&item->ref,revision,&record);
    if(result!=FYODOR_STORE_OK) { (void)store_error(state,result); return; }
    change_view(state,panel);
    state->revision=record.revision;
    uri_text uri;
    uri_for(item,uri);
    char when[32];
    timestamp(record.modified_ms,when,sizeof(when));
    int length=snprintf(state->log,sizeof(state->log),"%s\n%s\nRevision %llu   %s%s\n\n%s%s%s%s",
        record.title,uri,(unsigned long long)record.revision,when,record.deleted?"   Deleted":"",
        panel==METADATA?"Metadata\n":"",panel==METADATA?record.metadata:record.content,
        panel==METADATA?"\n\nProvenance\n":"",panel==METADATA?record.provenance:"");
    fyodor_resource_record_free(&record);
    if(length<0) failure(state,"Unable to format resource.");
    else if((size_t)length>=sizeof(state->log)) {
        const char marker[]="\n[Preview truncated at 64 KiB. Use resource export for full content.]";
        memcpy(state->log+sizeof(state->log)-sizeof(marker),marker,sizeof(marker));
    }
}
static void revisions(tui_state *state)
{
    if(!has_selection(state)) return;
    const fyodor_resource_summary *item=&state->items[state->selected];
    fyodor_revision_summary *history=NULL;
    size_t count=0;
    fyodor_store_result result=fyodor_store_history(state->store,state->name_space,&item->ref,0,PAGE_SIZE,&history,&count);
    if(result!=FYODOR_STORE_OK) { (void)store_error(state,result); return; }
    change_view(state,REVISIONS);
    /* At most a 1 KiB title and 20 fixed-size rows enter this 64 KiB buffer. */
    size_t used=(size_t)snprintf(state->log,sizeof(state->log),"%s\nLatest %u revision%s\n\n",
                                item->title,(unsigned)count,count==1?"":"s");
    for(size_t i=0;i<count;++i) {
        char when[32];
        timestamp(history[i].modified_ms,when,sizeof(when));
        used+=(size_t)snprintf(state->log+used,sizeof(state->log)-used,"Revision %-6llu  %s   %s\n",
            (unsigned long long)history[i].revision,when,history[i].deleted?"Deleted":i?"":"Latest");
    }
    free(history);
}
static void step_revision(tui_state *state,int older)
{
    if(!has_selection(state)) return;
    uint64_t head=state->items[state->selected].revision;
    uint64_t current=state->revision?state->revision:head;
    if(older && current>1) --current;
    else if(!older && current<head) ++current;
    inspect(state,state->panel==METADATA?METADATA:CONTENT,current);
}

static void command(tui_state *state,char *line)
{
    char *args[96]={"fyodor","--store",state->path,"--namespace",state->name_space};
    int count=fyodor_tui_split(line,args+5,91);
    if(count<1) { failure(state,"Command syntax error: use matching quotes and at most 91 arguments."); return; }
    if(count>=2 && strcmp(args[5],"resource")==0 && strcmp(args[6],"import")==0) {
        failure(state,"Import packages through the CLI. TUI commands do not consume stdin packages.");
        return;
    }
    FILE *empty=tmpfile(),*capture=tmpfile();
    if(!empty||!capture) {
        if(empty) fclose(empty);
        if(capture) fclose(capture);
        failure(state,"Cannot create command capture.");
        return;
    }
    int code=fyodor_command_run(count+5,args,empty,capture,capture);
    fclose(empty);
    if(fflush(capture)!=0 || fseek(capture,0,SEEK_SET)!=0) failure(state,"Cannot read command output.");
    else {
        change_view(state,OUTPUT);
        state->failed=code!=0;
        size_t offset=(size_t)snprintf(state->log,sizeof(state->log),"Command exit %d\n",code);
        size_t got=fread(state->log+offset,1,sizeof(state->log)-offset-1,capture);
        state->log[offset+got]=0;
        if(fgetc(capture)!=EOF) {
            const char marker[]="\n[Output preview truncated at 64 KiB.]";
            memcpy(state->log+sizeof(state->log)-sizeof(marker),marker,sizeof(marker));
        }
        if(ferror(capture)) failure(state,"Cannot read command output.");
    }
    fclose(capture);
}

static void set_line(edit_line *line,const char *text)
{
    strcpy(line->text,text);
    line->length=line->at=strlen(text);
    line->overflow=0;
}
static void remember(tui_state *state,const char *line)
{
    if(!line[strspn(line," \t")]) return;
    if(state->history_count && !strcmp(state->history[state->history_count-1],line)) return;
    if(state->history_count==HISTORY_CAPACITY) {
        memmove(state->history,state->history+1,(HISTORY_CAPACITY-1)*LINE_CAPACITY);
        --state->history_count;
    }
    strcpy(state->history[state->history_count++],line);
}
static void recall(tui_state *state,int older)
{
    if(!state->history_count) return;
    if(older) {
        if(state->history_at==state->history_count) state->draft=state->entry;
        if(state->history_at) --state->history_at;
    } else {
        if(state->history_at==state->history_count) return;
        ++state->history_at;
    }
    if(state->history_at==state->history_count) state->entry=state->draft;
    else set_line(&state->entry,state->history[state->history_at]);
}
static void start_edit(tui_state *state,edit_mode mode,const char *initial)
{
    state->history_at=state->history_count;
    state->editing=mode;
    set_line(&state->entry,initial);
}
static void insert(edit_line *line,const char *text,size_t count)
{
    if(count>=LINE_CAPACITY-line->length) { line->overflow=1; return; }
    memmove(line->text+line->at+count,line->text+line->at,line->length-line->at+1);
    memcpy(line->text+line->at,text,count);
    line->at+=count;
    line->length+=count;
}
static size_t previous(const char *text,size_t at)
{
    if(at) {
        do { --at; } while(at && ((unsigned char)text[at]&0xc0)==0x80);
    }
    return at;
}
static void edit(tui_state *state,int key)
{
    edit_line *line=&state->entry;
    if(key==27) state->editing=IDLE;
    else if(key==13 || key==10) {
        if(line->overflow) failure(state,"Command too long; discarded.");
        else if(state->editing==FILTER) (void)load_page(state,0,line->text,state->kind);
        else {
            remember(state,line->text);
            command(state,line->text);
        }
        state->editing=IDLE;
    } else if(key==FYODOR_KEY_UP || key==FYODOR_KEY_DOWN) {
        if(state->editing==COMMAND) recall(state,key==FYODOR_KEY_UP);
    } else if(key==FYODOR_KEY_LEFT) line->at=previous(line->text,line->at);
    else if(key==FYODOR_KEY_RIGHT && line->at<line->length) {
        do { ++line->at; } while(line->at<line->length && ((unsigned char)line->text[line->at]&0xc0)==0x80);
    } else if(key==FYODOR_KEY_HOME || key==1) line->at=0;
    else if(key==FYODOR_KEY_LAST || key==5) line->at=line->length;
    else if(key==21) set_line(line,"");
    else if(key==23 || key==8 || key==127) {
        size_t start=line->at;
        if(key==23) {
            while(start && line->text[start-1]==' ') --start;
            while(start && line->text[start-1]!=' ') --start;
        } else start=previous(line->text,start);
        memmove(line->text+start,line->text+line->at,line->length-line->at+1);
        line->length-=line->at-start;
        line->at=start;
    } else if(key==9 && state->editing==COMMAND && state->count) {
        uri_text uri;
        uri_for(&state->items[state->selected],uri);
        insert(line,uri,strlen(uri));
    } else if(key>=32 && key<=255) {
        char byte=(char)key;
        insert(line,&byte,1);
    }
}

/* A screen of ASCII cells. Only this renderer emits terminal controls.
 * Snapshots and interactive frames use the same layout and safe-text path. */
typedef struct { char c; unsigned char fg,bg; } cell;
typedef struct {
    unsigned width,height,caret;
    cell rows[MAX_HEIGHT][MAX_WIDTH];
} screen;
static void band(screen *s,unsigned y,unsigned x,unsigned width,fyodor_theme_role bg)
{
    for(unsigned i=0;i<width && x+i<s->width;++i)
        s->rows[y][x+i]=(cell){' ',FYODOR_TEXT,(unsigned char)bg};
}
static void paint(screen *s,unsigned y,unsigned x,fyodor_theme_role fg,const char *ascii,size_t count)
{
    for(size_t i=0;i<count && x+i<s->width;++i) {
        cell *c=&s->rows[y][x+i];
        c->c=ascii[i];
        c->fg=(unsigned char)fg;
    }
}
static void field(screen *s,unsigned y,unsigned x,unsigned width,fyodor_theme_role fg,const char *text)
{
    char bytes[MAX_WIDTH];
    const char *p=text;
    if(x>=s->width) return;
    if(width>s->width-x) width=s->width-x;
    size_t n=fyodor_terminal_span(&p,bytes,width);
    if(*p && width>=4) {
        p=text;
        n=fyodor_terminal_span(&p,bytes,width-3);
        memcpy(bytes+n,"...",3);
        n+=3;
    }
    paint(s,y,x,fg,bytes,n);
}
static void flush_screen(const tui_state *state,const screen *s,unsigned first,int snapshot)
{
    if(!snapshot) fputs("\033[?25l",stdout);
    int fg=-1,bg=-1;
    for(unsigned y=first;y<s->height;++y) {
        const cell *row=s->rows[y];
        unsigned end=s->width;
        if(snapshot) {
            while(end && row[end-1].c==' ') --end;
        } else fprintf(stdout,"\033[%u;1H",y+1);
        for(unsigned x=0;x<end;) {
            if(!snapshot && (fg!=row[x].fg || bg!=row[x].bg)) {
                fg=row[x].fg;
                bg=row[x].bg;
                char sgr[80];
                if(fyodor_theme_sgr(state->theme,(fyodor_theme_role)fg,(fyodor_theme_role)bg,
                                    state->colors,sgr,sizeof(sgr))) fputs(sgr,stdout);
            }
            char run[MAX_WIDTH];
            unsigned start=x;
            do { run[x-start]=row[x].c; ++x; }
            while(x<end && (snapshot || (fg==row[x].fg && bg==row[x].bg)));
            (void)fwrite(run,1,x-start,stdout);
        }
        if(snapshot) fputc('\n',stdout);
    }
    if(!snapshot && s->caret) fprintf(stdout,"\033[%u;%uH\033[?25h",s->height-1,s->caret);
    (void)fflush(stdout);
}
static size_t next_row(const char **p,char *bytes,size_t width)
{
    size_t length=fyodor_terminal_span(p,bytes,width);
    if(**p=='\n') ++*p;
    return length;
}
/* Prefer a word boundary for prose. Keep a hard wrap for long tokens like
 * URIs, and leave plain command output untouched. */
static size_t display_row(const char **p,char *bytes,size_t width)
{
    const char *start=*p;
    size_t length=next_row(p,bytes,width);
    if(**p && **p!=' ' && *p>start && (*p)[-1]!='\n') {
        size_t end=length;
        while(end && bytes[end-1]!=' ') --end;
        if(end>=width/2) {
            while(*p>start && (*p)[-1]!=' ') --*p;
            length=end;
        }
    }
    return length;
}
static size_t line_count(const char *text,unsigned width)
{
    char bytes[MAX_WIDTH];
    size_t count=0;
    while(*text) { (void)display_row(&text,bytes,width); ++count; }
    return count;
}
static void wrapped(screen *s,unsigned y,unsigned height,unsigned x,unsigned width,
                    const char *text,size_t skip,fyodor_theme_role fg)
{
    char bytes[MAX_WIDTH];
    while(*text && skip) { (void)display_row(&text,bytes,width); --skip; }
    for(unsigned i=0;i<height && *text;++i) {
        size_t n=display_row(&text,bytes,width);
        paint(s,y+i,x,fg,bytes,n);
    }
}
static void header(const tui_state *state,screen *s)
{
    band(s,0,0,s->width,FYODOR_SURFACE_RAISED);
    band(s,0,0,28,FYODOR_ACCENT);
    field(s,0,1,27,FYODOR_ACCENT_TEXT,"=^..^=  Fyodor | Resources");
    if(s->width>=65) {
        field(s,0,30,s->width-53,FYODOR_TEXT,state->name_space);
        field(s,0,s->width-21,20,FYODOR_TEXT_MUTED,"local administrator");
    } else field(s,0,29,s->width-30,FYODOR_TEXT,state->name_space);
    char position[64];
    (void)snprintf(position,sizeof(position),"Page %zu   %zu item%s%s",state->page+1,state->count,
                   state->count==1?"":"s",state->more?"  +":"");
    field(s,1,2,26,FYODOR_TEXT_MUTED,position);
    if(*state->filter || state->kind) {
        unsigned x=s->width>=64?29:24;
        if(state->kind) {
            char tag[20];
            (void)snprintf(tag,sizeof(tag),"[%s]",fyodor_resource_kind_name(state->kind));
            field(s,1,x,14,FYODOR_ACCENT,tag);
            x+=(unsigned)strlen(tag)+1;
        }
        if(*state->filter) {
            field(s,1,x,1,FYODOR_ACCENT,"/");
            field(s,1,x+1,s->width-x-2,FYODOR_ACCENT,state->filter);
        }
    } else if(s->width>=80) {
        field(s,1,29,s->width-53,FYODOR_TEXT_MUTED,"/ Search title, type or URI");
        field(s,1,s->width-23,22,FYODOR_TEXT_MUTED,state->theme->name);
    } else field(s,1,29,s->width-30,FYODOR_TEXT_MUTED,"/ Search");
}
/* Navigation and rendering must agree about the number of visible rows,
 * including when the preview moves below a narrow list on resize. */
typedef struct { unsigned width,visible,preview_x,preview_y; } list_layout;
static list_layout layout(const tui_state *state,unsigned width,unsigned height)
{
    list_layout list={width,height-5,0,0};
    if(!state->count || height<14 || state->preview==PREVIEW_OFF) return list;
    if(width>=94) {
        list.width=(width-1)/2;
        if(list.width>100) list.width=100;
        list.preview_x=list.width+1;
        list.preview_y=2;
    } else if(state->preview==PREVIEW_ON) {
        list.visible/=2;
        if(list.visible>state->count) list.visible=(unsigned)state->count;
        list.preview_y=3+list.visible;
    }
    return list;
}
static void preview(const tui_state *state,screen *s,unsigned x,unsigned top)
{
    const fyodor_resource_summary *item=&state->items[state->selected];
    unsigned width=s->width-x,height=s->height-2-top;
    for(unsigned y=top;y<s->height-2;++y) band(s,y,x,width,y==top?FYODOR_SURFACE_RAISED:FYODOR_SURFACE);
    field(s,top,x+2,7,FYODOR_ACCENT,"PREVIEW");
    field(s,top,s->width-8,6,FYODOR_TEXT_MUTED,"v Hide");
    fyodor_resource_record record={0};
    if(fyodor_store_get(state->store,state->name_space,&item->ref,0,&record)!=FYODOR_STORE_OK) {
        field(s,top+1,x+2,width-3,FYODOR_ERROR,"Unavailable. Press r to reload.");
        return;
    }
    char detail[96],when[32];
    timestamp(record.modified_ms,when,sizeof(when));
    (void)snprintf(detail,sizeof(detail),"%s   r%llu   %s",fyodor_resource_kind_name(item->ref.kind),
                   (unsigned long long)record.revision,when);
    unsigned padding=height>=9?1:0;
    field(s,top+1+padding,x+2,width-4,FYODOR_TEXT,*record.title?record.title:"(Untitled)");
    field(s,top+2+padding,x+2,width-4,FYODOR_TEXT_MUTED,detail);
    wrapped(s,top+3+2*padding,height-3-3*padding,x+2,width-4,
            *record.content?record.content:"(Empty content)",0,FYODOR_TEXT);
    if(padding) field(s,s->height-3,x+2,width-4,FYODOR_ACCENT,"Enter Open   h History   m Metadata");
    fyodor_resource_record_free(&record);
}
static void browser(const tui_state *state,screen *s)
{
    list_layout list=layout(state,s->width,s->height);
    unsigned width=list.width;
    if(list.preview_y) preview(state,s,list.preview_x,list.preview_y);
    band(s,2,0,width,FYODOR_SURFACE_RAISED);
    if(!state->count) {
        int filtered=*state->filter || state->kind;
        unsigned top=s->height>=12?4:3;
        field(s,2,2,width-4,FYODOR_TEXT_MUTED,filtered?"SEARCH RESULTS":"GET STARTED");
        field(s,top,2,width-4,FYODOR_ACCENT,filtered?"No matching resources":"Your workspace is empty");
        field(s,top+1,2,width-4,FYODOR_TEXT,filtered?"Esc clears filters. / searches again.":"Press a to create your first note.");
        if(!filtered && top+3<s->height-2) {
            field(s,top+2,2,width-4,FYODOR_TEXT_MUTED,"Enter a title and optional quoted text.");
            field(s,top+3,2,width-4,FYODOR_TEXT,":resource create note Ideas \"My draft\"");
        }
        if(!filtered && top+7<s->height-2) {
            field(s,top+5,2,width-4,FYODOR_ACCENT,"Explore this workspace");
            field(s,top+6,2,width-4,FYODOR_TEXT,":overview        Show resource counts");
            field(s,top+7,2,width-4,FYODOR_TEXT,":help resource   List resource commands");
        }
        return;
    }
    unsigned date=width>=76?width-41:0;
    field(s,2,2,3,FYODOR_TEXT_MUTED,"#");
    field(s,2,6,8,FYODOR_TEXT_MUTED,"TITLE");
    if(date) field(s,2,date,20,FYODOR_TEXT_MUTED,"UPDATED");
    field(s,2,width-19,11,FYODOR_TEXT_MUTED,"KIND");
    field(s,2,width-6,5,FYODOR_TEXT_MUTED,"REV");
    size_t visible=list.visible;
    size_t start=state->selected>visible/2?state->selected-visible/2:0;
    if(state->count<=visible) start=0;
    else if(start>state->count-visible) start=state->count-visible;
    for(size_t i=start;i<state->count && i-start<visible;++i) {
        const fyodor_resource_summary *item=&state->items[i];
        unsigned y=3+(unsigned)(i-start);
        int active=state->selected==i;
        band(s,y,0,width,active?FYODOR_SELECTION:FYODOR_SURFACE);
        char index[32],revision[32];
        (void)snprintf(index,sizeof(index),"%c %2u",active?'>':' ',(unsigned)i+1);
        (void)snprintf(revision,sizeof(revision),"%llu",(unsigned long long)item->revision);
        fyodor_theme_role hint=active?FYODOR_TEXT:FYODOR_TEXT_MUTED;
        field(s,y,0,5,hint,index);
        field(s,y,6,(date?date:width-19)-7,FYODOR_TEXT,*item->title?item->title:"(Untitled)");
        if(date) {
            char when[32];
            timestamp(item->modified_ms,when,sizeof(when));
            field(s,y,date,20,hint,when);
        }
        field(s,y,width-19,11,hint,fyodor_resource_kind_name(item->ref.kind));
        field(s,y,width-6,6,hint,revision);
    }
}

static void details(tui_state *state,screen *s)
{
    static const char *labels[]={"RESOURCES","READING","METADATA","REVISION HISTORY","COMMAND OUTPUT","KEYBOARD HELP"};
    unsigned width=s->width-4;
    size_t lines=line_count(state->log,width);
    size_t visible=s->height-5;
    size_t limit=lines>visible?lines-visible:0;
    if(state->scroll>limit) state->scroll=limit;
    band(s,2,0,s->width,FYODOR_SURFACE_RAISED);
    field(s,2,2,18,state->failed?FYODOR_ERROR:FYODOR_ACCENT,labels[state->panel]);
    char progress[64];
    (void)snprintf(progress,sizeof(progress),"Line %zu / %zu",state->scroll+1,lines);
    field(s,2,s->width-21,20,FYODOR_TEXT_MUTED,progress);
    wrapped(s,3,s->height-5,2,width,state->log,state->scroll,FYODOR_TEXT);
}
static void footer(const tui_state *state,screen *s)
{
    unsigned y=s->height-2;
    band(s,y,0,s->width,FYODOR_SURFACE_RAISED);
    band(s,y+1,0,s->width,FYODOR_BACKGROUND);
    if(state->editing) {
        const edit_line *line=&state->entry;
        size_t start=line->at,used=0;
        while(start) {
            unsigned char c=(unsigned char)line->text[start-1];
            size_t n=c>=32 && c<127?1:4;
            if(used+n>s->width-4) break;
            used+=n; --start;
        }
        char bytes[MAX_WIDTH];
        const char *p=line->text+start;
        size_t n=fyodor_terminal_span(&p,bytes,s->width-3);
        field(s,y,0,1,FYODOR_ACCENT,start?"<":" ");
        field(s,y,1,1,FYODOR_TEXT,state->editing==FILTER?"/":":");
        paint(s,y,2,FYODOR_TEXT,bytes,n);
        s->caret=3+(unsigned)used;
        if(*p) field(s,y,s->width-1,1,FYODOR_ACCENT,">");
        field(s,y+1,1,s->width-2,line->overflow?FYODOR_ERROR:FYODOR_TEXT_MUTED,
              line->overflow?"Too long. Ctrl-U clears. Esc cancels.":
              state->editing==FILTER?"Enter Search   Esc Cancel   Ctrl-U Clear":
              s->width<76?"Enter Run  Esc Cancel  Tab URI  ^U Clear":
              "Enter Run   Esc Cancel   Up/Down History   Tab Insert URI   Ctrl-U Clear");
    } else {
        const char *hint="PgUp/PgDn Scroll   Home / End   b Back";
        const char *keys="b Back  j/k Scroll  : Run  ? Help  q Quit";
        if(state->panel==LIST) {
            if(!state->count) {
                hint=*state->filter || state->kind?"Esc Clear filters   / Find   r Reload":"a New note   r Reload   t Theme";
                keys=": Command   ? Help   q Quit";
            } else {
                hint=s->width>=86?"n Next  p Prev  r Reload  a New note  v Preview  f Kind  h History  m Metadata":
                    s->width>=57?"n/p Page  r Reload  a New note  v Preview  f Kind":
                    "n/p Page  r Reload  a New  v View  f Kind";
                keys=s->width>=62?"j/k Move   Enter Open   / Find   : Command   ? Help   q Quit":
                    "Enter Open  / Find  : Run  ? Help  q Quit";
            }
        } else if(state->panel==CONTENT || state->panel==METADATA || state->panel==REVISIONS) {
            hint=s->width>=56?"[ Older   ] Newer   m Metadata   e Export   h History":
                "[/] Rev  m Metadata  e Export  h History";
        }
        field(s,y,1,s->width-2,FYODOR_TEXT,*state->status?state->status:hint);
        field(s,y+1,1,s->width-2,FYODOR_ACCENT,keys);
    }
}
static void render(tui_state *state,screen *s,unsigned columns,unsigned rows,int snapshot,int entry_only)
{
    s->height=rows;
    s->width=columns-1; /* avoid terminal autowrap in the final cell */
    s->caret=0;
    unsigned start=0;
    if(columns<45 || rows<8) {
        for(unsigned y=0;y<rows;++y) band(s,y,0,s->width,FYODOR_BACKGROUND);
        field(s,0,0,s->width,FYODOR_WARNING,"Resize to 45x8 or larger. q quits.");
    } else {
        if(entry_only) start=rows-2;
        else {
            for(unsigned y=0;y<rows;++y) band(s,y,0,s->width,FYODOR_BACKGROUND);
            header(state,s);
            if(state->panel==LIST) browser(state,s);
            else details(state,s);
        }
        footer(state,s);
    }
    flush_screen(state,s,start,snapshot);
}
static void plain_lines(const char *text)
{
    char bytes[MAX_WIDTH];
    while(*text) {
        size_t n=next_row(&text,bytes,sizeof(bytes));
        (void)fwrite(bytes,1,n,stdout);
        fputc('\n',stdout);
    }
}
static void plain_list(const tui_state *state)
{
    if(state->failed) { plain_lines(state->log); return; }
    if(*state->status) plain_lines(state->status);
    if(state->kind) fprintf(stdout,"Kind: %s\n",fyodor_resource_kind_name(state->kind));
    fprintf(stdout,"Page %zu   %zu items%s\n",state->page+1,state->count,state->more?"   Next available":"");
    for(size_t i=0;i<state->count;++i) {
        fprintf(stdout,"%u ",(unsigned)(i+1));
        fyodor_terminal_text(stdout,state->items[i].title,4096);
        fprintf(stdout,"   %s   r%llu\n",fyodor_resource_kind_name(state->items[i].ref.kind),
                (unsigned long long)state->items[i].revision);
    }
}
static void plain_open(tui_state *state,char *line)
{
    char *args[3];
    int count=fyodor_tui_split(line,args,3);
    if(count<2 || !*args[1] || args[1][strspn(args[1],"0123456789")]) goto invalid;
    unsigned long index=strtoul(args[1],NULL,10);
    if(!index || index>state->count) goto invalid;
    uint64_t revision=0;
    if(count==3) {
        if(!strcmp(args[0],"history") || !*args[2] || args[2][strspn(args[2],"0123456789")]) goto invalid;
        errno=0;
        revision=strtoull(args[2],NULL,10);
        if(errno || !revision) goto invalid;
    }
    state->selected=(size_t)index-1;
    if(!strcmp(args[0],"history")) revisions(state);
    else inspect(state,!strcmp(args[0],"meta")?METADATA:CONTENT,revision);
    plain_lines(state->log);
    return;
invalid:
    fputs("Invalid resource number or revision.\n",stdout);
}
static int plain(tui_state *state)
{
    char line[LINE_CAPACITY];
    fputs("Fyodor plain terminal | local administrator\nType help for commands.\n",stdout);
    for(;;) {
        size_t length=0;
        int c,overflow=0;
        if(fflush(stdout)!=0) return 1;
        while((c=fgetc(stdin))!=EOF && c!='\n') {
            if(length<sizeof(line)-1) line[length++]=(char)c;
            else overflow=1;
        }
        if(ferror(stdin)) return 1;
        if(c==EOF && !length) break;
        if(overflow) { fputs("Command too long; discarded.\n",stdout); continue; }
        if(length && line[length-1]=='\r') --length;
        if(memchr(line,0,length) || memchr(line,'\r',length)) {
            fputs("Invalid command line. Discarded.\n",stdout);
            continue;
        }
        line[length]=0;
        if(!strcmp(line,"quit") || !strcmp(line,"q")) break;
        if(!strcmp(line,"help")) fputs(plain_help,stdout);
        else if(line[0]==':') { command(state,line+1); plain_lines(state->log); }
        else if(!strncmp(line,"open ",5) || !strncmp(line,"meta ",5) || !strncmp(line,"history ",8)) plain_open(state,line);
        else if(*line) {
            if(!strcmp(line,"next") || !strcmp(line,"prev")) turn_page(state,*line=='n');
            else if(!strcmp(line,"list")) (void)load_page(state,0,state->filter,state->kind);
            else if(!strcmp(line,"back")) change_view(state,LIST);
            else if(!strcmp(line,"clear")) (void)load_page(state,0,"",0);
            else if(!strncmp(line,"kind ",5)) {
                fyodor_resource_kind kind;
                if(!parse_kind(line+5,&kind)) { fputs("Unknown resource kind. Try :resource kinds.\n",stdout); continue; }
                (void)load_page(state,0,state->filter,kind);
            }
            else if(*line=='/' || !strncmp(line,"filter ",7)) (void)load_page(state,0,line+(*line=='/'?1:7),state->kind);
            else { fputs("Unknown command. Type help.\n",stdout); continue; }
            plain_list(state);
        }
    }
    return 0;
}

static void navigate(tui_state *state,int key,unsigned columns,unsigned rows)
{
    size_t *at=state->panel==LIST?&state->selected:&state->scroll;
    size_t step,limit;
    if(state->panel==LIST) {
        step=layout(state,columns-1,rows).visible;
        limit=state->count?state->count-1:0;
    } else {
        step=rows-5;
        size_t n=line_count(state->log,columns-5);
        limit=n>step?n-step:0;
    }
    if(*at>limit) *at=limit;
    if(key==FYODOR_KEY_HOME) *at=0;
    else if(key==FYODOR_KEY_LAST) *at=limit;
    else if(key==FYODOR_KEY_PAGE_UP) *at=*at>step?*at-step:0;
    else if(key==FYODOR_KEY_PAGE_DOWN) *at+=limit-*at<step?limit-*at:step;
    else if(key=='j' || key==FYODOR_KEY_DOWN) { if(*at<limit) ++*at; }
    else if(key=='k' || key==FYODOR_KEY_UP) { if(*at) --*at; }
}
static void action(tui_state *state,int key,unsigned columns,unsigned rows)
{
    state->status[0]=0;
    if(key==':') start_edit(state,COMMAND,"");
    else if(key=='/') start_edit(state,FILTER,state->filter);
    else if(key=='a') start_edit(state,COMMAND,"resource create note ");
    else if(key=='e' && has_selection(state)) {
        uri_text uri;
        uri_for(&state->items[state->selected],uri);
        char initial[256];
        uint64_t revision=state->revision?state->revision:state->items[state->selected].revision;
        (void)snprintf(initial,sizeof(initial),"resource export %s %llu",uri,(unsigned long long)revision);
        start_edit(state,COMMAND,initial);
    } else if(key=='?') { change_view(state,HELP); strcpy(state->log,help); }
    else if(key=='h') revisions(state);
    else if(key=='m') inspect(state,state->panel==METADATA?CONTENT:METADATA,state->revision);
    else if(key=='[' || key==']') step_revision(state,key=='[');
    else if(key=='v' && state->panel==LIST) {
        if(rows<14) strcpy(state->status,"Preview needs at least 14 rows.");
        else if(has_selection(state))
            state->preview=layout(state,columns-1,rows).preview_y?PREVIEW_OFF:PREVIEW_ON;
    } else if(key=='f' && state->panel==LIST) {
        if(state->kind || has_selection(state))
            (void)load_page(state,0,state->filter,state->kind?0:state->items[state->selected].ref.kind);
    }
    else if(key==27 && state->panel==LIST && (*state->filter || state->kind)) (void)load_page(state,0,"",0);
    else if(key=='b' || key==27 || key==FYODOR_KEY_LEFT) {
        if(state->panel==OUTPUT) (void)load_page(state,state->page,state->filter,state->kind);
        else change_view(state,LIST);
    } else if(key=='r') (void)load_page(state,0,state->filter,state->kind);
    else if(key=='n' || key=='p') turn_page(state,key=='n');
    else if(key=='t') {
        size_t i=0;
        while(fyodor_theme_at(i)!=state->theme) ++i;
        state->theme=fyodor_theme_at((i+1)%fyodor_theme_count());
        (void)snprintf(state->status,sizeof(state->status),"Theme: %s",state->theme->name);
    } else if(key==13 || key==10 || key==FYODOR_KEY_RIGHT) inspect(state,CONTENT,0);
    else navigate(state,key,columns,rows);
}
static void interactive(tui_state *state,screen *s)
{
    int dirty=1,entry_only=0;
    for(;;) {
        unsigned columns,rows;
        fyodor_terminal_size(&columns,&rows);
        int resized=columns!=s->width+1 || rows!=s->height;
        if(dirty || resized) {
            if(resized) fputs("\033[H\033[2J",stdout);
            render(state,s,columns,rows,0,entry_only && !resized);
            dirty=0;
        }
        int key=fyodor_terminal_key();
        if(key==FYODOR_KEY_END || key==3 || key==4) break;
        if(key==FYODOR_KEY_IDLE) continue;
        dirty=1;
        if(columns<45 || rows<8) {
            if(key=='q') break;
            continue;
        }
        if(state->editing) edit(state,key);
        else if(key=='q') break;
        else action(state,key,columns,rows);
        entry_only=state->editing!=IDLE;
    }
}

static int size_option(const char *text,unsigned *columns,unsigned *rows)
{
    size_t width=strspn(text,"0123456789");
    if(width<1 || width>3 || text[width]!='x') return 0;
    const char *height=text+width+1;
    if(!*height || strlen(height)>3 || height[strspn(height,"0123456789")]) return 0;
    *columns=(unsigned)strtoul(text,NULL,10);
    *rows=(unsigned)strtoul(height,NULL,10);
    return *columns>0 && *columns<=MAX_WIDTH && *rows>0 && *rows<=MAX_HEIGHT;
}
int fyodor_tui_run(int argc,char **argv)
{
    if(argc==2 && (!strcmp(argv[1],"--help") || !strcmp(argv[1],"-h"))) { fputs(usage,stdout); return 0; }
    if(argc==2 && strcmp(argv[1],"--licenses")==0) { fputs(fyodor_theme_license(),stdout); return 0; }
    if(argc==2 && strcmp(argv[1],"--themes")==0) {
        for(size_t i=0;i<fyodor_theme_count();++i) fprintf(stdout,"%s\n",fyodor_theme_at(i)->id);
        return 0;
    }
    const char *theme_id=getenv("FYODOR_THEME"),*color_id="auto",*filter="";
    char *path=NULL,*name_space=NULL;
    fyodor_resource_kind kind=0;
    preview_mode mode=PREVIEW_AUTO;
    int force_plain=0,snapshot=0,sized=0;
    unsigned columns=108,rows=24;
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--plain")) force_plain=1;
        else if(!strcmp(argv[i],"--snapshot")) snapshot=1;
        else if(!strcmp(argv[i],"--store") && !path && i+1<argc) {
            path=argv[++i];
            if(!*path || !strncmp(path,"--",2)) goto invalid;
        } else if(!strcmp(argv[i],"--namespace") && !name_space && i+1<argc) {
            name_space=argv[++i];
            if(!*name_space || !strncmp(name_space,"--",2)) goto invalid;
        } else if(!strcmp(argv[i],"--kind") && i+1<argc) {
            if(!parse_kind(argv[++i],&kind)) goto invalid;
        } else if(!strcmp(argv[i],"--preview") && i+1<argc) {
            const char *value=argv[++i];
            if(!strcmp(value,"on")) mode=PREVIEW_ON;
            else if(!strcmp(value,"off")) mode=PREVIEW_OFF;
            else if(!strcmp(value,"auto")) mode=PREVIEW_AUTO;
            else goto invalid;
        }
        else if(!strcmp(argv[i],"--theme") && i+1<argc) theme_id=argv[++i];
        else if(!strcmp(argv[i],"--color") && i+1<argc) color_id=argv[++i];
        else if(!strcmp(argv[i],"--filter") && i+1<argc) filter=argv[++i];
        else if(!strcmp(argv[i],"--size") && i+1<argc) {
            if(!size_option(argv[++i],&columns,&rows)) goto invalid;
            sized=1;
        } else goto invalid;
    }
    const fyodor_theme *theme=fyodor_theme_find(theme_id?theme_id:"fyodor");
    fyodor_color_mode colors;
    if(!theme || fyodor_theme_parse_color(color_id,&colors) || (force_plain && snapshot) ||
       (sized && !snapshot) || strlen(filter)>=LINE_CAPACITY || strpbrk(filter,"\r\n")) goto invalid;
    tui_state *state=calloc(1,sizeof(*state));
    if(!state) return 1;
    state->theme=theme; state->colors=colors;
    state->preview=mode;
    char *default_path=path?NULL:fyodor_workspace_path();
    state->path=path?path:default_path;
    state->name_space=name_space?name_space:FYODOR_DEFAULT_NAMESPACE;
    if(!state->path) {
        fputs("Cannot locate the default workspace. Supply --store PATH.\n",stderr);
        free(state);
        return 1;
    }
    fyodor_store_result result=fyodor_store_open(state->path,&state->store);
    if(result!=FYODOR_STORE_OK) {
        fprintf(stderr,"Cannot open workspace (%d).\n",(int)result);
        free(default_path);
        free(state);
        return 1;
    }
    int code=0;
    if(!load_page(state,0,filter,kind)) { fprintf(stderr,"%s\n",state->log); code=1; }
    else if(force_plain) code=plain(state);
    else {
        screen *s=calloc(1,sizeof(*s));
        if(!s) code=1;
        else if(snapshot) { render(state,s,columns,rows,1,0); code=ferror(stdout)?1:0; }
        else if(fyodor_terminal_begin()) { interactive(state,s); fyodor_terminal_end(); }
        else code=plain(state);
        free(s);
    }
    fyodor_resource_summaries_free(state->items,state->count);
    fyodor_store_close(state->store);
    free(state->cursors);
    free(default_path);
    free(state);
    return code;
invalid:
    fputs(usage,stderr);
    return 2;
}
