#include "fyodor_cli_internal.h"

#include <string.h>
#include <time.h>

/* Local administrator views. Keep the store as the only persistence API.
 * No content reads during browse, title search or the workspace overview. */
typedef struct {
    const char *query, *after;
    size_t limit;
    fyodor_resource_kind kind;
    int json;
} list_options;

static fyodor_resource_kind parse_kind(const char *name)
{
    for (int n=FYODOR_RESOURCE_MODEL; n<=FYODOR_RESOURCE_WORKFLOW; ++n) {
        fyodor_resource_kind kind=(fyodor_resource_kind)n;
        if (!strcmp(fyodor_resource_kind_name(kind),name)) return kind;
    }
    return (fyodor_resource_kind)0;
}

static int standalone(fyodor_resource_kind kind)
{
    return kind && kind!=FYODOR_RESOURCE_WORLD_LORE && kind!=FYODOR_RESOURCE_WORLD_SAVE
        && kind!=FYODOR_RESOURCE_AGENT_RUN;
}

static int print_kinds(FILE *output)
{
    fputs("Fyodor  /  Resource kinds\n\n",output);
    for (int n=FYODOR_RESOURCE_MODEL; n<=FYODOR_RESOURCE_WORKFLOW; ++n) {
        fyodor_resource_kind kind=(fyodor_resource_kind)n;
        fprintf(output,"  %-14s  %s\n",fyodor_resource_kind_name(kind),
                standalone(kind)?"id, create or import":"import with an existing parent");
    }
    return ferror(output)?1:0;
}

/* The store validates UTF-8 before returning text. Bound the source bytes,
 * keep complete scalars, and make escape, bidi and C1 controls visible. */
static int display_text(FILE *out, const char *text, size_t max_bytes, size_t max_lines)
{
    const unsigned char *p=(const unsigned char *)text;
    size_t remaining=max_bytes;
    while (*p && remaining && max_lines) {
        size_t n=(*p<0x80)?1u:(*p<0xe0)?2u:(*p<0xf0)?3u:4u;
        if (n>remaining) break;
        if (*p=='\n') {
            fputc('\n',out);
            --max_lines;
        } else if (*p=='\t') fputs("    ",out);
        else if (*p<32 || *p==127) fprintf(out,"\\x%02X",(unsigned)*p);
        else if (n==2 && p[0]==0xc2 && p[1]<=0x9f)
            fprintf(out,"\\u%04X",(unsigned)p[1]);
        else if (n==3 && p[0]==0xe2 && ((p[1]==0x80 && (p[2]==0x8e || p[2]==0x8f ||
                 (p[2]>=0xa8 && p[2]<=0xae))) || (p[1]==0x81 && p[2]>=0xa6 && p[2]<=0xa9)))
            fprintf(out,"\\u%04X",0x2000u+(unsigned)(p[1]-0x80)*64u+(unsigned)(p[2]-0x80));
        else fwrite(p,1,n,out);
        remaining-=n;
        p+=n;
    }
    return *p!=0;
}

static void timestamp(FILE *out, int64_t millis)
{
    time_t seconds=(time_t)(millis/1000);
    char date[40];
    struct tm *value=gmtime(&seconds);
    if (value && strftime(date,sizeof(date),"%Y-%m-%d %H:%M UTC",value)) fputs(date,out);
    else fprintf(out,"%lld ms UTC",(long long)millis);
}

static unsigned char folded(unsigned char c)
{
    return (c>='A' && c<='Z')?(unsigned char)(c+('a'-'A')):c;
}

static int contains(const char *text, const char *query)
{
    const unsigned char *needle=(const unsigned char *)query;
    for (const unsigned char *p=(const unsigned char *)text; *p; ++p) {
        size_t i=0;
        while (needle[i] && folded(p[i])==folded(needle[i])) ++i;
        if (!needle[i]) return 1;
    }
    return 0;
}

static int parse_options(int argc, char **argv, list_options *options, FILE *error)
{
    const char *command=argv[0];
    int i=1;
    if (!strcmp(command,"find")) {
        if (i==argc || !argv[i][0] || strlen(argv[i])>1024)
            return fy_cli_usage_error(error,"resource",command,"Supply a query of 1 to 1024 UTF-8 bytes.");
        options->query=argv[i++];
    }
    while (i<argc) {
        const char *flag=argv[i++];
        if (!strcmp(flag,"--json") && !options->json) options->json=1;
        else if (!strcmp(flag,"--kind") && !options->kind && i<argc) {
            options->kind=parse_kind(argv[i++]);
            if (!options->kind)
                return fy_cli_usage_error(error,"resource",command,"Unknown kind. Try fyodor resource kinds.");
        } else if (!strcmp(flag,"--limit") && !options->limit && i<argc) {
            uint64_t limit;
            if (!fy_cli_revision(argv[i++],&limit) || limit<1 || limit>100)
                return fy_cli_usage_error(error,"resource",command,"Use --limit with an integer from 1 to 100.");
            options->limit=(size_t)limit;
        } else if (!strcmp(flag,"--after") && !options->after && i<argc) {
            fyodor_resource_ref ref;
            options->after=argv[i++];
            if (fyodor_resource_parse(options->after,strlen(options->after),&ref)!=FYODOR_RESOURCE_OK)
                return fy_cli_usage_error(error,"resource",command,"Use --after with the last full resource URI.");
        } else return fy_cli_usage_error(error,"resource",command,"Unknown, repeated or incomplete option.");
    }
    if (!options->limit) options->limit=10;
    return 0;
}

static void print_row(FILE *out, const fyodor_resource_summary *item, const char *uri)
{
    fprintf(out,"  %-12s  %5llu    ",fyodor_resource_kind_name(item->ref.kind),
            (unsigned long long)item->revision);
    if (!item->title[0]) fputs("(untitled)",out);
    else if (display_text(out,item->title,55,1)) fputs("...",out);
    fprintf(out,"\n    %s\n",uri);
}

static int browse(fyodor_store *store, const char *name_space, const list_options *options,
                  FILE *output, FILE *error)
{
    char cursor[FYODOR_RESOURCE_URI_CAPACITY], last[FYODOR_RESOURCE_URI_CAPACITY];
    const char *after=options->after;
    size_t shown=0;
    int more=0;
    for (;;) {
        fyodor_resource_summary *items=NULL;
        size_t count=0;
        int code=fy_cli_status(fyodor_store_list(store,name_space,after,100,&items,&count),error);
        if (code) return code;
        for (size_t i=0; i<count; ++i) {
            const fyodor_resource_summary *item=&items[i];
            (void)fyodor_resource_format(&item->ref,cursor,sizeof(cursor));
            if (options->kind && item->ref.kind!=options->kind) continue;
            if (options->query && !contains(item->title,options->query) && !contains(cursor,options->query)) continue;
            if (shown==options->limit) { more=1; break; }
            if (options->json) fy_cli_summary(output,cursor,item);
            else {
                if (!shown) fprintf(output,"Fyodor  /  %s  /  %s\n\n  Kind              Rev    Title\n",
                                    name_space,options->query?"Search results":"Resources");
                print_row(output,item,cursor);
                strcpy(last,cursor);
            }
            ++shown;
        }
        fyodor_resource_summaries_free(items,count);
        if (ferror(output)) return 1;
        if (count<100 || more) break;
        after=cursor;
    }
    if (!options->json) {
        if (!shown) {
            if (options->query || options->kind || options->after)
                fputs("No matches. Try a different query or clear the filters.\n",output);
            else fputs("No live resources. Start with resource create note Ideas.\n",output);
        } else {
            fprintf(output,"\n%zu shown. Preview with resource show URI.\n",shown);
            if (more) fprintf(output,"Continue with --after %s\n",last);
        }
    }
    return ferror(output)?1:0;
}

static int show(fyodor_store *store, const char *name_space, const fyodor_resource_ref *ref,
                const char *uri, uint64_t revision, FILE *output, FILE *error)
{
    fyodor_resource_record record={0};
    int code=fy_cli_status(fyodor_store_get(store,name_space,ref,revision,&record),error);
    if (code) return code;
    fprintf(output,"Fyodor  /  %s  /  %s\n\n",name_space,fyodor_resource_kind_name(record.ref.kind));
    if (!record.title[0]) fputs("(untitled)",output);
    else (void)display_text(output,record.title,1024,1);
    fprintf(output,"\n%s\nRevision %llu%s   |   %zu bytes   |   ",uri,
            (unsigned long long)record.revision,record.deleted?" (deleted)":"",strlen(record.content));
    timestamp(output,record.modified_ms);
    fputs("\n\n",output);
    if (!record.content[0]) fputs("(empty)\n",output);
    else {
        int truncated=display_text(output,record.content,4096,40);
        if (truncated || record.content[strlen(record.content)-1]!='\n') fputc('\n',output);
        if (truncated) fputs("\n[Preview truncated. Use resource export for the complete package.]\n",output);
    }
    fyodor_resource_record_free(&record);
    return ferror(output)?1:0;
}

enum { RECENT_LIMIT=3 };
typedef struct {
    char title[1025];
    char uri[FYODOR_RESOURCE_URI_CAPACITY];
    uint64_t revision;
    int64_t modified_ms;
} recent_item;

static void keep_recent(recent_item recent[RECENT_LIMIT], const fyodor_resource_summary *item,
                        const char *uri)
{
    size_t i=0;
    while (i<RECENT_LIMIT && recent[i].uri[0] && recent[i].modified_ms>=item->modified_ms) ++i;
    if (i==RECENT_LIMIT) return;
    for (size_t j=RECENT_LIMIT-1; j>i; --j) recent[j]=recent[j-1];
    strcpy(recent[i].title,item->title);
    strcpy(recent[i].uri,uri);
    recent[i].revision=item->revision;
    recent[i].modified_ms=item->modified_ms;
}

static int workspace_overview(fyodor_store *store, const char *name_space, int json,
                              FILE *output, FILE *error)
{
    size_t total=0, counts[FYODOR_RESOURCE_WORKFLOW+1]={0};
    char cursor[FYODOR_RESOURCE_URI_CAPACITY]="";
    recent_item recent[RECENT_LIMIT]={0};
    for (;;) {
        fyodor_resource_summary *items=NULL;
        size_t count=0;
        int code=fy_cli_status(fyodor_store_list(store,name_space,cursor[0]?cursor:NULL,100,&items,&count),error);
        if (code) return code;
        for (size_t i=0; i<count; ++i) {
            (void)fyodor_resource_format(&items[i].ref,cursor,sizeof(cursor));
            ++counts[items[i].ref.kind];
            keep_recent(recent,&items[i],cursor);
        }
        total+=count;
        fyodor_resource_summaries_free(items,count);
        if (count<100) break;
    }
    if (json) {
        fputs("{\"namespace\":",output);
        fy_cli_json_string(output,name_space);
        fprintf(output,",\"total\":%zu,\"kinds\":{",total);
    } else fprintf(output,"Fyodor  /  %s  /  Overview\n\n  %zu live resource%s\n",name_space,total,total==1?"":"s");
    int comma=0;
    for (int k=FYODOR_RESOURCE_MODEL; k<=FYODOR_RESOURCE_WORKFLOW; ++k) {
        if (!counts[k]) continue;
        const char *kind=fyodor_resource_kind_name((fyodor_resource_kind)k);
        if (json) fprintf(output,"%s\"%s\":%zu",comma?",":"",kind,counts[k]);
        else fprintf(output,"  %-14s %5zu\n",kind,counts[k]);
        comma=1;
    }
    if (json) fputs("},\"recent\":[",output);
    else if (total) fputs("\nRecent changes\n",output);
    for (size_t i=0; i<RECENT_LIMIT && recent[i].uri[0]; ++i) {
        const recent_item *item=&recent[i];
        if (json) {
            fprintf(output,"%s{\"uri\":\"%s\",\"title\":",i?",":"",item->uri);
            fy_cli_json_string(output,item->title);
            fprintf(output,",\"revision\":%llu,\"modified_ms\":%lld}",(unsigned long long)item->revision,
                    (long long)item->modified_ms);
        } else {
            fputs("  ",output);
            timestamp(output,item->modified_ms);
            fprintf(output,"   r%llu   ",(unsigned long long)item->revision);
            if (!item->title[0]) fputs("(untitled)",output);
            else if (display_text(output,item->title,44,1)) fputs("...",output);
            fprintf(output,"\n    %s\n",item->uri);
        }
    }
    if (json) fputs("]}\n",output);
    else if (total) fputs("\nUse resource browse to see the list or resource show URI to read a copy.\n",output);
    else fputs("\nStart with resource create note Ideas or resource import.\n",output);
    return ferror(output)?1:0;
}

int fy_cli_workspace(const char *path, const char *name_space, int argc, char **argv,
                     FILE *output, FILE *error)
{
    const char *cmd=argv[0];
    int overview=!strcmp(cmd,"overview"), create=!strcmp(cmd,"create"), id=!strcmp(cmd,"id");
    int preview=!strcmp(cmd,"show"), kinds=!strcmp(cmd,"kinds");
    fyodor_resource_ref ref={0};
    uint64_t revision=0;
    char uri[FYODOR_RESOURCE_URI_CAPACITY];
    list_options options={0};
    if (kinds) {
        if (argc!=1) return fy_cli_usage_error(error,"resource",cmd,"This command takes no arguments.");
        return print_kinds(output);
    }
    if (overview) {
        if (argc>2 || (argc==2 && strcmp(argv[1],"--json")))
            return fy_cli_usage_error(error,NULL,cmd,"Use overview alone or with --json.");
        options.json=argc==2;
    } else if (create || id) {
        if ((id && argc!=2) || (create && argc!=3 && argc!=4) ||
            !standalone(ref.kind=parse_kind(argv[1])))
            return fy_cli_usage_error(error,"resource",cmd,"Supply a top-level kind. Try fyodor resource kinds.");
        if (create && (!argv[2][0] || strlen(argv[2])>1024 || (argc==4 && strlen(argv[3])>FYODOR_STORE_CONTENT_LIMIT)))
            return fy_cli_usage_error(error,"resource",cmd,"Use a title of 1 to 1024 bytes and text up to 1 MiB.");
        if (fyodor_uuid_generate(&ref.id)!=FYODOR_RESOURCE_OK ||
            fyodor_resource_format(&ref,uri,sizeof(uri))!=FYODOR_RESOURCE_OK) {
            fputs("fyodor: Could not generate a resource URI.\n",error);
            return 1;
        }
        if (id) {
            fprintf(output,"{\"uri\":\"%s\"}\n",uri);
            return ferror(output)?1:0;
        }
    } else if (preview) {
        if ((argc!=2 && argc!=3) || fyodor_resource_parse(argv[1],strlen(argv[1]),&ref)!=FYODOR_RESOURCE_OK ||
            (argc==3 && !fy_cli_revision(argv[2],&revision)))
            return fy_cli_usage_error(error,"resource",cmd,"Supply a full resource URI and optional revision.");
    } else {
        int code=parse_options(argc,argv,&options,error);
        if (code) return code;
    }
    fyodor_store *store=NULL;
    int code=fy_cli_status(fyodor_store_open(path,&store),error);
    if (code) return code;
    if (overview) code=workspace_overview(store,name_space,options.json,output,error);
    else if (preview) code=show(store,name_space,&ref,argv[1],revision,output,error);
    else if (create) {
        fyodor_resource_input item={ref,name_space,argv[2],argc==4?argv[3]:"","{}","{}"};
        code=fy_cli_status(fyodor_store_put(store,&item,0,&revision),error);
        if (!code) fprintf(output,"{\"uri\":\"%s\",\"revision\":%llu}\n",uri,(unsigned long long)revision);
    } else code=browse(store,name_space,&options,output,error);
    fyodor_store_close(store);
    return code;
}
