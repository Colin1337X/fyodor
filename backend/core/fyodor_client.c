#include "fyodor_cli_internal.h"
#include "fyodor_store.h"
#include "fyodor_context.h"
#include "fyodor_generate.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int fyodor_command_split(char *line,char **argv,size_t capacity)
{
    char *read=line,*write=line; size_t count=0;
    while(*read) {
        while(*read==' '||*read=='\t') ++read;
        if(!*read) break;
        if(count>=capacity) return -1;
        argv[count++]=write; char quote=0;
        while(*read) {
            char c=*read++;
            if(quote) { if(c==quote) quote=0; else *write++=c; }
            else if(c=='\''||c=='"') quote=c;
            else if(c==' '||c=='\t') break;
            else *write++=c;
        }
        if(quote) return -1;
        *write++=0;
    }
    return (int)count;
}

int fy_cli_status(fyodor_store_result result, FILE *error)
{
    const char *message = "storage I/O failed"; int code = 1;
    switch (result) {
    case FYODOR_STORE_OK: return 0;
    case FYODOR_STORE_INVALID: message = "invalid input"; code = 2; break;
    case FYODOR_STORE_NOT_FOUND: message = "resource not found"; code = 3; break;
    case FYODOR_STORE_CONFLICT: message = "resource revision or parent conflict"; code = 4; break;
    case FYODOR_STORE_BUSY: message = "workspace is busy"; code = 5; break;
    case FYODOR_STORE_DENIED: message = "resource access denied"; code = 6; break;
    case FYODOR_STORE_SCHEMA_ERROR: message = "unsupported or damaged workspace schema"; break;
    case FYODOR_STORE_NOMEM: message = "allocation failed"; break;
    default: break;
    }
    fprintf(error,"fyodor: %s\n",message);
    if (code==3) fputs("  Check the namespace and URI. Use resource browse to see live resources.\n",error);
    if (code==4) fputs("  Check the parent and current revision before retrying.\n",error);
    if (code==5) fputs("  Wait for the other writer to finish, then retry.\n",error);
    if (code==6) fputs("  Check the principal and its grants. See fyodor help context permissions.\n",error);
    if (result==FYODOR_STORE_IO) fputs("  Check the store path, parent directory and file permissions.\n",error);
    return code;
}

int fy_cli_revision(const char *text, uint64_t *value)
{
    uint64_t n=0;
    if (*text==0) return 0;
    for (const char *p=text;*p;++p) {
        if (*p<'0'||*p>'9') return 0;
        unsigned digit=(unsigned)(*p-'0');
        if(n>((uint64_t)INT64_MAX-1-digit)/10) return 0;
        n=n*10+digit;
    }
    *value=n; return 1;
}

void fy_cli_json_string(FILE *out,const char *text)
{
    fputc('"',out);
    for(const unsigned char *p=(const unsigned char *)text;*p;++p) {
        if(*p=='"'||*p=='\\') { fputc('\\',out); fputc(*p,out); }
        else if(*p<32) fprintf(out,"\\u%04x",(unsigned)*p);
        else fputc(*p,out);
    }
    fputc('"',out);
}

void fy_cli_summary(FILE *output,const char *cursor,const fyodor_resource_summary *item)
{
    fputs("{\"uri\":",output); fy_cli_json_string(output,cursor);
    fputs(",\"title\":",output); fy_cli_json_string(output,item->title);
    fprintf(output,",\"revision\":%llu}\n",(unsigned long long)item->revision);
}

static int list(fyodor_store *store,const char *name_space,FILE *output,FILE *error)
{
    char cursor[FYODOR_RESOURCE_URI_CAPACITY]="";
    for(;;) {
        fyodor_resource_summary *items=NULL; size_t count=0;
        int code=fy_cli_status(fyodor_store_list(store,name_space,cursor[0]?cursor:NULL,100,&items,&count),error);
        if(code) return code;
        for(size_t i=0;i<count;++i) {
            (void)fyodor_resource_format(&items[i].ref,cursor,sizeof(cursor));
            fy_cli_summary(output,cursor,&items[i]);
        }
        fyodor_resource_summaries_free(items,count);
        if(ferror(output)) return 1;
        if(count<100) return 0;
    }
}

static int context_entry_parse(const char *text,fyodor_context_entry *entry)
{
    entry->layer=FYODOR_CONTEXT_EXPLICIT;
    const char *equals=strchr(text,'=');
    if(equals) {
        int found=0;
        for(int layer=0;layer<FYODOR_CONTEXT_LAYER_COUNT;++layer) {
            const char *name=fyodor_context_layer_name((fyodor_context_layer)layer);
            if(strlen(name)==(size_t)(equals-text)&&strncmp(text,name,(size_t)(equals-text))==0) {
                entry->layer=(fyodor_context_layer)layer; found=1; break;
            }
        }
        if(!found) return 0;
        text=equals+1;
    }
    return fyodor_resource_parse(text,strlen(text),&entry->ref)==FYODOR_RESOURCE_OK;
}

static int context_command(int argc,char **argv,FILE *output,FILE *error)
{
    const char *command=argv[6];
    int permissions=strcmp(command,"permissions")==0, inspect=strcmp(command,"inspect")==0;
    int search=strcmp(command,"search")==0, explain=strcmp(command,"explain")==0;
    int writing=strcmp(command,"write")==0;
    int generate=writing||strcmp(command,"generate")==0, receipt=strcmp(command,"receipt")==0;
    int accept=strcmp(command,"accept")==0;
    int receipts=strcmp(command,"receipts")==0;
    int append=strcmp(command,"append")==0, remove=strcmp(command,"delete")==0;
    fyodor_uuid principal; fyodor_resource_ref refs[64]; uint64_t value=0;
    fyodor_uuid receipt_id; uint64_t max_tokens=0; fyodor_context_entry entries[64];
    int offset=writing?3:0;fyodor_resource_ref target={0};uint64_t target_revision=0;fyodor_writing_mode mode=FYODOR_WRITING_GENERATE;
    if(argc<8||fyodor_uuid_parse(argv[7],strlen(argv[7]),&principal)!=FYODOR_RESOURCE_OK) goto invalid;
    if((permissions&&(argc!=9&&argc!=10))||(inspect&&argc!=9)||(search&&argc!=9)||
        (explain&&(argc<10||argc>73))||(receipt&&argc!=9)||(generate&&(argc<12+offset||argc>76+offset-(writing?1:0)))||
        (append&&argc!=11)||(remove&&argc!=10)||(accept&&argc!=13)||
        (receipts&&argc!=8&&argc!=9)||
        (!permissions&&!inspect&&!search&&!explain&&!generate&&!receipt&&!append&&!remove&&!receipts&&!accept)) goto invalid;
    if(receipts&&argc==9&&fyodor_uuid_parse(argv[8],strlen(argv[8]),&receipt_id)!=FYODOR_RESOURCE_OK) goto invalid;
    if(append||remove||accept) {
        if(fyodor_resource_parse(argv[8],strlen(argv[8]),&refs[0])!=FYODOR_RESOURCE_OK||
            !fy_cli_revision(argv[9],&value)||value==0) goto invalid;
    }
    if(accept&&fyodor_uuid_parse(argv[10],strlen(argv[10]),&receipt_id)!=FYODOR_RESOURCE_OK)goto invalid;
    if(receipt&&fyodor_uuid_parse(argv[8],strlen(argv[8]),&receipt_id)!=FYODOR_RESOURCE_OK) goto invalid;
    if(writing) {
        if(fyodor_resource_parse(argv[9],strlen(argv[9]),&target)!=FYODOR_RESOURCE_OK||
            !fy_cli_revision(argv[10],&target_revision)||target_revision==0)goto invalid;
        if(strcmp(argv[11],"generate")==0)mode=FYODOR_WRITING_GENERATE;
        else if(strcmp(argv[11],"rewrite")==0)mode=FYODOR_WRITING_REWRITE;
        else if(strcmp(argv[11],"continue")==0)mode=FYODOR_WRITING_CONTINUE;
        else goto invalid;
    }
    if(generate) {
        if(!fy_cli_revision(argv[9+offset],&value)||value>FYODOR_STORE_CONTENT_LIMIT||
            !fy_cli_revision(argv[10+offset],&max_tokens)||max_tokens==0||max_tokens>1048576) goto invalid;
        for(int i=12+offset;i<argc;++i) if(!context_entry_parse(argv[i],&entries[i-12-offset])) goto invalid;
    }
    if((permissions||inspect)&&fyodor_resource_parse(argv[8],strlen(argv[8]),&refs[0])!=FYODOR_RESOURCE_OK) goto invalid;
    if(permissions&&argc==10&&(!fy_cli_revision(argv[9],&value)||value>FYODOR_PERMISSION_ALL)) goto invalid;
    if(explain) {
        if(!fy_cli_revision(argv[8],&value)||value>FYODOR_STORE_CONTENT_LIMIT) goto invalid;
        for(int i=9;i<argc;++i) if(!context_entry_parse(argv[i],&entries[i-9])) goto invalid;
    }
    fyodor_store *store=NULL; int code=fy_cli_status(fyodor_store_open(argv[2],&store),error);
    if(code) return code;
    if(receipts) {
        fyodor_receipt_summary *items=NULL;size_t count=0;
        code=fy_cli_status(fyodor_receipt_list(store,&principal,argv[4],argc==9?&receipt_id:NULL,20,&items,&count),error);
        for(size_t i=0;code==0&&i<count;++i) {
            char id[FYODOR_UUID_TEXT_CAPACITY];(void)fyodor_uuid_format(&items[i].id,id,sizeof(id));
            fprintf(output,"{\"id\":\"%s\",\"created_ms\":\"%lld\"}\n",id,(long long)items[i].created_ms);
        }
        fyodor_receipt_summaries_free(items);
    }
    if(permissions) {
        unsigned mask=0;
        if(argc==10) code=fy_cli_status(fyodor_context_permissions_set(store,&principal,argv[4],&refs[0],(unsigned)value),error);
        if(code==0) code=fy_cli_status(fyodor_context_permissions_get(store,&principal,argv[4],&refs[0],&mask),error);
        if(code==0) fprintf(output,"{\"permissions\":%u}\n",mask);
    }
    if(inspect) {
        fyodor_resource_record record={0};
        code=fy_cli_status(fyodor_context_read(store,&principal,argv[4],&refs[0],&record),error);
        if(code==0) {
            fputs("{\"title\":",output); fy_cli_json_string(output,record.title);
            fputs(",\"content\":",output); fy_cli_json_string(output,record.content);
            fprintf(output,",\"revision\":%llu}\n",(unsigned long long)record.revision);
        }
        fyodor_resource_record_free(&record);
    }
    if(search) {
        fyodor_resource_summary *items=NULL; size_t count=0;
        code=fy_cli_status(fyodor_context_search(store,&principal,argv[4],argv[8],100,&items,&count),error);
        for(size_t i=0;code==0&&i<count;++i) {
            char uri[FYODOR_RESOURCE_URI_CAPACITY]; (void)fyodor_resource_format(&items[i].ref,uri,sizeof(uri));
            fputs("{\"uri\":",output); fy_cli_json_string(output,uri);
            fputs(",\"title\":",output); fy_cli_json_string(output,items[i].title);
            fprintf(output,",\"revision\":%llu}\n",(unsigned long long)items[i].revision);
        }
        fyodor_resource_summaries_free(items,count);
    }
    if(explain) {
        fyodor_context_bundle bundle={0};
        code=fy_cli_status(fyodor_context_assemble_layers(store,&principal,argv[4],entries,(size_t)argc-9,(size_t)value,&bundle),error);
        if(code==0) {
            fputs("{\"text\":",output); fy_cli_json_string(output,bundle.text);
            fprintf(output,",\"bytes\":%zu,\"sources\":[",bundle.length);
            for(size_t i=0;i<bundle.source_count;++i) {
                char uri[FYODOR_RESOURCE_URI_CAPACITY]; (void)fyodor_resource_format(&bundle.sources[i].ref,uri,sizeof(uri));
                if(i) fputc(',',output);
                fputs("{\"uri\":",output); fy_cli_json_string(output,uri);
                fprintf(output,",\"revision\":%llu,\"offset\":%zu,\"length\":%zu,\"original_length\":%zu,\"layer\":\"%s\"}",
                    (unsigned long long)bundle.sources[i].revision,bundle.sources[i].offset,bundle.sources[i].length,bundle.sources[i].original_length,fyodor_context_layer_name(bundle.sources[i].layer));
            }
            fputs("]}\n",output);
        }
        fyodor_context_bundle_free(&bundle);
    }
    if(generate) {
        nya_model_registry registry; nya_model_registry_init(&registry);
        const nya_model *loaded=NULL;
        if(nya_model_load(&registry,argv[8],&loaded)!=NYA_MODEL_OK||loaded==NULL||!loaded->generation_supported) {
            fputs("fyodor: model has no usable native generation provider\n",error); code=1;
        } else {
            nya_generation_request request={0}; request.prompt=argv[11+offset]; request.max_tokens=(size_t)max_tokens;
            request.temperature=0; request.top_p=1; request.seed=42; request.max_output_bytes=FYODOR_STORE_CONTENT_LIMIT;
            fyodor_context_generation result={0}; char detail[512]={0};
            if(writing) code=fy_cli_status(fyodor_writing_generate(store,&registry.models[0],&principal,argv[4],&target,target_revision,mode,
                entries,(size_t)(argc-12-offset),(size_t)value,&request,&result,detail,sizeof(detail)),error);
            else code=fy_cli_status(fyodor_generate_with_layers(store,&registry.models[0],&principal,argv[4],entries,
                (size_t)argc-12,(size_t)value,&request,&result,detail,sizeof(detail)),error);
            if(code==0) {
                char id[FYODOR_UUID_TEXT_CAPACITY]; (void)fyodor_uuid_format(&result.receipt_id,id,sizeof(id));
                fputs("{\"receipt_id\":",output); fy_cli_json_string(output,id);
                fputs(",\"text\":",output); fy_cli_json_string(output,result.generation.text);
                fprintf(output,",\"prompt_tokens\":%zu,\"generated_tokens\":%zu}\n",
                    result.generation.prompt_tokens,result.generation.generated_tokens);
            } else if(detail[0]) fprintf(error,"fyodor: %s\n",detail);
            fyodor_context_generation_free(&result);
        }
        nya_model_registry_shutdown(&registry);
    }
    if(receipt) {
        fyodor_receipt result={0};
        code=fy_cli_status(fyodor_receipt_read(store,&principal,argv[4],&receipt_id,&result),error);
        if(code==0) {
            fputs("{\"prompt\":",output); fy_cli_json_string(output,result.prompt);
            fputs(",\"output\":",output); fy_cli_json_string(output,result.output);
            fprintf(output,",\"metadata\":%s,\"sources\":%s}\n",result.metadata,result.sources);
        }
        fyodor_receipt_free(&result);
    }
    if(accept) {
        uint64_t revision=0;
        code=fy_cli_status(fyodor_writing_save(store,&principal,argv[4],&refs[0],value,&receipt_id,argv[11],argv[12],&revision),error);
        if(code==0)fprintf(output,"{\"revision\":%llu}\n",(unsigned long long)revision);
    }
    if(append) {
        uint64_t revision=0;
        code=fy_cli_status(fyodor_context_append(store,&principal,argv[4],&refs[0],argv[10],value,&revision),error);
        if(code==0) fprintf(output,"{\"revision\":%llu}\n",(unsigned long long)revision);
    }
    if(remove) {
        code=fy_cli_status(fyodor_context_delete(store,&principal,argv[4],&refs[0],value),error);
        if(code==0) fputs("{\"deleted\":true}\n",output);
    }
    fyodor_store_close(store);
    if(fflush(output)!=0) code=1;
    return code;
invalid:
    return fy_cli_usage_error(error,"context",command,"Check the principal UUID and command arguments.");
}

int fyodor_command_run(int argc,char **argv,FILE *input,FILE *output,FILE *error)
{
    if(argc<1||argv==NULL||input==NULL||output==NULL||error==NULL) return 2;
    if (argc==1) {
        (void)fy_cli_help(0,NULL,error,error);
        return 2;
    }
    int scoped=argc>=5 && !strcmp(argv[1],"--store") && !strcmp(argv[3],"--namespace");
    int pos=scoped?5:1;
    int nargs=argc-pos;
    char **args=argv+pos;
    if (!nargs) return fy_cli_usage_error(error,NULL,NULL,"Choose overview, resource or context.");
    if (!strcmp(args[0],"help") || !strcmp(args[0],"--help") || !strcmp(args[0],"-h"))
        return fy_cli_help(nargs-1,args+1,output,error);
    int resource=!strcmp(args[0],"resource");
    int context=!strcmp(args[0],"context");
    int overview=!strcmp(args[0],"overview");
    if ((nargs==2 || (nargs==3 && (resource || context))) &&
        (!strcmp(args[nargs-1],"--help") || !strcmp(args[nargs-1],"-h")))
        return fy_cli_help(nargs-1,args,output,error);
    if (!overview && !resource && !context)
        return fy_cli_usage_error(error,NULL,NULL,"Unknown command or misplaced workspace option.");
    if (!overview && nargs<2)
        return fy_cli_usage_error(error,args[0],NULL,"Select an operation.");
    int independent=resource && (!strcmp(args[1],"id") || !strcmp(args[1],"kinds"));
    if (!independent && !scoped)
        return fy_cli_usage_error(error,overview?NULL:args[0],overview?args[0]:args[1],
                                  "Put --store PATH --namespace NAME before the workspace command.");
    if (scoped && (!argv[2][0] || !argv[4][0] || strlen(argv[4])>64 ||
        argv[4][strspn(argv[4],"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")]))
        return fy_cli_usage_error(error,NULL,NULL,"Use a path and a namespace of 1 to 64 letters, digits, _ or -.");
    if (overview || independent || (resource && (!strcmp(args[1],"browse") || !strcmp(args[1],"find") ||
        !strcmp(args[1],"show") || !strcmp(args[1],"create")))) {
        int skip=overview?0:1;
        int rc=fy_cli_workspace(scoped?argv[2]:NULL,scoped?argv[4]:NULL,nargs-skip,args+skip,output,error);
        return ferror(output) || fflush(output)!=0?1:rc;
    }
    if (context) return context_command(argc,argv,output,error);
    const char *command=argv[6]; uint64_t expected=0;
    int is_list=strcmp(command,"list")==0, is_export=strcmp(command,"export")==0;
    int is_import=strcmp(command,"import")==0, is_delete=strcmp(command,"delete")==0;
    int is_lore=strcmp(command,"lore")==0;
    int is_history=strcmp(command,"history")==0,is_move=strcmp(command,"move")==0,is_folder=strcmp(command,"folder")==0;
    fyodor_resource_ref ref={0},parent={0};const char *folder=NULL;
    if((is_list && argc!=7)||(is_export && argc!=8 && argc!=9)||(is_import && argc!=7 && argc!=8)||
        (is_delete && argc!=9)||(is_history&&argc!=8&&argc!=9)||(is_lore&&(argc<9||argc>41))||(is_move&&argc!=10)||(is_folder&&argc!=8&&argc!=9)||(!is_list&&!is_export&&!is_import&&!is_delete&&!is_history&&!is_move&&!is_folder&&!is_lore)) goto usage_error;
    if((is_export||is_delete||is_history||is_move||is_lore) && fyodor_resource_parse(argv[7],strlen(argv[7]),&ref)!=FYODOR_RESOURCE_OK) goto usage_error;
    if(is_import && argc==8 && !fy_cli_revision(argv[7],&expected)) goto usage_error;
    if((is_export||is_history)&&argc==9&&!fy_cli_revision(argv[8],&expected)) goto usage_error;
    if((is_delete||is_move||is_lore) && (!fy_cli_revision(argv[8],&expected)||expected==0)) goto usage_error;
    fyodor_resource_ref lore_refs[32];
    if(is_lore) {
        for(int i=9;i<argc;++i)
            if(fyodor_resource_parse(argv[i],strlen(argv[i]),&lore_refs[i-9])!=FYODOR_RESOURCE_OK)
                return fy_cli_usage_error(error,"resource",command,"Expected a complete lore URI.");
    }
    if(is_move||is_folder) {
        folder=argv[is_move?9:7];
        if(strcmp(folder,"root")&&(fyodor_resource_parse(folder,strlen(folder),&parent)!=FYODOR_RESOURCE_OK||parent.kind!=FYODOR_RESOURCE_PROJECT))goto usage_error;
    }
    fyodor_store *store=NULL;
    int code=fy_cli_status(fyodor_store_open(argv[2],&store),error);
    if(code) return code;
    if(is_list) code=list(store,argv[4],output,error);
    if(is_lore) {
        size_t count=(size_t)(argc-9);uint64_t revision=0;
        code=fy_cli_status(fyodor_store_set_lore(store,argv[4],&ref,expected,lore_refs,count,&revision),error);
        if(!code)fprintf(output,"{\"revision\":\"%llu\"}\n",(unsigned long long)revision);
    }
    if(is_move) {
        uint64_t revision=0;
        code=fy_cli_status(fyodor_store_move_writing(store,argv[4],&ref,expected,parent.kind?&parent:NULL,&revision),error);
        if(!code)fprintf(output,"{\"revision\":\"%llu\"}\n",(unsigned long long)revision);
    }
    if(is_folder) {
        fyodor_resource_summary *items=NULL;size_t count=0;
        code=fy_cli_status(fyodor_store_list_folder(store,argv[4],parent.kind?&parent:NULL,argc==9?argv[8]:NULL,20,&items,&count),error);
        for(size_t i=0;!code&&i<count;++i) {
            char uri[FYODOR_RESOURCE_URI_CAPACITY];(void)fyodor_resource_format(&items[i].ref,uri,sizeof(uri));
            fputs("{\"uri\":",output);fy_cli_json_string(output,uri);fputs(",\"title\":",output);fy_cli_json_string(output,items[i].title);
            fprintf(output,",\"revision\":\"%llu\"}\n",(unsigned long long)items[i].revision);
        }
        fyodor_resource_summaries_free(items,count);
    }
    if(is_export) {
        char *json=NULL; size_t length=0;
        code=fy_cli_status(fyodor_store_export_revision(store,argv[4],&ref,expected,&json,&length),error);
        if(code==0 && (fwrite(json,1,length,output)!=length || fputc('\n',output)==EOF)) code=1;
        fyodor_resource_package_free(json);
    }
    if(is_history) {
        fyodor_revision_summary *items=NULL;size_t count=0;
        code=fy_cli_status(fyodor_store_history(store,argv[4],&ref,expected,20,&items,&count),error);
        for(size_t i=0;code==0&&i<count;++i)
            fprintf(output,"{\"revision\":\"%llu\",\"modified_ms\":\"%lld\",\"deleted\":%s}\n",
                (unsigned long long)items[i].revision,(long long)items[i].modified_ms,items[i].deleted?"true":"false");
        free(items);
    }
    if(is_delete) {
        code=fy_cli_status(fyodor_store_delete(store,argv[4],&ref,expected),error);
        if(code==0) fputs("{\"deleted\":true}\n",output);
    }
    if(is_import) {
        size_t capacity=4096, length=0; char *json=malloc(capacity);
        if(json==NULL) code=1;
        while(code==0) {
            if(length==capacity) {
                if(capacity==FYODOR_STORE_PACKAGE_LIMIT) {
                    int next=fgetc(input);
                    if(next!=EOF) code=2;
                    break;
                }
                size_t larger=capacity*2;
                char *grown=realloc(json,larger);
                if(grown==NULL) { code=1; break; }
                json=grown; capacity=larger;
            }
            size_t got=fread(json+length,1,capacity-length,input); length+=got;
            if(got==0) break;
        }
        if(ferror(input)) code=1;
        if(code==0) {
            uint64_t revision=0;
            code=fy_cli_status(fyodor_store_import(store,argv[4],json,length,expected,&ref,&revision),error);
            if(code==0) {
                char uri[FYODOR_RESOURCE_URI_CAPACITY]; (void)fyodor_resource_format(&ref,uri,sizeof(uri));
                fputs("{\"uri\":",output); fy_cli_json_string(output,uri);
                fprintf(output,",\"revision\":%llu}\n",(unsigned long long)revision);
            }
        } else fputs("fyodor: input read or size limit failure\n",error);
        free(json);
    }
    fyodor_store_close(store);
    if(fflush(output)!=0) code=1;
    return code;
usage_error:
    return fy_cli_usage_error(error,"resource",command,"Check the command, URI and revision arguments.");
}
