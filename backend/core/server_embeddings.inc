/* Independent encoder slot. The dedicated lock pins its mapping across a
   bounded batch without serializing the main model or holding a socket write. */
static const char *encoder_name(const nya_embedding *encoder)
{
    const char *name = nya_embedding_path(encoder);
    for (const char *p=name; *p; ++p) if (*p=='/' || *p=='\\') name=p+1;
    return name;
}

static int encoder_info(nya_socket client, nya_server *server, const nya_http_request *r, const char *origin)
{
    nya_server_internal *state = server->internal;
    int load = !strcmp(r->path,"/embedding/load");
    int unload = !strcmp(r->path,"/embedding/unload");
    if (strcmp(r->method,load || unload ? "POST" : "GET"))
        return nya_http_send_error(server,client,405,"Method Not Allowed","method_not_allowed","Use GET for status and POST for changes.",origin);
    char path[NYA_MODEL_PATH_LIMIT], error[512] = "";
    const char *keys[]={"path"};
    if ((load || unload) && (!nya_content_type_is_json(r->content_type) ||
        nya_compat_keys(r->body,r->body_length,keys,load ? 1u : 0u) ||
        (load && (nya_json_string(r->body,r->body_length,"path",path,sizeof(path)) || !*path))))
        return nya_http_send_error(server,client,400,"Bad Request","invalid_encoder","Supply a GGUF path to load or {} to unload.",origin);

    char buf[NYA_MODEL_PATH_LIMIT*6+512]; nya_text_builder b;
    nya_builder_init(&b,buf,sizeof(buf));
    nya_mutex_lock(&state->encoder_mutex);
    if (load || unload) {
        nya_embedding *next=NULL;
        if (load && !nya_embedding_load(path,&next,error,sizeof(error))) {
            nya_mutex_unlock(&state->encoder_mutex);
            return nya_http_send_error(server,client,422,"Unprocessable Content","invalid_encoder",error,origin);
        }
        nya_embedding_free(state->encoder);
        state->encoder=next;
    }
    const nya_embedding *e=state->encoder;
    nya_builder_append(&b,"{\"ok\":true,\"version\":1,\"model\":");
    if (!e) nya_builder_append(&b,"null");
    else {
        nya_builder_append(&b,"{\"id\":\"embedding\",\"compute\":\"cpu\",\"dimensions\":%u,\"context_length\":%u,\"name\":",
            nya_embedding_dimension(e),nya_embedding_context_length(e));
        nya_builder_append_json_string(&b,encoder_name(e));
        nya_builder_append(&b,"}");
    }
    nya_builder_append(&b,"}");
    nya_mutex_unlock(&state->encoder_mutex);
    return b.failed ? -1 : nya_http_send_response(server,client,200,"OK",buf,origin);
}

static int encoder_inputs(const nya_http_request *r, char *scratch, const char **items, size_t *count)
{
    const char *p=nya_json_value(r->body,r->body_length,"input"), *end=r->body+r->body_length;
    if (!p || p==end) return -1;
    int list=*p=='[';
    if (list) ++p;
    size_t used=0;
    *count=0;
    do {
        nya_json_space(&p,end);
        if (*count>=32 || p>=end || *p!='"' || used>=r->body_length ||
            nya_json_decode_string(&p,end,scratch+used,r->body_length+1-used)) return -1;
        items[(*count)++]=scratch+used;
        used+=strlen(scratch+used)+1;
        if (!list) return 0;
        nya_json_space(&p,end);
        if (p==end) return -1;
        if (*p==']') return 0;
    } while (*p++==',');
    return -1;
}

static int handle_embeddings(nya_socket client, nya_server *server, const nya_http_request *r, const char *origin)
{
    const char *fields[]={"model","input","encoding_format"};
    const char *items[32];
    char model[NYA_MODEL_PATH_LIMIT]="embedding", format[16]="float", error[512]="";
    int style=r->api_style;
    if (strcmp(r->method,"POST"))
        return nya_api_error(server,client,style,405,"Method Not Allowed","method_not_allowed","Use POST.",origin);
    if (!nya_content_type_is_json(r->content_type))
        return nya_api_error(server,client,style,415,"Unsupported Media Type","json_required","Use Content-Type: application/json.",origin);
    if (r->body_length > 1024*1024)
        return nya_api_error(server,client,style,413,"Content Too Large","batch_limit","Embedding input is limited to 1 MiB.",origin);
    char *scratch=malloc(r->body_length+1);
    if (!scratch) return -1;
    size_t count=0;
    if (nya_compat_keys(r->body,r->body_length,fields,3) ||
        ((style || nya_json_value(r->body,r->body_length,"model")) &&
         nya_json_string(r->body,r->body_length,"model",model,sizeof(model))) ||
        (nya_json_value(r->body,r->body_length,"encoding_format") &&
         (nya_json_string(r->body,r->body_length,"encoding_format",format,sizeof(format)) || strcmp(format,"float"))) ||
        encoder_inputs(r,scratch,items,&count)) {
        free(scratch);
        return nya_api_error(server,client,style,400,"Bad Request","invalid_input","Use model 'embedding', float encoding and 1 to 32 UTF-8 strings.",origin);
    }
    nya_server_internal *state=server->internal;
    nya_mutex_lock(&state->encoder_mutex);
    const nya_embedding *e=state->encoder;
    if (!e || (strcmp(model,"embedding") && strcmp(model,encoder_name(e)))) {
        nya_mutex_unlock(&state->encoder_mutex); free(scratch);
        return nya_api_error(server,client,style,404,"Not Found","embedding_not_loaded","Load a matching embedding model first.",origin);
    }
    size_t d=nya_embedding_dimension(e), tokens=0;
    size_t cap=1024+count*(128+20*d);
    if (!d || d>65536 || cap>server->config.settings->max_output_bytes) {
        nya_mutex_unlock(&state->encoder_mutex); free(scratch);
        return nya_api_error(server,client,style,413,"Content Too Large","batch_limit","Reduce the number of inputs in this batch.",origin);
    }
    char *body=malloc(cap);
    float *v=malloc(d*sizeof(float));
    if (!body || !v) {
        nya_mutex_unlock(&state->encoder_mutex); free(body); free(v); free(scratch); return -1;
    }
    nya_text_builder b;
    nya_builder_init(&b,body,cap);
    nya_builder_append(&b,"{%s\"object\":\"list\",\"model\":\"embedding\",\"data\":[",style ? "" : "\"ok\":true,\"version\":1,");
    int ok=1;
    for (size_t i=0; i<count && ok; ++i) {
        /* The accepted socket is nonblocking. Avoid scheduling the next
           encoder pass after an HTTP client (including the gateway) leaves. */
        char byte;
        int peek=(int)recv(client,&byte,1,MSG_PEEK);
        if (!peek || (peek<0 && !nya_socket_retryable()) || nya_server_stop_requested(server)) {
            nya_mutex_unlock(&state->encoder_mutex);
            free(v); free(scratch); free(body);
            return -1;
        }
        size_t n=0;
        if (!nya_embedding_infer(e,items[i],v,d,&n,error,sizeof(error))) { ok=0; break; }
        tokens+=n;
        nya_builder_append(&b,"%s{\"object\":\"embedding\",\"index\":%zu,\"embedding\":[",i?",":"",i);
        for (size_t j=0;j<d;++j) {
            if (!isfinite(v[j])) { ok=0; break; }
            nya_builder_append(&b,"%s%.9g",j?",":"",(double)v[j]);
        }
        nya_builder_append(&b,"]}");
    }
    nya_mutex_unlock(&state->encoder_mutex);
    free(v); free(scratch);
    nya_builder_append(&b,"],\"usage\":{\"prompt_tokens\":%zu,\"total_tokens\":%zu}}",tokens,tokens);
    int result = !ok || b.failed ?
        nya_api_error(server,client,style,422,"Unprocessable Content","embedding_failed",*error ? error : "Embedding output was invalid.",origin) :
        nya_http_send_response(server,client,200,"OK",body,origin);
    free(body);
    return result;
}
