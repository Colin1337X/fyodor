/* Exercise the real route handlers and serializers over loopback TCP. This
   bypasses only the already-tested worker pool, not authentication or model
   execution. The pretraining fixture is a complete learned byte-token model. */
#include "../core/server.c"
#ifdef _WIN32
#include "../core/vendor.h"
#endif

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"API:%d: %s\n",__LINE__,#x); return 1; } } while (0)
static char response_text[16384];

static int call(nya_server *server, const char *method, const char *path, const char *body, int auth, int expected)
{
    nya_socket listener = socket(AF_INET,SOCK_STREAM,IPPROTO_TCP), sender, receiver;
    struct sockaddr_in address = {0}; nya_socket_length length = sizeof(address);
    CHECK(listener != NYA_INVALID_SOCKET);
    address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(bind(listener,(struct sockaddr *)&address,sizeof(address)) == 0 && listen(listener,1) == 0 &&
        getsockname(listener,(struct sockaddr *)&address,&length) == 0);
    receiver = socket(AF_INET,SOCK_STREAM,IPPROTO_TCP); CHECK(receiver != NYA_INVALID_SOCKET);
    CHECK(connect(receiver,(struct sockaddr *)&address,sizeof(address)) == 0);
    sender = accept(listener,NULL,NULL); nya_socket_close(listener); CHECK(sender != NYA_INVALID_SOCKET);
    CHECK(nya_socket_configure_client(sender,1000) == 0 && nya_socket_configure_client(receiver,1000) == 0);
    nya_http_request r = {0}; snprintf(r.method,sizeof(r.method),"%s",method); snprintf(r.path,sizeof(r.path),"%s",path);
    snprintf(r.content_type,sizeof(r.content_type),"application/json");
    if (auth == 1) snprintf(r.authorization,sizeof(r.authorization),"Bearer %s",server->config.auth_token);
    if (auth == 2) snprintf(r.api_key,sizeof(r.api_key),"%s",server->config.auth_token);
    snprintf(r.anthropic_version,sizeof(r.anthropic_version),"2023-06-01");
    r.body = body == NULL ? "" : body; r.body_length = strlen(r.body);
    CHECK(nya_http_handle_request(sender,server,&r) == 0); nya_socket_close(sender);
    size_t used = 0;
    while (used < sizeof(response_text)-1) {
        fd_set read_set; FD_ZERO(&read_set); FD_SET(receiver,&read_set); struct timeval timeout = {1,0};
#ifdef _WIN32
        /* Winsock ignores nfds; do not narrow its pointer-sized SOCKET to int. */
        CHECK(select(0,&read_set,NULL,NULL,&timeout) > 0);
#else
        CHECK(select(receiver+1,&read_set,NULL,NULL,&timeout) > 0);
#endif
        int received = (int)recv(receiver,response_text+used,(nya_socket_io_length)(sizeof(response_text)-used-1),0);
        CHECK(received >= 0); if (received == 0) break; used += (size_t)received;
    }
    nya_socket_close(receiver); response_text[used] = '\0';
    int status; CHECK(sscanf(response_text,"HTTP/1.1 %d",&status) == 1);
    if (status != expected) fprintf(stderr,"%s: %s\n",path,response_text);
    CHECK(status == expected);
    char *json = strstr(response_text,"\r\n\r\n");
    CHECK(json != NULL);
    if (strstr(response_text, "Content-Type: text/event-stream")) {
        char *event = json + 4;
        while (strcmp(event, "data: [DONE]\n\n")) {
            char *end = strstr(event, "\n\n");
            CHECK(end && !strncmp(event, "data: ", 6) && end > event + 6);
            CHECK(nya_json_validate(event + 6, (size_t)(end - event - 6)) == 0);
            event = end + 2;
        }
    } else CHECK(nya_json_validate(json+4,strlen(json+4)) == 0);
    return 0;
}

static int test_openai_stream(nya_server *server)
{
    const char *path = "/v1/chat/completions";
    const char *chat = "{\"model\":\"1\",\"messages\":[{\"role\":\"user\",\"name\":\"U\",\"content\":\"a\"}],"
        "\"temperature\":0,\"top_p\":1,\"top_k\":0,\"presence_penalty\":0,\"frequency_penalty\":0,"
        "\"seed\":-1,\"logit_bias\":{},\"logprobs\":false,\"n\":1,\"stop\":[],"
        "\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":2}";
    CHECK(call(server,"POST",path,chat,0,401) == 0);
    CHECK(call(server,"POST",path,chat,1,200) == 0);
    CHECK(strstr(response_text,"Content-Type: text/event-stream") && strstr(response_text,"\"id\":\"chatcmpl-") &&
        strstr(response_text,"\"object\":\"chat.completion.chunk\"") && strstr(response_text,"\"role\":\"assistant\"") &&
        strstr(response_text,"\"finish_reason\":null") && strstr(response_text,"\"finish_reason\":\"length\"") &&
        strstr(response_text,"\"choices\":[],\"usage\":{\"prompt_tokens\":") &&
        strstr(response_text,"\"completion_tokens\":2") && strstr(response_text,"data: [DONE]"));
    CHECK(call(server,"POST","/openai/v1/completions",
        "{\"model\":\"1\",\"prompt\":\"a\",\"temperature\":0,\"max_tokens\":8,\"stream\":true,\"stop\":[\"ca\"]}",1,200) == 0);
    CHECK(strstr(response_text,"\"text\":\"b\"") && !strstr(response_text,"\"text\":\"c\"") &&
        strstr(response_text,"\"finish_reason\":\"stop\"") && !strstr(response_text,"\"usage\""));
    CHECK(call(server,"POST","/v1/completions",
        "{\"model\":\"1\",\"prompt\":\"a\",\"temperature\":0,\"max_tokens\":8,\"stop\":\"ca\"}",1,200) == 0);
    CHECK(strstr(response_text,"\"text\":\"b\"") && strstr(response_text,"\"finish_reason\":\"stop\""));
    const char *bad[] = {"\"stream\":\"true\"", "\"stop\":[1]", "\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]",
        "\"stream_options\":{}", "\"stream\":true,\"stream_options\":{\"include_usage\":7}",
        "\"frequency_penalty\":2.1", "\"presence_penalty\":-2.01", "\"logit_bias\":{\"3\":1}", "\"logprobs\":true"};
    for (size_t i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
        char body[256];
        snprintf(body,sizeof(body),"{\"model\":\"1\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],%s}",bad[i]);
        CHECK(call(server,"POST",path,body,1,400) == 0 && strstr(response_text,"invalid_request_error"));
    }
    nya_http_request r = {0}; char prompt[1024], scratch[1024]; nya_text_builder b;
    r.api_style = 1;
    r.body = "{\"messages\":[{\"role\":\"system\",\"content\":\"Intro\"},{\"role\":\"user\",\"name\":\"A\",\"content\":\"Hi\"},"
        "{\"role\":\"system\",\"content\":\"Note\"},{\"role\":\"assistant\",\"name\":\"B\",\"content\":\"Hel\"}]}";
    r.body_length = strlen(r.body);
    nya_builder_init(&b,prompt,sizeof(prompt));
    CHECK(!nya_compat_messages(&r,0,&b,scratch,sizeof(scratch)) &&
        !strcmp(prompt,"system: Intro\nuser: A: Hi\nsystem: Note\nassistant: B: Hel"));
    nya_builder_init(&b,prompt,sizeof(prompt));
    CHECK(!nya_compat_messages(&r,1,&b,scratch,sizeof(scratch)) &&
        !strcmp(prompt,"<|turn>system\nIntro<turn|>\n<|turn>user\nA: Hi<turn|>\n<|turn>system\nNote<turn|>\n"
                       "<|turn>model\n<|channel>thought\n<channel|>B: Hel"));
    return 0;
}

/* Supply fixed logits through the same ABI as the bundled module. The first
   generated token must lose the second draw after the presence penalty. */
static int32_t test_taffy_run(const fy_companion_request *r, fy_companion_result *out)
{
    const fy_companion_options_request *opts=(const fy_companion_options_request *)r;
    if (r->struct_size!=sizeof(*opts) || r->vocabulary!=259 || r->max_tokens!=2 ||
        opts->kv_type!=FY_COMPANION_KV_F32 || opts->threads!=3 || opts->batch!=16 ||
        opts->split || opts->gpu_ffn || out->struct_size!=sizeof(*out)) return FY_COMPANION_INVALID;
    for (uint32_t i=0; i<2; ++i) {
        float logits[259]={0};
        logits[100]=4; logits[101]=3.5f;
        uint32_t token=0;
        if (r->sample(r->user,logits,259,&token) || token!=100+i) return FY_COMPANION_DECODE;
    }
    return 0;
}

static int test_taffy_controls(nya_server *server)
{
    nya_server_internal *internal=server->internal;
    fy_companion_api module={0};
    module.capabilities=FY_COMPANION_GREEDY_CPU_F16|FY_COMPANION_OPTIONS;
    module.run=test_taffy_run;
    internal->companion.api=&module;
    const char *path="/api/v1/generate";
    const char *request="{\"model_id\":1,\"prompt\":\"a\",\"engine\":\"taffy\",\"kv_type\":\"f32\","
        "\"max_tokens\":2,\"top_k\":1,\"temperature\":0.75,\"presence_penalty\":1,\"taffy_threads\":3,\"taffy_batch\":16}";
    CHECK(!call(server,"POST",path,request,1,200));
    CHECK(strstr(response_text,"\"engine\":\"taffy\"") && strstr(response_text,"\"kv_type\":\"f32\"") &&
          strstr(response_text,"\"taffy_threads\":3") && strstr(response_text,"\"taffy_batch\":16"));
    CHECK(!call(server,"POST","/v1/completions","{\"model\":\"1\",\"prompt\":\"a\",\"engine\":\"llama-fyodor\","
        "\"kv_type\":\"f32\",\"max_tokens\":2,\"top_k\":1,\"temperature\":0.7,\"frequency_penalty\":1,"
        "\"taffy_threads\":3,\"taffy_batch\":16}",1,200));
    CHECK(strstr(response_text,"\"engine\":\"taffy\""));
    CHECK(!call(server,"POST",path,"{\"model_id\":1,\"prompt\":\"a\",\"presence_penalty\":2.01}",1,400));
    CHECK(!call(server,"POST",path,"{\"model_id\":1,\"prompt\":\"a\",\"taffy_threads\":2}",1,400));
    CHECK(!call(server,"POST",path,"{\"model_id\":1,\"prompt\":\"a\",\"engine\":\"taffy\",\"taffy_batch\":8193}",1,400));
    module.capabilities=FY_COMPANION_GREEDY_CPU_F16;
    CHECK(!call(server,"POST",path,request,1,422));
    CHECK(!call(server,"POST",path,"{\"model_id\":1,\"prompt\":\"a\",\"engine\":\"taffy\","
        "\"kv_type\":\"f32\",\"temperature\":0,\"max_tokens\":3}",1,200));
    CHECK(strstr(response_text,"\"requested_engine\":\"taffy\"") && strstr(response_text,"\"engine\":\"nya\"") &&
          strstr(response_text,"\"fallback_reason\":"));
    internal->companion.api=NULL;
    return 0;
}

static int test_stream(nya_server *server)
{
    const char *path = "/api/v1/generate", *cancel = "/api/v1/generate/cancel";
    const char *generate = "{\"model_id\":1,\"prompt\":\"a\",\"max_tokens\":8,\"temperature\":0,"
        "\"stream\":true,\"seed\":42,\"generation_id\":\"test-1\",\"stop\":[\"xyz\",\"ca\"]}";
    const char *id = "{\"generation_id\":\"test-1\"}";
    nya_server_internal *internal = server->internal;
    CHECK(call(server,"POST",path,generate,0,401) == 0);
    CHECK(call(server,"POST",path,generate,1,200) == 0 && !internal->streams);
    CHECK(strstr(response_text,"Content-Type: text/event-stream") && strstr(response_text,"\"content\":\"b\"") &&
        !strstr(response_text,"\"content\":\"c\"") && !strstr(response_text,"\"content\":\"a\"") &&
        strstr(response_text,"\"completion_tokens\":3") && strstr(response_text,"\"stop_reason\":\"stop\"") &&
        strstr(response_text,"\"seed\":42") && strstr(response_text,"data: [DONE]"));
    CHECK(strstr(response_text,"\"engine\":\"nya\"") && strstr(response_text,"\"tokens_per_second\":null") &&
        strstr(response_text,"\"execution\":") && strstr(response_text,"\"host_kv_bytes\":"));
    CHECK(call(server,"POST",path,"{\"model_id\":1,\"prompt\":\"a\",\"max_tokens\":8,\"temperature\":0}",1,200) == 0 &&
        strstr(response_text,"\"decode_tokens\":7") && strstr(response_text,"\"engine\":\"nya\"") &&
        strstr(response_text,"\"text\":\"bcabcabc\"") && !strstr(response_text,"\"tokens_per_second\":null"));
    CHECK(call(server,"POST",path,"{\"model_id\":1,\"prompt\":\"a\",\"max_tokens\":8,\"temperature\":0,"
        "\"stream\":false,\"stop\":\"ca\"}",1,200) == 0 && strstr(response_text,"\"text\":\"b\""));
    CHECK(call(server,"POST",path,"{\"model_id\":1,\"prompt\":\"a\",\"stream\":true,\"max_tokens\":4,"
        "\"temperature\":0,\"max_output_bytes\":1}",1,200) == 0 && strstr(response_text,"\"content\":\"b\"") &&
        strstr(response_text,"\"code\":\"generation_failed\"") && !strstr(response_text,"\"finish_reason\""));
    CHECK(call(server,"POST",path,"{\"model_id\":999,\"prompt\":\"a\",\"stream\":true}",1,404) == 0 && !internal->streams);
    const char *bad[] = {"\"stream\":\"true\"", "\"stop\":null", "\"stop\":[]", "\"stop\":\"\"",
        "\"stop\":[\"a\",1]", "\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]", "\"generation_id\":\"id\"",
        "\"stream\":true,\"generation_id\":\"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz012\"",
        "\"stop\":\"abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"
        "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz\"",
        "\"stream\":true,\"generation_id\":\"???\""};
    for (size_t i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
        char body[256];
        snprintf(body,sizeof(body),"{\"model_id\":1,\"prompt\":\"a\",%s}",bad[i]);
        CHECK(call(server,"POST",path,body,1,400) == 0 && !internal->streams);
    }
    nya_stream_client first = {0}, second = {0};
    first.server = second.server = server;
    first.enabled = second.enabled = 1;
    first.target = 1;
    second.target = 2;
    second.draft = 3;
    strcpy(first.id,"test-1");
    strcpy(second.id,"test-2");
    CHECK(!nya_stream_register(&first) && !nya_stream_register(&second));
    CHECK(call(server,"POST",path,generate,1,409) == 0);
    CHECK(call(server,"POST",cancel,id,0,401) == 0 && !first.cancelled);
    CHECK(call(server,"POST",cancel,"{}",1,400) == 0);
    CHECK(call(server,"POST",cancel,id,1,200) == 0 && first.cancelled && !second.cancelled);
    CHECK(strstr(response_text,"\"cancelled\":true"));
    nya_stream_unregister(&first);
    CHECK(call(server,"POST",cancel,id,1,200) == 0 && strstr(response_text,"\"cancelled\":false"));
    nya_stream_cancel_model(server,1);
    CHECK(!second.cancelled);
    nya_stream_cancel_model(server,3);
    CHECK(second.cancelled);
    nya_stream_unregister(&second);
    CHECK(!internal->streams);
    return 0;
}

int main(int argc, char **argv)
{
#ifdef _WIN32
    WSADATA data; CHECK(WSAStartup(MAKEWORD(2,2),&data) == 0);
#endif
    CHECK(argc == 2);
    nya_config config; nya_config_defaults(&config);
    nya_model_registry models; nya_model_registry_init(&models); const nya_model *model;
    CHECK(nya_model_load(&models,argv[1],&model) == NYA_MODEL_OK && model->generation_supported && model->id == 1);
    nya_server server = {0}; server.config.settings = &config; server.config.models = &models;
    nya_server_internal internal = {0}; internal.server = &server; server.internal = &internal;
    CHECK(nya_mutex_init(&internal.encoder_mutex) == 0);
    CHECK(nya_mutex_init(&internal.model_mutex) == 0 && nya_mutex_init(&internal.execution_mutex) == 0);
    server.config.auth_token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    CHECK(call(&server,"GET","/v1/models",NULL,0,401) == 0 && strstr(response_text,"authentication_error") != NULL);
    CHECK(call(&server,"GET","/anthropic/v1/models",NULL,0,401) == 0 && strstr(response_text,"\"type\":\"error\"") != NULL);
    CHECK(call(&server,"GET","/openai/v1/models",NULL,1,200) == 0 && strstr(response_text,"\"object\":\"list\"") != NULL);
    CHECK(call(&server,"GET","/anthropic/v1/models",NULL,2,200) == 0 && strstr(response_text,"\"has_more\":false") != NULL);
    CHECK(call(&server,"GET","/api/v1/capabilities",NULL,1,200) == 0 &&
        strstr(response_text,"\"openai\":{\"streaming\":true") && strstr(response_text,"\"anthropic\":{\"streaming\":false"));
    CHECK(strstr(response_text,"\"native_streaming\":true") && strstr(response_text,"\"native_cancel\":true"));
    CHECK(strstr(response_text,"\"llama_fyodor\":false"));
    CHECK(strstr(response_text,"\"taffy\":false") && strstr(response_text,"\"taffy_split\":false"));
    CHECK(strstr(response_text,"\"taffy_split_active\":false") && strstr(response_text,"\"llama_fyodor_split_active\":false"));
    CHECK(strstr(response_text,"\"taffy_error\":\"\"") && strstr(response_text,"\"llama_fyodor_error\":\"\""));
    CHECK(call(&server,"POST","/api/v1/generate","{\"model_id\":1,\"prompt\":\"a\",\"engine\":\"taffy\"}",1,409) == 0);
    CHECK(strstr(response_text,"\"companion_unavailable\""));
    CHECK(call(&server,"POST","/api/v1/models/plan","{\"path\":\"missing.gguf\",\"compute\":\"taffy\"}",1,409) == 0);
    CHECK(call(&server,"POST","/api/v1/models/plan","{\"path\":\"missing.gguf\",\"compute\":\"llama-fyodor\"}",1,409) == 0);
    CHECK(call(&server,"POST","/api/v1/generate","{\"model_id\":1,\"prompt\":\"a\",\"engine\":\"llama-fyodor\"}",1,409) == 0);
    CHECK(strstr(response_text,"\"companion_unavailable\""));
    CHECK(call(&server,"POST","/api/v1/generate","{\"model_id\":1,\"prompt\":\"a\",\"engine\":\"unknown\"}",1,400) == 0);
    CHECK(!test_taffy_controls(&server));
    CHECK(test_stream(&server) == 0);
    CHECK(test_openai_stream(&server) == 0);
    CHECK(call(&server,"GET","/api/v1/runtime",NULL,1,200) == 0 && strstr(response_text,"\"training_compute\":\"cpu\"") != NULL);
    CHECK(strstr(response_text,"\"rocm\":") && strstr(response_text,"\"mlx\":"));
    CHECK(call(&server,"POST","/api/v1/model/info","{\"model_id\":1}",1,200) == 0 && strstr(response_text,"\"vocabulary_size\":259") != NULL);
    CHECK(call(&server,"POST","/api/v1/model/info","{\"model_id\":999}",1,404) == 0);
    CHECK(call(&server,"POST","/api/v1/generate","{\"model_id\":1,\"prompt\":\"a\",\"max_output_bytes\":0}",1,400) == 0);
    CHECK(call(&server,"POST","/api/v1/model/compute","{\"model_id\":1,\"compute\":\"cpu\"}",1,200) == 0);
    CHECK(call(&server,"POST","/api/v1/model/compute","{\"model_id\":999,\"compute\":\"cpu\"}",1,404) == 0);
    CHECK(call(&server,"POST","/api/v1/model/compute","{\"model_id\":1,\"compute\":\"invalid\"}",1,400) == 0);
    if (!nya_compute_cuda_compiled()) {
        CHECK(call(&server,"POST","/api/v1/model/compute","{\"model_id\":1,\"compute\":\"cuda\"}",1,409) == 0);
        CHECK(strstr(response_text,"compute_unavailable") && strstr(response_text,"omitted from this build"));
    }
    const char *optional=getenv("NYA_TEST_OPTIONAL_API");
    if (optional) {
        char body[96];
        CHECK(nya_compute_backend_known(optional));
        (void)snprintf(body,sizeof(body),"{\"model_id\":1,\"compute\":\"%s\"}",optional);
        CHECK(call(&server,"POST","/api/v1/model/compute",body,1,getenv("NYA_TEST_OPTIONAL_UNAVAILABLE") ? 409 : 200)==0);
        if (getenv("NYA_TEST_OPTIONAL_UNAVAILABLE"))
            CHECK(strstr(response_text,"compute_unavailable") && strstr(response_text,"initialization failed"));
        CHECK(call(&server,"GET","/api/v1/runtime",NULL,1,200)==0);
        char selected[48]; (void)snprintf(selected,sizeof(selected),"\"compute\":\"%s\"",getenv("NYA_TEST_OPTIONAL_UNAVAILABLE") ? "cpu" : optional);
        CHECK(strstr(response_text,selected));
        CHECK(call(&server,"POST","/api/v1/model/compute","{\"model_id\":1,\"compute\":\"cpu\"}",1,200)==0);
    }
    CHECK(call(&server,"GET","/api/v1/model/compute",NULL,1,405) == 0);
    CHECK(call(&server,"POST","/api/v1/tokenize","{\"model_id\":1,\"text\":\"a\"}",1,200) == 0 && strstr(response_text,"[1,100]") != NULL);
    CHECK(call(&server,"POST","/api/v1/tokenize","{\"model_id\":999,\"text\":\"a\"}",1,422) == 0 && strstr(response_text,"tokenization_failed") != NULL);
    CHECK(call(&server,"POST","/api/v1/tokenize","{\"model_id\":1,\"text\":null}",1,400) == 0);
    CHECK(call(&server,"POST","/v1/completions","{\"model\":\"1\",\"prompt\":\"a\",\"temperature\":0,\"max_tokens\":8}",1,200) == 0 && strstr(response_text,"bcabcabc") != NULL);
    const char *chat = "{\"model\":\"1\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"temperature\":0,\"max_tokens\":2}";
    CHECK(call(&server,"POST","/openai/v1/chat/completions",chat,1,200) == 0 && strstr(response_text,"chat.completion") != NULL);
    CHECK(call(&server,"POST","/anthropic/v1/messages",chat,2,200) == 0 && strstr(response_text,"\"type\":\"message\"") != NULL);
    CHECK(call(&server,"POST","/v1/messages/count_tokens",chat,2,200) == 0 && strstr(response_text,"input_tokens") != NULL);
    const char *bad[] = {
        "{\"model\":\"1\",\"messages\":[],\"stream\":true}",
        "{\"model\":\"1\",\"messages\":[],\"tools\":[]}",
        "{\"model\":\"1\",\"messages\":[{\"role\":\"user\",\"role\":\"assistant\",\"content\":\"a\"}]}",
        "{\"model\":\"1\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com\"}}]}]}",
        "{\"model\":\"1\",\"messages\":[{\"role\":\"assistant\",\"content\":\"prefill\"}]}",
        "{\"model\":\"1\",\"messages\":[],\"n\":2}"
    };
    for (size_t i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) CHECK(call(&server,"POST","/v1/chat/completions",bad[i],1,400) == 0);
    CHECK(call(&server,"GET","/v1/chat/completions",NULL,1,405) == 0);
    CHECK(call(&server,"POST","/v1/responses","{}",1,404) == 0);
    /* Rendering is tested separately to include Unicode, text blocks, exact
       Gemma markers and rejection of duplicate nested block fields. */
    nya_http_request r = {0}; char prompt[1024], scratch[1024]; nya_text_builder b;
    r.api_style = 1; r.body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi \\ud83d\\ude00\"}]}]}"; r.body_length = strlen(r.body);
    nya_builder_init(&b,prompt,sizeof(prompt));
    CHECK(nya_compat_messages(&r,1,&b,scratch,sizeof(scratch)) == 0 && strcmp(prompt,"<|turn>user\nhi \xf0\x9f\x98\x80<turn|>\n<|turn>model\n<|channel>thought\n<channel|>") == 0);
    nya_model_registry_shutdown(&models);
    nya_mutex_destroy(&internal.encoder_mutex);
    nya_mutex_destroy(&internal.model_mutex); nya_mutex_destroy(&internal.execution_mutex);
#ifdef _WIN32
    WSACleanup();
    /* Force both CRTs to read their own cache before toggling devices. A
       stale split value changes the result struct size at the DLL boundary. */
    const wchar_t *const runtimes[] = {L"ucrtbase.dll", L"msvcrt.dll"};
    for (size_t i=0; i<sizeof(runtimes)/sizeof(runtimes[0]); ++i) {
        HMODULE lib = LoadLibraryExW(runtimes[i],NULL,LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib) continue;
        char *(__cdecl *read_policy)(const char *);
        CHECK(!nya_vendor_symbol(lib,"getenv",&read_policy,sizeof(read_policy)));
        (void)read_policy("FYODOR_SPLIT");
        CHECK(!nya_companion_set_split("host-ffn"));
        const char *value = read_policy("FYODOR_SPLIT");
        CHECK(value && !strcmp(value,"host-ffn"));
        CHECK(!nya_companion_set_split("0"));
        value = read_policy("FYODOR_SPLIT");
        CHECK(value && !strcmp(value,"0"));
        FreeLibrary(lib);
    }
#endif
    puts("Compatible and native API checks passed"); return 0;
}
