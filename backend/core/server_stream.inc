/* Each request owns its socket and this stack entry until unregister. The
   model mutex protects list operations and cancellation flags. Sending SSE
   never holds it. The execution mutex continues to pin both model mappings. */
typedef struct nya_stream_client {
    struct nya_stream_client *next;
    nya_server *server;
    nya_socket socket;
    uint64_t target, draft, next_check;
    int enabled, cancelled, disconnected;
    char id[65];
    int style, include_usage;
    uint64_t created;
    char response_id[33];
    char stops[NYA_GENERATION_MAX_STOPS][NYA_GENERATION_MAX_STOP_BYTES + 1];
    nya_generation_stream options;
} nya_stream_client;

static int nya_stream_parse_id(const nya_http_request *r, char *id, size_t capacity)
{
    if (nya_json_string(r->body, r->body_length, "generation_id", id, capacity) || !*id) return -1;
    return id[strspn(id, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")] ? -1 : 0;
}

static int nya_stream_register(nya_stream_client *s)
{
    nya_server_internal *internal = s->server->internal;
    nya_server_models_lock(s->server);
    for (nya_stream_client *p = internal->streams; p; p = p->next) {
        if (*s->id && !strcmp(s->id, p->id)) {
            nya_server_models_unlock(s->server);
            return -1;
        }
    }
    s->next = internal->streams;
    internal->streams = s;
    nya_server_models_unlock(s->server);
    return 0;
}

static void nya_stream_unregister(nya_stream_client *s)
{
    if (!s->enabled) return;
    nya_server_internal *internal = s->server->internal;
    nya_server_models_lock(s->server);
    nya_stream_client **link = &internal->streams;
    while (*link && *link != s) link = &(*link)->next;
    if (*link) *link = s->next;
    nya_server_models_unlock(s->server);
}

static void nya_stream_cancel_model(nya_server *server, uint64_t model_id)
{
    nya_server_internal *internal = server->internal;
    nya_server_models_lock(server);
    for (nya_stream_client *s = internal->streams; s; s = s->next) {
        if (s->target == model_id || s->draft == model_id) s->cancelled = 1;
    }
    nya_server_models_unlock(server);
}

static int nya_handle_cancel_generation(nya_socket client, nya_server *server,
    const nya_http_request *r, const char *origin)
{
    nya_server_internal *internal = server->internal;
    char id[65];
    int found = 0;
    const char *keys[] = {"generation_id"};
    if (!nya_content_type_is_json(r->content_type))
        return nya_http_send_error(server,client,415,"Unsupported Media Type","json_required","Use Content-Type: application/json.",origin);
    if (nya_compat_keys(r->body, r->body_length, keys, 1) || nya_stream_parse_id(r, id, sizeof(id)))
        return nya_http_send_error(server,client,400,"Bad Request","invalid_generation_id","Provide a valid generation_id.",origin);
    nya_server_models_lock(server);
    for (nya_stream_client *s = internal->streams; s; s = s->next) {
        if (!strcmp(s->id, id)) {
            s->cancelled = found = 1;
            break;
        }
    }
    nya_server_models_unlock(server);
    return nya_http_send_response(server, client, 200, "OK", found ?
        "{\"version\":1,\"ok\":true,\"cancelled\":true}" :
        "{\"version\":1,\"ok\":true,\"cancelled\":false}", origin);
}

/* Accepted sockets are nonblocking. Limit polling overhead on tiny models
   while also checking layer boundaries during a long CPU forward. */
static int nya_stream_cancelled(void *user)
{
    nya_stream_client *s = user;
    if (s->disconnected || nya_server_stop_requested(s->server)) return 1;
    uint64_t now = nya_runtime_monotonic_milliseconds();
    if (now < s->next_check) return 0;
    char byte;
    int n = (int)recv(s->socket, &byte, 1, MSG_PEEK);
    if (!n || (n < 0 && !nya_socket_retryable())) {
        s->disconnected = 1;
        return 1;
    }
    nya_server_models_lock(s->server);
    int cancelled = s->cancelled;
    nya_server_models_unlock(s->server);
    if (!cancelled) s->next_check = now + 4;
    return cancelled;
}

/* No output queue. A stalled reader gets at most one second per emission,
   including all of its partial writes and UTF-8 chunk boundaries. */
static uint64_t nya_stream_deadline(const nya_stream_client *s)
{
    unsigned int timeout = s->server->config.settings->request_timeout_ms;
    return nya_runtime_monotonic_milliseconds() + (timeout < 1000 ? timeout : 1000);
}

static int nya_stream_write(nya_stream_client *s, const nya_text_builder *b, uint64_t deadline)
{
    if (b->failed || s->disconnected ||
        nya_socket_send_until(s->socket, b->data, b->length, s->server, deadline)) {
        s->disconnected = 1;
        return -1;
    }
    return 0;
}

/* One ID and timestamp identify every event in a compatibility response.
   Keep the native stream's generation_id and metrics entirely separate. */
static void nya_stream_compat_header(nya_text_builder *b, const nya_stream_client *s)
{
    nya_builder_append(b, "data: {\"id\":\"%s-%s\",\"object\":\"%s\",\"created\":%" PRIu64
        ",\"model\":\"%" PRIu64 "\",\"choices\":[",
        s->style == 3 ? "cmpl" : "chatcmpl", s->response_id,
        s->style == 3 ? "text_completion" : "chat.completion.chunk", s->created, s->target);
}

static void nya_stream_compat_choice(nya_text_builder *b, const nya_stream_client *s,
    int initial, const char *text, const nya_generation_response *out)
{
    const char *finish_reason = out ? nya_compat_finish_reason(out) : NULL;
    nya_stream_compat_header(b, s);
    nya_builder_append(b, "{\"index\":0,\"logprobs\":null,");
    if (s->style == 3) {
        nya_builder_append(b, "\"text\":");
        nya_builder_append_json_string(b, text);
    } else {
        nya_builder_append(b, "\"delta\":{");
        if (initial) nya_builder_append(b, "\"role\":\"assistant\",");
        if (!finish_reason) {
            nya_builder_append(b, "\"content\":");
            nya_builder_append_json_string(b, text);
        }
        nya_builder_append(b, "}");
    }
    nya_builder_append(b, ",\"finish_reason\":");
    if (finish_reason) nya_builder_append_json_string(b, finish_reason);
    else nya_builder_append(b, "null");
    nya_builder_append(b, "}]%s", s->include_usage ? ",\"usage\":null" : "");
    if (out && (out->metrics.requested_engine || nya_companion_engine(out->metrics.engine)))
        nya_generation_metrics_json(b,out);
    nya_builder_append(b,"}\n\n");
}

static int nya_stream_start(nya_stream_client *s, const char *origin)
{
    char headers[1024];
    nya_text_builder b;
    nya_builder_init(&b, headers, sizeof(headers));
    nya_builder_append(&b, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-store, no-transform\r\nConnection: close\r\n"
        "X-Content-Type-Options: nosniff\r\nVary: Origin\r\n");
    if (origin && *origin) nya_builder_append(&b, "Access-Control-Allow-Origin: %s\r\n", origin);
    nya_builder_append(&b, "\r\n");
    if (s->style) {
        if (nya_compat_request_id(s->response_id)) return -1;
        s->created = (uint64_t)time(NULL);
        if (s->style == 1) nya_stream_compat_choice(&b, s, 1, "", NULL);
    }
    return nya_stream_write(s, &b, nya_stream_deadline(s));
}

static int nya_stream_text(void *user, const char *bytes, size_t length)
{
    nya_stream_client *s = user;
    uint64_t deadline = nya_stream_deadline(s);
    while (length) {
        char piece[1025], frame[6 * (sizeof(piece) - 1) + 384];
        size_t n = length < sizeof(piece) ? length : sizeof(piece) - 1;
        while (n && n < length && ((unsigned char)bytes[n] & 0xc0) == 0x80) --n;
        if (!n || nya_stream_cancelled(s)) return -1;
        memcpy(piece, bytes, n);
        piece[n] = '\0';
        nya_text_builder b;
        nya_builder_init(&b, frame, sizeof(frame));
        if (s->style) nya_stream_compat_choice(&b, s, 0, piece, NULL);
        else {
            nya_builder_append(&b, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":");
            nya_builder_append_json_string(&b, piece);
            nya_builder_append(&b, "}}]}\n\n");
        }
        if (nya_stream_write(s, &b, deadline)) return -1;
        bytes += n;
        length -= n;
    }
    return 0;
}

/* Keep JSON and SSE counters identical. A textual stop can span an unknown
   number of hidden tokens, so its text delivery rate is not reported. */
static void nya_generation_metrics_json(nya_text_builder *b, const nya_generation_response *out)
{
    const nya_generation_metrics *m = &out->metrics;
    nya_builder_append(b,",\"metrics\":{");
    if (m->requested_engine && m->fallback_reason) {
        nya_builder_append(b,"\"requested_engine\":\"%s\",\"fallback_reason\":",m->requested_engine);
        nya_builder_append_json_string(b,m->fallback_reason);
        nya_builder_append(b,",");
    }
    if (m->draft_mode) {
        nya_builder_append(b,"\"draft_mode\":\"%s\",\"draft_tokens\":%zu,\"accepted_draft_tokens\":%zu,"
            "\"target_steps\":%zu,\"draft_kv_bytes\":%" PRIu64 ",\"draft_device_kv_bytes\":%" PRIu64 ","
            "\"draft_device_weights_bytes\":%" PRIu64 ",",m->draft_mode,out->draft_tokens,
            out->accepted_draft_tokens,out->target_steps,m->draft_kv_bytes,
            m->draft_device_kv_bytes,m->draft_device_weights_bytes);
    }
    if (m->taffy_threads) nya_builder_append(b,"\"taffy_threads\":%u,",m->taffy_threads);
    if (m->taffy_batch) nya_builder_append(b,"\"taffy_batch\":%u,",m->taffy_batch);
    nya_builder_append(b, "\"engine\":\"%s\",\"compute\":\"%s\",\"execution\":\"%s\",\"kv_type\":\"%s\","
        "\"page_size\":%zu,\"paged_attention_calls\":%" PRIu64 ",\"host_kv_bytes\":%" PRIu64 ","
        "\"device_kv_bytes\":%" PRIu64 ",\"device_weights_bytes\":%" PRIu64 ",\"device_scratch_bytes\":%" PRIu64 ","
        "\"gpu_ffn_layers\":%u,\"gpu_ffn_calls\":%" PRIu64 ",\"verification_batches\":%zu,\"verification_ms\":%.9g,\"rollback_ms\":%.9g,\"draft_ms\":%.9g,"
        "\"prompt_ms\":%.9g,\"ttft_ms\":%.9g,\"decode_ms\":%.9g,\"decode_tokens\":%zu,\"tokens_per_second\":",
        m->engine, m->compute, m->execution, m->kv_type, m->page_size, m->paged_attention_calls, m->host_kv_bytes,
        m->device_kv_bytes, m->device_weights_bytes, m->device_scratch_bytes, m->gpu_ffn_layers, m->gpu_ffn_calls, m->verification_batches,
        m->verification_ms, m->rollback_ms, m->draft_ms, m->prompt_ms, m->ttft_ms, m->decode_ms, m->decode_tokens);
    if (m->decode_ms > 0 && m->decode_tokens && out->stop_reason != NYA_GENERATION_STOP_SEQUENCE)
        nya_builder_append(b, "%.9g}", (double)m->decode_tokens * 1000.0 / m->decode_ms);
    else nya_builder_append(b, "null}");
}

static int nya_stream_finish(nya_stream_client *s, const nya_generation_response *out, const char *error)
{
    char frame[4096];
    nya_text_builder b;
    nya_builder_init(&b, frame, sizeof(frame));
    if (error || s->cancelled) {
        nya_builder_append(&b, "data: {\"error\":{\"code\":\"%s\",\"message\":",
            s->cancelled ? "cancelled" : "generation_failed");
        nya_builder_append_json_string(&b, s->cancelled ? "Generation cancelled." :
            *error ? error : "Generation failed.");
        nya_builder_append(&b, "}}\n\n");
    } else if (s->style) {
        nya_stream_compat_choice(&b, s, 0, "", out);
        if (s->include_usage) {
            nya_stream_compat_header(&b, s);
            nya_builder_append(&b, "],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,"
                "\"total_tokens\":%zu}}\n\n", out->prompt_tokens, out->generated_tokens,
                out->prompt_tokens + out->generated_tokens);
        }
    } else {
        nya_builder_append(&b, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu},"
            "\"seed\":%" PRIu64 ",\"stop_reason\":\"%s\",\"draft_tokens\":%zu,"
            "\"accepted_draft_tokens\":%zu,\"target_steps\":%zu",
            nya_compat_finish_reason(out),
            out->prompt_tokens, out->generated_tokens, out->seed, nya_generation_stop_reason_name(out->stop_reason),
            out->draft_tokens, out->accepted_draft_tokens, out->target_steps);
        nya_generation_metrics_json(&b, out);
        nya_builder_append(&b, "}\n\n");
    }
    nya_builder_append(&b, "data: [DONE]\n\n");
    return nya_stream_write(s, &b, nya_stream_deadline(s));
}

/* The dispatch layer has already validated this complete JSON object. */
static int nya_stream_options(nya_stream_client *s, const nya_http_request *r, nya_generation_request *request)
{
    const char *stream = nya_json_value(r->body, r->body_length, "stream");
    const char *cursor = nya_json_value(r->body, r->body_length, "stop");
    const char *end = r->body + r->body_length;
    if (stream && *stream != 't' && *stream != 'f') return -1;
    s->enabled = stream && *stream == 't';
    s->style = r->api_style;
    const char *options = nya_json_value(r->body, r->body_length, "stream_options");
    if (s->style && options) {
        const char *keys[] = {"include_usage"}, *after = options;
        if (!s->enabled || nya_json_skip_value(&after,end,0)) return -1;
        size_t length = (size_t)(after-options);
        if (nya_compat_keys(options,length,keys,1)) return -1;
        const char *usage = nya_json_value(options,length,"include_usage");
        if (usage && *usage != 't' && *usage != 'f') return -1;
        s->include_usage = usage && *usage == 't';
    }
    if (nya_json_value(r->body, r->body_length, "generation_id") &&
        (!s->enabled || nya_stream_parse_id(r, s->id, sizeof(s->id)))) return -1;
    if (s->enabled) {
        s->options.user = s;
        s->options.cancelled = nya_stream_cancelled;
        s->options.text = nya_stream_text;
        request->stream = &s->options;
    }
    if (!cursor) return 0;
    request->stream = &s->options;
    int array = *cursor == '[';
    if (array) ++cursor;
    for (size_t i = 0; i < NYA_GENERATION_MAX_STOPS; ++i) {
        nya_json_space(&cursor, end);
        if (nya_json_decode_string(&cursor, end, s->stops[i], sizeof(s->stops[i])) || !s->stops[i][0]) return -1;
        s->options.stop[i] = s->stops[i];
        nya_json_space(&cursor, end);
        if (!array || (cursor < end && *cursor == ']')) return 0;
        if (cursor >= end || *cursor++ != ',') return -1;
    }
    return -1;
}
