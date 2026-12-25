#include "remote.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    GtkWidget *type, *url, *model, *key, *stream, *enable, *status, *profiles, *catalog, *forget;
    char *base, *id, *reply;
    gboolean llama, syncing;
} Remote;

char *json_quote(const char *value)
{
    GString *out = g_string_new("\"");
    for (const char *p = value ? value : ""; *p; ++p) {
        if (*p == '"' || *p == '\\') g_string_append_c(out, '\\');
        if ((unsigned char)*p < 32) g_string_append_printf(out, "\\u%04x", (unsigned)*p);
        else g_string_append_c(out, *p);
    }
    g_string_append_c(out, '"');
    return g_string_free(out, FALSE);
}

static char *endpoint(const char *input, gboolean llama)
{
    if (!input || !*input || strlen(input) > 2048 || strpbrk(input, " \t\r\n\\?#\"")) return NULL;
    GUri *uri = g_uri_parse(input, G_URI_FLAGS_NONE, NULL);
    if (!uri) return NULL;
    const char *scheme = g_uri_get_scheme(uri), *host = g_uri_get_host(uri);
    const char *path = g_uri_get_path(uri);
    GInetAddress *addr = host ? g_inet_address_new_from_string(host) : NULL;
    gboolean local = (addr && g_inet_address_get_is_loopback(addr)) || (host && !g_ascii_strcasecmp(host, "localhost"));
    gboolean valid = host && *host && !g_uri_get_userinfo(uri) &&
        (!g_strcmp0(scheme, "https") || (!g_strcmp0(scheme, "http") && local)) &&
        (!llama || (local && (!*path || !strcmp(path, "/") || !strcmp(path, "/v1") || !strcmp(path, "/v1/"))));
    char *url = NULL;
    if (valid) {
        url = g_strdup(input);
        while (g_str_has_suffix(url, "/")) url[strlen(url)-1] = 0;
        if (llama && !g_str_has_suffix(url, "/v1")) {
            char *base = url;
            url = g_strconcat(base, "/v1", NULL);
            g_free(base);
        }
    }
    g_clear_object(&addr);
    g_uri_unref(uri);
    return url;
}

const char *remote_name(Workspace *app)
{
    Remote *r = app->remote_state;
    return r ? r->id : NULL;
}

const char *remote_url(Workspace *app)
{
    Remote *r = app->remote_state;
    return r ? r->base : NULL;
}

const char *remote_reply(Workspace *app)
{
    Remote *r = app->remote_state;
    return r ? r->reply : NULL;
}

void remote_record(Workspace *app, Connection *conn)
{
    Remote *r = app->remote_state;
    g_free(r->reply);
    r->reply = g_steal_pointer(&conn->reply);
}

static const char *profile_group(const Remote *r)
{
    return r->llama ? "llama.cpp" : "OpenAI";
}

static gboolean model_id_valid(const char *id)
{
    if (!id || !*id || strlen(id) > 512 || !g_utf8_validate(id, -1, NULL)) return FALSE;
    for (const char *p = id; *p; p = g_utf8_next_char(p)) {
        gunichar ch = g_utf8_get_char(p);
        if (g_unichar_iscntrl(ch) || (g_unichar_isspace(ch) && (p == id || !*g_utf8_next_char(p)))) return FALSE;
    }
    return TRUE;
}

static gboolean key_valid(const char *key)
{
    if (strlen(key) > 4096) return FALSE;
    for (const char *p = key; *p; ++p)
        if (!g_ascii_isgraph(*p) || *p == '"' || *p == '\\') return FALSE;
    return TRUE;
}

/* Saving a profile never activates a provider or persists a bearer token. */
static char *store_profile(Workspace *app, gboolean activate)
{
    Remote *r = app->remote_state;
    const char *id = gtk_editable_get_text(GTK_EDITABLE(r->model));
    if ((activate || *id) && !model_id_valid(id)) {
        notice(app, "Use a model ID of up to 512 bytes with no leading or trailing spaces.");
        return NULL;
    }
    if (activate && !key_valid(gtk_editable_get_text(GTK_EDITABLE(r->key)))) {
        notice(app, "Check your API key or leave it blank.");
        return NULL;
    }
    char *url = endpoint(gtk_editable_get_text(GTK_EDITABLE(r->url)), r->llama);
    if (!url) {
        notice(app, "Use an HTTPS base URL or loopback HTTP URL. llama.cpp requires a loopback address.");
        return NULL;
    }
    const char *group = profile_group(r);
    g_key_file_set_string(app->prefs, group, "url", url);
    g_key_file_set_string(app->prefs, group, "model", id);
    g_key_file_set_boolean(app->prefs, group, "stream", gtk_check_button_get_active(GTK_CHECK_BUTTON(r->stream)));
    gtk_widget_set_sensitive(r->forget, TRUE);
    notice(app, "");
    return url;
}

static void save_profile(GtkWidget *source, Workspace *app)
{
    (void)source;
    Remote *r = app->remote_state;
    if (r->base) return;
    char *url = store_profile(app, FALSE);
    if (url) gtk_label_set_text(GTK_LABEL(r->status), "Profile saved. Local inference is still selected.");
    g_free(url);
}

static void toggle(GtkWidget *source, Workspace *app)
{
    Remote *r = app->remote_state;
    if (app->run || app->loading) { notice(app, "Wait for the current request to finish."); return; }
    if (r->base) {
        g_clear_pointer(&r->base, g_free);
        g_clear_pointer(&r->id, g_free);
        gtk_label_set_text(GTK_LABEL(r->status), "Local inference selected.");
        gtk_button_set_label(GTK_BUTTON(source), "Use endpoint");
        gtk_widget_set_sensitive(r->profiles, TRUE);
    } else {
        char *curl = g_find_program_in_path("curl");
        if (!curl) { notice(app, "Endpoint support requires curl on PATH."); return; }
        g_free(curl);
        r->base = store_profile(app, TRUE);
        if (!r->base) return;
        r->id = g_strdup(gtk_editable_get_text(GTK_EDITABLE(r->model)));
        gtk_label_set_text(GTK_LABEL(r->status), "Endpoint enabled for this session. Other workspaces still run locally.");
        gtk_button_set_label(GTK_BUTTON(source), "Return to local");
        gtk_widget_set_sensitive(r->profiles, FALSE);
    }
    notice(app, "");
    runtime_changed(app);
}


static void sync_selection(Remote *r)
{
    /* GtkDropDown always selects an item. Reserve row zero for manual IDs. */
    guint selected = 0;
    GtkStringList *ids = GTK_STRING_LIST(gtk_drop_down_get_model(GTK_DROP_DOWN(r->catalog)));
    if (!ids) return;
    const char *model = gtk_editable_get_text(GTK_EDITABLE(r->model));
    for (guint i = 1; i < g_list_model_get_n_items(G_LIST_MODEL(ids)); ++i)
        if (!strcmp(gtk_string_list_get_string(ids, i), model)) { selected = i; break; }
    r->syncing = TRUE;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(r->catalog), selected);
    r->syncing = FALSE;
}

static void catalog_selected(GObject *source, GParamSpec *spec, Workspace *app)
{
    (void)spec;
    Remote *r = app->remote_state;
    GtkStringObject *item = gtk_drop_down_get_selected_item(GTK_DROP_DOWN(source));
    if (!item || r->syncing) return;
    if (!gtk_drop_down_get_selected(GTK_DROP_DOWN(source))) {
        sync_selection(r);
        if (!r->base) gtk_widget_grab_focus(r->model);
        return;
    }
    if (r->base && (app->run || app->loading)) {
        sync_selection(r);
        notice(app, "Wait for the current request to finish before switching models.");
        return;
    }
    const char *id = gtk_string_object_get_string(item);
    r->syncing = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(r->model), id);
    r->syncing = FALSE;
    if (r->base) {
        g_free(r->id);
        r->id = g_strdup(id);
        g_key_file_set_string(app->prefs, profile_group(r), "model", id);
        notice(app, "");
        runtime_changed(app);
    }
}

static void clear_catalog(Remote *r)
{
    gtk_widget_set_visible(r->catalog, FALSE);
    gtk_drop_down_set_model(GTK_DROP_DOWN(r->catalog), NULL);
}

static guint catalog(Remote *r, const char *json)
{
    clear_catalog(r);
    if (!json || !g_utf8_validate(json, -1, NULL)) return 0;
    sqlite3 *db = NULL;
    sqlite3_stmt *stmt = NULL;
    GtkStringList *ids = gtk_string_list_new(NULL);
    gtk_string_list_append(ids, "Choose a listed model");
    GHashTable *seen = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
    guint count = 0;
    const char *sql = "SELECT CASE WHEN type='object' AND json_type(value,'$.id')='text' "
        "THEN json_extract(value,'$.id') END FROM json_each(?1,'$.data') "
        "WHERE json_valid(?1) AND json_extract(?1,'$.error') IS NULL "
        "AND json_type(?1,'$.data')='array' AND json_array_length(?1,'$.data')<=512";
    if (sqlite3_open(":memory:", &db) == SQLITE_OK && sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, json, -1, SQLITE_TRANSIENT);
        int rc;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            const char *id = (const char *)sqlite3_column_text(stmt, 0);
            if (!model_id_valid(id) || strlen(id) != (size_t)sqlite3_column_bytes(stmt, 0)) break;
            if (!g_hash_table_add(seen, g_strdup(id))) continue;
            gtk_string_list_append(ids, id);
            count++;
        }
        if (rc != SQLITE_DONE) count = 0;
    }
    sqlite3_finalize(stmt);
    if (db) sqlite3_close(db);
    g_hash_table_unref(seen);
    if (count) {
        r->syncing = TRUE;
        gtk_drop_down_set_model(GTK_DROP_DOWN(r->catalog), G_LIST_MODEL(ids));
        if (!*gtk_editable_get_text(GTK_EDITABLE(r->model)))
            gtk_editable_set_text(GTK_EDITABLE(r->model), gtk_string_list_get_string(ids, 1));
        r->syncing = FALSE;
        sync_selection(r);
        gtk_widget_set_visible(r->catalog, TRUE);
    }
    g_object_unref(ids);
    return count;
}

static void found(GObject *source, GAsyncResult *result, gpointer data)
{
    (void)source;
    Workspace *app = data;
    Remote *r = app->remote_state;
    Connection *conn = g_task_get_task_data(G_TASK(result));
    guint count = g_task_propagate_boolean(G_TASK(result), NULL) ? catalog(r, conn->reply) : 0;
    gboolean cancelled = g_cancellable_is_cancelled(app->run);
    g_clear_object(&app->run);
    gtk_widget_set_sensitive(r->profiles, TRUE);
    gtk_widget_set_sensitive(r->enable, TRUE);
    if (count) {
        char *msg = g_strdup_printf("Found %u model%s. Choose one or enter a model ID.", count, count == 1 ? "" : "s");
        gtk_label_set_text(GTK_LABEL(r->status), msg);
        g_free(msg);
    } else gtk_label_set_text(GTK_LABEL(r->status), cancelled ? "Model discovery cancelled." :
        "No valid model list returned. Check the URL and API key or enter a model ID.");
    runtime_changed(app);
}

static void fetch(GTask *task, gpointer source, gpointer data, GCancellable *cancel)
{
    (void)source;
    char error[128];
    g_task_return_boolean(task, remote_generate(data, NULL, cancel, NULL, error, sizeof(error)));
}

static void free_connection(gpointer data)
{
    remote_free(data);
}

static void discover(GtkWidget *source, Workspace *app)
{
    (void)source;
    Remote *r = app->remote_state;
    if (app->testing || app->run || app->loading || r->base) return;
    const char *key = gtk_editable_get_text(GTK_EDITABLE(r->key));
    char *base = endpoint(gtk_editable_get_text(GTK_EDITABLE(r->url)), r->llama);
    if (!base || !key_valid(key)) {
        notice(app, "Check the base URL and API key.");
        g_free(base);
        return;
    }
    Connection *conn = g_new0(Connection, 1);
    conn->url = g_strconcat(base, "/models", NULL);
    conn->key = g_strdup(key);
    g_free(base);
    gtk_widget_set_sensitive(r->profiles, FALSE);
    gtk_widget_set_sensitive(r->enable, FALSE);
    clear_catalog(r);
    notice(app, "");
    gtk_label_set_text(GTK_LABEL(r->status), "Requesting available models…");
    app->run = g_cancellable_new();
    runtime_changed(app);
    GTask *task = g_task_new(NULL, app->run, found, app);
    g_task_set_task_data(task, conn, free_connection);
    g_task_run_in_thread(task, fetch);
    g_object_unref(task);
}

static void stop_curl(GCancellable *cancel, GSubprocess *child)
{
    (void)cancel;
    g_subprocess_force_exit(child);
}

static void edited(GtkWidget *source, Remote *r)
{
    if (r->syncing) return;
    if (source == r->model) {
        sync_selection(r);
        return;
    }
    r->syncing = TRUE;
    clear_catalog(r);
    if (source == r->url) {
        gtk_editable_set_text(GTK_EDITABLE(r->key), "");
        gtk_editable_set_text(GTK_EDITABLE(r->model), "");
    }
    r->syncing = FALSE;
    gtk_label_set_text(GTK_LABEL(r->status), "Local inference selected.");
}

static void load_profile(GObject *source, GParamSpec *spec, Workspace *app)
{
    (void)spec;
    Remote *r = app->remote_state;
    r->syncing = TRUE;
    clear_catalog(r);
    r->llama = gtk_drop_down_get_selected(GTK_DROP_DOWN(source)) == 0;
    const char *group = profile_group(r);
    char *url = g_key_file_get_string(app->prefs, group, "url", NULL);
    char *model = g_key_file_get_string(app->prefs, group, "model", NULL);
    gtk_editable_set_text(GTK_EDITABLE(r->url), url ? url :
        r->llama ? "http://127.0.0.1:8080/v1" : "https://api.openai.com/v1");
    gtk_editable_set_text(GTK_EDITABLE(r->model), model ? model : "");
    gtk_editable_set_text(GTK_EDITABLE(r->key), "");
    gtk_check_button_set_active(GTK_CHECK_BUTTON(r->stream),
        !g_key_file_has_key(app->prefs, group, "stream", NULL) || g_key_file_get_boolean(app->prefs, group, "stream", NULL));
    gtk_widget_set_sensitive(r->forget, url || model || g_key_file_has_key(app->prefs, group, "stream", NULL));
    gtk_label_set_text(GTK_LABEL(r->status), "Local inference selected.");
    r->syncing = FALSE;
    g_free(url);
    g_free(model);
}

static void forget_profile(GtkWidget *source, Workspace *app)
{
    (void)source;
    Remote *r = app->remote_state;
    if (r->base) return;
    const char *group = profile_group(r);
    g_key_file_remove_key(app->prefs, group, "url", NULL);
    g_key_file_remove_key(app->prefs, group, "model", NULL);
    g_key_file_remove_key(app->prefs, group, "stream", NULL);
    load_profile(G_OBJECT(r->type), NULL, app);
    gtk_label_set_text(GTK_LABEL(r->status), "Profile cleared. Default settings restored.");
    notice(app, "");
}

static void setup_model(GtkSignalListItemFactory *factory, GtkListItem *item, gpointer data)
{
    (void)factory;
    (void)data;
    GtkWidget *name = label("", NULL);
    gtk_label_set_ellipsize(GTK_LABEL(name), PANGO_ELLIPSIZE_MIDDLE);
    gtk_label_set_max_width_chars(GTK_LABEL(name), 26);
    gtk_widget_set_hexpand(name, TRUE);
    gtk_list_item_set_child(item, name);
}

static void bind_model(GtkSignalListItemFactory *factory, GtkListItem *item, gpointer data)
{
    (void)factory;
    (void)data;
    const char *id = gtk_string_object_get_string(GTK_STRING_OBJECT(gtk_list_item_get_item(item)));
    GtkWidget *name = gtk_list_item_get_child(item);
    gtk_label_set_text(GTK_LABEL(name), id);
    gtk_widget_set_tooltip_text(name, id);
}

GtkWidget *build_remote(Workspace *app)
{
    Remote *r = app->remote_state = g_new0(Remote, 1);
    GtkWidget *card = box(GTK_ORIENTATION_VERTICAL, 9, "card");
    append(card, label("CONNECTIONS", "eyebrow"));
    GtkWidget *hint = label("Chat history and Playground prompts go to the selected server when you generate. Agent runs can also use this connection.", "muted");
    gtk_label_set_wrap(GTK_LABEL(hint), TRUE);
    append(card, hint);
    r->profiles = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    append(card, r->profiles);
    const char *names[] = {"llama.cpp on this computer", "OpenAI compatible", NULL};
    r->type = gtk_drop_down_new_from_strings(names);
    append(r->profiles, r->type);
    r->url = gtk_entry_new();
    r->model = gtk_entry_new();
    r->key = gtk_password_entry_new();
    r->stream = gtk_check_button_new_with_label("Stream responses");
    append(r->profiles, label("Base URL", "name"));
    append(r->profiles, r->url);
    append(r->profiles, label("API key (optional)", "name"));
    append(r->profiles, r->key);
    GtkWidget *privacy = label("Saving or using a profile remembers its URL, model and streaming preference. The key stays in memory and clears when you edit the URL or switch profiles.", "muted");
    gtk_label_set_wrap(GTK_LABEL(privacy), TRUE);
    append(r->profiles, privacy);
    append(r->profiles, button("Test and list models", NULL, G_CALLBACK(discover), app));
    append(card, label("Model ID", "name"));
    append(card, r->model);
    r->catalog = gtk_drop_down_new(NULL, gtk_property_expression_new(GTK_TYPE_STRING_OBJECT, NULL, "string"));
    GtkListItemFactory *factory = gtk_signal_list_item_factory_new();
    g_signal_connect(factory, "setup", G_CALLBACK(setup_model), NULL);
    g_signal_connect(factory, "bind", G_CALLBACK(bind_model), NULL);
    gtk_drop_down_set_factory(GTK_DROP_DOWN(r->catalog), factory);
    gtk_drop_down_set_enable_search(GTK_DROP_DOWN(r->catalog), TRUE);
    g_object_unref(factory);
    gtk_widget_set_visible(r->catalog, FALSE);
    append(card, r->catalog);
    g_signal_connect(r->catalog, "notify::selected-item", G_CALLBACK(catalog_selected), app);
    append(card, r->stream);
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    GtkWidget *save = button("Save profile", NULL, G_CALLBACK(save_profile), app);
    r->forget = button("Forget", "flat", G_CALLBACK(forget_profile), app);
    gtk_widget_set_hexpand(save, TRUE);
    append(actions, save);
    append(actions, r->forget);
    append(card, actions);
    g_object_bind_property(r->profiles, "sensitive", r->model, "sensitive", G_BINDING_SYNC_CREATE);
    g_object_bind_property(r->profiles, "sensitive", r->stream, "sensitive", G_BINDING_SYNC_CREATE);
    g_object_bind_property(r->profiles, "sensitive", actions, "sensitive", G_BINDING_SYNC_CREATE);
    r->enable = button("Use endpoint", "primary", G_CALLBACK(toggle), app);
    append(card, r->enable);
    r->status = label("Local inference selected.", "muted");
    gtk_label_set_wrap(GTK_LABEL(r->status), TRUE);
    append(card, r->status);
    g_signal_connect(r->type, "notify::selected", G_CALLBACK(load_profile), app);
    g_signal_connect(r->url, "changed", G_CALLBACK(edited), r);
    g_signal_connect(r->key, "changed", G_CALLBACK(edited), r);
    g_signal_connect(r->model, "changed", G_CALLBACK(edited), r);
    load_profile(G_OBJECT(r->type), NULL, app);
    return card;
}

void remote_cleanup(Workspace *app)
{
    Remote *r = app->remote_state;
    g_free(r->base);
    g_free(r->id);
    g_free(r->reply);
    g_free(r);
    app->remote_state = NULL;
}

char *remote_messages(const ChatThread *thread, const char *prompt)
{
    GString *body = g_string_new("[");
    if (thread) {
        if (*thread->instruction) {
            char *sys = json_quote(thread->instruction);
            g_string_append_printf(body, "{\"role\":\"system\",\"content\":%s}%s", sys,
                thread->messages->len ? "," : "");
            g_free(sys);
        }
        for (guint i = 0; i < thread->messages->len; ++i) {
            ChatMessage *message = g_ptr_array_index(thread->messages, i);
            char *text = json_quote(message->text);
            g_string_append_printf(body, "{\"role\":\"%s\",\"content\":%s}%s", message->role, text,
                                    i+1 == thread->messages->len ? "" : ",");
            g_free(text);
        }
    } else {
        char *text = json_quote(prompt);
        g_string_append_printf(body, "{\"role\":\"user\",\"content\":%s}", text);
        g_free(text);
    }
    g_string_append_c(body, ']');
    return g_string_free(body, FALSE);
}

Connection *remote_connection(Workspace *app, const char *messages, const char *tools, const char *model)
{
    Remote *r = app->remote_state;
    if (!r || !r->base || !messages) return NULL;
    Connection *c = g_new0(Connection, 1);
    c->url = g_strconcat(r->base, "/chat/completions", NULL);
    c->model = g_strdup(model ? model : r->id);
    c->key = g_strdup(gtk_editable_get_text(GTK_EDITABLE(r->key)));
    c->messages = g_strdup(messages);
    c->tools = g_strdup(tools);
    c->stream = !tools && gtk_check_button_get_active(GTK_CHECK_BUTTON(r->stream));
    c->llama = r->llama;
    return c;
}

void remote_free(Connection *c)
{
    if (!c) return;
    g_free(c->url);
    g_free(c->model);
    g_free(c->key);
    g_free(c->messages);
    g_free(c->tools);
    g_free(c->reply);
    g_free(c);
}

static char *payload(Connection *c, const nya_generation_request *r)
{
    char *model = json_quote(c->model);
    GString *body = g_string_new(NULL);
    g_string_append_printf(body, "{\"model\":%s,\"messages\":%s,\"max_tokens\":%zu,\"stream\":%s",
        model, c->messages, r->max_tokens, c->stream ? "true" : "false");
    g_free(model);
    char number[G_ASCII_DTOSTR_BUF_SIZE];
    g_string_append_printf(body, ",\"temperature\":%s", g_ascii_dtostr(number, sizeof(number), r->temperature));
    g_string_append_printf(body, ",\"top_p\":%s", g_ascii_dtostr(number, sizeof(number), r->top_p));
    if (r->frequency_penalty) g_string_append_printf(body, ",\"frequency_penalty\":%s",
        g_ascii_dtostr(number, sizeof(number), r->frequency_penalty));
    if (r->presence_penalty) g_string_append_printf(body, ",\"presence_penalty\":%s",
        g_ascii_dtostr(number, sizeof(number), r->presence_penalty));
    if (c->stream) g_string_append(body, ",\"stream_options\":{\"include_usage\":true}");
    if (c->fixed_seed && c->llama)
        g_string_append_printf(body, ",\"seed\":%" G_GUINT64_FORMAT, (guint64)r->seed);
    if (c->llama) g_string_append_printf(body, ",\"top_k\":%zu", r->top_k);
    if (r->stream->stop[0]) {
        g_string_append(body, ",\"stop\":[");
        for (size_t i = 0; i < NYA_GENERATION_MAX_STOPS && r->stream->stop[i]; ++i) {
            char *s = json_quote(r->stream->stop[i]);
            g_string_append_printf(body, "%s%s", i ? "," : "", s);
            g_free(s);
        }
        g_string_append_c(body, ']');
    }
    if (c->tools && strcmp(c->tools, "[]")) g_string_append_printf(body, ",\"tools\":%s", c->tools);
    g_string_append_c(body, '}');
    return g_string_free(body, FALSE);
}

static gboolean parse_reply(sqlite3_stmt *stmt, const char *data, Connection *c, GString *text,
                            const nya_generation_stream *stream, size_t *tokens, gboolean *finished)
{
    if (c->stream) {
        if (strncmp(data, "data:", 5)) return TRUE;
        data += 5;
        while (*data == ' ') data++;
        if (!strcmp(data, "[DONE]")) { *finished = TRUE; return TRUE; }
    }
    sqlite3_reset(stmt);
    sqlite3_bind_text(stmt, 1, data, -1, SQLITE_TRANSIENT);
    if (sqlite3_step(stmt) != SQLITE_ROW || sqlite3_column_type(stmt, 4) != SQLITE_NULL) return FALSE;
    const char *part = (const char *)sqlite3_column_text(stmt, 0);
    const char *msg = (const char *)sqlite3_column_text(stmt, 1);
    sqlite3_int64 count = sqlite3_column_int64(stmt, 2);
    if (count > 0 && count < INT32_MAX) *tokens = (size_t)count;
    if (part) {
        size_t length = strlen(part);
        if (length != (size_t)sqlite3_column_bytes(stmt, 0) || text->len + length > FYODOR_STORE_CONTENT_LIMIT ||
            !g_utf8_validate(part, -1, NULL)) return FALSE;
        g_string_append(text, part);
        if (c->stream && length && stream->text(stream->user, part, length)) return FALSE;
    }
    if (msg && !c->stream) c->reply = g_strdup(msg);
    if (sqlite3_column_type(stmt, 3) != SQLITE_NULL || (!c->stream && msg)) *finished = TRUE;
    return TRUE;
}

static const char *parse_sql =
    "SELECT coalesce(json_extract(?1,'$.choices[0].delta.content'),"
    "json_extract(?1,'$.choices[0].message.content')),json_extract(?1,'$.choices[0].message'),"
    "json_extract(?1,'$.usage.completion_tokens'),json_extract(?1,'$.choices[0].finish_reason'),"
    "json_extract(?1,'$.error')";

/* The curl config is read from stdin. Disable user curlrc, redirects and URL
 * globbing so only one request reaches the explicitly selected endpoint. */
gboolean remote_generate(Connection *c, const nya_generation_request *request, GCancellable *cancel,
                         nya_generation_response *response, char *error, size_t capacity)
{
    g_strlcpy(error, "Endpoint request failed. Check the connection, model and API key in Settings.", capacity);
    char *body = request ? payload(c, request) : NULL;
    char *escaped = json_quote(body);
    g_free(body);
    GString *config = g_string_new("header = \"Content-Type: application/json\"\n");
    if (*c->key) g_string_append_printf(config, "header = \"Authorization: Bearer %s\"\n", c->key);
    if (request) g_string_append_printf(config, "data-raw = %s\n", escaped);
    g_free(escaped);
    GSubprocess *child = g_subprocess_new(G_SUBPROCESS_FLAGS_STDIN_PIPE | G_SUBPROCESS_FLAGS_STDOUT_PIPE |
        G_SUBPROCESS_FLAGS_STDERR_SILENCE, NULL, "curl", "-q", "--no-buffer", "--fail", "--silent",
        "--globoff", "--proto", "=http,https", "--connect-timeout", "15", "--max-time", request ? "600" : "20",
        "--config", "-", "--url", c->url, NULL);
    gulong signal = child ? g_cancellable_connect(cancel, G_CALLBACK(stop_curl), child, NULL) : 0;
    gboolean ok = FALSE, finished = FALSE;
    sqlite3 *db = NULL;
    sqlite3_stmt *stmt = NULL;
    GString *input = g_string_new(NULL), *text = g_string_new(NULL);
    if (!child || sqlite3_open(":memory:", &db) != SQLITE_OK ||
        sqlite3_prepare_v2(db, parse_sql, -1, &stmt, NULL) != SQLITE_OK) goto end;
    GOutputStream *in = g_subprocess_get_stdin_pipe(child);
    if (!g_output_stream_write_all(in, config->str, config->len, NULL, cancel, NULL) ||
        !g_output_stream_close(in, cancel, NULL)) goto end;
    char block[8192];
    size_t total = 0;
    for (;;) {
        gssize n = g_input_stream_read(g_subprocess_get_stdout_pipe(child), block, sizeof(block), cancel, NULL);
        if (n < 0 || (total += (size_t)n) > 16 * FYODOR_STORE_CONTENT_LIMIT || memchr(block, 0, (size_t)n)) goto end;
        if (!n) break;
        g_string_append_len(input, block, n);
        if (c->stream) {
            char *newline;
            while ((newline = strchr(input->str, '\n'))) {
                gssize count = newline - input->str;
                *newline = 0;
                if (count && input->str[count-1] == '\r') input->str[count-1] = 0;
                if (!parse_reply(stmt, input->str, c, text, request->stream, &response->generated_tokens, &finished)) goto end;
                g_string_erase(input, 0, count + 1);
            }
        }
    }
    if (!request) {
        ok = input->len <= FYODOR_STORE_CONTENT_LIMIT && g_subprocess_wait_check(child, cancel, NULL);
        if (ok) c->reply = g_strdup(input->str);
        goto end;
    }
    if (input->len && !parse_reply(stmt, input->str, c, text, request->stream, &response->generated_tokens, &finished)) goto end;
    if (!finished || (!text->len && !(c->tools && c->reply)) || !g_subprocess_wait_check(child, cancel, NULL)) goto end;
    response->text = malloc(text->len + 1);
    if (!response->text) goto end;
    memcpy(response->text, text->str, text->len + 1);
    response->text_length = text->len;
    ok = TRUE;
end:
    if (signal) g_cancellable_disconnect(cancel, signal);
    if (child && !ok) {
        g_subprocess_force_exit(child);
        g_subprocess_wait(child, NULL, NULL);
    }
    g_clear_object(&child);
    sqlite3_finalize(stmt);
    if (db) sqlite3_close(db);
    g_string_free(input, TRUE);
    g_string_free(text, TRUE);
    g_string_free(config, TRUE);
    return ok;
}

gboolean remote_test(Workspace *app)
{
    if (!app->testing || remote_name(app)) return FALSE;
    Remote *r = app->remote_state;
    GKeyFile *prefs = app->prefs;
    app->prefs = g_key_file_new();
    gtk_drop_down_set_selected(GTK_DROP_DOWN(r->type), 1);
    gtk_editable_set_text(GTK_EDITABLE(r->url), "https://example.invalid/v1/");
    gtk_editable_set_text(GTK_EDITABLE(r->key), "ephemeral-fixture");
    gtk_editable_set_text(GTK_EDITABLE(r->model), "second");
    gtk_check_button_set_active(GTK_CHECK_BUTTON(r->stream), FALSE);
    save_profile(NULL, app);
    char *settings = g_key_file_to_data(app->prefs, NULL, NULL);
    gboolean ok = !remote_name(app) && strstr(settings, "example.invalid") && !strstr(settings, "ephemeral-fixture");
    g_free(settings);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(r->type), 0);
    ok = ok && !*gtk_editable_get_text(GTK_EDITABLE(r->key)) && !*gtk_editable_get_text(GTK_EDITABLE(r->model));
    gtk_drop_down_set_selected(GTK_DROP_DOWN(r->type), 1);
    const char *models = "{\"data\":[{\"id\":\"first\"},{\"id\":\"second\"},{\"id\":\"first\"}]}";
    ok = ok && !gtk_check_button_get_active(GTK_CHECK_BUTTON(r->stream)) && catalog(r, models) == 2 &&
        gtk_drop_down_get_selected(GTK_DROP_DOWN(r->catalog)) == 2 &&
        !strcmp(gtk_editable_get_text(GTK_EDITABLE(r->model)), "second");
    gtk_editable_set_text(GTK_EDITABLE(r->model), "manual");
    ok = ok && catalog(r, models) == 2 && !gtk_drop_down_get_selected(GTK_DROP_DOWN(r->catalog)) &&
        !strcmp(gtk_editable_get_text(GTK_EDITABLE(r->model)), "manual");
    gtk_drop_down_set_selected(GTK_DROP_DOWN(r->catalog), 1);
    ok = ok && !strcmp(gtk_editable_get_text(GTK_EDITABLE(r->model)), "first");
    gtk_editable_set_text(GTK_EDITABLE(r->key), "another-key");
    ok = ok && !gtk_widget_get_visible(r->catalog) && catalog(r, models) == 2;
    gtk_editable_set_text(GTK_EDITABLE(r->url), "https://other.invalid/v1");
    ok = ok && !gtk_widget_get_visible(r->catalog) && !*gtk_editable_get_text(GTK_EDITABLE(r->key)) &&
        !*gtk_editable_get_text(GTK_EDITABLE(r->model));
    const char *invalid[] = {"{", "{\"data\":[{\"id\":\"valid\"},null]}", "{\"data\":[{\"id\":1}]}",
        "{\"data\":[{\"id\":\" first\"}]}", "{\"data\":[{\"id\":\"a\\u0000b\"}]}",
        "{\"data\":[{\"id\":\"a\\u0001b\"}]}", "{\"data\":[{\"id\":\"fake\"}],\"error\":true}"};
    for (gsize i = 0; i < G_N_ELEMENTS(invalid); ++i)
        if (catalog(r, invalid[i])) ok = FALSE;
    GString *too_many = g_string_new("{\"data\":[{\"id\":\"valid\"}");
    for (int i = 0; i < 512; ++i) g_string_append(too_many, ",{\"id\":\"other\"}");
    g_string_append(too_many, "]}");
    ok = ok && !catalog(r, too_many->str) && !gtk_widget_get_visible(r->catalog);
    g_string_free(too_many, TRUE);
    forget_profile(NULL, app);
    ok = ok && !g_key_file_has_key(app->prefs, "OpenAI", "url", NULL) &&
        !gtk_widget_get_sensitive(r->forget) && gtk_check_button_get_active(GTK_CHECK_BUTTON(r->stream));
    g_key_file_unref(app->prefs);
    app->prefs = prefs;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(r->type), 0);
    char *url = endpoint("http://127.0.0.1:8080/", TRUE);
    char *unsafe = endpoint("https://token@example.com/v1", FALSE);
    char *data = remote_messages(NULL, "A\n\"雪\"");
    ok = ok && !g_strcmp0(url, "http://127.0.0.1:8080/v1") && !unsafe && strstr(data, "\\u000a\\\"雪\\\"");
    g_free(data);
    g_free(url);
    g_free(unsafe);
    return ok;
}
