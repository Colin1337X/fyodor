#include "gui.h"
#include <glib/gstdio.h>
#include <string.h>
#ifndef G_OS_WIN32
#include <signal.h>
#endif

static const struct {
    const char *name, *path, *description;
} routes[] = {
    {"Native REST", "/api/v1", "Load models, inspect runtime settings, tokenize prompts and generate text."},
    {"OpenAI compatible", "/openai/v1", "Streaming chat, completions, embeddings and model listing."},
    {"Anthropic compatible", "/anthropic", "Messages, model listing and token counting."}
};

typedef struct ApiProcess ApiProcess;
typedef struct {
    GtkWidget *toggle, *share, *status, *token, *message;
    GtkWidget *urls[G_N_ELEMENTS(routes)], *copy[G_N_ELEMENTS(routes)];
    ApiProcess *process;
} Api;

/* The completion and pipe callbacks hold independent references. Detach the
 * UI on shutdown so an outstanding read cannot touch a destroyed workspace. */
struct ApiProcess {
    Api *ui;
    GSubprocess *child;
    char *cwd;
    int references;
    guint timer, port;
    gboolean stopping;
    const char *error;
    char line[128], token[65];
    gsize used;
};

static void wipe(char *data, gsize length)
{
    volatile char *p = data;
    while (length--) *p++ = 0;
}

static gboolean ready(ApiProcess *p)
{
    static const char prefix[] = "FYODOR_READY 127.0.0.1 ";
    gsize n = p->used;
    if (!n || n > sizeof(p->line) || p->line[--n] != '\n') return FALSE;
    if (n && p->line[n - 1] == '\r') --n;
    gsize start = sizeof(prefix) - 1;
    if (n < start + 66 || memcmp(p->line, prefix, start)) return FALSE;
    gsize separator = n - 65;
    if (separator > start + 5 || p->line[separator] != ' ') return FALSE;
    guint port = 0;
    for (gsize i = start; i < separator; ++i) {
        if (!g_ascii_isdigit(p->line[i])) return FALSE;
        port = port * 10 + (guint)(p->line[i] - '0');
    }
    if (!port || port > 65535) return FALSE;
    for (gsize i = separator + 1; i < n; ++i)
        if (!g_ascii_isxdigit(p->line[i])) return FALSE;
    p->port = port;
    memcpy(p->token, p->line + separator + 1, 64);
    p->token[64] = '\0';
    return TRUE;
}

static ApiProcess *retain(ApiProcess *process)
{
    ++process->references;
    return process;
}

static void release(ApiProcess *process)
{
    if (--process->references) return;
    g_clear_object(&process->child);
    g_free(process->cwd);
    wipe(process->line, sizeof(process->line));
    wipe(process->token, sizeof(process->token));
    g_free(process);
}

static void update(Api *api, const char *message)
{
    ApiProcess *p = api->process;
    gboolean live = p && p->port && !p->stopping;
    gtk_button_set_label(GTK_BUTTON(api->toggle), p ? "Stop server" : "Start server");
    gtk_widget_set_sensitive(api->toggle, !p || !p->stopping);
    gtk_widget_set_sensitive(api->share, !p);
    gtk_widget_set_sensitive(api->token, live);
    gtk_label_set_text(GTK_LABEL(api->status), !p ? "Stopped" :
        p->stopping ? "Stopping…" : live ? "Running" : "Starting…");
    gtk_label_set_text(GTK_LABEL(api->message), message);
    for (guint i = 0; i < G_N_ELEMENTS(routes); ++i) {
        char *url = live ? g_strdup_printf("http://127.0.0.1:%u%s", p->port, routes[i].path) : g_strdup(routes[i].path);
        gtk_label_set_text(GTK_LABEL(api->urls[i]), url);
        gtk_widget_set_sensitive(api->copy[i], live);
        g_free(url);
    }
}

static void copy_value(GtkWidget *source, Workspace *app)
{
    Api *api = app->api_state;
    ApiProcess *p = api->process;
    if (!p || !p->port || p->stopping) return;
    if (source == api->token) {
        gdk_clipboard_set_text(gtk_widget_get_clipboard(source), p->token);
        gtk_label_set_text(GTK_LABEL(api->message), "Session token copied. Clear clipboard history after use.");
        return;
    }
    for (guint i = 0; i < G_N_ELEMENTS(routes); i++) {
        if (source == api->copy[i]) {
            gdk_clipboard_set_text(gtk_widget_get_clipboard(source), gtk_label_get_text(GTK_LABEL(api->urls[i])));
            gtk_label_set_text(GTK_LABEL(api->message), "Base URL copied.");
        }
    }
}

static void clear_timer(ApiProcess *p)
{
    if (p->timer) g_source_remove(p->timer);
    p->timer = 0;
}

static void detach(ApiProcess *p)
{
    clear_timer(p);
    wipe(p->token, sizeof(p->token));
    if (p->cwd) {
        g_rmdir(p->cwd);
        g_clear_pointer(&p->cwd, g_free);
    }
    Api *api = p->ui;
    if (api) {
        p->ui = NULL;
        api->process = NULL;
        gtk_check_button_set_active(GTK_CHECK_BUTTON(api->share), FALSE);
        update(api, p->error ? p->error : p->stopping ? "Server stopped. Its token has expired." :
               "Server exited unexpectedly. Check the bundled backend and workspace access.");
        release(p);
    }
}

static void exited(GObject *source, GAsyncResult *result, gpointer data)
{
    ApiProcess *p = data;
    g_subprocess_wait_finish(G_SUBPROCESS(source), result, NULL);
    detach(p);
    release(p);
}

static gboolean timeout(gpointer data)
{
    ApiProcess *p = data;
    p->timer = 0;
    if (!p->stopping) p->error = "The server did not become ready in time.";
    p->stopping = TRUE;
    g_subprocess_force_exit(p->child);
    return G_SOURCE_REMOVE;
}

static void read_next(ApiProcess *p);

static void handshake(GObject *source, GAsyncResult *result, gpointer data)
{
    ApiProcess *p = data;
    gssize got = g_input_stream_read_finish(G_INPUT_STREAM(source), result, NULL);
    if (p->ui && !p->stopping) {
        if (got > 0) p->used += (gsize)got;
        if (got > 0 && !memchr(p->line, '\n', p->used) && p->used < sizeof(p->line)) {
            read_next(p);
            release(p);
            return;
        }
        clear_timer(p);
        if (ready(p)) {
            update(p->ui, "The server has its own model registry. Load a model through Native REST to begin.");
        } else {
            p->error = "Startup failed. Check the backend installation and workspace permissions.";
            p->stopping = TRUE;
            g_subprocess_force_exit(p->child);
        }
    }
    wipe(p->line, sizeof(p->line));
    release(p);
}

static void read_next(ApiProcess *p)
{
    g_input_stream_read_async(g_subprocess_get_stdout_pipe(p->child), p->line + p->used, sizeof(p->line) - p->used,
                              G_PRIORITY_DEFAULT, NULL, handshake, retain(p));
}

#ifdef G_OS_WIN32
/* Windows has no POSIX termination signal. Request a graceful shutdown from
 * the exact loopback address in the verified startup message. No proxy, host
 * lookup or redirects are involved. The deadline also covers busy models. */
static void request_stop(ApiProcess *p)
{
    GInetAddress *ip = g_inet_address_new_loopback(G_SOCKET_FAMILY_IPV4);
    GSocketAddress *address = g_inet_socket_address_new(ip, (guint16)p->port);
    GSocket *socket = g_socket_new(G_SOCKET_FAMILY_IPV4, G_SOCKET_TYPE_STREAM, G_SOCKET_PROTOCOL_TCP, NULL);
    if (socket) {
        g_socket_set_timeout(socket, 1);
        if (g_socket_connect(socket, address, NULL, NULL)) {
            char request[256];
            int n = g_snprintf(request, sizeof(request),
                "POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nAuthorization: Bearer %s\r\n"
                "Content-Length: 0\r\nConnection: close\r\n\r\n", p->port, p->token);
            if (n > 0 && (gsize)n < sizeof(request)) g_socket_send(socket, request, (gsize)n, NULL, NULL);
            wipe(request, sizeof(request));
        }
        g_object_unref(socket);
    }
    g_object_unref(address);
    g_object_unref(ip);
}
#endif

static void stop(ApiProcess *p)
{
    if (p->stopping) return;
    p->stopping = TRUE;
    clear_timer(p);
    update(p->ui, "Waiting for the server to release its models…");
    if (!p->port) {
        g_subprocess_force_exit(p->child);
        return;
    }
#ifdef G_OS_WIN32
    request_stop(p);
#else
    g_subprocess_send_signal(p->child, SIGTERM);
#endif
    p->timer = g_timeout_add_seconds(3, timeout, p);
}

static void toggle(GtkWidget *source, Workspace *app)
{
    (void)source;
    Api *api = app->api_state;
    if (app->testing) return;
    if (api->process) { stop(api->process); return; }
    char *path = sibling(app, "fyodor-backend");
    if (!path || !g_file_test(path, G_FILE_TEST_IS_REGULAR)) {
        update(api, "The bundled fyodor-backend executable is missing. Install it beside the desktop app.");
        g_free(path);
        return;
    }
    /* The backend consults ./config.yaml automatically. Give it a fresh,
     * private directory so a file in the caller's working directory cannot
     * select a fixed token or change startup behavior. */
    char *cwd = g_dir_make_tmp("fyodor-api-XXXXXX", NULL);
    if (!cwd) {
        update(api, "Could not create a temporary server directory.");
        g_free(path);
        return;
    }
    GSubprocessLauncher *launcher = g_subprocess_launcher_new(G_SUBPROCESS_FLAGS_STDOUT_PIPE |
                                                            G_SUBPROCESS_FLAGS_STDERR_SILENCE);
    g_subprocess_launcher_set_cwd(launcher, cwd);
    g_subprocess_launcher_unsetenv(launcher, "FYODOR_STORE_PATH");
    if (gtk_check_button_get_active(GTK_CHECK_BUTTON(api->share))) {
        char *store = g_canonicalize_filename(app->path, NULL);
        g_subprocess_launcher_setenv(launcher, "FYODOR_STORE_PATH", store, TRUE);
        g_free(store);
    }
    GSubprocess *child = g_subprocess_launcher_spawn(launcher, NULL, path, "--bind", "127.0.0.1", "--port", "0", NULL);
    g_object_unref(launcher);
    g_free(path);
    if (!child) {
        g_rmdir(cwd);
        g_free(cwd);
        update(api, "Could not launch fyodor-backend. Check installation and permissions.");
        return;
    }
    ApiProcess *p = g_new0(ApiProcess, 1);
    p->ui = api;
    p->child = child;
    p->cwd = cwd;
    api->process = retain(p);
    p->timer = g_timeout_add_seconds(12, timeout, p);
    update(api, "Waiting for a private local endpoint…");
    g_subprocess_wait_async(child, NULL, exited, retain(p));
    read_next(p);
}

static GtkWidget *wrapped(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(widget), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(widget), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_width_chars(GTK_LABEL(widget), 1);
    gtk_widget_set_hexpand(widget, TRUE);
    return widget;
}

static void add_example(GtkWidget *guide, const char *title, const char *description, const char *requests)
{
    GtkWidget *expand = gtk_expander_new(title);
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    gtk_widget_set_margin_top(body, 8);
    append(body, wrapped(description, "muted"));
    GtkWidget *sample = wrapped(requests, "console");
    gtk_label_set_selectable(GTK_LABEL(sample), TRUE);
    append(body, sample);
    gtk_expander_set_child(GTK_EXPANDER(expand), body);
    append(guide, expand);
}

GtkWidget *build_api(Workspace *app)
{
    Api *api = g_new0(Api, 1);
    app->api_state = api;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    GtkWidget *controls = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    GtkWidget *header = box(GTK_ORIENTATION_HORIZONTAL, 9, NULL);
    GtkWidget *title = wrapped("Local server", "section");
    append(header, title);
    api->status = label("", "type");
    append(header, api->status);
    append(controls, header);
    append(controls, wrapped("Listen on 127.0.0.1 with a free port and a new private token. "
        "Other apps need the token to use your server. Clipboard history may retain copied tokens.", "muted"));
    api->share = gtk_check_button_new_with_label("Share this workspace database");
    append(controls, api->share);
    append(controls, wrapped("Sharing gives authenticated clients read and write access to resources in all namespaces of this workspace.", "muted"));
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    api->toggle = button("Start server", "primary", G_CALLBACK(toggle), app);
    api->token = button("Copy token", NULL, G_CALLBACK(copy_value), app);
    append(actions, api->toggle);
    append(actions, api->token);
    append(controls, actions);
    api->message = wrapped("", "muted");
    append(controls, api->message);
    append(page, controls);
    append(page, label("Client connections", "section"));
    for (guint i = 0; i < G_N_ELEMENTS(routes); ++i) {
        GtkWidget *card = box(GTK_ORIENTATION_VERTICAL, 6, "card");
        GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
        append(row, wrapped(routes[i].name, "name"));
        api->copy[i] = button("Copy URL", "flat", G_CALLBACK(copy_value), app);
        append(row, api->copy[i]);
        append(card, row);
        api->urls[i] = wrapped("", "console");
        gtk_label_set_selectable(GTK_LABEL(api->urls[i]), TRUE);
        append(card, api->urls[i]);
        append(card, wrapped(routes[i].description, "muted"));
        append(page, card);
    }
    GtkWidget *guide = box(GTK_ORIENTATION_VERTICAL, 8, "card");
    append(guide, label("Using the server", "section"));
    append(guide, wrapped("Set your SDK base URL and use the session token as its API key. "
        "The server loads its own models. Send the following headers with native requests.", "muted"));
    GtkWidget *example = wrapped("Authorization: Bearer <session token>\nContent-Type: application/json", "console");
    gtk_label_set_selectable(GTK_LABEL(example), TRUE);
    append(guide, example);
    add_example(guide, "Load a model and chat",
        "Use an absolute path on the server. Replace 1 with the returned model ID, quoted for compatible clients.",
        "POST /api/v1/model/load\n{\"path\":\"/absolute/path/model.gguf\"}\n\n"
        "GET /api/v1/models\n\n"
        "POST /openai/v1/chat/completions\n{\"model\":\"1\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}");
    add_example(guide, "Runtime and models",
        "Check available compute providers before switching. Unloading a model frees its resources.",
        "GET /api/v1/runtime\nGET /api/v1/capabilities\n\n"
        "POST /api/v1/model/info\n{\"model_id\":1}\n\n"
        "POST /api/v1/model/compute\n{\"model_id\":1,\"compute\":\"cpu\"}\n\n"
        "POST /api/v1/tokenize\n{\"model_id\":1,\"text\":\"Hello\"}\n\n"
        "POST /api/v1/model/unload\n{\"model_id\":1}");
    add_example(guide, "Stream and cancel",
        "Choose a fresh random ID for each stream. Send the matching ID from a second request to stop it.",
        "POST /api/v1/generate\n{\"model_id\":1,\"prompt\":\"Hello\",\"stream\":true,\"generation_id\":\"run-1\"}\n\n"
        "POST /api/v1/generate/cancel\n{\"generation_id\":\"run-1\"}");
    add_example(guide, "Embeddings",
        "Load an embedding encoder separately from your chat model.",
        "POST /api/v1/embedding/load\n{\"path\":\"/absolute/path/encoder.gguf\"}\n\n"
        "GET /api/v1/embedding\n\n"
        "POST /api/v1/embeddings\n{\"model\":\"embedding\",\"input\":[\"search_query: mountain cats\"]}\n\n"
        "POST /api/v1/embedding/unload\n{}");
    append(guide, wrapped("For remote clients, the optional WebSocket gateway uses a separate key and TLS certificate.", "muted"));
    append(page, guide);
    update(api, "The server stops when you close Fyodor.");
    return scroll(page);
}

void api_cleanup(Workspace *app)
{
    Api *api = app->api_state;
    if (!api) return;
    ApiProcess *p = api->process;
    if (p) {
        /* The GTK loop has already stopped. Reap the process here even if
         * startup or a graceful stop was still in progress. */
        g_subprocess_force_exit(p->child);
        g_subprocess_wait(p->child, NULL, NULL);
        detach(p);
    }
    g_free(api);
    app->api_state = NULL;
}

gboolean api_test(Workspace *app)
{
    Api *api = app->api_state;
    if (!app->testing || !api || api->process || gtk_widget_get_sensitive(api->token) ||
        gtk_check_button_get_active(GTK_CHECK_BUTTON(api->share))) return FALSE;
    ApiProcess sample = {0};
    const char *cases[] = {"FYODOR_READY 127.0.0.1 4321 ", "FYODOR_READY 0.0.0.0 1234 ",
        "FYODOR_READY 127.0.0.1 65536 ", "FYODOR_READY 127.0.0.1 0 ", "UNKNOWN 127.0.0.1 1234 "};
    gboolean ok = TRUE;
    for (guint i = 0; i < G_N_ELEMENTS(cases); i++) {
        sample.used = (gsize)g_snprintf(sample.line, sizeof(sample.line), "%s%064d\r\n", cases[i], 0);
        if (ready(&sample) != (i == 0)) ok = FALSE;
    }
    sample.used = (gsize)g_snprintf(sample.line, sizeof(sample.line), "%s%063dX\n", cases[0], 0);
    ok = ok && !ready(&sample) && sample.port == 4321;
    wipe(sample.token, sizeof(sample.token));
    wipe(sample.line, sizeof(sample.line));
    return ok;
}
