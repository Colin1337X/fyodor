#include "resources.h"
#include "fyodor_generate.h"
#include <inttypes.h>
#include <string.h>

#define SOURCE_LIMIT 64
#define PAGE_SIZE 25

typedef struct {
    Workspace *app;
    fyodor_uuid principal, after_receipt;
    fyodor_context_entry entries[SOURCE_LIMIT];
    size_t count;
    char after[FYODOR_RESOURCE_URI_CAPACITY];
    GtkWidget *body, *status, *library, *next, *search, *query, *chosen, *chosen_panel, *summary, *clear;
    GtkWidget *grant, *budget, *tokens, *preview, *prompt, *result, *receipt_id;
    GtkWidget *history, *older, *receipt_text, *receipt_details;
    gboolean searching, running;
} Context;

static GtkWidget *action(Context *c, const char *title, const char *style, GCallback callback)
{
    GtkWidget *widget = button(title, style, NULL, NULL);
    g_signal_connect(widget, "clicked", callback, c);
    return widget;
}

static GtkWidget *one_line(const char *text)
{
    GtkWidget *title = label(text, "name");
    gtk_label_set_ellipsize(GTK_LABEL(title), PANGO_ELLIPSIZE_END);
    gtk_widget_set_hexpand(title, TRUE);
    return title;
}

static GtkWidget *text_panel(GtkWidget **out, int height, gboolean editable)
{
    *out = text_view(NULL);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(*out), editable);
    GtkWidget *panel = resource_scroll(*out, height);
    gtk_widget_add_css_class(panel, "prompt");
    return panel;
}

static void invalidate_preview(GtkWidget *source, Context *c)
{
    (void)source;
    set_contents(c->preview, "");
}

static void refresh_selected(Context *c);

static void remove_entry(GtkWidget *source, Context *c)
{
    size_t i = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(source), "index"));
    if (source == c->clear) c->count = 0;
    else if (i < c->count) {
        --c->count;
        memmove(c->entries+i, c->entries+i+1, (c->count-i) * sizeof(*c->entries));
    }
    refresh_selected(c);
}

static void set_layer(GtkDropDown *widget, GParamSpec *spec, Context *c)
{
    (void)spec;
    size_t i = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(widget), "index"));
    guint layer = gtk_drop_down_get_selected(widget);
    if (i >= c->count || layer >= FYODOR_CONTEXT_LAYER_COUNT) return;
    c->entries[i].layer = (fyodor_context_layer)layer;
    invalidate_preview(NULL, c);
}

static void refresh_selected(Context *c)
{
    invalidate_preview(NULL, c);
    resource_clear(c->chosen);
    gtk_widget_set_visible(c->chosen_panel, c->count > 0);
    char *summary = g_strdup_printf("%zu / 64 selected", c->count);
    resource_message(c->summary, summary);
    g_free(summary);
    const char *layers[] = {"Explicit", "Workspace", "Session", "Retrieved", "Global", NULL};
    for (guint i = 0; i < c->count; ++i) {
        const fyodor_resource_ref *ref = &c->entries[i].ref;
        char uri[FYODOR_RESOURCE_URI_CAPACITY];
        fyodor_resource_format(ref, uri, sizeof(uri));
        fyodor_resource_record record = {0};
        fyodor_store_get(c->app->store, c->app->scope, ref, 0, &record);
        GtkWidget *entry = box(GTK_ORIENTATION_VERTICAL, 5, NULL);
        GtkWidget *title = one_line(record.title && *record.title ? record.title : uri);
        gtk_widget_set_tooltip_text(title, uri);
        append(entry, title);
        fyodor_resource_record_free(&record);
        GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
        GtkWidget *menu = gtk_drop_down_new_from_strings(layers);
        gtk_drop_down_set_selected(GTK_DROP_DOWN(menu), (guint)c->entries[i].layer);
        g_object_set_data(G_OBJECT(menu), "index", GUINT_TO_POINTER(i));
        g_signal_connect(menu, "notify::selected", G_CALLBACK(set_layer), c);
        append(row, menu);
        GtkWidget *remove = action(c, "Remove", "flat", G_CALLBACK(remove_entry));
        g_object_set_data(G_OBJECT(remove), "index", GUINT_TO_POINTER(i));
        append(row, remove);
        append(entry, row);
        append(c->chosen, entry);
    }
    resource_fit_list(c->chosen);
}

static void add_entry(Context *c, const fyodor_resource_ref *ref, fyodor_context_layer layer)
{
    if (c->running) return;
    for (size_t i = 0; i < c->count; ++i) {
        if (fyodor_resource_equal(ref, &c->entries[i].ref)) {
            resource_message(c->status, "This source is already selected.");
            return;
        }
    }
    if (c->count >= SOURCE_LIMIT) {
        resource_message(c->status, "Remove a source before adding another.");
        return;
    }
    c->entries[c->count++] = (fyodor_context_entry){*ref, layer};
    refresh_selected(c);
    resource_message(c->status, "Source added. Existing permissions are unchanged.");
}

void context_add(Workspace *app, const fyodor_resource_ref *ref)
{
    Context *c = app->context_state;
    if (!c || !c->body || c->running) {
        notice(app, "Wait for Context generation to finish.");
        return;
    }
    go_to(app, PAGE_CONTEXT);
    add_entry(c, ref, FYODOR_CONTEXT_EXPLICIT);
}

static void select_row(GtkWidget *source, Context *c)
{
    const fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(source), "ref");
    add_entry(c, ref, c->searching ? FYODOR_CONTEXT_RETRIEVED : FYODOR_CONTEXT_EXPLICIT);
}

static void list_sources(Context *c, gboolean next)
{
    Workspace *app = c->app;
    const char *query = gtk_editable_get_text(GTK_EDITABLE(c->query));
    fyodor_resource_summary *items = NULL;
    size_t count = 0;
    resource_clear(c->library);
    gtk_widget_set_sensitive(c->next, FALSE);
    fyodor_store_result rc = c->searching ?
        fyodor_context_search(app->store, &c->principal, app->scope, query, 100, &items, &count) :
        fyodor_store_list(app->store, app->scope, next && *c->after ? c->after : NULL, PAGE_SIZE, &items, &count);
    if (rc != FYODOR_STORE_OK) {
        resource_message(c->status, c->searching && rc == FYODOR_STORE_INVALID ?
            "Use a search term between 1 and 128 UTF-8 bytes." : resource_error(rc));
        return;
    }
    if (!count) append(c->library, resource_label(c->searching ? "No permitted matches." :
        next ? "End of library." : "Save an item in Resources to use it here.", "muted"));
    for (size_t i = 0; i < count; ++i) {
        unsigned mask = 0;
        const fyodor_resource_ref *ref = &items[i].ref;
        rc = fyodor_context_permissions_get(app->store, &c->principal, app->scope, ref, &mask);
        const char *permission = rc != FYODOR_STORE_OK ? "Unknown" :
            !(mask & FYODOR_PERMISSION_READ) ? "No read access" :
            mask & FYODOR_PERMISSION_SEARCH ? "Read + search" : "Read";
        GtkWidget *row = action(c, "", "flat", G_CALLBACK(select_row));
        GtkWidget *info = box(GTK_ORIENTATION_VERTICAL, 3, NULL);
        append(info, one_line(*items[i].title ? items[i].title : "Untitled"));
        char *summary = g_strdup_printf("%s  ·  %s", resource_kind_title(ref->kind), permission);
        append(info, resource_label(summary, "muted"));
        g_free(summary);
        gtk_button_set_child(GTK_BUTTON(row), info);
        char uri[FYODOR_RESOURCE_URI_CAPACITY];
        fyodor_resource_format(ref, uri, sizeof(uri));
        gtk_widget_set_tooltip_text(row, uri);
        fyodor_resource_ref *copy = g_new(fyodor_resource_ref, 1);
        *copy = *ref;
        g_object_set_data_full(G_OBJECT(row), "ref", copy, g_free);
        append(c->library, row);
    }
    if (!c->searching && count == PAGE_SIZE) {
        fyodor_resource_format(&items[count-1].ref, c->after, sizeof(c->after));
        gtk_widget_set_sensitive(c->next, TRUE);
    }
    fyodor_resource_summaries_free(items, count);
    resource_fit_list(c->library);
}

static void browse(GtkWidget *source, Context *c)
{
    c->searching = source == c->search || source == c->query;
    resource_message(c->status, "");
    list_sources(c, source == c->next);
}

static void open_receipt(Context *c, const fyodor_uuid *id)
{
    fyodor_receipt receipt = {0};
    fyodor_store_result rc = fyodor_receipt_read(c->app->store, &c->principal, c->app->scope, id, &receipt);
    set_contents(c->result, "");
    set_contents(c->receipt_text, "");
    if (rc != FYODOR_STORE_OK) {
        resource_message(c->status, resource_error(rc));
        return;
    }
    char uuid[FYODOR_UUID_TEXT_CAPACITY];
    fyodor_uuid_format(id, uuid, sizeof(uuid));
    gtk_editable_set_text(GTK_EDITABLE(c->receipt_id), uuid);
    set_contents(c->result, receipt.output);
    char *details = g_strdup_printf("Executed prompt\n%s\n\nSources\n%s\n\nSettings\n%s",
        receipt.prompt, receipt.sources, receipt.metadata);
    set_contents(c->receipt_text, details);
    g_free(details);
    fyodor_receipt_free(&receipt);
}

static void read_receipt(GtkWidget *source, Context *c)
{
    fyodor_uuid *id = g_object_get_data(G_OBJECT(source), "receipt");
    fyodor_uuid parsed;
    const char *text = gtk_editable_get_text(GTK_EDITABLE(c->receipt_id));
    if (!id && fyodor_uuid_parse(text, strlen(text), &parsed) != FYODOR_RESOURCE_OK) {
        resource_message(c->status, "Enter a valid receipt UUID.");
        return;
    }
    resource_message(c->status, "");
    open_receipt(c, id ? id : &parsed);
    gtk_expander_set_expanded(GTK_EXPANDER(c->receipt_details), TRUE);
}

static void history(GtkWidget *source, Context *c)
{
    resource_clear(c->history);
    fyodor_receipt_summary *items = NULL;
    size_t count = 0;
    fyodor_store_result rc = fyodor_receipt_list(c->app->store, &c->principal, c->app->scope,
        source == c->older ? &c->after_receipt : NULL, 12, &items, &count);
    gtk_widget_set_sensitive(c->older, count == 12);
    if (rc != FYODOR_STORE_OK) {
        resource_message(c->status, resource_error(rc));
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        char uuid[FYODOR_UUID_TEXT_CAPACITY];
        fyodor_uuid_format(&items[i].id, uuid, sizeof(uuid));
        GDateTime *time = g_date_time_new_from_unix_local(items[i].created_ms / 1000);
        char *when = time ? g_date_time_format(time, "%Y-%m-%d  %H:%M") : g_strdup("Receipt");
        char *caption = g_strdup_printf("%s  ·  %.8s", when, uuid);
        GtkWidget *row = action(c, caption, "flat", G_CALLBACK(read_receipt));
        gtk_widget_set_tooltip_text(row, uuid);
        fyodor_uuid *copy = g_new(fyodor_uuid, 1);
        *copy = items[i].id;
        g_object_set_data_full(G_OBJECT(row), "receipt", copy, g_free);
        append(c->history, row);
        g_free(caption);
        g_free(when);
        if (time) g_date_time_unref(time);
    }
    if (count) c->after_receipt = items[count-1].id;
    else append(c->history, resource_label("No accessible receipts on this page.", "muted"));
    fyodor_receipt_summaries_free(items);
    resource_fit_list(c->history);
}

static void permissions(GtkWidget *source, Context *c)
{
    (void)source;
    if (!c->count) {
        resource_message(c->status, "Select at least one source first.");
        return;
    }
    const unsigned masks[] = {FYODOR_PERMISSION_READ, FYODOR_PERMISSION_READ | FYODOR_PERMISSION_SEARCH, 0};
    unsigned mask = masks[gtk_drop_down_get_selected(GTK_DROP_DOWN(c->grant))];
    size_t changed = 0;
    fyodor_store_result rc = FYODOR_STORE_OK;
    for (; changed < c->count; ++changed) {
        rc = fyodor_context_permissions_set(c->app->store, &c->principal, c->app->scope,
            &c->entries[changed].ref, mask);
        if (rc != FYODOR_STORE_OK) break;
    }
    set_contents(c->result, "");
    set_contents(c->receipt_text, "");
    invalidate_preview(NULL, c);
    list_sources(c, FALSE);
    history(NULL, c);
    char *message = g_strdup_printf("Changed %zu of %zu grants. %s", changed, c->count,
        rc == FYODOR_STORE_OK ? "" : resource_error(rc));
    resource_message(c->status, message);
    g_free(message);
}

static size_t budget(Context *c)
{
    return (size_t)gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(c->budget));
}

static void preview(GtkWidget *source, Context *c)
{
    (void)source;
    fyodor_context_bundle bundle = {0};
    invalidate_preview(NULL, c);
    fyodor_store_result rc = fyodor_context_assemble_layers(c->app->store, &c->principal, c->app->scope,
        c->entries, c->count, budget(c), &bundle);
    if (rc != FYODOR_STORE_OK) {
        resource_message(c->status, resource_error(rc));
        return;
    }
    GString *text = g_string_new(bundle.text);
    g_string_append_printf(text, "\n\n%zu bytes  ·  %zu sources", bundle.length, bundle.source_count);
    for (size_t i = 0; i < bundle.source_count; ++i) {
        const fyodor_context_source *item = &bundle.sources[i];
        char uri[FYODOR_RESOURCE_URI_CAPACITY];
        fyodor_resource_format(&item->ref, uri, sizeof(uri));
        g_string_append_printf(text, "\n%s  ·  revision %" PRIu64 "  ·  %zu of %zu bytes\n%s",
            fyodor_context_layer_name(item->layer), item->revision, item->length, item->original_length, uri);
    }
    set_contents(c->preview, text->str);
    g_string_free(text, TRUE);
    fyodor_context_bundle_free(&bundle);
    resource_message(c->status, "Preview assembled. Generation rechecks permissions and reserves output tokens.");
}

/* Generation owns its own store handle. The same request path as the desktop
 * runtime checks permissions again, fits the token budget and commits a receipt. */
typedef struct {
    Workspace *app;
    fyodor_uuid principal, receipt;
    fyodor_context_entry entries[SOURCE_LIMIT];
    size_t count, bytes, prompt_tokens, output_tokens;
    nya_generation_request request;
    nya_generation_stream stream;
    char *stops[NYA_GENERATION_MAX_STOPS], *prompt;
    char error[512];
} ContextJob;

static void run_context(GTask *task, gpointer source, gpointer data, GCancellable *cancel)
{
    (void)source;
    ContextJob *job = data;
    Workspace *app = job->app;
    if (g_task_return_error_if_cancelled(task)) return;
    const nya_model *loaded = generation_model(app, job->error, sizeof(job->error));
    if (!loaded) {
        g_task_return_boolean(task, FALSE);
        return;
    }
    if (g_cancellable_is_cancelled(cancel)) {
        g_task_return_boolean(task, FALSE);
        return;
    }
    fyodor_store *store = NULL;
    fyodor_store_result status = fyodor_store_open(app->path, &store);
    if (status == FYODOR_STORE_OK) {
        fyodor_context_generation result = {0};
        nya_model *model = &app->models.models[loaded - app->models.models];
        status = fyodor_generate_with_layers(store, model, &job->principal, app->scope,
            job->entries, job->count, job->bytes, &job->request, &result, job->error, sizeof(job->error));
        if (status == FYODOR_STORE_OK) {
            job->receipt = result.receipt_id;
            job->prompt_tokens = result.generation.prompt_tokens;
            job->output_tokens = result.generation.generated_tokens;
            job->bytes = result.context.length;
            fyodor_context_generation_free(&result);
        }
        fyodor_store_close(store);
    }
    if (status != FYODOR_STORE_OK && !*job->error)
        g_strlcpy(job->error, resource_error(status), sizeof(job->error));
    g_task_return_boolean(task, status == FYODOR_STORE_OK);
}

static void context_done(GObject *source, GAsyncResult *result, gpointer data)
{
    (void)source;
    Context *c = data;
    Workspace *app = c->app;
    ContextJob *job = g_task_get_task_data(G_TASK(result));
    gboolean ok = g_task_propagate_boolean(G_TASK(result), NULL);
    gboolean stopped = g_cancellable_is_cancelled(app->run);
    g_clear_object(&app->run);
    c->running = FALSE;
    gtk_widget_set_sensitive(c->body, TRUE);
    if (ok) {
        char *stats = g_strdup_printf("Receipt saved  ·  %zu context bytes  ·  %zu input and %zu output tokens",
            job->bytes, job->prompt_tokens, job->output_tokens);
        resource_message(c->status, stats);
        log_activity(app, stats);
        g_free(stats);
        open_receipt(c, &job->receipt);
        history(NULL, c);
    } else {
        resource_message(c->status, stopped ? "Generation stopped." : job->error);
        log_activity(app, gtk_label_get_text(GTK_LABEL(c->status)));
    }
    runtime_changed(app);
}

static void free_job(gpointer data)
{
    ContextJob *job = data;
    for (gsize i = 0; i < G_N_ELEMENTS(job->stops); ++i) g_free(job->stops[i]);
    g_free(job->prompt);
    g_free(job);
}

static void generate(GtkWidget *source, Context *c)
{
    (void)source;
    Workspace *app = c->app;
    if (app->run || app->loading) {
        resource_message(c->status, "Wait for the current request to finish.");
        return;
    }
    if (!app->model_path) {
        resource_message(c->status, "Select a text model in Models first.");
        return;
    }
    ContextJob *job = g_new0(ContextJob, 1);
    job->app = app;
    job->prompt = contents(c->prompt);
    if (!*job->prompt || strlen(job->prompt) > FYODOR_STORE_CONTENT_LIMIT) {
        resource_message(c->status, "Enter a prompt of up to 1 MiB.");
        free_job(job);
        return;
    }
    if (!context_request(app, &job->request, &job->stream, job->stops)) {
        free_job(job);
        return;
    }
    job->request.prompt = job->prompt;
    job->request.max_tokens = (size_t)gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(c->tokens));
    job->request.max_output_bytes = FYODOR_STORE_CONTENT_LIMIT;
    job->principal = c->principal;
    job->count = c->count;
    job->bytes = budget(c);
    memcpy(job->entries, c->entries, c->count * sizeof(*c->entries));
    set_contents(c->result, "");
    set_contents(c->receipt_text, "");
    gtk_editable_set_text(GTK_EDITABLE(c->receipt_id), "");
    app->run = g_cancellable_new();
    c->running = TRUE;
    gtk_widget_set_sensitive(c->body, FALSE);
    resource_message(c->status, "Generating with permission checks…");
    runtime_changed(app);
    GTask *task = g_task_new(NULL, app->run, context_done, c);
    g_task_set_check_cancellable(task, FALSE);
    g_task_set_task_data(task, job, free_job);
    g_task_run_in_thread(task, run_context);
    g_object_unref(task);
}

static void mapped(GtkWidget *source, Context *c)
{
    (void)source;
    if (c->running) return;
    list_sources(c, FALSE);
    refresh_selected(c);
    history(NULL, c);
}

static GtkWidget *sources_panel(Context *c)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 9, "card");
    gtk_widget_set_valign(panel, GTK_ALIGN_START);
    append(panel, resource_label("Saved sources", "section"));
    append(panel, resource_label("Browse to manage access. Search only returns sources with read and search grants.", "muted"));
    append(panel, c->query = gtk_entry_new());
    gtk_entry_set_placeholder_text(GTK_ENTRY(c->query), "Search permitted sources");
    gtk_widget_add_css_class(c->query, "search");
    g_signal_connect(c->query, "activate", G_CALLBACK(browse), c);
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 5, NULL);
    append(bar, c->search = action(c, "Search", NULL, G_CALLBACK(browse)));
    append(bar, action(c, "Browse", NULL, G_CALLBACK(browse)));
    append(bar, c->next = action(c, "Next", "flat", G_CALLBACK(browse)));
    append(panel, bar);
    c->library = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    append(panel, resource_scroll(c->library, 180));
    GtkWidget *selected = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(selected, c->summary = resource_label("0 / 64 selected", "type"));
    append(selected, c->clear = action(c, "Clear", "flat", G_CALLBACK(remove_entry)));
    append(panel, selected);
    c->chosen = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    append(panel, c->chosen_panel = resource_scroll(c->chosen, 148));
    gtk_widget_set_visible(c->chosen_panel, FALSE);
    append(panel, resource_label("Replace all permissions on the selected sources for this local identity.", "muted"));
    const char *choices[] = {"Read only", "Read + search", "Revoke all", NULL};
    GtkWidget *permissions_bar = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(permissions_bar, c->grant = gtk_drop_down_new_from_strings(choices));
    append(permissions_bar, action(c, "Apply", NULL, G_CALLBACK(permissions)));
    append(panel, permissions_bar);
    return panel;
}

static GtkWidget *generation_panel(Context *c)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 9, "card");
    gtk_widget_set_valign(panel, GTK_ALIGN_START);
    append(panel, resource_label("Context preview", "section"));
    append(panel, resource_label("Layers run from Explicit to Global. Retrieved sources also require search access.", "muted"));
    GtkWidget *limit = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(limit, resource_label("Byte budget", "name"));
    append(limit, c->budget = gtk_spin_button_new_with_range(0, FYODOR_STORE_CONTENT_LIMIT, 1));
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(c->budget), 4096);
    append(panel, limit);
    append(panel, action(c, "Preview sources", NULL, G_CALLBACK(preview)));
    append(panel, text_panel(&c->preview, 125, FALSE));
    g_signal_connect(c->budget, "value-changed", G_CALLBACK(invalidate_preview), c);
    append(panel, resource_label("Prompt", "name"));
    append(panel, text_panel(&c->prompt, 108, TRUE));
    GtkWidget *length = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(length, resource_label("Output tokens", "name"));
    append(length, c->tokens = gtk_spin_button_new_with_range(1, 1048576, 1));
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(c->tokens), 32);
    append(panel, length);
    append(panel, action(c, "Generate and save receipt", "primary", G_CALLBACK(generate)));
    append(panel, resource_label("Output", "name"));
    append(panel, text_panel(&c->result, 125, FALSE));
    return panel;
}

static GtkWidget *receipts_panel(Context *c)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    append(panel, resource_label("Executed requests", "section"));
    append(panel, resource_label("Receipts include prompts and outputs. Opening one checks read access to every source.", "muted"));
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(bar, action(c, "Refresh", NULL, G_CALLBACK(history)));
    append(bar, c->older = action(c, "Next", NULL, G_CALLBACK(history)));
    append(panel, bar);
    c->history = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    append(panel, resource_scroll(c->history, 125));
    append(panel, c->receipt_id = gtk_entry_new());
    gtk_entry_set_placeholder_text(GTK_ENTRY(c->receipt_id), "Receipt UUID");
    gtk_widget_add_css_class(c->receipt_id, "search");
    g_signal_connect(c->receipt_id, "activate", G_CALLBACK(read_receipt), c);
    append(panel, action(c, "Open receipt", NULL, G_CALLBACK(read_receipt)));
    c->receipt_details = gtk_expander_new("Prompt, attribution and settings");
    gtk_expander_set_child(GTK_EXPANDER(c->receipt_details), text_panel(&c->receipt_text, 205, FALSE));
    append(panel, c->receipt_details);
    return panel;
}

GtkWidget *build_context(Workspace *app)
{
    Context *c = g_new0(Context, 1);
    c->app = app;
    app->context_state = c;
    char *saved = g_key_file_get_string(app->prefs, "Context", "Identity", NULL);
    gboolean valid = saved && fyodor_uuid_parse(saved, strlen(saved), &c->principal) == FYODOR_RESOURCE_OK;
    g_free(saved);
    if (!valid && fyodor_uuid_generate(&c->principal) != FYODOR_RESOURCE_OK)
        return resource_label("Could not initialize the local context identity.", "empty");
    char uuid[FYODOR_UUID_TEXT_CAPACITY];
    fyodor_uuid_format(&c->principal, uuid, sizeof(uuid));
    g_key_file_set_string(app->prefs, "Context", "Identity", uuid);
    c->body = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    append(c->body, resource_label("Model context", "heading"));
    char *identity = g_strdup_printf("Local identity   %s", uuid);
    GtkWidget *who = resource_label(identity, "muted");
    gtk_label_set_selectable(GTK_LABEL(who), TRUE);
    append(c->body, who);
    g_free(identity);
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 16, NULL);
    append(columns, sources_panel(c));
    append(columns, generation_panel(c));
    append(c->body, columns);
    append(c->body, receipts_panel(c));
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    append(page, c->status = resource_label("", "bar"));
    resource_message(c->status, "");
    append(page, resource_page(c->body, columns));
    g_signal_connect(page, "map", G_CALLBACK(mapped), c);
    return page;
}

void context_cleanup(Workspace *app)
{
    g_clear_pointer(&app->context_state, g_free);
}

gboolean context_test(Workspace *app, const fyodor_resource_ref *ref)
{
    Context *c = app->context_state;
    if (!app->testing || !c || !c->body) return FALSE;
    add_entry(c, ref, FYODOR_CONTEXT_RETRIEVED);
    permissions(NULL, c);
    preview(NULL, c);
    char *text = contents(c->preview);
    gboolean ok = !*text;
    g_free(text);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(c->grant), 1);
    permissions(NULL, c);
    gtk_editable_set_text(GTK_EDITABLE(c->query), "Snow");
    browse(c->search, c);
    GtkWidget *row = gtk_widget_get_first_child(c->library);
    ok = ok && row && GTK_IS_BUTTON(row);
    preview(NULL, c);
    text = contents(c->preview);
    ok = ok && strstr(text, "Snow and rain");
    g_free(text);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(c->grant), 2);
    permissions(NULL, c);
    preview(NULL, c);
    text = contents(c->preview);
    ok = ok && !*text;
    g_free(text);
    remove_entry(c->clear, c);
    return ok;
}
