#ifndef FYODOR_GUI_WRITING_H
#define FYODOR_GUI_WRITING_H

/* Private Writing controls for library.c. Keep one immutable snapshot alive
 * from the local model request through review, export and explicit adoption. */
typedef struct {
    Workspace *app;
    fyodor_uuid principal, receipt;
    fyodor_resource_ref target, lore[32];
    uint64_t revision;
    size_t lore_count, prompt_tokens, output_tokens, context_bytes, budget;
    fyodor_writing_mode mode;
    char *title, *base, *output, *instructions;
    char error[512], after[FYODOR_RESOURCE_URI_CAPACITY];
    nya_generation_request request;
    nya_generation_stream stream;
    char *stops[NYA_GENERATION_MAX_STOPS];
    GtkWidget *dialog, *settings, *review, *status, *action, *discard, *display;
    GtkWidget *mode_choice, *tokens, *bytes, *prompt, *guidance[4], *grant, *lore_grant;
    GtkWidget *lore_rows, *more, *links, *save_links;
    gboolean running, changed_links;
} Writing;

static const char *writing_modes[] = {"generate", "rewrite", "continue"};
static const char *guidance_titles[] = {"Core hook", "Style guide", "World rules", "Characters and arcs"};

static void writing_free(gpointer data)
{
    Writing *w = data;
    for (guint i = 0; i < G_N_ELEMENTS(w->stops); ++i) g_free(w->stops[i]);
    g_free(w->title);
    g_free(w->base);
    g_free(w->output);
    g_free(w->instructions);
    g_free(w);
}

static GtkWidget *writing_label(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(widget), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(widget), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_width_chars(GTK_LABEL(widget), 1);
    gtk_widget_set_hexpand(widget, TRUE);
    return widget;
}

static GtkWidget *writing_button(Writing *w, const char *caption, GCallback action)
{
    GtkWidget *item = button(caption, NULL, NULL, NULL);
    g_signal_connect(item, "clicked", action, w);
    return item;
}

static GtkWidget *writing_text(GtkWidget *area, const char *text, int height, gboolean editable)
{
    GtkWidget *view = text_view("output");
    gtk_text_view_set_editable(GTK_TEXT_VIEW(view), editable);
    gtk_text_view_set_cursor_visible(GTK_TEXT_VIEW(view), editable);
    set_contents(view, text);
    GtkWidget *panel = scroll(view);
    gtk_widget_add_css_class(panel, "prompt");
    gtk_widget_set_vexpand(panel, FALSE);
    gtk_scrolled_window_set_min_content_height(GTK_SCROLLED_WINDOW(panel), height);
    append(area, panel);
    return view;
}

static void writing_status(Writing *w, const char *message)
{
    gtk_label_set_text(GTK_LABEL(w->status), message);
}

static gboolean writing_unchanged(Writing *w)
{
    Workspace *app = w->app;
    if (app->dirty || app->current.revision != w->revision || !fyodor_resource_equal(&w->target, &app->current.ref) ||
        strcmp(w->title, gtk_editable_get_text(GTK_EDITABLE(app->title)))) return FALSE;
    char *body = contents(app->body);
    fyodor_resource_record saved = {0};
    gboolean same = !strcmp(body, w->base) &&
        fyodor_store_get(app->store, app->scope, &w->target, 0, &saved) == FYODOR_STORE_OK &&
        saved.revision == w->revision && !strcmp(saved.title, w->title) && !strcmp(saved.content, body);
    fyodor_resource_record_free(&saved);
    g_free(body);
    return same;
}

/* Re-read with the current permissions. Compare immutable output, counters,
 * mode and first explicit source before showing or applying the proposal. */
static gboolean writing_verify(Writing *w, fyodor_receipt *receipt)
{
    Workspace *app = w->app;
    char uri[FYODOR_RESOURCE_URI_CAPACITY];
    if (!w->output || fyodor_resource_format(&w->target, uri, sizeof(uri)) != FYODOR_RESOURCE_OK ||
        fyodor_receipt_read(app->store, &w->principal, app->scope, &w->receipt, receipt) != FYODOR_STORE_OK)
        return FALSE;
    sqlite3 *db = NULL;
    sqlite3_stmt *stmt = NULL;
    gboolean valid = !strcmp(w->output, receipt->output) && sqlite3_open(":memory:", &db) == SQLITE_OK &&
        !sqlite3_prepare_v2(db, "SELECT 1 WHERE json_extract(?1,'$[0].uri')=?2 AND "
            "json_extract(?1,'$[0].layer')='explicit' AND json_extract(?1,'$[0].revision')=?3 "
            "AND json_extract(?4,'$.writing_mode')=?5 AND json_extract(?4,'$.context_bytes')=?6 "
            "AND json_extract(?4,'$.prompt_tokens')=?7 AND json_extract(?4,'$.generated_tokens')=?8",
            -1, &stmt, NULL) &&
        !sqlite3_bind_text(stmt, 1, receipt->sources, -1, SQLITE_STATIC) &&
        !sqlite3_bind_text(stmt, 2, uri, -1, SQLITE_STATIC) && !sqlite3_bind_int64(stmt, 3, (sqlite3_int64)w->revision) &&
        !sqlite3_bind_text(stmt, 4, receipt->metadata, -1, SQLITE_STATIC) &&
        !sqlite3_bind_text(stmt, 5, writing_modes[w->mode], -1, SQLITE_STATIC) &&
        !sqlite3_bind_int64(stmt, 6, (sqlite3_int64)w->context_bytes) &&
        !sqlite3_bind_int64(stmt, 7, (sqlite3_int64)w->prompt_tokens) &&
        !sqlite3_bind_int64(stmt, 8, (sqlite3_int64)w->output_tokens) && sqlite3_step(stmt) == SQLITE_ROW;
    sqlite3_finalize(stmt);
    if (db) sqlite3_close(db);
    return valid;
}

static char *writing_proposal(Writing *w)
{
    return w->mode == FYODOR_WRITING_CONTINUE ? g_strconcat(w->base, w->output, NULL) : g_strdup(w->output);
}

static gboolean writing_accept(Writing *w)
{
    if (!writing_unchanged(w)) {
        writing_status(w, "The draft or saved revision changed. Reopen the item and generate again.");
        return FALSE;
    }
    fyodor_receipt receipt = {0};
    gboolean ok = writing_verify(w, &receipt);
    fyodor_receipt_free(&receipt);
    if (!ok) { writing_status(w, "The saved receipt could not be verified. Check access to all source items."); return FALSE; }
    char *proposed = writing_proposal(w);
    if (!*w->output || strlen(proposed) > FYODOR_STORE_CONTENT_LIMIT) {
        writing_status(w, "The result is empty or would exceed 1 MiB.");
        g_free(proposed);
        return FALSE;
    }
    populate(w->app, w->title, proposed, TRUE);
    g_free(proposed);
    Library *state = library(w->app);
    state->accepted = TRUE;
    state->principal = w->principal;
    state->receipt = w->receipt;
    state->accepted_ref = w->target;
    state->accepted_revision = w->revision;
    notice(w->app, "Preview copied to the editor. Save to keep a revision with its receipt.");
    return TRUE;
}

static gboolean writing_access(Writing *w, const fyodor_resource_ref *ref, gboolean allow)
{
    Workspace *app = w->app;
    unsigned mask = 0;
    if (fyodor_context_permissions_get(app->store, &w->principal, app->scope, ref, &mask) != FYODOR_STORE_OK)
        return FALSE;
    if (mask & FYODOR_PERMISSION_READ) return TRUE;
    return allow && fyodor_context_permissions_set(app->store, &w->principal, app->scope, ref,
                                                     mask | FYODOR_PERMISSION_READ) == FYODOR_STORE_OK;
}

static gboolean writing_load_links(Writing *w)
{
    sqlite3 *db = NULL;
    sqlite3_stmt *stmt = NULL;
    const char *metadata = w->app->current.metadata;
    int rc = SQLITE_ERROR;
    if (sqlite3_open(":memory:", &db) == SQLITE_OK &&
        !sqlite3_prepare_v2(db, "SELECT value FROM json_each(?1,'$.writing_lore') ORDER BY key", -1, &stmt, NULL) &&
        !sqlite3_bind_text(stmt, 1, metadata ? metadata : "{}", -1, SQLITE_STATIC)) {
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            const char *uri = (const char *)sqlite3_column_text(stmt, 0);
            if (!uri || w->lore_count == G_N_ELEMENTS(w->lore) ||
                fyodor_resource_parse(uri, strlen(uri), &w->lore[w->lore_count]) != FYODOR_RESOURCE_OK ||
                w->lore[w->lore_count].kind != FYODOR_RESOURCE_WORLD_LORE) break;
            ++w->lore_count;
        }
    }
    sqlite3_finalize(stmt);
    if (db) sqlite3_close(db);
    return rc == SQLITE_DONE;
}

static size_t link_index(Writing *w, const fyodor_resource_ref *ref)
{
    for (size_t i = 0; i < w->lore_count; ++i)
        if (fyodor_resource_equal(&w->lore[i], ref)) return i;
    return w->lore_count;
}

static void writing_links(Writing *w)
{
    char *summary = g_strdup_printf("Lore references  ·  %zu of 32", w->lore_count);
    gtk_expander_set_label(GTK_EXPANDER(w->links), summary);
    g_free(summary);
    gtk_widget_set_sensitive(w->save_links, w->changed_links);
    gtk_widget_set_sensitive(w->action, !w->changed_links);
}

static void writing_toggle_link(GtkCheckButton *toggle, Writing *w)
{
    fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(toggle), "ref");
    size_t i = link_index(w, ref);
    if (gtk_check_button_get_active(toggle)) {
        if (i < w->lore_count) return;
        if (w->lore_count >= G_N_ELEMENTS(w->lore)) {
            gtk_check_button_set_active(toggle, FALSE);
            writing_status(w, "Remove a link before adding another.");
            return;
        }
        w->lore[w->lore_count++] = *ref;
    } else {
        if (i == w->lore_count) return;
        --w->lore_count;
        memmove(w->lore + i, w->lore + i + 1, (w->lore_count - i) * sizeof(*ref));
    }
    w->changed_links = TRUE;
    writing_links(w);
    writing_status(w, "Save the selected links before generating. This creates a revision.");
}

static void writing_list_lore(GtkWidget *source, Writing *w)
{
    (void)source;
    fyodor_resource_summary *items = NULL;
    size_t count = 0;
    if (fyodor_store_list_lore(w->app->store, w->app->scope, *w->after ? w->after : NULL,
                                20, &items, &count) != FYODOR_STORE_OK) {
        writing_status(w, "Could not list local lore.");
        return;
    }
    if (!count && !*w->after) append(w->lore_rows, writing_label("Create world lore in Explore to link it here.", "muted"));
    for (size_t i = 0; i < count; ++i) {
        const char *name = *items[i].title ? items[i].title : "Untitled";
        char *short_name = g_utf8_substring(name, 0, MIN(26, g_utf8_strlen(name, -1)));
        GtkWidget *check = gtk_check_button_new_with_label(short_name);
        gtk_widget_set_tooltip_text(check, name);
        g_free(short_name);
        gtk_check_button_set_active(GTK_CHECK_BUTTON(check), link_index(w, &items[i].ref) < w->lore_count);
        g_object_set_data_full(G_OBJECT(check), "ref", g_memdup2(&items[i].ref, sizeof(items[i].ref)), g_free);
        g_signal_connect(check, "toggled", G_CALLBACK(writing_toggle_link), w);
        append(w->lore_rows, check);
    }
    if (count == 20) fyodor_resource_format(&items[count - 1].ref, w->after, sizeof(w->after));
    gtk_widget_set_visible(w->more, count == 20);
    fyodor_resource_summaries_free(items, count);
}

static void writing_save_links(GtkWidget *source, Writing *w)
{
    (void)source;
    Workspace *app = w->app;
    uint64_t revision = 0;
    if (!writing_unchanged(w) || fyodor_store_set_lore(app->store, app->scope, &w->target, w->revision,
            w->lore, w->lore_count, &revision) != FYODOR_STORE_OK) {
        writing_status(w, "The draft, revision or a linked source changed. Reopen the document.");
        return;
    }
    w->revision = revision;
    if (open_item(app, &w->target) != FYODOR_STORE_OK) {
        writing_status(w, "Links saved. Reopen the item before generating.");
        return;
    }
    refresh(app);
    w->changed_links = FALSE;
    writing_links(w);
    writing_status(w, "Links saved. Only readable sources are included.");
}

static void writing_exported(GtkNativeDialog *dialog, int response, Writing *w)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        GFile *file = gtk_file_chooser_get_file(GTK_FILE_CHOOSER(dialog));
        GFile *store = g_file_new_for_path(w->app->path);
        char *name = file ? g_file_get_basename(file) : NULL;
        gboolean ok = file && g_file_is_native(file) && !g_file_equal(file, store) && text_name(name) &&
            g_file_replace_contents(file, w->output, strlen(w->output), NULL, FALSE, G_FILE_CREATE_PRIVATE, NULL, NULL, NULL);
        writing_status(w, ok ? "Generated text exported." : "Choose a writable local .txt or .md file.");
        g_free(name);
        g_clear_object(&file);
        g_object_unref(store);
    }
    g_object_unref(dialog);
}

static void writing_export(GtkWidget *source, Writing *w)
{
    (void)source;
    GtkFileChooserNative *chooser = gtk_file_chooser_native_new("Export generated text", GTK_WINDOW(w->dialog),
        GTK_FILE_CHOOSER_ACTION_SAVE, "Export", "Cancel");
    char *name = file_name(w->title, "-preview.txt");
    gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(chooser), name);
    g_free(name);
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(chooser), TRUE);
    g_signal_connect(chooser, "response", G_CALLBACK(writing_exported), w);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(chooser));
}

static void writing_worker(GTask *task, gpointer source, gpointer data, GCancellable *cancel)
{
    (void)source;
    Writing *w = data;
    Workspace *app = w->app;
    if (g_task_return_error_if_cancelled(task)) return;
    const nya_model *loaded = generation_model(app, w->error, sizeof(w->error));
    if (!loaded || g_cancellable_is_cancelled(cancel)) { g_task_return_boolean(task, FALSE); return; }
    fyodor_store *store = NULL;
    fyodor_store_result rc = fyodor_store_open(app->path, &store);
    if (rc == FYODOR_STORE_OK) {
        fyodor_context_generation result = {0};
        nya_model *model = &app->models.models[loaded - app->models.models];
        rc = fyodor_writing_generate(store, model, &w->principal, app->scope, &w->target, w->revision,
            w->mode, NULL, 0, w->budget, &w->request, &result, w->error, sizeof(w->error));
        if (rc == FYODOR_STORE_OK) {
            w->receipt = result.receipt_id;
            w->prompt_tokens = result.generation.prompt_tokens;
            w->output_tokens = result.generation.generated_tokens;
            w->context_bytes = result.context.length;
            w->output = g_strdup(result.generation.text);
            fyodor_context_generation_free(&result);
        }
        fyodor_store_close(store);
    }
    if (rc != FYODOR_STORE_OK && !*w->error)
        g_strlcpy(w->error, rc == FYODOR_STORE_CONFLICT ? "The saved revision changed. Reopen it first." :
            rc == FYODOR_STORE_DENIED ? "Read access is missing. Review permissions in Context." :
            "Could not generate and record the preview.", sizeof(w->error));
    g_task_return_boolean(task, rc == FYODOR_STORE_OK);
}

static void writing_review(Writing *w)
{
    fyodor_receipt receipt = {0};
    gboolean verified = writing_verify(w, &receipt);
    char *proposed = writing_proposal(w);
    gboolean append_mode = w->mode == FYODOR_WRITING_CONTINUE;
    char *stats = g_strdup_printf("Revision %" G_GUINT64_FORMAT "  ·  %zu input tokens  ·  %zu output tokens  ·  %zu context bytes",
        (guint64)w->revision, w->prompt_tokens, w->output_tokens, w->context_bytes);
    append(w->review, writing_label(append_mode ? "Continuation preview" :
        w->mode == FYODOR_WRITING_REWRITE ? "Rewrite preview" : "Generated preview", "section"));
    append(w->review, writing_label(stats, "muted"));
    g_free(stats);
    writing_text(w->review, w->output, 150, FALSE);
    append(w->review, writing_button(w, "Export generated text", G_CALLBACK(writing_export)));
    GtkWidget *compare = gtk_expander_new("Compare saved and proposed text");
    GtkWidget *texts = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
    append(texts, label("Saved", "name"));
    writing_text(texts, w->base, 108, FALSE);
    append(texts, label("Proposed", "name"));
    writing_text(texts, proposed, 108, FALSE);
    gtk_expander_set_child(GTK_EXPANDER(compare), texts);
    append(w->review, compare);
    if (verified) {
        char id[FYODOR_UUID_TEXT_CAPACITY];
        fyodor_uuid_format(&w->receipt, id, sizeof(id));
        GtkWidget *details = gtk_expander_new("Saved receipt and sources");
        GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
        char *description = g_strdup_printf("Receipt %s\n\nExecuted prompt\n%s\n\nSources\n%s\n\nModel and sampling\n%s",
                                            id, receipt.prompt, receipt.sources, receipt.metadata);
        writing_text(body, description, 200, FALSE);
        g_free(description);
        gtk_expander_set_child(GTK_EXPANDER(details), body);
        append(w->review, details);
    }
    fyodor_receipt_free(&receipt);
    const char *reason = !verified ? "Receipt unavailable. Review source permissions in Context." :
        !*w->output ? "The model returned empty text." :
        strlen(proposed) > FYODOR_STORE_CONTENT_LIMIT ? "The proposed text exceeds the 1 MiB limit." :
        !writing_unchanged(w) ? "The draft or saved revision changed. Generate again from the latest revision." : NULL;
    g_free(proposed);
    gtk_widget_set_visible(w->settings, FALSE);
    gtk_widget_set_visible(w->review, TRUE);
    gtk_button_set_label(GTK_BUTTON(w->action), append_mode ? "Append to editor" : "Replace editor text");
    gtk_button_set_label(GTK_BUTTON(w->discard), "Discard preview");
    gtk_widget_set_sensitive(w->action, !reason);
    writing_status(w, reason ? reason : "Review before applying. Save separately to keep this revision.");
    gtk_adjustment_set_value(gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(w->display)), 0);
}

static void writing_done(GObject *source, GAsyncResult *result, gpointer data)
{
    Writing *w = data;
    Workspace *app = w->app;
    gboolean ok = g_task_propagate_boolean(G_TASK(result), NULL);
    gboolean stopped = g_cancellable_is_cancelled(app->run);
    g_clear_object(&app->run);
    w->running = FALSE;
    gtk_widget_set_sensitive(w->settings, TRUE);
    gtk_widget_set_sensitive(w->discard, TRUE);
    gtk_window_set_deletable(GTK_WINDOW(source), TRUE);
    gtk_button_set_label(GTK_BUTTON(w->action), "Generate preview");
    if (ok && !stopped) writing_review(w);
    else {
        g_clear_pointer(&w->output, g_free);
        writing_status(w, stopped ? "Generation stopped." : *w->error ? w->error : "Could not generate.");
    }
    runtime_changed(app);
}

static void writing_generate(Writing *w)
{
    Workspace *app = w->app;
    if (app->run || app->loading) { writing_status(w, "Wait for the active request."); return; }
    if (!app->model_path) { writing_status(w, "Choose a local model in Models before generating."); return; }
    if (!writing_unchanged(w)) { writing_status(w, "Save or reload the latest draft first."); return; }
    if (w->changed_links) { writing_status(w, "Save your lore links first."); return; }
    char *prompt = contents(w->prompt);
    GString *instructions = g_string_new(prompt);
    g_free(prompt);
    for (guint i = 0; i < G_N_ELEMENTS(w->guidance); ++i) {
        const char *value = gtk_editable_get_text(GTK_EDITABLE(w->guidance[i]));
        if (*value) g_string_append_printf(instructions, "\n\n%s: %s", guidance_titles[i], value);
    }
    g_free(w->instructions);
    w->instructions = g_string_free(instructions, FALSE);
    if (strlen(w->instructions) > FYODOR_STORE_CONTENT_LIMIT - 12) {
        writing_status(w, "Shorten the instructions to fit 1 MiB.");
        return;
    }
    for (guint i = 0; i < G_N_ELEMENTS(w->stops); ++i) g_clear_pointer(&w->stops[i], g_free);
    w->request = (nya_generation_request){0};
    if (!context_request(app, &w->request, &w->stream, w->stops)) {
        writing_status(w, "Check Inference settings. Writing requires the native nya engine with draft decoding off.");
        return;
    }
    if (!writing_access(w, &w->target, gtk_check_button_get_active(GTK_CHECK_BUTTON(w->grant)))) {
        writing_status(w, "Allow the local Context identity to read this saved item first.");
        return;
    }
    if (gtk_check_button_get_active(GTK_CHECK_BUTTON(w->lore_grant))) {
        for (size_t i = 0; i < w->lore_count; ++i)
            if (!writing_access(w, &w->lore[i], TRUE)) {
                writing_status(w, "Some lore grants failed. Review permissions in Context.");
                return;
            }
    }
    w->mode = (fyodor_writing_mode)gtk_drop_down_get_selected(GTK_DROP_DOWN(w->mode_choice));
    w->budget = (size_t)gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(w->bytes));
    w->request.prompt = w->instructions;
    w->request.max_tokens = (size_t)gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(w->tokens));
    w->request.max_output_bytes = FYODOR_STORE_CONTENT_LIMIT;
    *w->error = 0;
    app->run = g_cancellable_new();
    w->running = TRUE;
    gtk_widget_set_sensitive(w->settings, FALSE);
    gtk_widget_set_sensitive(w->discard, FALSE);
    gtk_window_set_deletable(GTK_WINDOW(w->dialog), FALSE);
    gtk_button_set_label(GTK_BUTTON(w->action), "Stop");
    writing_status(w, "Generating locally and saving a receipt…");
    runtime_changed(app);
    GTask *task = g_task_new(w->dialog, app->run, writing_done, w);
    g_task_set_check_cancellable(task, FALSE);
    g_task_set_task_data(task, w, NULL);
    g_task_run_in_thread(task, writing_worker);
    g_object_unref(task);
}

static void writing_response(GtkDialog *dialog, int response, Writing *w)
{
    if (w->running) { cancel_generation(w->app); return; }
    if (response == GTK_RESPONSE_ACCEPT) {
        if (!w->output) { writing_generate(w); return; }
        if (!writing_accept(w)) return;
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static GtkWidget *writing_number(GtkWidget *row, const char *title, int max, int value)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    gtk_widget_set_hexpand(group, TRUE);
    append(group, label(title, "name"));
    GtkWidget *control = gtk_spin_button_new_with_range(1, max, 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(control), value);
    append(group, control);
    append(row, group);
    return control;
}

static void writing_dialog(GtkWidget *source, Workspace *app)
{
    (void)source;
    if (app->dirty || !app->current.revision) { notice(app, "Save this draft before generating a preview."); return; }
    Writing *w = g_new0(Writing, 1);
    w->app = app;
    w->target = app->current.ref;
    w->revision = app->current.revision;
    w->title = g_strdup(gtk_editable_get_text(GTK_EDITABLE(app->title)));
    w->base = contents(app->body);
    char *identity = g_key_file_get_string(app->prefs, "Context", "Identity", NULL);
    gboolean valid = identity && fyodor_uuid_parse(identity, strlen(identity), &w->principal) == FYODOR_RESOURCE_OK;
    g_free(identity);
    if (!valid || !writing_unchanged(w) || !writing_load_links(w)) {
        notice(app, !valid ? "Open Context to initialize the local identity." : "Reopen this item to load its latest revision.");
        writing_free(w);
        return;
    }
    w->dialog = gtk_dialog_new_with_buttons("Writing studio", app->window, GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT, NULL, NULL);
    w->discard = gtk_dialog_add_button(GTK_DIALOG(w->dialog), "Cancel", GTK_RESPONSE_CANCEL);
    w->action = gtk_dialog_add_button(GTK_DIALOG(w->dialog), "Generate preview", GTK_RESPONSE_ACCEPT);
    g_object_set_data_full(G_OBJECT(w->dialog), "writing", w, writing_free);
    gtk_window_set_default_size(GTK_WINDOW(w->dialog), 510, 615);
    GtkWidget *area = gtk_dialog_get_content_area(GTK_DIALOG(w->dialog));
    gtk_widget_add_css_class(area, "fyodor");
    if (gtk_widget_has_css_class(app->root, "dark")) gtk_widget_add_css_class(area, "dark");
    gtk_widget_add_css_class(area, "dialog");
    gtk_box_set_spacing(GTK_BOX(area), 8);
    GtkWidget *title = label(w->title, "section");
    gtk_label_set_ellipsize(GTK_LABEL(title), PANGO_ELLIPSIZE_END);
    append(area, title);
    GtkWidget *pages = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    w->display = scroll(pages);
    append(area, w->display);
    append(pages, w->settings = box(GTK_ORIENTATION_VERTICAL, 9, NULL));
    append(pages, w->review = box(GTK_ORIENTATION_VERTICAL, 9, NULL));
    gtk_widget_set_visible(w->review, FALSE);
    const char *modes[] = {"Generate", "Rewrite", "Continue", NULL};
    append(w->settings, w->mode_choice = gtk_drop_down_new_from_strings(modes));
    gtk_drop_down_set_selected(GTK_DROP_DOWN(w->mode_choice), *w->base ? FYODOR_WRITING_CONTINUE : FYODOR_WRITING_GENERATE);
    append(w->settings, label("Instructions", "name"));
    w->prompt = writing_text(w->settings, "", 83, TRUE);
    GtkWidget *guidance = gtk_expander_new("Story guidance");
    GtkWidget *fields = box(GTK_ORIENTATION_VERTICAL, 5, NULL);
    for (guint i = 0; i < G_N_ELEMENTS(w->guidance); ++i) {
        w->guidance[i] = gtk_entry_new();
        gtk_entry_set_placeholder_text(GTK_ENTRY(w->guidance[i]), guidance_titles[i]);
        gtk_entry_set_max_length(GTK_ENTRY(w->guidance[i]), 512);
        append(fields, w->guidance[i]);
    }
    gtk_expander_set_child(GTK_EXPANDER(guidance), fields);
    append(w->settings, guidance);
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    w->bytes = writing_number(row, "Context bytes", FYODOR_STORE_CONTENT_LIMIT, 4096);
    w->tokens = writing_number(row, "Output tokens", 4096, 128);
    append(w->settings, row);
    w->grant = gtk_check_button_new_with_label("Allow read access to this item");
    gtk_widget_set_visible(w->grant, !writing_access(w, &w->target, FALSE));
    append(w->settings, w->grant);
    append(w->settings, w->links = gtk_expander_new("Lore references"));
    GtkWidget *links = box(GTK_ORIENTATION_VERTICAL, 5, NULL);
    gtk_expander_set_child(GTK_EXPANDER(w->links), links);
    append(links, w->lore_rows = box(GTK_ORIENTATION_VERTICAL, 3, NULL));
    append(links, w->more = writing_button(w, "More lore", G_CALLBACK(writing_list_lore)));
    append(links, w->save_links = writing_button(w, "Save links as a revision", G_CALLBACK(writing_save_links)));
    w->lore_grant = gtk_check_button_new_with_label("Allow read access to linked lore");
    append(links, w->lore_grant);
    writing_links(w);
    append(w->settings, writing_label("Readable parent projects and linked lore can join the prompt. "
        "Selected read grants persist for your local Context identity. Revoke them in Context. "
        "The prompt, sources and output are saved in a receipt even if you discard the preview.", "muted"));
    append(area, w->status = writing_label("", "muted"));
    writing_status(w, app->model_path ? "Review the generated text before applying it." : "Select a local model in Models first.");
    writing_list_lore(NULL, w);
    g_signal_connect(w->dialog, "response", G_CALLBACK(writing_response), w);
    gtk_window_present(GTK_WINDOW(w->dialog));
}

static gboolean writing_test(Workspace *app)
{
    if (!app->testing) return FALSE;
    Writing w = {.app=app, .target=app->current.ref, .revision=app->current.revision,
        .mode=FYODOR_WRITING_CONTINUE, .title=app->current.title, .base=app->current.content, .output=" continued"};
    if (!w.title || !w.base || !writing_unchanged(&w) || fyodor_uuid_generate(&w.principal) != FYODOR_RESOURCE_OK ||
        writing_access(&w, &w.target, FALSE) || !writing_access(&w, &w.target, TRUE)) return FALSE;
    fyodor_context_bundle bundle = {0};
    if (fyodor_writing_assemble(app->store, &w.principal, app->scope, &w.target, w.revision,
                                NULL, 0, 4096, &bundle) != FYODOR_STORE_OK) return FALSE;
    w.context_bytes = bundle.length;
    char *prompt = g_strconcat(bundle.text, "\n\nContinue:\n", NULL);
    fyodor_receipt_input input = {.context=&bundle, .prompt=prompt, .output=w.output, .model_path="test.gguf",
        .stop_reason="stop", .top_p=1, .writing_mode="continue"};
    gboolean ok = fyodor_receipt_save(app->store, &w.principal, app->scope, &input, &w.receipt) == FYODOR_STORE_OK;
    g_free(prompt);
    fyodor_context_bundle_free(&bundle);
    fyodor_receipt receipt = {0};
    ok = ok && writing_verify(&w, &receipt);
    fyodor_receipt_free(&receipt);
    w.mode = FYODOR_WRITING_REWRITE;
    ok = ok && !writing_verify(&w, &receipt);
    fyodor_receipt_free(&receipt);
    w.mode = FYODOR_WRITING_CONTINUE;
    w.status = g_object_ref_sink(label("", NULL));
    set_contents(app->body, "Protected edit");
    ok = ok && !writing_accept(&w);
    populate(app, w.title, w.base, FALSE);
    ok = ok && writing_accept(&w) && app->dirty && library(app)->accepted;
    g_object_unref(w.status);
    if (!ok) return FALSE;
    save_item(app);
    return !app->dirty && app->current.revision == w.revision + 1 &&
        app->current.content && !strcmp(app->current.content, "Updated text continued") &&
        app->current.provenance && strstr(app->current.provenance, "writing_generations");
}

#endif
