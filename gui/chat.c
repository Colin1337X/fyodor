#include "gui.h"
#include "remote.h"
#include "chat_store.h"
#include <glib/gstdio.h>
#include <string.h>
#include "syntax.h"

/* One conversation owns the visible composer. While a request is active its
 * transcript cannot be edited or switched out from under the stream. */
typedef struct {
    ChatBook book;
    ChatThread *thread;
    GtkWidget *title, *composer, *placeholder, *send, *model, *status, *actions;
    GtkWidget *history, *create, *system, *popover, *recover, *messages, *scroll;
    GtkWidget *output, *welcome, *empty_action, *suggestions;
    guint limit, autosave, scroll_idle;
    gboolean updating, dirty, pending;
    gint64 started;
    PromptDone test_after;
} Chat;

static void render(Workspace *app);
static void save_copy(GtkWidget *source, Workspace *app);

const ChatThread *chat_current(Workspace *app)
{
    const Chat *chat = app->chat_state;
    return chat && !chat->pending ? chat->thread : NULL;
}

static GtkWidget *small_button(const char *caption, GCallback action, Workspace *app)
{
    GtkWidget *widget = button(caption, "flat", action, app);
    gtk_widget_add_css_class(widget, "chat-tool");
    return widget;
}

static GtkWidget *line(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_widget_set_hexpand(widget, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(widget), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(widget), 1);
    return widget;
}

static void theme_dialog(Workspace *app, GtkWidget *widget)
{
    gtk_widget_add_css_class(widget, "fyodor");
    if (gtk_widget_has_css_class(app->root, "dark")) gtk_widget_add_css_class(widget, "dark");
    gtk_widget_add_css_class(widget, "dialog");
    gtk_box_set_spacing(GTK_BOX(widget), 12);
}

static void status(Chat *chat, const char *text)
{
    gtk_label_set_text(GTK_LABEL(chat->status), text);
    gtk_widget_set_tooltip_text(chat->status, text);
}

static void remove_timer(guint *id)
{
    if (*id) g_source_remove(*id);
    *id = 0;
}

gboolean chat_flush(Workspace *app)
{
    Chat *chat = app->chat_state;
    if (!chat || !chat->dirty) return TRUE;
    remove_timer(&chat->autosave);
    if (!chat_book_save(&chat->book, chat->thread)) {
        status(chat, "Could not save. This chat may have changed elsewhere.");
        gtk_widget_set_visible(chat->recover, TRUE);
        return FALSE;
    }
    chat->dirty = FALSE;
    if (gtk_widget_get_visible(chat->recover)) status(chat, "Saved");
    gtk_widget_set_visible(chat->recover, FALSE);
    return TRUE;
}

static gboolean flush_later(gpointer data)
{
    Workspace *app = data;
    Chat *chat = app->chat_state;
    chat->autosave = 0;
    chat_flush(app);
    return G_SOURCE_REMOVE;
}

static void changed(GObject *source, Workspace *app)
{
    Chat *chat = app->chat_state;
    if (chat->updating || chat->pending) return;
    ChatThread *t = chat->thread;
    if (source == G_OBJECT(chat->title)) {
        g_free(t->title);
        const char *name = gtk_editable_get_text(GTK_EDITABLE(chat->title));
        t->title = g_strdup(*name ? name : "New chat");
    } else {
        g_free(t->draft);
        t->draft = contents(chat->composer);
        gtk_widget_set_visible(chat->placeholder, !*t->draft);
    }
    chat->dirty = TRUE;
    remove_timer(&chat->autosave);
    chat->autosave = g_timeout_add(450, flush_later, app);
}

static gboolean bottom(gpointer data)
{
    Chat *chat = data;
    chat->scroll_idle = 0;
    GtkAdjustment *pos = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(chat->scroll));
    gtk_adjustment_set_value(pos, gtk_adjustment_get_upper(pos));
    return G_SOURCE_REMOVE;
}

static void select_thread(Workspace *app, ChatThread *next, gboolean save)
{
    Chat *chat = app->chat_state;
    remove_timer(&chat->autosave);
    chat_thread_free(chat->thread);
    chat->thread = next;
    chat->limit = 32;
    chat->updating = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(chat->title), next->title);
    set_contents(chat->composer, next->draft);
    gtk_widget_set_visible(chat->placeholder, !*next->draft);
    chat->updating = FALSE;
    chat->dirty = save;
    gtk_widget_set_visible(chat->recover, FALSE);
    status(chat, "Enter to send  ·  Shift+Enter for a new line");
    render(app);
    chat_flush(app);
    if (gtk_widget_get_root(chat->composer)) gtk_widget_grab_focus(chat->composer);
}

void chat_new(Workspace *app)
{
    Chat *chat = app->chat_state;
    if (!chat || chat->pending || !chat_flush(app)) return;
    select_thread(app, chat_thread_new(), FALSE);
}

static void new_clicked(GtkWidget *source, Workspace *app)
{
    (void)source;
    chat_new(app);
}

static void save_copy(GtkWidget *source, Workspace *app)
{
    (void)source;
    Chat *chat = app->chat_state;
    ChatThread *t = chat->thread;
    gint64 id = t->id, revision = t->revision;
    t->id = t->revision = 0;
    chat->dirty = TRUE;
    if (chat_flush(app)) status(chat, "Saved as a separate chat.");
    else {
        t->id = id;
        t->revision = revision;
    }
}

static void open_models(GtkWidget *source, Workspace *app)
{
    (void)source;
    go_to(app, remote_name(app) ? PAGE_SETTINGS : PAGE_MODELS);
}

static void inference(GtkWidget *source, Workspace *app)
{
    (void)source;
    go_to(app, PAGE_INFERENCE);
}

void chat_sync(Workspace *app)
{
    Chat *chat = app->chat_state;
    if (!chat || !chat->thread) return;
    const char *endpoint = remote_name(app);
    gboolean selected = endpoint || (app->model_path && *app->model_path);
    char *name = endpoint ? g_strdup_printf("Endpoint · %s", endpoint) : selected ? g_path_get_basename(app->model_path) : g_strdup("Choose model");
    gtk_label_set_text(GTK_LABEL(chat->model), name);
    gtk_widget_set_tooltip_text(chat->model, endpoint ? remote_url(app) : selected ? app->model_path : "Open Models");
    g_free(name);
    gtk_widget_set_sensitive(chat->history, !chat->pending);
    gtk_widget_set_sensitive(chat->create, !chat->pending);
    gtk_widget_set_sensitive(chat->title, !chat->pending);
    gtk_widget_set_sensitive(chat->actions, !chat->pending);
    gtk_widget_set_sensitive(chat->system, !chat->pending);
    gtk_widget_set_sensitive(chat->composer, !chat->pending);
    gtk_widget_set_sensitive(chat->send, chat->pending || (!app->loading && !app->run));
    gtk_button_set_label(GTK_BUTTON(chat->send), chat->pending ? "Stop" : "Send");
    if (chat->welcome) {
        gtk_widget_set_visible(chat->empty_action, !selected);
        gtk_widget_set_visible(chat->suggestions, TRUE);
    }
    gtk_button_set_label(GTK_BUTTON(chat->system), *chat->thread->instruction ? "System •" : "System");
}

static void copy_message(GtkWidget *source, Workspace *app)
{
    Chat *chat = app->chat_state;
    guint i = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(source), "index"));
    if (i >= chat->thread->messages->len) return;
    const ChatMessage *message = g_ptr_array_index(chat->thread->messages, i);
    gdk_clipboard_set_text(gtk_widget_get_clipboard(source), message->text);
    status(chat, "Message copied.");
}

static void copy_code(GtkWidget *source, Workspace *app)
{
    const char *code = g_object_get_data(G_OBJECT(source), "code");
    gdk_clipboard_set_text(gtk_widget_get_clipboard(source), code);
    status(app->chat_state, "Code copied.");
}

static GtkWidget *body_label(const char *text, const char *style)
{
    GtkWidget *body = label(text, style);
    gtk_label_set_selectable(GTK_LABEL(body), TRUE);
    gtk_label_set_wrap(GTK_LABEL(body), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(body), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_width_chars(GTK_LABEL(body), 1);
    gtk_widget_set_hexpand(body, TRUE);
    return body;
}

/* Plain labels keep imported and generated markup inert. Limit the number
 * of child widgets even for a long message made entirely of code fences. */
static void message_body(GtkWidget *card, Workspace *app, const char *text)
{
    const char *fence = "\x60\x60\x60";
    for (int blocks = 0; blocks < 32; ++blocks) {
        const char *start = strstr(text, fence);
        if (!start) break;
        const char *code = strchr(start + 3, '\n');
        if (!code || code - start > 85 || memchr(start + 3, '\x60', (gsize)(code - start - 3))) break;
        if (start > text) {
            char *prefix = g_strndup(text, (gsize)(start - text));
            gsize len = strlen(prefix);
            while (len && (prefix[len - 1] == '\n' || prefix[len - 1] == '\r')) prefix[--len] = 0;
            if (len) append(card, body_label(prefix, "output"));
            g_free(prefix);
        }
        char *language = g_strstrip(g_strndup(start + 3, (gsize)(code - start - 3)));
        ++code;
        const char *end = strstr(code, fence);
        char *source = end ? g_strndup(code, (gsize)(end - code)) : g_strdup(code);
        /* Hide only the fence's terminating line break. Copy the exact source. */
        gsize length = strlen(source);
        if (end && length && source[length-1] == '\n') {
            --length;
            if (length && source[length-1] == '\r') --length;
        }
        char *visible = g_strndup(source, length);
        GtkWidget *block = box(GTK_ORIENTATION_VERTICAL, 2, "prompt");
        GtkWidget *header = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
        GtkWidget *body = body_label(visible, "console");
        g_free(visible);
        CodeLanguage kind = code_language(language);
        g_object_set_data(G_OBJECT(body), "code-language", GINT_TO_POINTER(kind));
        code_theme(app->root, NULL, GTK_LABEL(body));
        if (kind != CODE_TEXT && length <= 65536)
            g_signal_connect_object(app->root, "notify::css-classes", G_CALLBACK(code_theme), body, 0);
        GtkWidget *copy = small_button("Copy code", G_CALLBACK(copy_code), app);
        g_object_set_data_full(G_OBJECT(copy), "code", source, g_free);
        char *description = *language ? g_strdup_printf("Copy %s code block %d", language, blocks + 1) :
                                       g_strdup_printf("Copy code block %d", blocks + 1);
        gtk_accessible_update_property(GTK_ACCESSIBLE(copy), GTK_ACCESSIBLE_PROPERTY_LABEL, description, -1);
        gtk_widget_set_tooltip_text(copy, description);
        g_free(description);
        append(header, line(*language ? language : "Code", "muted"));
        append(header, copy);
        append(block, header);
        append(block, body);
        append(card, block);
        g_free(language);
        if (!end) return;
        text = end + 3;
        while (*text == '\n' || *text == '\r') ++text;
    }
    if (*text) append(card, body_label(text, "output"));
}

static void branch_message(GtkWidget *source, Workspace *app)
{
    Chat *chat = app->chat_state;
    if (chat->pending || !chat_flush(app)) return;
    guint i = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(source), "index"));
    if (i >= chat->thread->messages->len) return;
    const ChatMessage *m = g_ptr_array_index(chat->thread->messages, i);
    gboolean retry = !strcmp(m->role, "assistant");
    if (retry) {
        while (i > 0 && strcmp(m->role, "user")) {
            --i;
            m = g_ptr_array_index(chat->thread->messages, i);
        }
        if (strcmp(m->role, "user")) {
            status(chat, "There is no earlier user message to retry.");
            return;
        }
    }
    if (g_utf8_strlen(m->text, -1) > CHAT_MAX_DRAFT) {
        status(chat, "This message is too long for a new draft. Copy the text instead.");
        return;
    }
    select_thread(app, chat_branch(chat->thread, i), TRUE);
    if (retry && !app->run && !app->loading) chat_send(app);
}

static void add_card(Workspace *app, guint i)
{
    Chat *chat = app->chat_state;
    ChatMessage *m = g_ptr_array_index(chat->thread->messages, i);
    gboolean user = !strcmp(m->role, "user");
    gboolean assistant = !strcmp(m->role, "assistant");
    GtkWidget *card = box(GTK_ORIENTATION_VERTICAL, 5, "chat-card");
    if (user) gtk_widget_add_css_class(card, "user-turn");
    GtkWidget *header = box(GTK_ORIENTATION_HORIZONTAL, 4, NULL);
    GtkWidget *author = label(user ? "You" : assistant ? "Fyodor" : "Tool", "name");
    gtk_widget_set_hexpand(author, TRUE);
    append(header, author);
    GtkWidget *copy = small_button("Copy", G_CALLBACK(copy_message), app);
    g_object_set_data(G_OBJECT(copy), "index", GUINT_TO_POINTER(i));
    append(header, copy);
    GtkWidget *edit = small_button(assistant ? "Retry" : "Edit in new chat", G_CALLBACK(branch_message), app);
    gtk_widget_set_tooltip_text(edit, assistant ? "Generate again in a new chat" : "Branch before this message");
    gtk_widget_set_sensitive(edit, !chat->pending);
    g_object_set_data(G_OBJECT(edit), "index", GUINT_TO_POINTER(i));
    append(header, edit);
    append(card, header);
    message_body(card, app, m->text);
    if (m->stopped || m->seconds > 0 || m->tokens > 0) {
        GString *stats = g_string_new(m->stopped ? "Stopped" : "");
        if (m->tokens > 0) g_string_append_printf(stats, "%s%" G_GINT64_FORMAT " tokens", stats->len ? "  ·  " : "", m->tokens);
        if (m->seconds > 0) g_string_append_printf(stats, "%s%.2f s", stats->len ? "  ·  " : "", m->seconds);
        append(card, line(stats->str, "muted"));
        g_string_free(stats, TRUE);
    }
    append(chat->messages, card);
}

static void suggest(GtkWidget *source, Workspace *app)
{
    Chat *chat = app->chat_state;
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(chat->composer));
    const char *prefix = g_object_get_data(G_OBJECT(source), "prompt");
    gtk_text_buffer_insert_at_cursor(buffer, prefix, -1);
    gtk_widget_grab_focus(chat->composer);
}

static void welcome(Workspace *app)
{
    Chat *chat = app->chat_state;
    chat->welcome = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    gtk_widget_set_vexpand(chat->welcome, TRUE);
    gtk_widget_set_valign(chat->welcome, GTK_ALIGN_CENTER);
    gtk_widget_set_halign(chat->welcome, GTK_ALIGN_CENTER);
    append(chat->welcome, brand_icon(62));
    GtkWidget *title = label("Start a conversation", "chat-heading");
    gtk_label_set_wrap(GTK_LABEL(title), TRUE);
    gtk_label_set_justify(GTK_LABEL(title), GTK_JUSTIFY_CENTER);
    gtk_widget_set_halign(title, GTK_ALIGN_CENTER);
    append(chat->welcome, title);
    chat->empty_action = button("Choose a model", "primary", G_CALLBACK(open_models), app);
    gtk_widget_set_halign(chat->empty_action, GTK_ALIGN_CENTER);
    append(chat->welcome, chat->empty_action);
    chat->suggestions = box(GTK_ORIENTATION_HORIZONTAL, 5, NULL);
    const char *names[] = {"Explain", "Write", "Review code"};
    const char *prompts[] = {"Explain this clearly: ", "Help me write: ", "Review this code: "};
    for (guint i = 0; i < G_N_ELEMENTS(names); ++i) {
        GtkWidget *item = button(names[i], NULL, G_CALLBACK(suggest), app);
        g_object_set_data(G_OBJECT(item), "prompt", (gpointer)prompts[i]);
        append(chat->suggestions, item);
    }
    gtk_widget_set_margin_top(chat->suggestions, 6);
    gtk_widget_set_halign(chat->suggestions, GTK_ALIGN_CENTER);
    append(chat->welcome, chat->suggestions);
    append(chat->messages, chat->welcome);
}

static void older(GtkWidget *source, Workspace *app)
{
    (void)source;
    Chat *chat = app->chat_state;
    chat->limit += 32;
    render(app);
    remove_timer(&chat->scroll_idle);
    GtkAdjustment *pos = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(chat->scroll));
    gtk_adjustment_set_value(pos, 0);
}

static void render(Workspace *app)
{
    Chat *chat = app->chat_state;
    GtkWidget *child;
    while ((child = gtk_widget_get_first_child(chat->messages)))
        gtk_box_remove(GTK_BOX(chat->messages), child);
    chat->welcome = NULL;
    chat->output = NULL;
    guint count = chat->thread->messages->len;
    if (!count) welcome(app);
    if (count > chat->limit) {
        GtkWidget *more = button("Show earlier messages", "flat", G_CALLBACK(older), app);
        gtk_widget_set_sensitive(more, !chat->pending);
        append(chat->messages, more);
    }
    for (guint i = count > chat->limit ? count - chat->limit : 0; i < count; ++i) add_card(app, i);
    if (chat->pending) {
        append(chat->messages, label("Fyodor", "name"));
        chat->output = text_view("output");
        gtk_text_view_set_editable(GTK_TEXT_VIEW(chat->output), FALSE);
        gtk_text_view_set_cursor_visible(GTK_TEXT_VIEW(chat->output), FALSE);
        GtkWidget *stream = scroll(chat->output);
        gtk_widget_set_vexpand(stream, FALSE);
        gtk_scrolled_window_set_min_content_height(GTK_SCROLLED_WINDOW(stream), 115);
        append(chat->messages, stream);
    }
    remove_timer(&chat->scroll_idle);
    chat->scroll_idle = g_idle_add(bottom, chat);
    chat_sync(app);
}

static void reply_done(Workspace *app, gboolean success, const char *result)
{
    Chat *chat = app->chat_state;
    ChatThread *t = chat->thread;
    char *answer = contents(chat->output);
    chat->pending = FALSE;
    if (success || *answer) {
        double elapsed = (double)(g_get_monotonic_time() - chat->started) / G_USEC_PER_SEC;
        chat_add_message(t, "assistant", answer, success ? (gint64)app->generated_tokens : 0, elapsed, !success);
        g_free(t->draft);
        t->draft = g_strdup("");
        chat->dirty = TRUE;
    } else {
        /* No committed answer. Restore the unsent draft and original history. */
        g_ptr_array_remove_index(t->messages, t->messages->len - 1);
        chat->updating = TRUE;
        set_contents(chat->composer, t->draft);
        gtk_widget_set_visible(chat->placeholder, !*t->draft);
        chat->updating = FALSE;
    }
    g_free(answer);
    status(chat, result);
    gboolean saved = chat_flush(app);
    render(app);
    if (app->active == PAGE_CHAT) gtk_widget_grab_focus(chat->composer);
    if (chat->test_after) {
        PromptDone after = chat->test_after;
        chat->test_after = NULL;
        ChatThread *loaded = chat_book_load(&chat->book, t->id);
        gboolean ok = success && saved && loaded && loaded->messages->len == 2;
        chat_thread_free(loaded);
        after(app, ok, result);
    }
}

void chat_send(Workspace *app)
{
    Chat *chat = app->chat_state;
    if (!chat || chat->pending || !chat->thread) return;
    ChatThread *t = chat->thread;
    if (app->run || app->loading) {
        status(chat, "Wait for the current request to finish.");
        return;
    }
    if (!remote_name(app) && (!app->model_path || !*app->model_path)) {
        status(chat, "Choose a model before sending.");
        return;
    }
    if (!*t->draft || strspn(t->draft, " \t\r\n") == strlen(t->draft)) {
        status(chat, "Enter a message first.");
        return;
    }
    if (t->messages->len > CHAT_MAX_MESSAGES - 2) {
        status(chat, "This conversation has reached its limit. Start a new chat.");
        return;
    }
    if (g_utf8_strlen(t->draft, -1) > CHAT_MAX_DRAFT) {
        status(chat, "Drafts are limited to 200,000 characters.");
        return;
    }
    if (!t->messages->len && !strcmp(t->title, "New chat")) {
        char *title = g_utf8_substring(t->draft, 0, MIN(42, g_utf8_strlen(t->draft, -1)));
        g_strdelimit(title, "\r\n\t", ' ');
        gtk_editable_set_text(GTK_EDITABLE(chat->title), g_strstrip(title));
        g_free(title);
    }
    if (!chat_flush(app)) return;
    chat_add_message(t, "user", t->draft, 0, 0, FALSE);
    chat->started = g_get_monotonic_time();
    chat->pending = TRUE;
    set_contents(chat->composer, "");
    gtk_widget_set_visible(chat->placeholder, FALSE);
    render(app);
    status(chat, "Generating…");
    gboolean started = run_conversation(app, t, chat->output, reply_done);
    if (!started) {
        chat->test_after = NULL;
        reply_done(app, FALSE, "Could not start generation. Check the model and inference settings.");
    }
}

static void send_clicked(GtkWidget *source, Workspace *app)
{
    (void)source;
    Chat *chat = app->chat_state;
    if (chat->pending) cancel_generation(app);
    else chat_send(app);
}

static gboolean composer_key(GtkEventControllerKey *controller, guint key, guint code,
                             GdkModifierType mods, Workspace *app)
{
    (void)controller;
    (void)code;
    if ((key != GDK_KEY_Return && key != GDK_KEY_KP_Enter) || (mods & GDK_SHIFT_MASK)) return FALSE;
    chat_send(app);
    return TRUE;
}

typedef struct {
    Workspace *app;
    GtkWidget *dialog, *entries, *query, *more;
    GPtrArray *items;
    guint limit;
} History;

static void history_free(gpointer data)
{
    History *h = data;
    g_ptr_array_unref(h->items);
    g_free(h);
}

static void history_render(GtkWidget *source, History *h)
{
    if (source == h->more) h->limit += 40;
    else h->limit = 40;
    const char *q = gtk_editable_get_text(GTK_EDITABLE(h->query));
    char *needle = g_utf8_casefold(q, -1);
    GtkListBoxRow *row;
    while ((row = gtk_list_box_get_row_at_index(GTK_LIST_BOX(h->entries), 0)))
        gtk_list_box_remove(GTK_LIST_BOX(h->entries), GTK_WIDGET(row));
    guint shown = 0;
    for (guint i = 0; i < h->items->len; i++) {
        ChatSummary *item = g_ptr_array_index(h->items, i);
        char *folded = g_utf8_casefold(item->title, -1);
        gboolean match = strstr(folded, needle) != NULL;
        g_free(folded);
        if (!match) continue;
        if (++shown > h->limit) break;
        GtkWidget *entry = gtk_list_box_row_new();
        g_object_set_data(G_OBJECT(entry), "chat", item);
        GtkWidget *details = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
        gtk_widget_set_margin_top(details, 9);
        gtk_widget_set_margin_bottom(details, 9);
        append(details, line(item->title, "name"));
        char *count = g_strdup_printf("%d messages", item->count);
        append(details, label(count, "muted"));
        g_free(count);
        gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(entry), details);
        gtk_list_box_append(GTK_LIST_BOX(h->entries), entry);
    }
    g_free(needle);
    gtk_widget_set_visible(h->more, shown > h->limit);
}

static void history_activated(GtkListBox *list, GtkListBoxRow *row, History *h)
{
    (void)list;
    Workspace *app = h->app;
    Chat *chat = app->chat_state;
    ChatSummary *item = g_object_get_data(G_OBJECT(row), "chat");
    ChatThread *t = chat_book_load(&chat->book, item->id);
    gtk_window_destroy(GTK_WINDOW(h->dialog));
    if (t) select_thread(app, t, FALSE);
    else status(chat, "That conversation is no longer available.");
}

static void dismiss(GtkDialog *dialog, int response, gpointer data)
{
    (void)response;
    (void)data;
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void history_clicked(GtkWidget *source, Workspace *app)
{
    (void)source;
    Chat *chat = app->chat_state;
    if (chat->pending || !chat_flush(app)) return;
    GPtrArray *items = chat_book_list(&chat->book);
    if (!items) {
        status(chat, "Cannot read history.");
        return;
    }
    History *h = g_new0(History, 1);
    h->app = app;
    h->items = items;
    h->dialog = gtk_dialog_new_with_buttons("Conversations", app->window, GTK_DIALOG_MODAL,
                                            "Close", GTK_RESPONSE_CLOSE, NULL);
    g_object_set_data_full(G_OBJECT(h->dialog), "history", h, history_free);
    gtk_window_set_default_size(GTK_WINDOW(h->dialog), 390, 460);
    GtkWidget *area = gtk_dialog_get_content_area(GTK_DIALOG(h->dialog));
    theme_dialog(app, area);
    h->query = gtk_search_entry_new();
    gtk_widget_add_css_class(h->query, "search");
    g_object_set(h->query, "placeholder-text", "Search conversations", NULL);
    append(area, h->query);
    h->entries = gtk_list_box_new();
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(h->entries), GTK_SELECTION_NONE);
    gtk_list_box_set_placeholder(GTK_LIST_BOX(h->entries), label("No matching conversations", "empty"));
    append(area, scroll(h->entries));
    h->more = button("Show more", NULL, NULL, app);
    append(area, h->more);
    g_signal_connect(h->more, "clicked", G_CALLBACK(history_render), h);
    g_signal_connect(h->query, "search-changed", G_CALLBACK(history_render), h);
    g_signal_connect(h->entries, "row-activated", G_CALLBACK(history_activated), h);
    g_signal_connect(h->dialog, "response", G_CALLBACK(dismiss), NULL);
    history_render(NULL, h);
    gtk_window_present(GTK_WINDOW(h->dialog));
}

static void system_response(GtkDialog *dialog, int response, Workspace *app)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        Chat *chat = app->chat_state;
        GtkWidget *entry = g_object_get_data(G_OBJECT(dialog), "entry");
        GtkDropDown *format = g_object_get_data(G_OBJECT(dialog), "format");
        char *text = contents(entry);
        if (g_utf8_strlen(text, -1) > CHAT_MAX_INSTRUCTION) {
            GtkWidget *error = g_object_get_data(G_OBJECT(dialog), "error");
            gtk_widget_set_visible(error, TRUE);
            g_free(text);
            return;
        }
        g_free(chat->thread->instruction);
        chat->thread->instruction = text;
        chat->thread->format = (ChatFormat)gtk_drop_down_get_selected(format);
        chat->dirty = TRUE;
        chat_flush(app);
        chat_sync(app);
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void system_clicked(GtkWidget *source, Workspace *app)
{
    (void)source;
    Chat *chat = app->chat_state;
    GtkWidget *dialog = gtk_dialog_new_with_buttons("Conversation settings", app->window, GTK_DIALOG_MODAL,
        "Cancel", GTK_RESPONSE_CANCEL, "Apply", GTK_RESPONSE_ACCEPT, NULL);
    gtk_window_set_default_size(GTK_WINDOW(dialog), 380, 350);
    GtkWidget *area = gtk_dialog_get_content_area(GTK_DIALOG(dialog));
    theme_dialog(app, area);
    append(area, label("System instruction", "name"));
    append(area, label("Leave blank to use “You are Fyodor.”", "muted"));
    GtkWidget *entry = text_view("output");
    set_contents(entry, chat->thread->instruction);
    GtkWidget *input = scroll(entry);
    gtk_widget_add_css_class(input, "prompt");
    gtk_widget_set_size_request(input, -1, 77);
    append(area, input);
    GtkWidget *error = label("Use at most 32,768 characters.", "notice");
    gtk_widget_set_visible(error, FALSE);
    append(area, error);
    append(area, label("Prompt format", "name"));
    const char *formats[] = {"Auto (Gemma 4 or plain)", "Plain roles", "Gemma 4", "ChatML", "Llama 3", NULL};
    GtkWidget *format = gtk_drop_down_new_from_strings(formats);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(format), (guint)chat->thread->format);
    append(area, format);
    g_object_set_data(G_OBJECT(dialog), "entry", entry);
    g_object_set_data(G_OBJECT(dialog), "format", format);
    g_object_set_data(G_OBJECT(dialog), "error", error);
    g_signal_connect(dialog, "response", G_CALLBACK(system_response), app);
    gtk_window_present(GTK_WINDOW(dialog));
}

static void read_file(Workspace *app, GFile *file)
{
    Chat *chat = app->chat_state;
    GFileInputStream *stream = g_file_read(file, NULL, NULL);
    if (!stream) {
        status(chat, "Cannot open the selected file.");
        return;
    }
    char *json = g_malloc(CHAT_IMPORT_MAX + 1);
    gsize bytes = 0;
    gboolean ok = g_input_stream_read_all(G_INPUT_STREAM(stream), json, CHAT_IMPORT_MAX + 1, &bytes, NULL, NULL);
    g_object_unref(stream);
    ChatThread *t = ok ? chat_import_json(&chat->book, json, bytes) : NULL;
    g_free(json);
    if (!t) {
        status(chat, bytes > CHAT_IMPORT_MAX ? "Import files must be 4 MiB or smaller." : "Invalid conversation JSON.");
        return;
    }
    select_thread(app, t, TRUE);
}

static void write_file(Chat *chat, GFile *file)
{
    char *basename = g_file_get_basename(file);
    gboolean valid = basename && strlen(basename) > 5 && !g_ascii_strcasecmp(basename + strlen(basename) - 5, ".json");
    g_free(basename);
    if (!valid) {
        status(chat, "Use a .json file for chat exports.");
        return;
    }
    char *json = chat_export_json(&chat->book, chat->thread);
    gboolean ok = json && g_file_replace_contents(file, json, strlen(json), NULL, FALSE, G_FILE_CREATE_PRIVATE,
                                                   NULL, NULL, NULL);
    g_free(json);
    status(chat, ok ? "Conversation exported." : "Could not write the selected file.");
}

static void file_response(GtkNativeDialog *dialog, int response, Workspace *app)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        GtkFileChooser *chooser = GTK_FILE_CHOOSER(dialog);
        GFile *file = gtk_file_chooser_get_file(chooser);
        if (file && g_file_is_native(file)) {
            if (gtk_file_chooser_get_action(chooser) == GTK_FILE_CHOOSER_ACTION_OPEN) read_file(app, file);
            else write_file(app->chat_state, file);
        } else status(app->chat_state, "Choose a local file.");
        g_clear_object(&file);
    }
    g_object_unref(dialog);
}

static void file_clicked(GtkWidget *source, Workspace *app)
{
    Chat *chat = app->chat_state;
    gtk_popover_popdown(GTK_POPOVER(chat->popover));
    gboolean save = g_object_get_data(G_OBJECT(source), "save") != NULL;
    if (!save && !chat_flush(app)) return;
    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(save ? "Export conversation" : "Import conversation",
        app->window, save ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN,
        save ? "Export" : "Import", "Cancel");
    GtkFileFilter *filter = gtk_file_filter_new();
    gtk_file_filter_set_name(filter, "Chat JSON");
    gtk_file_filter_add_suffix(filter, "json");
    if (g_object_is_floating(filter)) g_object_ref_sink(filter);
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(dialog), filter);
    g_object_unref(filter);
    if (save) gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(dialog), "fyodor-chat.json");
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);
    g_signal_connect(dialog, "response", G_CALLBACK(file_response), app);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

static void confirm_response(GtkDialog *dialog, int response, Workspace *app)
{
    const char *action = g_object_get_data(G_OBJECT(dialog), "action");
    gtk_window_destroy(GTK_WINDOW(dialog));
    if (response != GTK_RESPONSE_ACCEPT) return;
    Chat *chat = app->chat_state;
    ChatThread *t = chat->thread;
    if (!strcmp(action, "Clear")) {
        g_ptr_array_set_size(t->messages, 0);
        t->modified_messages = TRUE;
        chat->dirty = TRUE;
        render(app);
        if (chat_flush(app)) status(chat, "Messages cleared.");
    } else if (!strcmp(action, "Delete")) {
        if (!t->id || chat_book_delete(&chat->book, t))
            select_thread(app, chat_thread_new(), FALSE);
        else status(chat, "Cannot delete. Reopen this chat to check its latest revision.");
    } else {
        ChatThread *fresh = t->id ? chat_book_load(&chat->book, t->id) : NULL;
        select_thread(app, fresh ? fresh : chat_thread_new(), FALSE);
    }
}

static void confirm(GtkWidget *source, Workspace *app)
{
    Chat *chat = app->chat_state;
    gtk_popover_popdown(GTK_POPOVER(chat->popover));
    const char *action = g_object_get_data(G_OBJECT(source), "action");
    if (strcmp(action, "Discard") && !chat_flush(app)) return;
    const char *question = !strcmp(action, "Clear") ? "Clear all messages in this chat?" :
        !strcmp(action, "Delete") ? "Permanently delete this conversation?" : "Discard unsaved chat changes?";
    GtkWidget *dialog = gtk_message_dialog_new(app->window, GTK_DIALOG_MODAL, GTK_MESSAGE_QUESTION,
                                               GTK_BUTTONS_NONE, "%s", question);
    gtk_dialog_add_buttons(GTK_DIALOG(dialog), "Cancel", GTK_RESPONSE_CANCEL, action, GTK_RESPONSE_ACCEPT, NULL);
    gtk_dialog_set_default_response(GTK_DIALOG(dialog), GTK_RESPONSE_CANCEL);
    g_object_set_data(G_OBJECT(dialog), "action", (gpointer)action);
    g_signal_connect(dialog, "response", G_CALLBACK(confirm_response), app);
    gtk_window_present(GTK_WINDOW(dialog));
}

static GtkWidget *more_actions(Workspace *app)
{
    Chat *chat = app->chat_state;
    GtkWidget *menu = gtk_menu_button_new();
    gtk_menu_button_set_label(GTK_MENU_BUTTON(menu), "More");
    chat->popover = gtk_popover_new();
    GtkWidget *items = box(GTK_ORIENTATION_VERTICAL, 2, NULL);
    append(items, button("Import JSON", "flat", G_CALLBACK(file_clicked), app));
    GtkWidget *export = button("Export JSON", "flat", G_CALLBACK(file_clicked), app);
    g_object_set_data(G_OBJECT(export), "save", GINT_TO_POINTER(1));
    append(items, export);
    GtkWidget *clear = button("Clear messages", "flat", G_CALLBACK(confirm), app);
    g_object_set_data(G_OBJECT(clear), "action", "Clear");
    append(items, clear);
    GtkWidget *remove = button("Delete chat", "flat", G_CALLBACK(confirm), app);
    g_object_set_data(G_OBJECT(remove), "action", "Delete");
    append(items, remove);
    gtk_popover_set_child(GTK_POPOVER(chat->popover), items);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(menu), chat->popover);
    return menu;
}

GtkWidget *build_chat(Workspace *app)
{
    Chat *chat = g_new0(Chat, 1);
    if (!chat_book_open(&chat->book, app->path, app->scope)) {
        g_free(chat);
        GtkWidget *error = label("Could not open chat history. Check the workspace folder and permissions.", "notice");
        gtk_label_set_wrap(GTK_LABEL(error), TRUE);
        return error;
    }
    app->chat_state = chat;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, "playground");
    GtkWidget *header = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    chat->history = button("History", NULL, G_CALLBACK(history_clicked), app);
    append(header, chat->history);
    chat->title = gtk_entry_new();
    gtk_editable_set_width_chars(GTK_EDITABLE(chat->title), 4);
    gtk_entry_set_max_length(GTK_ENTRY(chat->title), 160);
    gtk_entry_set_placeholder_text(GTK_ENTRY(chat->title), "New chat");
    gtk_widget_set_tooltip_text(chat->title, "Rename this conversation");
    gtk_widget_set_hexpand(chat->title, TRUE);
    gtk_widget_add_css_class(chat->title, "search");
    append(header, chat->title);
    chat->create = button("+ New", NULL, G_CALLBACK(new_clicked), app);
    gtk_widget_set_tooltip_text(chat->create, "New conversation");
    append(header, chat->create);
    chat->actions = more_actions(app);
    append(header, chat->actions);
    append(page, header);
    chat->messages = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    chat->scroll = scroll(chat->messages);
    append(page, chat->scroll);
    chat->status = line("", "muted");
    append(page, chat->status);
    chat->recover = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(chat->recover, button("Save a copy", NULL, G_CALLBACK(save_copy), app));
    GtkWidget *discard = button("Discard", NULL, G_CALLBACK(confirm), app);
    g_object_set_data(G_OBJECT(discard), "action", "Discard");
    append(chat->recover, discard);
    append(page, chat->recover);

    GtkWidget *composer = box(GTK_ORIENTATION_VERTICAL, 7, "prompt");
    gtk_widget_add_css_class(composer, "composer");
    chat->composer = text_view("output");
    GtkWidget *overlay = gtk_overlay_new();
    GtkWidget *entry = scroll(chat->composer);
    gtk_widget_set_vexpand(entry, FALSE);
    gtk_scrolled_window_set_min_content_height(GTK_SCROLLED_WINDOW(entry), 48);
    gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(entry), 108);
    gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(entry), TRUE);
    gtk_overlay_set_child(GTK_OVERLAY(overlay), entry);
    chat->placeholder = label("Message Fyodor…", "muted");
    gtk_widget_set_valign(chat->placeholder, GTK_ALIGN_START);
    gtk_widget_set_can_target(chat->placeholder, FALSE);
    gtk_overlay_add_overlay(GTK_OVERLAY(overlay), chat->placeholder);
    append(composer, overlay);
    GtkWidget *tools = box(GTK_ORIENTATION_HORIZONTAL, 2, NULL);
    chat->system = small_button("System", G_CALLBACK(system_clicked), app);
    gtk_widget_set_tooltip_text(chat->system, "System instruction and prompt format");
    append(tools, chat->system);
    append(tools, small_button("Inference", G_CALLBACK(inference), app));
    GtkWidget *model = small_button("", G_CALLBACK(open_models), app);
    gtk_widget_set_hexpand(model, TRUE);
    chat->model = line("", "muted");
    gtk_label_set_ellipsize(GTK_LABEL(chat->model), PANGO_ELLIPSIZE_MIDDLE);
    gtk_button_set_child(GTK_BUTTON(model), chat->model);
    append(tools, model);
    chat->send = button("Send", "primary", G_CALLBACK(send_clicked), app);
    append(tools, chat->send);
    append(composer, tools);
    append(page, composer);
    g_signal_connect(chat->title, "changed", G_CALLBACK(changed), app);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(chat->composer)), "changed", G_CALLBACK(changed), app);
    GtkEventController *keys = gtk_event_controller_key_new();
    gtk_event_controller_set_propagation_phase(keys, GTK_PHASE_CAPTURE);
    g_signal_connect(keys, "key-pressed", G_CALLBACK(composer_key), app);
    gtk_widget_add_controller(chat->composer, keys);

    GPtrArray *items = chat_book_list(&chat->book);
    ChatThread *latest = NULL;
    if (items && items->len) {
        ChatSummary *item = g_ptr_array_index(items, 0);
        latest = chat_book_load(&chat->book, item->id);
    }
    select_thread(app, latest ? latest : chat_thread_new(), FALSE);
    if (!items || (items->len && !latest)) status(chat, "Could not restore the latest chat.");
    if (items) g_ptr_array_unref(items);
    return page;
}

void chat_cleanup(Workspace *app)
{
    Chat *chat = app->chat_state;
    if (!chat) return;
    remove_timer(&chat->scroll_idle);
    remove_timer(&chat->autosave);
    char *temporary = app->testing ? g_strdup(chat->book.path) : NULL;
    chat_book_close(&chat->book);
    if (temporary) {
        g_remove(temporary);
        g_free(temporary);
    }
    chat_thread_free(chat->thread);
    g_free(chat);
    app->chat_state = NULL;
}

static gboolean code_test(Workspace *app)
{
    const char *example = "const s = \"<b>雪</b>\"; // 123\nreturn 2.5e-4;";
    PangoAttrList *attrs = code_attributes(example, code_language("TypeScript"), FALSE);
    if (!attrs) return FALSE;
    GSList *tokens = pango_attr_list_get_attributes(attrs);
    gboolean ok = g_slist_length(tokens) == 5;
    for (GSList *item = tokens; item; item = item->next) pango_attribute_destroy(item->data);
    g_slist_free(tokens);
    pango_attr_list_unref(attrs);
    GtkWidget *card = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    g_object_ref_sink(card);
    char *text = g_strconcat("\x60\x60\x60ts\r\n", example, "\r\n\x60\x60\x60", NULL);
    message_body(card, app, text);
    GtkWidget *block = gtk_widget_get_first_child(card);
    GtkWidget *body = gtk_widget_get_last_child(block);
    GtkWidget *copy = gtk_widget_get_last_child(gtk_widget_get_first_child(block));
    const char *original = g_object_get_data(G_OBJECT(copy), "code");
    ok = ok && GTK_IS_LABEL(body) && !gtk_label_get_use_markup(GTK_LABEL(body)) &&
        gtk_label_get_selectable(GTK_LABEL(body)) && gtk_label_get_wrap(GTK_LABEL(body)) &&
        !strcmp(gtk_label_get_text(GTK_LABEL(body)), example) && gtk_widget_get_focusable(copy) &&
        original && g_str_has_prefix(original, example) && g_str_has_suffix(original, "\r\n");
    g_free(text);
    g_object_unref(card);
    return ok;
}

gboolean chat_test(Workspace *app)
{
    Chat *chat = app->chat_state;
    if (!app->testing || !chat || !code_test(app)) return FALSE;
    const char sample[] = "{\"title\":\"Field notes\",\"draft\":\"한글\",\"messages\":["
        "{\"role\":\"user\",\"text\":\"Test\"},{\"role\":\"assistant\",\"text\":\"<b>Hello</b>\","
        "\"tokens\":2,\"seconds\":0.5,\"stopped\":true}]}";
    const char invalid[] = "{\"messages\":[{\"role\":\"system\",\"text\":\"bad\"}]}";
    ChatThread *t = chat_import_json(&chat->book, sample, sizeof(sample) - 1);
    if (!t || t->messages->len != 2) { chat_thread_free(t); return FALSE; }
    select_thread(app, t, TRUE);
    char *json = chat_export_json(&chat->book, t);
    ChatThread *copy = json ? chat_import_json(&chat->book, json, strlen(json)) : NULL;
    ChatThread *bad = chat_import_json(&chat->book, invalid, sizeof(invalid) - 1);
    ChatThread *stale = chat_book_load(&chat->book, t->id);
    ChatThread *branch = chat_branch(t, 0);
    char *prompt = chat_prompt(t, "gemma4");
    gboolean ok = copy && !bad && stale && branch && !branch->messages->len && !strcmp(branch->draft, "Test") &&
        !strcmp(copy->draft, "한글") && strstr(prompt, "<|turn>model\n<b>Hello</b>") &&
        g_str_has_suffix(prompt, "<|turn>model\n<|channel>thought\n<channel|>");
    ChatBook other = {0};
    const char *different = strcmp(app->scope, "other_scope") ? "other_scope" : "second_scope";
    if (ok && chat_book_open(&other, app->path, different)) {
        ChatThread *unexpected = chat_book_load(&other, t->id);
        ok = !unexpected;
        chat_thread_free(unexpected);
        chat_book_close(&other);
    } else ok = FALSE;
    gtk_editable_set_text(GTK_EDITABLE(chat->title), "Edited title");
    ok = ok && chat_flush(app) && !chat_book_save(&chat->book, stale) &&
         !chat_book_delete(&chat->book, stale) && chat_book_delete(&chat->book, t);
    chat_thread_free(copy);
    chat_thread_free(stale);
    chat_thread_free(branch);
    chat_thread_free(bad);
    g_free(prompt);
    g_free(json);
    chat_new(app);
    return ok;
}

gboolean chat_start_test(Workspace *app, PromptDone after)
{
    Chat *chat = app->chat_state;
    if (!app->testing || !chat || !app->model_path || app->run || app->loading) return FALSE;
    chat_new(app);
    /* The generated fixture holds 32 tokens. Exercise ordinary defaults on
     * larger user-supplied test models. */
    size_t n = 0, limit = 0;
    char error[256];
    for (size_t i = 0; i < app->models.count; ++i) {
        const nya_model *m = &app->models.models[i];
        if (!g_strcmp0(m->path, app->model_path))
            nya_generation_prompt_info(m, "Hello", &n, &limit, error, sizeof(error));
    }
    if (limit < 96) {
        chat->thread->format = CHAT_PLAIN;
        g_free(chat->thread->instruction);
        chat->thread->instruction = g_strdup("A");
    }
    set_contents(chat->composer, limit < 96 ? "B" : "Tell me a story.");
    chat->test_after = after;
    chat_send(app);
    if (!chat->pending) chat->test_after = NULL;
    return chat->pending;
}
