#include "gui.h"
#include "fyodor_generate.h"
#include <sqlite3.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    gboolean filtered, has_parent;
    fyodor_resource_ref parent;
    GtkWidget *folder, *move, *files;
    guint count_timer;
    gboolean accepted;
    fyodor_uuid principal, receipt;
    fyodor_resource_ref accepted_ref;
    uint64_t accepted_revision;
} Library;

static Library *library(Workspace *app)
{
    return g_object_get_data(G_OBJECT(app->list), "library");
}

static void free_library(gpointer data)
{
    Library *state = data;
    if (state->count_timer) g_source_remove(state->count_timer);
    g_free(state);
}

static guint words(const char *text)
{
    gboolean in_word = FALSE;
    guint n = 0;
    for (const char *p = text; *p; p = g_utf8_next_char(p)) {
        gboolean next = !g_unichar_isspace(g_utf8_get_char(p));
        if (next && !in_word) ++n;
        in_word = next;
    }
    return n;
}

static gboolean update_count(gpointer data)
{
    Workspace *app = data;
    library(app)->count_timer = 0;
    char *body = contents(app->body);
    guint n = words(body);
    int count = gtk_text_buffer_get_char_count(gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->body)));
    char *summary = g_strdup_printf("%u word%s  ·  %d character%s", n, n == 1 ? "" : "s", count, count == 1 ? "" : "s");
    gtk_label_set_text(GTK_LABEL(app->summary), summary);
    gtk_widget_set_tooltip_text(app->summary, summary);
    g_free(summary);
    g_free(body);
    return G_SOURCE_REMOVE;
}

static void describe(Workspace *app)
{
    if (!app->dirty) {
        gtk_widget_set_visible(app->history, TRUE);
        gtk_widget_set_visible(app->save_copy, FALSE);
    }
    const char *type = fyodor_resource_kind_name(app->current.ref.kind);
    char *kind = g_ascii_strup(type, -1);
    gtk_label_set_text(GTK_LABEL(app->kind), kind);
    g_free(kind);
    char *status = app->dirty ? g_strdup("Unsaved changes") :
        app->current.revision ? g_strdup_printf("Revision %" G_GUINT64_FORMAT, (guint64)app->current.revision)
                              : g_strdup("New draft");
    gtk_label_set_text(GTK_LABEL(app->status), status);
    g_free(status);
    gtk_widget_set_sensitive(app->save, app->dirty);
    gtk_widget_set_sensitive(app->history, !app->dirty && app->current.revision);
    Library *state = library(app);
    gtk_widget_set_sensitive(state->move, !app->dirty && app->current.revision);
    gtk_widget_set_visible(app->discard, app->dirty);
    int count = gtk_text_buffer_get_char_count(gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->body)));
    gtk_widget_set_visible(app->placeholder, count == 0);
    /* Avoid rescanning large manuscripts on every keystroke. */
    if (state->count_timer) g_source_remove(state->count_timer);
    if (app->dirty && count > 4096) state->count_timer = g_timeout_add(180, update_count, app);
    else update_count(app);
}

static void changed(GObject *source, Workspace *app)
{
    (void)source;
    if (app->updating) return;
    app->dirty = TRUE;
    describe(app);
}

static gboolean may_replace(Workspace *app)
{
    show_page(app, TRUE);
    if (!app->dirty) return TRUE;
    notice(app, "Save or discard your changes before opening another item.");
    return FALSE;
}

static void highlight(Workspace *app)
{
    for (GtkWidget *row = gtk_widget_get_first_child(app->list); row; row = gtk_widget_get_next_sibling(row)) {
        const fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(row), "ref");
        if (ref && app->current.revision && fyodor_resource_equal(ref, &app->current.ref))
            gtk_widget_add_css_class(row, "selected");
        else gtk_widget_remove_css_class(row, "selected");
    }
}

static void populate(Workspace *app, const char *title, const char *body, gboolean dirty)
{
    library(app)->accepted = FALSE;
    app->updating = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(app->title), title);
    set_contents(app->body, body);
    app->updating = FALSE;
    app->dirty = dirty;
    describe(app);
    highlight(app);
    gtk_widget_grab_focus(*title ? app->body : app->title);
}

static gboolean start_draft(Workspace *app, fyodor_resource_kind kind, const char *title, const char *body)
{
    if (!may_replace(app)) return FALSE;
    fyodor_resource_ref ref = { .kind = kind };
    if (fyodor_uuid_generate(&ref.id) != FYODOR_RESOURCE_OK) {
        notice(app, "Unable to allocate an identifier.");
        return FALSE;
    }
    /* Capture membership when the draft opens. Browsing a different folder
     * while editing must not change the destination of a later Save. */
    Library *state = library(app);
    char *metadata = NULL;
    if (state->has_parent) {
        char uri[FYODOR_RESOURCE_URI_CAPACITY];
        if (fyodor_resource_format(&state->parent, uri, sizeof(uri)) != FYODOR_RESOURCE_OK) return FALSE;
        const gulong capacity = sizeof(uri) + 32;
        metadata = malloc(capacity); /* owned by fyodor_resource_record_free */
        if (!metadata) { notice(app, "Unable to allocate folder information."); return FALSE; }
        g_snprintf(metadata, capacity, "{\"writing_parent\":\"%s\"}", uri);
    }
    fyodor_resource_record_free(&app->current);
    app->current.ref = ref;
    app->current.metadata = metadata;
    populate(app, title, body, *title || *body);
    return TRUE;
}

void new_item(Workspace *app, fyodor_resource_kind kind)
{
    start_draft(app, kind, "", "");
}

static void create(GtkWidget *source, Workspace *app)
{
    new_item(app, source == app->new_note ? FYODOR_RESOURCE_NOTE : FYODOR_RESOURCE_DOCUMENT);
}

static fyodor_store_result open_item(Workspace *app, const fyodor_resource_ref *ref)
{
    fyodor_resource_record record = {0};
    fyodor_store_result result = fyodor_store_get(app->store, app->scope, ref, 0, &record);
    if (result != FYODOR_STORE_OK) {
        notice(app, "Could not open this item. Refresh the library and try again.");
        return result;
    }
    fyodor_resource_record_free(&app->current);
    app->current = record;
    populate(app, record.title, record.content, FALSE);
    return FYODOR_STORE_OK;
}

static void activate(GtkListBox *list, GtkListBoxRow *row, Workspace *app)
{
    (void)list;
    const fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(row), "ref");
    if (ref && may_replace(app)) open_item(app, ref);
}

static void select_folder(Workspace *app, gboolean filtered, const fyodor_resource_ref *parent, const char *title)
{
    Library *state = library(app);
    state->filtered = filtered;
    state->has_parent = parent != NULL;
    if (parent) state->parent = *parent;
    const char *name = !filtered ? "All writing" : !parent ? "Unfiled" : title && *title ? title : "Untitled project";
    gtk_label_set_text(GTK_LABEL(state->folder), name);
    gtk_widget_set_tooltip_text(state->folder, name);
    gtk_editable_set_text(GTK_EDITABLE(app->search), "");
    refresh(app);
}

static void enter_folder(GtkWidget *source, Workspace *app)
{
    GtkWidget *row = gtk_widget_get_ancestor(source, GTK_TYPE_LIST_BOX_ROW);
    const fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(row), "ref");
    if (ref) select_folder(app, TRUE, ref, gtk_widget_get_tooltip_text(source));
}

static void add_row(Workspace *app, const fyodor_resource_summary *item)
{
    GtkWidget *row = gtk_list_box_row_new();
    g_object_set_data_full(G_OBJECT(row), "ref", g_memdup2(&item->ref, sizeof(item->ref)), g_free);
    GtkWidget *lines = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    GtkWidget *name = label(*item->title ? item->title : "Untitled", "name");
    gtk_label_set_ellipsize(GTK_LABEL(name), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(name), 19);
    gtk_widget_set_tooltip_text(name, item->title);
    append(lines, name);
    GDateTime *time = g_date_time_new_from_unix_local(item->modified_ms / 1000);
    char *date = time ? g_date_time_format(time, "%b %e") : g_strdup("");
    char *detail = g_strdup_printf("%s   ·   %s", fyodor_resource_kind_name(item->ref.kind), date);
    detail[0] = g_ascii_toupper(detail[0]);
    append(lines, label(detail, "muted"));
    g_free(detail);
    g_free(date);
    if (time) g_date_time_unref(time);
    if (item->ref.kind == FYODOR_RESOURCE_PROJECT) {
        GtkWidget *group = box(GTK_ORIENTATION_HORIZONTAL, 2, NULL);
        gtk_widget_set_hexpand(lines, TRUE);
        append(group, lines);
        GtkWidget *open = button("Open", "flat", G_CALLBACK(enter_folder), app);
        gtk_widget_add_css_class(open, "compact-row");
        gtk_widget_set_tooltip_text(open, item->title);
        append(group, open);
        gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(row), group);
    } else gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(row), lines);
    gtk_list_box_append(GTK_LIST_BOX(app->list), row);
}

/* Each click reads bounded pages. Keep a canonical cursor even if a whole
 * batch fails to match a filter, so sparse results can still be reached. */
static void more(GtkWidget *source, Workspace *app)
{
    (void)source;
    Library *state = library(app);
    char *query = g_utf8_casefold(gtk_editable_get_text(GTK_EDITABLE(app->search)), -1);
    size_t shown = 0;
    for (int page = 0; page < 10 && shown < 40; ++page) {
        fyodor_resource_summary *items = NULL;
        size_t count = 0;
        const char *after = *app->after ? app->after : NULL;
        fyodor_store_result result = state->filtered ?
            fyodor_store_list_folder(app->store, app->scope, state->has_parent ? &state->parent : NULL,
                                     after, 40, &items, &count) :
            fyodor_store_list_writing(app->store, app->scope, after, 40, &items, &count);
        if (result != FYODOR_STORE_OK) {
            notice(app, "Could not read the library. Try refreshing it.");
            break;
        }
        for (size_t i = 0; i < count; ++i) {
            char *title = g_utf8_casefold(items[i].title, -1);
            if (strstr(title, query) || strstr(fyodor_resource_kind_name(items[i].ref.kind), query)) {
                add_row(app, &items[i]);
                ++shown;
            }
            g_free(title);
        }
        if (count == 40) fyodor_resource_format(&items[count - 1].ref, app->after, sizeof(app->after));
        else *app->after = '\0';
        fyodor_resource_summaries_free(items, count);
        if (!*app->after) break;
    }
    gtk_widget_set_visible(app->more, *app->after != '\0');
    gtk_label_set_text(GTK_LABEL(app->empty), *query ?
        (*app->after ? "No matches on this page" : "No matching titles or types") :
        state->filtered ? "This folder is empty." : "Saved notes and documents\nwill appear here.");
    g_free(query);
    highlight(app);
}

void refresh(Workspace *app)
{
    GtkListBoxRow *row;
    while ((row = gtk_list_box_get_row_at_index(GTK_LIST_BOX(app->list), 0)))
        gtk_list_box_remove(GTK_LIST_BOX(app->list), GTK_WIDGET(row));
    *app->after = '\0';
    more(NULL, app);
}

static void reload(GtkWidget *source, Workspace *app)
{
    (void)source;
    refresh(app);
}

void save_item(Workspace *app)
{
    const char *title = gtk_editable_get_text(GTK_EDITABLE(app->title));
    if (!*title || strlen(title) > 1024) {
        notice(app, "Give this draft a title of up to 1,024 UTF-8 bytes.");
        gtk_widget_grab_focus(app->title);
        return;
    }
    char *body = contents(app->body);
    fyodor_resource_record *r = &app->current;
    fyodor_resource_input input = {r->ref, app->scope, title, body,
        r->metadata ? r->metadata : "{}", r->provenance ? r->provenance : "{}"};
    uint64_t revision = 0;
    Library *state = library(app);
    gboolean accepted = state->accepted && state->accepted_revision == r->revision &&
                        fyodor_resource_equal(&state->accepted_ref, &r->ref);
    fyodor_store_result result = accepted ?
        fyodor_writing_save(app->store, &state->principal, app->scope, &r->ref, r->revision,
                            &state->receipt, title, body, &revision) :
        fyodor_store_put(app->store, &input, r->revision, &revision);
    g_free(body);
    if (result != FYODOR_STORE_OK) {
        gboolean conflict = result == FYODOR_STORE_CONFLICT || result == FYODOR_STORE_NOT_FOUND ||
                            result == FYODOR_STORE_DENIED;
        gtk_widget_set_visible(app->history, !conflict);
        gtk_widget_set_visible(app->save_copy, conflict);
        notice(app, result == FYODOR_STORE_DENIED ?
            "Receipt access changed. Restore source access in Context or save a separate note." : conflict ?
            "This item changed elsewhere. Save a copy as a new note or discard to reload." :
            result == FYODOR_STORE_INVALID ? "Check the title and the 1 MiB text limit." :
            "Save failed. Your draft is still open.");
        return;
    }
    /* The native service adds the receipt to provenance. Keep that exact
     * revision for subsequent ordinary edits, including its new metadata. */
    fyodor_resource_record saved = {0};
    if (fyodor_store_get(app->store, app->scope, &r->ref, revision, &saved) == FYODOR_STORE_OK) {
        fyodor_resource_record_free(r);
        *r = saved;
    } else if (!accepted) r->revision = revision;
    else {
        notice(app, "Saved, but the updated provenance could not be loaded. Reopen this item before editing.");
        return;
    }
    state->accepted = FALSE;
    app->dirty = FALSE;
    notice(app, "");
    describe(app);
    refresh(app);
}

static void save_copy(GtkWidget *source, Workspace *app)
{
    (void)source;
    fyodor_resource_record original = app->current;
    fyodor_resource_record note = { .ref.kind = FYODOR_RESOURCE_NOTE };
    if (fyodor_uuid_generate(&note.ref.id) != FYODOR_RESOURCE_OK) {
        notice(app, "Unable to allocate an identifier.");
        return;
    }
    /* Keep the conflicting identity until a new, text-only note is durable. */
    app->current = note;
    save_item(app);
    if (app->dirty) app->current = original;
    else fyodor_resource_record_free(&original);
}

static void save_clicked(GtkWidget *source, Workspace *app)
{
    (void)source;
    save_item(app);
}

static void discard_response(GtkDialog *dialog, int response, Workspace *app)
{
    gtk_window_destroy(GTK_WINDOW(dialog));
    if (response != GTK_RESPONSE_ACCEPT) return;
    notice(app, "");
    if (!app->current.revision) populate(app, "", "", FALSE);
    else if (open_item(app, &app->current.ref) == FYODOR_STORE_NOT_FOUND) {
        app->dirty = FALSE;
        new_item(app, FYODOR_RESOURCE_NOTE);
        refresh(app);
    }
}

static void discard(GtkWidget *source, Workspace *app)
{
    (void)source;
    GtkWidget *dialog = gtk_message_dialog_new(app->window, GTK_DIALOG_MODAL, GTK_MESSAGE_QUESTION,
        GTK_BUTTONS_NONE, "%s", "Discard changes to this draft?");
    gtk_dialog_add_buttons(GTK_DIALOG(dialog), "Keep editing", GTK_RESPONSE_CANCEL,
                           "Discard changes", GTK_RESPONSE_ACCEPT, NULL);
    gtk_dialog_set_default_response(GTK_DIALOG(dialog), GTK_RESPONSE_CANCEL);
    g_signal_connect(dialog, "response", G_CALLBACK(discard_response), app);
    gtk_window_present(GTK_WINDOW(dialog));
}

typedef struct {
    Workspace *app;
    GtkWidget *dialog, *title, *body;
    fyodor_resource_record preview;
} History;

static void free_history(gpointer data)
{
    History *history = data;
    fyodor_resource_record_free(&history->preview);
    g_free(history);
}

static void preview(GtkSpinButton *number, History *history)
{
    Workspace *app = history->app;
    uint64_t revision = (uint64_t)gtk_spin_button_get_value(number);
    fyodor_resource_record_free(&history->preview);
    gboolean ok = fyodor_store_get(app->store, app->scope, &app->current.ref, revision,
                                   &history->preview) == FYODOR_STORE_OK;
    gtk_label_set_text(GTK_LABEL(history->title), ok ? history->preview.title : "Revision unavailable");
    set_contents(history->body, ok ? history->preview.content : "");
    gtk_dialog_set_response_sensitive(GTK_DIALOG(history->dialog), GTK_RESPONSE_ACCEPT,
                                      ok && revision != app->current.revision);
}

static void restore(GtkDialog *dialog, int response, History *history)
{
    if (response == GTK_RESPONSE_ACCEPT && history->preview.revision) {
        populate(history->app, history->preview.title, history->preview.content, TRUE);
        notice(history->app, "Earlier text copied into the editor. Save to create a revision.");
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void show_history(GtkWidget *source, Workspace *app)
{
    (void)source;
    History *history = g_new0(History, 1);
    history->app = app;
    history->dialog = gtk_dialog_new_with_buttons("Revision history", app->window, GTK_DIALOG_MODAL,
        "Close", GTK_RESPONSE_CANCEL, "Copy to editor", GTK_RESPONSE_ACCEPT, NULL);
    g_object_set_data_full(G_OBJECT(history->dialog), "history", history, free_history);
    gtk_window_set_default_size(GTK_WINDOW(history->dialog), 590, 450);
    GtkWidget *area = gtk_dialog_get_content_area(GTK_DIALOG(history->dialog));
    gtk_widget_add_css_class(area, "fyodor");
    if (gtk_widget_has_css_class(app->root, "dark")) gtk_widget_add_css_class(area, "dark");
    gtk_widget_add_css_class(area, "dialog");
    gtk_box_set_spacing(GTK_BOX(area), 12);
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 12, NULL);
    append(bar, label("Revision", "muted"));
    GtkWidget *number = gtk_spin_button_new_with_range(1, (double)app->current.revision, 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(number), (double)app->current.revision);
    append(bar, number);
    append(area, bar);
    history->title = label("", "heading");
    gtk_label_set_ellipsize(GTK_LABEL(history->title), PANGO_ELLIPSIZE_END);
    append(area, history->title);
    history->body = text_view("prose");
    gtk_text_view_set_editable(GTK_TEXT_VIEW(history->body), FALSE);
    append(area, scroll(history->body));
    g_signal_connect(number, "value-changed", G_CALLBACK(preview), history);
    g_signal_connect(history->dialog, "response", G_CALLBACK(restore), history);
    preview(GTK_SPIN_BUTTON(number), history);
    gtk_window_present(GTK_WINDOW(history->dialog));
}

static gboolean move_item(Workspace *app, const fyodor_resource_ref *folder)
{
    if (app->dirty || !app->current.revision) {
        notice(app, "Save or discard changes before moving an item.");
        return FALSE;
    }
    uint64_t revision;
    fyodor_resource_ref ref = app->current.ref;
    fyodor_store_result result = fyodor_store_move_writing(app->store, app->scope, &ref, app->current.revision,
                                                         folder, &revision);
    if (result != FYODOR_STORE_OK) {
        notice(app, result == FYODOR_STORE_CONFLICT || result == FYODOR_STORE_NOT_FOUND ?
               "This item or folder changed elsewhere. Reopen it before moving." :
               result == FYODOR_STORE_INVALID ? "Choose a valid project outside this folder’s descendants." :
               "Move failed. Your original item is unchanged.");
        return FALSE;
    }
    /* Re-read the complete record, including membership and untouched
     * metadata. Keeping only the new revision would undo the move on save. */
    if (open_item(app, &ref) == FYODOR_STORE_OK)
        notice(app, "Moved. Switch the library folder to browse the new location.");
    else notice(app, "Moved. Reopen the item before editing to get its new revision.");
    refresh(app);
    return TRUE;
}

typedef struct {
    Workspace *app;
    GtkWidget *dialog, *list, *more;
    gboolean moving;
    char after[FYODOR_RESOURCE_URI_CAPACITY];
} FolderPicker;

static void pick_folder(GtkListBox *list, GtkListBoxRow *row, FolderPicker *picker)
{
    (void)list;
    const fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(row), "ref");
    const char *title = g_object_get_data(G_OBJECT(row), "title");
    if (picker->moving) move_item(picker->app, ref);
    else select_folder(picker->app, !g_object_get_data(G_OBJECT(row), "all"), ref, title);
    gtk_window_destroy(GTK_WINDOW(picker->dialog));
}

static void folder_row(FolderPicker *picker, const char *title, const fyodor_resource_ref *ref, gboolean all)
{
    GtkWidget *row = gtk_list_box_row_new();
    GtkWidget *group = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    gtk_widget_set_margin_top(group, 9);
    gtk_widget_set_margin_bottom(group, 9);
    GtkWidget *name = label(*title ? title : "Untitled project", "name");
    gtk_label_set_ellipsize(GTK_LABEL(name), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(name), 1);
    gtk_widget_set_hexpand(name, TRUE);
    append(group, name);
    if (ref) {
        char uri[FYODOR_RESOURCE_URI_CAPACITY];
        if (fyodor_resource_format(ref, uri, sizeof(uri)) == FYODOR_RESOURCE_OK) {
            gtk_widget_set_tooltip_text(row, uri);
            append(group, label(uri + strlen(uri) - 8, "muted"));
        }
        g_object_set_data_full(G_OBJECT(row), "ref", g_memdup2(ref, sizeof(*ref)), g_free);
    }
    g_object_set_data_full(G_OBJECT(row), "title", g_strdup(title), g_free);
    g_object_set_data(G_OBJECT(row), "all", GINT_TO_POINTER(all));
    gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(row), group);
    gtk_list_box_append(GTK_LIST_BOX(picker->list), row);
}

static void more_folders(GtkWidget *source, FolderPicker *picker)
{
    (void)source;
    Workspace *app = picker->app;
    fyodor_resource_summary *items = NULL;
    size_t count = 0;
    if (fyodor_store_list_projects(app->store, app->scope, *picker->after ? picker->after : NULL,
                                    40, &items, &count) != FYODOR_STORE_OK) {
        gtk_button_set_label(GTK_BUTTON(picker->more), "Could not read projects. Retry");
        gtk_widget_set_visible(picker->more, TRUE);
        return;
    }
    gtk_button_set_label(GTK_BUTTON(picker->more), "Load more projects");
    for (size_t i = 0; i < count; ++i) {
        if (picker->moving && fyodor_resource_equal(&items[i].ref, &app->current.ref)) continue;
        folder_row(picker, items[i].title, &items[i].ref, FALSE);
    }
    if (count == 40) fyodor_resource_format(&items[count - 1].ref, picker->after, sizeof(picker->after));
    gtk_widget_set_visible(picker->more, count == 40);
    fyodor_resource_summaries_free(items, count);
}

static void close_picker(GtkDialog *dialog, int response, gpointer data)
{
    (void)response;
    (void)data;
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void folders(GtkWidget *source, Workspace *app)
{
    Library *state = library(app);
    gtk_popover_popdown(GTK_POPOVER(state->files));
    FolderPicker *picker = g_new0(FolderPicker, 1);
    picker->app = app;
    picker->moving = source == state->move;
    picker->dialog = gtk_dialog_new_with_buttons(picker->moving ? "Move to folder" : "Browse folders",
        app->window, GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT, "Cancel", GTK_RESPONSE_CANCEL, NULL);
    gtk_window_set_default_size(GTK_WINDOW(picker->dialog), 380, 425);
    g_object_set_data_full(G_OBJECT(picker->dialog), "picker", picker, g_free);
    GtkWidget *area = gtk_dialog_get_content_area(GTK_DIALOG(picker->dialog));
    gtk_widget_add_css_class(area, "fyodor");
    if (gtk_widget_has_css_class(app->root, "dark")) gtk_widget_add_css_class(area, "dark");
    gtk_widget_add_css_class(area, "dialog");
    gtk_box_set_spacing(GTK_BOX(area), 9);
    append(area, label(picker->moving ? "Choose a destination" : "Project folders", "section"));
    picker->list = gtk_list_box_new();
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(picker->list), GTK_SELECTION_NONE);
    append(area, scroll(picker->list));
    if (!picker->moving) folder_row(picker, "All writing", NULL, TRUE);
    folder_row(picker, "Unfiled", NULL, FALSE);
    picker->more = button("Load more projects", NULL, NULL, app);
    append(area, picker->more);
    g_signal_connect(picker->more, "clicked", G_CALLBACK(more_folders), picker);
    g_signal_connect(picker->list, "row-activated", G_CALLBACK(pick_folder), picker);
    g_signal_connect(picker->dialog, "response", G_CALLBACK(close_picker), NULL);
    more_folders(NULL, picker);
    gtk_window_present(GTK_WINDOW(picker->dialog));
}

static gboolean text_name(const char *name)
{
    const char *suffix = name ? strrchr(name, '.') : NULL;
    return suffix && (!g_ascii_strcasecmp(suffix, ".md") || !g_ascii_strcasecmp(suffix, ".markdown") ||
                      !g_ascii_strcasecmp(suffix, ".txt"));
}

static char *file_name(const char *title, const char *extension)
{
    char *name = g_utf8_substring(title, 0, MIN(100, g_utf8_strlen(title, -1)));
    for (char *p = name; *p; ++p)
        if (strchr("<>:\"/\\|?*", *p) || g_ascii_iscntrl(*p)) *p = '_';
    gsize end = strlen(name);
    while (end && (name[end - 1] == '.' || name[end - 1] == ' ')) name[--end] = 0;
    gboolean reserved = g_regex_match_simple("^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\\.|$)", name, G_REGEX_CASELESS, 0);
    char *path = g_strconcat(reserved ? "Writing-" : "", *name ? name : "Untitled", extension, NULL);
    g_free(name);
    return path;
}

static gboolean import_text(Workspace *app, GFile *file, const char *name)
{
    if (!text_name(name) || !may_replace(app)) return FALSE;
    GFileInputStream *stream = g_file_read(file, NULL, NULL);
    if (!stream) { notice(app, "Could not open the selected file."); return FALSE; }
    char *bytes = g_malloc(FYODOR_STORE_CONTENT_LIMIT + 1u);
    gsize size = 0;
    gboolean ok = g_input_stream_read_all(G_INPUT_STREAM(stream), bytes, FYODOR_STORE_CONTENT_LIMIT + 1u,
                                            &size, NULL, NULL);
    g_object_unref(stream);
    if (!ok || size > FYODOR_STORE_CONTENT_LIMIT || !g_utf8_validate(bytes, (gssize)size, NULL)) {
        notice(app, "Choose UTF-8 text up to 1 MiB without null characters.");
        g_free(bytes);
        return FALSE;
    }
    bytes[size] = 0;
    const char *body = g_str_has_prefix(bytes, "\xef\xbb\xbf") ? bytes + 3 : bytes;
    char *title = g_strstrip(g_strndup(name, (gsize)(strrchr(name, '.') - name)));
    for (char *p = title; *p; ++p) if (g_ascii_iscntrl(*p)) *p = '_';
    char *bounded = g_utf8_substring(title, 0, MIN(256, g_utf8_strlen(title, -1)));
    ok = start_draft(app, FYODOR_RESOURCE_DOCUMENT, *bounded ? bounded : "Untitled", body);
    if (ok) notice(app, "Imported as a new document. Save to keep it in your library.");
    g_free(title);
    g_free(bounded);
    g_free(bytes);
    return ok;
}

static gboolean export_text(Workspace *app, GFile *file)
{
    char *body = contents(app->body);
    GFile *store = g_file_new_for_path(app->path);
    gboolean ok = !g_file_equal(file, store) && g_file_replace_contents(file, body, strlen(body),
        NULL, FALSE, G_FILE_CREATE_PRIVATE, NULL, NULL, NULL);
    g_object_unref(store);
    g_free(body);
    notice(app, ok ? "Exported the current text." : "Could not export to the selected file.");
    return ok;
}

static void file_response(GtkNativeDialog *dialog, int response, Workspace *app)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        GtkFileChooser *chooser = GTK_FILE_CHOOSER(dialog);
        GFile *file = gtk_file_chooser_get_file(chooser);
        char *name = file ? g_file_get_basename(file) : NULL;
        if (!file || !g_file_is_native(file) || !text_name(name)) notice(app, "Choose a local .md, .markdown or .txt file.");
        else if (gtk_file_chooser_get_action(chooser) == GTK_FILE_CHOOSER_ACTION_OPEN) import_text(app, file, name);
        else export_text(app, file);
        g_free(name);
        g_clear_object(&file);
    }
    g_object_unref(dialog);
}

static void choose_file(GtkWidget *source, Workspace *app)
{
    gtk_popover_popdown(GTK_POPOVER(library(app)->files));
    const char *extension = g_object_get_data(G_OBJECT(source), "extension");
    if (!extension && !may_replace(app)) return;
    GtkFileChooserNative *chooser = gtk_file_chooser_native_new(extension ? "Export current draft" : "Import as new document",
        app->window, extension ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN,
        extension ? "Export" : "Import", "Cancel");
    GtkFileFilter *filter = gtk_file_filter_new();
    if (g_object_is_floating(filter)) g_object_ref_sink(filter);
    gtk_file_filter_set_name(filter, "Markdown and plain text");
    gtk_file_filter_add_suffix(filter, "md");
    gtk_file_filter_add_suffix(filter, "markdown");
    gtk_file_filter_add_suffix(filter, "txt");
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(chooser), filter);
    g_object_unref(filter);
    if (extension) {
        char *name = file_name(gtk_editable_get_text(GTK_EDITABLE(app->title)), extension);
        gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(chooser), name);
        g_free(name);
    }
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(chooser), TRUE);
    g_signal_connect(chooser, "response", G_CALLBACK(file_response), app);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(chooser));
}

static void create_kind(GtkWidget *source, Workspace *app)
{
    gtk_popover_popdown(GTK_POPOVER(library(app)->files));
    new_item(app, (fyodor_resource_kind)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "kind")));
}

#include "writing.h"

static GtkWidget *file_menu(Workspace *app)
{
    Library *state = library(app);
    GtkWidget *menu = gtk_menu_button_new();
    gtk_menu_button_set_label(GTK_MENU_BUTTON(menu), "File");
    state->files = gtk_popover_new();
    GtkWidget *items = box(GTK_ORIENTATION_VERTICAL, 3, NULL);
    GtkWidget *project = button("New project folder", "flat", G_CALLBACK(create_kind), app);
    g_object_set_data(G_OBJECT(project), "kind", GINT_TO_POINTER(FYODOR_RESOURCE_PROJECT));
    append(items, project);
    GtkWidget *character = button("New character", "flat", G_CALLBACK(create_kind), app);
    g_object_set_data(G_OBJECT(character), "kind", GINT_TO_POINTER(FYODOR_RESOURCE_CHARACTER));
    append(items, character);
    state->move = button("Move to folder", "flat", G_CALLBACK(folders), app);
    gtk_widget_set_tooltip_text(state->move, "Save changes before moving");
    append(items, state->move);
    append(items, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL));
    append(items, button("Import Markdown or text", "flat", G_CALLBACK(choose_file), app));
    GtkWidget *markdown = button("Export Markdown", "flat", G_CALLBACK(choose_file), app);
    g_object_set_data(G_OBJECT(markdown), "extension", ".md");
    append(items, markdown);
    GtkWidget *text = button("Export plain text", "flat", G_CALLBACK(choose_file), app);
    g_object_set_data(G_OBJECT(text), "extension", ".txt");
    append(items, text);
    gtk_popover_set_child(GTK_POPOVER(state->files), items);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(menu), state->files);
    return menu;
}

gboolean edit_resource(Workspace *app, const fyodor_resource_ref *ref)
{
    return may_replace(app) && open_item(app, ref) == FYODOR_STORE_OK;
}

void build_library(Workspace *app)
{
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    app->new_note = button("+ Note", "primary", G_CALLBACK(create), app);
    gtk_widget_set_tooltip_text(app->new_note, "New note  •  Ctrl+N");
    append(actions, app->new_note);
    append(actions, button("+ Document", NULL, G_CALLBACK(create), app));
    gtk_widget_set_hexpand(app->new_note, TRUE);
    append(app->rail, actions);
    app->search = gtk_search_entry_new();
    gtk_widget_add_css_class(app->search, "search");
    g_object_set(app->search, "placeholder-text", "Search library", NULL);
    append(app->rail, app->search);
    Library *state = g_new0(Library, 1);
    GtkWidget *header = button("", "flat", G_CALLBACK(folders), app);
    GtkWidget *folder_line = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(folder_line, gtk_image_new_from_icon_name("folder-symbolic"));
    state->folder = label("All writing", "name");
    gtk_widget_set_hexpand(state->folder, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(state->folder), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(state->folder), 1);
    append(folder_line, state->folder);
    append(folder_line, gtk_image_new_from_icon_name("pan-down-symbolic"));
    gtk_button_set_child(GTK_BUTTON(header), folder_line);
    gtk_widget_set_tooltip_text(header, "Browse project folders");
    append(app->rail, header);
    app->list = gtk_list_box_new();
    g_object_set_data_full(G_OBJECT(app->list), "library", state, free_library);
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(app->list), GTK_SELECTION_NONE);
    app->empty = label("", "empty");
    gtk_label_set_wrap(GTK_LABEL(app->empty), TRUE);
    gtk_widget_set_valign(app->empty, GTK_ALIGN_START);
    gtk_list_box_set_placeholder(GTK_LIST_BOX(app->list), app->empty);
    append(app->rail, scroll(app->list));
    app->more = button("Load more", NULL, G_CALLBACK(more), app);
    append(app->rail, app->more);
    GtkWidget *foot = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    GtkWidget *scope = label(app->scope, "muted");
    gtk_widget_set_tooltip_text(scope, app->path);
    gtk_label_set_ellipsize(GTK_LABEL(scope), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(scope), 12);
    gtk_widget_set_hexpand(scope, TRUE);
    append(foot, scope);
    append(foot, button("Refresh", "flat", G_CALLBACK(reload), app));
    append(app->rail, foot);
    g_signal_connect(app->list, "row-activated", G_CALLBACK(activate), app);
    g_signal_connect(app->search, "search-changed", G_CALLBACK(reload), app);

    app->editor = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    app->editor_box = box(GTK_ORIENTATION_VERTICAL, 15, "page");
    append(app->editor, app->editor_box);
    GtkWidget *line = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    app->kind = label("", "type");
    app->status = label("", "muted");
    gtk_label_set_ellipsize(GTK_LABEL(app->status), PANGO_ELLIPSIZE_END);
    gtk_widget_set_hexpand(app->status, TRUE);
    append(line, app->kind);
    append(line, app->status);
    append(line, file_menu(app));
    app->history = button("History", "flat", G_CALLBACK(show_history), app);
    append(line, app->history);
    app->save_copy = button("Save a copy", NULL, G_CALLBACK(save_copy), app);
    append(line, app->save_copy);
    append(app->editor_box, line);
    app->title = gtk_entry_new();
    gtk_editable_set_width_chars(GTK_EDITABLE(app->title), 4);
    gtk_entry_set_placeholder_text(GTK_ENTRY(app->title), "Untitled");
    gtk_widget_add_css_class(app->title, "heading");
    append(app->editor_box, app->title);
    GtkWidget *overlay = gtk_overlay_new();
    app->body = text_view("prose");
    app->placeholder = label("Start writing…", "hint");
    gtk_widget_set_can_target(app->placeholder, FALSE);
    gtk_widget_set_valign(app->placeholder, GTK_ALIGN_START);
    gtk_overlay_set_child(GTK_OVERLAY(overlay), scroll(app->body));
    gtk_overlay_add_overlay(GTK_OVERLAY(overlay), app->placeholder);
    append(app->editor_box, overlay);
    GtkWidget *footer = box(GTK_ORIENTATION_HORIZONTAL, 8, "footer");
    app->summary = label("", "muted");
    gtk_label_set_ellipsize(GTK_LABEL(app->summary), PANGO_ELLIPSIZE_END);
    gtk_widget_set_hexpand(app->summary, TRUE);
    append(footer, app->summary);
    GtkWidget *creative = button("Write", NULL, G_CALLBACK(writing_dialog), app);
    gtk_widget_set_tooltip_text(creative, "Generate, rewrite or continue saved text with a local model");
    append(footer, creative);
    app->discard = button("Discard", "flat", G_CALLBACK(discard), app);
    append(footer, app->discard);
    app->save = button("Save", "primary", G_CALLBACK(save_clicked), app);
    gtk_widget_set_tooltip_text(app->save, "Save a revision  •  Ctrl+S");
    append(footer, app->save);
    append(app->editor, footer);
    g_signal_connect(app->title, "changed", G_CALLBACK(changed), app);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->body)), "changed", G_CALLBACK(changed), app);
}

/* Exercise real editor signals and compare-and-swap in the isolated test store. */
gboolean library_test(Workspace *app)
{
    gtk_editable_set_text(GTK_EDITABLE(app->title), "Field notes");
    set_contents(app->body, "Draft 1");
    save_item(app);
    if (app->dirty || app->current.revision != 1) return FALSE;
    set_contents(app->body, "Draft 2");
    save_item(app);
    if (app->dirty || app->current.revision != 2) return FALSE;
    fyodor_resource_ref ref = app->current.ref;
    new_item(app, FYODOR_RESOURCE_DOCUMENT);
    open_item(app, &ref);
    if (!app->current.content || strcmp(app->current.content, "Draft 2")) return FALSE;
    fyodor_resource_input input = {ref, app->scope, "External edit", "Newer", "{}", "{}"};
    uint64_t revision;
    if (fyodor_store_put(app->store, &input, 2, &revision) != FYODOR_STORE_OK) return FALSE;
    set_contents(app->body, "Keep this draft");
    save_item(app);
    char *draft = contents(app->body);
    gboolean ok = app->dirty && !strcmp(draft, "Keep this draft") && app->current.revision == 2;
    g_free(draft);
    if (!ok || !gtk_widget_get_visible(app->save_copy)) return FALSE;
    save_copy(NULL, app);
    if (app->dirty || app->current.revision != 1 || fyodor_resource_equal(&ref, &app->current.ref)) return FALSE;
    if (open_item(app, &ref) != FYODOR_STORE_OK || strcmp(app->current.content, "Newer")) return FALSE;
    gtk_editable_set_text(GTK_EDITABLE(app->search), "EXTERNAL");
    refresh(app);
    if (!gtk_list_box_get_row_at_index(GTK_LIST_BOX(app->list), 0) ||
        gtk_list_box_get_row_at_index(GTK_LIST_BOX(app->list), 1)) return FALSE;
    if (words("  First\n한글\t🙂  ") != 3 || words("") != 0 || !text_name("Draft.MD") || text_name("Draft.db")) return FALSE;
    char *name = file_name("nul", ".md");
    ok = !strcmp(name, "Writing-nul.md");
    g_free(name);
    if (!ok || !start_draft(app, FYODOR_RESOURCE_PROJECT, "First project", "Background")) return FALSE;
    save_item(app);
    if (app->dirty || app->current.revision != 1) return FALSE;
    fyodor_resource_ref project = app->current.ref;
    select_folder(app, TRUE, &project, "First project");
    if (!start_draft(app, FYODOR_RESOURCE_DOCUMENT, "Chapter", "First words")) return FALSE;
    save_item(app);
    if (app->dirty || !gtk_list_box_get_row_at_index(GTK_LIST_BOX(app->list), 0)) return FALSE;
    fyodor_resource_ref document = app->current.ref;
    if (!move_item(app, NULL) || app->current.revision != 2 ||
        gtk_list_box_get_row_at_index(GTK_LIST_BOX(app->list), 0)) return FALSE;
    set_contents(app->body, "Updated text");
    if (move_item(app, &project)) return FALSE;
    save_item(app);
    if (app->dirty || gtk_list_box_get_row_at_index(GTK_LIST_BOX(app->list), 0)) return FALSE;
    if (fyodor_store_move_writing(app->store, app->scope, &document, 3, &project, &revision) != FYODOR_STORE_OK ||
        move_item(app, NULL) || app->current.revision != 3) return FALSE;
    if (open_item(app, &document) != FYODOR_STORE_OK || strcmp(app->current.content, "Updated text")) return FALSE;
    select_folder(app, FALSE, NULL, NULL);
    notice(app, "");
    return writing_test(app);
}
