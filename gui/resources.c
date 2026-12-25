#include "resources.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

enum { HISTORY_PAGE = 25, LINE_LIMIT = 20000, CELL_LIMIT = 250000, DISPLAY_LIMIT = 1000 };

typedef struct {
    Workspace *app;
    gboolean explore, dirty, updating;
    GtkWidget *status, *list, *next, *kind, *editor, *title, *body, *id, *details, *summary;
    GtkWidget *save, *saved, *writing, *lore, *world, *parent, *remove, *confirm;
    GtkWidget *history, *versions, *older, *inspection, *comparison, *titles, *counts;
    GtkWidget *diff, *changes, *saved_text, *restore;
    fyodor_resource_record snapshot;
    uint64_t before, version_ids[HISTORY_PAGE];
    guint version_count, diff_timer;
    gboolean selecting;
    GtkFileChooserNative *dialog;
    fyodor_resource_ref ref, world_ref;
    uint64_t revision;
    char after[FYODOR_RESOURCE_URI_CAPACITY];
    gboolean inside_world;
} Browser;

static const fyodor_resource_kind kinds[] = {
    FYODOR_RESOURCE_DOCUMENT, FYODOR_RESOURCE_NOTE, FYODOR_RESOURCE_CHARACTER, FYODOR_RESOURCE_PROJECT
};

GtkWidget *resource_label(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(widget), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(widget), PANGO_WRAP_WORD_CHAR);
    gtk_widget_set_hexpand(widget, TRUE);
    return widget;
}

/* Model IDs and paths can be much wider than their forms. Preserve the full
 * string in the model, tooltip and accessible label, including UTF-8 names. */
static void choice_setup(GtkSignalListItemFactory *factory, GtkListItem *item, gpointer data)
{
    (void)factory;
    GtkWidget *name = label("", NULL);
    gtk_widget_set_hexpand(name, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(name), PANGO_ELLIPSIZE_MIDDLE);
    gtk_label_set_max_width_chars(GTK_LABEL(name), GPOINTER_TO_INT(data));
    gtk_list_item_set_child(item, name);
}

static void choice_bind(GtkSignalListItemFactory *factory, GtkListItem *item, gpointer data)
{
    (void)factory;
    (void)data;
    GtkWidget *name = gtk_list_item_get_child(item);
    const char *text = gtk_string_object_get_string(GTK_STRING_OBJECT(gtk_list_item_get_item(item)));
    gtk_label_set_text(GTK_LABEL(name), text);
    gtk_widget_set_tooltip_text(name, text);
}

void fit_string_dropdown(GtkWidget *menu, int max_chars)
{
    GtkListItemFactory *factory = gtk_signal_list_item_factory_new();
    g_signal_connect(factory, "setup", G_CALLBACK(choice_setup), GINT_TO_POINTER(max_chars));
    g_signal_connect(factory, "bind", G_CALLBACK(choice_bind), NULL);
    gtk_drop_down_set_factory(GTK_DROP_DOWN(menu), factory);
    g_object_unref(factory);
}

GtkWidget *resource_scroll(GtkWidget *child, int height)
{
    GtkWidget *pane = scroll(child);
    gtk_widget_set_vexpand(pane, FALSE);
    if (GTK_IS_TEXT_VIEW(child)) gtk_widget_set_size_request(pane, -1, height);
    else {
        gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(pane), height);
        gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(pane), TRUE);
    }
    return pane;
}

static gboolean reflow(gpointer data)
{
    GtkWidget *columns = data;
    GtkWidget *view = gtk_widget_get_ancestor(columns, GTK_TYPE_SCROLLED_WINDOW);
    if (!view) return G_SOURCE_REMOVE;
    int width = gtk_widget_get_width(view);
    gboolean wide = width >= GPOINTER_TO_INT(g_object_get_data(G_OBJECT(columns), "breakpoint"));
    gtk_orientable_set_orientation(GTK_ORIENTABLE(columns), wide ? GTK_ORIENTATION_HORIZONTAL : GTK_ORIENTATION_VERTICAL);
    gtk_box_set_homogeneous(GTK_BOX(columns), wide);
    return G_SOURCE_REMOVE;
}

static void resize_columns(GtkAdjustment *viewport, GtkWidget *columns)
{
    gboolean wide = gtk_adjustment_get_page_size(viewport) >=
        GPOINTER_TO_INT(g_object_get_data(G_OBJECT(columns), "breakpoint"));
    if (wide != gtk_box_get_homogeneous(GTK_BOX(columns)))
        g_idle_add_full(G_PRIORITY_HIGH_IDLE, reflow, g_object_ref(columns), g_object_unref);
}

GtkWidget *resource_page(GtkWidget *body, GtkWidget *columns)
{
    return responsive_page(body, columns, 760);
}

GtkWidget *responsive_page(GtkWidget *body, GtkWidget *columns, int breakpoint)
{
    g_object_set_data(G_OBJECT(columns), "breakpoint", GINT_TO_POINTER(breakpoint));
    GtkWidget *page = scroll(body);
    /* Do not propagate the wide layout's minimum width to the window before
     * receiving the next viewport size and stacking the columns. */
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(page), GTK_POLICY_EXTERNAL, GTK_POLICY_AUTOMATIC);
    g_signal_connect_object(gtk_scrolled_window_get_hadjustment(GTK_SCROLLED_WINDOW(page)),
        "changed", G_CALLBACK(resize_columns), columns, 0);
    return page;
}

const char *resource_kind_title(fyodor_resource_kind kind)
{
    switch (kind) {
    case FYODOR_RESOURCE_WORLD_LORE: return "World lore";
    case FYODOR_RESOURCE_WORLD_SAVE: return "World save";
    case FYODOR_RESOURCE_AGENT_RUN: return "Agent run";
    case FYODOR_RESOURCE_WORLD: return "World";
    case FYODOR_RESOURCE_DOCUMENT: return "Document";
    case FYODOR_RESOURCE_PROJECT: return "Project";
    case FYODOR_RESOURCE_NOTE: return "Note";
    case FYODOR_RESOURCE_CHARACTER: return "Character";
    case FYODOR_RESOURCE_WORKFLOW: return "Workflow";
    case FYODOR_RESOURCE_AGENT: return "Agent";
    case FYODOR_RESOURCE_MODEL: return "Model";
    case FYODOR_RESOURCE_DATASET: return "Dataset";
    case FYODOR_RESOURCE_NODE: return "Node";
    case FYODOR_RESOURCE_EVALUATION: return "Evaluation";
    default: return "Resource";
    }
}

void resource_clear(GtkWidget *list)
{
    GtkWidget *item;
    while ((item = gtk_widget_get_first_child(list))) gtk_box_remove(GTK_BOX(list), item);
}

void resource_fit_list(GtkWidget *list)
{
    GtkScrolledWindow *pane = GTK_SCROLLED_WINDOW(gtk_widget_get_ancestor(list, GTK_TYPE_SCROLLED_WINDOW));
    int height = 0;
    gtk_widget_measure(list, GTK_ORIENTATION_VERTICAL, 260, NULL, &height, NULL, NULL);
    gtk_scrolled_window_set_min_content_height(pane, MIN(height, gtk_scrolled_window_get_max_content_height(pane)));
}

void resource_message(GtkWidget *status, const char *message)
{
    char *valid = g_utf8_make_valid(message ? message : "", -1);
    gtk_label_set_text(GTK_LABEL(status), valid);
    gtk_widget_set_visible(status, *valid != '\0');
    g_free(valid);
}

const char *resource_error(fyodor_store_result status)
{
    switch (status) {
    case FYODOR_STORE_DENIED: return "Access denied. Check the identity and source permissions.";
    case FYODOR_STORE_NOT_FOUND: return "The resource or its parent is no longer available.";
    case FYODOR_STORE_CONFLICT: return "Revision conflict. Reload to see the current version.";
    case FYODOR_STORE_INVALID: return "Check the resource format, title and 1 MiB text limit.";
    case FYODOR_STORE_BUSY: return "The workspace is busy. Try again.";
    default: return "Could not access the local workspace.";
    }
}

static GtkWidget *control(Browser *b, const char *title, const char *style, GCallback action)
{
    GtkWidget *item = button(title, style, NULL, NULL);
    g_signal_connect(item, "clicked", action, b);
    return item;
}

static gboolean can_replace(Browser *b)
{
    if (b->dirty) resource_message(b->status, "Save or discard the current draft first.");
    return !b->dirty;
}

static void actions(Browser *b)
{
    gtk_widget_set_sensitive(b->save, b->dirty);
    gtk_widget_set_visible(b->saved, !b->dirty && b->revision > 0);
    gtk_widget_set_visible(b->history, b->revision > 0);
    gtk_widget_set_visible(b->confirm, FALSE);
    gboolean writable = FALSE;
    for (gsize i = 0; i < G_N_ELEMENTS(kinds); ++i)
        if (kinds[i] == b->ref.kind) writable = TRUE;
    gtk_widget_set_visible(b->writing, writable);
    gtk_widget_set_visible(b->lore, b->ref.kind == FYODOR_RESOURCE_WORLD);
    char *summary = b->revision ?
        g_strdup_printf("%s  ·  Revision %" PRIu64 "%s", resource_kind_title(b->ref.kind), b->revision,
            b->dirty ? "  ·  Unsaved" : "") : g_strdup_printf("%s  ·  New draft", resource_kind_title(b->ref.kind));
    resource_message(b->summary, summary);
    g_free(summary);
}

/* The editor and the selected saved revision have independent lifetimes.
 * Diffing is read-only, even when the live head advanced in another window. */
typedef struct {
    const char *text;
    guint before, after;
    gboolean context;
} Change;

static guint line_count(const char *text)
{
    guint count = *text ? 1u : 0u;
    for (; *text && count <= LINE_LIMIT; ++text) if (*text == '\n') ++count;
    return count;
}

static void diff_line(GtkTextBuffer *buffer, const char *prefix, const char *content, const char *style)
{
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(buffer, &end);
    char *line = g_strconcat(prefix, content, "\n", NULL);
    if (style) gtk_text_buffer_insert_with_tags_by_name(buffer, &end, line, -1, style, NULL);
    else gtk_text_buffer_insert(buffer, &end, line, -1);
    g_free(line);
}

static void compare_lines(Browser *b, const char *before, const char *after)
{
    gtk_widget_set_visible(b->changes, FALSE);
    set_contents(b->diff, "");
    if (!after || strlen(before) > FYODOR_STORE_CONTENT_LIMIT || strlen(after) > FYODOR_STORE_CONTENT_LIMIT) {
        resource_message(b->counts, "Comparison limited to 1 MiB per text. Inspect the saved text below.");
        return;
    }
    guint n = line_count(before), m = line_count(after);
    if (n > LINE_LIMIT || m > LINE_LIMIT) {
        resource_message(b->counts, "Comparison limited to 20,000 lines per text. Inspect the saved text below.");
        return;
    }
    if (!strcmp(before, after)) {
        resource_message(b->counts, "Text unchanged.");
        return;
    }
    char **a = g_strsplit(before, "\n", -1), **z = g_strsplit(after, "\n", -1);
    guint lead = 0, tail = 0;
    while (lead < MIN(n, m) && !strcmp(a[lead], z[lead])) ++lead;
    while (tail < MIN(n, m) - lead && !strcmp(a[n - 1 - tail], z[m - 1 - tail])) ++tail;
    guint old = n - lead - tail, fresh = m - lead - tail;
    if (old * fresh > CELL_LIMIT) {
        resource_message(b->counts, "Changed region too large for a detailed comparison. Inspect the saved text below.");
        g_strfreev(a);
        g_strfreev(z);
        return;
    }

    /* Bounded longest common subsequence. Prefer deletions when tied, which
     * puts the old text ahead of its replacement in the unified view. */
    guint width = fresh + 1;
    guint16 *lcs = g_new0(guint16, (old + 1) * width);
    for (guint i = old; i-- > 0;) {
        for (guint j = fresh; j-- > 0;) {
            guint p = i * width + j;
            lcs[p] = !strcmp(a[lead + i], z[lead + j]) ? (guint16)(1 + lcs[p + width + 1])
                                                        : MAX(lcs[p + width], lcs[p + 1]);
        }
    }
    Change *rows = g_new0(Change, n + m);
    guint total = 0, added = 0, removed = 0;
    for (guint i = 0; i < lead; ++i) rows[total++] = (Change){a[i], i + 1, i + 1, FALSE};
    guint i = 0, j = 0;
    while (i < old || j < fresh) {
        guint p = i * width + j;
        if (i < old && j < fresh && !strcmp(a[lead + i], z[lead + j])) {
            rows[total++] = (Change){a[lead + i], lead + i + 1, lead + j + 1, FALSE};
            ++i;
            ++j;
        } else if (i < old && (j == fresh || lcs[p + width] >= lcs[p + 1])) {
            rows[total++] = (Change){a[lead + i], lead + i + 1, 0, FALSE};
            ++i;
            ++removed;
        } else {
            rows[total++] = (Change){z[lead + j], 0, lead + j + 1, FALSE};
            ++j;
            ++added;
        }
    }
    g_free(lcs);
    for (guint k = 0; k < tail; ++k)
        rows[total++] = (Change){a[n - tail + k], n - tail + k + 1, m - tail + k + 1, FALSE};
    for (guint k = 0; k < total; ++k) {
        if (rows[k].before && rows[k].after) continue;
        for (guint l = k > 3 ? k - 3 : 0; l < MIN(total, k + 4); ++l) rows[l].context = TRUE;
    }
    guint visible = 0;
    for (guint k = 0; k < total; ++k)
        if (rows[k].context || !k || rows[k - 1].context) ++visible;
    char *summary = g_strdup_printf("%u added  ·  %u removed%s", added, removed,
                                  visible > DISPLAY_LIMIT ? "  ·  Over 1,000 comparison lines. Inspect the saved text below." : "");
    resource_message(b->counts, summary);
    g_free(summary);
    if (visible <= DISPLAY_LIMIT) {
        GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(b->diff));
        diff_line(buffer, "", "  Old   New    Changes", NULL);
        for (guint k = 0; k < total;) {
            char prefix[72];
            Change row = rows[k];
            if (!row.context) {
                guint start = k;
                while (k < total && !rows[k].context) ++k;
                g_snprintf(prefix, sizeof(prefix), "  ⋯   %u unchanged lines", k - start);
                diff_line(buffer, prefix, "", NULL);
                continue;
            }
            if (!row.before) g_snprintf(prefix, sizeof(prefix), "      %5u  + ", row.after);
            else if (!row.after) g_snprintf(prefix, sizeof(prefix), "%5u        − ", row.before);
            else g_snprintf(prefix, sizeof(prefix), "%5u %5u    ", row.before, row.after);
            /* Keep CRLF visible as a distinct operation from LF. A literal
             * carriage return would break the numbered display in GTK. */
            GString *line = g_string_new(NULL);
            if (!*row.text || !strcmp(row.text, "\r")) g_string_append(line, "(empty line)");
            for (const char *ch = row.text; *ch; ++ch) {
                if (*ch == '\r') g_string_append(line, " [CR]");
                else g_string_append_c(line, *ch);
            }
            diff_line(buffer, prefix, line->str, !row.before ? "added" : !row.after ? "removed" : NULL);
            g_string_free(line, TRUE);
            ++k;
        }
        gtk_widget_set_visible(b->changes, TRUE);
    }
    g_free(rows);
    g_strfreev(a);
    g_strfreev(z);
}

static gboolean compare_editor(gpointer data)
{
    Browser *b = data;
    b->diff_timer = 0;
    if (!b->snapshot.revision) return G_SOURCE_REMOVE;
    fyodor_resource_record *saved = &b->snapshot;
    const char *current_title = gtk_editable_get_text(GTK_EDITABLE(b->title));
    char *target = b->dirty ? g_strdup("unsaved editor") : g_strdup_printf("revision %" PRIu64, b->revision);
    char *summary = g_strdup_printf("Revision %" PRIu64 " → %s", saved->revision, target);
    resource_message(b->comparison, summary);
    g_free(summary);
    g_free(target);
    if (gtk_entry_get_text_length(GTK_ENTRY(b->title)) > 1024) {
        resource_message(b->titles, "Editor title exceeds the 1,024-byte limit.");
    } else if (strcmp(saved->title, current_title)) {
        char *titles = g_strdup_printf("Saved title  ·  %s\nEditor title  ·  %s", saved->title, current_title);
        resource_message(b->titles, titles);
        g_free(titles);
    } else resource_message(b->titles, "Title unchanged.");
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(b->body));
    char *text = gtk_text_buffer_get_char_count(buffer) > (int)FYODOR_STORE_CONTENT_LIMIT ? NULL : contents(b->body);
    compare_lines(b, saved->content, text);
    g_free(text);
    gtk_widget_set_sensitive(b->restore, !b->dirty && b->revision > saved->revision);
    return G_SOURCE_REMOVE;
}

static void drop_snapshot(Browser *b)
{
    if (b->diff_timer) g_source_remove(b->diff_timer);
    b->diff_timer = 0;
    fyodor_resource_record_free(&b->snapshot);
    b->snapshot = (fyodor_resource_record){0};
}

static void inspect_revision(GtkWidget *widget, GParamSpec *spec, Browser *b)
{
    (void)widget;
    (void)spec;
    if (b->selecting) return;
    drop_snapshot(b);
    gtk_widget_set_visible(b->inspection, FALSE);
    guint index = gtk_drop_down_get_selected(GTK_DROP_DOWN(b->versions));
    if (index >= b->version_count) return;
    fyodor_store_result rc = fyodor_store_get(b->app->store, b->app->scope, &b->ref, b->version_ids[index], &b->snapshot);
    if (rc != FYODOR_STORE_OK || b->snapshot.deleted) {
        resource_message(b->status, rc == FYODOR_STORE_OK ? "This revision records a deletion." : resource_error(rc));
        drop_snapshot(b);
        return;
    }
    set_contents(b->saved_text, b->snapshot.content);
    compare_editor(b);
    gtk_widget_set_visible(b->inspection, TRUE);
}

static void load_history(GtkWidget *source, Browser *b)
{
    guint64 before = source == b->older ? b->before : 0;
    fyodor_revision_summary *items = NULL;
    size_t count = 0;
    fyodor_store_result rc = fyodor_store_history(b->app->store, b->app->scope, &b->ref, before, HISTORY_PAGE + 1, &items, &count);
    if (rc != FYODOR_STORE_OK) {
        resource_message(b->status, resource_error(rc));
        return;
    }
    guint index = 0;
    GtkStringList *versions = gtk_string_list_new(NULL);
    b->version_count = 0;
    for (size_t i = 0; i < MIN(count, HISTORY_PAGE); ++i) {
        b->before = items[i].revision;
        if (items[i].deleted) continue;
        b->version_ids[b->version_count++] = items[i].revision;
        GDateTime *date = g_date_time_new_from_unix_local(items[i].modified_ms / 1000);
        char *stamp = date ? g_date_time_format(date, "%d %b %Y  %H:%M") : NULL;
        char *name = g_strdup_printf("v%" PRIu64 "  ·  %s", items[i].revision, stamp ? stamp : "");
        gtk_string_list_append(versions, name);
        g_free(name);
        g_free(stamp);
        if (date) g_date_time_unref(date);
    }
    free(items);
    gtk_widget_set_sensitive(b->older, count > HISTORY_PAGE);
    if (!before && !b->dirty && b->version_count > 1 && b->version_ids[0] == b->revision) index = 1;
    b->selecting = TRUE;
    gtk_drop_down_set_model(GTK_DROP_DOWN(b->versions), G_LIST_MODEL(versions));
    if (b->version_count) gtk_drop_down_set_selected(GTK_DROP_DOWN(b->versions), index);
    g_object_unref(versions);
    b->selecting = FALSE;
    inspect_revision(NULL, NULL, b);
}

static void history_toggled(GtkExpander *self, GParamSpec *spec, Browser *b)
{
    (void)spec;
    if (gtk_expander_get_expanded(self)) load_history(NULL, b);
    else {
        drop_snapshot(b);
        gtk_widget_set_visible(b->inspection, FALSE);
        set_contents(b->saved_text, "");
        set_contents(b->diff, "");
    }
}

static void restore_draft(GtkWidget *source, Browser *b)
{
    (void)source;
    if (b->dirty || !b->snapshot.revision || b->snapshot.revision >= b->revision) return;
    /* Keep the observed head as the optimistic-lock revision. Only Save
     * creates a new revision. Current metadata and links are retained. */
    b->updating = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(b->title), b->snapshot.title);
    set_contents(b->body, b->snapshot.content);
    b->updating = FALSE;
    b->dirty = TRUE;
    actions(b);
    compare_editor(b);
    resource_message(b->status, "Restored title and text to a draft. Review and save to create a new revision.");
    gtk_widget_grab_focus(b->title);
}

static GtkWidget *history_panel(Browser *b)
{
    GtkWidget *toggle = b->history = gtk_expander_new("Revision history and comparison");
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    gtk_widget_set_margin_top(panel, 8);
    gtk_expander_set_child(GTK_EXPANDER(toggle), panel);
    append(panel, b->versions = gtk_drop_down_new(NULL, NULL));
    GtkWidget *paging = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(paging, control(b, "Latest", NULL, G_CALLBACK(load_history)));
    append(paging, b->older = control(b, "Older", NULL, G_CALLBACK(load_history)));
    append(panel, paging);
    GtkWidget *view = b->inspection = box(GTK_ORIENTATION_VERTICAL, 7, NULL);
    append(panel, view);
    append(view, b->comparison = resource_label("", "name"));
    append(view, b->titles = resource_label("", "muted"));
    append(view, b->counts = resource_label("", "type"));
    b->diff = text_view(NULL);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(b->diff), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(b->diff), TRUE);
    gtk_text_view_set_pixels_below_lines(GTK_TEXT_VIEW(b->diff), 1);
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(b->diff));
    gtk_text_buffer_create_tag(buffer, "added", "paragraph-background", "rgba(24,172,117,0.17)", NULL);
    gtk_text_buffer_create_tag(buffer, "removed", "paragraph-background", "rgba(223,75,66,0.17)", NULL);
    append(view, b->changes = resource_scroll(b->diff, 170));
    GtkWidget *original = gtk_expander_new("Inspect saved text");
    b->saved_text = text_view(NULL);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(b->saved_text), FALSE);
    gtk_expander_set_child(GTK_EXPANDER(original), resource_scroll(b->saved_text, 175));
    append(view, original);
    append(view, b->restore = control(b, "Restore title and text to draft", NULL, G_CALLBACK(restore_draft)));
    g_signal_connect(b->versions, "notify::selected", G_CALLBACK(inspect_revision), b);
    g_signal_connect(toggle, "notify::expanded", G_CALLBACK(history_toggled), b);
    return toggle;
}

static void edited(GObject *source, Browser *b)
{
    (void)source;
    if (b->updating) return;
    if (!b->dirty) {
        b->dirty = TRUE;
        actions(b);
    }
    if (b->snapshot.revision) {
        gtk_widget_set_sensitive(b->restore, FALSE);
        gtk_widget_set_visible(b->changes, FALSE);
        resource_message(b->counts, "Updating comparison…");
        if (b->diff_timer) g_source_remove(b->diff_timer);
        b->diff_timer = g_timeout_add(180, compare_editor, b);
    }
}

static void display(Browser *b, const fyodor_resource_ref *ref, const fyodor_resource_record *record)
{
    char uri[FYODOR_RESOURCE_URI_CAPACITY];
    if (fyodor_resource_format(ref, uri, sizeof(uri)) != FYODOR_RESOURCE_OK) return;
    gtk_expander_set_expanded(GTK_EXPANDER(b->history), FALSE);
    b->updating = TRUE;
    b->ref = *ref;
    b->revision = record ? record->revision : 0;
    b->dirty = !record;
    gtk_editable_set_text(GTK_EDITABLE(b->title), record ? record->title : "");
    set_contents(b->body, record ? record->content : "");
    resource_message(b->id, uri);
    if (record) {
        char *details = g_strdup_printf("Metadata\n%s\n\nProvenance\n%s", record->metadata, record->provenance);
        set_contents(b->details, details);
        g_free(details);
    } else set_contents(b->details, "");
    actions(b);
    gtk_widget_set_visible(b->editor, TRUE);
    b->updating = FALSE;
    resource_message(b->status, "");
}

static gboolean read_record(Browser *b, const fyodor_resource_ref *ref)
{
    fyodor_resource_record record = {0};
    fyodor_store_result rc = fyodor_store_get(b->app->store, b->app->scope, ref, 0, &record);
    if (rc != FYODOR_STORE_OK) {
        resource_message(b->status, resource_error(rc));
        return FALSE;
    }
    display(b, ref, &record);
    fyodor_resource_record_free(&record);
    return TRUE;
}

static void selected(GtkWidget *source, Browser *b)
{
    if (!can_replace(b)) return;
    const fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(source), "ref");
    if (read_record(b, ref)) gtk_widget_grab_focus(b->title);
}

static void add_row(Browser *b, const fyodor_resource_summary *item)
{
    GtkWidget *row = control(b, "", "flat", G_CALLBACK(selected));
    GtkWidget *description = box(GTK_ORIENTATION_VERTICAL, 3, NULL);
    GtkWidget *title = label(*item->title ? item->title : "Untitled", "name");
    gtk_label_set_ellipsize(GTK_LABEL(title), PANGO_ELLIPSIZE_END);
    gtk_widget_set_hexpand(title, TRUE);
    append(description, title);
    char *text = g_strdup_printf("%s  ·  revision %" PRIu64, resource_kind_title(item->ref.kind), item->revision);
    append(description, resource_label(text, "muted"));
    g_free(text);
    gtk_button_set_child(GTK_BUTTON(row), description);
    char uri[FYODOR_RESOURCE_URI_CAPACITY];
    fyodor_resource_format(&item->ref, uri, sizeof(uri));
    gtk_widget_set_tooltip_text(row, uri);
    fyodor_resource_ref *copy = g_new(fyodor_resource_ref, 1);
    *copy = item->ref;
    g_object_set_data_full(G_OBJECT(row), "ref", copy, g_free);
    append(b->list, row);
}

static void browse(Browser *b, gboolean next)
{
    Workspace *app = b->app;
    if (!next) *b->after = '\0';
    resource_clear(b->list);
    size_t added = 0;
    /* The store cursor is ordered by URI. Filter each page without skipping
     * unvisited rows, bounding work for sparse world/lore collections. */
    for (unsigned page = 0; page < 25; ++page) {
        fyodor_resource_summary *items = NULL;
        size_t count = 0;
        const char *cursor = *b->after ? b->after : NULL;
        fyodor_store_result rc = b->inside_world ?
            fyodor_store_list_lore(app->store, app->scope, cursor, 25, &items, &count) :
            fyodor_store_list(app->store, app->scope, cursor, 25, &items, &count);
        if (rc != FYODOR_STORE_OK) {
            resource_message(b->status, resource_error(rc));
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            const fyodor_resource_ref *ref = &items[i].ref;
            if (b->inside_world) {
                if (memcmp(&ref->parent_id, &b->world_ref.id, sizeof(ref->parent_id))) continue;
            } else if (b->explore && ref->kind != FYODOR_RESOURCE_WORLD) continue;
            add_row(b, &items[i]);
            ++added;
        }
        if (count < 25) *b->after = '\0';
        else fyodor_resource_format(&items[count-1].ref, b->after, sizeof(b->after));
        fyodor_resource_summaries_free(items, count);
        if (!*b->after || added >= 20) break;
    }
    gtk_widget_set_sensitive(b->next, *b->after != '\0');
    if (!added) append(b->list, resource_label(*b->after ? "No matches on this page." :
        next ? "End of results." : b->inside_world ? "Add lore to this world." :
        b->explore ? "Create a world to start collecting lore." : "No saved resources yet.", "empty"));
    resource_fit_list(b->list);
}

static void page_changed(GtkWidget *source, Browser *b)
{
    browse(b, source == b->next);
}

static void create_record(GtkWidget *source, Browser *b)
{
    (void)source;
    if (!can_replace(b)) return;
    fyodor_resource_ref ref = {0};
    if (b->explore) {
        ref.kind = b->inside_world ? FYODOR_RESOURCE_WORLD_LORE : FYODOR_RESOURCE_WORLD;
        if (b->inside_world) ref.parent_id = b->world_ref.id;
    } else ref.kind = kinds[gtk_drop_down_get_selected(GTK_DROP_DOWN(b->kind))];
    if (fyodor_uuid_generate(&ref.id) != FYODOR_RESOURCE_OK) {
        resource_message(b->status, "Could not create an identifier.");
        return;
    }
    display(b, &ref, NULL);
    gtk_widget_grab_focus(b->title);
}

static void save_record(GtkWidget *source, Browser *b)
{
    (void)source;
    if (!b->dirty) return;
    const char *title = gtk_editable_get_text(GTK_EDITABLE(b->title));
    if (!*title) {
        resource_message(b->status, "Enter a title first.");
        return;
    }
    /* Keep metadata, links and provenance from the observed version. A newer
     * head will fail compare-and-swap without changing this editor. */
    Workspace *app = b->app;
    fyodor_resource_record original = {0};
    fyodor_store_result rc = FYODOR_STORE_OK;
    if (b->revision) rc = fyodor_store_get(app->store, app->scope, &b->ref, b->revision, &original);
    if (rc == FYODOR_STORE_OK) {
        char *text = contents(b->body);
        fyodor_resource_input input = {b->ref, app->scope, title, text,
            b->revision ? original.metadata : "{}", b->revision ? original.provenance : "{}"};
        uint64_t revision;
        rc = fyodor_store_put(app->store, &input, b->revision, &revision);
        g_free(text);
        if (rc == FYODOR_STORE_OK) {
            b->revision = revision;
            b->dirty = FALSE;
            actions(b);
            if (gtk_expander_get_expanded(GTK_EXPANDER(b->history))) load_history(NULL, b);
            browse(b, FALSE);
            resource_message(b->status, "Saved to the workspace.");
        }
    }
    fyodor_resource_record_free(&original);
    if (rc != FYODOR_STORE_OK) resource_message(b->status, resource_error(rc));
}

static void discard_record(GtkWidget *source, Browser *b)
{
    (void)source;
    if (b->revision && read_record(b, &b->ref)) return;
    gtk_expander_set_expanded(GTK_EXPANDER(b->history), FALSE);
    b->dirty = FALSE;
    b->revision = 0;
    gtk_widget_set_visible(b->editor, FALSE);
    resource_message(b->status, "");
}

static void delete_record(GtkWidget *source, Browser *b)
{
    if (!can_replace(b) || !b->revision) return;
    if (source == b->remove) {
        gtk_widget_set_visible(b->confirm, TRUE);
        return;
    }
    fyodor_store_result rc = fyodor_store_delete(b->app->store, b->app->scope, &b->ref, b->revision);
    if (rc != FYODOR_STORE_OK) {
        resource_message(b->status, rc == FYODOR_STORE_CONFLICT ?
            "This item has changed or has live children. Refresh before deleting." : resource_error(rc));
        return;
    }
    b->revision = 0;
    discard_record(NULL, b);
    browse(b, FALSE);
    resource_message(b->status, "Removed from the workspace. Revision history is preserved.");
}

static void cancel_delete(GtkWidget *source, Browser *b)
{
    (void)source;
    gtk_widget_set_visible(b->confirm, FALSE);
}

static void navigate(GtkWidget *source, Browser *b)
{
    if (!can_replace(b)) return;
    Workspace *app = b->app;
    if (source == b->writing) {
        if (edit_resource(app, &b->ref)) {
            go_to(app, PAGE_WRITING);
            gtk_widget_grab_focus(app->body);
        }
        return;
    }
    if (source == b->lore || source == b->world) {
        Browser *explore = app->explore_state;
        if (!can_replace(explore)) {
            resource_message(b->status, "Save or discard the draft in Explore first.");
            return;
        }
        explore->inside_world = source == b->lore;
        if (explore->inside_world) {
            explore->world_ref = b->ref;
            resource_message(explore->parent, gtk_editable_get_text(GTK_EDITABLE(b->title)));
        } else resource_message(explore->parent, "Worlds");
        gtk_widget_set_visible(explore->world, explore->inside_world);
        gtk_button_set_label(GTK_BUTTON(explore->kind), explore->inside_world ? "New lore" : "New world");
        gtk_widget_set_visible(explore->editor, FALSE);
        browse(explore, FALSE);
        resource_message(explore->status, "");
        go_to(app, PAGE_EXPLORE);
        return;
    }
    context_add(app, &b->ref);
}

static void import_package(Browser *b, GFile *file)
{
    GError *error = NULL;
    GFileInputStream *stream = g_file_read(file, NULL, &error);
    char *data = g_malloc(FYODOR_STORE_PACKAGE_LIMIT + 1);
    gsize size = 0;
    if (!stream || !g_input_stream_read_all(G_INPUT_STREAM(stream), data,
            FYODOR_STORE_PACKAGE_LIMIT + 1, &size, NULL, &error))
        resource_message(b->status, error ? error->message : "Cannot read this file.");
    else if (size > FYODOR_STORE_PACKAGE_LIMIT) resource_message(b->status, "Packages cannot exceed 8 MiB.");
    else {
        fyodor_resource_ref ref;
        uint64_t revision;
        fyodor_store_result rc = fyodor_store_import(b->app->store, b->app->scope, data, size, 0, &ref, &revision);
        if (rc == FYODOR_STORE_OK) {
            browse(b, FALSE);
            if (read_record(b, &ref)) resource_message(b->status, "Imported the resource without granting model access.");
        } else resource_message(b->status, rc == FYODOR_STORE_CONFLICT ?
            "That identifier already exists. No changes were made." :
            rc == FYODOR_STORE_INVALID ? "Choose a valid Fyodor resource package." : resource_error(rc));
    }
    g_free(data);
    g_clear_object(&stream);
    g_clear_error(&error);
}

static void export_package(Browser *b, GFile *file)
{
    char *data = NULL;
    size_t size = 0;
    fyodor_store_result rc = fyodor_store_export_revision(b->app->store, b->app->scope,
        &b->ref, b->revision, &data, &size);
    if (rc != FYODOR_STORE_OK) resource_message(b->status, resource_error(rc));
    else {
        GError *error = NULL;
        if (g_file_replace_contents(file, data, size, NULL, FALSE, G_FILE_CREATE_PRIVATE, NULL, NULL, &error))
            resource_message(b->status, "Exported this revision without workspace permissions or history.");
        else resource_message(b->status, error->message);
        g_clear_error(&error);
        fyodor_resource_package_free(data);
    }
}

static void file_chosen(GtkNativeDialog *dialog, int response, Browser *b)
{
    if (response == GTK_RESPONSE_ACCEPT && can_replace(b)) {
        GtkFileChooser *chooser = GTK_FILE_CHOOSER(dialog);
        GFile *file = gtk_file_chooser_get_file(chooser);
        if (file) {
            if (gtk_file_chooser_get_action(chooser) == GTK_FILE_CHOOSER_ACTION_SAVE) export_package(b, file);
            else import_package(b, file);
            g_object_unref(file);
        }
    }
    g_clear_object(&b->dialog);
}

static void choose_package(GtkWidget *source, Browser *b)
{
    if (b->dialog || !can_replace(b)) return;
    gboolean save = gtk_widget_is_ancestor(source, b->saved);
    b->dialog = gtk_file_chooser_native_new(save ? "Export resource package" : "Import resource package",
        b->app->window, save ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN,
        save ? "Export" : "Import", "Cancel");
    if (save) gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(b->dialog), "fyodor-resource.json");
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(b->dialog), TRUE);
    g_signal_connect(b->dialog, "response", G_CALLBACK(file_chosen), b);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(b->dialog));
}

static GtkWidget *editor(Browser *b)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    gtk_widget_set_valign(panel, GTK_ALIGN_START);
    append(panel, b->summary = resource_label("", "type"));
    append(panel, b->title = gtk_entry_new());
    gtk_entry_set_placeholder_text(GTK_ENTRY(b->title), "Title");
    gtk_widget_add_css_class(b->title, "search");
    b->body = text_view(NULL);
    GtkWidget *text = resource_scroll(b->body, 205);
    gtk_widget_add_css_class(text, "prompt");
    append(panel, text);
    GtkWidget *actions_row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(actions_row, b->save = control(b, "Save", "primary", G_CALLBACK(save_record)));
    append(actions_row, control(b, "Discard", NULL, G_CALLBACK(discard_record)));
    append(panel, actions_row);
    append(panel, history_panel(b));
    b->saved = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    GtkWidget *links = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(links, b->writing = control(b, "Open in Writing", NULL, G_CALLBACK(navigate)));
    append(links, b->lore = control(b, "View lore", NULL, G_CALLBACK(navigate)));
    append(links, control(b, "Add to Context", NULL, G_CALLBACK(navigate)));
    append(b->saved, links);
    GtkWidget *files = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(files, control(b, "Export JSON", NULL, G_CALLBACK(choose_package)));
    append(files, b->remove = control(b, "Delete", "flat", G_CALLBACK(delete_record)));
    append(b->saved, files);
    b->confirm = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
    append(b->confirm, resource_label("Remove this item from the workspace? Revision history will be kept.", "muted"));
    GtkWidget *buttons = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(buttons, control(b, "Confirm delete", NULL, G_CALLBACK(delete_record)));
    append(buttons, control(b, "Cancel", "flat", G_CALLBACK(cancel_delete)));
    append(b->confirm, buttons);
    append(b->saved, b->confirm);
    append(panel, b->saved);
    GtkWidget *metadata = gtk_expander_new("Resource details");
    GtkWidget *details = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    append(details, b->id = resource_label("", "muted"));
    gtk_label_set_selectable(GTK_LABEL(b->id), TRUE);
    b->details = text_view("muted");
    gtk_text_view_set_editable(GTK_TEXT_VIEW(b->details), FALSE);
    append(details, resource_scroll(b->details, 125));
    gtk_expander_set_child(GTK_EXPANDER(metadata), details);
    append(panel, metadata);
    g_signal_connect(b->title, "changed", G_CALLBACK(edited), b);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(b->body)), "changed", G_CALLBACK(edited), b);
    gtk_widget_set_visible(panel, FALSE);
    return panel;
}

static GtkWidget *build_browser(Workspace *app, gboolean explore)
{
    Browser *b = g_new0(Browser, 1);
    b->app = app;
    b->explore = explore;
    if (explore) app->explore_state = b;
    else app->resources_state = b;
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    append(body, resource_label(explore ? "Worlds and lore" : "Workspace library", "heading"));
    append(body, resource_label(explore ?
        "Save a world, then open its lore to add places, people and events." :
        "Browse saved items or import a Fyodor JSON package. New items are private until access is granted.", "muted"));
    append(body, b->status = resource_label("", "type"));
    resource_message(b->status, "");
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 16, NULL);
    GtkWidget *library = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    gtk_widget_set_valign(library, GTK_ALIGN_START);
    GtkWidget *actions_row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    if (explore) {
        append(library, b->parent = resource_label("Worlds", "section"));
        append(actions_row, b->world = control(b, "Worlds", "flat", G_CALLBACK(navigate)));
        gtk_widget_set_visible(b->world, FALSE);
        append(actions_row, b->kind = control(b, "New world", "primary", G_CALLBACK(create_record)));
    } else {
        const char *names[] = {"Document", "Note", "Character", "Project", NULL};
        append(actions_row, b->kind = gtk_drop_down_new_from_strings(names));
        append(actions_row, control(b, "New", "primary", G_CALLBACK(create_record)));
    }
    append(library, actions_row);
    GtkWidget *paging = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(paging, control(b, "Refresh", NULL, G_CALLBACK(page_changed)));
    append(paging, b->next = control(b, "Next", NULL, G_CALLBACK(page_changed)));
    append(library, paging);
    b->list = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    append(library, resource_scroll(b->list, 280));
    if (!explore) append(library, control(b, "Import package", NULL, G_CALLBACK(choose_package)));
    append(columns, library);
    append(columns, b->editor = editor(b));
    append(body, columns);
    GtkWidget *page = resource_page(body, columns);
    g_signal_connect(page, "map", G_CALLBACK(page_changed), b);
    return page;
}

GtkWidget *build_resources(Workspace *app)
{
    return build_browser(app, FALSE);
}

GtkWidget *build_explore(Workspace *app)
{
    return build_browser(app, TRUE);
}

gboolean resources_dirty(Workspace *app)
{
    Browser *library = app->resources_state;
    Browser *explore = app->explore_state;
    if (library && library->dirty) notice(app, "Save or discard your changes in Resources before closing.");
    else if (explore && explore->dirty) notice(app, "Save or discard your changes in Explore before closing.");
    else return FALSE;
    return TRUE;
}

static void free_browser(Browser *b)
{
    if (!b) return;
    drop_snapshot(b);
    if (b->dialog) {
        gtk_native_dialog_destroy(GTK_NATIVE_DIALOG(b->dialog));
        g_object_unref(b->dialog);
    }
    g_free(b);
}

void resources_cleanup(Workspace *app)
{
    free_browser(app->resources_state);
    free_browser(app->explore_state);
    context_cleanup(app);
    app->resources_state = NULL;
    app->explore_state = NULL;
}

gboolean resources_test(Workspace *app)
{
    Browser *library = app->resources_state;
    Browser *explore = app->explore_state;
    if (!app->testing || !library || !explore || !app->context_state) return FALSE;
    create_record(NULL, library);
    gtk_editable_set_text(GTK_EDITABLE(library->title), "Resource test");
    set_contents(library->body, "Snow and rain");
    save_record(NULL, library);
    if (library->revision != 1 || !context_test(app, &library->ref)) return FALSE;
    set_contents(library->body, "Snow, rain and fog");
    save_record(NULL, library);
    if (library->revision != 2 || !read_record(library, &library->ref)) return FALSE;
    gtk_expander_set_expanded(GTK_EXPANDER(library->history), TRUE);
    char *diff = contents(library->diff);
    gboolean ok = library->snapshot.revision == 1 && !library->dirty &&
        strstr(diff, "− Snow and rain") && strstr(diff, "+ Snow, rain and fog");
    g_free(diff);
    if (!ok) return FALSE;
    restore_draft(NULL, library);
    if (!library->dirty || library->revision != 2) return FALSE;
    discard_record(NULL, library);
    if (library->dirty || library->revision != 2) return FALSE;
    compare_lines(library, "a\r\n", "a");
    diff = contents(library->diff);
    ok = strstr(diff, "− a [CR]") && strstr(diff, "− (empty line)");
    g_free(diff);
    if (!ok) return FALSE;
    create_record(NULL, explore);
    gtk_editable_set_text(GTK_EDITABLE(explore->title), "World test");
    save_record(NULL, explore);
    if (explore->revision != 1) return FALSE;
    navigate(explore->lore, explore);
    create_record(NULL, explore);
    gtk_editable_set_text(GTK_EDITABLE(explore->title), "Lore test");
    save_record(NULL, explore);
    return explore->ref.kind == FYODOR_RESOURCE_WORLD_LORE && explore->revision == 1 &&
        gtk_widget_get_first_child(explore->list) != NULL;
}
