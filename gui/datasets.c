/* Dataset editing uses the workspace revision store. Derivations never
 * rewrite their source. Only an explicit export creates a trainer input. */
#include "gui.h"
#include "chat_store.h"
#include "fyodor_receipt.h"
#include <stdarg.h>
#include <string.h>

typedef enum { TEXT, CONTINUED, SUPERVISED, PREFERENCE } Format;
static const char *const modes[] = {"pretrain", "cpt", "sft", "dpo", NULL};
typedef enum { DATASETS, WRITING, EXPLORE, CHAT, RECEIPTS } Library;
typedef enum { IMPORT, EXPORT, PACKAGE, TRAIN } FileAction;
typedef enum { FILTER, SAMPLE, SHUFFLE, UNIQUE, SPLIT } Transform;

typedef struct {
    GtkWidget *tabs, *library, *editor, *list, *more, *scope, *kind, *mapping;
    GtkWidget *source_mode, *prompt, *spaces, *principal, *title, *mode, *body;
    GtkWidget *summary, *inspection, *preview, *instructions, *status, *revision;
    GtkWidget *seed, *count, *percent, *operation, *query, *package, *reload;
    GtkWidget *save, *discard, *copy, *train, *export_data;
    Workspace *app;
    fyodor_resource_record record;
    char name_space[65], after[FYODOR_RESOURCE_URI_CAPACITY];
    char *provenance, *validation, *validation_title;
    GPtrArray *chats;
    guint chat_offset;
    guint original, timer;
    gboolean dirty, populating;
} Studio;

typedef struct {
    GPtrArray *rows;
    char **lines;
    guint errors, duplicates;
    GString *issues, *preview;
} Inspection;

static guint selected(GtkWidget *widget)
{
    return gtk_drop_down_get_selected(GTK_DROP_DOWN(widget));
}

static const char *entry_text(GtkWidget *widget)
{
    return gtk_editable_get_text(GTK_EDITABLE(widget));
}

static void display(GtkWidget *widget, const char *format, ...) G_GNUC_PRINTF(2, 3);
static void display(GtkWidget *widget, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    char *s = g_strdup_vprintf(format, args);
    va_end(args);
    gtk_label_set_text(GTK_LABEL(widget), s);
    gtk_widget_set_tooltip_text(widget, s);
    g_free(s);
}

static void warn_row(Inspection *r, guint line, const char *issue)
{
    if (++r->errors > 8) return;
    if (r->issues->len) g_string_append_c(r->issues, '\n');
    if (line) g_string_append_printf(r->issues, "Line %u · ", line);
    g_string_append(r->issues, issue);
}

static gboolean valid_row(const char *row, guint mode)
{
    const char *p = strchr(row, '\t');
    if (!p || !p[1]) return FALSE;
    const char *q = strchr(p + 1, '\t');
    if (mode == SUPERVISED) return !q;
    return q && q != p + 1 && q[1] && !strchr(q + 1, '\t');
}

/* Match train_dataset.h. An empty prompt is valid. All completions must
 * contain text. Token/context bounds depend on the selected decoder. */
static Inspection inspect(const char *text, guint mode, const char *query)
{
    Inspection r = { .rows = g_ptr_array_new(), .issues = g_string_new(NULL), .preview = g_string_new(NULL) };
    if (!*text) warn_row(&r, 0, "Enter text or import a training file.");
    if (strlen(text) > FYODOR_STORE_CONTENT_LIMIT) {
        warn_row(&r, 0, "Studio datasets are limited to 1 MiB.");
        return r;
    }
    gboolean structured = mode >= SUPERVISED;
    GHashTable *seen = g_hash_table_new(g_str_hash, g_str_equal);
    char *key = query && *query ? g_utf8_casefold(query, -1) : NULL;
    r.lines = g_strsplit(text, "\n", -1);
    guint n = 0, matches = 0;
    for (; r.lines[n]; ++n) {
        char *row = r.lines[n];
        gsize size = strlen(row);
        if (size && row[size - 1] == '\r') row[size - 1] = 0;
        if (!*row) continue;
        if (structured && !valid_row(row, mode))
            warn_row(&r, n + 1, mode == SUPERVISED ? "Expected prompt and completion separated by a tab." :
                                                  "Expected prompt, chosen and rejected separated by tabs.");
        if (!g_hash_table_add(seen, row)) ++r.duplicates;
        g_ptr_array_add(r.rows, row);
        if (!query || matches >= 50) continue;
        if (key) {
            char *fold = g_utf8_casefold(row, -1);
            gboolean found = strstr(fold, key) != NULL;
            g_free(fold);
            if (!found) continue;
        }
        ++matches;
        char *excerpt = g_utf8_substring(row, 0, MIN(200, g_utf8_strlen(row, -1)));
        g_string_append_printf(r.preview, "%u    %s%s\n", n + 1, excerpt, strlen(excerpt) < strlen(row) ? "…" : "");
        g_free(excerpt);
    }
    if (structured && n > 100000) warn_row(&r, 0, "Maximum 100,000 lines including any final newline.");
    if (structured && *text && !r.rows->len) warn_row(&r, 0, "Add at least one nonempty record.");
    if (r.errors > 8) g_string_append_printf(r.issues, "\n%u more issues", r.errors - 8);
    g_free(key);
    g_hash_table_unref(seen);
    return r;
}

static void release(Inspection *r)
{
    g_string_free(r->preview, TRUE);
    g_string_free(r->issues, TRUE);
    g_ptr_array_unref(r->rows);
    g_strfreev(r->lines);
}

static gboolean refresh_inspection(gpointer data)
{
    Studio *s = data;
    s->timer = 0;
    guint mode = selected(s->mode);
    char *text = contents(s->body);
    Inspection r = inspect(text, mode, entry_text(s->query));
    display(s->summary, "%u %s  ·  %" G_GSIZE_FORMAT " bytes  ·  %u exact duplicates",
            r.rows->len, mode >= SUPERVISED ? "records" : "nonempty lines", strlen(text), r.duplicates);
    gtk_label_set_text(GTK_LABEL(s->inspection), r.errors ? r.issues->str :
                       "Format checked. The trainer verifies tokenization and context length.");
    if (r.errors) gtk_widget_add_css_class(s->inspection, "notice");
    else gtk_widget_remove_css_class(s->inspection, "notice");
    set_contents(s->preview, r.preview->len ? r.preview->str : "No matching records.");
    gtk_widget_set_sensitive(s->train, !r.errors);
    gtk_widget_set_sensitive(s->export_data, !r.errors);
    release(&r);
    g_free(text);
    return G_SOURCE_REMOVE;
}

static void schedule_inspection(Studio *s)
{
    if (s->timer) g_source_remove(s->timer);
    s->timer = g_timeout_add(180, refresh_inspection, s);
}

static void sync_state(Studio *s)
{
    static const char *const help[] = {
        "Pretraining · UTF-8 text for a new model.",
        "Continued pretraining · UTF-8 text for a base model.",
        "Supervised · one prompt and completion per line, separated by a tab.",
        "Preference training · one prompt, chosen and rejected response per line, separated by tabs."
    };
    gboolean saved = s->record.revision != 0;
    if (saved) display(s->revision, "Revision %" G_GUINT64_FORMAT "%s", (guint64)s->record.revision,
                       s->dirty ? " · Unsaved changes" : "");
    else display(s->revision, "%s", s->dirty ? "Unsaved draft" : "New dataset");
    display(s->instructions, "%s", help[selected(s->mode)]);
    gtk_widget_set_sensitive(s->package, saved && !s->dirty);
    gtk_widget_set_sensitive(s->reload, saved);
    gtk_widget_set_sensitive(s->copy, !s->validation);
    gtk_widget_set_sensitive(s->save, s->dirty);
    gtk_button_set_label(GTK_BUTTON(s->save), s->validation ? "Save train split" : "Save");
    gtk_button_set_label(GTK_BUTTON(s->discard), s->validation ? "Discard both" : "Discard");
}

static void edited(GObject *source, Studio *s)
{
    if (s->populating) return;
    if (source != G_OBJECT(s->query)) {
        s->dirty = TRUE;
        sync_state(s);
    }
    if (source != G_OBJECT(s->title)) schedule_inspection(s);
}

static void change_mode(GtkWidget *widget, GParamSpec *pspec, Studio *s)
{
    (void)pspec;
    edited(G_OBJECT(widget), s);
}

static void clear_draft(Studio *s)
{
    fyodor_resource_record_free(&s->record);
    s->record = (fyodor_resource_record){0};
    g_clear_pointer(&s->provenance, g_free);
    g_clear_pointer(&s->validation, g_free);
    g_clear_pointer(&s->validation_title, g_free);
    s->dirty = FALSE;
}

static gboolean replaceable(Studio *s)
{
    if (!s->dirty) return TRUE;
    display(s->status, "Save or discard the current draft first.");
    gtk_stack_set_visible_child(GTK_STACK(s->tabs), s->editor);
    return FALSE;
}

static void populate(Studio *s, const char *title, const char *text, guint mode, gboolean dirty)
{
    s->populating = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(s->title), title);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(s->mode), mode);
    set_contents(s->body, text);
    s->populating = FALSE;
    s->original = mode;
    s->dirty = dirty;
    sync_state(s);
    if (s->timer) g_source_remove(s->timer);
    refresh_inspection(s);
    gtk_stack_set_visible_child(GTK_STACK(s->tabs), s->editor);
}

static guint saved_mode(const char *metadata)
{
    sqlite3 *db = NULL;
    sqlite3_stmt *statement = NULL;
    guint mode = 0;
    const char sql[] = "SELECT json_extract(?1,'$.dataset_studio.mode'),json_type(?1,'$.evaluation_dataset'),"
                       "json_extract(?1,'$.dataset_studio.version')";
    if (sqlite3_open(":memory:", &db) == SQLITE_OK &&
        sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK &&
        sqlite3_bind_text(statement, 1, metadata, -1, SQLITE_STATIC) == SQLITE_OK &&
        sqlite3_step(statement) == SQLITE_ROW) {
        const char *id = (const char *)sqlite3_column_text(statement, 0);
        if (sqlite3_column_type(statement, 1) != SQLITE_NULL) mode = G_MAXUINT;
        else if (sqlite3_column_int(statement, 2) == 1)
            for (guint i = 0; id && modes[i]; ++i) if (!strcmp(modes[i], id)) mode = i;
    }
    sqlite3_finalize(statement);
    sqlite3_close(db);
    return mode;
}

static void load_record(Studio *s, const fyodor_resource_ref *ref)
{
    fyodor_resource_record record = {0};
    if (ref->kind != FYODOR_RESOURCE_DATASET ||
        fyodor_store_get(s->app->store, s->name_space, ref, 0, &record) != FYODOR_STORE_OK) {
        display(s->status, "Cannot read this dataset. Refresh the library.");
        return;
    }
    guint mode = saved_mode(record.metadata);
    if (mode == G_MAXUINT) {
        fyodor_resource_record_free(&record);
        display(s->status, "Open this test dataset in Evaluations.");
        return;
    }
    clear_draft(s);
    s->record = record;
    populate(s, record.title, record.content, mode, FALSE);
    display(s->status, "Opened saved dataset.");
}

static void open_clicked(GtkWidget *widget, Workspace *app)
{
    Studio *s = app->datasets_state;
    if (replaceable(s)) load_record(s, g_object_get_data(G_OBJECT(widget), "ref"));
}

static void reload(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Studio *s = app->datasets_state;
    if (s->record.revision) load_record(s, &s->record.ref);
}

static void reset(GtkWidget *widget, Workspace *app)
{
    Studio *s = app->datasets_state;
    if (widget != s->discard && !replaceable(s)) return;
    clear_draft(s);
    populate(s, "Untitled dataset", "", selected(s->mode), FALSE);
    gtk_widget_grab_focus(s->title);
    display(s->status, "Enter a title and training text.");
}

static void list_page(Studio *s, gboolean more);

static void save(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Studio *s = app->datasets_state;
    guint mode = selected(s->mode);
    if (!s->dirty) return;
    if (s->record.revision && mode != s->original) {
        display(s->status, "Create a copy to change the saved format.");
        return;
    }
    const char *title = entry_text(s->title);
    if (!*title || strlen(title) > 1024) {
        display(s->status, "Choose a title of 1 to 1,024 UTF-8 bytes.");
        return;
    }
    fyodor_resource_ref ref = s->record.ref;
    if (!s->record.revision) {
        ref.kind = FYODOR_RESOURCE_DATASET;
        if (fyodor_uuid_generate(&ref.id) != FYODOR_RESOURCE_OK) {
            display(s->status, "Could not create a dataset ID.");
            return;
        }
    }
    char *body = contents(s->body);
    char *metadata = g_strdup_printf("{\"dataset_studio\":{\"version\":1,\"mode\":\"%s\"}}", modes[mode]);
    fyodor_resource_input input = {
        .ref = ref, .name_space = s->name_space, .title = title, .content = body,
        .metadata = s->record.revision ? s->record.metadata : metadata,
        .provenance = s->record.revision ? s->record.provenance : (s->provenance ? s->provenance : "{}")
    };
    uint64_t revision;
    fyodor_store_result result = fyodor_store_put(app->store, &input, s->record.revision, &revision);
    g_free(body);
    if (result != FYODOR_STORE_OK) {
        g_free(metadata);
        display(s->status, "%s", result == FYODOR_STORE_CONFLICT ?
                "A newer revision exists. Create a copy or reload." : "Save failed. Check the title and 1 MiB limit.");
        return;
    }
    if (s->validation) {
        char *validation = g_steal_pointer(&s->validation);
        char *validation_title = g_steal_pointer(&s->validation_title);
        populate(s, validation_title, validation, mode, TRUE);
        g_free(validation);
        g_free(validation_title);
        display(s->status, "Training split saved. Review and save the validation split.");
    } else {
        s->record.ref = ref;
        s->record.revision = revision;
        s->original = mode;
        if (!s->record.metadata) {
            /* Store-owned records use malloc. Reload the exact saved revision
             * before accepting future updates to preserve its metadata. */
            s->record = (fyodor_resource_record){0};
            if (fyodor_store_get(app->store, s->name_space, &ref, revision, &s->record) != FYODOR_STORE_OK) {
                g_free(metadata);
                display(s->status, "Saved, but could not read it back. Refresh the library.");
                return;
            }
        }
        s->dirty = FALSE;
        sync_state(s);
        display(s->status, "Dataset saved.");
    }
    g_free(metadata);
    if (selected(s->kind) == DATASETS) list_page(s, FALSE);
}

static char *lineage(Studio *s, const char *operation)
{
    char uri[FYODOR_RESOURCE_URI_CAPACITY] = {0};
    if (!s->record.revision || fyodor_resource_format(&s->record.ref, uri, sizeof(uri)) != FYODOR_RESOURCE_OK)
        return g_strdup(s->provenance ? s->provenance : "{}");
    return g_strdup_printf("{\"dataset_studio\":{\"version\":1,\"operation\":\"%s\",\"source\":"
                           "{\"uri\":\"%s\",\"revision\":\"%" G_GUINT64_FORMAT "\",\"namespace\":\"%s\"}}}",
                           operation, uri, (guint64)s->record.revision, s->name_space);
}

static char *derived_title(Studio *s, const char *suffix)
{
    const char *original = entry_text(s->title);
    char *base = g_utf8_substring(original, 0, MIN(245, g_utf8_strlen(original, -1)));
    char *title = g_strdup_printf("%s · %s", base, suffix);
    g_free(base);
    return title;
}

static void copy_draft(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Studio *s = app->datasets_state;
    if (s->validation) return;
    char *origin = lineage(s, "copy");
    char *title = derived_title(s, "copy");
    char *text = contents(s->body);
    clear_draft(s);
    s->provenance = origin;
    populate(s, title, text, selected(s->mode), TRUE);
    display(s->status, "Copy prepared. Save to keep it.");
    g_free(title);
    g_free(text);
}

/* Use the same seeded permutation as the existing dataset workspace so
 * train/validation partitions survive a change of client. */
static void shuffle(GPtrArray *rows, guint32 seed)
{
    for (guint n = rows->len; n > 1; --n) {
        guint32 x = (seed += 0x6d2b79f5u);
        x = (x ^ (x >> 15)) * (x | 1u);
        x ^= x + (x ^ (x >> 7)) * (x | 61u);
        guint index = (guint)(((guint64)(x ^ (x >> 14)) * n) >> 32);
        gpointer temp = rows->pdata[index];
        rows->pdata[index] = rows->pdata[n - 1];
        rows->pdata[n - 1] = temp;
    }
}

static char *join_rows(GPtrArray *rows, guint start, guint end)
{
    GString *text = g_string_new(NULL);
    for (guint i = start; i < end; ++i) {
        if (i > start) g_string_append_c(text, '\n');
        g_string_append(text, rows->pdata[i]);
    }
    return g_string_free(text, FALSE);
}

static void derive(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Studio *s = app->datasets_state;
    if (s->dirty || !s->record.revision) {
        display(s->status, "Save the source dataset before creating a derived copy.");
        return;
    }
    guint mode = selected(s->mode), op = selected(s->operation);
    char *body = contents(s->body);
    Inspection r = inspect(body, mode, NULL);
    g_free(body);
    guint64 seed, count, percent;
    if (r.errors) {
        display(s->status, "Fix format errors first.");
        goto done;
    }
    GPtrArray *rows = r.rows;
    if (op == UNIQUE || op == FILTER) {
        GHashTable *seen = g_hash_table_new(g_str_hash, g_str_equal);
        char *key = g_utf8_casefold(entry_text(s->query), -1);
        guint keep = 0;
        for (guint i = 0; i < rows->len; ++i) {
            char *row = rows->pdata[i];
            char *folded = op == FILTER ? g_utf8_casefold(row, -1) : NULL;
            if (op == FILTER ? strstr(folded, key) != NULL : g_hash_table_add(seen, row))
                rows->pdata[keep++] = row;
            g_free(folded);
        }
        g_ptr_array_set_size(rows, (gint)keep);
        g_free(key);
        g_hash_table_unref(seen);
    } else {
        if (!g_ascii_string_to_unsigned(entry_text(s->seed), 10, 0, G_MAXUINT32, &seed, NULL)) {
            display(s->status, "Use a seed from 0 to 4294967295.");
            goto done;
        }
        shuffle(rows, (guint32)seed);
    }
    guint first = 0, last = rows->len;
    if (op == SAMPLE) {
        if (!last || !g_ascii_string_to_unsigned(entry_text(s->count), 10, 1, last, &count, NULL)) {
            display(s->status, "Sample size must fit the available records.");
            goto done;
        }
        last = (guint)count;
    } else if (op == SPLIT) {
        if (last < 2 || !g_ascii_string_to_unsigned(entry_text(s->percent), 10, 1, 99, &percent, NULL)) {
            display(s->status, "Splits need at least two records and 1–99%% validation.");
            goto done;
        }
        first = CLAMP((last * (guint)percent + 50u) / 100u, 1u, last - 1u);
    }
    if (!last) {
        display(s->status, "This would create an empty dataset.");
        goto done;
    }
    static const char *const names[] = {"filter", "sample", "shuffle", "deduplicate", "split"};
    char *origin = lineage(s, names[op]);
    char *title = derived_title(s, op == SPLIT ? "training" : names[op]);
    char *validation_title = op == SPLIT ? derived_title(s, "validation") : NULL;
    char *text = join_rows(rows, first, last);
    clear_draft(s);
    s->provenance = origin;
    s->validation_title = validation_title;
    if (op == SPLIT) s->validation = join_rows(rows, 0, first);
    populate(s, title, text, mode, TRUE);
    display(s->status, "%s", op == SPLIT ? "Save training first, then review and save validation." :
                                          "Derived draft ready. Your source is unchanged.");
    g_free(title);
    g_free(text);
done:
    release(&r);
}

static void import_file(Studio *s, GFile *file)
{
    if (!replaceable(s)) return;
    char *name = g_file_get_basename(file);
    char *extension = name ? strrchr(name, '.') : NULL;
    if (!extension || !g_utf8_validate(name, -1, NULL) ||
        (g_ascii_strcasecmp(extension, ".txt") && g_ascii_strcasecmp(extension, ".tsv"))) {
        display(s->status, "Choose a UTF-8 .txt or .tsv file.");
        g_free(name);
        return;
    }
    GFileInputStream *input = g_file_read(file, NULL, NULL);
    char *text = g_malloc(FYODOR_STORE_CONTENT_LIMIT + 2);
    gsize bytes = 0;
    if (!input || !g_input_stream_read_all(G_INPUT_STREAM(input), text, FYODOR_STORE_CONTENT_LIMIT + 1,
                                           &bytes, NULL, NULL))
        display(s->status, "Could not read this file.");
    else if (bytes > FYODOR_STORE_CONTENT_LIMIT || !g_utf8_validate(text, (gssize)bytes, NULL))
        display(s->status, "Choose valid UTF-8 text of at most 1 MiB without NUL bytes.");
    else {
        text[bytes] = 0;
        char *body = text + (g_str_has_prefix(text, "\xef\xbb\xbf") ? 3 : 0);
        guint mode = selected(s->mode);
        if (!g_ascii_strcasecmp(extension, ".tsv")) {
            const char *first = strchr(body, '\t');
            mode = first && strcspn(first + 1, "\t\n") < strcspn(first + 1, "\n") ? PREFERENCE : SUPERVISED;
        } else if (mode >= SUPERVISED) mode = TEXT;
        *extension = '\0';
        clear_draft(s);
        s->provenance = g_strdup("{\"dataset_studio\":{\"version\":1,\"operation\":\"file-import\"}}");
        populate(s, *name ? name : "Imported dataset", body, mode, TRUE);
        display(s->status, "Imported. Review the selected format before saving.");
    }
    g_clear_object(&input);
    g_free(text);
    g_free(name);
}

static void export_file(Studio *s, GFile *file, FileAction action)
{
    char *package = NULL, *text = NULL;
    gsize bytes = 0;
    guint mode = selected(s->mode);
    if (action == PACKAGE) {
        if (s->dirty || !s->record.revision ||
            fyodor_store_export_revision(s->app->store, s->name_space, &s->record.ref, s->record.revision,
                                         &package, &bytes) != FYODOR_STORE_OK) {
            display(s->status, "Save this dataset before exporting its package.");
            return;
        }
    } else {
        text = contents(s->body);
        Inspection r = inspect(text, mode, NULL);
        gboolean valid = !r.errors;
        release(&r);
        if (!valid) {
            display(s->status, "Fix format errors before exporting training data.");
            g_free(text);
            return;
        }
        bytes = strlen(text);
    }
    GError *error = NULL;
    GFileOutputStream *out = g_file_create(file, G_FILE_CREATE_PRIVATE, NULL, &error);
    if (!out) display(s->status, "%s", error->message);
    else {
        gboolean written = g_output_stream_write_all(G_OUTPUT_STREAM(out), package ? package : text,
                                                     bytes, NULL, NULL, &error);
        if (!g_output_stream_close(G_OUTPUT_STREAM(out), NULL, written ? &error : NULL) || !written) {
            g_file_delete(file, NULL, NULL);
            display(s->status, "Export failed. %s", error->message);
        } else if (action == TRAIN) {
            char *path = g_file_get_path(file);
            gboolean prepared = training_prepare(s->app, modes[mode], path);
            display(s->status, "%s", prepared ? "File exported and training configured." :
                                               "Exported. Select the file in Training once the trainer is idle.");
            g_free(path);
        } else display(s->status, "Exported.");
        g_object_unref(out);
    }
    g_clear_error(&error);
    if (package) fyodor_resource_package_free(package);
    g_free(text);
}

static void file_response(GtkNativeDialog *dialog, int response, Studio *s)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        guint action = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(dialog), "action"));
        GFile *file = gtk_file_chooser_get_file(GTK_FILE_CHOOSER(dialog));
        if (!file || !g_file_is_native(file)) display(s->status, "Choose a local file.");
        else if (action == IMPORT) import_file(s, file);
        else export_file(s, file, (FileAction)action);
        g_clear_object(&file);
    }
    gtk_native_dialog_destroy(dialog);
    g_object_unref(dialog);
}

static void choose_file(GtkWidget *widget, Workspace *app)
{
    Studio *s = app->datasets_state;
    FileAction action = widget == s->package ? PACKAGE : widget == s->train ? TRAIN :
                        widget == s->export_data ? EXPORT : IMPORT;
    if (action == IMPORT && !replaceable(s)) return;
    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(action == IMPORT ? "Import training text" :
        "Export to a new file", app->window, action == IMPORT ? GTK_FILE_CHOOSER_ACTION_OPEN :
        GTK_FILE_CHOOSER_ACTION_SAVE, action == IMPORT ? "Import" : "Export", "Cancel");
    if (action != IMPORT)
        gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(dialog), action == PACKAGE ? "dataset.json" :
                                          selected(s->mode) >= SUPERVISED ? "dataset.tsv" : "dataset.txt");
    g_object_set_data(G_OBJECT(dialog), "action", GUINT_TO_POINTER((guint)action));
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);
    g_signal_connect(dialog, "response", G_CALLBACK(file_response), s);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

typedef struct {
    fyodor_resource_ref ref;
    uint64_t revision;
    gint64 chat;
    fyodor_uuid principal, receipt;
    int index;
} Source;

static GtkWidget *wrap(const char *text, const char *style)
{
    GtkWidget *w = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(w), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(w), PANGO_WRAP_WORD_CHAR);
    return w;
}

static void clear_list(Studio *s)
{
    GtkWidget *child;
    while ((child = gtk_widget_get_first_child(s->list))) gtk_box_remove(GTK_BOX(s->list), child);
    g_clear_pointer(&s->chats, g_ptr_array_unref);
    s->chat_offset = 0;
    *s->after = '\0';
    gtk_widget_set_visible(s->more, FALSE);
}

static void add_source(Studio *s, const char *text, const Source *source)
{
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    GtkWidget *check = gtk_check_button_new();
    GtkWidget *name = wrap(text, "name");
    gtk_label_set_mnemonic_widget(GTK_LABEL(name), check);
    append(row, check);
    append(row, name);
    g_object_set_data_full(G_OBJECT(row), "source", g_memdup2(source, sizeof(*source)), g_free);
    append(s->list, row);
}

/* Retrieve the executed excerpt from the saved prompt, never the possibly
 * changed live resource. Re-read at draft creation to recheck permissions. */
static gboolean receipt_sources(Studio *s, Source source, char **excerpt)
{
    fyodor_receipt receipt = {0};
    if (fyodor_receipt_read(s->app->store, &source.principal, s->name_space, &source.receipt,
                            &receipt) != FYODOR_STORE_OK) return FALSE;
    sqlite3 *db = NULL;
    sqlite3_stmt *rows = NULL;
    const char sql[] = "SELECT key,json_extract(value,'$.uri'),json_extract(value,'$.offset'),"
                       "json_extract(value,'$.length'),json_extract(?2,'$.context_bytes') FROM json_each(?1)"
                       " WHERE json_extract(?2,'$.schema')=1";
    gboolean ok = sqlite3_open(":memory:", &db) == SQLITE_OK &&
                  sqlite3_prepare_v2(db, sql, -1, &rows, NULL) == SQLITE_OK &&
                  sqlite3_bind_text(rows, 1, receipt.sources, -1, SQLITE_STATIC) == SQLITE_OK &&
                  sqlite3_bind_text(rows, 2, receipt.metadata, -1, SQLITE_STATIC) == SQLITE_OK;
    gsize bytes = strlen(receipt.prompt);
    int rc = SQLITE_OK;
    guint found = 0;
    while (ok && (rc = sqlite3_step(rows)) == SQLITE_ROW) {
        int index = sqlite3_column_int(rows, 0);
        const char *uri = (const char *)sqlite3_column_text(rows, 1);
        sqlite3_int64 start = sqlite3_column_int64(rows, 2), length = sqlite3_column_int64(rows, 3);
        sqlite3_int64 max = sqlite3_column_int64(rows, 4);
        if (length == 0) continue;
        if (!uri || start < 0 || length < 0 || max > FYODOR_STORE_CONTENT_LIMIT || max > (sqlite3_int64)bytes ||
            length > max || start > max - length ||
            !g_utf8_validate(receipt.prompt + start, (gssize)length, NULL)) {
            ok = FALSE;
            break;
        }
        if (!excerpt) {
            char *name = g_strdup_printf("%s · %" G_GINT64_FORMAT " bytes", uri, (gint64)length);
            source.index = index;
            add_source(s, name, &source);
            g_free(name);
            ++found;
        } else if (index == source.index) {
            *excerpt = g_strndup(receipt.prompt + start, (gsize)length);
            ++found;
        }
    }
    sqlite3_finalize(rows);
    sqlite3_close(db);
    fyodor_receipt_free(&receipt);
    return ok && found && rc == SQLITE_DONE;
}

static void read_receipt(GtkWidget *widget, Workspace *app)
{
    Studio *s = app->datasets_state;
    Source source = *(Source *)g_object_get_data(G_OBJECT(widget), "source");
    clear_list(s);
    if (!receipt_sources(s, source, NULL)) display(s->status, "No readable included excerpts.");
    else display(s->status, "Select included excerpts. Refresh to return to requests.");
}

static void receipts(Studio *s)
{
    fyodor_uuid principal, after;
    const char *id = entry_text(s->principal);
    if (fyodor_uuid_parse(id, strlen(id), &principal) != FYODOR_RESOURCE_OK) {
        display(s->status, "Enter the Context identity UUID and refresh.");
        return;
    }
    fyodor_receipt_summary *items = NULL;
    size_t count = 0;
    gboolean more = *s->after && fyodor_uuid_parse(s->after, strlen(s->after), &after) == FYODOR_RESOURCE_OK;
    if (fyodor_receipt_list(s->app->store, &principal, s->name_space, more ? &after : NULL, 25,
                            &items, &count) != FYODOR_STORE_OK) {
        display(s->status, "Could not list saved requests.");
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        fyodor_uuid_format(&items[i].id, s->after, sizeof(s->after));
        Source source = {.receipt = items[i].id, .principal = principal};
        char *name = g_strdup_printf("Request %.8s…", s->after);
        GtkWidget *row = button(name, NULL, G_CALLBACK(read_receipt), s->app);
        gtk_widget_set_tooltip_text(row, s->after);
        g_object_set_data_full(G_OBJECT(row), "source", g_memdup2(&source, sizeof(source)), g_free);
        append(s->list, row);
        g_free(name);
    }
    fyodor_receipt_summaries_free(items);
    gtk_widget_set_visible(s->more, count == 25);
    if (!gtk_widget_get_first_child(s->list)) append(s->list, wrap("No readable requests.", "muted"));
}

static gboolean matches_kind(guint kind, fyodor_resource_kind item)
{
    if (kind == DATASETS) return item == FYODOR_RESOURCE_DATASET;
    if (kind == WRITING) return item == FYODOR_RESOURCE_DOCUMENT || item == FYODOR_RESOURCE_NOTE ||
                                item == FYODOR_RESOURCE_CHARACTER || item == FYODOR_RESOURCE_PROJECT;
    return item == FYODOR_RESOURCE_WORLD || item == FYODOR_RESOURCE_WORLD_LORE || item == FYODOR_RESOURCE_WORLD_SAVE;
}

static void list_chats(Studio *s, gboolean more)
{
    if (strcmp(s->name_space, s->app->scope)) {
        append(s->list, wrap("Switch to the active workspace namespace to choose local chats.", "muted"));
        return;
    }
    const ChatThread *current = chat_current(s->app);
    if (!more) {
        append(s->list, wrap("Choose up to 32 chats. Supervised training uses adjacent user and assistant messages as pairs.", "muted"));
        if (current && current->messages->len) {
            Source source = {.chat = current->id};
            char *text = g_strdup_printf("Current  ·  %s", current->title);
            add_source(s, text, &source);
            g_free(text);
        }
        ChatBook book = {0};
        if (!chat_book_open(&book, s->app->path, s->app->scope)) {
            display(s->status, "Could not read saved chats.");
            return;
        }
        s->chats = chat_book_list(&book);
        chat_book_close(&book);
        if (!s->chats) {
            display(s->status, "Could not list saved chats.");
            return;
        }
    }
    if (!s->chats) return;
    guint shown = 0;
    while (s->chat_offset < s->chats->len && shown < 25) {
        ChatSummary *item = s->chats->pdata[s->chat_offset++];
        if (!item->count || (current && item->id == current->id)) continue;
        Source source = {.chat = item->id};
        char *text = g_strdup_printf("%s  ·  %d messages", item->title, item->count);
        add_source(s, text, &source);
        g_free(text);
        ++shown;
    }
    gtk_widget_set_visible(s->more, s->chat_offset < s->chats->len);
    if (!more && !shown && (!current || !current->messages->len))
        append(s->list, wrap("No conversations with saved messages yet.", "muted"));
}

static void list_page(Studio *s, gboolean more)
{
    if (!more) clear_list(s);
    guint kind = selected(s->kind);
    gtk_widget_set_visible(s->mapping, kind != DATASETS);
    gtk_widget_set_visible(s->principal, kind == RECEIPTS);
    gtk_widget_set_visible(s->prompt, kind != CHAT);
    if (kind == RECEIPTS) { receipts(s); return; }
    if (kind == CHAT) { list_chats(s, more); return; }
    guint shown = 0;
    gboolean next = FALSE;
    for (int pages = 0; pages < 25 && shown < 25; ++pages) {
        fyodor_resource_summary *items = NULL;
        size_t count = 0;
        if (fyodor_store_list(s->app->store, s->name_space, *s->after ? s->after : NULL, 100, &items, &count)
                != FYODOR_STORE_OK) {
            display(s->status, "Cannot read this namespace.");
            return;
        }
        size_t i = 0;
        for (; i < count && shown < 25; ++i) {
            fyodor_resource_summary *item = &items[i];
            fyodor_resource_format(&item->ref, s->after, sizeof(s->after));
            if (!matches_kind(kind, item->ref.kind)) continue;
            char *name = g_strdup_printf("%s  ·  Revision %" G_GUINT64_FORMAT,
                                         *item->title ? item->title : "Untitled", (guint64)item->revision);
            if (kind == DATASETS) {
                GtkWidget *row = button("", NULL, G_CALLBACK(open_clicked), s->app);
                gtk_button_set_child(GTK_BUTTON(row), wrap(name, "name"));
                g_object_set_data_full(G_OBJECT(row), "ref", g_memdup2(&item->ref, sizeof(item->ref)), g_free);
                append(s->list, row);
            } else {
                Source source = {.ref = item->ref, .revision = item->revision};
                add_source(s, name, &source);
            }
            g_free(name);
            ++shown;
        }
        fyodor_resource_summaries_free(items, count);
        next = count == 100 || i < count;
        if (!next) break;
    }
    gtk_widget_set_visible(s->more, next);
    if (!gtk_widget_get_first_child(s->list))
        append(s->list, wrap(kind == DATASETS ? "No datasets yet. Import text or create a dataset." :
                                              "No sources found in this namespace.", "muted"));
}

static void refresh_sources(GtkWidget *widget, Workspace *app)
{
    Studio *s = app->datasets_state;
    const char *space = entry_text(s->scope);
    if (!*space || strspn(space, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != strlen(space)) {
        display(s->status, "Use 1–64 letters, digits, underscores or hyphens.");
        return;
    }
    gboolean switched = strcmp(s->name_space, space) != 0;
    if (switched) {
        if (!replaceable(s)) {
            gtk_editable_set_text(GTK_EDITABLE(s->scope), s->name_space);
            return;
        }
        clear_draft(s);
        g_strlcpy(s->name_space, space, sizeof(s->name_space));
        populate(s, "Untitled dataset", "", TEXT, FALSE);
        gtk_stack_set_visible_child(GTK_STACK(s->tabs), s->library);
    }
    display(s->status, "Namespace  ·  %s", s->name_space);
    list_page(s, !switched && widget == s->more);
}

static void library_changed(GtkWidget *widget, GParamSpec *pspec, Workspace *app)
{
    (void)pspec;
    refresh_sources(widget, app);
}

static gboolean append_source(Studio *s, GString *out, const char *prompt, const char *text)
{
    if (!*text) return FALSE;
    if (out->len) g_string_append_c(out, '\n');
    if (selected(s->source_mode) == SUPERVISED) {
        gboolean spaces = gtk_check_button_get_active(GTK_CHECK_BUTTON(s->spaces));
        if (!spaces && (strpbrk(prompt, "\t\r\n") || strpbrk(text, "\t\r\n"))) return FALSE;
        char *a = g_strdelimit(g_strdup(prompt), "\t\r\n", ' ');
        char *b = g_strdelimit(g_strdup(text), "\t\r\n", ' ');
        g_string_append_printf(out, "%s\t%s", a, b);
        g_free(a);
        g_free(b);
    } else g_string_append(out, text);
    return out->len <= FYODOR_STORE_CONTENT_LIMIT;
}

static gboolean map_chat(Studio *s, GString *out, const ChatThread *chat)
{
    if (!chat || strcmp(s->name_space, s->app->scope)) return FALSE;
    gsize before = out->len;
    for (guint i = 0; i < chat->messages->len; ++i) {
        const ChatMessage *msg = chat->messages->pdata[i];
        if (selected(s->source_mode) == SUPERVISED) {
            if (i && !strcmp(msg->role, "assistant")) {
                const ChatMessage *user = chat->messages->pdata[i - 1];
                if (!strcmp(user->role, "user") && !append_source(s, out, user->text, msg->text)) return FALSE;
            }
        } else {
            g_string_append_printf(out, "%s%s: %s", out->len ? "\n" : "", msg->role, msg->text);
            if (out->len > FYODOR_STORE_CONTENT_LIMIT) return FALSE;
        }
    }
    return out->len > before;
}

static void map_sources(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Studio *s = app->datasets_state;
    if (!replaceable(s)) return;
    GString *out = g_string_new(NULL);
    guint kind = selected(s->kind);
    gboolean valid = TRUE;
    ChatBook book = {0};
    guint chosen = 0;
    for (GtkWidget *row = gtk_widget_get_first_child(s->list); row && valid; row = gtk_widget_get_next_sibling(row)) {
        if (!GTK_IS_BOX(row)) continue;
        GtkWidget *check = gtk_widget_get_first_child(row);
        if (!GTK_IS_CHECK_BUTTON(check) || !gtk_check_button_get_active(GTK_CHECK_BUTTON(check))) continue;
        Source *source = g_object_get_data(G_OBJECT(row), "source");
        if (++chosen > 32) { valid = FALSE; break; }
        if (kind == CHAT) {
            const ChatThread *current = chat_current(app);
            if (current && current->id == source->chat) valid = map_chat(s, out, current);
            else {
                valid = source->chat > 0 && (book.db || chat_book_open(&book, app->path, app->scope));
                ChatThread *saved = valid ? chat_book_load(&book, source->chat) : NULL;
                valid = map_chat(s, out, saved);
                if (saved) chat_thread_free(saved);
            }
        } else if (kind == RECEIPTS) {
            char *excerpt = NULL;
            valid = receipt_sources(s, *source, &excerpt) && append_source(s, out, entry_text(s->prompt), excerpt);
            g_free(excerpt);
        } else {
            fyodor_resource_record record = {0};
            valid = fyodor_store_get(app->store, s->name_space, &source->ref, 0, &record) == FYODOR_STORE_OK &&
                    record.revision == source->revision && append_source(s, out, entry_text(s->prompt), record.content);
            fyodor_resource_record_free(&record);
        }
    }
    if (book.db) chat_book_close(&book);
    if (chosen > 32) display(s->status, "Choose at most 32 sources.");
    else if (!valid || !out->len)
        display(s->status, "Check your sources, TSV separators and the 1 MiB limit. Refresh if a source changed.");
    else {
        clear_draft(s);
        s->provenance = g_strdup("{\"dataset_studio\":{\"version\":1,\"operation\":\"sources\"}}");
        populate(s, "From Fyodor", out->str, selected(s->source_mode), TRUE);
        display(s->status, "Source draft prepared. Review before saving.");
    }
    g_string_free(out, TRUE);
}

static GtkWidget *entry(const char *placeholder, const char *initial)
{
    GtkWidget *w = gtk_entry_new();
    gtk_widget_add_css_class(w, "search");
    gtk_editable_set_width_chars(GTK_EDITABLE(w), 5);
    gtk_entry_set_placeholder_text(GTK_ENTRY(w), placeholder);
    gtk_widget_set_tooltip_text(w, placeholder);
    gtk_editable_set_text(GTK_EDITABLE(w), initial);
    gtk_widget_set_hexpand(w, TRUE);
    return w;
}

static GtkWidget *library_page(Studio *s)
{
    Workspace *app = s->app;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    GtkWidget *intro = box(GTK_ORIENTATION_VERTICAL, 9, "hero");
    append(intro, wrap("Prepare training data", "section"));
    append(intro, wrap("Start with text or tab-separated records. Check the format, remove duplicates and split off validation data.", "muted"));
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(actions, button("New dataset", "primary", G_CALLBACK(reset), app));
    append(actions, button("Import file", NULL, G_CALLBACK(choose_file), app));
    append(intro, actions);
    append(page, intro);
    append(page, label("LIBRARY AND SOURCES", "eyebrow"));
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(row, s->scope = entry("Namespace", s->name_space));
    gtk_entry_set_max_length(GTK_ENTRY(s->scope), 64);
    g_signal_connect(s->scope, "activate", G_CALLBACK(refresh_sources), app);
    append(row, button("Refresh", NULL, G_CALLBACK(refresh_sources), app));
    append(page, row);
    const char *kinds[] = {"Saved datasets", "Writing", "Explore", "Local chats", "Context receipts", NULL};
    append(page, s->kind = gtk_drop_down_new_from_strings(kinds));
    append(page, s->principal = entry("Context identity UUID", ""));
    g_signal_connect(s->principal, "activate", G_CALLBACK(refresh_sources), app);
    append(page, s->list = box(GTK_ORIENTATION_VERTICAL, 6, NULL));
    append(page, s->more = button("Load more", "flat", G_CALLBACK(refresh_sources), app));
    append(page, s->mapping = box(GTK_ORIENTATION_VERTICAL, 10, NULL));
    append(s->mapping, label("CREATE FROM SOURCES", "eyebrow"));
    const char *choices[] = {"Pretrain", "Continued pretraining", "Supervised fine-tuning", NULL};
    append(s->mapping, s->source_mode = gtk_drop_down_new_from_strings(choices));
    gtk_drop_down_set_selected(GTK_DROP_DOWN(s->source_mode), CONTINUED);
    append(s->mapping, s->prompt = entry("Prompt for each supervised record", ""));
    append(s->mapping, s->spaces = gtk_check_button_new_with_label("Replace tabs and breaks with spaces"));
    append(s->mapping, button("Create draft", "primary", G_CALLBACK(map_sources), app));
    g_signal_connect(s->kind, "notify::selected", G_CALLBACK(library_changed), app);
    return scroll(page);
}

static GtkWidget *parameters(Studio *s)
{
    GtkWidget *group = gtk_expander_new("Inspect records and create a derived copy");
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    gtk_widget_set_margin_top(panel, 10);
    gtk_expander_set_child(GTK_EXPANDER(group), panel);
    append(panel, s->query = entry("Filter records", ""));
    s->preview = text_view(NULL);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(s->preview), TRUE);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(s->preview), FALSE);
    GtkWidget *view = scroll(s->preview);
    gtk_widget_set_size_request(view, -1, 120);
    append(panel, view);
    append(panel, wrap("Preview shows the first 50 matches. Save the source before deriving a new copy.", "muted"));
    const char *ops[] = {"Keep matching records", "Sample", "Shuffle", "Remove exact duplicates",
                         "Train / validation split", NULL};
    append(panel, s->operation = gtk_drop_down_new_from_strings(ops));
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    gtk_box_set_homogeneous(GTK_BOX(row), TRUE);
    const char *labels[] = {"Seed", "Sample size", "Validation %"};
    const char *defaults[] = {"42", "10", "20"};
    GtkWidget **inputs[] = {&s->seed, &s->count, &s->percent};
    for (guint i = 0; i < G_N_ELEMENTS(labels); ++i) {
        GtkWidget *grouped = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
        append(grouped, wrap(labels[i], "muted"));
        append(grouped, *inputs[i] = entry(labels[i], defaults[i]));
        gtk_entry_set_input_purpose(GTK_ENTRY(*inputs[i]), GTK_INPUT_PURPOSE_DIGITS);
        append(row, grouped);
    }
    append(panel, row);
    append(panel, button("Create derived copy", NULL, G_CALLBACK(derive), s->app));
    g_signal_connect(s->query, "changed", G_CALLBACK(edited), s);
    return group;
}

static GtkWidget *editor_page(Studio *s)
{
    Workspace *app = s->app;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, "playground");
    append(page, s->revision = wrap("", "type"));
    GtkWidget *fields = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    const char *options[] = {"Pretrain", "CPT", "SFT", "DPO", NULL};
    append(fields, s->title = entry("Dataset title", ""));
    gtk_entry_set_max_length(GTK_ENTRY(s->title), 1024);
    append(fields, s->mode = gtk_drop_down_new_from_strings(options));
    append(page, fields);
    append(page, s->instructions = wrap("", "muted"));
    s->body = text_view(NULL);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(s->body), TRUE);
    gtk_text_view_set_accepts_tab(GTK_TEXT_VIEW(s->body), TRUE);
    GtkWidget *stream = scroll(s->body);
    gtk_widget_set_size_request(stream, -1, 170);
    gtk_widget_add_css_class(stream, "prompt");
    append(page, stream);
    append(page, s->summary = wrap("", "name"));
    append(page, s->inspection = wrap("", "muted"));
    GtkWidget *buttons = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(buttons, s->save = button("Save", "primary", G_CALLBACK(save), app));
    append(buttons, s->copy = button("Copy", NULL, G_CALLBACK(copy_draft), app));
    append(buttons, s->discard = button("Discard", "flat", G_CALLBACK(reset), app));
    append(page, buttons);
    GtkWidget *outputs = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(outputs, s->export_data = button("Export file", NULL, G_CALLBACK(choose_file), app));
    append(outputs, s->train = button("Export & train", "primary", G_CALLBACK(choose_file), app));
    append(page, outputs);
    GtkWidget *saved = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(saved, s->reload = button("Reload saved", "flat", G_CALLBACK(reload), app));
    append(saved, s->package = button("Export package", "flat", G_CALLBACK(choose_file), app));
    append(page, saved);
    append(page, parameters(s));
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(s->body)), "changed", G_CALLBACK(edited), s);
    g_signal_connect(s->title, "changed", G_CALLBACK(edited), s);
    g_signal_connect(s->mode, "notify::selected", G_CALLBACK(change_mode), s);
    return scroll(page);
}

GtkWidget *build_datasets(Workspace *app)
{
    Studio *s = app->datasets_state = g_new0(Studio, 1);
    s->app = app;
    g_strlcpy(s->name_space, app->scope, sizeof(s->name_space));
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 8, "bar");
    s->tabs = gtk_stack_new();
    s->library = library_page(s);
    s->editor = editor_page(s);
    gtk_stack_add_titled(GTK_STACK(s->tabs), s->library, "library", "Library");
    gtk_stack_add_titled(GTK_STACK(s->tabs), s->editor, "editor", "Editor");
    GtkWidget *switcher = gtk_stack_switcher_new();
    gtk_stack_switcher_set_stack(GTK_STACK_SWITCHER(switcher), GTK_STACK(s->tabs));
    append(bar, switcher);
    append(page, bar);
    append(page, s->tabs);
    GtkWidget *footer = box(GTK_ORIENTATION_HORIZONTAL, 8, "footer");
    append(footer, s->status = wrap("Open a dataset or create one.", "muted"));
    gtk_label_set_lines(GTK_LABEL(s->status), 3);
    gtk_label_set_ellipsize(GTK_LABEL(s->status), PANGO_ELLIPSIZE_END);
    append(page, footer);
    populate(s, "Untitled dataset", "", TEXT, FALSE);
    gtk_stack_set_visible_child(GTK_STACK(s->tabs), s->library);
    list_page(s, FALSE);
    return page;
}

gboolean datasets_dirty(Workspace *app)
{
    Studio *s = app->datasets_state;
    return s && s->dirty;
}

void datasets_cleanup(Workspace *app)
{
    Studio *s = app->datasets_state;
    if (!s) return;
    if (s->timer) g_source_remove(s->timer);
    clear_draft(s);
    g_clear_pointer(&s->chats, g_ptr_array_unref);
    g_clear_pointer(&app->datasets_state, g_free);
}

gboolean datasets_test(Workspace *app)
{
    Studio *s = app->datasets_state;
    if (!s || !app->testing || !app->store || s->dirty) return FALSE;
    Inspection r = inspect("question\tchosen\trejected\r\nbad\t\n\tgood\tbad\n", PREFERENCE, NULL);
    gboolean ok = r.rows->len == 3 && r.errors == 1;
    release(&r);
    if (!ok) return FALSE;
    populate(s, "Training fixture", "a\tone\nb\ttwo\na\tone\n", SUPERVISED, TRUE);
    save(NULL, app);
    if (s->dirty || s->record.revision != 1) return FALSE;
    fyodor_resource_ref source = s->record.ref;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(s->operation), UNIQUE);
    derive(NULL, app);
    char *text = contents(s->body);
    ok = s->dirty && !s->record.revision && !strcmp(text, "a\tone\nb\ttwo");
    g_free(text);
    load_record(s, &source);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(s->operation), SPLIT);
    derive(NULL, app);
    if (!ok || !s->validation || !s->dirty) return FALSE;
    save(NULL, app);
    if (s->validation || !s->dirty) return FALSE;
    save(NULL, app);
    return !s->dirty && selected(s->mode) == SUPERVISED && s->record.revision == 1 &&
           !fyodor_resource_equal(&source, &s->record.ref);
}
