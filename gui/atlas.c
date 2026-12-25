#include "resources.h"
#include "sqlite3.h"

/* The snapshot is a static source index, never a live call trace. Decode it
 * only on demand and keep the indexed copy for this dialog's lifetime. */
#define ATLAS_LIMIT (24 * 1024 * 1024)
#define PAGE_ROWS 24

typedef struct {
    sqlite3 *db;
    GtkWidget *panel, *status, *query, *language, *results, *previous, *next, *back;
    GtkWidget *title, *location, *links, *direction, *more, *first;
    int node, page, links_page;
    GArray *trail;
} Atlas;

static void close_index(gpointer data)
{
    sqlite3_close(data);
}

static void free_atlas(gpointer data)
{
    Atlas *a = data;
    if (a->db) sqlite3_close(a->db);
    g_array_unref(a->trail);
    g_free(a);
}

static sqlite3_stmt *prepare(sqlite3 *db, const char *sql)
{
    sqlite3_stmt *s = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &s, NULL) != SQLITE_OK) return NULL;
    return s;
}

static sqlite3 *load_index(void)
{
    if (!fyodor_atlas_size || fyodor_atlas_size > ATLAS_LIMIT) return NULL;
    GInputStream *memory = g_memory_input_stream_new_from_data(fyodor_atlas_gzip, (gssize)fyodor_atlas_size, NULL);
    GZlibDecompressor *decoder = g_zlib_decompressor_new(G_ZLIB_COMPRESSOR_FORMAT_GZIP);
    GInputStream *stream = g_converter_input_stream_new(memory, G_CONVERTER(decoder));
    g_object_unref(memory);
    g_object_unref(decoder);
    GString *json = g_string_sized_new(256 * 1024);
    char block[32768];
    gssize bytes;
    while ((bytes = g_input_stream_read(stream, block, sizeof(block), NULL, NULL)) > 0) {
        if (json->len + (gsize)bytes > ATLAS_LIMIT) break;
        g_string_append_len(json, block, bytes);
    }
    g_object_unref(stream);
    /* Array indices are the references used by node and edge tuples. */
    static const char *const setup[] = {
        "CREATE TABLE files AS SELECT key id,value->>0 path,value->>1 language FROM json_each(?1,'$.files')",
        "CREATE TABLE nodes AS SELECT key id,value->>0 name,value->>1 file,value->>2 line,"
            "value->>3 last,value->>4 kind,value->>5 origin FROM json_each(?1,'$.nodes')",
        "CREATE TABLE edges AS SELECT key id,value->>0 src,value->>1 dst,value->>2 line,"
            "value->>3 kind FROM json_each(?1,'$.edges')",
        "CREATE TABLE kinds AS SELECT key id,value name FROM json_each(?1,'$.kinds')",
        "CREATE TABLE snapshot AS SELECT ?1->>'snapshot' revision",
        "CREATE TABLE routes AS SELECT CAST(key AS INTEGER) id,value route FROM json_each(?1,'$.routes')"
    };
    sqlite3 *db = NULL;
    gboolean ok = !bytes && json->len && g_utf8_validate(json->str, (gssize)json->len, NULL)
        && sqlite3_open(":memory:", &db) == SQLITE_OK;
    for (gsize i = 0; ok && i < G_N_ELEMENTS(setup); ++i) {
        sqlite3_stmt *s = prepare(db, setup[i]);
        ok = s && sqlite3_bind_text(s, 1, json->str, (int)json->len, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_step(s) == SQLITE_DONE;
        sqlite3_finalize(s);
    }
    g_string_free(json, TRUE);
    if (ok) ok = sqlite3_exec(db, "CREATE UNIQUE INDEX files_id ON files(id);"
        "CREATE UNIQUE INDEX nodes_id ON nodes(id);CREATE INDEX edges_src ON edges(src);"
        "CREATE INDEX edges_dst ON edges(dst);CREATE INDEX routes_id ON routes(id);"
        "CREATE VIEW symbols AS SELECT n.*,coalesce(f.path,n.origin,'') location,"
        "coalesce(f.language,'External') language FROM nodes n LEFT JOIN files f ON f.id=n.file;"
        "PRAGMA query_only=ON;", NULL, NULL, NULL) == SQLITE_OK;
    if (!ok) {
        sqlite3_close(db);
        return NULL;
    }
    return db;
}

static const char *column(sqlite3_stmt *s, int i)
{
    const char *text = (const char *)sqlite3_column_text(s, i);
    return text ? text : "";
}

static GtkWidget *command(Atlas *a, const char *title, GCallback action)
{
    GtkWidget *b = button(title, NULL, NULL, NULL);
    g_signal_connect(b, "clicked", action, a);
    return b;
}

static GtkWidget *short_label(const char *text, const char *style)
{
    GtkWidget *item = label(text, style);
    gtk_widget_set_hexpand(item, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(item), PANGO_ELLIPSIZE_MIDDLE);
    gtk_widget_set_tooltip_text(item, text);
    return item;
}

static void opened(GtkWidget *source, Atlas *a);

static GtkWidget *row(Atlas *a, int id, const char *name, const char *info)
{
    GtkWidget *item = command(a, "", G_CALLBACK(opened));
    gtk_widget_add_css_class(item, "flat");
    GtkWidget *text = box(GTK_ORIENTATION_VERTICAL, 3, NULL);
    append(text, short_label(name, "name"));
    append(text, short_label(info, "muted"));
    gtk_button_set_child(GTK_BUTTON(item), text);
    g_object_set_data(G_OBJECT(item), "node", GINT_TO_POINTER(id));
    return item;
}

static void related(Atlas *a)
{
    resource_clear(a->links);
    gboolean incoming = gtk_drop_down_get_selected(GTK_DROP_DOWN(a->direction)) == 0;
    const char *from = incoming ? "src" : "dst", *to = incoming ? "dst" : "src";
    char *sql = g_strdup_printf("SELECT n.id,n.name,k.name,e.line,n.location,r.route "
        "FROM edges e JOIN symbols n ON n.id=e.%s JOIN kinds k ON k.id=e.kind "
        "LEFT JOIN routes r ON r.id=e.id WHERE e.%s=?1 ORDER BY e.line,n.name LIMIT 25 OFFSET ?2", from, to);
    sqlite3_stmt *s = prepare(a->db, sql);
    g_free(sql);
    if (!s) return;
    sqlite3_bind_int(s, 1, a->node);
    sqlite3_bind_int(s, 2, a->links_page * PAGE_ROWS);
    int count = 0;
    while (sqlite3_step(s) == SQLITE_ROW && ++count <= PAGE_ROWS) {
        char *info = g_strdup_printf("%s  ·  line %d  ·  %s", column(s, 2), sqlite3_column_int(s, 3),
            *column(s, 5) ? column(s, 5) : column(s, 4));
        append(a->links, row(a, sqlite3_column_int(s, 0), column(s, 1), info));
        g_free(info);
    }
    sqlite3_finalize(s);
    if (!count) append(a->links, resource_label("No matching connections in this snapshot.", "muted"));
    resource_fit_list(a->links);
    gtk_widget_set_sensitive(a->first, a->links_page > 0);
    gtk_widget_set_sensitive(a->more, count > PAGE_ROWS);
}

static void inspect(Atlas *a, int id)
{
    sqlite3_stmt *s = prepare(a->db, "SELECT name,kind,location,line,last,language FROM symbols WHERE id=?1");
    if (!s) return;
    sqlite3_bind_int(s, 1, id);
    if (sqlite3_step(s) == SQLITE_ROW) {
        a->node = id;
        a->links_page = 0;
        resource_message(a->title, column(s, 0));
        char *location = g_strdup_printf("%s  ·  %s\n%s", column(s, 5), column(s, 1), column(s, 2));
        if (sqlite3_column_int(s, 3)) {
            char *lines = g_strdup_printf("%s  ·  lines %d–%d", location, sqlite3_column_int(s, 3), sqlite3_column_int(s, 4));
            g_free(location);
            location = lines;
        }
        resource_message(a->location, location);
        g_free(location);
        related(a);
    }
    sqlite3_finalize(s);
    gtk_widget_set_sensitive(a->back, a->trail->len > 0);
}

static void opened(GtkWidget *source, Atlas *a)
{
    if (source == a->back) {
        if (!a->trail->len) return;
        int id = g_array_index(a->trail, int, a->trail->len-1);
        g_array_set_size(a->trail, a->trail->len-1);
        inspect(a, id);
    } else if (source == a->more || source == a->first) {
        a->links_page += source == a->more ? 1 : -1;
        related(a);
    } else {
        int id = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "node"));
        if (a->node >= 0 && a->node != id) {
            if (a->trail->len >= 100) g_array_remove_index(a->trail, 0);
            g_array_append_val(a->trail, a->node);
        }
        inspect(a, id);
        gtk_widget_grab_focus(a->direction);
    }
}

static void search(GtkWidget *source, Atlas *a)
{
    if (!a->db) return;
    resource_clear(a->results);
    if (source == a->next) ++a->page;
    else if (source == a->previous) --a->page;
    else a->page = 0;
    const char *text = gtk_editable_get_text(GTK_EDITABLE(a->query));
    GtkStringObject *lang = gtk_drop_down_get_selected_item(GTK_DROP_DOWN(a->language));
    sqlite3_stmt *s = prepare(a->db, "SELECT id,name,location,kind FROM symbols "
        "WHERE (?1 IS NULL OR language=?1) AND (instr(lower(name),lower(?2)) OR instr(lower(location),lower(?2))) "
        "ORDER BY name=?2 COLLATE NOCASE DESC,kind='file scope',file<0,name COLLATE NOCASE,id LIMIT 25 OFFSET ?3");
    if (!s) return;
    if (lang && gtk_drop_down_get_selected(GTK_DROP_DOWN(a->language)))
        sqlite3_bind_text(s, 1, gtk_string_object_get_string(lang), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(s, 2, text, -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(s, 3, a->page * PAGE_ROWS);
    int count = 0, first = -1;
    while (sqlite3_step(s) == SQLITE_ROW && ++count <= PAGE_ROWS) {
        int id = sqlite3_column_int(s, 0);
        if (first == -1) first = id;
        char *info = g_strdup_printf("%s  ·  %s", column(s, 3), column(s, 2));
        append(a->results, row(a, id, column(s, 1), info));
        g_free(info);
    }
    sqlite3_finalize(s);
    if (!count) append(a->results, resource_label("No matches. Try a shorter name or path.", "muted"));
    resource_fit_list(a->results);
    gtk_widget_set_sensitive(a->previous, a->page > 0);
    gtk_widget_set_sensitive(a->next, count > PAGE_ROWS);
    if (first >= 0) {
        g_array_set_size(a->trail, 0);
        inspect(a, first);
    }
}

static void changed(GtkWidget *source, GParamSpec *spec, Atlas *a)
{
    (void)spec;
    if (source == a->language) search(NULL, a);
    else if (a->db && a->node >= 0) {
        a->links_page = 0;
        related(a);
    }
}

static void load_worker(GTask *task, gpointer source, gpointer data, GCancellable *cancel)
{
    (void)source;
    (void)data;
    (void)cancel;
    g_task_return_pointer(task, load_index(), close_index);
}

static void loaded(GObject *window, GAsyncResult *result, gpointer data)
{
    Atlas *a = data;
    if (!gtk_widget_get_visible(GTK_WIDGET(window))) return;
    a->db = g_task_propagate_pointer(G_TASK(result), NULL);
    if (!a->db) {
        resource_message(a->status, "Cannot read the bundled function index.");
        return;
    }
    sqlite3_stmt *s = prepare(a->db, "SELECT revision,(SELECT count(*) FROM nodes),(SELECT count(*) FROM edges) FROM snapshot");
    if (s && sqlite3_step(s) == SQLITE_ROW) {
        char *status = g_strdup_printf("Snapshot %s  ·  %d symbols  ·  %d connections",
            column(s, 0), sqlite3_column_int(s, 1), sqlite3_column_int(s, 2));
        resource_message(a->status, status);
        g_free(status);
    }
    sqlite3_finalize(s);
    s = prepare(a->db, "SELECT DISTINCT language FROM symbols ORDER BY language");
    if (s) {
        GtkStringList *list = GTK_STRING_LIST(gtk_drop_down_get_model(GTK_DROP_DOWN(a->language)));
        while (sqlite3_step(s) == SQLITE_ROW) gtk_string_list_append(list, column(s, 0));
        sqlite3_finalize(s);
    }
    gtk_widget_set_sensitive(a->panel, TRUE);
    search(NULL, a);
    gtk_widget_grab_focus(a->query);
}

static void show_atlas(GtkWidget *source, Workspace *app)
{
    (void)source;
    GtkWindow *window = GTK_WINDOW(gtk_window_new());
    gtk_window_set_transient_for(window, app->window);
    gtk_window_set_destroy_with_parent(window, TRUE);
    gtk_window_set_title(window, "Function atlas");
    gtk_window_set_default_size(window, MIN(960, MAX(350, gtk_widget_get_width(GTK_WIDGET(app->window)))), 660);
    Atlas *a = g_new0(Atlas, 1);
    a->trail = g_array_new(FALSE, FALSE, sizeof(int));
    a->node = -1;
    g_object_set_data_full(G_OBJECT(window), "atlas", a, free_atlas);
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 12, "dialog");
    gtk_widget_add_css_class(body, "fyodor");
    if (gtk_widget_has_css_class(app->root, "dark")) gtk_widget_add_css_class(body, "dark");
    append(body, resource_label("Function atlas", "heading"));
    append(body, a->status = resource_label("Reading the bundled snapshot…", "muted"));
    a->panel = box(GTK_ORIENTATION_VERTICAL, 14, NULL);
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(bar, a->query = gtk_entry_new());
    gtk_entry_set_placeholder_text(GTK_ENTRY(a->query), "Function or path");
    gtk_entry_set_max_length(GTK_ENTRY(a->query), 256);
    gtk_widget_set_hexpand(a->query, TRUE);
    gtk_widget_add_css_class(a->query, "search");
    gtk_editable_set_text(GTK_EDITABLE(a->query), "nya_model_load");
    g_signal_connect(a->query, "activate", G_CALLBACK(search), a);
    append(bar, command(a, "Search", G_CALLBACK(search)));
    append(a->panel, bar);
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    GtkWidget *left = box(GTK_ORIENTATION_VERTICAL, 8, "card");
    const char *languages[] = {"All languages", NULL};
    append(left, a->language = gtk_drop_down_new_from_strings(languages));
    g_signal_connect(a->language, "notify::selected", G_CALLBACK(changed), a);
    a->results = box(GTK_ORIENTATION_VERTICAL, 2, NULL);
    append(left, resource_scroll(a->results, 315));
    GtkWidget *pages = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(pages, a->previous = command(a, "Previous", G_CALLBACK(search)));
    append(pages, a->next = command(a, "Next", G_CALLBACK(search)));
    append(left, pages);
    append(columns, left);
    GtkWidget *right = box(GTK_ORIENTATION_VERTICAL, 8, "card");
    append(right, a->title = resource_label("Select a function", "section"));
    append(right, a->location = resource_label("", "muted"));
    gtk_label_set_selectable(GTK_LABEL(a->location), TRUE);
    GtkWidget *nav = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    const char *directions[] = {"Callers", "Callees", NULL};
    append(nav, a->direction = gtk_drop_down_new_from_strings(directions));
    g_signal_connect(a->direction, "notify::selected", G_CALLBACK(changed), a);
    append(nav, a->back = command(a, "Back", G_CALLBACK(opened)));
    append(right, nav);
    a->links = box(GTK_ORIENTATION_VERTICAL, 2, NULL);
    append(right, resource_scroll(a->links, 245));
    GtkWidget *links = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(links, a->first = command(a, "Previous", G_CALLBACK(opened)));
    append(links, a->more = command(a, "Next", G_CALLBACK(opened)));
    append(right, links);
    append(columns, right);
    append(a->panel, columns);
    append(body, a->panel);
    gtk_widget_set_sensitive(a->panel, FALSE);
    gtk_window_set_child(window, resource_page(body, columns));
    gtk_window_present(window);
    GTask *task = g_task_new(window, NULL, loaded, a);
    g_task_run_in_thread(task, load_worker);
    g_object_unref(task);
}

GtkWidget *build_atlas(Workspace *app)
{
    GtkWidget *open = button("Open function atlas", NULL, G_CALLBACK(show_atlas), app);
    gtk_widget_set_sensitive(open, fyodor_atlas_size > 0);
    gtk_widget_set_tooltip_text(open, fyodor_atlas_size ? "Browse the bundled source index" :
        "This build has no bundled function index.");
    return open;
}

gboolean atlas_test(Workspace *app)
{
    (void)app;
    if (!fyodor_atlas_size) return TRUE;
    sqlite3 *db = load_index();
    if (!db) return FALSE;
    sqlite3_stmt *s = prepare(db, "SELECT src.name,dst.name,k.name FROM edges e JOIN symbols src ON src.id=e.src "
        "JOIN symbols dst ON dst.id=e.dst JOIN kinds k ON k.id=e.kind LIMIT 1");
    gboolean ok = s && sqlite3_step(s) == SQLITE_ROW && *column(s, 0) && *column(s, 1) && *column(s, 2);
    sqlite3_finalize(s);
    sqlite3_close(db);
    return ok;
}
