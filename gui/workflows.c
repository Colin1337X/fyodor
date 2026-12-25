#include "resources.h"
#include "llm_internal.h"
#include "remote.h"
#include "sqlite3.h"
#include <inttypes.h>
#include <math.h>
#include <string.h>

#define STEPS 12
#define UUID_TEXT FYODOR_UUID_TEXT_CAPACITY
#define URI_TEXT FYODOR_RESOURCE_URI_CAPACITY
#define RUN_INPUT "run-input"
#define DEF_METADATA "{\"workflow_studio\":{\"version\":1,\"kind\":\"definition\"}}"
#define DEF_ORIGIN "{\"workflow_studio\":{\"operation\":\"workflow-definition\"}}"
#define RUN_ORIGIN "{\"workflow_studio\":{\"operation\":\"client-workflow-run\"}}"

enum { COMPOSE, GENERATE, CHECK, AGENT, OP_COUNT };
enum { TEMP, TOP_P, TOP_K, LIMIT, SEED, SETTING_COUNT };
static const char *const operation[] = {"text", "generate", "check", "agent", NULL};
static const char *const titles[] = {"Compose text", "Generate locally", "Check text", "Run saved agent", NULL};
static const char *const checks[] = {"exact", "contains", "json", "pointer", NULL};
static const struct { const char *label; double min, max, initial; } options[] = {
    {"Temperature", 0, 5, 0}, {"Top P", 0.000001, 1, 1}, {"Top K", 0, 1000000, 0},
    {"Max tokens", 1, 4096, 64}, {"Seed", 0, 9007199254740991., 42}
};

typedef struct {
    char id[UUID_TEXT], source[UUID_TEXT], agent[URI_TEXT];
    uint64_t agent_revision;
    guint op, check;
    char *name, *prefix, *suffix, *expected, *pointer;
    double settings[SETTING_COUNT];
} Step;

typedef struct {
    Step *items[STEPS];
    guint count;
    fyodor_resource_ref ref;
    uint64_t revision;
} Definition;

typedef struct {
    char *input, *outputs[STEPS], *current, *model;
    char *endpoint;
    GtkWidget *approval;
    guint index;
    GString *trace, *log;
    gint64 started, request_start;
} Run;

typedef struct {
    Workspace *app;
    sqlite3 *db;
    Definition definition;
    guint index;
    gboolean dirty, updating, runs;
    Run *running;
    char *pending;
    char after[URI_TEXT], agent_after[URI_TEXT];
    GtkWidget *body, *status, *catalog, *next, *definitions, *history, *outline;
    GtkWidget *edit, *title, *revision, *steps, *add, *op, *save, *form;
    GtkWidget *name, *source, *prefix, *suffix, *up, *down, *remove;
    GtkWidget *generation, *settings[SETTING_COUNT], *test, *type, *expected, *pointer;
    GtkWidget *agent, *profiles, *more_agents, *agent_label;
    GtkWidget *launch, *input, *output, *trace, *run, *pending_actions, *saved_run, *saved_panel;
} Workflows;

static void message(Workflows *w, const char *text)
{
    resource_message(w->status, text);
}

static void free_step(Step *s)
{
    g_free(s->name);
    g_free(s->prefix);
    g_free(s->suffix);
    g_free(s->expected);
    g_free(s->pointer);
    g_free(s);
}

static void clear_definition(Definition *definition)
{
    for (guint i = 0; i < definition->count; ++i) free_step(definition->items[i]);
    memset(definition, 0, sizeof(*definition));
}

static int binding(const Definition *d, guint index)
{
    const char *id = d->items[index]->source;
    if (!strcmp(id, RUN_INPUT)) return -1;
    for (guint i = 0; i < index; ++i)
        if (!strcmp(id, d->items[i]->id)) return (int)i;
    return -2;
}

static gboolean wired(const Definition *d)
{
    for (guint i = 0; i < d->count; ++i)
        if (binding(d, i) == -2) return FALSE;
    return TRUE;
}

static gboolean valid_step(Step *s)
{
    if (!s->name || !*s->name || strlen(s->name) > 256 || !s->prefix || !s->suffix ||
        strlen(s->prefix) > 2048 || strlen(s->suffix) > 2048 || s->op >= OP_COUNT) return FALSE;
    const char *name = s->name;
    while (*name && g_unichar_isspace(g_utf8_get_char(name))) name = g_utf8_next_char(name);
    if (!*name) return FALSE;
    if (s->op == CHECK) {
        if (!s->expected || !s->pointer || strlen(s->expected) > 8192 || strlen(s->pointer) > 512 ||
            s->check >= 4 || (s->check == 1 && !*s->expected)) return FALSE;
        if (s->check == 3) {
            const char *reason = NULL;
            if (!evaluation_check("pointer", s->expected, "", s->expected, &reason)) return FALSE;
            if (*s->pointer && *s->pointer != '/') return FALSE;
            guint parts = 0;
            for (const char *p = s->pointer; *p; ++p) {
                if (*p == '/' && ++parts > 32) return FALSE;
                if (*p == '~' && p[1] != '0' && p[1] != '1') return FALSE;
            }
        }
    }
    if (s->op == GENERATE) {
        for (guint i = 0; i < SETTING_COUNT; ++i) {
            double value = s->settings[i];
            if (!isfinite(value) || value < options[i].min || value > options[i].max ||
                (i >= TOP_K && floor(value) != value)) return FALSE;
        }
    }
    if (s->op == AGENT) {
        fyodor_resource_ref ref;
        if (!s->agent_revision || s->agent_revision > INT64_MAX ||
            fyodor_resource_parse(s->agent, strlen(s->agent), &ref) != FYODOR_RESOURCE_OK ||
            ref.kind != FYODOR_RESOURCE_AGENT) return FALSE;
    }
    return TRUE;
}

/* Saved definitions and runs use the same v1 fields and stable step IDs as
 * the previous workspace. Bind untrusted text as JSON values, never as SQL. */
static sqlite3_stmt *query(Workflows *w, const char *sql, const char *value)
{
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(w->db, sql, -1, &stmt, NULL) != SQLITE_OK ||
        sqlite3_bind_text(stmt, 1, value, -1, SQLITE_TRANSIENT) != SQLITE_OK) {
        sqlite3_finalize(stmt);
        return NULL;
    }
    return stmt;
}

static const char *field(sqlite3_stmt *stmt, int i)
{
    if (sqlite3_column_type(stmt, i) != SQLITE_TEXT) return NULL;
    const char *text = (const char *)sqlite3_column_text(stmt, i);
    return text && strlen(text) == (size_t)sqlite3_column_bytes(stmt, i) &&
        g_utf8_validate(text, -1, NULL) ? text : NULL;
}

static guint choice(const char *const *items, const char *text)
{
    guint i = 0;
    while (items[i] && g_strcmp0(items[i], text)) ++i;
    return i;
}

static gboolean read_step(Workflows *w, sqlite3_stmt *row, Definition *d)
{
    const char *id = field(row, 0);
    const char *source = field(row, 3);
    fyodor_uuid parsed;
    if (d->count == STEPS || !id || fyodor_uuid_parse(id, strlen(id), &parsed) != FYODOR_RESOURCE_OK ||
        !source || strlen(source) >= UUID_TEXT || sqlite3_column_int(row, 6) != 5 ||
        sqlite3_column_int(row, 7) != 3 || g_strcmp0(field(row, 8), "object")) return FALSE;
    for (guint i = 0; i < d->count; ++i)
        if (!strcmp(id, d->items[i]->id)) return FALSE;
    Step *step = g_new0(Step, 1);
    d->items[d->count++] = step;
    g_strlcpy(step->id, id, sizeof(step->id));
    g_strlcpy(step->source, source, sizeof(step->source));
    step->name = g_strdup(field(row, 1));
    step->op = choice(operation, field(row, 2));
    step->prefix = g_strdup(field(row, 4));
    step->suffix = g_strdup(field(row, 5));
    int fields = sqlite3_column_int(row, 9);
    if (step->op == COMPOSE && fields != 0) return FALSE;
    if (step->op == GENERATE) {
        if (fields != SETTING_COUNT) return FALSE;
        for (int i = 0; i < SETTING_COUNT; ++i) {
            int type = sqlite3_column_type(row, 10+i);
            if (type != SQLITE_FLOAT && type != SQLITE_INTEGER) return FALSE;
            step->settings[i] = sqlite3_column_double(row, 10+i);
        }
    }
    if (step->op == CHECK) {
        if (fields != 3) return FALSE;
        step->check = choice(checks, field(row, 15));
        step->expected = g_strdup(field(row, 16));
        step->pointer = g_strdup(field(row, 17));
    }
    if (step->op == AGENT) {
        const char *uri = field(row, 19), *revision = field(row, 20);
        if (fields != 3 || g_strcmp0(field(row, 18), w->app->scope) || !uri || strlen(uri) >= URI_TEXT ||
            !revision || strlen(revision) > 19 || !*revision || *revision == '0' ||
            strspn(revision, "0123456789") != strlen(revision)) return FALSE;
        g_strlcpy(step->agent, uri, sizeof(step->agent));
        step->agent_revision = g_ascii_strtoull(revision, NULL, 10);
    }
    return valid_step(step);
}

static gboolean parse_definition(Workflows *w, const char *text, Definition *d)
{
    static const char sql[] =
        "SELECT value->>'id',value->>'label',value->>'operation',value->>'$.input.source',"
        "value->>'$.input.prefix',value->>'$.input.suffix',"
        "(SELECT count(*) FROM json_each(s.value)),(SELECT count(*) FROM json_each(s.value,'$.input')),"
        "json_type(value,'$.config'),(SELECT count(*) FROM json_each(s.value,'$.config')),"
        "value->>'$.config.temperature',value->>'$.config.top_p',value->>'$.config.top_k',"
        "value->>'$.config.max_tokens',value->>'$.config.seed',value->>'$.config.type',"
        "value->>'$.config.expected',value->>'$.config.pointer',value->>'$.config.namespace',"
        "value->>'$.config.uri',value->>'$.config.revision',json_array_length(?1,'$.steps') "
        "FROM json_each(?1,'$.steps') s WHERE json_valid(?1) AND ?1->>'kind'='workflow-definition' "
        "AND ?1->>'schema'=1 AND (SELECT count(*) FROM json_each(?1))=3 "
        "AND json_array_length(?1,'$.steps') BETWEEN 1 AND 12 AND s.type='object' "
        "AND NOT EXISTS (SELECT 1 FROM json_tree(s.value,'$.config') WHERE type IN ('true','false'))";
    sqlite3_stmt *stmt = query(w, sql, text);
    if (!stmt) return FALSE;
    int rc;
    guint count = 0;
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        count = (guint)sqlite3_column_int(stmt, 21);
        if (!read_step(w, stmt, d)) break;
    }
    sqlite3_finalize(stmt);
    if (rc == SQLITE_DONE && count && count == d->count && wired(d)) return TRUE;
    clear_definition(d);
    return FALSE;
}

static void quoted(GString *s, const char *text)
{
    g_string_append_c(s, '"');
    for (const char *p = text; *p; ++p) {
        if ((unsigned char)*p < 32) g_string_append_printf(s, "\\u%04x", (unsigned)(unsigned char)*p);
        else {
            if (*p == '"' || *p == '\\') g_string_append_c(s, '\\');
            g_string_append_c(s, *p);
        }
    }
    g_string_append_c(s, '"');
}

static char *serialize(Workflows *w)
{
    GString *out = g_string_new("{\"schema\":1,\"kind\":\"workflow-definition\",\"steps\":[");
    for (guint i = 0; i < w->definition.count; ++i) {
        Step *s = w->definition.items[i];
        g_string_append_printf(out, "%s{\"id\":\"%s\",\"label\":", i ? "," : "", s->id);
        quoted(out, s->name);
        g_string_append_printf(out, ",\"operation\":\"%s\",\"input\":{\"source\":\"%s\",\"prefix\":",
            operation[s->op], s->source);
        quoted(out, s->prefix);
        g_string_append(out, ",\"suffix\":");
        quoted(out, s->suffix);
        g_string_append(out, "},\"config\":{");
        if (s->op == GENERATE) {
            char temp[G_ASCII_DTOSTR_BUF_SIZE], top[G_ASCII_DTOSTR_BUF_SIZE];
            g_ascii_dtostr(temp, sizeof(temp), s->settings[TEMP]);
            g_ascii_dtostr(top, sizeof(top), s->settings[TOP_P]);
            g_string_append_printf(out, "\"temperature\":%s,\"top_p\":%s,\"top_k\":%.0f,"
                "\"max_tokens\":%.0f,\"seed\":%.0f", temp, top, s->settings[TOP_K],
                s->settings[LIMIT], s->settings[SEED]);
        } else if (s->op == CHECK) {
            g_string_append_printf(out, "\"type\":\"%s\",\"expected\":", checks[s->check]);
            quoted(out, s->expected);
            g_string_append(out, ",\"pointer\":");
            quoted(out, s->pointer);
        } else if (s->op == AGENT) {
            g_string_append_printf(out, "\"namespace\":\"%s\",\"uri\":\"%s\",\"revision\":\"%" PRIu64 "\"",
                w->app->scope, s->agent, s->agent_revision);
        }
        g_string_append(out, "}}");
    }
    g_string_append(out, "]}");
    return g_string_free(out, FALSE);
}

static GtkWidget *control(Workflows *w, const char *title, const char *style, GCallback callback)
{
    GtkWidget *widget = button(title, style, NULL, NULL);
    g_signal_connect(widget, "clicked", callback, w);
    return widget;
}

static GtkWidget *item_button(Workflows *w, const char *text, GCallback callback)
{
    GtkWidget *item = control(w, "", "flat", callback);
    GtkWidget *caption = label(text, "name");
    gtk_label_set_ellipsize(GTK_LABEL(caption), PANGO_ELLIPSIZE_END);
    gtk_widget_set_hexpand(caption, TRUE);
    gtk_button_set_child(GTK_BUTTON(item), caption);
    return item;
}

static void sync_workflow_controls(Workflows *w)
{
    Definition *d = &w->definition;
    gboolean open = d->count > 0;
    gboolean locked = w->running || w->pending;
    gtk_widget_set_visible(w->outline, open);
    gtk_widget_set_sensitive(w->title, open);
    gtk_widget_set_sensitive(w->op, open);
    gtk_widget_set_visible(w->edit, open);
    gtk_widget_set_sensitive(w->edit, !locked);
    gtk_widget_set_sensitive(w->body, !locked);
    gtk_widget_set_visible(w->launch, open);
    gtk_widget_set_sensitive(w->input, !locked);
    gtk_widget_set_sensitive(w->run, !locked && !w->dirty && d->revision);
    gtk_widget_set_visible(w->pending_actions, w->pending != NULL);
    gtk_widget_set_sensitive(w->history, d->revision != 0);
    if (w->runs) {
        gtk_widget_add_css_class(w->history, "active");
        gtk_widget_remove_css_class(w->definitions, "active");
    } else {
        gtk_widget_add_css_class(w->definitions, "active");
        gtk_widget_remove_css_class(w->history, "active");
    }
    gtk_widget_set_sensitive(w->save, w->dirty);
    gtk_widget_set_sensitive(w->add, open && d->count < STEPS);
    char *state = g_strdup_printf("%u / 12 steps  ·  Revision %" PRIu64 "%s", d->count, d->revision,
        w->dirty ? "  ·  Unsaved" : "");
    resource_message(w->revision, state);
    g_free(state);
}

static void edited(GObject *object, Workflows *w)
{
    (void)object;
    if (w->updating || w->dirty) return;
    w->dirty = TRUE;
    sync_workflow_controls(w);
}

static void picked(GObject *object, GParamSpec *spec, Workflows *w)
{
    (void)spec;
    edited(object, w);
}

static void capture(Workflows *w)
{
    if (!w->definition.count) return;
    Step *s = w->definition.items[w->index];
    g_free(s->name);
    s->name = g_strdup(gtk_editable_get_text(GTK_EDITABLE(w->name)));
    guint source = gtk_drop_down_get_selected(GTK_DROP_DOWN(w->source));
    g_strlcpy(s->source, source && source <= w->index ? w->definition.items[source-1]->id :
        RUN_INPUT, sizeof(s->source));
    g_free(s->prefix);
    g_free(s->suffix);
    s->prefix = contents(w->prefix);
    s->suffix = contents(w->suffix);
    if (s->op == GENERATE) {
        for (guint i = 0; i < SETTING_COUNT; ++i) {
            GtkSpinButton *spin = GTK_SPIN_BUTTON(w->settings[i]);
            gtk_spin_button_update(spin);
            s->settings[i] = gtk_spin_button_get_value(spin);
        }
    } else if (s->op == CHECK) {
        s->check = gtk_drop_down_get_selected(GTK_DROP_DOWN(w->type));
        g_free(s->expected);
        s->expected = contents(w->expected);
        g_free(s->pointer);
        s->pointer = g_strdup(gtk_editable_get_text(GTK_EDITABLE(w->pointer)));
    }
}

static void catalog(Workflows *w, gboolean agents, gboolean next);
static void show_step(Workflows *w, guint index);

static void select_step(GtkWidget *source, Workflows *w)
{
    guint index = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(source), "index"));
    capture(w);
    show_step(w, index);
}

static void show_agent(Workflows *w, Step *s)
{
    char *label_text = s->agent_revision ?
        g_strdup_printf("Revision %" PRIu64 "\n%s", s->agent_revision, s->agent) :
        g_strdup("Select a saved agent to pin its revision.");
    resource_message(w->agent_label, label_text);
    g_free(label_text);
}

static void show_step(Workflows *w, guint index)
{
    Definition *d = &w->definition;
    Step *s = d->items[index];
    w->index = index;
    w->updating = TRUE;
    resource_message(w->form, titles[s->op]);
    resource_clear(w->steps);
    GtkStringList *inputs = gtk_string_list_new(NULL);
    gtk_string_list_append(inputs, "Run input");
    for (guint i = 0; i < d->count; ++i) {
        char *name = g_strdup_printf("%u  ·  %s", i+1, d->items[i]->name);
        GtkWidget *item = item_button(w, name, G_CALLBACK(select_step));
        if (i == index) gtk_widget_remove_css_class(item, "flat");
        g_object_set_data(G_OBJECT(item), "index", GUINT_TO_POINTER(i));
        gtk_widget_set_tooltip_text(item, titles[d->items[i]->op]);
        append(w->steps, item);
        if (i < index) {
            g_free(name);
            name = g_strdup_printf("Step %u", i+1);
            gtk_string_list_append(inputs, name);
        }
        g_free(name);
    }
    resource_fit_list(w->steps);
    gtk_drop_down_set_model(GTK_DROP_DOWN(w->source), G_LIST_MODEL(inputs));
    g_object_unref(inputs);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(w->source), (guint)(binding(d, index)+1));
    gtk_editable_set_text(GTK_EDITABLE(w->name), s->name);
    set_contents(w->prefix, s->prefix);
    set_contents(w->suffix, s->suffix);
    gtk_widget_set_visible(w->generation, s->op == GENERATE);
    gtk_widget_set_visible(w->test, s->op == CHECK);
    gtk_widget_set_visible(w->agent, s->op == AGENT);
    if (s->op == GENERATE) {
        for (guint i = 0; i < SETTING_COUNT; ++i)
            gtk_spin_button_set_value(GTK_SPIN_BUTTON(w->settings[i]), s->settings[i]);
    }
    if (s->op == CHECK) {
        gtk_drop_down_set_selected(GTK_DROP_DOWN(w->type), s->check);
        gtk_editable_set_text(GTK_EDITABLE(w->pointer), s->pointer);
        set_contents(w->expected, s->expected);
    }
    if (s->op == AGENT) {
        show_agent(w, s);
        catalog(w, TRUE, FALSE);
    }
    gtk_widget_set_sensitive(w->up, index > 0);
    gtk_widget_set_sensitive(w->down, index + 1 < d->count);
    gtk_widget_set_sensitive(w->remove, d->count > 1);
    w->updating = FALSE;
    sync_workflow_controls(w);
}

static void add_step(GtkWidget *source, Workflows *w)
{
    Definition *d = &w->definition;
    if (d->count == STEPS) return;
    capture(w);
    fyodor_uuid id;
    if (fyodor_uuid_generate(&id) != FYODOR_RESOURCE_OK) {
        message(w, "Could not allocate a step identifier.");
        return;
    }
    Step *s = g_new0(Step, 1);
    fyodor_uuid_format(&id, s->id, sizeof(s->id));
    s->op = source ? gtk_drop_down_get_selected(GTK_DROP_DOWN(w->op)) : COMPOSE;
    s->name = g_strdup(titles[s->op]);
    s->prefix = g_strdup("");
    s->suffix = g_strdup("");
    s->expected = g_strdup("");
    s->pointer = g_strdup("");
    g_strlcpy(s->source, d->count ? d->items[d->count-1]->id : RUN_INPUT, sizeof(s->source));
    for (guint i = 0; i < SETTING_COUNT; ++i) s->settings[i] = options[i].initial;
    d->items[d->count++] = s;
    w->dirty = TRUE;
    show_step(w, d->count-1);
}

static void rearrange(GtkWidget *source, Workflows *w)
{
    capture(w);
    Definition *d = &w->definition;
    Definition revised = *d;
    guint i = w->index, next = i;
    if (source == w->remove) {
        if (d->count < 2) return;
        revised.count--;
        memmove(revised.items+i, revised.items+i+1, (revised.count-i)*sizeof(*d->items));
        if (next == revised.count) --next;
    } else {
        next = source == w->up ? i-1 : i+1;
        if (next >= d->count) return;
        revised.items[i] = d->items[next];
        revised.items[next] = d->items[i];
    }
    if (!wired(&revised)) {
        message(w, "Change dependent inputs first. Steps may only use earlier outputs.");
        return;
    }
    if (source == w->remove) free_step(d->items[i]);
    *d = revised;
    w->dirty = TRUE;
    show_step(w, next);
    message(w, "");
}

static void clear_editor(Workflows *w)
{
    clear_definition(&w->definition);
    resource_clear(w->steps);
    w->dirty = FALSE;
    w->runs = FALSE;
    w->updating = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(w->title), "");
    w->updating = FALSE;
    set_contents(w->input, "");
    set_contents(w->output, "");
    set_contents(w->trace, "");
    gtk_widget_set_visible(w->saved_panel, FALSE);
    sync_workflow_controls(w);
}

static gboolean can_replace(Workflows *w)
{
    if (w->pending || w->dirty || w->running) {
        message(w, "Save or discard the current changes or run first.");
        return FALSE;
    }
    return TRUE;
}

static void new_workflow(GtkWidget *source, Workflows *w)
{
    (void)source;
    if (!can_replace(w)) return;
    clear_editor(w);
    w->definition.ref.kind = FYODOR_RESOURCE_WORKFLOW;
    if (fyodor_uuid_generate(&w->definition.ref.id) != FYODOR_RESOURCE_OK) {
        message(w, "Could not allocate a workflow identifier.");
        return;
    }
    gtk_editable_set_text(GTK_EDITABLE(w->title), "Untitled workflow");
    add_step(NULL, w);
    catalog(w, FALSE, FALSE);
    message(w, "");
}

static void discard(GtkWidget *source, Workflows *w)
{
    (void)source;
    clear_editor(w);
    catalog(w, FALSE, FALSE);
    message(w, "");
}

static void save_definition(GtkWidget *source, Workflows *w)
{
    (void)source;
    Definition *d = &w->definition;
    capture(w);
    for (guint i = 0; i < d->count; ++i) {
        if (valid_step(d->items[i])) continue;
        show_step(w, i);
        message(w, "Check this step’s label, text limits, expected value and agent revision.");
        return;
    }
    const char *title = gtk_editable_get_text(GTK_EDITABLE(w->title));
    if (!*title || !wired(d)) {
        message(w, "Provide a title and valid earlier-step inputs.");
        return;
    }
    char *json = serialize(w);
    fyodor_resource_input input = {d->ref, w->app->scope, title, json, DEF_METADATA, DEF_ORIGIN};
    uint64_t revision;
    fyodor_store_result rc = fyodor_store_put(w->app->store, &input, d->revision, &revision);
    g_free(json);
    if (rc != FYODOR_STORE_OK) {
        message(w, resource_error(rc));
        return;
    }
    d->revision = revision;
    w->dirty = FALSE;
    w->runs = FALSE;
    show_step(w, w->index);
    catalog(w, FALSE, FALSE);
    message(w, "Saved the workflow definition.");
}

static void open_item(GtkWidget *source, Workflows *w)
{
    const fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(source), "ref");
    gboolean agent = ref->kind == FYODOR_RESOURCE_AGENT;
    if (!agent && !can_replace(w)) return;
    fyodor_resource_record record = {0};
    fyodor_store_result rc = fyodor_store_get(w->app->store, w->app->scope, ref, 0, &record);
    if (rc != FYODOR_STORE_OK) {
        message(w, resource_error(rc));
        return;
    }
    if (agent) {
        Step *s = w->definition.items[w->index];
        fyodor_resource_format(ref, s->agent, sizeof(s->agent));
        s->agent_revision = record.revision;
        show_agent(w, s);
        edited(NULL, w);
    } else if (w->runs) {
        char parent[URI_TEXT];
        fyodor_resource_format(&w->definition.ref, parent, sizeof(parent));
        sqlite3_stmt *s = query(w,
            "SELECT ?1->>'$.workflow.uri',?1->>'$.workflow.revision',?1->>'status',"
            "?1->>'input',?1->>'output',?1->>'error' WHERE json_valid(?1) "
            "AND ?1->>'kind'='workflow-run' AND ?1->>'schema'=1", record.content);
        if (s && sqlite3_step(s) == SQLITE_ROW && !g_strcmp0(field(s, 0), parent) &&
            field(s, 1) && field(s, 2) && field(s, 3) && field(s, 4) && field(s, 5)) {
            char *details = g_strdup_printf("Saved run  ·  revision %s  ·  %s\n%s\nInput\n%s\n\nOutput\n%s\n\nTrace\n%s",
                field(s, 1), field(s, 2), field(s, 5), field(s, 3), field(s, 4), record.content);
            set_contents(w->saved_run, details);
            g_free(details);
            gtk_widget_set_visible(w->saved_panel, TRUE);
            gtk_widget_grab_focus(w->saved_run);
            message(w, "Saved run opened for inspection.");
        } else message(w, "This saved run does not match the chosen workflow. Inspect it in Resources.");
        sqlite3_finalize(s);
    } else {
        Definition next = {0};
        if (parse_definition(w, record.content, &next)) {
            clear_editor(w);
            next.ref = *ref;
            next.revision = record.revision;
            w->definition = next;
            w->updating = TRUE;
            gtk_editable_set_text(GTK_EDITABLE(w->title), record.title);
            show_step(w, 0);
            message(w, "");
        } else message(w, "Unsupported workflow. Inspect its JSON in Resources.");
    }
    fyodor_resource_record_free(&record);
}

static gboolean matches(Workflows *w, const fyodor_resource_summary *item)
{
    fyodor_resource_record record = {0};
    if (fyodor_store_get(w->app->store, w->app->scope, &item->ref, item->revision, &record) != FYODOR_STORE_OK)
        return FALSE;
    sqlite3_stmt *stmt = query(w,
        "SELECT ?1->>'$.workflow_studio.kind',?1->>'$.workflow_studio.workflow' "
        "WHERE ?1->>'$.workflow_studio.version'=1", record.metadata);
    gboolean ok = stmt && sqlite3_step(stmt) == SQLITE_ROW &&
        !g_strcmp0(field(stmt, 0), w->runs ? "run" : "definition");
    if (ok && w->runs) {
        char uri[URI_TEXT];
        fyodor_resource_format(&w->definition.ref, uri, sizeof(uri));
        ok = !g_strcmp0(uri, field(stmt, 1));
    }
    sqlite3_finalize(stmt);
    fyodor_resource_record_free(&record);
    return ok;
}

static void catalog(Workflows *w, gboolean agents, gboolean next)
{
    GtkWidget *list = agents ? w->profiles : w->catalog;
    char *after = agents ? w->agent_after : w->after;
    if (!next) *after = '\0';
    resource_clear(list);
    size_t added = 0;
    for (unsigned page = 0; page < 25; ++page) {
        fyodor_resource_summary *items = NULL;
        size_t count = 0;
        fyodor_store_result rc = fyodor_store_list(w->app->store, w->app->scope,
            *after ? after : NULL, 25, &items, &count);
        if (rc != FYODOR_STORE_OK) {
            message(w, resource_error(rc));
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            const fyodor_resource_ref *ref = &items[i].ref;
            if (ref->kind != (agents ? FYODOR_RESOURCE_AGENT : FYODOR_RESOURCE_WORKFLOW) ||
                (!agents && !matches(w, &items[i]))) continue;
            GtkWidget *row = item_button(w, items[i].title, G_CALLBACK(open_item));
            fyodor_resource_ref *copy = g_new(fyodor_resource_ref, 1);
            *copy = *ref;
            g_object_set_data_full(G_OBJECT(row), "ref", copy, g_free);
            append(list, row);
            ++added;
        }
        if (count < 25) *after = '\0';
        else fyodor_resource_format(&items[count-1].ref, after, URI_TEXT);
        fyodor_resource_summaries_free(items, count);
        if (!*after || added >= 12) break;
    }
    if (!added) append(list, resource_label(agents ? "No saved agents on this page." :
        w->runs ? "No saved runs on this page." : "No saved workflows on this page.", "muted"));
    resource_fit_list(list);
    gtk_widget_set_sensitive(agents ? w->more_agents : w->next, *after != '\0');
}

static void browse(GtkWidget *source, Workflows *w)
{
    if (source == w->history) w->runs = TRUE;
    if (source == w->definitions) w->runs = FALSE;
    sync_workflow_controls(w);
    catalog(w, source == w->more_agents, source == w->next || source == w->more_agents);
}

static gboolean current(Workflows *w, const fyodor_resource_ref *ref, uint64_t revision)
{
    fyodor_resource_record head = {0};
    gboolean ok = fyodor_store_get(w->app->store, w->app->scope, ref, 0, &head) == FYODOR_STORE_OK
        && head.revision == revision;
    fyodor_resource_record_free(&head);
    return ok;
}

static char *model_snapshot(Workspace *app)
{
    for (size_t i = 0; i < app->models.count; ++i) {
        const nya_model *m = &app->models.models[i];
        if (g_strcmp0(m->path, app->model_path) || !m->generation_supported) continue;
        const nya_llm_context *ctx = m->generation_context;
        GString *model = g_string_new(NULL);
        g_string_append_printf(model, "{\"process_id\":%" PRIu64 ",\"file_size\":%" PRIu64 ",\"path\":", m->id, m->file_size);
        quoted(model, m->path);
        g_string_append(model, ",\"format\":");
        quoted(model, nya_model_format_name(m->format));
        g_string_append(model, ",\"architecture\":");
        quoted(model, m->architecture);
        g_string_append(model, ",\"compute_at_start\":");
        quoted(model, ctx ? nya_compute_name(ctx->compute) : "external");
        g_string_append_c(model, '}');
        return g_string_free(model, FALSE);
    }
    return NULL;
}

static void free_run(Run *run)
{
    if (!run) return;
    if (run->approval) gtk_window_destroy(GTK_WINDOW(run->approval));
    g_free(run->endpoint);
    g_free(run->current);
    g_free(run->model);
    g_free(run->input);
    for (guint i = 0; i < STEPS; ++i) g_free(run->outputs[i]);
    g_string_free(run->trace, TRUE);
    g_string_free(run->log, TRUE);
    g_free(run);
}

static void finish(Workflows *w, const char *status, const char *error)
{
    Run *r = w->running;
    char uri[URI_TEXT];
    fyodor_resource_format(&w->definition.ref, uri, sizeof(uri));
    char *definition = serialize(w);
    GString *json = g_string_new(NULL);
    g_string_append_printf(json, "{\"schema\":1,\"kind\":\"workflow-run\",\"workflow\":{\"namespace\":\"%s\","
        "\"uri\":\"%s\",\"revision\":\"%" PRIu64 "\"},\"definition\":%s,\"input\":",
        w->app->scope, uri, w->definition.revision, definition);
    g_free(definition);
    quoted(json, r->input);
    g_string_append_printf(json, ",\"model\":%s,\"status\":\"%s\",\"steps\":[%s],\"output\":",
        r->model ? r->model : "null", status, r->trace->str);
    const char *last = r->index ? r->outputs[r->index-1] : "";
    quoted(json, last);
    g_string_append(json, ",\"error\":");
    quoted(json, error);
    gint64 end = g_get_real_time()/1000;
    g_string_append_printf(json, ",\"started_at\":%" G_GINT64_FORMAT ",\"finished_at\":%" G_GINT64_FORMAT "}",
        r->started, MAX(end, r->started));
    set_contents(w->output, last);
    set_contents(w->trace, r->log->str);
    if (json->len <= FYODOR_STORE_CONTENT_LIMIT) {
        w->pending = g_string_free(json, FALSE);
        message(w, *error ? error : "Workflow completed. Save the run to keep its inputs, outputs and trace.");
    } else {
        g_string_free(json, TRUE);
        message(w, "This run exceeds the 1 MiB record limit. Copy the output before leaving.");
    }
    free_run(r);
    w->running = NULL;
    sync_workflow_controls(w);
}

static void advance(Workflows *w);

/* Each asynchronous callback finishes exactly one step. Only completed
 * outputs can become inputs to later steps. A failed check ends the run. */
static void record_step(Workflows *w, const char *output, const char *status, const char *error)
{
    Run *r = w->running;
    Step *s = w->definition.items[r->index];
    gboolean completed = !strcmp(status, "completed");
    const char *agent = s->op == AGENT && completed ? agent_last_run(w->app) : NULL;
    if (strlen(output) > 65536 || strlen(error) > 4096 || (agent && strlen(agent) > 524288)) {
        finish(w, "limit", "Step output exceeds the workflow record limit.");
        return;
    }
    if (s->op == AGENT && completed && !agent) {
        finish(w, "failed", "Agent execution did not return a trace.");
        return;
    }
    GString *trace = r->trace;
    gsize begin = trace->len;
    g_string_append_printf(trace, "%s{\"id\":\"%s\",\"status\":\"%s\",\"input\":", begin ? "," : "", s->id, status);
    quoted(trace, r->current);
    g_string_append(trace, ",\"output\":");
    quoted(trace, output);
    g_string_append(trace, ",\"error\":");
    quoted(trace, error);
    if (s->op == GENERATE && completed) {
        gint64 duration = (g_get_monotonic_time()-r->request_start)/1000;
        g_string_append_printf(trace, ",\"request_ms\":%" G_GINT64_FORMAT ",\"prompt_tokens\":%zu,\"generated_tokens\":%zu",
            duration, w->app->prompt_tokens, w->app->generated_tokens);
    } else g_string_append(trace, ",\"request_ms\":null,\"prompt_tokens\":null,\"generated_tokens\":null");
    g_string_append_printf(trace, ",\"agent_run\":%s}", agent ? agent : "null");
    if (trace->len > 524286) {
        g_string_truncate(trace, begin);
        finish(w, "limit", "Workflow reached its 512 KiB trace limit.");
        return;
    }
    g_string_append_printf(r->log, "%u  ·  %s  ·  %s\n%s\n\n", r->index+1, s->name, status, completed ? output : error);
    if (!completed) {
        finish(w, status, error);
        return;
    }
    r->outputs[r->index++] = g_strdup(output);
    g_clear_pointer(&r->current, g_free);
    set_contents(w->trace, r->log->str);
    advance(w);
}

static void step_done(Workspace *app, gboolean ok, const char *status)
{
    Workflows *w = app->workflows_state;
    char *output = contents(w->output);
    if (ok) record_step(w, output, "completed", "");
    else record_step(w, "", !g_strcmp0(status, "Stopped") ? "stopped" : "failed", status ? status : "Step failed.");
    g_free(output);
}

static void agent_decision(GtkDialog *dialog, int response, Workflows *w)
{
    Run *r = w->running;
    r->approval = NULL;
    gtk_window_destroy(GTK_WINDOW(dialog));
    if (response != GTK_RESPONSE_ACCEPT) {
        record_step(w, "", "stopped", "Agent step cancelled before sending its input.");
        return;
    }
    Step *s = w->definition.items[r->index];
    fyodor_resource_ref ref;
    if (w->app->run || w->app->loading || !r->endpoint || g_strcmp0(r->endpoint, remote_url(w->app)) ||
        fyodor_resource_parse(s->agent, strlen(s->agent), &ref) != FYODOR_RESOURCE_OK ||
        !current(w, &ref, s->agent_revision) ||
        !run_agent(w->app, &ref, s->agent_revision, r->current, w->output, step_done))
        record_step(w, "", "failed", "Check the pinned agent revision and connection.");
}

/* A workflow may come from an imported package. Show the actual resolved
 * input before every endpoint call, including outputs of local models. */
static void approve_agent(Workflows *w, Step *s)
{
    Run *r = w->running;
    g_free(r->endpoint);
    r->endpoint = g_strdup(remote_url(w->app));
    if (!r->endpoint) {
        record_step(w, "", "failed", "Choose an endpoint in Settings before running an agent.");
        return;
    }
    GtkWidget *dialog = gtk_dialog_new_with_buttons("Review agent step", w->app->window,
        GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT, "Cancel", GTK_RESPONSE_CANCEL,
        "Send and run", GTK_RESPONSE_ACCEPT, NULL);
    r->approval = dialog;
    gtk_dialog_set_default_response(GTK_DIALOG(dialog), GTK_RESPONSE_CANCEL);
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, "dialog");
    gtk_widget_set_size_request(panel, 300, -1);
    char *description = g_strdup_printf("Send this input and the saved agent instructions to the endpoint? "
        "The agent may use its configured tools.\n\n%s\n%s  ·  revision %" PRIu64,
        r->endpoint, s->agent, s->agent_revision);
    append(panel, resource_label(description, NULL));
    g_free(description);
    GtkWidget *review = text_view(NULL);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(review), FALSE);
    set_contents(review, r->current);
    append(panel, resource_scroll(review, 155));
    append(gtk_dialog_get_content_area(GTK_DIALOG(dialog)), panel);
    g_signal_connect(dialog, "response", G_CALLBACK(agent_decision), w);
    gtk_window_present(GTK_WINDOW(dialog));
}

static void advance(Workflows *w)
{
    Run *r = w->running;
    Definition *d = &w->definition;
    if (r->index == d->count) {
        finish(w, "completed", "");
        return;
    }
    Step *s = d->items[r->index];
    int src = binding(d, r->index);
    if (src < -1) {
        finish(w, "failed", "An earlier output is unavailable.");
        return;
    }
    r->current = g_strconcat(s->prefix, src < 0 ? r->input : r->outputs[src], s->suffix, NULL);
    if (strlen(r->current) > 65536) {
        finish(w, "limit", "Composed step input exceeds 64 KiB.");
        return;
    }
    char *progress = g_strdup_printf("Step %u of %u  ·  %s", r->index+1, d->count, s->name);
    message(w, progress);
    g_free(progress);
    if (s->op == GENERATE) {
        nya_generation_request request = {0};
        request.prompt = r->current;
        request.max_tokens = (size_t)s->settings[LIMIT];
        request.seed = (uint64_t)s->settings[SEED];
        request.top_k = (size_t)s->settings[TOP_K];
        request.top_p = (float)s->settings[TOP_P];
        request.temperature = (float)s->settings[TEMP];
        r->request_start = g_get_monotonic_time();
        if (!run_configured(w->app, &request, w->output, step_done))
            record_step(w, "", "failed", "Could not start generation. Check the prompt and model.");
        return;
    }
    if (s->op == AGENT) {
        approve_agent(w, s);
        return;
    }
    const char *reason = NULL;
    if (s->op == CHECK && !evaluation_check(checks[s->check], s->expected, s->pointer, r->current, &reason))
        record_step(w, "", "failed", reason ? reason : "Check failed.");
    else record_step(w, r->current, "completed", "");
}

static void execute(GtkWidget *source, Workflows *w)
{
    (void)source;
    Workspace *app = w->app;
    Definition *d = &w->definition;
    if (!can_replace(w)) return;
    if (app->run || app->loading) {
        message(w, "Wait for the current request to finish.");
        return;
    }
    if (!d->revision || !current(w, &d->ref, d->revision)) {
        message(w, "Save or reopen the latest workflow revision first.");
        return;
    }
    gboolean needs_model = FALSE;
    for (guint i = 0; i < d->count; ++i) {
        Step *s = d->items[i];
        if (s->op == GENERATE) needs_model = TRUE;
        if (s->op == AGENT) {
            fyodor_resource_ref ref;
            if (fyodor_resource_parse(s->agent, strlen(s->agent), &ref) != FYODOR_RESOURCE_OK ||
                !current(w, &ref, s->agent_revision)) {
                message(w, "A saved agent changed. Review and select its current revision first.");
                return;
            }
        }
    }
    char *input = contents(w->input);
    if (strlen(input) > 8192) {
        message(w, "Run input exceeds 8 KiB.");
        g_free(input);
        return;
    }
    char *model = needs_model ? model_snapshot(app) : NULL;
    if (needs_model && !model) {
        message(w, "Load and select a generation model in Models first.");
        g_free(input);
        return;
    }
    Run *run = g_new0(Run, 1);
    run->model = model;
    run->input = input;
    run->trace = g_string_new(NULL);
    run->log = g_string_new(NULL);
    run->started = g_get_real_time()/1000;
    w->running = run;
    set_contents(w->output, "");
    set_contents(w->trace, "");
    sync_workflow_controls(w);
    advance(w);
}

static void discard_run(GtkWidget *source, Workflows *w)
{
    (void)source;
    g_clear_pointer(&w->pending, g_free);
    set_contents(w->trace, "");
    set_contents(w->output, "");
    message(w, "");
    sync_workflow_controls(w);
}

static void save_run(GtkWidget *source, Workflows *w)
{
    (void)source;
    if (!w->pending) return;
    fyodor_resource_ref ref = {0};
    ref.kind = FYODOR_RESOURCE_WORKFLOW;
    if (fyodor_uuid_generate(&ref.id) != FYODOR_RESOURCE_OK) {
        message(w, "Could not allocate a run identifier.");
        return;
    }
    char uri[URI_TEXT];
    fyodor_resource_format(&w->definition.ref, uri, sizeof(uri));
    char *metadata = g_strdup_printf("{\"workflow_studio\":{\"version\":1,\"kind\":\"run\",\"workflow\":\"%s\"}}", uri);
    char *title = g_strdup_printf("Run  ·  %.200s", gtk_editable_get_text(GTK_EDITABLE(w->title)));
    char *clean = g_utf8_make_valid(title, -1);
    fyodor_resource_input input = {ref, w->app->scope, clean, w->pending, metadata, RUN_ORIGIN};
    uint64_t revision;
    fyodor_store_result rc = fyodor_store_put(w->app->store, &input, 0, &revision);
    g_free(metadata);
    g_free(title);
    g_free(clean);
    if (rc != FYODOR_STORE_OK) {
        message(w, resource_error(rc));
        return;
    }
    g_clear_pointer(&w->pending, g_free);
    message(w, "Saved the workflow run.");
    w->runs = TRUE;
    catalog(w, FALSE, FALSE);
    sync_workflow_controls(w);
}

static GtkWidget *text_area(Workflows *w, GtkWidget **out, int height, gboolean editable, gboolean tracked)
{
    *out = text_view(NULL);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(*out), editable);
    if (tracked) g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(*out)), "changed", G_CALLBACK(edited), w);
    GtkWidget *panel = resource_scroll(*out, height);
    gtk_widget_add_css_class(panel, "prompt");
    return panel;
}

static GtkWidget *entry(Workflows *w, const char *hint)
{
    GtkWidget *widget = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(widget), hint);
    gtk_widget_add_css_class(widget, "search");
    g_signal_connect(widget, "changed", G_CALLBACK(edited), w);
    return widget;
}

static GtkWidget *library(Workflows *w)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    gtk_widget_set_valign(panel, GTK_ALIGN_START);
    GtkWidget *nav = box(GTK_ORIENTATION_HORIZONTAL, 4, "tabs");
    append(nav, w->definitions = control(w, "Definitions", NULL, G_CALLBACK(browse)));
    append(nav, w->history = control(w, "Runs", NULL, G_CALLBACK(browse)));
    append(nav, w->next = control(w, "Next", "flat", G_CALLBACK(browse)));
    append(panel, nav);
    w->catalog = box(GTK_ORIENTATION_VERTICAL, 3, NULL);
    append(panel, resource_scroll(w->catalog, 135));
    append(panel, control(w, "New workflow", "primary", G_CALLBACK(new_workflow)));
    w->outline = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    append(w->outline, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL));
    append(w->outline, w->revision = resource_label("", "type"));
    append(w->outline, w->title = entry(w, "Workflow title"));
    GtkWidget *edit_row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(edit_row, w->save = control(w, "Save", "primary", G_CALLBACK(save_definition)));
    append(edit_row, control(w, "Discard", NULL, G_CALLBACK(discard)));
    append(w->outline, edit_row);
    append(w->outline, resource_label("Steps", "section"));
    w->steps = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    append(w->outline, resource_scroll(w->steps, 154));
    GtkWidget *tools = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(tools, w->op = gtk_drop_down_new_from_strings(titles));
    append(tools, w->add = control(w, "Add", NULL, G_CALLBACK(add_step)));
    append(w->outline, tools);
    append(panel, w->outline);
    return panel;
}

static GtkWidget *editor(Workflows *w)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    gtk_widget_set_valign(panel, GTK_ALIGN_START);
    append(panel, w->form = resource_label("Step settings", "section"));
    GtkWidget *order = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(order, w->up = control(w, "Up", NULL, G_CALLBACK(rearrange)));
    append(order, w->down = control(w, "Down", NULL, G_CALLBACK(rearrange)));
    append(order, w->remove = control(w, "Remove", "flat", G_CALLBACK(rearrange)));
    append(panel, order);
    append(panel, w->name = entry(w, "Step name"));
    GtkWidget *binding_row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(binding_row, resource_label("Input from", "name"));
    append(binding_row, w->source = gtk_drop_down_new(NULL, NULL));
    g_signal_connect(w->source, "notify::selected", G_CALLBACK(picked), w);
    append(panel, binding_row);
    append(panel, resource_label("Prefix", "muted"));
    append(panel, text_area(w, &w->prefix, 74, TRUE, TRUE));
    append(panel, resource_label("Suffix", "muted"));
    append(panel, text_area(w, &w->suffix, 74, TRUE, TRUE));
    w->generation = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
    for (guint i = 0; i < SETTING_COUNT; ++i) {
        GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
        append(row, resource_label(options[i].label, "muted"));
        GtkWidget *spin = gtk_spin_button_new_with_range(options[i].min, options[i].max, i < TOP_K ? 0.01 : 1);
        if (i < TOP_K) gtk_spin_button_set_digits(GTK_SPIN_BUTTON(spin), 6);
        gtk_editable_set_width_chars(GTK_EDITABLE(spin), i == SEED ? 16 : 8);
        g_signal_connect(spin, "value-changed", G_CALLBACK(edited), w);
        append(row, w->settings[i] = spin);
        append(w->generation, row);
    }
    append(panel, w->generation);
    w->test = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
    append(w->test, w->type = gtk_drop_down_new_from_strings(checks));
    g_signal_connect(w->type, "notify::selected", G_CALLBACK(picked), w);
    append(w->test, w->pointer = entry(w, "JSON pointer, e.g. /items/0"));
    append(w->test, resource_label("Expected text or JSON value", "muted"));
    append(w->test, text_area(w, &w->expected, 90, TRUE, TRUE));
    append(panel, w->test);
    w->agent = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
    append(w->agent, w->agent_label = resource_label("", "muted"));
    w->profiles = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    append(w->agent, resource_scroll(w->profiles, 120));
    append(w->agent, w->more_agents = control(w, "Next agents", NULL, G_CALLBACK(browse)));
    append(panel, w->agent);
    return panel;
}

static GtkWidget *runner(Workflows *w)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    append(panel, resource_label("Run saved workflow", "section"));
    append(panel, resource_label("Each step receives the run input or an earlier result. Agent steps send their composed input to the configured connection.", "muted"));
    append(panel, text_area(w, &w->input, 96, TRUE, FALSE));
    append(panel, w->run = control(w, "Run workflow", "primary", G_CALLBACK(execute)));
    w->pending_actions = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(w->pending_actions, control(w, "Save run", NULL, G_CALLBACK(save_run)));
    append(w->pending_actions, control(w, "Discard run", NULL, G_CALLBACK(discard_run)));
    append(panel, w->pending_actions);
    append(panel, resource_label("Output", "name"));
    append(panel, text_area(w, &w->output, 130, FALSE, FALSE));
    GtkWidget *details = gtk_expander_new("Step results");
    gtk_expander_set_child(GTK_EXPANDER(details), text_area(w, &w->trace, 180, FALSE, FALSE));
    append(panel, details);
    return panel;
}

GtkWidget *build_workflows(Workspace *app)
{
    Workflows *w = g_new0(Workflows, 1);
    if (sqlite3_open(":memory:", &w->db) != SQLITE_OK) {
        sqlite3_close(w->db);
        g_free(w);
        return resource_label("Could not initialize the workflow reader.", "empty");
    }
    w->app = app;
    app->workflows_state = w;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    append(page, w->status = resource_label("", "bar"));
    message(w, "");
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    append(body, resource_label("Workflow studio", "heading"));
    append(body, resource_label("Compose text, run a model and check results in a sequence of up to 12 steps.", "muted"));
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 16, NULL);
    append(columns, w->body = library(w));
    append(columns, w->edit = editor(w));
    append(body, columns);
    append(body, w->saved_panel = text_area(w, &w->saved_run, 205, FALSE, FALSE));
    gtk_widget_set_visible(w->saved_panel, FALSE);
    append(body, w->launch = runner(w));
    append(page, resource_page(body, columns));
    g_signal_connect(page, "map", G_CALLBACK(browse), w);
    sync_workflow_controls(w);
    return page;
}

gboolean workflows_dirty(Workspace *app)
{
    Workflows *w = app->workflows_state;
    return w && (w->dirty || w->pending || w->running);
}

void workflows_cleanup(Workspace *app)
{
    Workflows *w = app->workflows_state;
    if (!w) return;
    clear_definition(&w->definition);
    free_run(w->running);
    g_free(w->pending);
    sqlite3_close(w->db);
    g_free(w);
    app->workflows_state = NULL;
}

gboolean workflows_test(Workspace *app)
{
    Workflows *w = app->workflows_state;
    if (!app->testing || !w) return FALSE;
    new_workflow(NULL, w);
    set_contents(w->prefix, "Hello ");
    gtk_drop_down_set_selected(GTK_DROP_DOWN(w->op), CHECK);
    add_step(w->add, w);
    set_contents(w->expected, "Hello world");
    rearrange(w->up, w);
    if (w->index != 1 || !wired(&w->definition)) return FALSE;
    save_definition(NULL, w);
    if (w->definition.revision != 1) return FALSE;
    char *json = serialize(w);
    Definition parsed = {0};
    gboolean ok = parse_definition(w, json, &parsed) && parsed.count == 2 && binding(&parsed, 1) == 0;
    clear_definition(&parsed);
    g_free(json);
    if (!ok) return FALSE;
    set_contents(w->input, "world");
    execute(NULL, w);
    if (!w->pending || !strstr(w->pending, "\"output\":\"Hello world\"") ||
        !strstr(w->pending, "\"status\":\"completed\"")) return FALSE;
    save_run(NULL, w);
    if (w->pending) return FALSE;
    set_contents(w->input, "other");
    execute(NULL, w);
    ok = w->pending && strstr(w->pending, "\"status\":\"failed\"");
    discard_run(NULL, w);
    return ok;
}
