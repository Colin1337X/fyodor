/* Local evaluation definitions and reviewable runs use schema 1 of the
 * workspace resources. Generation goes through the shared local engine. */
#include "gui.h"
#include "report_json.h"
#include <math.h>
#include <stdarg.h>

static Json *parse(const char *text)
{
    return parse_document(text, 10000);
}

static gboolean equal(const Json *a, const Json *b)
{
    if (!a || !b) return FALSE;
    if ((typed(a, "integer") || typed(a, "real")) && (typed(b, "integer") || typed(b, "real")))
        return g_ascii_strtod(a->value, NULL) == g_ascii_strtod(b->value, NULL);
    if (strcmp(a->type, b->type) || g_strcmp0(a->value, b->value) || length(a) != length(b)) return FALSE;
    if (a->children) {
        GHashTableIter iterator;
        gpointer key, value;
        g_hash_table_iter_init(&iterator, a->children);
        while (g_hash_table_iter_next(&iterator, &key, &value))
            if (!equal(value, child(b, key))) return FALSE;
    }
    return TRUE;
}

static gboolean valid_pointer(const char *path)
{
    if (!path || (*path && *path != '/') || strlen(path) > 512) return FALSE;
    int parts = 0;
    for (; *path; ++path) {
        if (*path == '/' && ++parts > 32) return FALSE;
        if (*path == '~' && path[1] != '0' && path[1] != '1') return FALSE;
    }
    return TRUE;
}

static Json *resolve(Json *root, const char *path)
{
    if (!*path) return root;
    char **keys = g_strsplit(path, "/", -1);
    for (guint i = 1; keys[i] && root; ++i) {
        char *out = keys[i];
        for (char *p = keys[i]; *p; ++p) {
            if (*p == '~') *out++ = *++p == '1' ? '/' : '~';
            else *out++ = *p;
        }
        *out = '\0';
        root = child(root, keys[i]);
    }
    g_strfreev(keys);
    return root;
}

gboolean evaluation_check(const char *type, const char *expected, const char *pointer,
                          const char *output, const char **reason)
{
    const char *failure = "Output did not match the check.";
    gboolean pass = FALSE;
    if (!type || !output) failure = "Missing check or output.";
    else if (!strcmp(type, "exact")) pass = !g_strcmp0(output, expected);
    else if (!strcmp(type, "contains")) pass = expected && *expected && strstr(output, expected);
    else if (!strcmp(type, "manual")) failure = "Needs human review.";
    else if (!strcmp(type, "json") || !strcmp(type, "pointer")) {
        Json *root = parse(output);
        if (!root) failure = "Invalid JSON or exceeded the 32-level / 10,000-value limit.";
        else if (!strcmp(type, "json")) pass = TRUE;
        else if (!valid_pointer(pointer)) failure = "Invalid JSON pointer.";
        else {
            Json *target = resolve(root, pointer), *goal = parse(expected);
            pass = equal(target, goal);
            if (!target) failure = "JSON pointer was not present.";
            else if (!goal) failure = "Invalid expected JSON.";
            json_free(goal);
        }
        json_free(root);
    } else failure = "Unsupported check.";
    if (reason) *reason = pass ? "Check passed." : failure;
    return pass;
}


typedef struct {
    char id[FYODOR_UUID_TEXT_CAPACITY];
    char *label, *prompt, *expected, *pointer;
    guint check;
} Case;

static const char *const checks[] = {"manual", "exact", "contains", "json", "pointer", NULL};
static const char *const parameters[] = {"temperature", "top_p", "top_k", "max_tokens", "seed"};
static const char *const defaults[] = {"0", "1", "0", "64", "42"};
enum { TEMPERATURE, TOP_P, TOP_K, TOKENS, SEED, PARAMS };
typedef struct {
    Workspace *app;
    GtkWidget *tabs, *library, *editor, *review, *scope, *kind, *list, *more, *status;
    GtkWidget *mapping, *first, *count, *sampling, *source_seed, *as_dataset;
    GtkWidget *title, *case_label, *prompt, *expected, *pointer, *type, *position, *case_navigation;
    GtkWidget *params[PARAMS], *settings, *models, *new_dataset, *run, *save, *discard;
    GtkWidget *output, *results, *summary, *stop, *save_run, *progress, *package;
    GtkWidget *compare, *new_case, *delete_case;
    GPtrArray *cases;
    guint current, next, model_count;
    gboolean dirty, populating, dataset, running, stopping, reviewing;
    char name_space[65], after[FYODOR_RESOURCE_URI_CAPACITY];
    fyodor_resource_record record;
    char *provenance, *original_path, *paths[4], *run_json;
    nya_generation_request request;
    GString *report;
    gint64 start;
} Evaluation;

static void display(GtkWidget *target, const char *format, ...) G_GNUC_PRINTF(2, 3);
static void display(GtkWidget *target, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    char *text = g_strdup_vprintf(format, args);
    va_end(args);
    gtk_label_set_text(GTK_LABEL(target), text);
    gtk_widget_set_tooltip_text(target, text);
    g_free(text);
}

static const char *entry(GtkWidget *widget)
{
    return gtk_editable_get_text(GTK_EDITABLE(widget));
}

static void put(GtkWidget *widget, const char *text)
{
    gtk_editable_set_text(GTK_EDITABLE(widget), text);
}

static void free_case(gpointer data)
{
    Case *c = data;
    if (!c) return;
    g_free(c->label);
    g_free(c->prompt);
    g_free(c->expected);
    g_free(c->pointer);
    g_free(c);
}

static Case *new_case(const char *label_text, const char *prompt, guint check, const char *expected)
{
    Case *c = g_new0(Case, 1);
    char *id = g_uuid_string_random();
    g_strlcpy(c->id, id, sizeof(c->id));
    g_free(id);
    c->label = g_strdup(label_text);
    c->prompt = g_strdup(prompt);
    c->check = check;
    c->expected = g_strdup(expected);
    c->pointer = g_strdup("");
    return c;
}

static gboolean valid_case(const Case *c)
{
    if (strlen(c->label) > 512 || strlen(c->prompt) > 16384 || strlen(c->expected) > 8192 ||
        strlen(c->pointer) > 512 || c->check >= G_N_ELEMENTS(checks) - 1) return FALSE;
    if (c->check == 2) return *c->expected != '\0';
    if (c->check == 4) {
        if (!valid_pointer(c->pointer)) return FALSE;
        Json *expected = parse(c->expected);
        if (!expected) return FALSE;
        json_free(expected);
    }
    return TRUE;
}

static Case *read_case(const Json *node)
{
    Json *check = child(node, "check");
    const char *id = get(node, "id"), *type = get(check, "type");
    guint index = 0;
    while (checks[index] && strcmp(checks[index], type)) ++index;
    if (!checks[index] || !g_uuid_string_is_valid(id) || length(node) != 4 || length(check) != 3 ||
        !typed(child(node, "prompt"), "text") || !typed(child(node, "label"), "text") ||
        !typed(child(check, "expected"), "text") || !typed(child(check, "pointer"), "text")) return NULL;
    Case *c = new_case(get(node, "label"), get(node, "prompt"), index, get(check, "expected"));
    g_strlcpy(c->id, id, sizeof(c->id));
    g_free(c->pointer);
    c->pointer = g_strdup(get(check, "pointer"));
    if (valid_case(c)) return c;
    free_case(c);
    return NULL;
}

static void case_fields(GString *out, Case *c, gboolean result)
{
    g_string_append(out, result ? "{\"case_id\":" : "{\"id\":");
    quote(out, c->id);
    g_string_append(out, ",\"label\":"); quote(out, c->label);
    g_string_append(out, ",\"prompt\":"); quote(out, c->prompt);
    g_string_append(out, ",\"check\":{\"type\":"); quote(out, checks[c->check]);
    g_string_append(out, ",\"expected\":"); quote(out, c->expected);
    g_string_append(out, ",\"pointer\":"); quote(out, c->pointer);
    g_string_append_c(out, '}');
}

static void capture(Evaluation *e)
{
    if (e->current >= e->cases->len) return;
    Case *c = e->cases->pdata[e->current];
    g_free(c->label); c->label = g_strdup(entry(e->case_label));
    g_free(c->prompt); c->prompt = contents(e->prompt);
    g_free(c->expected); c->expected = contents(e->expected);
    g_free(c->pointer); c->pointer = g_strdup(entry(e->pointer));
    c->check = gtk_drop_down_get_selected(GTK_DROP_DOWN(e->type));
}

static void state(Evaluation *e)
{
    gtk_widget_set_sensitive(e->library, !e->running);
    gtk_widget_set_sensitive(e->editor, !e->running && !e->reviewing);
    gtk_widget_set_visible(e->stop, e->running);
    gtk_widget_set_sensitive(e->stop, !e->stopping);
    gtk_widget_set_visible(e->save_run, e->reviewing && !e->running);
    gtk_widget_set_sensitive(e->save_run, e->dirty);
    gtk_widget_set_visible(e->output, e->running);
    gtk_widget_set_visible(e->settings, !e->dataset);
    gtk_widget_set_visible(e->compare, !e->dataset);
    gtk_widget_set_sensitive(e->run, !e->dirty && e->record.revision && e->cases->len);
    gtk_widget_set_sensitive(e->save, e->dirty);
    gtk_widget_set_sensitive(e->discard, !e->running);
    gtk_widget_set_sensitive(e->package, !e->dirty && e->record.revision && !e->running);
    gtk_widget_set_sensitive(e->new_case, e->cases->len < (e->dataset ? 512u : 32u));
    gtk_widget_set_sensitive(e->delete_case, e->cases->len > 0);
    gtk_widget_set_sensitive(e->case_navigation, e->cases->len > 0);
    guint type = gtk_drop_down_get_selected(GTK_DROP_DOWN(e->type));
    gtk_widget_set_visible(e->pointer, type == 4);
    gtk_widget_set_visible(gtk_widget_get_parent(e->expected), type == 1 || type == 2 || type == 4);
    display(e->position, "%s  ·  %u of %u%s", e->dataset ? "Test dataset" : "Definition",
            e->cases->len ? e->current + 1 : 0, e->cases->len, e->dirty ? "  ·  Unsaved" : "");
}

static void edited(GObject *widget, Evaluation *e)
{
    (void)widget;
    if (e->populating) return;
    e->dirty = TRUE;
    state(e);
}

static void check_changed(GtkWidget *widget, GParamSpec *spec, Evaluation *e)
{
    (void)spec;
    edited(G_OBJECT(widget), e);
}

static void show_case(Evaluation *e, guint index)
{
    Case *c = index < e->cases->len ? e->cases->pdata[index] : NULL;
    e->current = c ? index : 0;
    e->populating = TRUE;
    put(e->case_label, c ? c->label : "");
    set_contents(e->prompt, c ? c->prompt : "");
    set_contents(e->expected, c ? c->expected : "");
    put(e->pointer, c ? c->pointer : "");
    gtk_drop_down_set_selected(GTK_DROP_DOWN(e->type), c ? c->check : 0);
    e->populating = FALSE;
    state(e);
}

static void navigate(GtkWidget *widget, Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    capture(e);
    guint i = e->current;
    if (widget == e->new_case) {
        if (e->cases->len >= (e->dataset ? 512u : 32u)) return;
        i = e->cases->len;
        g_ptr_array_add(e->cases, new_case("Untitled case", "", 0, ""));
        e->dirty = TRUE;
    } else if (!e->cases->len) return;
    else if (widget == e->delete_case) {
        g_ptr_array_remove_index(e->cases, i);
        if (i && i >= e->cases->len) --i;
        e->dirty = TRUE;
    } else if (g_object_get_data(G_OBJECT(widget), "previous")) {
        if (i) --i;
    } else if (i + 1 < e->cases->len) ++i;
    show_case(e, i);
}

static gboolean settings(Evaluation *e)
{
    char *end;
    double temp = g_ascii_strtod(entry(e->params[TEMPERATURE]), &end);
    if (*end || end == entry(e->params[TEMPERATURE]) || !isfinite(temp) || temp < 0. || temp > 5.) return FALSE;
    double p = g_ascii_strtod(entry(e->params[TOP_P]), &end);
    guint64 k, tokens, seed;
    if (*end || !isfinite(p) || p < G_MINFLOAT || p > 1. ||
        !g_ascii_string_to_unsigned(entry(e->params[TOP_K]), 10, 0, 1000000, &k, NULL) ||
        !g_ascii_string_to_unsigned(entry(e->params[TOKENS]), 10, 1, 4096, &tokens, NULL) ||
        !g_ascii_string_to_unsigned(entry(e->params[SEED]), 10, 0, 9007199254740991ULL, &seed, NULL)) return FALSE;
    e->request = (nya_generation_request){.max_tokens = (size_t)tokens, .seed = seed, .temperature = (float)temp,
                                          .top_p = (float)p, .top_k = (size_t)k};
    return TRUE;
}

static void append_settings(GString *out, Evaluation *e)
{
    char temperature[G_ASCII_DTOSTR_BUF_SIZE], p[G_ASCII_DTOSTR_BUF_SIZE];
    g_ascii_formatd(temperature, sizeof(temperature), "%.9g", e->request.temperature);
    g_ascii_formatd(p, sizeof(p), "%.9g", e->request.top_p);
    g_string_append_printf(out, "\"settings\":{\"temperature\":%s,\"top_p\":%s,\"top_k\":%zu,"
                           "\"max_tokens\":%zu,\"seed\":%" G_GUINT64_FORMAT "}", temperature, p,
                           e->request.top_k, e->request.max_tokens, (guint64)e->request.seed);
}

static char *serialize(Evaluation *e, gboolean dataset)
{
    capture(e);
    if (!dataset && !settings(e)) {
        display(e->status, "Check sampling settings and seed. Use 1–4096 tokens.");
        return NULL;
    }
    GString *out = g_string_new("{\"schema\":1,\"kind\":");
    quote(out, dataset ? "evaluation-dataset" : "definition");
    if (!dataset) { g_string_append_c(out, ','); append_settings(out, e); }
    g_string_append(out, ",\"cases\":[");
    for (guint i = 0; i < e->cases->len; ++i) {
        Case *c = e->cases->pdata[i];
        if (!valid_case(c)) {
            display(e->status, "Check case %u. Verify lengths, expected value and JSON pointer.", i + 1);
            show_case(e, i);
            g_string_free(out, TRUE);
            return NULL;
        }
        if (i) g_string_append_c(out, ',');
        case_fields(out, c, FALSE);
        g_string_append_c(out, '}');
    }
    g_string_append(out, "]}");
    if (out->len > FYODOR_STORE_CONTENT_LIMIT) {
        display(e->status, "Reduce this resource to 1 MiB or less.");
        g_string_free(out, TRUE);
        return NULL;
    }
    return g_string_free(out, FALSE);
}

static GtkWidget *wrap(const char *text, const char *style)
{
    GtkWidget *w = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(w), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(w), PANGO_WRAP_WORD_CHAR);
    return w;
}

static void empty(GtkWidget *container)
{
    GtkWidget *w;
    while ((w = gtk_widget_get_first_child(container))) gtk_box_remove(GTK_BOX(container), w);
}

static void clear(Evaluation *e)
{
    fyodor_resource_record_free(&e->record);
    e->record = (fyodor_resource_record){0};
    g_clear_pointer(&e->run_json, g_free);
    g_clear_pointer(&e->provenance, g_free);
    g_ptr_array_set_size(e->cases, 0);
    empty(e->results);
    e->dirty = e->reviewing = e->dataset = FALSE;
    e->current = 0;
    e->populating = TRUE;
    put(e->title, "Untitled evaluation");
    for (guint i = 0; i < PARAMS; ++i) put(e->params[i], defaults[i]);
    e->populating = FALSE;
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(e->progress), 0.);
    display(e->summary, "Run a saved definition to compare outputs.");
}

static gboolean available(Evaluation *e)
{
    if (!e->dirty && !e->running) return TRUE;
    display(e->status, "Save or discard changes before opening another evaluation.");
    return FALSE;
}

static void start_new(GtkWidget *widget, Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    if (e->running || (widget != e->discard && !available(e))) return;
    clear(e);
    e->dataset = widget == e->new_dataset;
    if (e->dataset) put(e->title, "Untitled test dataset");
    e->dirty = FALSE;
    g_ptr_array_add(e->cases, new_case("Case 1", "", 0, ""));
    show_case(e, 0);
    gtk_stack_set_visible_child(GTK_STACK(e->tabs), e->editor);
    display(e->status, "Add a prompt and a check. Save before running.");
}

static void copy_spec(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Evaluation *e = app->evaluations_state;
    fyodor_resource_record_free(&e->record);
    e->record = (fyodor_resource_record){0};
    char *copy = g_strdup_printf("%s · copy", entry(e->title));
    put(e->title, copy);
    g_free(copy);
    e->dirty = TRUE;
    state(e);
    display(e->status, "New copy. Save to keep it.");
}

static const char *const verdicts[] = {"unreviewed", "pass", "fail", NULL};

static void mark_review(GObject *object, Evaluation *e)
{
    g_object_set_data(object, "edited", GINT_TO_POINTER(1));
    edited(object, e);
}

static void review_changed(GtkWidget *widget, GParamSpec *spec, Evaluation *e)
{
    (void)spec;
    mark_review(G_OBJECT(widget), e);
}

static gboolean render_review(Evaluation *e, Json *run)
{
    Json *results = child(run, "results"), *models = child(run, "models");
    if (!typed(results, "array") || length(results) > 128 || !typed(models, "array") ||
        !length(models) || length(models) > 4) return FALSE;
    guint counts[4][4] = {{0}};
    for (guint i = 0; i < length(results); ++i) {
        Json *r = item(results, i);
        guint64 model;
        if (!g_ascii_string_to_unsigned(get(r, "model_index"), 10, 0, length(models) - 1, &model, NULL)) return FALSE;
        guint status = 0;
        while (verdicts[status] && strcmp(verdicts[status], get(r, "status"))) ++status;
        ++counts[model][status];
    }
    empty(e->results);
    GString *info = g_string_new(NULL);
    g_string_append_printf(info, "%s  ·  %s  ·  %u of %s results", entry(e->title), get(run, "status"),
                           length(results), get(run, "planned"));
    for (guint m = 0; m < length(models); ++m) {
        char *base = g_path_get_basename(get(item(models, m), "path"));
        g_string_append_printf(info, "\n%s  ·  %u pass  ·  %u fail  ·  %u pending  ·  %u errors",
                               base, counts[m][1], counts[m][2], counts[m][0], counts[m][3]);
        g_free(base);
    }
    gtk_label_set_text(GTK_LABEL(e->summary), info->str);
    g_string_free(info, TRUE);
    for (guint i = 0; i < length(results); ++i) {
        Json *r = item(results, i), *check = child(r, "check");
        Json *model = child(models, get(r, "model_index"));
        GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 7, "card");
        GtkWidget *title = wrap("", "name");
        display(title, "%s  ·  %s", get(r, "label"), get(r, "status"));
        append(panel, title);
        GtkWidget *metrics = wrap("", "muted");
        display(metrics, "%s\n%s ms  ·  %s input tokens  ·  %s output tokens  ·  %s tokens/s\n%s",
                get(model, "path"), get(r, "latency_ms"), get(r, "prompt_tokens"), get(r, "generated_tokens"),
                get(r, "observed_tokens_per_second"), get(r, "reason"));
        append(panel, metrics);
        GtkWidget *details = gtk_expander_new("Prompt, check and output");
        GtkWidget *text = wrap("", NULL);
        display(text, "%s\n\n%s %s  %s\n\n%s%s", get(r, "prompt"), get(check, "type"), get(check, "pointer"),
                get(check, "expected"), get(r, "text"), typed(child(r, "output_truncated"), "true") ?
                "\nSaved prefix only. The check used the complete output." : "");
        gtk_label_set_selectable(GTK_LABEL(text), TRUE);
        gtk_expander_set_child(GTK_EXPANDER(details), text);
        append(panel, details);
        if (!strcmp(get(check, "type"), "manual") && strcmp(get(r, "status"), "error")) {
            const char *choices[] = {"Needs review", "Pass", "Fail", NULL};
            GtkWidget *verdict = gtk_drop_down_new_from_strings(choices);
            for (guint v = 0; verdicts[v]; ++v)
                if (!strcmp(verdicts[v], get(r, "status"))) gtk_drop_down_set_selected(GTK_DROP_DOWN(verdict), v);
            g_signal_connect(verdict, "notify::selected", G_CALLBACK(review_changed), e);
            append(panel, verdict);
            g_object_set_data(G_OBJECT(panel), "verdict", verdict);
        }
        GtkWidget *note = gtk_entry_new();
        gtk_entry_set_placeholder_text(GTK_ENTRY(note), "Review note");
        gtk_widget_add_css_class(note, "search");
        put(note, get(r, "review_note"));
        append(panel, note);
        g_signal_connect(note, "changed", G_CALLBACK(mark_review), e);
        g_object_set_data(G_OBJECT(panel), "note", note);
        append(e->results, panel);
    }
    e->reviewing = TRUE;
    gtk_stack_set_visible_child(GTK_STACK(e->tabs), e->review);
    state(e);
    return TRUE;
}

/* Only touch explicit review fields. Preserve recorded settings, latency,
 * unknown model metadata and the exact output of each request. */
static char *collect_reviews(Evaluation *e)
{
    sqlite3 *db = NULL;
    sqlite3_stmt *statement = NULL;
    char *json = g_strdup(e->run_json);
    const char sql[] = "SELECT json_set(?1,?2,?3,?4,coalesce(?5,json_extract(?1,?4)),"
                       "?6,coalesce(?7,json_extract(?1,?6)))";
    gboolean ok = sqlite3_open(":memory:", &db) == SQLITE_OK &&
                  sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK;
    guint index = 0;
    for (GtkWidget *panel = gtk_widget_get_first_child(e->results); ok && panel;
         panel = gtk_widget_get_next_sibling(panel), ++index) {
        GtkWidget *verdict = g_object_get_data(G_OBJECT(panel), "verdict");
        GtkWidget *note = g_object_get_data(G_OBJECT(panel), "note");
        if (!g_object_get_data(G_OBJECT(note), "edited") &&
            (!verdict || !g_object_get_data(G_OBJECT(verdict), "edited"))) continue;
        char path[64], status[64], reason[64];
        g_snprintf(path, sizeof(path), "$.results[%u].review_note", index);
        g_snprintf(status, sizeof(status), "$.results[%u].status", index);
        g_snprintf(reason, sizeof(reason), "$.results[%u].reason", index);
        const char *score = verdict ? verdicts[gtk_drop_down_get_selected(GTK_DROP_DOWN(verdict))] : NULL;
        const char *review = !score ? NULL : !strcmp(score, "unreviewed") ? "Needs human review." :
                             !strcmp(score, "pass") ? "Passed human review." : "Failed human review.";
        ok = strlen(entry(note)) <= 8192 &&
             sqlite3_bind_text(statement, 1, json, -1, SQLITE_TRANSIENT) == SQLITE_OK &&
             sqlite3_bind_text(statement, 2, path, -1, SQLITE_TRANSIENT) == SQLITE_OK &&
             sqlite3_bind_text(statement, 3, entry(note), -1, SQLITE_TRANSIENT) == SQLITE_OK &&
             sqlite3_bind_text(statement, 4, status, -1, SQLITE_TRANSIENT) == SQLITE_OK &&
             sqlite3_bind_text(statement, 5, score, -1, SQLITE_TRANSIENT) == SQLITE_OK &&
             sqlite3_bind_text(statement, 6, reason, -1, SQLITE_TRANSIENT) == SQLITE_OK &&
             sqlite3_bind_text(statement, 7, review, -1, SQLITE_TRANSIENT) == SQLITE_OK &&
             sqlite3_step(statement) == SQLITE_ROW && column(statement, 0) &&
             sqlite3_column_bytes(statement, 0) <= (int)FYODOR_STORE_CONTENT_LIMIT;
        if (ok) {
            g_free(json);
            json = g_strdup(column(statement, 0));
        }
        sqlite3_reset(statement);
    }
    sqlite3_finalize(statement);
    sqlite3_close(db);
    if (!ok) {
        display(e->status, "Check the 8 KiB review and 1 MiB run limits.");
        g_clear_pointer(&json, g_free);
    }
    return json;
}

static void refresh_list(Evaluation *e, gboolean more);

static void save(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Evaluation *e = app->evaluations_state;
    if (!e->dirty || e->running) return;
    char *json = e->reviewing ? collect_reviews(e) : serialize(e, e->dataset);
    if (!json) return;
    fyodor_resource_ref ref = e->record.ref;
    if (!e->record.revision) {
        ref.kind = e->dataset ? FYODOR_RESOURCE_DATASET : FYODOR_RESOURCE_EVALUATION;
        if (fyodor_uuid_generate(&ref.id) != FYODOR_RESOURCE_OK) {
            display(e->status, "Could not create an evaluation ID.");
            g_free(json);
            return;
        }
    }
    const char *metadata = e->dataset ? "{\"evaluation_dataset\":{\"version\":1}}" :
        e->reviewing ? "{\"evaluation_studio\":{\"version\":1,\"kind\":\"run\"}}" :
                       "{\"evaluation_studio\":{\"version\":1,\"kind\":\"definition\"}}";
    fyodor_resource_input input = {
        .ref = ref, .name_space = e->name_space, .title = entry(e->title), .content = json,
        .metadata = e->record.metadata ? e->record.metadata : metadata,
        .provenance = e->provenance ? e->provenance : (e->record.provenance ? e->record.provenance : "{}")
    };
    uint64_t revision;
    if (fyodor_store_put(app->store, &input, e->record.revision, &revision) != FYODOR_STORE_OK) {
        display(e->status, "Save failed. Check your title or reload a newer revision.");
        g_free(json);
        return;
    }
    e->record.ref = ref;
    e->record.revision = revision;
    e->dirty = FALSE;
    if (e->reviewing) {
        g_free(e->run_json);
        e->run_json = json;
        Json *run = parse(json);
        render_review(e, run);
        json_free(run);
    } else g_free(json);
    state(e);
    refresh_list(e, FALSE);
    display(e->status, "Saved revision %" G_GUINT64_FORMAT ".", (guint64)revision);
}

static void end_run(Evaluation *e, const char *stop)
{
    Workspace *app = e->app;
    g_free(app->model_path);
    app->model_path = g_steal_pointer(&e->original_path);
    for (guint i = 0; i < e->model_count; ++i) g_clear_pointer(&e->paths[i], g_free);
    g_string_append_printf(e->report, "],\"finished_ms\":%" G_GINT64_FORMAT ",\"status\":\"%s\",\"stop_reason\":",
                           g_get_real_time() / 1000, stop ? "stopped" : "completed");
    quote(e->report, stop);
    g_string_append_c(e->report, '}');
    e->run_json = g_string_free(e->report, FALSE);
    e->report = NULL;
    e->running = e->stopping = FALSE;
    e->dirty = TRUE;
    e->reviewing = TRUE;
    fyodor_resource_record_free(&e->record);
    e->record = (fyodor_resource_record){0};
    g_clear_pointer(&e->provenance, g_free);
    const char *title = entry(e->title);
    char *shortened = g_utf8_substring(title, 0, MIN(240, g_utf8_strlen(title, -1)));
    char *name = g_strdup_printf("%s · run", shortened);
    put(e->title, name);
    g_free(shortened);
    g_free(name);
    Json *run = parse(e->run_json);
    render_review(e, run);
    json_free(run);
    state(e);
    display(e->status, "%s Save the results to keep them.", stop ? "Run stopped." : "Run complete.");
    runtime_changed(app);
}

static void next_case(Evaluation *e);

static void generated(Workspace *app, gboolean ok, const char *status)
{
    Evaluation *e = app->evaluations_state;
    if (e->stopping || app->closing || (!ok && !strcmp(status, "Stopped"))) {
        end_run(e, "requested");
        return;
    }
    double elapsed = (double)(g_get_monotonic_time() - e->start) / 1000.;
    Case *c = e->cases->pdata[e->next % e->cases->len];
    char *out = ok ? contents(e->output) : g_strdup("");
    const char *reason = status;
    gboolean pass = ok && evaluation_check(checks[c->check], c->expected, c->pointer, out, &reason);
    gsize before = e->report->len, bytes = strlen(out);
    if (bytes > 65536) {
        char *limit = out + 65536;
        while (limit > out && ((guchar)*limit & 0xc0u) == 0x80u) --limit;
        *limit = '\0';
    }
    GString *r = e->report;
    if (e->next) g_string_append_c(r, ',');
    case_fields(r, c, TRUE);
    g_string_append_printf(r, ",\"model_index\":%u,\"text\":", e->next / e->cases->len);
    quote(r, out);
    g_free(out);
    char ms[G_ASCII_DTOSTR_BUF_SIZE], speed[G_ASCII_DTOSTR_BUF_SIZE];
    g_ascii_formatd(ms, sizeof(ms), "%.3f", elapsed);
    g_string_append_printf(r, ",\"output_truncated\":%s,\"output_bytes\":%" G_GSIZE_FORMAT ",\"latency_ms\":%s,",
                           bytes > 65536 ? "true" : "false", bytes, ms);
    if (ok) {
        g_ascii_formatd(speed, sizeof(speed), "%.2f", elapsed > 0 ? (double)app->generated_tokens * 1000. / elapsed : 0.);
        g_string_append_printf(r, "\"prompt_tokens\":%zu,\"generated_tokens\":%zu,\"observed_tokens_per_second\":%s,",
                               app->prompt_tokens, app->generated_tokens, elapsed > 0 ? speed : "null");
    } else g_string_append(r, "\"prompt_tokens\":null,\"generated_tokens\":null,\"observed_tokens_per_second\":null,");
    g_string_append(r, "\"stop_reason\":"); quote(r, ok ? app->stop_reason : NULL);
    g_string_append(r, ",\"status\":"); quote(r, !ok ? "error" : !c->check ? "unreviewed" : pass ? "pass" : "fail");
    g_string_append(r, ",\"reason\":"); quote(r, reason);
    g_string_append(r, ",\"review_note\":\"\"}");
    if (r->len > FYODOR_STORE_CONTENT_LIMIT - 4096) {
        g_string_truncate(r, before);
        end_run(e, "result-size");
        return;
    }
    ++e->next;
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(e->progress), (double)e->next / (e->cases->len * e->model_count));
    next_case(e);
}

static void next_case(Evaluation *e)
{
    Workspace *app = e->app;
    guint total = e->cases->len * e->model_count;
    if (e->next == total) { end_run(e, NULL); return; }
    Case *c = e->cases->pdata[e->next % e->cases->len];
    g_free(app->model_path);
    app->model_path = g_strdup(e->paths[e->next / e->cases->len]);
    e->request.prompt = c->prompt;
    display(e->summary, "Request %u of %u  ·  %s", e->next + 1, total, c->label);
    e->start = g_get_monotonic_time();
    if (!run_configured(app, &e->request, e->output, generated)) end_run(e, "requested");
}

static void list_models(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Evaluation *e = app->evaluations_state;
    if (app->loading || app->run) return;
    empty(e->models);
    for (size_t i = 0; i < app->models.count; ++i) {
        const nya_model *model = &app->models.models[i];
        if (!model->generation_supported) continue;
        char *name = g_path_get_basename(model->path);
        GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
        GtkWidget *check = gtk_check_button_new();
        gtk_check_button_set_active(GTK_CHECK_BUTTON(check), !g_strcmp0(model->path, app->model_path));
        append(row, check);
        append(row, wrap(name, "name"));
        gtk_widget_set_tooltip_text(row, model->path);
        g_object_set_data_full(G_OBJECT(row), "path", g_strdup(model->path), g_free);
        append(e->models, row);
        g_free(name);
    }
    if (!gtk_widget_get_first_child(e->models)) append(e->models, wrap("Load a local text generation model first.", "muted"));
}

static void run_cases(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Evaluation *e = app->evaluations_state;
    if (app->run || app->loading || e->dirty || !e->record.revision || e->reviewing || !e->cases->len) {
        display(e->status, "Save a definition and wait for any active request.");
        return;
    }
    if (!settings(e)) { display(e->status, "Check the generation settings."); return; }
    capture(e);
    for (guint i = 0; i < e->cases->len; ++i) {
        Case *c = e->cases->pdata[i];
        if (!*c->prompt) {
            display(e->status, "Case %u needs a prompt.", i + 1);
            show_case(e, i);
            return;
        }
    }
    const nya_model *chosen[4];
    e->model_count = 0;
    for (GtkWidget *row = gtk_widget_get_first_child(e->models); row; row = gtk_widget_get_next_sibling(row)) {
        const char *path = g_object_get_data(G_OBJECT(row), "path");
        if (!path || !gtk_check_button_get_active(GTK_CHECK_BUTTON(gtk_widget_get_first_child(row)))) continue;
        if (e->model_count == 4) { display(e->status, "Select at most four models."); return; }
        const nya_model *match = NULL;
        for (size_t i = 0; i < app->models.count; ++i) {
            const nya_model *m = &app->models.models[i];
            if (m->generation_supported && !strcmp(path, m->path)) match = m;
        }
        if (!match) { display(e->status, "Model changed. Refresh the model list."); return; }
        chosen[e->model_count++] = match;
    }
    if (!e->model_count) { display(e->status, "Choose at least one loaded model."); return; }
    char uri[FYODOR_RESOURCE_URI_CAPACITY];
    if (fyodor_resource_format(&e->record.ref, uri, sizeof(uri)) != FYODOR_RESOURCE_OK) return;
    GString *r = e->report = g_string_new("{\"schema\":1,\"kind\":\"run\",\"definition\":{\"namespace\":");
    quote(r, e->name_space);
    g_string_append(r, ",\"uri\":"); quote(r, uri);
    g_string_append_printf(r, ",\"revision\":\"%" G_GUINT64_FORMAT "\"},", (guint64)e->record.revision);
    append_settings(r, e);
    g_string_append(r, ",\"models\":[");
    for (guint i = 0; i < e->model_count; ++i) {
        const nya_model *m = chosen[i];
        e->paths[i] = g_strdup(m->path);
        if (i) g_string_append_c(r, ',');
        g_string_append_printf(r, "{\"process_id\":%" G_GUINT64_FORMAT ",\"file_size\":%" G_GUINT64_FORMAT
                               ",\"path\":", (guint64)m->id, (guint64)m->file_size);
        quote(r, m->path);
        g_string_append(r, ",\"format\":"); quote(r, nya_model_format_name(m->format));
        g_string_append(r, ",\"architecture\":"); quote(r, m->architecture);
        g_string_append(r, ",\"compute_at_start\":null}");
    }
    g_string_append_printf(r, "],\"started_ms\":%" G_GINT64_FORMAT ",\"planned\":%u,\"results\":[",
                           g_get_real_time() / 1000, e->cases->len * e->model_count);
    e->original_path = g_steal_pointer(&app->model_path);
    e->next = 0;
    e->running = TRUE;
    state(e);
    gtk_stack_set_visible_child(GTK_STACK(e->tabs), e->review);
    display(e->status, "Evaluating locally…");
    next_case(e);
}

static void stop(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Evaluation *e = app->evaluations_state;
    if (!e->running) return;
    e->stopping = TRUE;
    state(e);
    cancel_generation(app);
}

static GPtrArray *read_cases(Json *spec, gboolean dataset)
{
    Json *rows = child(spec, "cases");
    Json *params = child(spec, "settings");
    if (!typed(rows, "array") || length(rows) > (dataset ? 512u : 32u) ||
        length(spec) != (dataset ? 3u : 4u) || strcmp(get(spec, "schema"), "1") ||
        strcmp(get(spec, "kind"), dataset ? "evaluation-dataset" : "definition")) return NULL;
    if (!dataset) {
        if (length(params) != PARAMS) return NULL;
        for (guint i = 0; i < PARAMS; ++i) {
            Json *n = child(params, parameters[i]);
            if (!typed(n, "integer") && !typed(n, "real")) return NULL;
        }
    }
    GPtrArray *cases = g_ptr_array_new_with_free_func(free_case);
    for (guint i = 0; i < length(rows); ++i) {
        Case *c = read_case(item(rows, i));
        if (c) {
            for (guint j = 0; j < cases->len; ++j) {
                Case *prev = cases->pdata[j];
                if (!strcmp(c->id, prev->id)) { free_case(c); c = NULL; break; }
            }
        }
        if (!c) { g_ptr_array_unref(cases); return NULL; }
        g_ptr_array_add(cases, c);
    }
    return cases;
}

static void edit_cases(Evaluation *e, GPtrArray *cases, const char *title, Json *params, gboolean dataset)
{
    clear(e);
    e->dataset = dataset;
    e->populating = TRUE;
    put(e->title, title);
    if (params)
        for (guint i = 0; i < PARAMS; ++i) put(e->params[i], get(params, parameters[i]));
    e->populating = FALSE;
    g_ptr_array_unref(e->cases);
    e->cases = cases;
    e->dirty = TRUE;
    show_case(e, 0);
    list_models(NULL, e->app);
    gtk_stack_set_visible_child(GTK_STACK(e->tabs), e->editor);
}

/* Map a bounded selection from the exact saved revision. Only SFT supports
 * automated completion checks. DPO responses express a preference. */
static gboolean from_dataset(Evaluation *e, const fyodor_resource_record *record, Json *meta)
{
    gboolean dataset = gtk_check_button_get_active(GTK_CHECK_BUTTON(e->as_dataset));
    guint mapping = gtk_drop_down_get_selected(GTK_DROP_DOWN(e->mapping));
    guint64 start = 1, count, seed = 0;
    gboolean sample = gtk_check_button_get_active(GTK_CHECK_BUTTON(e->sampling));
    if (!g_ascii_string_to_unsigned(entry(e->count), 10, 1, dataset ? 512 : 32, &count, NULL) ||
        (sample ? !g_ascii_string_to_unsigned(entry(e->source_seed), 10, 0, G_MAXUINT32, &seed, NULL) :
                  !g_ascii_string_to_unsigned(entry(e->first), 10, 1, G_MAXUINT32, &start, NULL))) return FALSE;
    GPtrArray *rows = NULL, *all = NULL;
    char **lines = NULL;
    gboolean valid = TRUE;
    const char *mode = get(child(meta, "dataset_studio"), "mode");
    if (child(meta, "evaluation_dataset")) {
        Json *spec = parse(record->content);
        if (!strcmp(get(child(meta, "evaluation_dataset"), "version"), "1")) all = read_cases(spec, TRUE);
        json_free(spec);
        if (!all) return FALSE;
        rows = g_ptr_array_new();
        for (guint i = 0; i < all->len; ++i) g_ptr_array_add(rows, GUINT_TO_POINTER(i));
    } else {
        gboolean sft = !strcmp(mode, "sft"), dpo = !strcmp(mode, "dpo");
        if (strcmp(get(child(meta, "dataset_studio"), "version"), "1") ||
            (!sft && (mapping || (!dpo && strcmp(mode, "pretrain") && strcmp(mode, "cpt"))))) return FALSE;
        rows = g_ptr_array_new();
        lines = g_strsplit(record->content, "\n", -1);
        for (guint i = 0; lines[i]; ++i) {
            char *line = lines[i];
            gsize bytes = strlen(line);
            if (bytes && line[bytes - 1] == '\r') line[bytes - 1] = 0;
            if (i >= 100000 && (sft || dpo)) { valid = FALSE; break; }
            if (!*line) continue;
            if (sft || dpo) {
                char *p = strchr(line, '\t');
                char *q = p ? strchr(p + 1, '\t') : NULL;
                if (!p || !p[1] || (sft ? q != NULL : (!q || q == p + 1 || !q[1] || strchr(q + 1, '\t')))) {
                    valid = FALSE;
                    break;
                }
                *p = 0;
            }
            g_ptr_array_add(rows, GUINT_TO_POINTER(i));
        }
    }
    if (sample) {
        guint32 state32 = (guint32)seed;
        for (guint n = rows->len; n > 1; --n) {
            guint32 x = (state32 += 0x6d2b79f5u);
            x = (x ^ (x >> 15)) * (x | 1u);
            x ^= x + (x ^ (x >> 7)) * (x | 61u);
            guint index = (guint)(((guint64)(x ^ (x >> 14)) * n) >> 32);
            gpointer tmp = rows->pdata[index];
            rows->pdata[index] = rows->pdata[n - 1];
            rows->pdata[n - 1] = tmp;
        }
    }
    GPtrArray *selected = g_ptr_array_new_with_free_func(free_case);
    valid = valid && start - 1 + count <= rows->len;
    for (guint i = 0; valid && i < count; ++i) {
        guint index = GPOINTER_TO_UINT(rows->pdata[(guint)start - 1 + i]);
        Case *c;
        if (all) {
            c = all->pdata[index];
            all->pdata[index] = NULL;
        } else {
            char *name = g_strdup_printf("Record %u", index + 1);
            const char *prompt = lines[index];
            c = new_case(name, prompt, mapping, mapping ? prompt + strlen(prompt) + 1 : "");
            g_free(name);
        }
        g_ptr_array_add(selected, c);
        valid = valid_case(c);
    }
    if (all) g_ptr_array_unref(all);
    g_ptr_array_unref(rows);
    g_strfreev(lines);
    if (!valid) { g_ptr_array_unref(selected); return FALSE; }
    char *title = g_strdup_printf("%s · %s", record->title, dataset ? "test cases" : "evaluation");
    edit_cases(e, selected, title, NULL, dataset);
    g_free(title);
    char uri[FYODOR_RESOURCE_URI_CAPACITY];
    fyodor_resource_format(&record->ref, uri, sizeof(uri));
    char *hash = g_compute_checksum_for_string(G_CHECKSUM_SHA256, record->content, -1);
    e->provenance = g_strdup_printf("{\"evaluation_studio\":{\"version\":1,\"operation\":\"dataset-mapping\","
        "\"source\":{\"namespace\":\"%s\",\"uri\":\"%s\",\"revision\":\"%" G_GUINT64_FORMAT "\","
        "\"content_sha256\":\"%s\"},\"selection\":{\"method\":\"%s\",\"start\":%" G_GUINT64_FORMAT
        ",\"count\":%" G_GUINT64_FORMAT ",\"seed\":%" G_GUINT64_FORMAT "}}}", e->name_space, uri,
        (guint64)record->revision, hash, sample ? "sample" : "range", start, count, seed);
    g_free(hash);
    return TRUE;
}

static void open_clicked(GtkWidget *widget, Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    if (!available(e)) return;
    fyodor_resource_ref *ref = g_object_get_data(G_OBJECT(widget), "ref");
    uint64_t *revision = g_object_get_data(G_OBJECT(widget), "revision");
    fyodor_resource_record record = {0};
    if (fyodor_store_get(app->store, e->name_space, ref, 0, &record) != FYODOR_STORE_OK ||
        record.revision != *revision) {
        display(e->status, "Record changed. Refresh and try again.");
        fyodor_resource_record_free(&record);
        return;
    }
    Json *meta = parse(record.metadata);
    Json *annotation = child(meta, "evaluation_studio");
    gboolean dataset = ref->kind == FYODOR_RESOURCE_DATASET;
    gboolean mapping = dataset && gtk_drop_down_get_selected(GTK_DROP_DOWN(e->kind)) == 2;
    gboolean ok = FALSE;
    if (mapping) ok = from_dataset(e, &record, meta);
    else {
        Json *spec = parse(record.content);
        if (dataset ? !strcmp(get(child(meta, "evaluation_dataset"), "version"), "1") :
            (!strcmp(get(annotation, "version"), "1") && !strcmp(get(annotation, "kind"), get(spec, "kind")))) {
            if (!dataset && !strcmp(get(spec, "kind"), "run") && !strcmp(get(spec, "schema"), "1")) {
                clear(e);
                e->populating = TRUE;
                put(e->title, record.title);
                e->populating = FALSE;
                ok = render_review(e, spec);
                if (ok) e->run_json = g_strdup(record.content);
            } else {
                GPtrArray *cases = read_cases(spec, dataset);
                if (cases) {
                    edit_cases(e, cases, record.title, child(spec, "settings"), dataset);
                    ok = TRUE;
                }
            }
        }
        json_free(spec);
        if (ok) {
            e->record = record;
            record = (fyodor_resource_record){0};
            e->dirty = FALSE;
            state(e);
        }
    }
    display(e->status, "%s", ok ? (mapping ? "Mapped dataset. Save to keep this draft." : "Opened saved revision.") :
            mapping ? "Check range, record format and limits. Only SFT supports completion checks." :
                      "Unsupported record. Use dataset mapping for training text.");
    json_free(meta);
    fyodor_resource_record_free(&record);
}

static void refresh_list(Evaluation *e, gboolean more)
{
    if (!more) {
        empty(e->list);
        *e->after = '\0';
    }
    guint kind = gtk_drop_down_get_selected(GTK_DROP_DOWN(e->kind));
    gtk_widget_set_visible(gtk_widget_get_parent(e->mapping), kind == 2);
    guint found = 0;
    gboolean next = FALSE;
    for (guint page = 0; page < 25 && found < 25; ++page) {
        fyodor_resource_summary *items = NULL;
        size_t count = 0;
        if (fyodor_store_list(e->app->store, e->name_space, *e->after ? e->after : NULL, 100, &items, &count)
            != FYODOR_STORE_OK) { display(e->status, "Cannot read this library."); return; }
        size_t i = 0;
        for (; i < count && found < 25; ++i) {
            fyodor_resource_summary *record = &items[i];
            fyodor_resource_format(&record->ref, e->after, sizeof(e->after));
            if (record->ref.kind != (kind ? FYODOR_RESOURCE_DATASET : FYODOR_RESOURCE_EVALUATION)) continue;
            GtkWidget *row = button("", NULL, G_CALLBACK(open_clicked), e->app);
            GtkWidget *title = wrap("", "name");
            display(title, "%s  ·  Revision %" G_GUINT64_FORMAT, record->title, (guint64)record->revision);
            gtk_button_set_child(GTK_BUTTON(row), title);
            g_object_set_data_full(G_OBJECT(row), "ref", g_memdup2(&record->ref, sizeof(record->ref)), g_free);
            g_object_set_data_full(G_OBJECT(row), "revision", g_memdup2(&record->revision, sizeof(record->revision)), g_free);
            append(e->list, row);
            ++found;
        }
        fyodor_resource_summaries_free(items, count);
        next = i < count || count == 100;
        if (!next) break;
    }
    gtk_widget_set_visible(e->more, next);
    if (!gtk_widget_get_first_child(e->list)) append(e->list, wrap("No saved records here yet.", "muted"));
}

static void refresh_clicked(GtkWidget *widget, Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    const char *space = entry(e->scope);
    if (!*space || strspn(space, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != strlen(space)) {
        display(e->status, "Use 1–64 letters, digits, underscores or hyphens.");
        return;
    }
    gboolean switched = strcmp(space, e->name_space) != 0;
    if (switched) {
        if (!available(e)) { put(e->scope, e->name_space); return; }
        clear(e);
        g_strlcpy(e->name_space, space, sizeof(e->name_space));
        show_case(e, 0);
    }
    refresh_list(e, !switched && widget == e->more);
}

static void on_kind(GtkWidget *widget, GParamSpec *spec, Workspace *app)
{
    (void)spec;
    refresh_clicked(widget, app);
}

static void file_response(GtkNativeDialog *dialog, int response, Evaluation *e)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        GFile *file = gtk_file_chooser_get_file(GTK_FILE_CHOOSER(dialog));
        guint action = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(dialog), "action"));
        if (!file || !g_file_is_native(file)) display(e->status, "Choose a local file.");
        else if (!action && available(e)) {
            GFileInputStream *input = g_file_read(file, NULL, NULL);
            char *bytes = g_malloc(FYODOR_STORE_CONTENT_LIMIT + 2);
            gsize length_read = 0;
            Json *spec = NULL;
            if (input && g_input_stream_read_all(G_INPUT_STREAM(input), bytes, FYODOR_STORE_CONTENT_LIMIT + 1,
                                                 &length_read, NULL, NULL) &&
                length_read <= FYODOR_STORE_CONTENT_LIMIT && g_utf8_validate(bytes, (gssize)length_read, NULL)) {
                bytes[length_read] = 0;
                spec = parse(bytes);
            }
            GPtrArray *cases = read_cases(spec, TRUE);
            if (cases) {
                edit_cases(e, cases, "Imported cases", NULL, TRUE);
                display(e->status, "Imported test dataset. Review before saving.");
            } else display(e->status, "Choose a schema 1 test dataset JSON file up to 1 MiB.");
            json_free(spec);
            g_free(bytes);
            g_clear_object(&input);
        } else if (action) {
            char *json = NULL;
            if (action == 1) json = serialize(e, TRUE);
            else {
                size_t bytes = 0;
                fyodor_store_export_revision(e->app->store, e->name_space, &e->record.ref, e->record.revision,
                                             &json, &bytes);
            }
            if (json) {
                GFileOutputStream *output = g_file_create(file, G_FILE_CREATE_PRIVATE, NULL, NULL);
                gboolean ok = output && g_output_stream_write_all(G_OUTPUT_STREAM(output), json, strlen(json),
                                                                  NULL, NULL, NULL);
                if (output && !g_output_stream_close(G_OUTPUT_STREAM(output), NULL, NULL)) ok = FALSE;
                if (output && !ok) g_file_delete(file, NULL, NULL);
                display(e->status, "%s", ok ? "Exported." : "Choose a writable new file.");
                g_clear_object(&output);
                if (action == 1) g_free(json);
                else fyodor_resource_package_free(json);
            } else if (action != 1) display(e->status, "Could not export this record.");
        }
        g_clear_object(&file);
    }
    gtk_native_dialog_destroy(dialog);
    g_object_unref(dialog);
}

static void files(GtkWidget *widget, Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    guint action = widget == e->package ? 2u : GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(widget), "action"));
    if (!action && !available(e)) return;
    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(action ? "Export JSON" : "Import test cases",
        app->window, action ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN,
        action ? "Export" : "Import", "Cancel");
    if (action) gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(dialog), action == 1 ? "cases.json" : "evaluation.json");
    g_object_set_data(G_OBJECT(dialog), "action", GUINT_TO_POINTER(action));
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);
    g_signal_connect(dialog, "response", G_CALLBACK(file_response), e);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

static GtkWidget *input(const char *hint, const char *text)
{
    GtkWidget *w = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(w), hint);
    gtk_widget_set_tooltip_text(w, hint);
    gtk_widget_add_css_class(w, "search");
    gtk_editable_set_width_chars(GTK_EDITABLE(w), 5);
    gtk_widget_set_hexpand(w, TRUE);
    put(w, text);
    return w;
}

static GtkWidget *labeled(const char *title, GtkWidget *field)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    GtkWidget *caption = wrap(title, "name");
    gtk_label_set_mnemonic_widget(GTK_LABEL(caption), field);
    append(group, caption);
    append(group, field);
    return group;
}

static GtkWidget *library_page(Evaluation *e)
{
    Workspace *app = e->app;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 12, "surface");
    GtkWidget *intro = box(GTK_ORIENTATION_VERTICAL, 9, "hero");
    append(intro, wrap("Compare local models", "section"));
    append(intro, wrap("Run the same prompts on up to four models. Check the outputs automatically or review each answer yourself.", "muted"));
    GtkWidget *buttons = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(buttons, button("New evaluation", "primary", G_CALLBACK(start_new), app));
    append(buttons, e->new_dataset = button("Test dataset", NULL, G_CALLBACK(start_new), app));
    append(intro, buttons);
    append(page, intro);
    GtkWidget *files_row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(files_row, button("Import cases", NULL, G_CALLBACK(files), app));
    append(files_row, e->package = button("Export package", NULL, G_CALLBACK(files), app));
    append(page, files_row);
    append(page, label("SAVED RECORDS", "eyebrow"));
    GtkWidget *scope = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(scope, e->scope = input("Namespace", e->name_space));
    gtk_entry_set_max_length(GTK_ENTRY(e->scope), 64);
    g_signal_connect(e->scope, "activate", G_CALLBACK(refresh_clicked), app);
    append(scope, button("Refresh", NULL, G_CALLBACK(refresh_clicked), app));
    append(page, scope);
    const char *kinds[] = {"Evaluations and results", "Open test dataset", "Map cases from a dataset", NULL};
    append(page, e->kind = gtk_drop_down_new_from_strings(kinds));
    g_signal_connect(e->kind, "notify::selected", G_CALLBACK(on_kind), app);
    GtkWidget *map = box(GTK_ORIENTATION_VERTICAL, 8, "card");
    const char *maps[] = {"Human review", "Exact SFT completion", "Contains SFT completion", NULL};
    append(map, e->mapping = gtk_drop_down_new_from_strings(maps));
    GtkWidget *range = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(range, labeled("First row", e->first = input("First row", "1")));
    append(range, labeled("Cases", e->count = input("Count", "1")));
    append(range, labeled("Seed", e->source_seed = input("Sample seed", "42")));
    append(map, range);
    append(map, e->sampling = gtk_check_button_new_with_label("Sample instead of a range"));
    append(map, e->as_dataset = gtk_check_button_new_with_label("Create a test dataset"));
    append(map, wrap("Choose up to 32 cases per evaluation or 512 per test dataset, then select a source.", "muted"));
    append(page, map);
    append(page, e->list = box(GTK_ORIENTATION_VERTICAL, 6, NULL));
    append(page, e->more = button("Load more", "flat", G_CALLBACK(refresh_clicked), app));
    return scroll(page);
}

static GtkWidget *editor_page(Evaluation *e)
{
    Workspace *app = e->app;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, "playground");
    append(page, e->title = input("Title", "Untitled evaluation"));
    append(page, e->position = wrap("", "type"));
    GtkWidget *nav = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    GtkWidget *prev = button("‹", NULL, G_CALLBACK(navigate), app);
    g_object_set_data(G_OBJECT(prev), "previous", GINT_TO_POINTER(1));
    append(nav, prev);
    append(nav, button("›", NULL, G_CALLBACK(navigate), app));
    append(nav, e->new_case = button("Add case", NULL, G_CALLBACK(navigate), app));
    append(nav, e->delete_case = button("Remove", "flat", G_CALLBACK(navigate), app));
    append(page, nav);
    GtkWidget *panel = e->case_navigation = box(GTK_ORIENTATION_VERTICAL, 8, "card");
    append(panel, e->case_label = input("Case label", ""));
    append(panel, label("PROMPT", "eyebrow"));
    GtkWidget *prompt = scroll(e->prompt = text_view("prompt"));
    gtk_widget_set_size_request(prompt, -1, 96);
    append(panel, prompt);
    const char *choices[] = {"Human review", "Exact text", "Contains text", "Valid JSON", "JSON value at pointer", NULL};
    append(panel, e->type = gtk_drop_down_new_from_strings(choices));
    append(panel, e->pointer = input("JSON pointer, e.g. /items/0", ""));
    GtkWidget *expected = scroll(e->expected = text_view("prompt"));
    gtk_widget_set_tooltip_text(expected, "Expected value. Use a JSON value for pointer checks.");
    gtk_widget_set_size_request(expected, -1, 70);
    append(panel, expected);
    append(page, panel);
    e->settings = gtk_expander_new("Generation settings");
    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(grid), 8);
    gtk_grid_set_row_spacing(GTK_GRID(grid), 8);
    gtk_grid_set_column_homogeneous(GTK_GRID(grid), TRUE);
    const char *labels[] = {"Temperature", "Top P", "Top K", "Max tokens", "Seed"};
    for (int i = 0; i < PARAMS; ++i) {
        GtkWidget *field = e->params[i] = input(labels[i], defaults[i]);
        gtk_grid_attach(GTK_GRID(grid), labeled(labels[i], field), i % 2, i / 2, 1, 1);
        g_signal_connect(field, "changed", G_CALLBACK(edited), e);
    }
    gtk_expander_set_child(GTK_EXPANDER(e->settings), grid);
    append(page, e->settings);
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(actions, e->save = button("Save", "primary", G_CALLBACK(save), app));
    append(actions, button("Copy", NULL, G_CALLBACK(copy_spec), app));
    GtkWidget *download = button("Export cases", NULL, G_CALLBACK(files), app);
    g_object_set_data(G_OBJECT(download), "action", GUINT_TO_POINTER(1));
    append(actions, download);
    append(page, actions);
    append(page, e->compare = box(GTK_ORIENTATION_VERTICAL, 8, NULL));
    append(e->compare, label("COMPARE UP TO FOUR MODELS", "eyebrow"));
    append(e->compare, e->models = box(GTK_ORIENTATION_VERTICAL, 6, NULL));
    GtkWidget *launch = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(launch, button("Refresh models", NULL, G_CALLBACK(list_models), app));
    append(launch, e->run = button("Run cases", "primary", G_CALLBACK(run_cases), app));
    append(e->compare, launch);
    g_signal_connect(e->title, "changed", G_CALLBACK(edited), e);
    g_signal_connect(e->case_label, "changed", G_CALLBACK(edited), e);
    g_signal_connect(e->pointer, "changed", G_CALLBACK(edited), e);
    g_signal_connect(e->type, "notify::selected", G_CALLBACK(check_changed), e);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(e->prompt)), "changed", G_CALLBACK(edited), e);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(e->expected)), "changed", G_CALLBACK(edited), e);
    return scroll(page);
}

static GtkWidget *review_page(Evaluation *e)
{
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, "playground");
    append(page, e->summary = wrap("", "name"));
    append(page, e->progress = gtk_progress_bar_new());
    append(page, e->stop = button("Stop evaluation", NULL, G_CALLBACK(stop), e->app));
    append(page, e->save_run = button("Save results and review", "primary", G_CALLBACK(save), e->app));
    append(page, e->output = text_view("prompt"));
    gtk_text_view_set_editable(GTK_TEXT_VIEW(e->output), FALSE);
    append(page, e->results = box(GTK_ORIENTATION_VERTICAL, 12, NULL));
    return scroll(page);
}

GtkWidget *build_evaluations(Workspace *app)
{
    Evaluation *e = app->evaluations_state = g_new0(Evaluation, 1);
    e->app = app;
    g_strlcpy(e->name_space, app->scope, sizeof(e->name_space));
    e->cases = g_ptr_array_new_with_free_func(free_case);
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 6, "bar");
    e->tabs = gtk_stack_new();
    e->library = library_page(e);
    e->editor = editor_page(e);
    e->review = review_page(e);
    gtk_stack_add_titled(GTK_STACK(e->tabs), e->library, "library", "Library");
    gtk_stack_add_titled(GTK_STACK(e->tabs), e->editor, "cases", "Cases");
    gtk_stack_add_titled(GTK_STACK(e->tabs), e->review, "review", "Results");
    GtkWidget *switcher = gtk_stack_switcher_new();
    gtk_stack_switcher_set_stack(GTK_STACK_SWITCHER(switcher), GTK_STACK(e->tabs));
    append(bar, switcher);
    append(page, bar);
    append(page, e->tabs);
    GtkWidget *footer = box(GTK_ORIENTATION_HORIZONTAL, 6, "footer");
    append(footer, e->status = wrap("", "muted"));
    gtk_widget_set_hexpand(e->status, TRUE);
    gtk_label_set_lines(GTK_LABEL(e->status), 3);
    gtk_label_set_ellipsize(GTK_LABEL(e->status), PANGO_ELLIPSIZE_END);
    append(footer, e->discard = button("Discard", "flat", G_CALLBACK(start_new), app));
    append(page, footer);
    start_new(NULL, app);
    gtk_stack_set_visible_child(GTK_STACK(e->tabs), e->library);
    refresh_list(e, FALSE);
    list_models(NULL, app);
    return page;
}

gboolean evaluations_dirty(Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    return e && (e->dirty || e->running);
}

void evaluations_cleanup(Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    if (!e) return;
    g_return_if_fail(!e->running);
    fyodor_resource_record_free(&e->record);
    g_free(e->run_json);
    g_free(e->provenance);
    g_ptr_array_unref(e->cases);
    g_clear_pointer(&app->evaluations_state, g_free);
}

gboolean evaluations_test(Workspace *app)
{
    Evaluation *e = app->evaluations_state;
    if (!e || !app->testing || !app->store || e->dirty) return FALSE;
    const char *reason;
    if (!evaluation_check("pointer", "{\"k\":1,\"q\":true}", "/a~1b/0", "{\"a/b\":[{\"q\":true,\"k\":1.0}]}", &reason) ||
        evaluation_check("json", "", "", "{x:2}", &reason) ||
        evaluation_check("pointer", "1", "/01", "[0,1]", &reason) ||
        !evaluation_check("contains", "猫", "", "a猫b", &reason)) return FALSE;
    set_contents(e->prompt, "Say hello");
    set_contents(e->expected, "hello");
    gtk_drop_down_set_selected(GTK_DROP_DOWN(e->type), 2);
    save(NULL, app);
    if (e->dirty || e->record.revision != 1) return FALSE;
    char *text = serialize(e, TRUE);
    Json *spec = parse(text);
    GPtrArray *cases = read_cases(spec, TRUE);
    gboolean ok = cases && cases->len == 1 && !strcmp(((Case *)cases->pdata[0])->prompt, "Say hello");
    if (cases) g_ptr_array_unref(cases);
    g_free(text);
    json_free(spec);
    return ok;
}
