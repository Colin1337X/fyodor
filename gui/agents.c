#include "remote.h"
#include "resources.h"
#include <string.h>

/* Definitions share the browser's versioned resource format. The only tools
 * are three bounded observations. No model text is interpreted as a command. */
static const char *const tools[] = {"runtime_status", "list_loaded_models", "local_time"};
static const char *const descriptions[] = {"Read runtime status", "List loaded model names", "Read local time"};
typedef struct {
    char *instructions, *url, *model;
    gboolean allowed[3];
    int turns, calls;
    nya_generation_request settings;
} Profile;
typedef struct {
    Profile profile;
    fyodor_resource_record record;
    char *input, *schemas;
    GString *messages, *steps;
    int turns, calls;
    gint64 started, sent;
    GtkWidget *output;
    PromptDone done;
} AgentRun;
typedef struct {
    GtkWidget *editor, *saved, *title, *instructions, *url, *model, *checks[3], *numbers[5];
    GtkWidget *input, *output, *status, *history, *run, *save_run, *log, *trace;
    GArray *refs;
    fyodor_resource_ref current, last_agent;
    uint64_t revision;
    gboolean dirty, updating;
    sqlite3 *db;
    AgentRun *pending;
    char *last;
} Agents;

static void clear_profile(Profile *p)
{
    g_free(p->instructions);
    g_free(p->url);
    g_free(p->model);
}

static const char *col(sqlite3_stmt *s, int i)
{
    const char *v = (const char *)sqlite3_column_text(s, i);
    return v ? v : "";
}

static sqlite3_stmt *query(Agents *a, const char *sql, const char *json)
{
    sqlite3_stmt *s = NULL;
    if (sqlite3_prepare_v2(a->db, sql, -1, &s, NULL) != SQLITE_OK) return NULL;
    sqlite3_bind_text(s, 1, json, -1, SQLITE_TRANSIENT);
    return s;
}

static gboolean decode(Agents *a, const char *json, Profile *p)
{
    sqlite3_stmt *s = query(a,
        "SELECT ?1->>'instructions', ?1->>'$.target.endpoint', ?1->>'$.target.model',"
        "?1->>'$.limits.turns', ?1->>'$.limits.tool_calls', ?1->>'$.sampling.max_tokens',"
        "?1->>'$.sampling.temperature', ?1->>'$.sampling.top_p' "
        "WHERE ?1->>'schema'=1 AND ?1->>'kind'='agent-definition' "
        "AND ?1->>'$.target.kind'='configured-endpoint' AND json_type(?1,'$.tools')='array' "
        "AND json_type(?1,'$.permissions.context')='false' AND json_type(?1,'$.permissions.resources')='false'", json);
    gboolean ok = s && sqlite3_step(s) == SQLITE_ROW;
    if (ok) {
        p->instructions = g_strdup(col(s, 0));
        p->url = g_strdup(col(s, 1));
        p->model = g_strdup(col(s, 2));
        p->turns = sqlite3_column_int(s, 3);
        p->calls = sqlite3_column_int(s, 4);
        p->settings.max_tokens = (size_t)sqlite3_column_int(s, 5);
        p->settings.temperature = (float)sqlite3_column_double(s, 6);
        p->settings.top_p = (float)sqlite3_column_double(s, 7);
        ok = strlen(p->instructions) <= 16384 && *p->model && strlen(p->model) <= 256 &&
            p->turns > 0 && p->turns <= 12 && p->calls >= 0 && p->calls <= 48 &&
            p->settings.max_tokens && p->settings.max_tokens <= 4096 &&
            p->settings.temperature >= 0 && p->settings.temperature <= 5 &&
            p->settings.top_p > 0 && p->settings.top_p <= 1;
    }
    sqlite3_finalize(s);
    if (!ok) return FALSE;
    s = query(a, "SELECT value FROM json_each(?1,'$.tools')", json);
    if (!s) return FALSE;
    int rc;
    while ((rc = sqlite3_step(s)) == SQLITE_ROW) {
        size_t i = 0;
        while (i < G_N_ELEMENTS(tools) && strcmp(tools[i], col(s, 0))) ++i;
        if (i == G_N_ELEMENTS(tools) || p->allowed[i]) { ok = FALSE; break; }
        p->allowed[i] = TRUE;
    }
    sqlite3_finalize(s);
    return ok && rc == SQLITE_DONE;
}

static char *encode(Profile *p)
{
    char *ins = json_quote(p->instructions), *url = json_quote(p->url), *id = json_quote(p->model);
    char temp[G_ASCII_DTOSTR_BUF_SIZE], top[G_ASCII_DTOSTR_BUF_SIZE];
    GString *list = g_string_new(NULL);
    for (size_t i = 0; i < G_N_ELEMENTS(tools); ++i)
        if (p->allowed[i]) g_string_append_printf(list, "%s\"%s\"", list->len ? "," : "", tools[i]);
    char *json = g_strdup_printf("{\"schema\":1,\"kind\":\"agent-definition\",\"instructions\":%s,"
        "\"target\":{\"kind\":\"configured-endpoint\",\"endpoint\":%s,\"model\":%s},\"tools\":[%s],"
        "\"permissions\":{\"context\":false,\"resources\":false},\"limits\":{\"turns\":%d,\"tool_calls\":%d},"
        "\"sampling\":{\"max_tokens\":%zu,\"temperature\":%s,\"top_p\":%s}}",
        ins, url, id, list->str, p->turns, p->calls, p->settings.max_tokens,
        g_ascii_dtostr(temp, sizeof(temp), p->settings.temperature), g_ascii_dtostr(top, sizeof(top), p->settings.top_p));
    g_string_free(list, TRUE);
    g_free(id);
    g_free(url);
    g_free(ins);
    return json;
}

static void free_run(AgentRun *run)
{
    clear_profile(&run->profile);
    fyodor_resource_record_free(&run->record);
    g_free(run->input);
    g_free(run->schemas);
    if (run->steps) g_string_free(run->steps, TRUE);
    if (run->messages) g_string_free(run->messages, TRUE);
    g_free(run);
}

static char *observation(Workspace *app, int tool)
{
    if (tool == 2) {
        GDateTime *now = g_date_time_new_now_utc();
        char *iso = g_date_time_format_iso8601(now);
        g_date_time_unref(now);
        return iso;
    }
    if (!tool) return g_strdup_printf("Fyodor ready, %zu models loaded", app->models.count);
    GString *names = g_string_new(NULL);
    for (size_t i = 0; i < app->models.count; ++i) {
        char *name = g_path_get_basename(app->models.models[i].path);
        g_string_append_printf(names, "%s%s", i ? ", " : "", name);
        g_free(name);
    }
    return g_string_free(names, FALSE);
}

static void record_step(AgentRun *run, int tool, const char *value)
{
    char *text = json_quote(value);
    const char *comma = run->steps->len ? "," : "";
    if (tool < 0) g_string_append_printf(run->steps,
        "%s{\"kind\":\"model\",\"status\":\"completed\",\"text\":%s,\"tool\":null,"
        "\"error\":\"\",\"request_ms\":%.0f,\"tokens\":null}", comma, text,
        (double)(g_get_monotonic_time() - run->sent) / 1000);
    else g_string_append_printf(run->steps,
        "%s{\"kind\":\"tool\",\"status\":\"completed\",\"text\":%s,\"tool\":\"%s\","
        "\"error\":\"\",\"request_ms\":null,\"tokens\":null}", comma, text, tools[tool]);
    g_free(text);
}

static gboolean run_turn(Workspace *app, AgentRun *run);

static void agent_received(Workspace *app, gboolean ok, const char *status)
{
    Agents *a = app->agents_state;
    AgentRun *run = a->pending;
    char *answer = contents(run->output);
    const char *reply = remote_reply(app);
    if (ok && strlen(answer) > 65536) { ok = FALSE; status = "Agent response exceeds 64 KiB."; }
    if (ok) {
        record_step(run, -1, answer);
        g_string_append_printf(run->messages, ",%s", reply);
        sqlite3_stmt *s = query(a, "SELECT value->>'id', value->>'$.function.name', value->>'$.function.arguments' "
            "FROM json_each(?1,'$.tool_calls')", reply);
        gboolean called = FALSE;
        int rc = SQLITE_ERROR;
        while (s && (rc = sqlite3_step(s)) == SQLITE_ROW) {
            int t = 0;
            while (t < 3 && strcmp(col(s, 1), tools[t])) ++t;
            if (t == 3 || !run->profile.allowed[t] || !*col(s, 0) || strlen(col(s, 0)) > 256 ||
                strcmp(col(s, 2), "{}") || ++run->calls > run->profile.calls) break;
            char *value = observation(app, t), *quoted = json_quote(value), *id = json_quote(col(s, 0));
            g_string_append_printf(run->messages, ",{\"role\":\"tool\",\"tool_call_id\":%s,\"content\":%s}", id, quoted);
            record_step(run, t, value);
            g_free(id);
            g_free(quoted);
            g_free(value);
            called = TRUE;
        }
        sqlite3_finalize(s);
        if (rc != SQLITE_DONE) {
            ok = FALSE;
            status = "Agent tool was not permitted or its call limit was reached.";
        } else if (called) {
            if (run_turn(app, run)) { g_free(answer); return; }
            ok = FALSE;
            status = "Agent stopped at a turn or size limit.";
        } else if (!*answer) {
            ok = FALSE;
            status = "Agent returned an empty answer.";
        }
    }
    if (ok) {
        char uri[FYODOR_RESOURCE_URI_CAPACITY];
        fyodor_resource_format(&run->record.ref, uri, sizeof(uri));
        char *input = json_quote(run->input), *output = json_quote(answer);
        a->last = g_strdup_printf("{\"schema\":1,\"kind\":\"agent-run\",\"agent\":{\"namespace\":\"%s\","
            "\"uri\":\"%s\",\"revision\":\"%" G_GUINT64_FORMAT "\"},\"definition\":%s,\"input\":%s,"
            "\"status\":\"completed\",\"steps\":[%s],\"output\":%s,\"error\":\"\",\"started_at\":%" G_GINT64_FORMAT
            ",\"finished_at\":%" G_GINT64_FORMAT "}", app->scope, uri, (guint64)run->record.revision,
            run->record.content, input, run->steps->str, output, run->started, g_get_real_time()/1000);
        a->last_agent = run->record.ref;
        g_free(input);
        g_free(output);
        if (strlen(a->last) > FYODOR_STORE_CONTENT_LIMIT) g_clear_pointer(&a->last, g_free);
    }
    g_free(answer);
    a->pending = NULL;
    PromptDone done = run->done;
    free_run(run);
    done(app, ok, status);
}

static gboolean run_turn(Workspace *app, AgentRun *run)
{
    if (++run->turns > run->profile.turns || run->messages->len > FYODOR_STORE_CONTENT_LIMIT) return FALSE;
    char *messages = g_strdup_printf("[%s]", run->messages->str);
    run->sent = g_get_monotonic_time();
    gboolean ok = remote_invoke(app, messages, run->schemas, run->profile.model, &run->profile.settings,
                                run->output, agent_received);
    g_free(messages);
    return ok;
}

const char *agent_last_run(Workspace *app)
{
    Agents *a = app->agents_state;
    return a->last;
}

gboolean run_agent(Workspace *app, const fyodor_resource_ref *ref, uint64_t revision,
                   const char *input, GtkWidget *output, PromptDone done)
{
    Agents *a = app->agents_state;
    if (!ref || ref->kind != FYODOR_RESOURCE_AGENT || !revision || app->run || app->loading || a->pending ||
        !input || strlen(input) > 8192 || !done) return FALSE;
    AgentRun *run = g_new0(AgentRun, 1);
    Profile *p = &run->profile;
    if (fyodor_store_get(app->store, app->scope, ref, revision, &run->record) != FYODOR_STORE_OK ||
        run->record.deleted || !decode(a, run->record.content, p) ||
        !remote_url(app) || strcmp(remote_url(app), p->url)) {
        free_run(run);
        notice(app, "Check the saved agent and enable its matching endpoint in Settings.");
        return FALSE;
    }
    run->done = done;
    run->output = output;
    run->started = g_get_real_time()/1000;
    run->input = g_strdup(input);
    run->messages = g_string_new(NULL);
    run->steps = g_string_new(NULL);
    char *instructions = json_quote(p->instructions), *user = json_quote(input);
    g_string_append_printf(run->messages, "{\"role\":\"system\",\"content\":%s},{\"role\":\"user\",\"content\":%s}",
                           instructions, user);
    g_free(instructions);
    g_free(user);
    GString *schemas = g_string_new("[");
    for (size_t i = 0; i < G_N_ELEMENTS(tools); i++) if (p->allowed[i]) {
        g_string_append_printf(schemas, "%s{\"type\":\"function\",\"function\":{\"name\":\"%s\","
            "\"description\":\"%s\",\"parameters\":{\"type\":\"object\",\"properties\":{},"
            "\"additionalProperties\":false}}}", schemas->len > 1 ? "," : "", tools[i], descriptions[i]);
    }
    g_string_append_c(schemas, ']');
    run->schemas = g_string_free(schemas, FALSE);
    a->pending = run;
    g_clear_pointer(&a->last, g_free);
    gtk_widget_set_sensitive(a->save_run, FALSE);
    if (run_turn(app, run)) return TRUE;
    a->pending = NULL;
    free_run(run);
    return FALSE;
}

static void changed(GObject *sender, Agents *a)
{
    (void)sender;
    if (!a->updating) a->dirty = TRUE;
}

static void list_agents(Workspace *app)
{
    Agents *a = app->agents_state;
    g_array_set_size(a->refs, 0);
    GtkStringList *items = gtk_string_list_new(NULL);
    gtk_string_list_append(items, "New agent");
    char after[FYODOR_RESOURCE_URI_CAPACITY] = "";
    guint selected = 0;
    for (;;) {
        fyodor_resource_summary *records = NULL;
        size_t count = 0;
        if (fyodor_store_list(app->store, app->scope, *after ? after : NULL, 100, &records, &count)) break;
        for (size_t i = 0; i < count; i++) {
            fyodor_resource_ref ref = records[i].ref;
            if (ref.kind != FYODOR_RESOURCE_AGENT && ref.kind != FYODOR_RESOURCE_AGENT_RUN) continue;
            g_array_append_val(a->refs, ref);
            if (fyodor_resource_equal(&a->current, &ref)) selected = a->refs->len;
            char *s = g_strdup_printf("%s · %s", ref.kind == FYODOR_RESOURCE_AGENT ? "Agent" : "Run", records[i].title);
            gtk_string_list_append(items, s);
            g_free(s);
        }
        if (count) fyodor_resource_format(&records[count-1].ref, after, sizeof(after));
        fyodor_resource_summaries_free(records, count);
        if (count < 100) break;
    }
    gtk_drop_down_set_model(GTK_DROP_DOWN(a->saved), G_LIST_MODEL(items));
    gtk_drop_down_set_selected(GTK_DROP_DOWN(a->saved), selected);
    g_object_unref(items);
}

static void fill_profile(Agents *a, Profile *p, const char *title)
{
    a->updating = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(a->title), title);
    set_contents(a->instructions, p->instructions);
    gtk_editable_set_text(GTK_EDITABLE(a->url), p->url);
    gtk_editable_set_text(GTK_EDITABLE(a->model), p->model);
    for (int i = 0; i < 3; ++i)
        gtk_check_button_set_active(GTK_CHECK_BUTTON(a->checks[i]), p->allowed[i]);
    double values[] = {p->turns, p->calls, (double)p->settings.max_tokens, p->settings.temperature, p->settings.top_p};
    for (int i = 0; i < 5; ++i)
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(a->numbers[i]), values[i]);
    a->dirty = a->updating = FALSE;
}

static void load_agent(GtkWidget *source, Workspace *app)
{
    Agents *a = app->agents_state;
    if (a->pending) return;
    if (a->dirty && source != a->history) { notice(app, "Save or discard the edited profile first."); return; }
    guint index = gtk_drop_down_get_selected(GTK_DROP_DOWN(a->saved));
    if (!index) {
        Profile blank = {.turns = 6, .calls = 8, .instructions = "", .url = g_strdup(remote_url(app)),
                         .model = g_strdup(remote_name(app)), .settings = {.max_tokens=256, .temperature=.5f, .top_p=1}};
        if (!blank.url) blank.url = g_strdup("");
        if (!blank.model) blank.model = g_strdup("");
        fill_profile(a, &blank, "");
        g_free(blank.url);
        g_free(blank.model);
        a->current = (fyodor_resource_ref){0};
        a->revision = 0;
    } else if (index <= a->refs->len) {
        fyodor_resource_ref ref = g_array_index(a->refs, fyodor_resource_ref, index-1);
        fyodor_resource_record row = {0};
        if (fyodor_store_get(app->store, app->scope, &ref, 0, &row)) { notice(app, "Could not load this record."); return; }
        if (ref.kind == FYODOR_RESOURCE_AGENT_RUN) {
            set_contents(a->log, row.content);
            gtk_expander_set_expanded(GTK_EXPANDER(a->trace), TRUE);
            resource_message(a->status, "Saved trace opened below.");
        } else {
            Profile p = {0};
            if (decode(a, row.content, &p)) {
                a->current = row.ref;
                a->revision = row.revision;
                fill_profile(a, &p, row.title);
            } else notice(app, "Unsupported agent definition.");
            clear_profile(&p);
        }
        fyodor_resource_record_free(&row);
    }
}

static void use_endpoint(GtkWidget *source, Workspace *app)
{
    (void)source;
    Agents *a = app->agents_state;
    if (!remote_name(app)) { go_to(app, PAGE_SETTINGS); return; }
    gtk_editable_set_text(GTK_EDITABLE(a->url), remote_url(app));
    gtk_editable_set_text(GTK_EDITABLE(a->model), remote_name(app));
}

static void save_clicked(GtkWidget *source, Workspace *app)
{
    Agents *a = app->agents_state;
    gboolean trace = source == a->save_run;
    if (trace && !a->last) return;
    fyodor_resource_ref ref = trace ? (fyodor_resource_ref){.kind=FYODOR_RESOURCE_AGENT_RUN,
                                        .parent_id=a->last_agent.id} : a->current;
    if (!trace) ref.kind = FYODOR_RESOURCE_AGENT;
    if ((trace || !a->revision) && fyodor_uuid_generate(&ref.id)) return;
    char *json = NULL;
    if (!trace) {
        const char *url = gtk_editable_get_text(GTK_EDITABLE(a->url));
        const char *model = gtk_editable_get_text(GTK_EDITABLE(a->model));
        if (!*model || strlen(model)>256 || !*url || strlen(url)>2048 || strpbrk(url, "?#@ \t\r\n\\") ||
            !(g_str_has_prefix(url, "https://") || g_str_has_prefix(url, "http://"))) {
            notice(app, "Supply a model ID and endpoint without credentials or a query."); return;
        }
        Profile p = {.url = g_strdup(url), .model = g_strdup(model), .instructions = contents(a->instructions)};
        for (int i = 0; i < 3; ++i) p.allowed[i] = gtk_check_button_get_active(GTK_CHECK_BUTTON(a->checks[i]));
        p.turns = gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(a->numbers[0]));
        p.calls = gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(a->numbers[1]));
        p.settings.max_tokens = (size_t)gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(a->numbers[2]));
        p.settings.temperature = (float)gtk_spin_button_get_value(GTK_SPIN_BUTTON(a->numbers[3]));
        p.settings.top_p = (float)gtk_spin_button_get_value(GTK_SPIN_BUTTON(a->numbers[4]));
        if (strlen(p.instructions) <= 16384) json = encode(&p);
        clear_profile(&p);
        if (!json) { notice(app, "Keep instructions within 16 KiB."); return; }
    }
    fyodor_resource_input item = {ref, app->scope,
        trace ? "Agent run" : gtk_editable_get_text(GTK_EDITABLE(a->title)), trace ? a->last : json,
        trace ? "{\"agent_studio\":{\"version\":1,\"kind\":\"run\"}}" :
                "{\"agent_studio\":{\"version\":1,\"kind\":\"definition\"}}",
        trace ? "{\"agent_studio\":{\"operation\":\"client-endpoint-run\"}}" :
                "{\"agent_studio\":{\"operation\":\"agent-definition\"}}"};
    uint64_t revision = 0;
    if (!*item.title || fyodor_store_put(app->store, &item, trace ? 0 : a->revision, &revision))
        notice(app, "Could not save. Check the title, revision and parent agent.");
    else {
        if (!trace) { a->current = ref; a->revision = revision; a->dirty = FALSE; }
        else gtk_widget_set_sensitive(a->save_run, FALSE);
        list_agents(app);
        notice(app, "");
        resource_message(a->status, trace ? "Saved agent run." : "Profile saved.");
    }
    g_free(json);
}

static void run_done(Workspace *app, gboolean success, const char *status)
{
    Agents *a = app->agents_state;
    gtk_widget_set_sensitive(a->editor, TRUE);
    gtk_button_set_label(GTK_BUTTON(a->run), "Run agent");
    resource_message(a->status, status);
    gtk_widget_set_sensitive(a->save_run, success && a->last);
    set_contents(a->log, a->last ? a->last : "");
}

static void start_agent(GtkWidget *source, Workspace *app)
{
    Agents *a = app->agents_state;
    if (a->pending && a->pending->output == a->output) { cancel_generation(app); return; }
    if (a->dirty || !a->revision) { notice(app, "Save a profile before running it."); return; }
    char *input = contents(a->input);
    if (!*input || strlen(input)>8192) notice(app, "Enter an agent task up to 8 KiB.");
    else if (run_agent(app, &a->current, a->revision, input, a->output, run_done)) {
        gtk_widget_set_sensitive(a->editor, FALSE);
        gtk_button_set_label(GTK_BUTTON(source), "Stop");
        resource_message(a->status, "Waiting for the configured endpoint…");
    }
    g_free(input);
}

static GtkWidget *area(GtkWidget *parent, const char *heading, gboolean edit)
{
    GtkWidget *title = label(heading, "name");
    append(parent, title);
    GtkWidget *view = text_view(NULL);
    GtkWidget *wrap = scroll(view);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(view), edit);
    gtk_accessible_update_relation(GTK_ACCESSIBLE(view), GTK_ACCESSIBLE_RELATION_LABELLED_BY,
                                   title, NULL, -1);
    gtk_widget_set_size_request(wrap, -1, 104);
    gtk_widget_add_css_class(wrap, "prompt");
    gtk_widget_add_css_class(wrap, "agent-field");
    append(parent, wrap);
    return view;
}

static GtkWidget *field(Agents *a, const char *name)
{
    GtkWidget *entry = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(entry), name);
    append(a->editor, entry);
    g_signal_connect(entry, "changed", G_CALLBACK(changed), a);
    return entry;
}

GtkWidget *build_agents(Workspace *app)
{
    Agents *a = app->agents_state = g_new0(Agents, 1);
    a->refs = g_array_new(FALSE, FALSE, sizeof(fyodor_resource_ref));
    sqlite3_open(":memory:", &a->db);
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 12, "surface");
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    a->saved = gtk_drop_down_new(NULL, NULL);
    fit_string_dropdown(a->saved, 38);
    gtk_widget_set_hexpand(a->saved, TRUE);
    gtk_widget_set_tooltip_text(a->saved, "Saved agents and run traces");
    append(row, a->saved);
    append(row, button("Open", NULL, G_CALLBACK(load_agent), app));
    append(body, row);
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 14, NULL);
    append(body, columns);
    GtkWidget *card = a->editor = box(GTK_ORIENTATION_VERTICAL, 9, "card");
    append(columns, card);
    append(card, label("Agent profile", "section"));
    a->title = field(a, "Name");
    a->instructions = area(card, "Instructions", TRUE);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(a->instructions)), "changed", G_CALLBACK(changed), a);
    append(card, button("Use connection from Settings", NULL, G_CALLBACK(use_endpoint), app));
    a->url = field(a, "Endpoint URL");
    a->model = field(a, "Model ID");
    GtkWidget *expand = gtk_expander_new("Tools, limits and sampling");
    GtkWidget *advanced = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    gtk_widget_set_margin_top(advanced, 8);
    gtk_expander_set_child(GTK_EXPANDER(expand), advanced);
    append(card, expand);
    for (int i = 0; i < 3; ++i) {
        a->checks[i] = gtk_check_button_new_with_label(descriptions[i]);
        g_signal_connect(a->checks[i], "toggled", G_CALLBACK(changed), a);
        append(advanced, a->checks[i]);
    }
    const char *names[] = {"Turns", "Tool calls", "Tokens", "Temperature", "Top P"};
    const double lo[] = {1,0,1,0,.001}, hi[] = {12,48,4096,5,1};
    for (int i = 0; i < 5; ++i) {
        GtkWidget *pair = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
        GtkWidget *name = label(names[i], "name");
        gtk_widget_set_hexpand(name, TRUE);
        append(pair, name);
        a->numbers[i] = gtk_spin_button_new_with_range(lo[i], hi[i], i<3 ? 1 : .001);
        g_signal_connect(a->numbers[i], "value-changed", G_CALLBACK(changed), a);
        append(pair, a->numbers[i]);
        append(advanced, pair);
    }
    row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(row, button("Save profile", NULL, G_CALLBACK(save_clicked), app));
    a->history = button("Discard & open", "flat", G_CALLBACK(load_agent), app);
    append(row, a->history);
    append(card, row);
    GtkWidget *session = box(GTK_ORIENTATION_VERTICAL, 9, "card");
    append(columns, session);
    append(session, label("Agent run", "section"));
    a->input = area(session, "Task", TRUE);
    append(session, resource_label("The endpoint receives your task, instructions and permitted observations.", "muted"));
    row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    a->run = button("Run agent", "primary", G_CALLBACK(start_agent), app);
    a->save_run = button("Save run", NULL, G_CALLBACK(save_clicked), app);
    gtk_widget_set_sensitive(a->save_run, FALSE);
    append(row, a->run);
    append(row, a->save_run);
    append(session, row);
    a->status = resource_label("", "muted");
    gtk_widget_set_visible(a->status, FALSE);
    append(session, a->status);
    a->output = area(session, "Response", FALSE);
    a->trace = gtk_expander_new("Run trace");
    a->log = text_view("console");
    gtk_text_view_set_editable(GTK_TEXT_VIEW(a->log), FALSE);
    GtkWidget *trace = resource_scroll(a->log, 140);
    gtk_widget_set_margin_top(trace, 8);
    gtk_expander_set_child(GTK_EXPANDER(a->trace), trace);
    append(session, a->trace);
    list_agents(app);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(a->saved), 0);
    load_agent(NULL, app);
    return responsive_page(body, columns, 790);
}

gboolean agents_dirty(Workspace *app)
{
    Agents *a = app->agents_state;
    return a->dirty;
}

void agents_cleanup(Workspace *app)
{
    Agents *a = app->agents_state;
    sqlite3_close(a->db);
    g_array_unref(a->refs);
    g_free(a->last);
    g_free(a);
}

gboolean agents_test(Workspace *app)
{
    if (!app->testing) return FALSE;
    Agents *a = app->agents_state;
    gtk_editable_set_text(GTK_EDITABLE(a->title), "Example");
    gtk_editable_set_text(GTK_EDITABLE(a->url), "http://127.0.0.1:8080/v1");
    gtk_editable_set_text(GTK_EDITABLE(a->model), "Test");
    gtk_check_button_set_active(GTK_CHECK_BUTTON(a->checks[2]), TRUE);
    save_clicked(NULL, app);
    if (a->dirty || !a->revision) return FALSE;
    load_agent(NULL, app);
    return gtk_check_button_get_active(GTK_CHECK_BUTTON(a->checks[2])) && !a->dirty;
}
