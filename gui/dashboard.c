#include "gui.h"
#include "resources.h"
#include <string.h>

typedef struct {
    GtkWidget *active, *model_count, *runtime, *speed, *last, *logs, *pause, *find;
    GtkWidget *bench, *prompt, *result, *runs, *report, *start, *summary;
    GQueue entries;
    guint completed, total;
    double seconds, tokens;
    gboolean running;
} Dashboard;

static GtkWidget *caption(const char *text, const char *style)
{
    GtkWidget *w = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(w), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(w), PANGO_WRAP_WORD_CHAR);
    return w;
}

static void visit(GtkWidget *source, Workspace *app)
{
    go_to(app, (Page)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "target")));
}

static GtkWidget *link_to(Workspace *app, Page page, const char *title, const char *style)
{
    GtkWidget *b = button(title, style, G_CALLBACK(visit), app);
    g_object_set_data(G_OBJECT(b), "target", GINT_TO_POINTER((int)page));
    return b;
}

static GtkWidget *pane(GtkWidget *parent, const char *title)
{
    GtkWidget *card = box(GTK_ORIENTATION_VERTICAL, 9, "card");
    append(card, label(title, "eyebrow"));
    append(parent, card);
    return card;
}

static GtkWidget *dashboard_stat(GtkWidget *parent, const char *title)
{
    GtkWidget *card = pane(parent, title);
    GtkWidget *value = label("—", "metric");
    gtk_widget_set_hexpand(card, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(value), PANGO_ELLIPSIZE_END);
    append(card, value);
    return value;
}

static GtkWidget *shortcut(Workspace *app, Page page, const char *icon,
                           const char *title, const char *description)
{
    GtkWidget *action = link_to(app, page, title, "shortcut");
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 12, NULL);
    GtkIconTheme *theme = gtk_icon_theme_get_for_display(gdk_display_get_default());
    if (gtk_icon_theme_has_icon(theme, icon)) append(row, gtk_image_new_from_icon_name(icon));
    GtkWidget *copy = box(GTK_ORIENTATION_VERTICAL, 1, NULL);
    gtk_widget_set_hexpand(copy, TRUE);
    append(copy, label(title, "name"));
    append(copy, caption(description, "muted"));
    append(row, copy);
    if (gtk_icon_theme_has_icon(theme, "go-next-symbolic"))
        append(row, gtk_image_new_from_icon_name("go-next-symbolic"));
    gtk_button_set_child(GTK_BUTTON(action), row);
    gtk_accessible_update_property(GTK_ACCESSIBLE(action), GTK_ACCESSIBLE_PROPERTY_LABEL, title,
                                   GTK_ACCESSIBLE_PROPERTY_DESCRIPTION, description, -1);
    return action;
}

static GtkWidget *overview(Workspace *app, Dashboard *d)
{
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 16, "surface");
    GtkWidget *hero = box(GTK_ORIENTATION_VERTICAL, 12, "hero");
    append(body, hero);
    append(hero, label("LOCAL WORKSPACE", "eyebrow"));
    d->active = caption("", "heading");
    gtk_label_set_ellipsize(GTK_LABEL(d->active), PANGO_ELLIPSIZE_MIDDLE);
    append(hero, d->active);
    append(hero, caption("Chat with a model or test a single prompt in the Playground.", NULL));
    GtkWidget *buttons = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(buttons, link_to(app, PAGE_MODELS, "Models", "primary"));
    append(buttons, link_to(app, PAGE_CHAT, "Chat", NULL));
    append(buttons, link_to(app, PAGE_PLAYGROUND, "Playground", NULL));
    append(hero, buttons);
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 12, NULL);
    gtk_box_set_homogeneous(GTK_BOX(row), TRUE);
    d->model_count = dashboard_stat(row, "LOADED");
    d->runtime = dashboard_stat(row, "RUNTIME");
    append(body, row);
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    append(body, columns);
    GtkWidget *work = pane(columns, "QUICK ACCESS");
    const struct { Page page; const char *icon, *title, *description; } pages[] = {
        {PAGE_WRITING, "document-edit-symbolic", "Writing", "Edit a draft or restore a revision"},
        {PAGE_INFERENCE, "preferences-system-symbolic", "Inference", "Tune sampling and cache settings"},
        {PAGE_TRAINING, "applications-engineering-symbolic", "Training", "Train a model or resume a checkpoint"},
        {PAGE_BENCHMARK, "media-playlist-repeat-symbolic", "Benchmarks", "Run tests or compare reports"}
    };
    for (size_t i = 0; i < G_N_ELEMENTS(pages); ++i)
        append(work, shortcut(app, pages[i].page, pages[i].icon, pages[i].title, pages[i].description));
    GtkWidget *session = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    append(columns, session);
    d->speed = caption("Run a local prompt to see first-token latency and decode speed.", "muted");
    append(pane(session, "LAST LOCAL GENERATION"), d->speed);
    d->last = caption("No activity yet.", "muted");
    gtk_label_set_lines(GTK_LABEL(d->last), 3);
    gtk_label_set_ellipsize(GTK_LABEL(d->last), PANGO_ELLIPSIZE_END);
    GtkWidget *recent = pane(session, "LATEST ACTIVITY");
    append(recent, d->last);
    GtkWidget *logs_link = link_to(app, PAGE_LOGS, "View logs", "flat");
    gtk_widget_set_halign(logs_link, GTK_ALIGN_START);
    append(recent, logs_link);
    return responsive_page(body, columns, 782);
}

void dashboard_generation(Workspace *app)
{
    Dashboard *d = app->dashboard_state;
    if (!d) return;
    const nya_generation_metrics *m = &app->metrics;
    char *summary = g_strdup_printf("%s  ·  %s  ·  %zu output tokens\nFirst token %.1f ms  ·  %.1f tokens/s",
        m->compute ? m->compute : "Local", m->execution ? m->execution : "default", app->generated_tokens,
        m->ttft_ms, m->decode_ms > 0 ? (double)m->decode_tokens * 1000 / m->decode_ms : 0);
    gtk_label_set_text(GTK_LABEL(d->speed), summary);
    g_free(summary);
}

static void render_logs(GtkWidget *source, Workspace *app)
{
    (void)source;
    Dashboard *d = app->dashboard_state;
    if (gtk_check_button_get_active(GTK_CHECK_BUTTON(d->pause))) return;
    char *query = g_utf8_casefold(gtk_editable_get_text(GTK_EDITABLE(d->find)), -1);
    GString *text = g_string_new(NULL);
    for (GList *i = d->entries.head; i; i = i->next) {
        char *fold = g_utf8_casefold(i->data, -1);
        if (!*query || strstr(fold, query)) g_string_append_printf(text, "%s\n", (char *)i->data);
        g_free(fold);
    }
    set_contents(d->logs, text->str);
    g_string_free(text, TRUE);
    g_free(query);
}

void log_activity(Workspace *app, const char *message)
{
    Dashboard *d = app->dashboard_state;
    if (!d || !message || !*message) return;
    GDateTime *now = g_date_time_new_now_local();
    char *stamp = g_date_time_format(now, "%H:%M:%S");
    char *line = g_strdup_printf("%s    %s", stamp, message);
    g_date_time_unref(now);
    g_free(stamp);
    g_queue_push_head(&d->entries, line);
    if (d->entries.length > 500) g_free(g_queue_pop_tail(&d->entries));
    gtk_label_set_text(GTK_LABEL(d->last), line);
    render_logs(NULL, app);
}

static void clear_logs(GtkWidget *source, Workspace *app)
{
    Dashboard *d = app->dashboard_state;
    g_queue_clear_full(&d->entries, g_free);
    gtk_label_set_text(GTK_LABEL(d->last), "No activity yet.");
    gtk_check_button_set_active(GTK_CHECK_BUTTON(d->pause), FALSE);
    render_logs(source, app);
}

static void copy_view(GtkWidget *source, GtkWidget *view)
{
    char *text = contents(view);
    gdk_clipboard_set_text(gtk_widget_get_clipboard(source), text);
    g_free(text);
}

static GtkWidget *copy_button(GtkWidget *view)
{
    GtkWidget *b = gtk_button_new_with_label("Copy");
    g_signal_connect(b, "clicked", G_CALLBACK(copy_view), view);
    return b;
}

static GtkWidget *console_view(GtkWidget *parent, int height)
{
    GtkWidget *view = text_view("console");
    gtk_text_view_set_editable(GTK_TEXT_VIEW(view), FALSE);
    gtk_text_view_set_cursor_visible(GTK_TEXT_VIEW(view), FALSE);
    GtkWidget *frame = scroll(view);
    gtk_widget_set_size_request(frame, -1, height);
    append(parent, frame);
    return view;
}

static GtkWidget *logs(Workspace *app, Dashboard *d)
{
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 12, "surface");
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    d->pause = gtk_check_button_new_with_label("Pause");
    d->find = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(d->find), "Filter activity");
    gtk_widget_set_hexpand(d->find, TRUE);
    append(bar, d->find);
    append(bar, d->pause);
    append(body, bar);
    d->logs = console_view(body, 150);
    append(bar, copy_button(d->logs));
    append(bar, button("Clear", NULL, G_CALLBACK(clear_logs), app));
    append(body, caption("Last 500 events in this session. Detailed trainer output is in Training.", "muted"));
    g_signal_connect(d->pause, "toggled", G_CALLBACK(render_logs), app);
    g_signal_connect(d->find, "changed", G_CALLBACK(render_logs), app);
    return body;
}

static void next_run(Workspace *app);

static void measured(Workspace *app, gboolean ok, const char *status)
{
    Dashboard *d = app->dashboard_state;
    if (ok) {
        nya_generation_metrics m = app->metrics;
        d->tokens += (double)m.decode_tokens;
        d->seconds += m.decode_ms / 1000;
        char *line = g_strdup_printf("%u\t%zu\t%zu\t%.2f\t%.2f\t%.2f\t%.2f\n", ++d->completed,
            app->prompt_tokens, app->generated_tokens, m.prompt_ms, m.ttft_ms, m.decode_ms,
            m.decode_ms > 0 ? 1000 * (double)m.decode_tokens / m.decode_ms : 0);
        GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(d->report));
        gtk_text_buffer_insert_at_cursor(buffer, line, -1);
        g_free(line);
        char *stats = g_strdup_printf("%u / %u runs  ·  %.2f decode tokens/s", d->completed, d->total,
            d->seconds > 0 ? d->tokens / d->seconds : 0);
        gtk_label_set_text(GTK_LABEL(d->summary), stats);
        g_free(stats);
        if (d->completed < d->total) { next_run(app); return; }
    } else gtk_label_set_text(GTK_LABEL(d->summary), status);
    d->running = FALSE;
    gtk_button_set_label(GTK_BUTTON(d->start), "Run benchmark");
    gtk_widget_set_sensitive(d->bench, TRUE);
}

static void next_run(Workspace *app)
{
    Dashboard *d = app->dashboard_state;
    char *input = contents(d->prompt);
    if (!run_prompt(app, input, d->result, measured)) measured(app, FALSE, "Could not start the benchmark.");
    g_free(input);
}

static void benchmark_clicked(GtkWidget *source, Workspace *app)
{
    Dashboard *d = app->dashboard_state;
    if (d->running) { cancel_generation(app); return; }
    if (!app->model_path || app->run || app->loading) { notice(app, "Select an idle model first."); return; }
    d->total = (guint)gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(d->runs));
    d->running = TRUE;
    d->tokens = d->seconds = 0;
    d->completed = 0;
    set_contents(d->report, "Run\tIn\tOut\tPrompt ms\tTTFT ms\tDecode ms\tTok/s\n");
    gtk_widget_set_sensitive(d->bench, FALSE);
    gtk_button_set_label(GTK_BUTTON(source), "Stop");
    gtk_label_set_text(GTK_LABEL(d->summary), "Measuring…");
    next_run(app);
}

static GtkWidget *benchmark(Workspace *app, Dashboard *d)
{
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    append(page, build_comparison(app));
    GtkWidget *custom = gtk_expander_new("Run a custom prompt benchmark");
    gtk_widget_add_css_class(custom, "card");
    append(page, custom);
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    gtk_expander_set_child(GTK_EXPANDER(custom), body);
    d->bench = pane(body, "BENCHMARK PROMPT");
    d->prompt = text_view(NULL);
    set_contents(d->prompt, "Write a short story about an explorer on a snowy mountain.");
    GtkWidget *view = scroll(d->prompt);
    gtk_widget_set_size_request(view, -1, 96);
    append(d->bench, view);
    GtkWidget *options = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(options, label("Runs", "name"));
    d->runs = gtk_spin_button_new_with_range(1, 20, 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(d->runs), 3);
    append(options, d->runs);
    append(options, link_to(app, PAGE_INFERENCE, "Inference", NULL));
    append(d->bench, options);
    append(d->bench, caption("Each run uses the current inference settings. Use a fixed seed or Greedy for repeatable samples.", "muted"));
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    d->summary = caption("Ready", "muted");
    gtk_widget_set_hexpand(d->summary, TRUE);
    append(row, d->summary);
    d->start = button("Run benchmark", "primary", G_CALLBACK(benchmark_clicked), app);
    append(row, d->start);
    append(body, row);
    d->report = console_view(pane(body, "TIMINGS"), 148);
    append(row, copy_button(d->report));
    d->result = console_view(pane(body, "LATEST OUTPUT"), 130);
    return scroll(page);
}

static void spacious(GtkCheckButton *source, Workspace *app)
{
    gboolean large = gtk_check_button_get_active(source);
    if (large) gtk_widget_add_css_class(app->root, "spacious");
    else gtk_widget_remove_css_class(app->root, "spacious");
    g_key_file_set_boolean(app->prefs, "Desktop", "large", large);
}

static void change_theme(GtkWidget *source, Workspace *app)
{
    (void)source;
    g_signal_emit_by_name(app->theme, "clicked");
}

typedef struct {
    const char *key, *label;
    const char *choices[6], *styles[6];
} Appearance;

static const Appearance looks[] = {
    {"accent", "Accent", {"Blue", "Teal", "Plum", "Clay", NULL},
        {NULL, "teal", "plum", "clay", NULL}},
    {"font", "Text font", {"System", "Serif", "Monospace", NULL},
        {NULL, "serif", "mono", NULL}},
    {"density", "Spacing", {"Standard", "Compact", NULL}, {NULL, "dense", NULL}},
    {"shape", "Corners", {"Rounded", "Square", NULL}, {NULL, "square", NULL}}
};

static void appearance_changed(GObject *source, GParamSpec *spec, Workspace *app)
{
    (void)spec;
    guint which = GPOINTER_TO_UINT(g_object_get_data(source, "look"));
    const Appearance *look = &looks[which];
    guint selected = gtk_drop_down_get_selected(GTK_DROP_DOWN(source));
    for (guint i = 1; look->styles[i]; ++i) {
        if (selected == i) gtk_widget_add_css_class(app->root, look->styles[i]);
        else gtk_widget_remove_css_class(app->root, look->styles[i]);
    }
    g_key_file_set_integer(app->prefs, "Desktop", look->key, (int)selected);
}

static void appearance_controls(Workspace *app, GtkWidget *parent)
{
    GtkWidget *expand = gtk_expander_new("Customize appearance");
    GtkWidget *fields = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    gtk_expander_set_child(GTK_EXPANDER(expand), fields);
    for (guint i = 0; i < G_N_ELEMENTS(looks); ++i) {
        const Appearance *look = &looks[i];
        GtkWidget *line = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
        GtkWidget *name = label(look->label, "name");
        gtk_widget_set_hexpand(name, TRUE);
        append(line, name);
        GtkWidget *menu = gtk_drop_down_new_from_strings(look->choices);
        gtk_widget_set_size_request(menu, 160, -1);
        g_object_set_data(G_OBJECT(menu), "look", GUINT_TO_POINTER(i));
        g_signal_connect(menu, "notify::selected", G_CALLBACK(appearance_changed), app);
        int saved = g_key_file_get_integer(app->prefs, "Desktop", look->key, NULL);
        if (saved > 0 && (guint)saved < G_N_ELEMENTS(look->choices) && look->choices[saved])
            gtk_drop_down_set_selected(GTK_DROP_DOWN(menu), (guint)saved);
        append(line, menu);
        append(fields, line);
    }
    append(parent, expand);
}

static GtkWidget *keyboard_shortcuts(void)
{
    const struct { const char *key, *action; } commands[] = {
        {"K", "Find a page"}, {"1", "Open Writing"}, {"2", "Open Playground"}, {"3", "Open Chat"},
        {"Enter", "Generate or send"}, {NULL, "Stop generation or close the sidebar"},
        {"N", "Start a conversation or note"}, {"B", "Toggle the sidebar"},
        {"F", "Search the writing library"}, {"S", "Save a draft"}
    };
#ifdef __APPLE__
    const char *modifier = "Cmd";
#else
    const char *modifier = "Ctrl";
#endif
    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(grid), 14);
    gtk_grid_set_row_spacing(GTK_GRID(grid), 7);
    for (guint i = 0; i < G_N_ELEMENTS(commands); ++i) {
        char *text = commands[i].key ? g_strdup_printf("%s+%s", modifier, commands[i].key) : g_strdup("Esc");
        GtkWidget *key = label(text, "keycap");
        gtk_label_set_xalign(GTK_LABEL(key), 0.5f);
        gtk_widget_set_valign(key, GTK_ALIGN_CENTER);
        GtkWidget *description = caption(commands[i].action, NULL);
        gtk_widget_set_size_request(description, 118, -1);
        gtk_widget_set_hexpand(description, TRUE);
        gtk_grid_attach(GTK_GRID(grid), key, 0, (int)i, 1, 1);
        gtk_grid_attach(GTK_GRID(grid), description, 1, (int)i, 1, 1);
        g_free(text);
    }
    return grid;
}

static GtkWidget *settings(Workspace *app)
{
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 12, "surface");
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 14, NULL);
    GtkWidget *local = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    GtkWidget *services = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    append(body, columns);
    append(columns, local);
    append(columns, services);
    GtkWidget *desktop = pane(local, "APPEARANCE");
    GtkWidget *large = gtk_check_button_new_with_label("Larger text in editors and responses");
    append(desktop, large);
    g_signal_connect(large, "toggled", G_CALLBACK(spacious), app);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(large), g_key_file_get_boolean(app->prefs, "Desktop", "large", NULL));
    append(desktop, button("Switch light or dark theme", NULL, G_CALLBACK(change_theme), app));
    appearance_controls(app, desktop);
    /* Keep updates near the top when the two columns stack. */
    append(local, build_updates(app));
    append(services, build_remote(app));
    GtkWidget *data = pane(local, "WORKSPACE");
    GtkWidget *path = caption(app->path, "name");
    gtk_label_set_selectable(GTK_LABEL(path), TRUE);
    append(data, path);
    append(data, caption(app->scope, "muted"));
    append(data, caption("Use --store and --namespace to switch workspaces. Preferences and conversation history are stored beside the library.", "muted"));
    GtkWidget *shortcuts = gtk_expander_new("Keyboard shortcuts");
    gtk_widget_add_css_class(shortcuts, "card");
    GtkWidget *keys = keyboard_shortcuts();
    gtk_widget_set_margin_top(keys, 10);
    gtk_expander_set_child(GTK_EXPANDER(shortcuts), keys);
    append(local, shortcuts);
    GtkWidget *advanced = pane(body, "ADVANCED");
    append(advanced, build_atlas(app));
    return responsive_page(body, columns, 784);
}

void dashboard_sync(Workspace *app)
{
    Dashboard *d = app->dashboard_state;
    if (!d) return;
    if (!app->loading && !app->run) {
        char *count = g_strdup_printf("%zu model%s", app->models.count, app->models.count == 1 ? "" : "s");
        gtk_label_set_text(GTK_LABEL(d->model_count), count);
        g_free(count);
        char *name = app->model_path ? g_path_get_basename(app->model_path) : g_strdup("Choose a local model");
        gtk_label_set_text(GTK_LABEL(d->active), name);
        gtk_widget_set_tooltip_text(d->active, app->model_path);
        g_free(name);
    }
    gtk_label_set_text(GTK_LABEL(d->runtime), app->run ? "Generating" : app->loading ? "Working" : "Ready");
}

void build_dashboard(Workspace *app)
{
    Dashboard *d = app->dashboard_state = g_new0(Dashboard, 1);
    app->views[PAGE_OVERVIEW] = overview(app, d);
    app->views[PAGE_LOGS] = logs(app, d);
    app->views[PAGE_BENCHMARK] = benchmark(app, d);
    app->views[PAGE_SETTINGS] = settings(app);
    log_activity(app, "Workspace opened");
}

void dashboard_cleanup(Workspace *app)
{
    Dashboard *d = app->dashboard_state;
    g_queue_clear_full(&d->entries, g_free);
    g_free(d);
    app->dashboard_state = NULL;
}
