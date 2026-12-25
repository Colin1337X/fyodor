#include "gui.h"
#include "resources.h"
#include "companion.h"
#include "llm_internal.h"
#include "remote.h"
#include <errno.h>
#include <string.h>

enum { TOKENS, TEMP, TOP_P, TOP_K, PRESENCE, FREQUENCY, SPECULATIVE, GPU, THREADS, BATCH, FIELDS };
static const struct {
    const char *key, *name, *hint;
    double min, max, step, initial;
} fields[] = {
    {"tokens", "Response limit", "Maximum new tokens", 1, 4096, 1, 256},
    {"temperature", "Temperature", "Zero selects the most likely token", 0, 5, .01, .8},
    {"top_p", "Top P", "Cumulative probability", .001, 1, .001, .95},
    {"top_k", "Top K", "Zero keeps all candidates", 0, 1000000, 1, 40},
    {"presence", "Presence penalty", "Adjust the chance of repeating any token", -2, 2, .01, 0},
    {"frequency", "Frequency penalty", "Scale the penalty by repetition count", -2, 2, .01, 0},
    {"speculative", "Proposals", "Maximum draft tokens per round", 1, 32, 1, 4},
    {"gpu", "GPU FFN layers", "−1 follows the environment, 0 disables offload", -1, 4096, 1, -1},
    {"threads", "Taffy threads", "Zero uses the engine default", 0, 512, 1, 0},
    {"batch", "Taffy batch size", "Zero uses the engine default", 0, 8192, 1, 0}
};
static const char *const caches[] = {"Automatic", "f32", "f16", "q8_0", "q4_0", "turboquant3", "turboquant4", NULL};

typedef struct {
    GtkWidget *values[FIELDS], *seed, *stops[NYA_GENERATION_MAX_STOPS], *kv, *draft, *engine, *stats, *split, *device;
    uint64_t drafts[NYA_MODEL_LIMIT + 1];
    nya_companion companion;
} Inference;

typedef struct {
    Workspace *app;
    nya_generation_request request;
    nya_generation_stream stream;
    nya_generation_response response;
    PromptDone done;
    char *prompt, *gemma_prompt;
    char *stops[NYA_GENERATION_MAX_STOPS];
    gboolean taffy;
    Connection *connection;
    char error[512];
} Generation;

static GtkWidget *card(GtkWidget *parent, const char *name)
{
    GtkWidget *section = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    if (name) append(section, label(name, "section"));
    append(parent, section);
    return section;
}

static void row(GtkWidget *group, const char *name, const char *hint, GtkWidget *control)
{
    GtkWidget *line = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
    GtkWidget *caption = box(GTK_ORIENTATION_VERTICAL, 2, NULL);
    gtk_widget_set_hexpand(caption, TRUE);
    GtkWidget *title = label(name, "name");
    gtk_label_set_mnemonic_widget(GTK_LABEL(title), control);
    gtk_label_set_wrap(GTK_LABEL(title), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(title), PANGO_WRAP_WORD_CHAR);
    append(caption, title);
    GtkWidget *info = label(hint, "muted");
    gtk_label_set_wrap(GTK_LABEL(info), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(info), PANGO_WRAP_WORD_CHAR);
    append(caption, info);
    gtk_widget_set_valign(control, GTK_ALIGN_CENTER);
    gtk_widget_set_size_request(control, 136, -1);
    append(line, caption);
    append(line, control);
    append(group, line);
}

static guint pref_index(Workspace *app, const char *key, int limit)
{
    int n = g_key_file_get_integer(app->prefs, "Inference", key, NULL);
    return n >= 0 && n < limit ? (guint)n : 0;
}

const char *inference_provider(Workspace *app)
{
    Inference *state = app->inference_state;
    if (app->model_path && gtk_drop_down_get_selected(GTK_DROP_DOWN(state->engine)) == 1)
        return state->companion.split_active ? "cuda" : "cpu";
    return active_provider(app);
}

static void device_changed(GObject *source, GParamSpec *spec, Workspace *app)
{
    (void)spec;
    /* The menu is disabled while a worker owns the model registry. Provider
     * names have static storage, independent of the lifetime of the menu. */
    if (app->loading || app->run) return;
    app->device = model_provider_at(GTK_WIDGET(source), gtk_drop_down_get_selected(GTK_DROP_DOWN(source)));
    if (app->device) g_key_file_set_string(app->prefs, "Inference", "device", app->device);
    else g_key_file_remove_key(app->prefs, "Inference", "device", NULL);
}

static void engine_changed(GObject *source, GParamSpec *spec, Workspace *app)
{
    (void)spec;
    Inference *state = app->inference_state;
    gboolean taffy = gtk_drop_down_get_selected(GTK_DROP_DOWN(source)) == 1;
    if (app->built) g_key_file_set_integer(app->prefs, "Inference", "engine", taffy ? 1 : 0);
    gtk_widget_set_visible(gtk_widget_get_parent(state->values[THREADS]), taffy);
    gtk_widget_set_visible(gtk_widget_get_parent(state->values[BATCH]), taffy);
    gtk_widget_set_visible(gtk_widget_get_parent(state->device), !taffy);
    if (app->built) runtime_changed(app);
}

static void preset(GtkWidget *source, Workspace *app)
{
    Inference *state = app->inference_state;
    int mode = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "mode"));
    for (int i = mode ? TEMP : 0; i < (mode ? SPECULATIVE : FIELDS); ++i)
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(state->values[i]), fields[i].initial);
    if (!mode) {
        gtk_check_button_set_active(GTK_CHECK_BUTTON(state->split), FALSE);
        gtk_drop_down_set_selected(GTK_DROP_DOWN(state->kv), 0);
        gtk_drop_down_set_selected(GTK_DROP_DOWN(state->engine), 0);
        if (!app->loading && !app->run) gtk_drop_down_set_selected(GTK_DROP_DOWN(state->device), 0);
        gtk_drop_down_set_selected(GTK_DROP_DOWN(state->draft), 0);
        gtk_editable_set_text(GTK_EDITABLE(state->seed), "");
        for (size_t i = 0; i < G_N_ELEMENTS(state->stops); ++i)
            gtk_editable_set_text(GTK_EDITABLE(state->stops[i]), "");
    } else if (mode == 1) {
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(state->values[TEMP]), 0);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(state->values[TOP_P]), 1);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(state->values[TOP_K]), 1);
    } else if (mode == 3) {
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(state->values[TEMP]), 1);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(state->values[TOP_K]), 80);
    }
}

void configure_inference(Workspace *app)
{
    /* Both GTK and the optional provider can start background threads. */
    app->split_override = g_getenv("FYODOR_SPLIT") != NULL;
    if (!g_strcmp0(app->launch_engine, "taffy") && app->device) {
        app->split_override = TRUE;
        if (nya_companion_set_split(!strcmp(app->device, "cuda") ? "host-ffn" : "0")) {
            g_printerr("Could not configure the requested Taffy device.\n");
            app->exit_status = 1;
        }
    } else if (!app->split_override && g_key_file_get_boolean(app->prefs, "Inference", "cuda", NULL))
        nya_companion_set_split("host-ffn");
}

GtkWidget *build_inference(Workspace *app)
{
    Inference *state = app->inference_state = g_new0(Inference, 1);
    nya_companion_open(&state->companion);
    gboolean request_taffy = !g_strcmp0(app->launch_engine, "taffy");
    if (request_taffy && !state->companion.api) {
        g_printerr("Cannot start Taffy. %s\n", state->companion.error ? state->companion.error :
                   "Install a compatible engine alongside Fyodor.");
        app->exit_status = 1;
    }
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    GtkWidget *hint = label("Chat, Playground and other local prompts share these settings. Changes apply to the next request.", "muted");
    gtk_label_set_wrap(GTK_LABEL(hint), TRUE);
    append(body, hint);
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 14, NULL);
    GtkWidget *left = box(GTK_ORIENTATION_VERTICAL, 14, NULL);
    GtkWidget *right = box(GTK_ORIENTATION_VERTICAL, 14, NULL);
    append(columns, left);
    append(columns, right);
    append(body, columns);
    GtkWidget *sampling = card(left, NULL);
    GtkWidget *heading = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(heading, resource_label("Sampling", "section"));
    GtkWidget *reset = button("Reset all", "flat", G_CALLBACK(preset), app);
    gtk_widget_set_tooltip_text(reset, "Restore all inference settings, including engine, seed and stop sequences");
    append(heading, reset);
    append(sampling, heading);
    GtkWidget *modes = box(GTK_ORIENTATION_HORIZONTAL, 4, "tabs");
    gtk_box_set_homogeneous(GTK_BOX(modes), TRUE);
    gtk_widget_add_css_class(modes, "sampling-tabs");
    const char *options[] = {"Greedy", "Balanced", "Creative"};
    for (size_t i = 0; i < G_N_ELEMENTS(options); i++) {
        GtkWidget *item = button(options[i], NULL, G_CALLBACK(preset), app);
        g_object_set_data(G_OBJECT(item), "mode", GINT_TO_POINTER((int)i + 1));
        append(modes, item);
    }
    append(sampling, modes);
    GtkWidget *advanced = card(right, "Engine & memory");
    const char *engines[] = {"nya", state->companion.api ? "Taffy" : NULL, NULL};
    state->engine = gtk_drop_down_new_from_strings(engines);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(state->engine), app->launch_engine ?
        (request_taffy && state->companion.api ? 1u : 0u) : pref_index(app, "engine", state->companion.api ? 2 : 1));
    row(advanced, "Engine", state->companion.api ?
        (state->companion.split_active ? "Taffy split is active" : "Taffy is available") :
        "Optional Taffy module unavailable", state->engine);
    if (state->companion.error) gtk_widget_set_tooltip_text(state->engine, state->companion.error);
    state->device = model_providers(TRUE);
    char *saved = g_key_file_get_string(app->prefs, "Inference", "device", NULL);
    const char *initial = app->device ? app->device : saved;
    GListModel *devices = gtk_drop_down_get_model(GTK_DROP_DOWN(state->device));
    for (guint i = 1; initial && i < g_list_model_get_n_items(devices); ++i) {
        const char *name = model_provider_at(state->device, i);
        if (!g_strcmp0(name, initial)) {
            app->device = name;
            gtk_drop_down_set_selected(GTK_DROP_DOWN(state->device), i);
            break;
        }
    }
    g_free(saved);
    g_signal_connect(state->device, "notify::selected", G_CALLBACK(device_changed), app);
    row(advanced, "New model device", "Change loaded models in Models", state->device);
    state->split = gtk_check_button_new_with_label("Enable CUDA");
    gboolean use_cuda = g_key_file_get_boolean(app->prefs, "Inference", "cuda", NULL);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(state->split), use_cuda);
    gtk_widget_set_sensitive(state->split, state->companion.split_available || use_cuda);
    row(advanced, "Taffy on next launch", app->split_override ? "Overridden for this launch" :
        state->companion.split_available ? "Use GPU attention with host feed-forward layers" :
        "CUDA-enabled Taffy is unavailable", state->split);
    state->kv = gtk_drop_down_new_from_strings(caches);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(state->kv), pref_index(app, "cache", G_N_ELEMENTS(caches) - 1));
    row(advanced, "KV cache", "Precision and compression of attention history", state->kv);
    state->draft = gtk_drop_down_new(NULL, NULL);
    fit_string_dropdown(state->draft, 12);
    row(advanced, "Draft model", "Load another compatible GGUF for speculative decoding", state->draft);
    for (int i = 0; i < FIELDS; ++i) {
        GtkWidget *w;
        if (i == TOKENS || i == TEMP) {
            GtkSpinButton *other = GTK_SPIN_BUTTON(i == TOKENS ? app->tokens : app->temperature);
            w = gtk_spin_button_new(gtk_spin_button_get_adjustment(other), fields[i].step, i == TOKENS ? 0 : 2);
        } else w = gtk_spin_button_new_with_range(fields[i].min, fields[i].max, fields[i].step);
        state->values[i] = w;
        double value;
        GError *error = NULL;
        value = g_key_file_get_double(app->prefs, "Inference", fields[i].key, &error);
        if (error || !(value >= fields[i].min && value <= fields[i].max)) value = fields[i].initial;
        g_clear_error(&error);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(w), value);
        row(i < SPECULATIVE ? sampling : advanced, fields[i].name, fields[i].hint, w);
    }
    g_signal_connect(state->engine, "notify::selected", G_CALLBACK(engine_changed), app);
    engine_changed(G_OBJECT(state->engine), NULL, app);
    state->seed = gtk_entry_new();
    gtk_editable_set_width_chars(GTK_EDITABLE(state->seed), 10);
    gtk_editable_set_max_width_chars(GTK_EDITABLE(state->seed), 12);
    gtk_entry_set_placeholder_text(GTK_ENTRY(state->seed), "Random");
    gtk_entry_set_max_length(GTK_ENTRY(state->seed), 20);
    char *seed = g_key_file_get_string(app->prefs, "Inference", "seed", NULL);
    if (seed) gtk_editable_set_text(GTK_EDITABLE(state->seed), seed);
    g_free(seed);
    row(sampling, "Seed", "Enter an unsigned integer for repeatable sampling", state->seed);
    GtkWidget *stops = card(left, "Stop sequences");
    append(stops, resource_label("Use one literal string per field, up to 128 bytes.", "muted"));
    for (size_t i = 0; i < G_N_ELEMENTS(state->stops); ++i) {
        char key[16];
        g_snprintf(key, sizeof(key), "Stop %u", (unsigned)i + 1);
        GtkWidget *entry = state->stops[i] = gtk_entry_new();
        gtk_entry_set_placeholder_text(GTK_ENTRY(entry), key);
        char *v = g_key_file_get_string(app->prefs, "Inference", key, NULL);
        if (v) gtk_editable_set_text(GTK_EDITABLE(entry), v);
        g_free(v);
        append(stops, entry);
    }
    state->stats = label("Run a prompt to see timing and cache use.", "muted");
    gtk_label_set_selectable(GTK_LABEL(state->stats), TRUE);
    gtk_label_set_wrap(GTK_LABEL(state->stats), TRUE);
    append(card(right, "Last generation"), state->stats);
    return responsive_page(body, columns, 904);
}

void inference_sync(Workspace *app)
{
    Inference *state = app->inference_state;
    gtk_widget_set_sensitive(state->device, !app->loading && !app->run);
    if (app->loading || app->run) return;
    guint old = gtk_drop_down_get_selected(GTK_DROP_DOWN(state->draft)), selected = 0;
    uint64_t id = old < G_N_ELEMENTS(state->drafts) ? state->drafts[old] : 0;
    GtkStringList *list = gtk_string_list_new(NULL);
    gtk_string_list_append(list, "Off");
    guint count = 0;
    for (size_t i = 0; i < app->models.count; ++i) {
        const nya_model *model = &app->models.models[i];
        if (!model->draft_supported || !g_strcmp0(model->path, app->model_path)) continue;
        state->drafts[++count] = model->id;
        if (model->id == id) selected = count;
        char *name = g_path_get_basename(model->path);
        char *display = g_strdup_printf("#%" G_GUINT64_FORMAT "  %s", (guint64)model->id, name);
        char *valid = g_utf8_make_valid(display, -1);
        gtk_string_list_append(list, valid);
        g_free(valid);
        g_free(display);
        g_free(name);
    }
    gtk_drop_down_set_model(GTK_DROP_DOWN(state->draft), G_LIST_MODEL(list));
    gtk_drop_down_set_selected(GTK_DROP_DOWN(state->draft), selected);
    g_object_unref(list);
}

void inference_cleanup(Workspace *app)
{
    Inference *state = app->inference_state;
    for (int i = 0; i < FIELDS; ++i)
        g_key_file_set_double(app->prefs, "Inference", fields[i].key,
                              gtk_spin_button_get_value(GTK_SPIN_BUTTON(state->values[i])));
    g_key_file_set_integer(app->prefs, "Inference", "cache", (int)gtk_drop_down_get_selected(GTK_DROP_DOWN(state->kv)));
    g_key_file_set_string(app->prefs, "Inference", "seed", gtk_editable_get_text(GTK_EDITABLE(state->seed)));
    for (size_t i = 0; i < G_N_ELEMENTS(state->stops); ++i) {
        char key[16];
        g_snprintf(key, sizeof(key), "Stop %u", (unsigned)i + 1);
        g_key_file_set_string(app->prefs, "Inference", key, gtk_editable_get_text(GTK_EDITABLE(state->stops[i])));
    }
    g_key_file_set_boolean(app->prefs, "Inference", "cuda", gtk_check_button_get_active(GTK_CHECK_BUTTON(state->split)));
    nya_companion_close(&state->companion);
    g_free(state);
}

/* Only the worker accesses the registry between submission and completion.
 * The controls remain editable while a snapshot is in flight. */
static int cancelled(void *data)
{
    Workspace *app = data;
    return g_cancellable_is_cancelled(app->run);
}

static int emit_text(void *data, const char *bytes, size_t length)
{
    Workspace *app = data;
    if (cancelled(data)) return 1;
    g_async_queue_push(app->chunks, g_strndup(bytes, length));
    return 0;
}

static nya_model *by_id(Workspace *app, uint64_t id)
{
    for (size_t i = 0; i < app->models.count; i++)
        if (app->models.models[i].id == id) return &app->models.models[i];
    return NULL;
}

static gboolean snapshot(Workspace *app, Generation *job, const nya_generation_request *settings)
{
    Inference *state = app->inference_state;
    nya_generation_request *r = &job->request;
    double values[FIELDS];
    for (int i = 0; i < FIELDS; ++i) {
        GtkSpinButton *button = GTK_SPIN_BUTTON(state->values[i]);
        gtk_spin_button_update(button);
        values[i] = gtk_spin_button_get_value(button);
    }
    r->max_tokens = (size_t)values[TOKENS];
    r->temperature = (float)values[TEMP];
    r->top_p = (float)values[TOP_P];
    r->top_k = (size_t)values[TOP_K];
    r->frequency_penalty = (float)values[FREQUENCY];
    r->presence_penalty = (float)values[PRESENCE];
    if (values[GPU] >= 0) {
        r->gpu_ffn_layers_set = 1;
        r->gpu_ffn_layers = (uint32_t)values[GPU];
    }
    job->taffy = gtk_drop_down_get_selected(GTK_DROP_DOWN(state->engine)) == 1;
    if (job->taffy) {
        r->taffy_threads = (uint32_t)values[THREADS];
        r->taffy_batch = (uint32_t)values[BATCH];
    }
    guint cache = gtk_drop_down_get_selected(GTK_DROP_DOWN(state->kv));
    if (cache && cache < G_N_ELEMENTS(caches)) r->kv_type = caches[cache];
    guint draft = gtk_drop_down_get_selected(GTK_DROP_DOWN(state->draft));
    if (draft && draft < G_N_ELEMENTS(state->drafts)) {
        r->draft_model = by_id(app, state->drafts[draft]);
        if (!r->draft_model || !g_strcmp0(r->draft_model->path, app->model_path)) {
            notice(app, "Select a different draft model in Inference.");
            return FALSE;
        }
        r->speculative_tokens = (size_t)values[SPECULATIVE];
    }
    r->prompt = job->prompt;
    r->max_output_bytes = FYODOR_STORE_CONTENT_LIMIT;
    job->stream.user = app;
    job->stream.cancelled = cancelled;
    job->stream.text = emit_text;
    r->stream = &job->stream;
    if (settings) {
        r->max_tokens = settings->max_tokens;
        r->temperature = settings->temperature;
        r->top_k = settings->top_k;
        r->top_p = settings->top_p;
        r->seed = settings->seed;
        r->presence_penalty = r->frequency_penalty = 0;
        return TRUE;
    }
    const char *seed = gtk_editable_get_text(GTK_EDITABLE(state->seed));
    if (*seed) {
        char *end = NULL;
        errno = 0;
        if (job->connection) job->connection->fixed_seed = TRUE;
        r->seed = g_ascii_strtoull(seed, &end, 10);
        if (!g_ascii_isdigit(*seed) || *end || errno == ERANGE) {
            notice(app, "Use a seed between 0 and 18446744073709551615 in Inference.");
            return FALSE;
        }
    } else r->seed = ((uint64_t)g_random_int() << 32) | g_random_int();
    size_t n = 0;
    for (size_t i = 0; i < G_N_ELEMENTS(state->stops); ++i) {
        const char *value = gtk_editable_get_text(GTK_EDITABLE(state->stops[i]));
        if (!*value) continue;
        if (strlen(value) > NYA_GENERATION_MAX_STOP_BYTES) {
            notice(app, "Each stop sequence in Inference must be at most 128 UTF-8 bytes.");
            return FALSE;
        }
        job->stream.stop[n] = job->stops[n] = g_strdup(value);
        ++n;
    }
    return TRUE;
}

gboolean context_request(Workspace *app, nya_generation_request *request, nya_generation_stream *stream, char **stops)
{
    Generation job = {0};
    if (app->loading || app->run) return FALSE;
    gboolean ok = snapshot(app, &job, NULL);
    if (ok && (job.taffy || job.request.draft_model)) {
        notice(app, "Select nya and turn off draft decoding to use Context.");
        ok = FALSE;
    }
    if (!ok) {
        for (size_t i = 0; i < G_N_ELEMENTS(job.stops); i++) g_free(job.stops[i]);
        return FALSE;
    }
    memcpy(stops, job.stops, sizeof(job.stops));
    *stream = job.stream;
    stream->text = NULL;
    *request = job.request;
    request->stream = stream;
    return TRUE;
}

/* Taffy manages its own CUDA placement. Its tokenizer and plan use the
 * host mappings for both models. Borrow those mappings for this call only,
 * leaving the registry's nya devices and resident allocations intact. */
static int generate_taffy(Inference *state, const nya_model *loaded, Generation *job)
{
    nya_generation_request request = job->request;
    nya_model target = *loaded, draft;
    nya_llm_context host = *(const nya_llm_context *)loaded->generation_context, draft_host;
    host.compute = NULL;
    target.generation_context = &host;
    if (request.draft_model && request.draft_model->generation_context) {
        draft = *request.draft_model;
        draft_host = *(const nya_llm_context *)draft.generation_context;
        draft_host.compute = NULL;
        draft.generation_context = &draft_host;
        request.draft_model = &draft;
    }
    return nya_companion_generate(&state->companion, &target, &request, &job->response,
                                  job->error, sizeof(job->error));
}

static void generate(GTask *task, gpointer source, gpointer data, GCancellable *cancel)
{
    (void)source;
    if (g_task_return_error_if_cancelled(task)) return;
    Generation *job = data;
    Workspace *app = job->app;
    Inference *state = app->inference_state;
    if (job->connection) {
        gboolean ok = remote_generate(job->connection, &job->request, cancel, &job->response,
                                      job->error, sizeof(job->error));
        g_task_return_boolean(task, ok);
        return;
    }
    const nya_model *loaded = generation_model(app, job->error, sizeof(job->error));
    if (!loaded) {
        g_task_return_boolean(task, FALSE);
        return;
    }
    if (g_cancellable_is_cancelled(cancel)) { g_task_return_boolean(task, FALSE); return; }
    if (job->gemma_prompt && !strcmp(loaded->architecture, "gemma4")) job->request.prompt = job->gemma_prompt;
    int result = job->taffy && loaded->generation_context ? generate_taffy(state, loaded, job) :
        nya_generation_run(by_id(app, loaded->id), &job->request, &job->response,
                           job->error, sizeof(job->error));
    g_task_return_boolean(task, result == 0);
}

static gboolean flush_output(gpointer data)
{
    Workspace *app = data;
    GtkTextView *view = GTK_TEXT_VIEW(app->generation_output);
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(view);
    GtkTextIter end;
    char *s = g_async_queue_try_pop(app->chunks);
    if (!s) return G_SOURCE_CONTINUE;
    GtkAdjustment *position = gtk_scrollable_get_vadjustment(GTK_SCROLLABLE(view));
    gboolean follow = position && gtk_adjustment_get_value(position) + gtk_adjustment_get_page_size(position)
        >= gtk_adjustment_get_upper(position) - 4;
    gtk_text_buffer_get_end_iter(buffer, &end);
    do {
        gtk_text_buffer_insert(buffer, &end, s, -1);
        g_free(s);
    } while ((s = g_async_queue_try_pop(app->chunks)));
    if (follow && gtk_widget_get_mapped(GTK_WIDGET(view)))
        gtk_text_view_scroll_to_iter(view, &end, 0, FALSE, 0, 0);
    return G_SOURCE_CONTINUE;
}

static void completed(GObject *source, GAsyncResult *result, gpointer data)
{
    (void)source;
    Workspace *app = data;
    Generation *job = g_task_get_task_data(G_TASK(result));
    gboolean ok = g_task_propagate_boolean(G_TASK(result), NULL);
    g_source_remove(app->flush_timer);
    flush_output(app);
    g_clear_pointer(&app->chunks, g_async_queue_unref);
    char *status;
    if (ok) {
        Inference *state = app->inference_state;
        nya_generation_response *o = &job->response;
        nya_generation_metrics m = o->metrics;
        app->metrics = m;
        app->stop_reason = nya_generation_stop_reason_name(o->stop_reason);
        app->generated_tokens = o->generated_tokens;
        app->prompt_tokens = o->prompt_tokens;
        char *streamed = contents(app->generation_output);
        if (o->text && strcmp(streamed, o->text)) set_contents(app->generation_output, o->text);
        g_free(streamed);
        if (job->connection) {
            remote_record(app, job->connection);
            status = o->generated_tokens ? g_strdup_printf("%zu tokens  ·  Endpoint", o->generated_tokens) :
                                          g_strdup("Endpoint response complete");
        } else {
            status = g_strdup_printf("%zu tokens  ·  %s  ·  %.0f ms  ·  %s", o->generated_tokens,
                m.engine ? m.engine : "native", m.prompt_ms + m.decode_ms,
                nya_generation_stop_reason_name(o->stop_reason));
            char *kv = g_format_size(m.host_kv_bytes + m.device_kv_bytes);
            char *stats = g_strdup_printf("%s\n%zu input tokens  ·  %" G_GUINT64_FORMAT " seed\n"
                "First token %.1f ms  ·  Decode %.1f tokens/s\n%s  ·  %s  ·  %s KV  ·  %s\n"
                "%zu of %zu draft tokens accepted%s%s", status, o->prompt_tokens, (guint64)o->seed, m.ttft_ms,
                m.decode_ms > 0 ? (double)m.decode_tokens * 1000 / m.decode_ms : 0,
                m.compute ? m.compute : "Local", m.execution ? m.execution : "default",
                m.kv_type ? m.kv_type : "default", kv, o->accepted_draft_tokens, o->draft_tokens,
                m.fallback_reason ? "\n" : "", m.fallback_reason ? m.fallback_reason : "");
            gtk_label_set_text(GTK_LABEL(state->stats), stats);
            dashboard_generation(app);
            g_free(kv);
            g_free(stats);
        }
    } else {
        status = g_strdup(cancelled(app) ? "Stopped" : *job->error ? job->error : "Generation failed.");
    }
    log_activity(app, status);
    g_clear_object(&app->run);
    g_clear_object(&app->generation_output);
    runtime_changed(app);
    if (job->done) job->done(app, ok, status);
    g_free(status);
}

static void free_job(gpointer data)
{
    Generation *job = data;
    nya_generation_response_free(&job->response);
    for (size_t i = 0; i < G_N_ELEMENTS(job->stops); i++) g_free(job->stops[i]);
    remote_free(job->connection);
    g_free(job->gemma_prompt);
    g_free(job->prompt);
    g_free(job);
}

void cancel_generation(Workspace *app)
{
    if (!app->run) return;
    g_cancellable_cancel(app->run);
    runtime_changed(app);
}

static gboolean submit(Workspace *app, Connection *connection, const char *prompt, const char *gemma_prompt,
                       const nya_generation_request *settings, GtkWidget *output, PromptDone done)
{
    if (app->run || app->loading) { remote_free(connection); notice(app, "Wait for the current request to finish."); return FALSE; }
    if (!connection && !app->model_path) { notice(app, "Choose a local GGUF in Models first."); return FALSE; }
    if (!prompt || !*prompt) { remote_free(connection); notice(app, "Enter a prompt first."); return FALSE; }
    Generation *job = g_new0(Generation, 1);
    job->app = app;
    job->prompt = g_strdup(prompt);
    job->gemma_prompt = g_strdup(gemma_prompt);
    job->done = done;
    job->connection = connection;
    if (!snapshot(app, job, settings)) { free_job(job); return FALSE; }
    app->chunks = g_async_queue_new_full(g_free);
    app->run = g_cancellable_new();
    app->generation_output = g_object_ref(output);
    app->generated_tokens = 0;
    set_contents(output, "");
    notice(app, "");
    runtime_changed(app);
    app->flush_timer = g_timeout_add(45, flush_output, app);
    GTask *task = g_task_new(NULL, app->run, completed, app);
    g_task_set_task_data(task, job, free_job);
    g_task_run_in_thread(task, generate);
    g_object_unref(task);
    return TRUE;
}

gboolean run_prompt(Workspace *app, const char *prompt, GtkWidget *output, PromptDone done)
{
    return submit(app, NULL, prompt, NULL, NULL, output, done);
}

gboolean run_conversation(Workspace *app, const ChatThread *thread, GtkWidget *output, PromptDone done)
{
    if (remote_name(app)) {
        char *messages = remote_messages(thread, NULL);
        gboolean started = remote_chat(app, messages, output, done);
        g_free(messages);
        return started;
    }
    /* With --model the first send can precede model inspection. Resolve the
     * template after loading without sharing mutable GTK state with the worker. */
    char *prompt = chat_prompt(thread, NULL);
    char *gemma = thread->format == CHAT_AUTO ? chat_prompt(thread, "gemma4") : NULL;
    gboolean started = submit(app, NULL, prompt, gemma, NULL, output, done);
    g_free(gemma);
    g_free(prompt);
    return started;
}

gboolean remote_invoke(Workspace *app, const char *messages, const char *tools, const char *model,
                       const nya_generation_request *settings, GtkWidget *output, PromptDone done)
{
    Connection *connection = remote_connection(app, messages, tools, model);
    return connection && submit(app, connection, messages, NULL, settings, output, done);
}

gboolean remote_chat(Workspace *app, const char *messages, GtkWidget *output, PromptDone done)
{
    return remote_invoke(app, messages, NULL, NULL, NULL, output, done);
}

gboolean run_configured(Workspace *app, const nya_generation_request *settings, GtkWidget *output, PromptDone done)
{
    return submit(app, NULL, settings->prompt, NULL, settings, output, done);
}

gboolean inference_test(Workspace *app)
{
    Inference *state = app->inference_state;
    gtk_editable_set_text(GTK_EDITABLE(state->seed), "18446744073709551615");
    gtk_editable_set_text(GTK_EDITABLE(state->stops[2]), "END");
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(app->tokens), 3);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(state->values[TEMP]), 0);
    Generation *job = g_new0(Generation, 1);
    gboolean ok = snapshot(app, job, NULL) && job->request.seed == UINT64_MAX &&
        job->request.max_tokens == 3 && job->request.temperature == 0 &&
        !g_strcmp0(job->stream.stop[0], "END");
    free_job(job);
    gtk_editable_set_text(GTK_EDITABLE(state->stops[2]), "");
    gtk_editable_set_text(GTK_EDITABLE(state->seed), "42");
    return ok;
}
