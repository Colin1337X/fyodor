#include "gui.h"
#include "resources.h"

#include "embedding.h"
#include "file.h"
#include "placement.h"
#include "sqlite3.h"
#include <glib/gstdio.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RECENT_LIMIT 10

/* Registry records move on unload. Rows and inspector state retain stable IDs
 * only. The worker has exclusive access while app->loading is set. */
typedef struct {
    GtkWidget *scroll, *content, *columns, *list, *recent, *recent_list, *count, *drop_area;
    GtkWidget *preview, *preview_info, *plan, *plan_controls, *capacity, *plan_provider, *load;
    GtkWidget *inspector, *description, *provider_row, *provider, *activate, *chat;
    GtkWidget *tokenizer, *input, *tokens, *save;
    GtkWidget *encoder_panel, *encoder_info, *sample, *vector, *copy;
    GtkWidget *message, *spinner;
    GtkFileChooserNative *dialog;
    char *path, *json, *values;
    uint64_t inspected;
    Page origin;
    nya_embedding *encoder;
} Models;

typedef enum {
    PREVIEW, LOAD, UNLOAD, CHANGE_PROVIDER, TOKENIZE, OPEN_ENCODER, CLOSE_ENCODER, EMBED
} Action;

typedef struct {
    Action action;
    nya_model_registry *registry;
    uint64_t id;
    char *path, *input, *provider;
    uint32_t capacity;
    char *summary, *result;
    char error[512];
    nya_embedding *encoder;
    gboolean gguf, is_encoder;
} Job;

static gboolean busy(Workspace *app)
{
    return app->run || app->loading;
}

static const nya_model *model_by_path(Workspace *app, const char *path)
{
    for (size_t i = 0; i < app->models.count; ++i) {
        const nya_model *m = &app->models.models[i];
        if (g_strcmp0(m->path, path) == 0) return m;
    }
    return NULL;
}

static nya_llm_context *runtime_context(const nya_model *m)
{
    if (m->generation_context) return m->generation_context;
    if (!strcmp(m->architecture, "gemma4uv") || !strcmp(m->architecture, "gemma4ua"))
        return m->execution_context;
    return NULL;
}

static const char *format_name(nya_model_format format)
{
    if (format == NYA_FORMAT_SAFETENSORS) return "SafeTensors";
    if (format == NYA_FORMAT_ONNX) return "ONNX";
    return "GGUF";
}

static char *human_size(uint64_t size)
{
    return g_format_size_full(size, G_FORMAT_SIZE_IEC_UNITS);
}

/* Parse the engine's plan with the JSON functions already used by the store.
 * In particular, absent free-memory readings must not be displayed as zero. */
static char *memory_plan(const char *json)
{
    static const char sql[] =
        "SELECT json_extract(?1,'$.compute'), json_extract(?1,'$.quantization'),"
        "json_extract(?1,'$.context_length'), json_extract(?1,'$.context_limit'),"
        "json_extract(?1,'$.ram.required'), json_extract(?1,'$.ram.free'),"
        "json_extract(?1,'$.vram.required'), json_extract(?1,'$.vram.free'),"
        "json_extract(?1,'$.weights_bytes'), json_extract(?1,'$.kv_bytes'),"
        "json_extract(?1,'$.scratch_bytes'), json_extract(?1,'$.reason'),"
        "json_extract(?1,'$.supported')";
    sqlite3 *db = NULL;
    sqlite3_stmt *s = NULL;
    GString *out = g_string_new(NULL);
    if (sqlite3_open(":memory:", &db) == SQLITE_OK &&
        sqlite3_prepare_v2(db, sql, -1, &s, NULL) == SQLITE_OK &&
        sqlite3_bind_text(s, 1, json, -1, SQLITE_STATIC) == SQLITE_OK &&
        sqlite3_step(s) == SQLITE_ROW) {
        if (sqlite3_column_int(s, 12)) {
            g_string_append_printf(out, "%s  ·  %s  ·  %s of %s context tokens\n",
                sqlite3_column_text(s, 0), sqlite3_column_text(s, 1),
                sqlite3_column_text(s, 2), sqlite3_column_text(s, 3));
            for (int i = 4; i <= 6; i += 2) {
                uint64_t n = (uint64_t)sqlite3_column_int64(s, i);
                if (!n) continue;
                char *required = human_size(n);
                g_string_append_printf(out, "%s   %s required", i == 4 ? "RAM" : "VRAM", required);
                g_free(required);
                if (sqlite3_column_type(s, i + 1) != SQLITE_NULL) {
                    char *available = human_size((uint64_t)sqlite3_column_int64(s, i + 1));
                    g_string_append_printf(out, "  ·  %s free", available);
                    g_free(available);
                }
                g_string_append_c(out, '\n');
            }
            char *weights = human_size((uint64_t)sqlite3_column_int64(s, 8));
            char *kv = human_size((uint64_t)sqlite3_column_int64(s, 9));
            char *scratch = human_size((uint64_t)sqlite3_column_int64(s, 10));
            g_string_append_printf(out, "Weights %s  ·  KV %s  ·  Scratch %s\n", weights, kv, scratch);
            g_free(weights);
            g_free(kv);
            g_free(scratch);
        }
        g_string_append(out, (const char *)sqlite3_column_text(s, 11));
    } else g_string_append(out, "Memory estimate unavailable.");
    sqlite3_finalize(s);
    sqlite3_close(db);
    return g_string_free(out, FALSE);
}

static void preview_file(Job *job)
{
    uint64_t bytes;
    nya_format_info info;
    FILE *f = nya_file_open_read(job->path);
    int status = f ? nya_file_regular_size(f, &bytes) : -1;
    if (f) fclose(f);
    nya_format_result rc = status ? NYA_FORMAT_IO_ERROR : nya_format_inspect(job->path, bytes, &info);
    if (rc != NYA_FORMAT_OK) {
        const char *reason = rc == NYA_FORMAT_IO_ERROR ? "Cannot read this local file." :
            rc == NYA_FORMAT_RESOURCE_LIMIT ? "The file exceeds inspection limits." :
            rc == NYA_FORMAT_INVALID ? "The model container is incomplete or invalid." :
            "Choose a supported GGUF, SafeTensors or ONNX file.";
        g_strlcpy(job->error, reason, sizeof(job->error));
        return;
    }
    char *size = human_size(bytes);
    job->summary = g_strdup_printf("%s v%" PRIu64 "  ·  %s%s%s\n%" PRIu64 " tensors  ·  %" PRIu64 " metadata entries\n%s",
        format_name(info.format), info.format_version, size,
        *info.architecture ? "  ·  " : "", info.architecture, info.tensor_count, info.metadata_count, job->path);
    g_free(size);
    job->gguf = info.format == NYA_FORMAT_GGUF;
    job->is_encoder = job->gguf && strcmp(info.architecture, "nomic-bert-moe") == 0;
    if (job->is_encoder) job->result = g_strdup("CPU embedding encoder. Loading replaces the current encoder and leaves chat models in memory.");
    else if (job->gguf) {
        char json[8192], reason[512] = "";
        if (!nya_plan_json(job->path, job->capacity, job->provider, json, sizeof(json), reason, sizeof(reason)))
            job->result = memory_plan(json);
        else job->result = g_strdup_printf("Memory estimate unavailable. %s", reason);
    } else job->result = g_strdup("Load to inspect this file and check tensor execution support.");
}

static gboolean set_provider(const nya_model *m, const char *provider, char *error, size_t capacity)
{
    nya_llm_context *ctx = runtime_context(m);
    if (!ctx) {
        g_strlcpy(error, "This model has no selectable provider.", capacity);
        return FALSE;
    }
    if (ctx->compute && nya_compute_capabilities(ctx->compute) &&
        !strcmp(nya_compute_name(ctx->compute), provider)) return TRUE;
    nya_compute_open_status status;
    nya_compute_context *next = nya_compute_create_for_status(provider, &status);
    if (!next) {
        const char *reason = status == NYA_COMPUTE_OPEN_NOT_COMPILED ? "Provider unavailable in this build." :
            status == NYA_COMPUTE_OPEN_NO_MEMORY ? "Insufficient memory for this provider." :
            "Initialization failed. Check the driver and runtime libraries.";
        snprintf(error, capacity, "%s Could not select %s.", reason, provider);
        return FALSE;
    }
    nya_compute_context *previous = ctx->compute;
    ctx->compute = next;
    nya_compute_free(previous);
    return TRUE;
}


/* All callers own the registry while this runs. A failed explicit provider
 * selection must not leave a newly registered CPU model behind. */
static const nya_model *open_model(nya_model_registry *registry, const char *path,
                                   const char *provider, char *error, size_t capacity)
{
    const nya_model *m = NULL;
    size_t before = registry->count;
    nya_model_result rc = nya_model_load(registry, path, &m);
    if (rc != NYA_MODEL_OK) {
        const char *reason = rc == NYA_MODEL_LIMIT_REACHED ? "Unload a model to make room." :
            rc == NYA_MODEL_NOT_FOUND ? "Could not open the model file." :
            rc == NYA_MODEL_RESOURCE_LIMIT ? "The model exceeds resource limits." :
            "Cannot load this model. Check the file and format.";
        g_strlcpy(error, reason, capacity);
        return NULL;
    }
    if (provider && registry->count > before && runtime_context(m) &&
        !set_provider(m, provider, error, capacity)) {
        nya_model_unload(registry, m->id);
        return NULL;
    }
    return m;
}

const nya_model *generation_model(Workspace *app, char *error, size_t capacity)
{
    const nya_model *m = open_model(&app->models, app->model_path, app->device, error, capacity);
    if (!m || m->generation_supported) return m;
    g_strlcpy(error, *m->generation_error ? m->generation_error :
              "Select a supported GGUF text model in Models.", capacity);
    return NULL;
}

const char *active_provider(Workspace *app)
{
    if (busy(app)) return NULL;
    const nya_model *m = model_by_path(app, app->model_path);
    nya_llm_context *ctx = m ? runtime_context(m) : NULL;
    return ctx ? nya_compute_name(ctx->compute) : NULL;
}

static char *token_json(const nya_model *m, const char *text, const char *ids, size_t count)
{
    static const char sql[] =
        "SELECT json_object('schema',1,'kind','model-tokenization','model',"
        "json_object('id',?1,'path',?2,'file_size',?3,'format',?4),"
        "'text',?5,'tokens',json(?6),'count',?7)";
    sqlite3 *db = NULL;
    sqlite3_stmt *s = NULL;
    char *result = NULL;
    if (sqlite3_open(":memory:", &db) == SQLITE_OK && sqlite3_prepare_v2(db, sql, -1, &s, NULL) == SQLITE_OK) {
        sqlite3_bind_int64(s, 1, (sqlite3_int64)m->id);
        sqlite3_bind_text(s, 2, m->path, -1, SQLITE_STATIC);
        sqlite3_bind_int64(s, 3, (sqlite3_int64)m->file_size);
        sqlite3_bind_text(s, 4, nya_model_format_name(m->format), -1, SQLITE_STATIC);
        sqlite3_bind_text(s, 5, text, -1, SQLITE_STATIC);
        sqlite3_bind_text(s, 6, ids, -1, SQLITE_STATIC);
        sqlite3_bind_int64(s, 7, (sqlite3_int64)count);
        if (sqlite3_step(s) == SQLITE_ROW) result = g_strdup((const char *)sqlite3_column_text(s, 0));
    }
    sqlite3_finalize(s);
    sqlite3_close(db);
    return result;
}

static void tokenize(Job *job, const nya_model *m)
{
    uint32_t *ids = NULL;
    size_t count = 0;
    if (!m->generation_context || nya_llm_tokenize(m->generation_context, job->input,
            &ids, &count, job->error, sizeof(job->error))) {
        if (!*job->error) g_strlcpy(job->error, "No tokenizer available.", sizeof(job->error));
        free(ids);
        return;
    }
    GString *list = g_string_new("[");
    for (size_t i = 0; i < count && i < 256; i++) {
        g_string_append_printf(list, "%s%u", i ? ", " : "", ids[i]);
    }
    job->summary = g_strdup_printf("%zu tokens%s\n%s%s]", count,
        count > 256 ? "  ·  First 256 IDs shown" : "", list->str, count > 256 ? ", …" : "");
    for (size_t i = 256; i < count; i++) g_string_append_printf(list, ",%u", ids[i]);
    g_string_append_c(list, ']');
    job->result = token_json(m, job->input, list->str, count);
    g_string_free(list, TRUE);
    free(ids);
    if (!job->result) g_strlcpy(job->error, "Could not prepare the token export.", sizeof(job->error));
}

static void embed(Job *job)
{
    uint32_t n = nya_embedding_dimension(job->encoder);
    float *v = g_new(float, n);
    size_t tokens = 0;
    if (nya_embedding_infer(job->encoder, job->input, v, n, &tokens, job->error, sizeof(job->error))) {
        GString *values = g_string_new("[");
        for (uint32_t i = 0; i < n; ++i) {
            char number[G_ASCII_DTOSTR_BUF_SIZE];
            g_ascii_formatd(number, sizeof(number), "%.9g", v[i]);
            g_string_append_printf(values, "%s%s", i ? ", " : "", number);
            if (!job->summary && (i == 7 || i + 1 == n))
                job->summary = g_strdup_printf("%zu tokens  ·  %u dimensions\n%s%s]",
                    tokens, n, values->str, i + 1 < n ? ", …" : "");
        }
        g_string_append_c(values, ']');
        job->result = g_string_free(values, FALSE);
    }
    g_free(v);
}

static void execute(Job *job)
{
    const nya_model *m = nya_model_find(job->registry, job->id);
    if (job->id && !m) {
        g_strlcpy(job->error, "The selected model was unloaded.", sizeof(job->error));
        return;
    }
    switch (job->action) {
    case PREVIEW:
        preview_file(job);
        break;
    case LOAD: {
        m = open_model(job->registry, job->path, job->provider, job->error, sizeof(job->error));
        if (m) job->id = m->id;
        break;
    }
    case UNLOAD:
        if (nya_model_unload(job->registry, job->id) != NYA_MODEL_OK)
            g_strlcpy(job->error, "Could not unload this model.", sizeof(job->error));
        break;
    case CHANGE_PROVIDER:
        set_provider(m, job->provider, job->error, sizeof(job->error));
        break;
    case TOKENIZE:
        tokenize(job, m);
        break;
    case OPEN_ENCODER: {
        nya_embedding *next = NULL;
        if (nya_embedding_load(job->path, &next, job->error, sizeof(job->error))) {
            nya_embedding_free(job->encoder);
            job->encoder = next;
        }
        break;
    }
    case CLOSE_ENCODER:
        nya_embedding_free(job->encoder);
        job->encoder = NULL;
        break;
    case EMBED:
        embed(job);
        break;
    }
}

static void show_text(GtkWidget *widget, const char *text)
{
    char *valid = g_utf8_make_valid(text ? text : "", -1);
    gtk_label_set_text(GTK_LABEL(widget), valid);
    gtk_widget_set_visible(widget, *valid != '\0');
    g_free(valid);
}

static void invalidate(GtkTextBuffer *buffer, Models *ui)
{
    if (!buffer || buffer == gtk_text_view_get_buffer(GTK_TEXT_VIEW(ui->input))) {
        g_clear_pointer(&ui->json, g_free);
        gtk_widget_set_sensitive(ui->save, FALSE);
        show_text(ui->tokens, "");
    }
    if (!buffer || buffer == gtk_text_view_get_buffer(GTK_TEXT_VIEW(ui->sample))) {
        g_clear_pointer(&ui->values, g_free);
        gtk_widget_set_sensitive(ui->copy, FALSE);
        show_text(ui->vector, "");
    }
}

static void remember(Workspace *app, const char *path)
{
    const char *paths[RECENT_LIMIT] = {path};
    gsize n = 1;
    char **old = g_key_file_get_string_list(app->prefs, "Models", "Recent", NULL, NULL);
    for (gsize i = 0; old && old[i] && n < RECENT_LIMIT; ++i)
        if (strcmp(path, old[i])) paths[n++] = old[i];
    g_key_file_set_string_list(app->prefs, "Models", "Recent", paths, n);
    g_strfreev(old);
}

static void select_model(Workspace *app, const nya_model *m)
{
    char *next = m ? g_strdup(m->path) : NULL;
    g_free(app->model_path);
    app->model_path = next;
    if (next) remember(app, next);
}

static void inspect(Models *ui, uint64_t id)
{
    if (ui->inspected == id) return;
    ui->inspected = id;
    invalidate(gtk_text_view_get_buffer(GTK_TEXT_VIEW(ui->input)), ui);
}

static void hide_preview(Models *ui)
{
    g_clear_pointer(&ui->path, g_free);
    gtk_widget_set_visible(ui->preview, FALSE);
}

static void worker(GTask *task, gpointer source, gpointer data, GCancellable *cancel)
{
    (void)source;
    (void)cancel;
    execute(data);
    g_task_return_boolean(task, TRUE);
}

static void release_job(gpointer data)
{
    Job *job = data;
    g_free(job->path);
    g_free(job->input);
    g_free(job->provider);
    g_free(job->summary);
    g_free(job->result);
    g_free(job);
}

static void finished(GObject *source, GAsyncResult *result, gpointer data)
{
    (void)source;
    Workspace *app = data;
    Models *ui = app->models_state;
    Job *job = g_task_get_task_data(G_TASK(result));
    gboolean return_to_origin = FALSE;
    const char *status = "";
    app->loading = FALSE;
    if (*job->error) status = job->error;
    else switch (job->action) {
    case PREVIEW:
        hide_preview(ui);
        ui->path = g_strdup(job->path);
        show_text(ui->preview_info, job->summary);
        show_text(ui->plan, job->result);
        gtk_widget_set_visible(ui->plan_controls, job->gguf && !job->is_encoder);
        gtk_button_set_label(GTK_BUTTON(ui->load), job->is_encoder ? "Load encoder" : "Load model");
        g_object_set_data(G_OBJECT(ui->load), "encoder", GINT_TO_POINTER(job->is_encoder));
        gtk_widget_set_visible(ui->preview, TRUE);
        break;
    case LOAD: {
        const nya_model *m = nya_model_find(&app->models, job->id);
        inspect(ui, m->id);
        if (m->generation_supported) {
            select_model(app, m);
            return_to_origin = TRUE;
            status = "Model loaded and selected for generation.";
        } else {
            remember(app, m->path);
            status = "Model loaded. See the inspector for available operations.";
        }
        hide_preview(ui);
        break;
    }
    case UNLOAD:
        if (g_strcmp0(app->model_path, job->path) == 0) {
            const nya_model *next = NULL;
            for (size_t i = 0; i < app->models.count; i++)
                if (app->models.models[i].generation_supported) {
                    next = &app->models.models[i];
                    break;
                }
            select_model(app, next);
        }
        inspect(ui, 0);
        status = "Model unloaded.";
        break;
    case CHANGE_PROVIDER:
        status = "Compute provider updated.";
        break;
    case TOKENIZE:
        g_free(ui->json);
        ui->json = g_steal_pointer(&job->result);
        show_text(ui->tokens, job->summary);
        gtk_widget_set_sensitive(ui->save, TRUE);
        break;
    case OPEN_ENCODER:
    case CLOSE_ENCODER:
        ui->encoder = job->encoder;
        if (ui->encoder) {
            remember(app, job->path);
            hide_preview(ui);
        }
        invalidate(gtk_text_view_get_buffer(GTK_TEXT_VIEW(ui->sample)), ui);
        status = ui->encoder ? "Embedding encoder loaded." : "Embedding encoder unloaded.";
        break;
    case EMBED:
        g_free(ui->values);
        ui->values = g_steal_pointer(&job->result);
        show_text(ui->vector, job->summary);
        gtk_widget_set_sensitive(ui->copy, TRUE);
        break;
    }
    show_text(ui->message, status);
    if (*status) log_activity(app, gtk_label_get_text(GTK_LABEL(ui->message)));
    runtime_changed(app);
    if (!app->closing && return_to_origin && app->active == PAGE_MODELS &&
        (ui->origin == PAGE_CHAT || ui->origin == PAGE_PLAYGROUND || ui->origin == PAGE_INFERENCE))
        go_to(app, ui->origin);
}

static char *provider_name(GtkWidget *dropdown)
{
    GtkStringObject *item = gtk_drop_down_get_selected_item(GTK_DROP_DOWN(dropdown));
    return g_ascii_strdown(gtk_string_object_get_string(item), -1);
}

static void start(Workspace *app, Action action, const char *path)
{
    static const char *const messages[] = {
        "Inspecting file…", "Loading model…", "Unloading model…", "Initializing provider…",
        "Tokenizing text…", "Loading encoder…", "Unloading encoder…", "Computing vector…"
    };
    if (busy(app)) return;
    Models *ui = app->models_state;
    Job *job = g_new0(Job, 1);
    job->action = action;
    job->registry = &app->models;
    job->path = g_strdup(path);
    job->encoder = ui->encoder;
    if (action == PREVIEW || action == LOAD) {
        job->provider = provider_name(ui->plan_provider);
        job->capacity = (uint32_t)gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(ui->capacity));
    }
    if (action == CHANGE_PROVIDER) job->provider = provider_name(ui->provider);
    if (action == TOKENIZE || action == EMBED) {
        job->input = contents(action == TOKENIZE ? ui->input : ui->sample);
        if (!*job->input || strlen(job->input) > 65536) {
            show_text(ui->message, "Enter between 1 and 65,536 bytes of text.");
            release_job(job);
            return;
        }
    }
    if (action == TOKENIZE || action == CHANGE_PROVIDER || action == UNLOAD) {
        const nya_model *m = nya_model_find(&app->models, ui->inspected);
        if (!m) {
            release_job(job);
            return;
        }
        job->id = m->id;
        if (action == UNLOAD) job->path = g_strdup(m->path);
    }
    app->loading = TRUE;
    show_text(ui->message, messages[action]);
    runtime_changed(app);
    GTask *task = g_task_new(NULL, NULL, finished, app);
    g_task_set_task_data(task, job, release_job);
    g_task_run_in_thread(task, worker);
    g_object_unref(task);
}

static void preview(Workspace *app, const char *path)
{
    if (busy(app)) return;
    Models *ui = app->models_state;
    ui->origin = app->active;
    go_to(app, PAGE_MODELS);
    gtk_adjustment_set_value(gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(ui->scroll)), 0);
    hide_preview(ui);
    if (!path || !g_utf8_validate(path, -1, NULL) || strlen(path) >= NYA_MODEL_PATH_LIMIT) {
        show_text(ui->message, "Choose a local model with a UTF-8 path shorter than 1,024 bytes.");
        return;
    }
    const nya_model *m = model_by_path(app, path);
    if (m) {
        inspect(ui, m->id);
        if (m->generation_supported) select_model(app, m);
        show_text(ui->message, m->generation_supported ? "Selected the loaded model." : "This model is already loaded.");
        runtime_changed(app);
        return;
    }
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(ui->capacity), 0);
    GtkDropDown *menu = GTK_DROP_DOWN(ui->plan_provider);
    GtkStringList *options = GTK_STRING_LIST(gtk_drop_down_get_model(menu));
    const char *initial = app->device ? app->device : g_getenv("NYA_COMPUTE");
    gtk_drop_down_set_selected(menu, 0);
    for (guint i = 0; initial && i < g_list_model_get_n_items(G_LIST_MODEL(options)); ++i)
        if (!g_ascii_strcasecmp(gtk_string_list_get_string(options, i), initial))
            gtk_drop_down_set_selected(menu, i);
    start(app, PREVIEW, path);
}

static void chosen(GtkNativeDialog *dialog, int response, Workspace *app)
{
    Models *ui = app->models_state;
    if (response == GTK_RESPONSE_ACCEPT && !busy(app)) {
        GtkFileChooser *chooser = GTK_FILE_CHOOSER(dialog);
        GFile *file = gtk_file_chooser_get_file(chooser);
        if (gtk_file_chooser_get_action(chooser) == GTK_FILE_CHOOSER_ACTION_SAVE) {
            GError *error = NULL;
            if (file && ui->json && g_file_replace_contents(file, ui->json, strlen(ui->json), NULL,
                    FALSE, G_FILE_CREATE_PRIVATE, NULL, NULL, &error))
                show_text(ui->message, "Saved the full token list and source text.");
            else show_text(ui->message, error ? error->message : "Token export unavailable.");
            g_clear_error(&error);
        } else {
            char *path = file ? g_file_get_path(file) : NULL;
            preview(app, path);
            g_free(path);
        }
        g_clear_object(&file);
    }
    g_clear_object(&ui->dialog);
}

static void file_dialog(Workspace *app, gboolean save)
{
    Models *ui = app->models_state;
    if (!ui || ui->dialog || busy(app)) return;
    ui->dialog = gtk_file_chooser_native_new(save ? "Save tokens and source text" : "Open a local model",
        app->window, save ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN,
        save ? "Save" : "Preview", "Cancel");
    GtkFileChooser *chooser = GTK_FILE_CHOOSER(ui->dialog);
    if (save) gtk_file_chooser_set_current_name(chooser, "fyodor-tokenization.json");
    else {
        GtkFileFilter *filter = gtk_file_filter_new();
        gtk_file_filter_set_name(filter, "GGUF, ONNX and SafeTensors");
        gtk_file_filter_add_suffix(filter, "gguf");
        gtk_file_filter_add_suffix(filter, "onnx");
        gtk_file_filter_add_suffix(filter, "safetensors");
        if (g_object_is_floating(filter)) g_object_ref_sink(filter);
        gtk_file_chooser_add_filter(chooser, filter);
        g_object_unref(filter);
    }
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(ui->dialog), TRUE);
    g_signal_connect(ui->dialog, "response", G_CALLBACK(chosen), app);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(ui->dialog));
}

void choose_model(Workspace *app)
{
    file_dialog(app, FALSE);
}

static gboolean drop_file(GtkDropTarget *target, const GValue *value, double x, double y, Workspace *app)
{
    (void)target;
    (void)x;
    (void)y;
    if (busy(app)) return FALSE;
    char *path = g_file_get_path(g_value_get_object(value));
    preview(app, path);
    g_free(path);
    return TRUE;
}

static void clicked(GtkWidget *source, Workspace *app)
{
    if (busy(app)) return;
    Models *ui = app->models_state;
    if (source == ui->save) file_dialog(app, TRUE);
    else if (source == ui->copy && ui->values) {
        gdk_clipboard_set_text(gtk_widget_get_clipboard(source), ui->values);
        show_text(ui->message, "Vector copied.");
    } else if (source == ui->load && ui->path)
        start(app, g_object_get_data(G_OBJECT(source), "encoder") ? OPEN_ENCODER : LOAD, ui->path);
    else if (source == ui->chat) go_to(app, PAGE_CHAT);
    else if (source == ui->activate) {
        const nya_model *m = nya_model_find(&app->models, ui->inspected);
        if (!m || !m->generation_supported) return;
        select_model(app, m);
        show_text(ui->message, "Selected for generation.");
        runtime_changed(app);
    } else choose_model(app);
}

static void cancel_preview(GtkWidget *source, Workspace *app)
{
    (void)source;
    Models *ui = app->models_state;
    hide_preview(ui);
    show_text(ui->message, "");
    if (ui->origin != PAGE_MODELS) go_to(app, ui->origin);
}

static void run_action(GtkWidget *source, Workspace *app)
{
    Models *ui = app->models_state;
    Action action = (Action)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "action"));
    start(app, action, action == PREVIEW ? ui->path : NULL);
}

static GtkWidget *operation(Workspace *app, const char *name, Action action)
{
    GtkWidget *widget = button(name, NULL, G_CALLBACK(run_action), app);
    g_object_set_data(G_OBJECT(widget), "action", GINT_TO_POINTER(action));
    return widget;
}

static void forget(GtkWidget *source, Workspace *app)
{
    (void)source;
    if (busy(app)) return;
    g_key_file_remove_key(app->prefs, "Models", "Recent", NULL);
    models_sync(app);
}

static GtkWidget *wrapped(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(widget), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(widget), PANGO_WRAP_WORD_CHAR);
    gtk_widget_set_hexpand(widget, TRUE);
    return widget;
}

static GtkWidget *line(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_label_set_ellipsize(GTK_LABEL(widget), PANGO_ELLIPSIZE_MIDDLE);
    gtk_label_set_single_line_mode(GTK_LABEL(widget), TRUE);
    gtk_widget_set_hexpand(widget, TRUE);
    return widget;
}

static void clear(GtkWidget *list)
{
    GtkWidget *child;
    while ((child = gtk_widget_get_first_child(list))) gtk_box_remove(GTK_BOX(list), child);
}

static const char *capability(const nya_model *m)
{
    if (m->generation_supported) return "Text generation";
    if (m->draft_supported) return "Draft assistant";
    if (m->inference_supported) return "Tensor inference";
    return "Inspection only";
}

static void open_row(GtkWidget *source, Workspace *app)
{
    if (busy(app)) return;
    Models *ui = app->models_state;
    char *path = g_strdup(g_object_get_data(G_OBJECT(source), "path"));
    const nya_model *m = model_by_path(app, path);
    if (!m) preview(app, path);
    else {
        inspect(ui, m->id);
        show_text(ui->message, "");
        models_sync(app);
        /* Bring the inspector into view when the list stacks vertically. */
        gtk_widget_grab_focus(ui->inspector);
    }
    g_free(path);
}

static GtkWidget *model_row(Workspace *app, const char *path, const nya_model *m)
{
    Models *ui = app->models_state;
    GtkWidget *row = button("", m && m->id == ui->inspected ? NULL : "flat", G_CALLBACK(open_row), app);
    GtkWidget *title = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    GtkWidget *head = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    char *name = g_path_get_basename(path);
    append(head, line(name, "name"));
    append(head, label(!m ? "Preview" : g_strcmp0(path, app->model_path) == 0 ? "Active" : "Inspect", "type"));
    append(title, head);
    if (m) {
        char *size = human_size(m->file_size);
        char *detail = g_strdup_printf("%s  ·  %s  ·  %s", format_name(m->format), size, capability(m));
        append(title, wrapped(detail, "muted"));
        g_free(size);
        g_free(detail);
    } else append(title, line(path, "muted"));
    gtk_button_set_child(GTK_BUTTON(row), title);
    gtk_widget_set_tooltip_text(row, path);
    g_object_set_data_full(G_OBJECT(row), "path", g_strdup(path), g_free);
    g_free(name);
    return row;
}

static void sync_recent(Workspace *app, Models *ui)
{
    clear(ui->recent_list);
    char **paths = g_key_file_get_string_list(app->prefs, "Models", "Recent", NULL, NULL);
    for (gsize i = 0; paths && paths[i] && i < RECENT_LIMIT; ++i) {
        if (!*paths[i] || model_by_path(app, paths[i]) ||
            g_strcmp0(paths[i], nya_embedding_path(ui->encoder)) == 0) continue;
        append(ui->recent_list, model_row(app, paths[i], NULL));
    }
    if (paths && *paths && !gtk_widget_get_first_child(ui->recent_list))
        append(ui->recent_list, wrapped("All recent files are already loaded.", "muted"));
    gtk_widget_set_visible(ui->recent, paths && *paths);
    g_strfreev(paths);
}

static void sync_inspector(Workspace *app, Models *ui, const nya_model *m)
{
    gtk_widget_set_visible(ui->inspector, m != NULL);
    if (!m) return;
    gboolean active = g_strcmp0(m->path, app->model_path) == 0;
    gtk_widget_set_visible(ui->chat, active && m->generation_supported);
    gtk_widget_set_visible(ui->activate, !active && m->generation_supported);
    gtk_widget_set_visible(ui->tokenizer, m->generation_context != NULL);
    nya_llm_context *ctx = runtime_context(m);
    gtk_widget_set_visible(ui->provider_row, ctx != NULL);
    GString *info = g_string_new(NULL);
    g_string_append_printf(info, "%s  ·  ID %" PRIu64 "\n%s\n\n%s v%" PRIu64 "  ·  %" PRIu64 " bytes",
        capability(m), m->id, m->path, format_name(m->format), m->format_version, m->file_size);
    if (*m->architecture) g_string_append_printf(info, "  ·  %s", m->architecture);
    if (*m->producer) g_string_append_printf(info, "\nProducer   %s", m->producer);
    g_string_append_printf(info, "\n%" PRIu64 " tensors  ·  %" PRIu64 " metadata entries  ·  offset %" PRIu64,
        m->tensor_count, m->metadata_count, m->data_offset);
    if (ctx) {
        const char *compute = nya_compute_name(ctx->compute);
        g_string_append_printf(info, "\n\n%u context  ·  %zu vocabulary  ·  %u embedding\n"
            "%u layers  ·  %u attention heads  ·  %u KV heads", ctx->context_length,
            (size_t)ctx->tokenizer.vocabulary_size, ctx->embedding_length, ctx->block_count,
            ctx->head_count, ctx->key_value_head_count);
        if (ctx->expert_count) g_string_append_printf(info, "\n%u experts", ctx->expert_count);
        if (ctx->sliding_window) g_string_append_printf(info, "\n%u sliding window", ctx->sliding_window);
        g_string_append_printf(info, "\nCompute   %s", compute);
        GtkStringList *providers = GTK_STRING_LIST(gtk_drop_down_get_model(GTK_DROP_DOWN(ui->provider)));
        for (guint i = 0; i < g_list_model_get_n_items(G_LIST_MODEL(providers)); ++i)
            if (!g_ascii_strcasecmp(gtk_string_list_get_string(providers, i), compute))
                gtk_drop_down_set_selected(GTK_DROP_DOWN(ui->provider), i);
    }
    if (!ctx && *m->generation_error) g_string_append_printf(info, "\n\n%s", m->generation_error);
    if (!m->inference_supported && *m->execution_error && m->format == NYA_FORMAT_ONNX)
        g_string_append_printf(info, "\n%s", m->execution_error);
    show_text(ui->description, info->str);
    g_string_free(info, TRUE);
}

void models_sync(Workspace *app)
{
    Models *ui = app->models_state;
    if (!ui) return;
    gtk_widget_set_sensitive(ui->content, !busy(app));
    gtk_widget_set_visible(ui->spinner, app->loading);
    gtk_spinner_set_spinning(GTK_SPINNER(ui->spinner), app->loading);
    if (busy(app)) return;
    const nya_model *selected = nya_model_find(&app->models, ui->inspected);
    if (!selected) {
        selected = model_by_path(app, app->model_path);
        if (!selected && app->models.count) selected = &app->models.models[0];
        inspect(ui, selected ? selected->id : 0);
    }
    char *count = g_strdup_printf("%zu / %u", app->models.count, (unsigned)NYA_MODEL_LIMIT);
    show_text(ui->count, count);
    g_free(count);
    clear(ui->list);
    for (size_t i = 0; i < app->models.count; ++i) {
        const nya_model *m = &app->models.models[i];
        append(ui->list, model_row(app, m->path, m));
    }
    gboolean empty = !app->models.count && !app->model_path;
    gtk_widget_set_visible(ui->drop_area, empty);
    gtk_widget_set_visible(ui->list, !empty);
    if (!app->models.count && app->model_path) {
        append(ui->list, wrapped("This model will load on first use.", "muted"));
        append(ui->list, model_row(app, app->model_path, NULL));
    }
    sync_recent(app, ui);
    sync_inspector(app, ui, selected);
    gtk_widget_set_visible(ui->encoder_panel, ui->encoder != NULL);
    if (ui->encoder) {
        char *description = g_strdup_printf("%u dimensions  ·  %u context tokens  ·  CPU\n%s",
            nya_embedding_dimension(ui->encoder), nya_embedding_context_length(ui->encoder),
            nya_embedding_path(ui->encoder));
        show_text(ui->encoder_info, description);
        g_free(description);
    }
}

static const char *const device_names[] = {"cpu", "cuda", "vulkan", "rocm", "mlx"};
static const char *const device_titles[] = {"CPU", "CUDA", "Vulkan", "ROCm", "MLX"};

const char *model_provider_at(GtkWidget *menu, guint index)
{
    GtkStringList *list = GTK_STRING_LIST(gtk_drop_down_get_model(GTK_DROP_DOWN(menu)));
    const char *title = gtk_string_list_get_string(list, index);
    for (gsize i = 0; i < G_N_ELEMENTS(device_names); ++i)
        if (!g_strcmp0(title, device_titles[i])) return device_names[i];
    return NULL;
}

GtkWidget *model_providers(gboolean automatic)
{
    const char *items[G_N_ELEMENTS(device_names) + 2] = {NULL};
    guint n = 0;
    if (automatic) items[n++] = "Automatic";
    for (gsize i = 0; i < G_N_ELEMENTS(device_names); ++i)
        if (nya_compute_backend_compiled(device_names[i])) items[n++] = device_titles[i];
    GtkWidget *menu = gtk_drop_down_new_from_strings(items);
    gtk_widget_set_tooltip_text(menu, "Compute providers included in this build");
    return menu;
}

static GtkWidget *sample_input(void)
{
    GtkWidget *input = text_view(NULL);
    GtkWidget *panel = scroll(input);
    gtk_widget_add_css_class(panel, "prompt");
    gtk_widget_set_size_request(panel, -1, 100);
    gtk_widget_set_vexpand(panel, FALSE);
    return panel;
}

static GtkWidget *build_preview(Workspace *app, Models *ui)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    gtk_widget_add_css_class(panel, "model-preview");
    GtkWidget *head = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(head, wrapped("FILE PREVIEW", "eyebrow"));
    append(head, button("Cancel", "flat", G_CALLBACK(cancel_preview), app));
    append(panel, head);
    append(panel, ui->preview_info = wrapped("", "name"));
    append(panel, ui->plan = wrapped("", "muted"));
    ui->plan_controls = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
    append(ui->plan_controls, wrapped("Choose a device for loading. Context length only affects the estimate. Use 0 for automatic sizing.", "muted"));
    GtkWidget *controls = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    GtkWidget *context = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    GtkWidget *device = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    ui->capacity = gtk_spin_button_new_with_range(0, 16777216, 1);
    gtk_editable_set_width_chars(GTK_EDITABLE(ui->capacity), 8);
    gtk_widget_set_tooltip_text(ui->capacity, "Context tokens for this memory estimate");
    append(context, wrapped("Context tokens", "name"));
    append(context, ui->capacity);
    append(device, wrapped("Device", "name"));
    append(device, ui->plan_provider = model_providers(FALSE));
    append(controls, context);
    append(controls, device);
    append(ui->plan_controls, controls);
    append(panel, ui->plan_controls);
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(actions, ui->load = button("Load model", "primary", G_CALLBACK(clicked), app));
    GtkWidget *estimate = operation(app, "Recalculate", PREVIEW);
    g_object_bind_property(ui->plan_controls, "visible", estimate, "visible", G_BINDING_SYNC_CREATE);
    append(actions, estimate);
    append(panel, actions);
    gtk_widget_set_visible(panel, FALSE);
    return panel;
}

static GtkWidget *model_drop_area(Workspace *app)
{
    GtkWidget *choose = gtk_button_new();
    gtk_widget_add_css_class(choose, "model-drop");
    gtk_widget_set_tooltip_text(choose, "Choose a local model file to preview");
    gtk_accessible_update_property(GTK_ACCESSIBLE(choose), GTK_ACCESSIBLE_PROPERTY_LABEL, "Choose a model file", -1);
    GtkWidget *body = box(GTK_ORIENTATION_VERTICAL, 7, NULL);
    GtkWidget *icon = gtk_image_new_from_icon_name("document-open-symbolic");
    gtk_image_set_pixel_size(GTK_IMAGE(icon), 30);
    append(body, icon);
    GtkWidget *title = wrapped("Drop a model here or browse files", "name");
    GtkWidget *hint = wrapped("GGUF, SafeTensors or ONNX", "muted");
    gtk_label_set_xalign(GTK_LABEL(title), 0.5f);
    gtk_label_set_justify(GTK_LABEL(title), GTK_JUSTIFY_CENTER);
    gtk_label_set_xalign(GTK_LABEL(hint), 0.5f);
    append(body, title);
    append(body, hint);
    gtk_button_set_child(GTK_BUTTON(choose), body);
    g_signal_connect(choose, "clicked", G_CALLBACK(clicked), app);
    return choose;
}

static GtkWidget *build_inspector(Workspace *app, Models *ui)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 12, "card");
    gtk_widget_set_focusable(panel, TRUE);
    gtk_widget_set_valign(panel, GTK_ALIGN_START);
    append(panel, label("MODEL INSPECTOR", "eyebrow"));
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(actions, ui->activate = button("Set active", "primary", G_CALLBACK(clicked), app));
    append(actions, ui->chat = button("Open chat", "primary", G_CALLBACK(clicked), app));
    append(actions, operation(app, "Unload", UNLOAD));
    append(panel, actions);
    append(panel, ui->description = wrapped("", NULL));
    gtk_label_set_selectable(GTK_LABEL(ui->description), TRUE);
    ui->provider_row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(ui->provider_row, ui->provider = model_providers(FALSE));
    append(ui->provider_row, operation(app, "Apply provider", CHANGE_PROVIDER));
    append(panel, ui->provider_row);
    ui->tokenizer = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    append(ui->tokenizer, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL));
    append(ui->tokenizer, label("Tokenizer", "name"));
    append(ui->tokenizer, wrapped("Count raw text without a chat template. JSON includes the source text and all IDs.", "muted"));
    GtkWidget *input = sample_input();
    ui->input = gtk_scrolled_window_get_child(GTK_SCROLLED_WINDOW(input));
    append(ui->tokenizer, input);
    GtkWidget *tools = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(tools, operation(app, "Tokenize", TOKENIZE));
    append(tools, ui->save = button("Save JSON", NULL, G_CALLBACK(clicked), app));
    append(ui->tokenizer, tools);
    append(ui->tokenizer, ui->tokens = wrapped("", "muted"));
    gtk_label_set_selectable(GTK_LABEL(ui->tokens), TRUE);
    append(panel, ui->tokenizer);
    return panel;
}

static GtkWidget *build_encoder(Workspace *app, Models *ui)
{
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 8, "card");
    GtkWidget *head = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(head, wrapped("EMBEDDING ENCODER", "eyebrow"));
    append(head, operation(app, "Unload", CLOSE_ENCODER));
    append(panel, head);
    append(panel, ui->encoder_info = wrapped("", "muted"));
    append(panel, wrapped("Enter text with any task prefix to produce a normalized vector.", "muted"));
    GtkWidget *sample = sample_input();
    ui->sample = gtk_scrolled_window_get_child(GTK_SCROLLED_WINDOW(sample));
    append(panel, sample);
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(actions, operation(app, "Embed", EMBED));
    append(actions, ui->copy = button("Copy vector", NULL, G_CALLBACK(clicked), app));
    append(panel, actions);
    append(panel, ui->vector = wrapped("", "muted"));
    return panel;
}

GtkWidget *build_models(Workspace *app)
{
    Models *ui = g_new0(Models, 1);
    app->models_state = ui;
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    GtkWidget *feedback = box(GTK_ORIENTATION_HORIZONTAL, 8, "bar");
    append(feedback, ui->spinner = gtk_spinner_new());
    append(feedback, ui->message = wrapped("", "type"));
    g_object_bind_property(ui->message, "visible", feedback, "visible", G_BINDING_SYNC_CREATE);
    show_text(ui->message, "");
    append(page, feedback);
    ui->content = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    GtkWidget *head = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
    append(head, wrapped("Local models", "heading"));
    GtkWidget *choose = button("Choose file", "primary", G_CALLBACK(clicked), app);
    gtk_widget_set_valign(choose, GTK_ALIGN_CENTER);
    append(head, choose);
    append(ui->content, head);
    append(ui->content, wrapped("Preview a file before loading it. A nomic-bert-moe GGUF can run separately as an embedding encoder.", "muted"));
    append(ui->content, ui->preview = build_preview(app, ui));
    ui->columns = box(GTK_ORIENTATION_VERTICAL, 16, NULL);
    GtkWidget *library = box(GTK_ORIENTATION_VERTICAL, 16, NULL);
    GtkWidget *loaded = box(GTK_ORIENTATION_VERTICAL, 6, "card");
    GtkWidget *summary = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    append(summary, wrapped("LOADED MODELS", "eyebrow"));
    append(summary, ui->count = label("", "type"));
    append(loaded, summary);
    append(loaded, ui->drop_area = model_drop_area(app));
    append(loaded, ui->list = box(GTK_ORIENTATION_VERTICAL, 4, NULL));
    append(library, loaded);
    append(library, ui->encoder_panel = build_encoder(app, ui));
    ui->recent = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    GtkWidget *recent_head = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(recent_head, wrapped("RECENT FILES", "eyebrow"));
    append(recent_head, button("Forget paths", "flat", G_CALLBACK(forget), app));
    append(ui->recent, recent_head);
    append(ui->recent, ui->recent_list = box(GTK_ORIENTATION_VERTICAL, 4, NULL));
    append(library, ui->recent);
    append(ui->columns, library);
    append(ui->columns, ui->inspector = build_inspector(app, ui));
    append(ui->content, ui->columns);
    ui->scroll = resource_page(ui->content, ui->columns);
    append(page, ui->scroll);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(ui->input)), "changed", G_CALLBACK(invalidate), ui);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(ui->sample)), "changed", G_CALLBACK(invalidate), ui);
    GtkDropTarget *drop = gtk_drop_target_new(G_TYPE_FILE, GDK_ACTION_COPY);
    g_signal_connect(drop, "drop", G_CALLBACK(drop_file), app);
    gtk_widget_add_controller(page, GTK_EVENT_CONTROLLER(drop));
    invalidate(NULL, ui);
    models_sync(app);
    return page;
}

void models_cleanup(Workspace *app)
{
    Models *ui = app->models_state;
    if (!ui) return;
    if (ui->dialog) {
        gtk_native_dialog_destroy(GTK_NATIVE_DIALOG(ui->dialog));
        g_object_unref(ui->dialog);
    }
    nya_embedding_free(ui->encoder);
    g_free(ui->path);
    g_free(ui->json);
    g_free(ui->values);
    g_free(ui);
    app->models_state = NULL;
}

gboolean models_test(Workspace *app)
{
    if (!app->models_state || busy(app)) return FALSE;
    const nya_model *active = model_by_path(app, app->model_path);
    if (active && active->generation_context) {
        Job *tokens = g_new0(Job, 1);
        tokens->input = g_strdup("Test \"tokens\"\n");
        tokenize(tokens, active);
        gboolean ok = tokens->result && strstr(tokens->result, "\"tokens\":[") &&
            strstr(tokens->result, "\\\"tokens\\\"\\n");
        release_job(tokens);
        if (!ok) return FALSE;
    }
    /* Exercise inspection-only files even when the smoke run has no weights. */
    static const char fixture[] =
        "\x36\0\0\0\0\0\0\0"
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}\0\0\0\0";
    char *dir = g_dir_make_tmp("fyodor-models-XXXXXX", NULL);
    if (!dir) return FALSE;
    char *path = g_build_filename(dir, "smoke.safetensors", NULL);
    gboolean ok = g_file_set_contents(path, fixture, sizeof(fixture) - 1, NULL);
    Job *job = g_new0(Job, 1);
    job->registry = &app->models;
    job->path = path;
    job->action = PREVIEW;
    execute(job);
    ok = ok && !*job->error && job->summary && !job->gguf;
    job->action = LOAD;
    execute(job);
    const nya_model *loaded = nya_model_find(&app->models, job->id);
    ok = ok && loaded && loaded->format == NYA_FORMAT_SAFETENSORS && loaded->tensor_count == 1;
    if (loaded) {
        inspect(app->models_state, loaded->id);
        models_sync(app);
        job->action = UNLOAD;
        execute(job);
        models_sync(app);
        ok = ok && !nya_model_find(&app->models, job->id);
    }
    nya_file_remove(path);
    g_rmdir(dir);
    g_free(dir);
    release_job(job);
    return ok;
}
