/* The trainer owns model state and file creation. The GUI sends an argument
 * vector and keeps its stdin pipe open until Stop & save or process exit. */
#include "gui.h"
#include "resources.h"
#include <math.h>
#include <stdarg.h>
#include <string.h>

typedef enum {
    DATASET, OUTPUT, BASE, CHECKPOINT, RESUME, METRICS, VALIDATION,
    STEPS, RATE, ACCUMULATE, THREADS, RANK, BETA, CONTEXT, MEMORY,
    EVAL_EVERY, EVAL_RECORDS, SEED, DIMENSION, FF, LAYERS, HEADS, KV_HEADS,
    DEVICE_MEMORY, GPU_CACHE, CPU_CACHE, FIELD_COUNT
} Field;

typedef struct {
    const char *name, *title, *initial;
    guint min, max;
} FieldSpec;

static const FieldSpec specs[] = {
    [DATASET]       = {"--data",       "Training data",            "Choose a text file", 0, 0},
    [OUTPUT]        = {"--output",     "Output model",             "New .gguf file", 0, 0},
    [BASE]          = {"--base",       "Base model",               "Existing .gguf file", 0, 0},
    [CHECKPOINT]    = {"--checkpoint", "Save checkpoint",          "New .ckpt file", 0, 0},
    [RESUME]        = {"--resume",     "Resume from checkpoint",   "Existing .ckpt file", 0, 0},
    [METRICS]       = {"--metrics",    "Training metrics",         "New .csv file", 0, 0},
    [VALIDATION]    = {"--eval-data",  "Validation data",          "Held-out data in the same format", 0, 0},
    [STEPS]         = {"--steps",       "Updates",                "100", 1, G_MAXUINT},
    [RATE]          = {"--lr",          "Learning rate",          "0.001", 0, 0},
    [ACCUMULATE]    = {"--accumulate",  "Sequences per update",   "1", 1, 1024},
    [THREADS]       = {"--threads",     "CPU threads (0 = auto)", "0", 0, 64},
    [RANK]          = {"--rank",        "LoRA rank",              "0", 0, 256},
    [BETA]          = {"--beta",        "DPO beta",               "0.1", 0, 0},
    [CONTEXT]       = {"--context",     "Context length",         "256", 1, G_MAXUINT},
    [MEMORY]        = {"--memory-mib",  "Memory (MiB)",           "256", 1, G_MAXUINT},
    [EVAL_EVERY]    = {"--eval-every",  "Every N updates",        "10", 1, G_MAXUINT},
    [EVAL_RECORDS]  = {"--eval-records","Records (0 = all)",      "0", 0, G_MAXUINT},
    [SEED]          = {"--seed",        "Seed",                   "42", 0, G_MAXUINT},
    [DIMENSION]     = {"--dimension",   "Dimension",              "64", 1, G_MAXUINT},
    [FF]            = {"--ff",          "Feed-forward width",     "128", 1, G_MAXUINT},
    [LAYERS]        = {"--layers",      "Layers",                 "2", 1, G_MAXUINT},
    [HEADS]         = {"--heads",       "Attention heads",        "4", 1, G_MAXUINT},
    [KV_HEADS]      = {"--kv-heads",    "KV heads",               "2", 1, G_MAXUINT},
    [DEVICE_MEMORY] = {"--device-memory-mib", "GPU budget (MiB)", "1024", 1, G_MAXUINT},
    [GPU_CACHE]     = {"--qlora-gpu-mib", "Frozen VRAM (MiB)",    "7168", 1, G_MAXUINT},
    [CPU_CACHE]     = {"--qlora-cpu-mib", "Frozen RAM (MiB)",     "12288", 0, 1048576}
};

static const char *const modes[] = {"pretrain", "cpt", "sft", "dpo", NULL};
static const char *const recompute[] = {"auto", "off", "on", NULL};
enum { LOSS_HISTORY = 512, MAX_LOG_LINES = 300 };
typedef struct { double step, value; } Sample;
typedef struct { Sample points[LOSS_HISTORY]; guint count; } Trace;

typedef struct {
    Workspace *app;
    GtkWidget *entry[FIELD_COUNT], *field[FIELD_COUNT], *caption[FIELD_COUNT];
    GtkWidget *setup, *progress, *tabs, *compute, *mode, *qlora, *activations;
    GtkWidget *description, *device_note, *probe, *packed, *decoder;
    GtkWidget *submit, *stop, *status, *bar, *chart, *loss, *validation, *details;
    GtkWidget *log, *follow, *resume_last;
    GSubprocess *process;
    GDataInputStream *lines;
    gboolean probing, checked, cpu, cuda, can_pack, stopping, stopped, read_error, exported;
    guint updates;
    double first;
    Trace train, eval;
    char *last_checkpoint;
} Training;

static guint selected(GtkWidget *drop)
{
    return gtk_drop_down_get_selected(GTK_DROP_DOWN(drop));
}

static gboolean is_packed(Training *t)
{
    return selected(t->mode) != 0 && gtk_check_button_get_active(GTK_CHECK_BUTTON(t->qlora));
}

static const char *value(Training *t, Field id)
{
    return gtk_editable_get_text(GTK_EDITABLE(t->entry[id]));
}

static void set_value(Training *t, Field id, const char *text)
{
    gtk_editable_set_text(GTK_EDITABLE(t->entry[id]), text);
}

static void message(GtkWidget *widget, const char *format, ...) G_GNUC_PRINTF(2, 3);
static void message(GtkWidget *widget, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    char *s = g_strdup_vprintf(format, args);
    gtk_label_set_text(GTK_LABEL(widget), s);
    g_free(s);
    va_end(args);
}

static GtkWidget *wrapped(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(widget), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(widget), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_max_width_chars(GTK_LABEL(widget), 34);
    return widget;
}

static void show_tab(Training *t, gboolean setup)
{
    gtk_stack_set_visible_child(GTK_STACK(t->tabs), setup ? t->setup : t->progress);
}

gboolean training_busy(Workspace *app)
{
    Training *t = app->training_state;
    return t && t->process;
}

static gboolean supported(Training *t)
{
    return t->checked && (selected(t->compute) ? t->cuda : t->cpu) &&
           (!is_packed(t) || (selected(t->compute) && t->can_pack));
}

static void update_actions(Training *t)
{
    gboolean idle = !t->process;
    gtk_widget_set_sensitive(t->probe, idle);
    gtk_widget_set_sensitive(t->setup, idle || t->probing);
    gtk_widget_set_sensitive(t->submit, idle && supported(t));
    gtk_widget_set_visible(t->submit, idle || t->probing);
    gtk_widget_set_visible(t->stop, !idle && !t->probing);
    gtk_widget_set_sensitive(t->stop, !t->stopping);
    gtk_widget_set_visible(t->resume_last, idle && t->last_checkpoint != NULL);
    if (t->probing) message(t->device_note, "Checking training devices…");
    else if (!t->checked) message(t->device_note, "Check devices before starting a run.");
    else if (!t->cpu) message(t->device_note, "Could not verify the native trainer. Check its installation.");
    else if (!supported(t)) {
        message(t->device_note, "%s", !t->cuda ? "CUDA is unavailable. Choose CPU or check devices again." :
                                                 "QLoRA is unavailable. Disable it or check devices again.");
    }
    else if (!t->cuda) message(t->device_note, "CPU available. CUDA requires a compatible GPU and trainer build.");
    else if (!t->can_pack) message(t->device_note, "CPU and CUDA available. QLoRA needs SM 80 or newer and cuBLAS.");
    else message(t->device_note, "CPU, CUDA and QLoRA available.");
}

static void configure(Training *t)
{
    static const char *const descriptions[] = {
        "Train a new decoder from UTF-8 text.",
        "Continue training a GGUF decoder on UTF-8 text.",
        "Use one prompt and completion per line, separated by a tab.",
        "Use one prompt, chosen response and rejected response per line, separated by tabs."
    };
    guint mode = selected(t->mode);
    gboolean base = mode != 0, gpu = selected(t->compute) != 0, packed = is_packed(t);
    message(t->description, "%s", descriptions[mode]);
    gtk_widget_set_visible(t->field[BASE], base);
    gtk_widget_set_visible(t->field[BETA], mode == 3);
    gtk_widget_set_visible(t->field[RANK], base);
    gtk_widget_set_visible(t->decoder, !base);
    gtk_widget_set_visible(t->field[DEVICE_MEMORY], gpu);
    gtk_widget_set_visible(t->qlora, base);
    gtk_widget_set_visible(t->packed, packed);
    gtk_entry_set_placeholder_text(GTK_ENTRY(t->entry[DATASET]), mode >= 2 ? "Choose a TSV file" : "Choose a text file");
    message(t->caption[OUTPUT], "%s", packed ? "Output adapter" : "Output model");
    message(t->caption[RANK], "%s", packed ? "LoRA rank (1–256)" : "LoRA rank (0 = full)");
    update_actions(t);
}

/* Switching from a merged model to a separate adapter invalidates run paths.
 * Preserve user-tuned numeric values when applying the native defaults. */
static void toggle_packed(GtkCheckButton *toggle, Workspace *app)
{
    Training *t = app->training_state;
    gboolean on = gtk_check_button_get_active(toggle);
    const Field reset[] = {OUTPUT, CHECKPOINT, RESUME, METRICS};
    for (guint i = 0; i < G_N_ELEMENTS(reset); ++i) set_value(t, reset[i], "");
    if (on) {
        gtk_drop_down_set_selected(GTK_DROP_DOWN(t->compute), 1);
        if (!strcmp(value(t, RANK), "0")) set_value(t, RANK, "4");
        if (!strcmp(value(t, DEVICE_MEMORY), "1024")) set_value(t, DEVICE_MEMORY, "12288");
        if (!strcmp(value(t, MEMORY), "256")) set_value(t, MEMORY, "4096");
        if (!strcmp(value(t, CONTEXT), "256")) set_value(t, CONTEXT, "96");
        if (!strcmp(value(t, RATE), "0.001")) set_value(t, RATE, "0.00003");
    }
    configure(t);
}

static void changed(GtkWidget *widget, GParamSpec *spec, Workspace *app)
{
    (void)widget;
    (void)spec;
    Training *t = app->training_state;
    if (!selected(t->mode) || !selected(t->compute))
        gtk_check_button_set_active(GTK_CHECK_BUTTON(t->qlora), FALSE);
    configure(t);
    if (t->checked && !t->process && t->cpu)
        message(t->status, "%s", supported(t) ? "Ready to train" : "Check your device selection.");
}

/* Fail before spawning wherever the invalid field can be identified locally.
 * The trainer also creates every output exclusively, closing the race between
 * the check and the write. Keep path bytes intact, including embedded spaces. */
static gboolean is_output(Field id)
{
    return id == OUTPUT || id == CHECKPOINT || id == METRICS;
}

static gboolean wanted(Training *t, Field id)
{
    switch (id) {
    case BASE: case RANK: return selected(t->mode) != 0;
    case BETA: return selected(t->mode) == 3;
    case DIMENSION: case FF: case LAYERS: case HEADS: case KV_HEADS: return selected(t->mode) == 0;
    case DEVICE_MEMORY: return selected(t->compute) != 0;
    case CPU_CACHE: case GPU_CACHE: return is_packed(t);
    case EVAL_EVERY: case EVAL_RECORDS: return *value(t, VALIDATION) != '\0';
    case RATE: return !*value(t, RESUME); /* Restore exact AdamW rate. */
    case RESUME: case METRICS: case CHECKPOINT: case VALIDATION: return *value(t, id) != '\0';
    default: return TRUE;
    }
}

static gboolean problem(Training *t, Field id, const char *reason)
{
    show_tab(t, TRUE);
    message(t->status, "%s · %s", specs[id].title, reason);
    for (GtkWidget *p = t->entry[id]; p != NULL; p = gtk_widget_get_parent(p))
        if (GTK_IS_EXPANDER(p)) gtk_expander_set_expanded(GTK_EXPANDER(p), TRUE);
    gtk_widget_grab_focus(t->entry[id]);
    return FALSE;
}

static gboolean validate(Training *t)
{
    if (!supported(t)) {
        message(t->status, "Choose an available training device.");
        return FALSE;
    }
    guint64 numeric[FIELD_COUNT] = {0};
    for (Field id = 0; id < FIELD_COUNT; ++id) {
        if (!wanted(t, id)) continue;
        const char *s = value(t, id);
        if (!*s) return problem(t, id, "A value is required.");
        if (id < STEPS) {
            if (strpbrk(s, "\r\n")) return problem(t, id, "Invalid filename.");
            if (id == OUTPUT && (strlen(s) < 6 || g_ascii_strcasecmp(s + strlen(s) - 5, ".gguf")))
                return problem(t, id, "Choose a new .gguf file.");
            if ((id == CHECKPOINT || id == RESUME) && strlen(s) >= 4 && !g_ascii_strcasecmp(s + strlen(s) - 4, ".npz"))
                return problem(t, id, "Use a native .ckpt file.");
            if (is_output(id)) {
                if (g_file_test(s, G_FILE_TEST_EXISTS | G_FILE_TEST_IS_SYMLINK))
                    return problem(t, id, "This file exists. Choose a new name.");
                char *folder = g_path_get_dirname(s);
                gboolean exists = g_file_test(folder, G_FILE_TEST_IS_DIR);
                g_free(folder);
                if (!exists) return problem(t, id, "Choose an existing directory.");
                GFile *file = g_file_new_for_path(s);
                for (Field prev = 0; prev < id; ++prev) {
                    if (!is_output(prev) || !wanted(t, prev)) continue;
                    GFile *other = g_file_new_for_path(value(t, prev));
                    gboolean same = g_file_equal(file, other);
                    g_object_unref(other);
                    if (same) {
                        g_object_unref(file);
                        return problem(t, id, "Use a different path for each output.");
                    }
                }
                g_object_unref(file);
            } else if (!g_file_test(s, G_FILE_TEST_IS_REGULAR)) return problem(t, id, "Choose an existing file.");
        } else if (id == RATE || id == BETA) {
            char *end;
            double v = g_ascii_strtod(s, &end);
            if (*end || !isfinite(v) || v < G_MINFLOAT || v > G_MAXFLOAT)
                return problem(t, id, "Enter a positive number with a decimal point.");
        } else if (!g_ascii_string_to_unsigned(s, 10, specs[id].min, specs[id].max, &numeric[id], NULL)) {
            char *range = g_strdup_printf("Enter a whole number from %u to %u.", specs[id].min, specs[id].max);
            problem(t, id, range);
            g_free(range);
            return FALSE;
        }
    }
    if (!selected(t->mode)) {
        if (numeric[DIMENSION] % (numeric[HEADS] * 2)) return problem(t, DIMENSION, "Use an even width per attention head.");
        if (numeric[HEADS] % numeric[KV_HEADS]) return problem(t, HEADS, "Must be a multiple of KV heads.");
    }
    if (is_packed(t)) {
        if (!numeric[RANK]) return problem(t, RANK, "Use a positive rank for QLoRA.");
        if (numeric[GPU_CACHE] >= numeric[DEVICE_MEMORY])
            return problem(t, GPU_CACHE, "Keep below the total GPU budget.");
    }
    return TRUE;
}

/* All entries are borrowed until g_subprocess_newv returns. No shell. */
static void arguments(Training *t, const char **args)
{
    *args++ = t->app->trainer;
    *args++ = "--control-stdin";
    *args++ = "1";
    *args++ = "--mode";
    *args++ = modes[selected(t->mode)];
    *args++ = "--compute";
    *args++ = selected(t->compute) ? "cuda" : "cpu";
    if (is_packed(t)) {
        *args++ = "--qlora";
        if (selected(t->activations)) {
            *args++ = "--qlora-recompute";
            *args++ = recompute[selected(t->activations)];
        }
    }
    for (Field id = 0; id < FIELD_COUNT; ++id) {
        if (!wanted(t, id)) continue;
        *args++ = specs[id].name;
        *args++ = value(t, id);
    }
    *args = NULL;
}

static void point(Trace *trace, double step, double loss)
{
    if (trace->count == LOSS_HISTORY) {
        memmove(trace->points, trace->points + 1, sizeof(Sample) * (LOSS_HISTORY - 1));
        --trace->count;
    }
    trace->points[trace->count++] = (Sample){step, loss};
}

static void draw_loss(GtkDrawingArea *area, cairo_t *cr, int width, int height, gpointer data)
{
    Training *t = data;
    const Trace *traces[] = {&t->train, &t->eval};
    double low = G_MAXDOUBLE, high = -G_MAXDOUBLE, left = G_MAXDOUBLE, right = 0;
    for (guint i = 0; i < G_N_ELEMENTS(traces); ++i)
        for (guint k = 0; k < traces[i]->count; ++k) {
            Sample p = traces[i]->points[k];
            low = MIN(low, p.value);
            high = MAX(high, p.value);
            left = MIN(left, p.step);
            right = MAX(right, p.step);
        }
    if (high < low || width < 130 || height < 60) return;
    GdkRGBA ink;
    gtk_style_context_get_color(gtk_widget_get_style_context(GTK_WIDGET(area)), &ink);
    double w = width - 78., h = height - 36.;
    if (low == high) { low -= .05; high += .05; }
    PangoLayout *layout = gtk_widget_create_pango_layout(GTK_WIDGET(area), NULL);
    for (int i = 0; i <= 4; ++i) {
        double y = 9 + h * i / 4.;
        cairo_set_source_rgba(cr, ink.red, ink.green, ink.blue, .16);
        cairo_move_to(cr, 64., y);
        cairo_line_to(cr, 64. + w, y);
        cairo_stroke(cr);
        char tick[32];
        g_snprintf(tick, sizeof(tick), "%.4g", high - (high - low) * i / 4.);
        cairo_set_source_rgba(cr, ink.red, ink.green, ink.blue, .84);
        pango_layout_set_text(layout, tick, -1);
        cairo_move_to(cr, 0., y - 9.);
        pango_cairo_show_layout(cr, layout);
    }
    char caption[96];
    g_snprintf(caption, sizeof(caption), "Steps %.0f – %.0f", left, right);
    pango_layout_set_text(layout, caption, -1);
    cairo_move_to(cr, 64., h + 15.);
    pango_cairo_show_layout(cr, layout);
    g_object_unref(layout);
    for (guint i = 0; i < G_N_ELEMENTS(traces); ++i) {
        if (i) {
            cairo_set_source_rgb(cr, .88, .49, .13);
            const double pattern[] = {4., 4.};
            cairo_set_dash(cr, pattern, 2, 0.);
        } else cairo_set_source_rgb(cr, .19, .52, .86);
        cairo_set_line_width(cr, 2.);
        for (guint k = 0; k < traces[i]->count; ++k) {
            Sample p = traces[i]->points[k];
            double x = 64. + w * (p.step - left) / MAX(1., right - left);
            double y = 9. + h * (high - p.value) / (high - low);
            if (!k) {
                cairo_arc(cr, x, y, 2.5, 0., 2 * G_PI);
                cairo_fill(cr);
                cairo_move_to(cr, x, y);
            } else cairo_line_to(cr, x, y);
        }
        cairo_stroke(cr);
    }
}

static gboolean metric(const char *line, const char *name, double *value_out)
{
    const char *start = strstr(line, name);
    if (!start || (start != line && start[-1] != ' ')) return FALSE;
    start += strlen(name);
    char *end;
    double n = g_ascii_strtod(start, &end);
    if (start == end || (*end && *end != ' ') || !isfinite(n)) return FALSE;
    *value_out = n;
    return TRUE;
}

static void report(Training *t, const char *line)
{
    double step, loss;
    if (g_str_has_prefix(line, "step=") && metric(line, "step=", &step) && metric(line, "loss=", &loss)) {
        if (!t->train.count) t->first = step;
        point(&t->train, step, loss);
        message(t->loss, "Training  %.6g", loss);
        double speed = 0, memory = 0, metric_value;
        metric(line, "tokens_per_second=", &speed);
        metric(line, "graph_bytes=", &memory);
        GString *info = g_string_new(NULL);
        g_string_append_printf(info, "Step %.0f  ·  %.1f tokens/s  ·  %s  ·  %.1f MiB graph", step, speed,
                               selected(t->compute) ? "CUDA" : "CPU", memory / 1048576.);
        if (metric(line, "cpu_threads=", &metric_value))
            g_string_append_printf(info, "  ·  %.0f CPU threads", metric_value);
        if (metric(line, "gradient_norm=", &metric_value))
            g_string_append_printf(info, "  ·  Gradient norm %.4g", metric_value);
        if (metric(line, "device_peak_bytes=", &metric_value))
            g_string_append_printf(info, "  ·  GPU peak %.1f MiB", metric_value / 1048576.);
        gtk_label_set_text(GTK_LABEL(t->details), info->str);
        g_string_free(info, TRUE);
        double done = step - t->first + 1.;
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(t->bar), CLAMP(done / MAX(1u, t->updates), 0., 1.));
        if (!t->stopping) message(t->status, "Training  ·  %.0f of %u updates", done, t->updates);
    } else if (g_str_has_prefix(line, "eval_step=") && metric(line, "eval_step=", &step) &&
               metric(line, "validation_loss=", &loss)) {
        point(&t->eval, step, loss);
        double records;
        if (metric(line, "eval_records=", &records))
            message(t->validation, "Validation  %.6g  ·  Step %.0f  ·  %.0f records", loss, step, records);
        else message(t->validation, "Validation  %.6g  ·  Step %.0f", loss, step);
    } else if (g_str_has_prefix(line, "stopping step=")) {
        t->stopped = TRUE;
        message(t->status, "Saving outputs…");
    } else if (g_str_has_prefix(line, "exported=")) {
        t->exported = TRUE;
    } else if (g_str_has_prefix(line, "evaluation_start ") && !t->stopping) {
        message(t->status, "Evaluating held-out data…");
    } else return;
    gtk_widget_set_visible(t->chart, t->train.count || t->eval.count);
    gtk_widget_queue_draw(t->chart);
}

static void log_line(Training *t, const char *line)
{
    GtkTextView *view = GTK_TEXT_VIEW(t->log);
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(view);
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(buffer, &end);
    gtk_text_buffer_insert(buffer, &end, line, -1);
    gtk_text_buffer_insert(buffer, &end, "\n", 1);
    int excess = gtk_text_buffer_get_line_count(buffer) - MAX_LOG_LINES - 1;
    if (excess > 0) {
        GtkTextIter first, cut;
        gtk_text_buffer_get_start_iter(buffer, &first);
        gtk_text_buffer_get_iter_at_line(buffer, &cut, excess);
        gtk_text_buffer_delete(buffer, &first, &cut);
    }
    if (gtk_check_button_get_active(GTK_CHECK_BUTTON(t->follow))) {
        gtk_text_buffer_get_end_iter(buffer, &end);
        gtk_text_view_scroll_to_iter(view, &end, 0., TRUE, 0., 1.);
    }
}

static void finish_process(Training *t)
{
    g_clear_object(&t->lines);
    g_clear_object(&t->process);
    t->probing = t->stopping = FALSE;
    update_actions(t);
    runtime_changed(t->app);
}

static void probed(GObject *object, GAsyncResult *result, gpointer data)
{
    Training *t = data;
    char *out = NULL;
    GError *error = NULL;
    gboolean ok = g_subprocess_communicate_utf8_finish(G_SUBPROCESS(object), result, &out, NULL, &error) &&
                  g_subprocess_get_successful(t->process) && out;
    t->cpu = ok && strstr(out, "\"cpu\":true");
    t->cuda = ok && strstr(out, "\"cuda\":true");
    t->can_pack = t->cuda && strstr(out, "\"qlora\":true");
    t->checked = TRUE;
    if (t->cpu) message(t->status, "%s", supported(t) ? "Ready to train" : "Check your device selection.");
    else message(t->status, "%s", error ? error->message : "Trainer unavailable.");
    g_free(out);
    g_clear_error(&error);
    finish_process(t);
}

static void probe(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Training *t = app->training_state;
    if (t->process || app->closing) return;
    t->checked = TRUE;
    t->cpu = t->cuda = t->can_pack = FALSE;
    GError *error = NULL;
    if (app->trainer && g_path_is_absolute(app->trainer))
        t->process = g_subprocess_new(G_SUBPROCESS_FLAGS_STDOUT_PIPE | G_SUBPROCESS_FLAGS_STDERR_SILENCE,
                                      &error, app->trainer, "--capabilities", NULL);
    if (!t->process) {
        message(t->status, "%s", error ? error->message : "Install fyodor-train alongside the GUI.");
        g_clear_error(&error);
        update_actions(t);
        return;
    }
    t->probing = TRUE;
    message(t->status, "Detecting devices…");
    update_actions(t);
    g_subprocess_communicate_utf8_async(t->process, NULL, NULL, probed, t);
    runtime_changed(app);
}

static void first_visit(GtkWidget *widget, Workspace *app)
{
    Training *t = app->training_state;
    if (!app->testing && !t->checked) probe(widget, app);
}

static void finished(GObject *object, GAsyncResult *result, gpointer data)
{
    Training *t = data;
    GError *error = NULL;
    gboolean success = g_subprocess_wait_check_finish(G_SUBPROCESS(object), result, &error) &&
                       !t->read_error && t->exported && g_file_test(value(t, OUTPUT), G_FILE_TEST_IS_REGULAR);
    if (error) log_line(t, error->message);
    g_clear_error(&error);
    if (t->exported && *value(t, CHECKPOINT) && g_file_test(value(t, CHECKPOINT), G_FILE_TEST_IS_REGULAR))
        t->last_checkpoint = g_strdup(value(t, CHECKPOINT));
    const char *status = success ? (t->stopped ? "Stopped and saved" : "Training complete") :
                         (t->exported ? "Run failed after export. Check the log." : "Training failed. Check the log.");
    message(t->status, "%s", status);
    if (success && !t->stopped) gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(t->bar), 1.);
    log_activity(t->app, status);
    finish_process(t);
}

/* Drain stdout before waiting for the exit code. This keeps the final export
 * line visible even if the subprocess has already terminated. */
static void read_line(GObject *source, GAsyncResult *result, gpointer data)
{
    Training *t = data;
    GError *error = NULL;
    gsize size;
    char *line = g_data_input_stream_read_line_finish(G_DATA_INPUT_STREAM(source), result, &size, &error);
    if (line) {
        char *text = g_utf8_make_valid(line, (gssize)size);
        log_line(t, text);
        report(t, text);
        g_free(text);
        g_free(line);
        g_data_input_stream_read_line_async(t->lines, G_PRIORITY_DEFAULT_IDLE, NULL, read_line, t);
        return;
    }
    if (error) {
        t->read_error = TRUE;
        log_line(t, error->message);
        g_clear_error(&error);
        training_stop(t->app);
    }
    g_subprocess_wait_check_async(t->process, NULL, finished, t);
}

static void start_training(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Training *t = app->training_state;
    if (t->process || app->closing || !validate(t)) return;
    const char *args[2 * FIELD_COUNT + 12];
    arguments(t, args);
    GError *error = NULL;
    t->process = g_subprocess_newv(args, G_SUBPROCESS_FLAGS_STDIN_PIPE | G_SUBPROCESS_FLAGS_STDOUT_PIPE |
                                   G_SUBPROCESS_FLAGS_STDERR_MERGE, &error);
    if (!t->process) {
        message(t->status, "%s", error->message);
        g_error_free(error);
        return;
    }
    t->updates = (guint)g_ascii_strtoull(value(t, STEPS), NULL, 10);
    t->stopped = t->read_error = t->exported = FALSE;
    t->train.count = t->eval.count = 0;
    g_clear_pointer(&t->last_checkpoint, g_free);
    set_contents(t->log, "");
    message(t->status, "Starting trainer…");
    message(t->details, "Waiting for the first update…");
    message(t->loss, "Training  —");
    message(t->validation, "Validation  —");
    gtk_widget_set_visible(t->chart, FALSE);
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(t->bar), 0.);
    show_tab(t, FALSE);
    update_actions(t);
    t->lines = g_data_input_stream_new(g_subprocess_get_stdout_pipe(t->process));
    g_data_input_stream_set_newline_type(t->lines, G_DATA_STREAM_NEWLINE_TYPE_ANY);
    g_data_input_stream_read_line_async(t->lines, G_PRIORITY_DEFAULT_IDLE, NULL, read_line, t);
    log_activity(t->app, "Training started");
    runtime_changed(app);
}

void training_stop(Workspace *app)
{
    Training *t = app->training_state;
    if (!t || !t->process || t->probing || t->stopping) return;
    t->stopping = TRUE;
    update_actions(t);
    message(t->status, "Stopping after this update…");
    g_output_stream_close_async(g_subprocess_get_stdin_pipe(t->process), G_PRIORITY_DEFAULT, NULL, NULL, NULL);
}

static void stop_clicked(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    training_stop(app);
}

static void picked(GtkNativeDialog *dialog, int response, Workspace *app)
{
    Training *t = app->training_state;
    if (response == GTK_RESPONSE_ACCEPT && (!t->process || t->probing)) {
        Field id = (Field)GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(dialog), "field"));
        GFile *file = gtk_file_chooser_get_file(GTK_FILE_CHOOSER(dialog));
        char *path = file ? g_file_get_path(file) : NULL;
        if (path && g_utf8_validate(path, -1, NULL)) set_value(t, id, path);
        else problem(t, id, "Choose a local file with a UTF-8 path.");
        g_clear_object(&file);
        g_free(path);
    }
    gtk_native_dialog_destroy(dialog);
    g_object_unref(dialog);
}

static void browse(GtkWidget *widget, Workspace *app)
{
    gpointer field = g_object_get_data(G_OBJECT(widget), "field");
    Field id = (Field)GPOINTER_TO_UINT(field);
    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(specs[id].title, app->window,
        is_output(id) ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN,
        is_output(id) ? "Choose" : "Open", "Cancel");
    if (is_output(id))
        gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(dialog), id == OUTPUT ? "model.gguf" :
                                          id == CHECKPOINT ? "model.ckpt" : "metrics.csv");
    g_object_set_data(G_OBJECT(dialog), "field", field);
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);
    g_signal_connect(dialog, "response", G_CALLBACK(picked), app);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

static void use_model(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Training *t = app->training_state;
    if (app->model_path && *app->model_path) set_value(t, BASE, app->model_path);
    else message(t->status, "Load a model first, or browse for a GGUF file.");
}

static void resume_changed(GtkEditable *editable, Workspace *app)
{
    Training *t = app->training_state;
    gboolean restoring = *gtk_editable_get_text(editable) != '\0';
    gtk_widget_set_sensitive(t->field[RATE], !restoring);
    message(t->caption[RATE], "%s", restoring ? "Rate from checkpoint" : "Learning rate");
}

static void resume_last(GtkWidget *widget, Workspace *app)
{
    (void)widget;
    Training *t = app->training_state;
    if (!t->last_checkpoint || t->process) return;
    set_value(t, RESUME, t->last_checkpoint);
    set_value(t, OUTPUT, "");
    set_value(t, CHECKPOINT, "");
    set_value(t, METRICS, "");
    show_tab(t, TRUE);
    message(t->status, "Choose new output paths to resume.");
    gtk_widget_grab_focus(t->entry[OUTPUT]);
}

static void copy_log(GtkWidget *widget, Workspace *app)
{
    Training *t = app->training_state;
    char *text = contents(t->log);
    if (*text) gdk_clipboard_set_text(gtk_widget_get_clipboard(widget), text);
    g_free(text);
}

static GtkWidget *pair(GtkWidget *a, GtkWidget *b)
{
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 12, NULL);
    gtk_box_set_homogeneous(GTK_BOX(row), TRUE);
    append(row, a);
    append(row, b);
    return row;
}

static GtkWidget *selection(const char *title, const char *const *options, GtkWidget **out)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 5, NULL);
    gtk_widget_set_valign(group, GTK_ALIGN_END);
    GtkWidget *caption = wrapped(title, "name");
    *out = gtk_drop_down_new_from_strings(options);
    gtk_label_set_mnemonic_widget(GTK_LABEL(caption), *out);
    append(group, caption);
    append(group, *out);
    return group;
}

static GtkWidget *field(Training *t, Field id)
{
    GtkWidget *group = t->field[id] = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    /* A wrapped label should not lift the entry in the adjacent field. */
    gtk_widget_set_valign(group, GTK_ALIGN_END);
    GtkWidget *caption = t->caption[id] = wrapped(specs[id].title, "name");
    GtkWidget *entry = t->entry[id] = gtk_entry_new();
    gtk_label_set_mnemonic_widget(GTK_LABEL(caption), entry);
    gtk_editable_set_width_chars(GTK_EDITABLE(entry), 4);
    gtk_widget_add_css_class(entry, "search");
    gtk_widget_set_hexpand(entry, TRUE);
    if (id == BASE) {
        gtk_widget_set_hexpand(caption, TRUE);
        GtkWidget *title = box(GTK_ORIENTATION_HORIZONTAL, 4, NULL);
        append(title, caption);
        append(title, button("Use active model", "flat", G_CALLBACK(use_model), t->app));
        append(group, title);
    } else append(group, caption);
    if (id < STEPS) {
        GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
        gtk_entry_set_placeholder_text(GTK_ENTRY(entry), specs[id].initial);
        GtkWidget *choose = button("Browse", NULL, G_CALLBACK(browse), t->app);
        g_object_set_data(G_OBJECT(choose), "field", GUINT_TO_POINTER((guint)id));
        append(row, entry);
        append(row, choose);
        append(group, row);
    } else {
        gtk_entry_set_input_purpose(GTK_ENTRY(entry), id == RATE || id == BETA ?
                                    GTK_INPUT_PURPOSE_NUMBER : GTK_INPUT_PURPOSE_DIGITS);
        set_value(t, id, specs[id].initial);
        append(group, entry);
    }
    return group;
}

static GtkWidget *grouped(GtkWidget *panel, const char *title)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    GtkWidget *expander = gtk_expander_new(title);
    gtk_widget_add_css_class(expander, "name");
    gtk_widget_set_margin_top(group, 10);
    gtk_expander_set_child(GTK_EXPANDER(expander), group);
    append(panel, expander);
    return group;
}

static GtkWidget *panel(GtkWidget *columns, const char *title)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    gtk_widget_set_valign(group, GTK_ALIGN_START);
    append(group, label(title, "section"));
    append(columns, group);
    return group;
}

static GtkWidget *setup_page(Training *t)
{
    GtkWidget *layout = box(GTK_ORIENTATION_VERTICAL, 14, "surface");
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 14, NULL);
    gtk_widget_add_css_class(layout, "playground");
    append(layout, columns);
    const char *mode_choices[] = {"Pretrain", "CPT", "SFT", "DPO", NULL};
    const char *devices[] = {"CPU", "CUDA", NULL};
    const char *policies[] = {"Auto", "Keep activations", "Recompute", NULL};
    GtkWidget *run = panel(columns, "Training run");
    append(run, pair(selection("Mode", mode_choices, &t->mode), selection("Device", devices, &t->compute)));
    append(run, t->description = wrapped("", "muted"));
    append(run, field(t, DATASET));
    append(run, field(t, BASE));
    append(run, field(t, OUTPUT));
    append(run, wrapped("Choose new files for each run. Stop & save finishes the current update and writes your outputs.", "muted"));
    append(run, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL));
    GtkWidget *checkpoint = grouped(run, "Checkpoints and metrics");
    append(checkpoint, field(t, RESUME));
    append(checkpoint, wrapped("Resume restores the optimizer and learning rate. Keep the original base and training settings.", "muted"));
    append(checkpoint, field(t, CHECKPOINT));
    append(checkpoint, field(t, METRICS));
    GtkWidget *validation = grouped(run, "Validation");
    append(validation, field(t, VALIDATION));
    append(validation, pair(field(t, EVAL_EVERY), field(t, EVAL_RECORDS)));
    append(validation, wrapped("Evaluate before training, at each interval and at the end.", "muted"));

    GtkWidget *options = panel(columns, "Optimizer and model");
    append(options, pair(field(t, STEPS), field(t, RATE)));
    append(options, pair(field(t, ACCUMULATE), field(t, THREADS)));
    append(options, pair(field(t, CONTEXT), field(t, MEMORY)));
    append(options, pair(field(t, SEED), field(t, DEVICE_MEMORY)));
    append(options, pair(field(t, RANK), field(t, BETA)));
    append(options, t->qlora = gtk_check_button_new_with_label("QLoRA on a quantized base"));
    t->packed = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    append(options, t->packed);
    append(t->packed, wrapped("Train a separate adapter for use with the original base. Frozen VRAM counts toward the GPU budget.", "muted"));
    append(t->packed, pair(field(t, GPU_CACHE), field(t, CPU_CACHE)));
    append(t->packed, selection("Activation policy", policies, &t->activations));
    append(t->packed, wrapped("Recomputation is available for Gemma 4 only.", "muted"));
    t->decoder = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    append(options, t->decoder);
    GtkWidget *decoder = grouped(t->decoder, "Decoder architecture");
    append(decoder, pair(field(t, DIMENSION), field(t, FF)));
    append(decoder, pair(field(t, HEADS), field(t, KV_HEADS)));
    append(decoder, field(t, LAYERS));
    append(options, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL));
    append(options, t->device_note = wrapped("", "muted"));
    return responsive_page(layout, columns, 790);
}

static GtkWidget *progress_page(Training *t)
{
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, "playground");
    append(page, label("LOSS", "eyebrow"));
    t->loss = wrapped("Training  —", "name");
    t->validation = wrapped("Validation  —", "name");
    append(page, pair(t->loss, t->validation));
    append(page, t->bar = gtk_progress_bar_new());
    append(page, t->details = wrapped("Start a run to view telemetry.", "muted"));
    append(page, t->chart = gtk_drawing_area_new());
    gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(t->chart), 174);
    gtk_widget_set_tooltip_text(t->chart, "Solid blue shows training loss. Dashed orange shows validation loss.");
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(t->chart), draw_loss, t, NULL);
    gtk_widget_set_visible(t->chart, FALSE);
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
    GtkWidget *title = label("LOG", "eyebrow");
    gtk_widget_set_hexpand(title, TRUE);
    append(actions, title);
    append(actions, t->follow = gtk_check_button_new_with_label("Follow"));
    gtk_check_button_set_active(GTK_CHECK_BUTTON(t->follow), TRUE);
    append(actions, button("Copy log", NULL, G_CALLBACK(copy_log), t->app));
    append(page, actions);
    t->log = text_view(NULL);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(t->log), FALSE);
    gtk_text_view_set_cursor_visible(GTK_TEXT_VIEW(t->log), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(t->log), TRUE);
    gtk_text_view_set_pixels_inside_wrap(GTK_TEXT_VIEW(t->log), 0);
    GtkWidget *stream = scroll(t->log);
    gtk_widget_set_size_request(stream, -1, 170);
    gtk_widget_add_css_class(stream, "prompt");
    append(page, stream);
    append(page, t->resume_last = button("Resume from saved checkpoint", NULL, G_CALLBACK(resume_last), t->app));
    return scroll(page);
}

static void load_preferences(Training *t)
{
    GKeyFile *prefs = t->app->prefs;
    if (!prefs || !g_key_file_has_group(prefs, "Training")) return;
    for (Field id = 0; id < FIELD_COUNT; ++id) {
        char *s = g_key_file_get_string(prefs, "Training", specs[id].name + 2, NULL);
        if (s) set_value(t, id, s);
        g_free(s);
    }
    int mode = g_key_file_get_integer(prefs, "Training", "mode", NULL);
    int activation = g_key_file_get_integer(prefs, "Training", "activations", NULL);
    gboolean cuda = g_key_file_get_boolean(prefs, "Training", "cuda", NULL);
    if (mode > 0 && mode < 4) gtk_drop_down_set_selected(GTK_DROP_DOWN(t->mode), (guint)mode);
    if (activation > 0 && activation < 3)
        gtk_drop_down_set_selected(GTK_DROP_DOWN(t->activations), (guint)activation);
    if (cuda) gtk_drop_down_set_selected(GTK_DROP_DOWN(t->compute), 1);
    if (cuda && selected(t->mode) && g_key_file_get_boolean(prefs, "Training", "qlora", NULL))
        gtk_check_button_set_active(GTK_CHECK_BUTTON(t->qlora), TRUE);
}

void training_cleanup(Workspace *app)
{
    Training *t = app->training_state;
    if (!t) return;
    g_return_if_fail(!t->process);
    if (app->prefs && !app->testing) {
        for (Field id = 0; id < FIELD_COUNT; ++id)
            g_key_file_set_string(app->prefs, "Training", specs[id].name + 2, value(t, id));
        g_key_file_set_integer(app->prefs, "Training", "mode", (int)selected(t->mode));
        g_key_file_set_integer(app->prefs, "Training", "activations", (int)selected(t->activations));
        g_key_file_set_boolean(app->prefs, "Training", "cuda", selected(t->compute) != 0);
        g_key_file_set_boolean(app->prefs, "Training", "qlora", is_packed(t));
    }
    g_free(t->last_checkpoint);
    g_clear_pointer(&app->training_state, g_free);
}

GtkWidget *build_training(Workspace *app)
{
    Training *t = app->training_state = g_new0(Training, 1);
    t->app = app;
    GtkWidget *root = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    GtkWidget *header = box(GTK_ORIENTATION_HORIZONTAL, 6, "bar");
    t->tabs = gtk_stack_new();
    t->setup = setup_page(t);
    t->progress = progress_page(t);
    gtk_stack_add_titled(GTK_STACK(t->tabs), t->setup, "setup", "Setup");
    gtk_stack_add_titled(GTK_STACK(t->tabs), t->progress, "progress", "Progress");
    GtkWidget *switcher = gtk_stack_switcher_new();
    gtk_stack_switcher_set_stack(GTK_STACK_SWITCHER(switcher), GTK_STACK(t->tabs));
    gtk_widget_set_hexpand(switcher, TRUE);
    gtk_widget_set_halign(switcher, GTK_ALIGN_START);
    append(header, switcher);
    append(header, t->probe = button("Check devices", NULL, G_CALLBACK(probe), app));
    append(root, header);
    append(root, t->tabs);
    GtkWidget *footer = box(GTK_ORIENTATION_HORIZONTAL, 12, "footer");
    gtk_widget_add_css_class(footer, "training-actions");
    t->status = wrapped("Set up a training run.", "muted");
    gtk_label_set_lines(GTK_LABEL(t->status), 3);
    gtk_label_set_ellipsize(GTK_LABEL(t->status), PANGO_ELLIPSIZE_END);
    gtk_widget_set_hexpand(t->status, TRUE);
    append(footer, t->status);
    append(footer, t->submit = button("Start training", "primary", G_CALLBACK(start_training), app));
    append(footer, t->stop = button("Stop & save", NULL, G_CALLBACK(stop_clicked), app));
    gtk_widget_set_valign(t->submit, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(t->stop, GTK_ALIGN_CENTER);
    append(root, footer);
    load_preferences(t);
    g_signal_connect(t->mode, "notify::selected", G_CALLBACK(changed), app);
    g_signal_connect(t->compute, "notify::selected", G_CALLBACK(changed), app);
    g_signal_connect(t->qlora, "toggled", G_CALLBACK(toggle_packed), app);
    g_signal_connect(t->entry[RESUME], "changed", G_CALLBACK(resume_changed), app);
    g_signal_connect(root, "map", G_CALLBACK(first_visit), app);
    resume_changed(GTK_EDITABLE(t->entry[RESUME]), app);
    configure(t);
    return root;
}

gboolean training_prepare(Workspace *app, const char *mode, const char *path)
{
    Training *t = app->training_state;
    if (!t || !mode || !path || !g_file_test(path, G_FILE_TEST_IS_REGULAR) ||
        (t->process && !t->probing)) return FALSE;
    guint index = 0;
    while (modes[index] && strcmp(modes[index], mode)) ++index;
    if (!modes[index]) return FALSE;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(t->mode), index);
    set_value(t, DATASET, path);
    set_value(t, VALIDATION, "");
    set_value(t, RESUME, "");
    set_value(t, CHECKPOINT, "");
    set_value(t, METRICS, "");
    set_value(t, OUTPUT, "");
    show_tab(t, TRUE);
    go_to(app, PAGE_TRAINING);
    gtk_widget_grab_focus(t->entry[OUTPUT]);
    return TRUE;
}

/* Exercise real widgets and protocol parsing without spawning a job or
 * requiring CUDA hardware in the desktop smoke test. */
gboolean training_test(Workspace *app)
{
    Training *t = app->training_state;
    if (!t || !app->testing || t->process) return FALSE;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(t->mode), 3);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(t->qlora), TRUE);
    set_value(t, VALIDATION, "held out.tsv");
    set_value(t, RESUME, "native.ckpt");
    const char *args[2 * FIELD_COUNT + 12];
    arguments(t, args);
    const char **flags = args + 1;
    gboolean ok = is_packed(t) && selected(t->compute) && !strcmp(value(t, RANK), "4") &&
                  g_strv_contains(flags, "dpo") && g_strv_contains(flags, "--beta") &&
                  g_strv_contains(flags, "--qlora") && g_strv_contains(flags, "held out.tsv") &&
                  !g_strv_contains(flags, "--dimension") && !g_strv_contains(flags, "--lr");
    gtk_drop_down_set_selected(GTK_DROP_DOWN(t->mode), 0);
    arguments(t, args);
    t->updates = 2;
    report(t, "eval_step=17 validation_loss=1.75 eval_records=2");
    report(t, "step=18 loss=1.5 graph_bytes=1048576 tokens_per_second=25.3");
    report(t, "step=19 loss=nan");
    return ok && !is_packed(t) && !*value(t, RESUME) && !g_strv_contains(flags, "--base") &&
           g_strv_contains(flags, "--dimension") && g_strv_contains(flags, "--lr") &&
           t->train.count == 1 && t->eval.count == 1 && t->eval.points[0].value == 1.75 &&
           gtk_progress_bar_get_fraction(GTK_PROGRESS_BAR(t->bar)) == .5;
}
