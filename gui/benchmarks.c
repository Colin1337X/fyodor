/* Native local diagnostics, the separate fyodor-bench executable, and
 * imported decode reports. A file can never establish a local release pass. */
#include "resources.h"
#include "compute.h"
#include "report_json.h"
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>

enum { BENCH_LIMIT = 1024 * 1024, MAX_REPORTS = 12, MAX_WORKLOADS = 32, GAP_LIMIT = 512 };
typedef enum { NATIVE, MOON, MATRIX, PARITY } Protocol;
typedef struct {
    Json *root;
    Protocol protocol;
    gboolean local;
    double rate, deviation, first, p95;
    guint matched, groups, baseline, target;
    Json *cases[3];
} Report;

static const char *const workloads[] = {"prose", "code", "retrieval", NULL};
static const char *const roles[] = {"target", "mtp", "projector", "embedding"};
static const char *const backends[] = {"cpu", "cuda", "vulkan", "rocm", "mlx", NULL};
static const char *const engines[] = {"stock", "candidate"};
static const char *const identity[] = {"compute", "engine", "execution", "kv_type"};
static const char *const telemetry[] = {
    "ttft_ms", "prompt_ms", "page_size", "paged_attention_calls", "host_kv_bytes",
    "device_kv_bytes", "device_weights_bytes", "device_scratch_bytes", "verification_batches"
};

static void free_report(gpointer data)
{
    Report *r = data;
    if (r) json_free(r->root);
    g_free(r);
}

static gboolean is(const Json *object, const char *key, const char *value)
{
    return typed(child(object, key), "text") && !strcmp(get(object, key), value);
}

static double numeric(const Json *n)
{
    if (!typed(n, "integer") && !typed(n, "real")) return -1.;
    double v = g_ascii_strtod(n->value, NULL);
    return isfinite(v) && v >= 0 ? v : -1.;
}

static double metric(const Json *object, const char *key)
{
    return numeric(child(object, key));
}

static gboolean count(const Json *n, guint64 max)
{
    double v = numeric(n);
    return v >= 0 && v <= (double)max && floor(v) == v;
}

static gboolean optional_count(const Json *obj, const char *key)
{
    return !child(obj, key) || count(child(obj, key), 9007199254740991ULL);
}

static gboolean string_field(const Json *obj, const char *key, gsize limit)
{
    return typed(child(obj, key), "text") && strlen(get(obj, key)) <= limit;
}

static gboolean hex_field(const Json *obj, const char *key, gsize size)
{
    const char *s = get(obj, key);
    return string_field(obj, key, size) && strlen(s) == size && strspn(s, "0123456789abcdef") == size;
}

static const char *leaf(const char *path)
{
    const char *name = path;
    for (; *path; ++path) if (*path == '/' || *path == '\\') name = path + 1;
    return name;
}

static void replace(Json *obj, const char *key, const char *type, const char *text)
{
    Json *value = g_new0(Json, 1);
    value->type = g_strdup(type);
    value->value = g_strdup(text);
    g_hash_table_replace(obj->children, g_strdup(key), value);
}

/* Discard unrelated fields, claimed pass labels, credentials and paths.
 * Whitelists contain whole field names delimited by spaces. */
static void keep(Json *obj, const char *names)
{
    GHashTableIter it;
    gpointer key;
    g_hash_table_iter_init(&it, obj->children);
    while (g_hash_table_iter_next(&it, &key, NULL)) {
        char *needle = g_strdup_printf(" %s ", (char *)key);
        if (strchr(key, ' ') || !strstr(names, needle)) g_hash_table_iter_remove(&it);
        g_free(needle);
    }
}

static void decimal(GString *out, double n)
{
    char text[G_ASCII_DTOSTR_BUF_SIZE];
    g_string_append(out, g_ascii_dtostr(text, sizeof(text), n));
}

static void write_json(GString *out, const Json *node)
{
    if (typed(node, "text")) quote(out, node->value);
    else if (typed(node, "array")) {
        g_string_append_c(out, '[');
        for (guint i = 0; i < length(node); ++i) {
            if (i) g_string_append_c(out, ',');
            write_json(out, item(node, i));
        }
        g_string_append_c(out, ']');
    } else if (typed(node, "object")) {
        g_string_append_c(out, '{');
        GHashTableIter it;
        gpointer key, val;
        gboolean first = TRUE;
        g_hash_table_iter_init(&it, node->children);
        while (g_hash_table_iter_next(&it, &key, &val)) {
            if (!first) g_string_append_c(out, ',');
            first = FALSE;
            quote(out, key);
            g_string_append_c(out, ':');
            write_json(out, val);
        }
        g_string_append_c(out, '}');
    } else g_string_append(out, typed(node, "real") || typed(node, "integer") ? node->value : node->type);
}

static int by_value(const void *a, const void *b)
{
    double first = *(const double *)a, second = *(const double *)b;
    return (first > second) - (first < second);
}

static double percentile(double *values, guint size, double fraction)
{
    if (!size) return -1.;
    qsort(values, size, sizeof(double), by_value);
    double index = (size - 1) * fraction;
    guint lower = (guint)index;
    return values[lower] + (values[(guint)ceil(index)] - values[lower]) * (index - lower);
}

static gboolean native_report(Json *root)
{
    Json *rows = child(root, "results");
    if (metric(root, "schema_version") != 1 || !g_strv_contains(backends, get(root, "backend")) ||
        !typed(rows, "array") || length(rows) > MAX_WORKLOADS) return FALSE;
    const char *names[] = {"engine", "machine", "execution", "prefill_implementation", "kv_type"};
    const char *numbers[] = {"device_weights_bytes", "device_kv_bytes", "device_scratch_bytes",
                             "prefill_batch", "batch", "repetitions", "warmup", "page_size", "host_kv_bytes"};
    for (guint i = 0; i < G_N_ELEMENTS(names); ++i)
        if (child(root, names[i]) && !string_field(root, names[i], 4096)) return FALSE;
    for (guint i = 0; i < G_N_ELEMENTS(numbers); ++i)
        if (!optional_count(root, numbers[i])) return FALSE;
    Json *memory = child(root, "device_memory_after");
    if (memory) {
        if (!count(child(memory, "weights_bytes"), 9007199254740991ULL) ||
            !count(child(memory, "kv_bytes"), 9007199254740991ULL) ||
            !count(child(memory, "scratch_bytes"), 9007199254740991ULL)) return FALSE;
        keep(memory, " weights_bytes kv_bytes scratch_bytes ");
    }
    for (guint i = 0; i < length(rows); ++i) {
        Json *row = item(rows, i);
        if (!string_field(row, "test", 4096) || metric(row, "tokens_per_second") < 0 ||
            metric(row, "ms_per_token") < 0 || metric(row, "stddev") < 0 ||
            !optional_count(row, "prefix_tokens") || !optional_count(row, "cutlass_matmul_calls") ||
            !optional_count(row, "external_matmul_calls") || !optional_count(row, "tiled_attention_calls")) return FALSE;
        keep(row, " test tokens_per_second ms_per_token stddev prefix_tokens cutlass_matmul_calls "
                  "external_matmul_calls tiled_attention_calls ");
    }
    keep(root, " schema_version model backend results engine machine execution prefill_implementation kv_type "
               "device_weights_bytes device_kv_bytes device_scratch_bytes batch prefill_batch repetitions "
               "warmup device_memory_after page_size host_kv_bytes ");
    return TRUE;
}

static gboolean token_label(const char *s)
{
    return s && *s && strlen(s) <= 48 &&
           strspn(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") == strlen(s);
}

static gboolean same_path(const Json *a, const Json *b)
{
    for (guint i = 0; i < G_N_ELEMENTS(identity); ++i)
        if (strcmp(get(a, identity[i]), get(b, identity[i]))) return FALSE;
    return metric(a, "page_size") == metric(b, "page_size") && metric(a, "prompt_tokens") == metric(b, "prompt_tokens");
}

static gboolean diagnostic(Report *r)
{
    Json *root = r->root, *trials = child(root, "attempts");
    double reps = metric(root, "repetitions"), tokens = metric(root, "max_tokens");
    gboolean measured = is(root, "status", "Measured");
    if (!typed(trials, "array") || (reps != 1 && reps != 3 && reps != 5) ||
        (tokens != 16 && tokens != 32 && tokens != 64 && tokens != 128) ||
        length(trials) > reps || (measured && length(trials) != reps) ||
        (!measured && !is(root, "status", "Failed") && !is(root, "status", "Cancelled"))) return FALSE;
    double rates[5], gaps[GAP_LIMIT * 5], first[5], mean = 0.;
    guint ngaps = 0, ntimes = 0;
    for (guint i = 0; i < length(trials); ++i) {
        Json *trial = item(trials, i), *delivery = child(trial, "delivery_gaps_ms");
        double ms = metric(trial, "decode_ms"), decoded = metric(trial, "decode_tokens");
        if (!typed(delivery, "array") || length(delivery) > GAP_LIMIT ||
            !count(child(trial, "decode_tokens"), 9007199254740991ULL) || !decoded || ms <= 0 ||
            !count(child(trial, "generated_tokens"), 9007199254740991ULL) ||
            !count(child(trial, "prompt_tokens"), 9007199254740991ULL) || metric(trial, "wall_ms") < 0 ||
            (measured && (decoded != tokens - 1 || metric(trial, "generated_tokens") != tokens))) return FALSE;
        for (guint j = 0; j < length(delivery); ++j) {
            double n = numeric(item(delivery, j));
            if (n < 0) return FALSE;
            gaps[ngaps++] = n;
        }
        for (guint j = 0; j < G_N_ELEMENTS(identity); ++j)
            if (!typed(child(trial, identity[j]), "text") || !token_label(get(trial, identity[j])))
                g_hash_table_remove(trial->children, identity[j]);
        for (guint j = 0; j < G_N_ELEMENTS(telemetry); ++j)
            if (metric(trial, telemetry[j]) < 0) g_hash_table_remove(trial->children, telemetry[j]);
        if (metric(trial, "ttft_ms") >= 0) first[ntimes++] = metric(trial, "ttft_ms");
        rates[i] = decoded * 1000. / ms;
        if (!isfinite(rates[i]) || rates[i] <= 0 || (measured && !same_path(trial, item(trials, 0)))) return FALSE;
        mean += (rates[i] - mean) / (i + 1);
        char rate[G_ASCII_DTOSTR_BUF_SIZE];
        replace(trial, "rate", "real", g_ascii_dtostr(rate, sizeof(rate), rates[i]));
        keep(trial, " rate wall_ms generated_tokens prompt_tokens decode_tokens decode_ms delivery_gaps_ms "
                    "ttft_ms prompt_ms page_size paged_attention_calls host_kv_bytes device_kv_bytes device_weights_bytes "
                    "device_scratch_bytes verification_batches compute engine execution kv_type ");
    }
    r->first = percentile(first, ntimes, .5);
    r->p95 = percentile(gaps, ngaps, .95);
    if (measured) {
        r->rate = percentile(rates, length(trials), .5);
        for (guint i = 0; i < length(trials); ++i) r->deviation = hypot(r->deviation, rates[i] - mean);
        r->deviation /= sqrt((double)length(trials));
        if (!isfinite(r->deviation)) return FALSE;
    }
    keep(root, " model protocol repetitions max_tokens attempts status ");
    replace(root, "release_gate", "text", "UNVERIFIED");
    return TRUE;
}

static gboolean matrix(Report *r)
{
    Json *root = r->root, *configs = child(root, "configs"), *rows = child(root, "summary");
    Json *blockers = child(root, "blockers");
    if ((!is(root, "mode", "fixture") && !is(root, "mode", "hardware")) ||
        !typed(rows, "array") || length(rows) > 128 || !typed(configs, "object") ||
        !typed(blockers, "array") || length(blockers) > 16) return FALSE;
    for (guint i = 0; i < length(blockers); ++i)
        if (!typed(item(blockers, i), "text") || strlen(item(blockers, i)->value) >= 1024) return FALSE;
    for (guint i = 0; i < length(rows); ++i) {
        Json *row = item(rows, i);
        double size = metric(row, "size"), trials = metric(row, "trials");
        Json *config = child(configs, get(row, "config"));
        if (!string_field(row, "config", 64) || !g_strv_contains(workloads, get(row, "workload")) ||
            (!is(config, "kv", "f16") && !is(config, "kv", "f32")) ||
            (size != 0 && size != 512 && size != 32768 && size != 65536) ||
            !count(child(row, "trials"), 9007199254740991ULL) ||
            (trials && (metric(row, "median") < 0 || metric(row, "p95_ms") < 0))) return FALSE;
        if (!string_field(row, "reason", 1024)) g_hash_table_remove(row->children, "reason");
        if (metric(row, "peak_rss_bytes") < 0) g_hash_table_remove(row->children, "peak_rss_bytes");
        if (!trials) { g_hash_table_remove(row->children, "median"); g_hash_table_remove(row->children, "p95_ms"); }
        if (!is(row, "status", "FAIL")) replace(row, "status", "text", "UNVERIFIED");
        if (is(root, "mode", "hardware") && is(row, "status", "FAIL") && size == 65536 && trials >= 5 &&
            metric(row, "median") < 30) ++r->target;
        keep(row, " config workload size trials median p95_ms peak_rss_bytes status reason ");
        keep(config, " kv ");
    }
    GHashTableIter iter;
    gpointer key;
    g_hash_table_iter_init(&iter, configs->children);
    while (g_hash_table_iter_next(&iter, &key, NULL)) {
        gboolean seen = FALSE;
        for (guint i = 0; i < length(rows) && !seen; ++i) seen = is(item(rows, i), "config", key);
        if (!seen) g_hash_table_iter_remove(&iter);
    }
    keep(root, " mode model configs summary blockers ");
    return TRUE;
}

static gboolean timing(Json *run)
{
    Json *rates = child(run, "rates");
    double values[5], proposed = metric(run, "proposed");
    if (!hex_field(run, "output_hash", 64) || !typed(rates, "array") || length(rates) != 5 ||
        metric(run, "p95_ms") < 0 || metric(run, "decode_s") <= 0 || metric(run, "min_overlap_ms") <= 0 ||
        metric(run, "ttft_s") <= 0 || !count(child(run, "proposed"), 7680) || !proposed ||
        !count(child(run, "accepted"), 2560) || metric(run, "accepted") > proposed) return FALSE;
    for (guint i = 0; i < 5; ++i) if ((values[i] = numeric(item(rates, i))) <= 0) return FALSE;
    double median = percentile(values, 5, .5);
    keep(run, " output_hash rates p95_ms decode_s min_overlap_ms ttft_s proposed accepted median ");
    return median == metric(run, "median") && fabs(median * metric(run, "decode_s") - 512.) < .001;
}

static gboolean parity(Report *r)
{
    Json *root = r->root, *settings = child(root, "settings"), *rows = child(root, "results");
    Json *stock = child(child(root, "stock"), "build"), *candidate = child(child(root, "candidate"), "build");
    Json *files = child(root, "files"), *inputs = child(root, "inputs"), *selection = child(root, "selection");
    if (metric(root, "pairs") != 15 || metric(root, "outputs_per_engine") != 7680 ||
        !is(settings, "kv", "f16") || metric(settings, "capacity") != 66304 ||
        !is(settings, "mtp", "shared-kv-cuda") || !is(settings, "policy", "host-ffn") ||
        !is(settings, "projector", "cpu") || !is(settings, "embedding", "cpu") ||
        metric(settings, "aux_calls_per_trial") != 1 || !is(stock, "engine", "stock") ||
        (!is(candidate, "engine", "zen") && !is(candidate, "engine", "fork")) ||
        !hex_field(stock, "revision", 40) || !is(candidate, "revision", get(stock, "revision")) ||
        !typed(rows, "array") || length(rows) != 3) return FALSE;
    for (guint i = 0; i < 4; ++i) {
        Json *file = child(files, roles[i]);
        const char *name = leaf(get(file, "name"));
        if (!string_field(file, "name", 4096) || strlen(name) <= 5 ||
            g_ascii_strcasecmp(name + strlen(name) - 5, ".gguf") || !hex_field(file, "sha256", 64)) return FALSE;
        replace(file, "name", "text", name);
        keep(file, " name sha256 ");
    }
    if (selection) {
        const char *lists[] = {"excluded", "excluded_candidate"};
        if (metric(child(selection, "rule"), "floor_mib") != 900.) return FALSE;
        for (guint i = 0; i < 2; ++i) {
            Json *array = child(selection, lists[i]);
            if (!typed(array, "array") || length(array) > 27) return FALSE;
            gboolean seen[27] = {FALSE};
            for (guint j = 0; j < length(array); ++j) {
                Json *index = item(array, j);
                if (!count(index, 26) || seen[(guint)numeric(index)]) return FALSE;
                seen[(guint)numeric(index)] = TRUE;
            }
        }
        keep(child(selection, "rule"), " floor_mib ");
        keep(selection, " excluded excluded_candidate rule ");
    }
    for (guint i = 0; i < 3; ++i) {
        Json *row = NULL;
        for (guint j = 0; j < 3; ++j) if (is(item(rows, j), "name", workloads[i])) row = item(rows, j);
        Json *a = child(row, "stock"), *b = child(row, "candidate");
        if (!hex_field(inputs, workloads[i], 64) || !count(child(row, "matched"), 5) ||
            !count(child(row, "identical_commit_groups"), 5) || !timing(a) || !timing(b)) return FALSE;
        guint matches = (guint)metric(row, "matched"), groups = (guint)metric(row, "identical_commit_groups");
        if ((matches == 5 && strcmp(get(a, "output_hash"), get(b, "output_hash"))) ||
            (groups == 5 && (metric(a, "accepted") != metric(b, "accepted") ||
                            metric(a, "proposed") != metric(b, "proposed")))) return FALSE;
        if (selection && (metric(row, "original_stock_median") <= 0 ||
                          metric(row, "original_candidate_median") <= 0)) return FALSE;
        if (groups == 5 && matches == 5) {
            double ratio = metric(b, "median") / metric(a, "median");
            if (!isfinite(ratio) || ratio <= 0) return FALSE;
            if (ratio >= 1) ++r->baseline;
        }
        if (metric(b, "median") >= 30) ++r->target;
        r->matched += matches;
        r->groups += groups;
        r->cases[i] = row;
        keep(row, selection ? " name matched identical_commit_groups stock candidate original_stock_median original_candidate_median " :
                              " name matched identical_commit_groups stock candidate ");
    }
    keep(files, " target mtp projector embedding ");
    keep(inputs, " prose code retrieval ");
    keep(settings, " kv capacity mtp policy projector embedding aux_calls_per_trial ");
    keep(stock, " revision engine ");
    keep(candidate, " revision engine ");
    keep(child(root, "stock"), " build ");
    keep(child(root, "candidate"), " build ");
    keep(root, " protocol pairs outputs_per_engine matched files inputs settings stock candidate results selection ");
    return metric(root, "matched") == r->matched;
}

static Report *parse_bench(const char *json, gsize bytes)
{
    if (!bytes || bytes > BENCH_LIMIT || !g_utf8_validate(json, (gssize)bytes, NULL)) return NULL;
    Json *root = parse_document(json, 65536);
    Report *r = g_new0(Report, 1);
    r->root = root;
    gboolean ok = FALSE;
    if (is(root, "protocol", "four-model-mtp-1") && !child(root, "mode") && !child(root, "schema_version")) {
        r->protocol = PARITY;
        ok = parity(r);
    } else if (string_field(root, "model", 4096)) {
        replace(root, "model", "text", leaf(get(root, "model")));
        if (child(root, "schema_version")) { r->protocol = NATIVE; ok = native_report(root); }
        else if (is(root, "protocol", "moon-greedy-v1")) { r->protocol = MOON; ok = diagnostic(r); }
        else { r->protocol = MATRIX; ok = matrix(r); }
    }
    if (!ok) g_clear_pointer(&r, free_report);
    return r;
}

enum { PREFILL, DECODE, PREFIX, TRIALS, WARMUP, OFFLOAD, INPUT_COUNT };
typedef struct {
    Workspace *app;
    GtkWidget *panel, *tabs, *select, *compare, *results, *message;
    GtkWidget *model, *tokens, *repeats, *native[INPUT_COUNT], *kv, *backend, *page;
    GtkWidget *cancel, *output, *save, *remove;
    GPtrArray *reports, *paths;
    GSubprocess *process;
    GString *evidence;
    char *original;
    guint tries, requested, completed, gaps;
    double delivery[GAP_LIMIT];
    gint64 start, last;
    gboolean changing, stopping;
} Comparison;

static GtkWidget *caption(const char *text, const char *style)
{
    GtkWidget *w = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(w), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(w), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_max_width_chars(GTK_LABEL(w), 40);
    return w;
}

static void line(GtkWidget *box_, const char *style, const char *format, ...) G_GNUC_PRINTF(3,4);
static void line(GtkWidget *box_, const char *style, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    char *text = g_strdup_vprintf(format, args);
    va_end(args);
    append(box_, caption(text, style));
    g_free(text);
}

static GtkWidget *section(GtkWidget *parent, const char *name)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 8, "card");
    if (name) append(group, caption(name, "eyebrow"));
    append(parent, group);
    return group;
}

static GtkWidget *details(GtkWidget *parent, const char *title)
{
    GtkWidget *toggle = gtk_expander_new(title);
    GtkWidget *content = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    gtk_widget_set_margin_top(content, 10);
    gtk_expander_set_child(GTK_EXPANDER(toggle), content);
    append(parent, toggle);
    return content;
}

static guint selected(GtkWidget *drop)
{
    return gtk_drop_down_get_selected(GTK_DROP_DOWN(drop));
}

static void clear_box(GtkWidget *box_)
{
    GtkWidget *w;
    while ((w = gtk_widget_get_first_child(box_))) gtk_box_remove(GTK_BOX(box_), w);
}

static const char *model_name(Report *r)
{
    return r->protocol == PARITY ? get(child(child(r->root, "files"), "target"), "name") : get(r->root, "model");
}

static const char *provider(const char *name)
{
    if (!*name) return "Unreported";
    if (!strcmp(name, "llama-fyodor") || !strcmp(name, "taffy")) return "Taffy";
    if (!strcmp(name, "nya")) return "Nya";
    return name;
}

static void benchmark_stat(GtkWidget *parent, const char *title, const char *value)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 3, NULL);
    append(group, caption(title, "muted"));
    append(group, caption(value, "section"));
    append(parent, group);
}

static GtkWidget *pair(GtkWidget *parent)
{
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
    gtk_box_set_homogeneous(GTK_BOX(row), TRUE);
    append(parent, row);
    return row;
}

typedef struct { double rate, max; gboolean candidate; GtkCheckButton *goal; } Bar;

static void draw_bar(GtkDrawingArea *widget, cairo_t *cr, int width, int height, gpointer data)
{
    (void)widget;
    Bar *bar = data;
    gboolean goal = gtk_check_button_get_active(bar->goal);
    double max = goal ? MAX(30., bar->max) : bar->max;
    double length_px = width * (bar->rate / max);
    cairo_set_source_rgba(cr, .46, .54, .66, .15);
    cairo_rectangle(cr, 0, 2, width, height - 4);
    cairo_fill(cr);
    if (bar->candidate) cairo_set_source_rgb(cr, .10, .57, .53);
    else cairo_set_source_rgb(cr, .33, .51, .79);
    cairo_rectangle(cr, 0, 2, length_px, height - 4);
    cairo_fill(cr);
    if (goal) {
        cairo_set_source_rgb(cr, .91, .54, .16);
        cairo_rectangle(cr, (width - 2) * (30. / max), 0, 2., height);
        cairo_fill(cr);
    }
}

static void bar(GtkWidget *panel, GtkWidget *goal, double rate, double max, guint side)
{
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    GtkWidget *tag = label(side ? "Fyodor" : "llama.cpp", "muted");
    gtk_label_set_width_chars(GTK_LABEL(tag), 10);
    append(row, tag);
    Bar *values = g_new(Bar, 1);
    *values = (Bar){rate, max, side != 0, GTK_CHECK_BUTTON(goal)};
    GtkWidget *chart = gtk_drawing_area_new();
    gtk_widget_set_hexpand(chart, TRUE);
    gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(chart), 16);
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(chart), draw_bar, values, g_free);
    g_signal_connect_object(goal, "toggled", G_CALLBACK(gtk_widget_queue_draw), chart, G_CONNECT_SWAPPED);
    append(row, chart);
    line(row, "name", "%.3f", rate);
    append(panel, row);
}

static void show_parity(Report *r, GtkWidget *parent)
{
    Json *root = r->root, *selection = child(root, "selection");
    GtkWidget *header = box(GTK_ORIENTATION_VERTICAL, 8, "hero");
    append(parent, header);
    line(header, "eyebrow", "IMPORTED   /   64K   /   %s", selection ? "VRAM SCREENED" : "ORIGINAL TRIALS");
    line(header, "section", "Fyodor vs llama.cpp");
    line(header, "muted", "%s  ·  FP16 KV  ·  65,536 inputs  ·  512 timed outputs", model_name(r));
    GtkWidget *top = pair(header), *bottom = pair(header);
    char value[32];
    g_snprintf(value, sizeof(value), "%u / 15", r->matched);
    benchmark_stat(top, "Identical sequences", value);
    g_snprintf(value, sizeof(value), "%u / 15", r->groups);
    benchmark_stat(top, "Matching MTP groups", value);
    g_snprintf(value, sizeof(value), "%u / 3", r->baseline);
    benchmark_stat(bottom, "At least as fast", value);
    g_snprintf(value, sizeof(value), "%u / 3", r->target);
    benchmark_stat(bottom, "Fyodor ≥ 30 tok/s", value);
    line(header, "type", "%s", r->target < 3 ? "30 tok/s target missed" : "Release unverified");
    GtkWidget *chart = section(parent, "MEDIAN DECODE   /   TOKENS PER SECOND");
    GtkWidget *goal = gtk_check_button_new_with_label("Mark the 30 tok/s goal");
    append(chart, goal);
    double scale = 1.;
    for (guint i = 0; i < 3; ++i)
        for (guint j = 0; j < 2; ++j)
            scale = MAX(scale, metric(child(r->cases[i], engines[j]), "median"));
    for (guint i = 0; i < 3; ++i) {
        Json *row = r->cases[i];
        double a = metric(child(row, "stock"), "median"), b = metric(child(row, "candidate"), "median");
        if (metric(row, "matched") == 5 && metric(row, "identical_commit_groups") == 5)
            line(chart, "name", "%s   ·   %.3f×", workloads[i], b / a);
        else line(chart, "name", "%s   ·   Different outputs or commit groups", workloads[i]);
        bar(chart, goal, a, scale, 0);
        bar(chart, goal, b, scale, 1);
    }
    line(chart, "muted", "Speed ratios require matching outputs and commit groups across all five trials. Imported measurements cannot verify a release.");
    GtkWidget *timings = details(parent, "Trial rates, timing and acceptance");
    if (selection)
        line(timings, "muted", "The 900 MiB free VRAM screen excluded %u llama.cpp and %u Fyodor trials.",
             length(child(selection, "excluded")), length(child(selection, "excluded_candidate")));
    for (guint i = 0; i < 3; ++i) {
        Json *row = r->cases[i];
        GtkWidget *group = section(timings, workloads[i]);
        line(group, "muted", "%s/5 sequences and %s/5 groups matched.", get(row, "matched"), get(row, "identical_commit_groups"));
        for (guint j = 0; j < 2; ++j) {
            Json *run = child(row, engines[j]);
            line(group, "name", "%s", j ? "Fyodor" : "llama.cpp");
            GString *rates = g_string_new(NULL);
            for (guint k = 0; k < 5; ++k)
                g_string_append_printf(rates, "%s%.3f", k ? ", " : "", numeric(item(child(run, "rates"), k)));
            line(group, NULL, "%s tok/s", rates->str);
            g_string_free(rates, TRUE);
            if (selection) line(group, NULL, "Original median  %.3f tok/s", metric(row, j ? "original_candidate_median" : "original_stock_median"));
            line(group, "muted", "First token %.2f s  ·  Decode %.2f s  ·  p95 gap %.2f ms\n"
                 "MTP acceptance %.1f%%  ·  Minimum overlap %.2f ms", metric(run, "ttft_s"),
                 metric(run, "decode_s"), metric(run, "p95_ms"), 100. * metric(run, "accepted") /
                 metric(run, "proposed"), metric(run, "min_overlap_ms"));
        }
    }
    GtkWidget *files = details(parent, "Four models and placement");
    line(files, NULL, "llama.cpp revision %s", get(child(child(root, "stock"), "build"), "revision"));
    line(files, "muted", "CUDA handles target attention and the MTP assistant with shared KV. Feed-forward layers, image projection and embeddings run on the CPU.");
    const char *names[] = {"Target", "MTP assistant", "Image projector", "Text embeddings"};
    for (guint i = 0; i < 4; ++i) {
        Json *file = child(child(root, "files"), roles[i]);
        line(files, "name", "%s  ·  %s", names[i], get(file, "name"));
        GtkWidget *hash = caption(get(file, "sha256"), "muted");
        gtk_label_set_selectable(GTK_LABEL(hash), TRUE);
        append(files, hash);
    }
}

static void show_matrix(Report *r, GtkWidget *parent)
{
    Json *root = r->root, *rows = child(root, "summary"), *blockers = child(root, "blockers");
    GtkWidget *header = section(parent, is(root, "mode", "fixture") ? "IMPORTED FIXTURE" : "IMPORTED HARDWARE REPORT");
    line(header, "section", "%s", get(root, "model"));
    line(header, "type", "%s", r->target ? "64K target missed" : "64K gate unverified");
    for (guint i = 0; i < length(blockers); ++i) line(header, "notice", "%s", item(blockers, i)->value);
    guint shown = 0;
    for (guint k = 0; k < 3; ++k) {
        GtkWidget *group = NULL;
        for (guint i = 0; i < length(rows); ++i) {
            Json *row = item(rows, i);
            if (!is(row, "workload", workloads[k]) || (!metric(row, "trials") && !is(row, "status", "FAIL"))) continue;
            ++shown;
            if (!group) group = section(parent, workloads[k]);
            else append(group, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL));
            const char *config = get(row, "config");
            line(group, "name", "%s  ·  %s context  ·  %s KV  ·  %s trials", provider(config),
                 metric(row, "size") ? get(row, "size") : "short", get(child(child(root, "configs"), config), "kv"),
                 get(row, "trials"));
            if (metric(row, "trials"))
                line(group, NULL, "%.2f median tok/s  ·  %.2f ms p95", metric(row, "median"), metric(row, "p95_ms"));
            if (metric(row, "peak_rss_bytes") > 0)
                line(group, "muted", "%.1f MiB peak RAM", metric(row, "peak_rss_bytes") / 1048576.);
            if (is(row, "status", "FAIL")) line(group, "type", "Failed  ·  %s", get(row, "reason"));
        }
    }
    if (!shown) line(header, "muted", "No completed trials.");
}

static void show_diagnostic(Report *r, GtkWidget *parent)
{
    Json *root = r->root, *trials = child(root, "attempts"), *first = item(trials, 0);
    GtkWidget *panel = section(parent, r->local ? "LOCAL DECODE" : "IMPORTED DIAGNOSTIC");
    line(panel, "section", "%s", get(root, "model"));
    line(panel, "type", "%s  ·  %u / %s trials  ·  %s tokens requested",
         get(root, "status"), length(trials), get(root, "repetitions"), get(root, "max_tokens"));
    if (!first) return;
    line(panel, "muted", "%s  ·  %s  ·  %s  ·  %s KV  ·  %s input tokens", provider(get(first, "engine")),
         get(first, "compute"), get(first, "execution"), get(first, "kv_type"), get(first, "prompt_tokens"));
    if (r->rate > 0) line(panel, "metric", "%.2f tok/s", r->rate);
    if (r->rate > 0) line(panel, "muted", "Median decode  ·  Standard deviation %.2f tok/s", r->deviation);
    if (r->first >= 0) line(panel, NULL, "First token  %.2f ms", r->first);
    if (r->p95 >= 0) line(panel, NULL, "p95 delivery gap  %.2f ms", r->p95);
    else line(panel, "muted", "Too few text updates to measure delivery gaps.");
    if (child(first, "device_kv_bytes") || child(first, "host_kv_bytes"))
        line(panel, NULL, "KV allocation  %.2f MiB",
             (MAX(0., metric(first, "device_kv_bytes")) + MAX(0., metric(first, "host_kv_bytes"))) / 1048576.);
    GtkWidget *group = details(parent, "Individual trials");
    for (guint i = 0; i < length(trials); ++i) {
        Json *trial = item(trials, i);
        line(group, "name", "Trial %u  ·  %.2f tok/s", i + 1, metric(trial, "rate"));
        line(group, "muted", "%s outputs  ·  %s timed  ·  %.2f ms decode  ·  %.2f ms total",
             get(trial, "generated_tokens"), get(trial, "decode_tokens"), metric(trial, "decode_ms"), metric(trial, "wall_ms"));
    }
}

static void show_native(Report *r, GtkWidget *parent)
{
    Json *root = r->root, *memory = child(root, "device_memory_after"), *rows = child(root, "results");
    GtkWidget *panel = section(parent, r->local ? "LOCAL FYODOR-BENCH" : "IMPORTED FYODOR-BENCH");
    line(panel, "section", "%s", get(root, "model"));
    line(panel, "name", "%s  ·  %s  ·  %s KV", get(root, "backend"),
         provider(get(root, child(root, "execution") ? "execution" : "engine")), child(root, "kv_type") ? get(root, "kv_type") : "f32");
    if (*get(root, "machine")) line(panel, "muted", "%s", get(root, "machine"));
    const char *batch = get(root, child(root, "prefill_batch") ? "prefill_batch" : "batch");
    line(panel, "muted", "Batch %s  ·  %s repetitions  ·  %s", *batch ? batch : "—",
         child(root, "repetitions") ? get(root, "repetitions") : "—", provider(get(root, "prefill_implementation")));
    double weights = memory ? metric(memory, "weights_bytes") : metric(root, "device_weights_bytes");
    double cache = memory ? metric(memory, "kv_bytes") : metric(root, "device_kv_bytes");
    double scratch = memory ? metric(memory, "scratch_bytes") : metric(root, "device_scratch_bytes");
    if (weights >= 0 && cache >= 0 && scratch >= 0)
        line(panel, "muted", "Device MiB  ·  Weights %.1f  ·  KV %.1f  ·  Scratch %.1f",
             weights / 1048576., cache / 1048576., scratch / 1048576.);
    if (!length(rows)) line(panel, "muted", "No completed workloads.");
    for (guint i = 0; i < length(rows); ++i) {
        Json *row = item(rows, i);
        append(panel, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL));
        line(panel, "name", "%s  ·  %.0f prefix tokens", get(row, "test"), MAX(0., metric(row, "prefix_tokens")));
        line(panel, NULL, "%.2f tokens/s  ± %.2f  ·  %.3f ms/token", metric(row, "tokens_per_second"),
             metric(row, "stddev"), metric(row, "ms_per_token"));
    }
}

static void compare_reports(Report *r, Report *base, GtkWidget *parent)
{
    GtkWidget *box_ = section(parent, "COMPARISON");
    line(box_, "name", "%s vs %s", model_name(r), model_name(base));
    if (r->protocol != base->protocol || r->protocol == MATRIX || r->protocol == PARITY) {
        line(box_, "muted", "These reports need separate review. Each audit includes its own comparisons.");
        return;
    }
    Json *a = base->root, *b = r->root;
    if (strcmp(model_name(r), model_name(base))) line(box_, "muted", "Different models");
    if (r->protocol == MOON) {
        if (!r->rate || !base->rate) {
            line(box_, "muted", "Incomplete trials. Only finished diagnostics have comparable medians.");
            return;
        }
        if (metric(a, "max_tokens") != metric(b, "max_tokens") ||
            !same_path(item(child(a, "attempts"), 0), item(child(b, "attempts"), 0)))
            line(box_, "muted", "Different workloads or execution settings");
        line(box_, NULL, "%.2f vs %.2f tok/s", r->rate, base->rate);
        if (r->p95 >= 0 && base->p95 >= 0) line(box_, NULL, "%.2f vs %.2f ms p95 delivery", r->p95, base->p95);
    } else {
        if (strcmp(get(a, "backend"), get(b, "backend")) || strcmp(get(a, "machine"), get(b, "machine")))
            line(box_, "muted", "Different hardware or providers");
        if (strcmp(get(a, "kv_type"), get(b, "kv_type"))) line(box_, "muted", "Different KV precision");
        Json *first = child(a, "results"), *second = child(b, "results");
        guint matched = 0;
        gboolean used[MAX_WORKLOADS] = {FALSE};
        for (guint i = 0; i < length(second); ++i) {
            Json *test = item(second, i);
            for (guint j = 0; j < length(first); ++j) {
                Json *ref = item(first, j);
                if (used[j] || strcmp(get(test, "test"), get(ref, "test")) ||
                    MAX(0., metric(test, "prefix_tokens")) != MAX(0., metric(ref, "prefix_tokens"))) continue;
                ++matched;
                used[j] = TRUE;
                double rate = metric(test, "tokens_per_second"), old = metric(ref, "tokens_per_second");
                line(box_, "name", "%s  ·  %.2f vs %.2f tok/s", get(test, "test"), rate, old);
                if (old > 0 && isfinite(100. * (rate / old - 1.)))
                    line(box_, "type", "%+.1f%% throughput", 100. * (rate / old - 1.));
                break;
            }
        }
        if (!matched) line(box_, "muted", "No matching workload and prefix lengths.");
    }
    line(box_, "muted", "Model identity and hardware are unverified.");
}

static void status(Comparison *c, const char *text)
{
    gtk_label_set_text(GTK_LABEL(c->message), text);
}

static void render(Comparison *c)
{
    clear_box(c->results);
    guint index = selected(c->select), other = selected(c->compare);
    gboolean any = index < c->reports->len;
    gtk_widget_set_visible(gtk_widget_get_parent(c->select), any);
    gtk_widget_set_visible(gtk_widget_get_parent(c->compare), any && c->reports->len >= 2);
    gtk_widget_set_sensitive(c->save, any);
    gtk_widget_set_sensitive(c->remove, any);
    if (!any) {
        line(c->results, "section", "No reports yet");
        line(c->results, "muted", "Run Decode or Native, or import a JSON report. You can compare two runs and inspect hardware matrices or four-model comparisons.");
        return;
    }
    Report *r = c->reports->pdata[index];
    if (other && other <= c->reports->len && index != other - 1)
        compare_reports(r, c->reports->pdata[other - 1], c->results);
    switch (r->protocol) {
    case PARITY: show_parity(r, c->results); break;
    case MOON: show_diagnostic(r, c->results); break;
    case MATRIX: show_matrix(r, c->results); break;
    case NATIVE: show_native(r, c->results); break;
    }
    GString *json = g_string_new(NULL);
    write_json(json, r->root);
    GtkWidget *raw = details(c->results, "Export preview");
    GtkWidget *text = text_view("console");
    gtk_text_view_set_editable(GTK_TEXT_VIEW(text), FALSE);
    set_contents(text, json->str);
    GtkWidget *view = scroll(text);
    gtk_widget_set_size_request(view, -1, 170);
    append(raw, view);
    g_string_free(json, TRUE);
}

static void select_report(GtkWidget *widget, GParamSpec *pspec, Comparison *c)
{
    (void)pspec;
    if (c->changing) return;
    if (widget == c->select && selected(c->compare) == selected(c->select) + 1) {
        c->changing = TRUE;
        gtk_drop_down_set_selected(GTK_DROP_DOWN(c->compare), 0);
        c->changing = FALSE;
    }
    render(c);
}

static void update_reports(Comparison *c)
{
    c->changing = TRUE;
    GtkStringList *names = gtk_string_list_new(NULL), *reference = gtk_string_list_new(NULL);
    gtk_string_list_append(reference, "No comparison");
    const char *types[] = {"Native", "Moon", "Matrix", "Parity"};
    for (guint i = 0; i < c->reports->len; ++i) {
        Report *r = c->reports->pdata[i];
        const char *name = model_name(r);
        char *title = g_strdup_printf("%u  ·  %s  ·  %s", i + 1, types[r->protocol], name);
        gtk_string_list_append(names, title);
        gtk_string_list_append(reference, title);
        g_free(title);
    }
    gtk_drop_down_set_model(GTK_DROP_DOWN(c->select), G_LIST_MODEL(names));
    gtk_drop_down_set_model(GTK_DROP_DOWN(c->compare), G_LIST_MODEL(reference));
    g_object_unref(names);
    g_object_unref(reference);
    gboolean compare = FALSE;
    if (c->reports->len >= 2) {
        Report *a = c->reports->pdata[0], *b = c->reports->pdata[1];
        compare = a->protocol == b->protocol && (a->protocol == MOON || a->protocol == NATIVE);
    }
    if (c->reports->len) gtk_drop_down_set_selected(GTK_DROP_DOWN(c->select), 0);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(c->compare), compare ? 2 : 0);
    c->changing = FALSE;
    render(c);
}

static void add_report(Comparison *c, Report *r, gboolean local)
{
    r->local = local;
    g_ptr_array_insert(c->reports, 0, r);
    if (c->reports->len > MAX_REPORTS) g_ptr_array_remove_index(c->reports, MAX_REPORTS);
    update_reports(c);
    gtk_stack_set_visible_child_name(GTK_STACK(c->tabs), "reports");
}

static void remove_report(GtkWidget *widget, Comparison *c)
{
    (void)widget;
    guint index = selected(c->select);
    if (index < c->reports->len) g_ptr_array_remove_index(c->reports, index);
    update_reports(c);
    status(c, "Removed from this window.");
}

static void import_file(Comparison *c, GFile *file)
{
    GFileInputStream *input = g_file_query_file_type(file, G_FILE_QUERY_INFO_NONE, NULL) == G_FILE_TYPE_REGULAR
                            ? g_file_read(file, NULL, NULL) : NULL;
    char *json = g_malloc(BENCH_LIMIT + 2);
    gsize bytes = 0;
    Report *report = NULL;
    if (input && g_input_stream_read_all(G_INPUT_STREAM(input), json, BENCH_LIMIT + 1, &bytes, NULL, NULL)) {
        json[bytes] = '\0';
        report = parse_bench(json, bytes);
    }
    g_clear_object(&input);
    g_free(json);
    if (report) {
        add_report(c, report, FALSE);
        status(c, "Imported measurements. Hardware and model identity are unverified.");
    } else status(c, "Invalid or inconsistent report. Choose a supported UTF-8 JSON file up to 1 MiB.");
}

static void export_file(Comparison *c, GFile *file)
{
    guint index = selected(c->select);
    if (index >= c->reports->len) return;
    Report *r = c->reports->pdata[index];
    GString *json = g_string_new(NULL);
    write_json(json, r->root);
    GFileOutputStream *output = json->len <= BENCH_LIMIT ? g_file_create(file, G_FILE_CREATE_PRIVATE, NULL, NULL) : NULL;
    gboolean ok = output && g_output_stream_write_all(G_OUTPUT_STREAM(output), json->str, json->len, NULL, NULL, NULL);
    if (output && !g_output_stream_close(G_OUTPUT_STREAM(output), NULL, NULL)) ok = FALSE;
    if (output && !ok) g_file_delete(file, NULL, NULL);
    status(c, ok ? "Exported benchmark report." : "Export failed. Choose a writable new filename.");
    g_string_free(json, TRUE);
    g_clear_object(&output);
}

static void file_chosen(GtkNativeDialog *dialog, int response, Comparison *c)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        GFile *file = gtk_file_chooser_get_file(GTK_FILE_CHOOSER(dialog));
        if (!file || !g_file_is_native(file)) status(c, "Choose a local file.");
        else if (g_object_get_data(G_OBJECT(dialog), "save")) export_file(c, file);
        else import_file(c, file);
        g_clear_object(&file);
    }
    gtk_native_dialog_destroy(dialog);
    g_object_unref(dialog);
}

static void file_dialog(GtkWidget *widget, Comparison *c)
{
    gboolean save = widget == c->save;
    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(save ? "Export benchmark report" : "Import benchmark report",
        c->app->window, save ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN,
        save ? "Export" : "Import", "Cancel");
    if (save) gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(dialog), "fyodor-benchmark.json");
    g_object_set_data(G_OBJECT(dialog), "save", GINT_TO_POINTER(save));
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);
    g_signal_connect(dialog, "response", G_CALLBACK(file_chosen), c);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

static Comparison *comparison(Workspace *app)
{
    return app->window ? g_object_get_data(G_OBJECT(app->window), "fyodor-comparison") : NULL;
}

gboolean comparison_busy(Workspace *app)
{
    Comparison *c = comparison(app);
    return c && (c->process || c->evidence);
}

static void update_controls(Comparison *c)
{
    gboolean running = comparison_busy(c->app);
    gtk_widget_set_sensitive(c->model, !running);
    gtk_widget_set_sensitive(c->tabs, !running);
    gtk_widget_set_visible(c->cancel, running);
    gtk_widget_set_sensitive(c->cancel, !c->stopping);
    runtime_changed(c->app);
}

void comparison_stop(Workspace *app)
{
    Comparison *c = comparison(app);
    if (!comparison_busy(app) || c->stopping) return;
    c->stopping = TRUE;
    status(c, "Stopping benchmark…");
    if (c->process) g_subprocess_force_exit(c->process);
    else if (app->run) cancel_generation(app);
    update_controls(c);
}

static void stop_clicked(GtkWidget *widget, Comparison *c)
{
    (void)widget;
    comparison_stop(c->app);
}

static const char *model_path(Comparison *c)
{
    guint index = selected(c->model);
    if (!index) return c->app->model_path;
    if (index > c->paths->len) return NULL;
    const char *path = c->paths->pdata[index - 1];
    for (size_t i = 0; i < c->app->models.count; ++i) {
        const nya_model *m = &c->app->models.models[i];
        if (m->generation_supported && !strcmp(path, m->path)) return path;
    }
    return NULL;
}

static void list_models(GtkWidget *widget, Comparison *c)
{
    (void)widget;
    Workspace *app = c->app;
    if (app->run || app->loading || comparison_busy(app)) return;
    const char *previous = model_path(c);
    char *chosen = selected(c->model) ? g_strdup(previous) : NULL;
    guint selection = 0;
    GtkStringList *names = gtk_string_list_new(NULL);
    g_ptr_array_set_size(c->paths, 0);
    gtk_string_list_append(names, "Active model");
    for (size_t i = 0; i < app->models.count; ++i) {
        const nya_model *m = &app->models.models[i];
        if (!m->generation_supported) continue;
        g_ptr_array_add(c->paths, g_strdup(m->path));
        if (!g_strcmp0(chosen, m->path)) selection = c->paths->len;
        const char *name = leaf(m->path);
        char *title = g_strdup_printf("#%" G_GUINT64_FORMAT "  %s", (guint64)m->id, name);
        gtk_string_list_append(names, title);
        g_free(title);
    }
    gtk_drop_down_set_model(GTK_DROP_DOWN(c->model), G_LIST_MODEL(names));
    gtk_drop_down_set_selected(GTK_DROP_DOWN(c->model), selection);
    g_object_unref(names);
    g_free(chosen);
}

/* A Moon trial uses the same local engine and KV configuration as the rest
 * of the app. Text updates are timed at the actual GTK delivery boundary. */
static void delivered(GtkTextBuffer *buffer, GtkTextIter *position, const char *text, int bytes, Comparison *c)
{
    (void)buffer;
    (void)position;
    (void)text;
    if (!c->evidence || !bytes) return;
    gint64 now = g_get_monotonic_time();
    if (c->last && c->gaps < GAP_LIMIT) c->delivery[c->gaps++] = (double)(now - c->last) / 1000.;
    c->last = now;
}

static void finish_moon(Comparison *c, const char *state, const char *reason)
{
    Workspace *app = c->app;
    g_free(app->model_path);
    app->model_path = g_steal_pointer(&c->original);
    g_string_append_printf(c->evidence, "],\"status\":\"%s\"}", state);
    Report *r = parse_bench(c->evidence->str, c->evidence->len);
    g_string_free(c->evidence, TRUE);
    c->evidence = NULL;
    c->stopping = FALSE;
    if (r) add_report(c, r, TRUE);
    status(c, r ? reason : "The diagnostic returned inconsistent measurements.");
    update_controls(c);
}

static void next_trial(Comparison *c);

static void measured(Workspace *app, gboolean ok, const char *message)
{
    Comparison *c = comparison(app);
    if (c->stopping || app->closing || (!ok && !strcmp(message, "Stopped"))) {
        finish_moon(c, "Cancelled", "Benchmark cancelled. Completed trials were retained.");
        return;
    }
    if (!ok) { finish_moon(c, "Failed", message); return; }
    nya_generation_metrics m = app->metrics;
    if (!m.decode_tokens || !isfinite(m.decode_ms) || m.decode_ms <= 0.) {
        finish_moon(c, "Failed", "No timed continuation. The model may have stopped early.");
        return;
    }
    GString *out = c->evidence;
    if (c->completed) g_string_append_c(out, ',');
    g_string_append_printf(out, "{\"prompt_tokens\":%zu,\"generated_tokens\":%zu,\"decode_tokens\":%zu,"
                           "\"decode_ms\":", app->prompt_tokens, app->generated_tokens, m.decode_tokens);
    decimal(out, m.decode_ms);
    g_string_append(out, ",\"wall_ms\":");
    decimal(out, (double)(g_get_monotonic_time() - c->start) / 1000.);
    g_string_append(out, ",\"delivery_gaps_ms\":[");
    for (guint i = 0; i < c->gaps; ++i) {
        if (i) g_string_append_c(out, ',');
        decimal(out, c->delivery[i]);
    }
    g_string_append_c(out, ']');
    const char *fields[] = {m.compute, m.engine, m.execution, m.kv_type};
    for (guint j = 0; j < G_N_ELEMENTS(identity); ++j) {
        if (!token_label(fields[j])) continue;
        g_string_append_printf(out, ",\"%s\":", identity[j]);
        quote(out, fields[j]);
    }
    double values[] = {m.ttft_ms, m.prompt_ms, (double)m.page_size, (double)m.paged_attention_calls,
                       (double)m.host_kv_bytes, (double)m.device_kv_bytes, (double)m.device_weights_bytes,
                       (double)m.device_scratch_bytes, (double)m.verification_batches};
    for (guint j = 0; j < G_N_ELEMENTS(telemetry); ++j) {
        if (!isfinite(values[j]) || values[j] < 0) continue;
        g_string_append_printf(out, ",\"%s\":", telemetry[j]);
        decimal(out, values[j]);
    }
    g_string_append_c(out, '}');
    ++c->completed;
    if (m.requested_engine && g_strcmp0(m.requested_engine, m.engine)) {
        finish_moon(c, "Failed", "The requested engine did not run. Trial retained.");
        return;
    }
    if (app->generated_tokens != c->requested || m.decode_tokens != c->requested - 1) {
        finish_moon(c, "Failed", "Generation stopped early. Partial trial retained.");
        return;
    }
    if (c->completed > 1) {
        char *partial = g_strconcat(out->str, "]}", NULL);
        Json *doc = parse_document(partial, 4096), *trials = child(doc, "attempts");
        gboolean consistent = trials && same_path(item(trials, 0), item(trials, c->completed - 1));
        json_free(doc);
        g_free(partial);
        if (!consistent) {
            finish_moon(c, "Failed", "The execution path changed between trials.");
            return;
        }
    }
    if (c->completed == c->tries) finish_moon(c, "Measured", "Local diagnostic complete. Release gate unverified.");
    else next_trial(c);
}

static void next_trial(Comparison *c)
{
    nya_generation_request request = {
        .prompt = "Explain in detail why the Moon appears to change shape during the month. Use examples.\n\n"
                  "Answer: The Moon appears to change shape because",
        .temperature = 0, .top_p = 1, .top_k = 0, .seed = 42, .max_tokens = c->requested
    };
    char *progress = g_strdup_printf("Trial %u of %u  ·  Waiting for output…", c->completed + 1, c->tries);
    status(c, progress);
    g_free(progress);
    c->gaps = 0;
    c->last = 0;
    c->start = g_get_monotonic_time();
    if (!run_configured(c->app, &request, c->output, measured))
        finish_moon(c, "Failed", "Could not start generation. Check the model and inference settings.");
}

static gboolean ready(Comparison *c)
{
    if (c->app->run || c->app->loading || c->app->closing || comparison_busy(c->app)) {
        status(c, "Wait for the current local request.");
        return FALSE;
    }
    if (!model_path(c)) {
        status(c, "Select a local text model in Models first.");
        return FALSE;
    }
    return TRUE;
}

static void start_moon(GtkWidget *widget, Comparison *c)
{
    (void)widget;
    if (!ready(c)) return;
    c->completed = 0;
    c->tries = 1 + selected(c->repeats) * 2;
    c->requested = 16u << selected(c->tokens);
    char *path = g_strdup(model_path(c));
    c->original = c->app->model_path;
    c->app->model_path = path;
    c->evidence = g_string_new("{\"protocol\":\"moon-greedy-v1\",\"model\":");
    quote(c->evidence, leaf(path));
    g_string_append_printf(c->evidence, ",\"repetitions\":%u,\"max_tokens\":%u,\"attempts\":[", c->tries, c->requested);
    update_controls(c);
    next_trial(c);
}

static void native_done(GObject *object, GAsyncResult *result, gpointer data)
{
    Comparison *c = data;
    GError *error = NULL;
    char *out = NULL, *err = NULL;
    gboolean ok = g_subprocess_communicate_utf8_finish(G_SUBPROCESS(object), result, &out, &err, &error) &&
                  g_subprocess_get_successful(c->process);
    Report *report = ok && out && !c->stopping ? parse_bench(out, strlen(out)) : NULL;
    if (report && report->protocol == NATIVE) {
        add_report(c, report, TRUE);
        status(c, "Local fyodor-bench run complete.");
    } else {
        free_report(report);
        status(c, c->stopping ? "Native benchmark cancelled." : error ? error->message :
               err && *err ? g_strstrip(err) : "No valid measurement returned.");
    }
    g_free(out);
    g_free(err);
    g_clear_error(&error);
    g_clear_object(&c->process);
    c->stopping = FALSE;
    update_controls(c);
}

static const char *const kv_types[] = {"f32", "f16", "q8_0", "q4_0", "turboquant3", "turboquant4", NULL};
static const char *const pages[] = {"0", "16", "32", "64", NULL};
static const char *const input_names[] = {"Prefill tokens", "Decode tokens", "Prefix tokens", "Repetitions", "Warmups", "GPU FFN layers"};

static void start_native(GtkWidget *widget, Comparison *c)
{
    (void)widget;
    if (!ready(c)) return;
    const char *bin = c->app->bench;
    if (!bin || !g_path_is_absolute(bin)) {
        status(c, "Install fyodor-bench alongside the desktop app.");
        return;
    }
    const char *values[INPUT_COUNT];
    const guint max[] = {1048576, 1048576, 1048576, 1000, 1000, 4096};
    guint64 nums[INPUT_COUNT];
    for (guint i = 0; i < INPUT_COUNT; ++i) {
        values[i] = gtk_editable_get_text(GTK_EDITABLE(c->native[i]));
        if (!g_ascii_string_to_unsigned(values[i], 10, i == TRIALS ? 1 : 0, max[i], &nums[i], NULL)) {
            char *issue = g_strdup_printf("%s must be between %d and %u.", input_names[i], i == TRIALS ? 1 : 0, max[i]);
            status(c, issue);
            g_free(issue);
            return;
        }
    }
    if (!nums[PREFILL] && !nums[DECODE]) { status(c, "Choose prefill or decode tokens."); return; }
    GtkStringObject *item = gtk_drop_down_get_selected_item(GTK_DROP_DOWN(c->backend));
    if (!item) { status(c, "Select a benchmark backend."); return; }
    const char *backend = gtk_string_object_get_string(item);
    gboolean cpu = !strcmp(backend, "cpu");
    if (nums[OFFLOAD] && !cpu) { status(c, "Select CPU for GPU FFN offload."); return; }
    if (selected(c->page) && (!cpu || selected(c->kv))) {
        status(c, "Paged KV requires CPU and f32.");
        return;
    }
    /* The imported documents can never supply a path or command. */
    const char *args[] = {bin, "-m", model_path(c), "-b", backend,
        "-p", values[PREFILL], "-n", values[DECODE], "-r", values[TRIALS], "--warmup", values[WARMUP],
        "--context", values[PREFIX], "--gpu-ffn-layers", values[OFFLOAD], "--page-size", pages[selected(c->page)],
        "--kv-type", kv_types[selected(c->kv)], "--json", NULL};
    GError *error = NULL;
    c->process = g_subprocess_newv(args, G_SUBPROCESS_FLAGS_STDOUT_PIPE | G_SUBPROCESS_FLAGS_STDERR_PIPE, &error);
    if (!c->process) { status(c, error->message); g_error_free(error); return; }
    status(c, "Measuring local prefill and decode…");
    g_subprocess_communicate_utf8_async(c->process, NULL, NULL, native_done, c);
    update_controls(c);
}

/* The quantization suffix often distinguishes two files with the same prefix. */
static GtkWidget *file_choice(void)
{
    GtkWidget *drop = gtk_drop_down_new(NULL, NULL);
    fit_string_dropdown(drop, 48);
    return drop;
}

/* Three columns on a full desktop, then wrap to the available page width. */
static GtkFlowBox *fields(GtkWidget *page)
{
    GtkWidget *flow = gtk_flow_box_new();
    GtkFlowBox *grid = GTK_FLOW_BOX(flow);
    gtk_flow_box_set_selection_mode(grid, GTK_SELECTION_NONE);
    gtk_flow_box_set_homogeneous(grid, TRUE);
    gtk_flow_box_set_min_children_per_line(grid, 1);
    gtk_flow_box_set_max_children_per_line(grid, 3);
    gtk_flow_box_set_column_spacing(grid, 8);
    gtk_flow_box_set_row_spacing(grid, 6);
    append(page, flow);
    return grid;
}

static GtkWidget *input(const char *title, GtkWidget *widget)
{
    GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 5, NULL);
    GtkWidget *name = caption(title, "name");
    gtk_label_set_mnemonic_widget(GTK_LABEL(name), widget);
    append(group, name);
    append(group, widget);
    return group;
}

static GtkWidget *action(const char *name, const char *style, GCallback cb, Comparison *c)
{
    GtkWidget *w = button(name, style, NULL, c->app);
    g_signal_connect(w, "clicked", cb, c);
    return w;
}

static GtkWidget *decode_page(Comparison *c)
{
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    line(page, "section", "Local decode");
    line(page, "muted", "Fixed Moon prompt  ·  Greedy  ·  Seed 42");
    const char *tokens[] = {"16", "32", "64", "128", NULL};
    const char *trials[] = {"1", "3", "5", NULL};
    GtkFlowBox *grid = fields(page);
    gtk_flow_box_insert(grid, input("Output tokens", c->tokens = gtk_drop_down_new_from_strings(tokens)), -1);
    gtk_flow_box_insert(grid, input("Trials", c->repeats = gtk_drop_down_new_from_strings(trials)), -1);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(c->tokens), 1);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(c->repeats), 1);
    GtkWidget *run = action("Run diagnostic", "primary", G_CALLBACK(start_moon), c);
    gtk_widget_set_valign(run, GTK_ALIGN_END);
    gtk_flow_box_insert(grid, run, -1);
    line(details(page, "How timing works"), "muted",
        "Decode timing starts after the first token. Delivery gaps measure text updates in this window.");
    return page;
}

static GtkWidget *native_page(Comparison *c)
{
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    line(page, "section", "Prefill and decode");
    line(page, "muted", "Run fyodor-bench in a separate process. It loads its own model and allocates its own memory.");
    GtkFlowBox *options = fields(page);
    /* Reports from other platforms still import even if this build cannot
     * execute the same provider locally. */
    const char *available[G_N_ELEMENTS(backends)] = {NULL};
    const char *initial = c->app->device ? c->app->device : g_getenv("NYA_COMPUTE");
    guint n = 0, current = 0;
    for (guint i = 0; backends[i]; ++i) {
        if (!nya_compute_backend_compiled(backends[i])) continue;
        if (!g_strcmp0(backends[i], initial)) current = n;
        available[n++] = backends[i];
    }
    gtk_flow_box_insert(options, input("Backend", c->backend = gtk_drop_down_new_from_strings(available)), -1);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(c->backend), current);
    gtk_flow_box_insert(options, input("KV type", c->kv = gtk_drop_down_new_from_strings(kv_types)), -1);
    gtk_flow_box_insert(options, input("Page size", c->page = gtk_drop_down_new_from_strings(pages)), -1);
    gtk_widget_set_tooltip_text(c->page, "Choose 0 for a contiguous KV cache.");
    const char *defaults[] = {"512", "128", "0", "5", "1", "0"};
    for (guint i = 0; i < INPUT_COUNT; ++i) {
        GtkWidget *w = c->native[i] = gtk_entry_new();
        gtk_editable_set_width_chars(GTK_EDITABLE(w), 4);
        gtk_widget_add_css_class(w, "search");
        gtk_entry_set_input_purpose(GTK_ENTRY(w), GTK_INPUT_PURPOSE_DIGITS);
        gtk_editable_set_text(GTK_EDITABLE(w), defaults[i]);
        gtk_flow_box_insert(options, input(input_names[i], w), -1);
    }
    GtkWidget *run = action("Run fyodor-bench", "primary", G_CALLBACK(start_native), c);
    gtk_widget_set_halign(run, GTK_ALIGN_END);
    append(page, run);
    return page;
}

static GtkWidget *reports_page(Comparison *c)
{
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    append(row, action("Import", NULL, G_CALLBACK(file_dialog), c));
    append(row, c->save = action("Export", NULL, G_CALLBACK(file_dialog), c));
    append(row, c->remove = action("Remove", "flat", G_CALLBACK(remove_report), c));
    append(page, row);
    append(page, input("Report", c->select = file_choice()));
    append(page, input("Compare with", c->compare = file_choice()));
    g_signal_connect(c->select, "notify::selected", G_CALLBACK(select_report), c);
    g_signal_connect(c->compare, "notify::selected", G_CALLBACK(select_report), c);
    append(page, c->results = box(GTK_ORIENTATION_VERTICAL, 10, NULL));
    update_reports(c);
    return page;
}

static void page_changed(GtkWidget *widget, GParamSpec *spec, Comparison *c)
{
    (void)widget;
    (void)spec;
    gboolean reports = !strcmp(gtk_stack_get_visible_child_name(GTK_STACK(c->tabs)), "reports");
    gtk_widget_set_visible(gtk_widget_get_parent(c->model), !reports);
    gtk_box_reorder_child_after(GTK_BOX(gtk_widget_get_parent(c->tabs)), c->message, reports ? NULL : c->tabs);
    if (!comparison_busy(c->app) && !c->changing)
        status(c, reports ? "This window keeps the last 12 reports. Export any you want to save." :
               "Choose a model and run a local benchmark.");
}

static void free_comparison(gpointer data)
{
    Comparison *c = data;
    g_ptr_array_unref(c->reports);
    g_ptr_array_unref(c->paths);
    g_free(c);
}

GtkWidget *build_comparison(Workspace *app)
{
    Comparison *c = g_new0(Comparison, 1);
    c->app = app;
    g_object_set_data_full(G_OBJECT(app->window), "fyodor-comparison", c, free_comparison);
    c->reports = g_ptr_array_new_with_free_func(free_report);
    c->paths = g_ptr_array_new_with_free_func(g_free);
    c->panel = box(GTK_ORIENTATION_VERTICAL, 12, NULL);
    c->tabs = gtk_stack_new();
    gtk_stack_set_vhomogeneous(GTK_STACK(c->tabs), FALSE);
    GtkWidget *switcher = gtk_stack_switcher_new();
    gtk_widget_add_css_class(switcher, "tabs");
    gtk_stack_switcher_set_stack(GTK_STACK_SWITCHER(switcher), GTK_STACK(c->tabs));
    append(c->panel, switcher);
    GtkWidget *form = section(c->panel, NULL);
    GtkWidget *models = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    c->model = file_choice();
    gtk_widget_set_hexpand(c->model, TRUE);
    append(models, c->model);
    append(models, action("Refresh", "flat", G_CALLBACK(list_models), c));
    append(form, models);
    c->message = caption("Choose a model and run a local benchmark.", "muted");
    gtk_stack_add_titled(GTK_STACK(c->tabs), decode_page(c), "decode", "Decode");
    gtk_stack_add_titled(GTK_STACK(c->tabs), native_page(c), "native", "Native");
    gtk_stack_add_titled(GTK_STACK(c->tabs), reports_page(c), "reports", "Reports");
    g_signal_connect(c->tabs, "notify::visible-child-name", G_CALLBACK(page_changed), c);
    append(form, c->tabs);
    append(form, c->message);
    append(form, c->cancel = action("Cancel run", NULL, G_CALLBACK(stop_clicked), c));
    gtk_widget_set_visible(c->cancel, FALSE);
    append(form, c->output = text_view(NULL));
    gtk_widget_set_visible(c->output, FALSE);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(c->output)), "insert-text", G_CALLBACK(delivered), c);
    g_signal_connect(c->panel, "map", G_CALLBACK(list_models), c);
    list_models(NULL, c);
    return c->panel;
}

/* Exercise strict import and normalized re-export without a model, GPU or
 * workspace writes. Test fixtures never enter the report history. */
static gboolean audit_test(void)
{
    const char *hash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    GString *data = g_string_new("{\"protocol\":\"four-model-mtp-1\",\"pairs\":15,\"outputs_per_engine\":7680,"
        "\"matched\":15,\"settings\":{\"kv\":\"f16\",\"capacity\":66304,\"mtp\":\"shared-kv-cuda\","
        "\"policy\":\"host-ffn\",\"projector\":\"cpu\",\"embedding\":\"cpu\",\"aux_calls_per_trial\":1},"
        "\"stock\":{\"build\":{\"engine\":\"stock\",\"revision\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}},"
        "\"candidate\":{\"build\":{\"engine\":\"zen\",\"revision\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}},"
        "\"files\":{");
    for (guint i = 0; i < 4; ++i)
        g_string_append_printf(data, "%s\"%s\":{\"name\":\"/private/test.gguf\",\"sha256\":\"%s\"}", i ? "," : "", roles[i], hash);
    g_string_append(data, "},\"inputs\":{");
    for (guint i = 0; i < 3; ++i)
        g_string_append_printf(data, "%s\"%s\":\"%s\"", i ? "," : "", workloads[i], hash);
    g_string_append(data, "},\"results\":[");
    for (guint i = 0; i < 3; ++i) {
        g_string_append_printf(data, "%s{\"name\":\"%s\",\"matched\":5,\"identical_commit_groups\":5", i ? "," : "", workloads[i]);
        for (guint j = 0; j < 2; ++j)
            g_string_append_printf(data, ",\"%s\":{\"median\":4,\"rates\":[6,5,4,3,2],\"output_hash\":\"%s\","
                "\"ttft_s\":2,\"decode_s\":128,\"min_overlap_ms\":3,\"proposed\":5,\"accepted\":4,\"p95_ms\":1}",
                engines[j], hash);
        g_string_append_c(data, '}');
    }
    g_string_append(data, "]}");
    Report *r = parse_bench(data->str, data->len);
    gboolean ok = r && r->baseline == 3 && !r->target && r->matched == 15 && !strcmp(model_name(r), "test.gguf");
    free_report(r);
    char *median = strstr(data->str, "\"median\":4");
    if (median) median[9] = '8';
    r = parse_bench(data->str, data->len);
    ok = ok && !r;
    free_report(r);
    g_string_free(data, TRUE);
    return ok;
}

gboolean comparison_test(Workspace *app)
{
    if (!app->testing || !audit_test()) return FALSE;
    const char native[] = "{\"schema_version\":1,\"model\":\"fixture\",\"backend\":\"cpu\","
        "\"device_memory_after\":{\"weights_bytes\":1,\"kv_bytes\":2,\"scratch_bytes\":3},"
        "\"results\":[{\"test\":\"pp4\",\"tokens_per_second\":1,\"ms_per_token\":1000,\"stddev\":0}]}";
    const char invalid[] = "{\"schema_version\":1,\"model\":\"fixture\",\"backend\":\"cpu\","
        "\"results\":[{\"test\":\"pp4\",\"tokens_per_second\":-1,\"ms_per_token\":0,\"stddev\":0}]}";
    const char moon[] = "{\"protocol\":\"moon-greedy-v1\",\"model\":\"private/test.gguf\",\"max_tokens\":16,"
        "\"repetitions\":1,\"status\":\"Measured\",\"attempts\":[{\"prompt_tokens\":4,\"generated_tokens\":16,"
        "\"decode_tokens\":15,\"decode_ms\":500,\"wall_ms\":510,\"rate\":12345,\"secret\":\"private\","
        "\"delivery_gaps_ms\":[1,4]}]}";
    const char matrix_file[] = "{\"mode\":\"hardware\",\"model\":\"test.gguf\",\"blockers\":[],\"configs\":{\"fork\":{\"kv\":\"f16\"}},"
        "\"summary\":[{\"config\":\"fork\",\"workload\":\"code\",\"size\":65536,\"trials\":5,\"median\":3,\"p95_ms\":4,\"status\":\"FAIL\"}]}";
    Report *a = parse_bench(native, sizeof(native) - 1), *b = parse_bench(invalid, sizeof(invalid) - 1);
    Report *d = parse_bench(moon, sizeof(moon) - 1), *m = parse_bench(matrix_file, sizeof(matrix_file) - 1);
    gboolean ok = a && !b && d && d->rate == 30 && fabs(d->p95 - 3.85) < .001 && m && m->target == 1;
    if (ok) {
        GString *out = g_string_new(NULL);
        write_json(out, d->root);
        Report *again = parse_bench(out->str, out->len);
        ok = !strstr(out->str, "private") && !strstr(out->str, "12345") && again && again->rate == 30;
        free_report(again);
        g_string_free(out, TRUE);
    }
    free_report(a); free_report(b); free_report(d); free_report(m);
    if (ok && app->device && app->model_path) {
        /* Exercise the actual helper and its JSON through the native form.
         * A selected GPU must show up in the measured execution as well. */
        Comparison *c = comparison(app);
        const char *values[INPUT_COUNT] = {"4", "4", "0", "1", "0", "0"};
        for (guint i = 0; i < INPUT_COUNT; ++i)
            gtk_editable_set_text(GTK_EDITABLE(c->native[i]), values[i]);
        start_native(NULL, c);
        while (c->process) g_main_context_iteration(NULL, TRUE);
        if (c->reports->len != 1) {
            g_printerr("Native benchmark failed: %s\n", gtk_label_get_text(GTK_LABEL(c->message)));
            return FALSE;
        }
        Report *report = c->reports->pdata[0];
        const char *execution = get(report->root, "execution");
        g_print("Benchmark ran on %s (%s)\n", get(report->root, "backend"), execution);
        ok = report->protocol == NATIVE && report->local && is(report->root, "backend", app->device) &&
            length(child(report->root, "results")) == 2 && *execution &&
            (!strcmp(app->device, "cpu") || !g_str_has_prefix(execution, "cpu-"));
    }
    return ok;
}
