#ifndef FYODOR_GUI_H
#define FYODOR_GUI_H

#define GDK_VERSION_MIN_REQUIRED GDK_VERSION_4_6
#define GDK_VERSION_MAX_ALLOWED GDK_VERSION_4_6
#include <gtk/gtk.h>
#include "fyodor_store.h"
#include "model.h"
#include "generation.h"

typedef enum {
    PAGE_OVERVIEW, PAGE_CHAT, PAGE_MODELS, PAGE_INFERENCE, PAGE_PLAYGROUND,
    PAGE_WRITING, PAGE_RESOURCES, PAGE_CONTEXT, PAGE_EXPLORE, PAGE_TAVERN,
    PAGE_DATASETS, PAGE_TRAINING, PAGE_EVALUATIONS, PAGE_AGENTS, PAGE_WORKFLOWS,
    PAGE_BENCHMARK, PAGE_LOGS, PAGE_API, PAGE_SETTINGS, PAGE_COUNT
} Page;

typedef struct Workspace Workspace;
typedef void (*PromptDone)(Workspace *, gboolean, const char *);
struct Workspace {
    GMainLoop *loop;
    GtkWindow *window;
    GtkWidget *root, *rail, *main, *page, *editor, *playground, *nav;
    GtkWidget *views[PAGE_COUNT], *links[PAGE_COUNT], *navigation, *heading, *model_button;
    GtkWidget *theme, *library_toggle, *model_label, *provider_label, *global_stop, *filter, *no_pages;
    GtkWidget *generation_output;
    gpointer chat_state, models_state, training_state, inference_state, dashboard_state;
    gpointer api_state, remote_state, updates_state;
    const char *stop_reason;
    gpointer resources_state, context_state, datasets_state, evaluations_state;
    gpointer workflows_state, agents_state, explore_state, tavern_state;
    GKeyFile *prefs;
    const char *trainer, *bench, *bin, *device;
    gboolean loading, built, split_override, small, closing;
    Page active;
    GtkWidget *search, *list, *more, *title, *body, *placeholder, *save, *history;
    GtkWidget *discard, *new_note, *empty, *save_copy;
    GtkWidget *summary, *status, *kind, *notice, *editor_box;
    fyodor_store *store;
    const char *scope, *path;
    fyodor_resource_record current;
    char after[FYODOR_RESOURCE_URI_CAPACITY];
    gboolean dirty, updating, compact, focused, testing;

    GtkWidget *prompt, *output, *model_name, *generate, *tokens, *temperature;
    GtkWidget *choose, *result, *copy, *save_output, *append_output, *spinner;
    char *model_path;
    nya_model_registry models;
    GCancellable *run;
    GAsyncQueue *chunks;
    guint flush_timer;
    size_t generated_tokens, prompt_tokens;
    nya_generation_metrics metrics;
    int exit_status;
    const char *launch_engine;
};

GtkWidget *brand_icon(int pixels);
GtkWidget *box(GtkOrientation orientation, int gap, const char *style);
GtkWidget *label(const char *text, const char *style);
GtkWidget *button(const char *title, const char *style, GCallback action, Workspace *app);
GtkWidget *scroll(GtkWidget *child);
GtkWidget *text_view(const char *style);
char *contents(GtkWidget *view);
void set_contents(GtkWidget *view, const char *text);
void append(GtkWidget *box, GtkWidget *child);
void notice(Workspace *app, const char *message);
void show_page(Workspace *app, gboolean writing);
void sidebar(Workspace *app, gboolean visible);
void go_to(Workspace *app, Page page);
void runtime_changed(Workspace *app);
gboolean context_request(Workspace *app, nya_generation_request *request, nya_generation_stream *stream, char **stops);
extern const unsigned char fyodor_atlas_gzip[];
extern const size_t fyodor_atlas_size;
GtkWidget *build_atlas(Workspace *app);
gboolean atlas_test(Workspace *app);
GtkWidget *build_updates(Workspace *app);
GtkWidget *updates_badge(Workspace *app);
void updates_cleanup(Workspace *app);
gboolean updates_test(Workspace *app);
gboolean comparison_busy(Workspace *app);
void comparison_stop(Workspace *app);
GtkWidget *build_comparison(Workspace *app);
gboolean comparison_test(Workspace *app);
GtkWidget *build_api(Workspace *app);
void api_cleanup(Workspace *app);
gboolean api_test(Workspace *app);
gboolean evaluation_check(const char *type, const char *expected, const char *pointer, const char *output, const char **reason);
const char *agent_last_run(Workspace *app);
GtkWidget *build_remote(Workspace *app);
const char *remote_name(Workspace *app);
gboolean remote_chat(Workspace *app, const char *messages, GtkWidget *output, PromptDone done);
gboolean remote_test(Workspace *app);
void remote_cleanup(Workspace *app);
GtkWidget *build_agents(Workspace *app);
void agents_cleanup(Workspace *app);
gboolean agents_dirty(Workspace *app);
gboolean agents_test(Workspace *app);
gboolean run_configured(Workspace *app, const nya_generation_request *settings, GtkWidget *output, PromptDone done);
gboolean run_agent(Workspace *app, const fyodor_resource_ref *ref, uint64_t revision,
                   const char *input, GtkWidget *output, PromptDone done);
GtkWidget *build_evaluations(Workspace *app);
gboolean evaluations_dirty(Workspace *app);
gboolean evaluations_test(Workspace *app);
void evaluations_cleanup(Workspace *app);
GtkWidget *build_workflows(Workspace *app);
gboolean workflows_dirty(Workspace *app);
gboolean workflows_test(Workspace *app);
void workflows_cleanup(Workspace *app);
gboolean run_prompt(Workspace *app, const char *prompt, GtkWidget *output, PromptDone done);
void log_activity(Workspace *app, const char *message);
GtkWidget *build_chat(Workspace *app);
void chat_cleanup(Workspace *app);
void chat_sync(Workspace *app);
void chat_send(Workspace *app);
void chat_new(Workspace *app);
gboolean chat_flush(Workspace *app);
gboolean chat_test(Workspace *app);
gboolean chat_start_test(Workspace *app, PromptDone after);
const nya_model *generation_model(Workspace *app, char *error, size_t capacity);
const char *active_provider(Workspace *app);
GtkWidget *model_providers(gboolean automatic);
const char *model_provider_at(GtkWidget *menu, guint index);
const char *inference_provider(Workspace *app);
GtkWidget *build_models(Workspace *app);
void models_cleanup(Workspace *app);
void models_sync(Workspace *app);
void choose_model(Workspace *app);
gboolean models_test(Workspace *app);
GtkWidget *build_training(Workspace *app);
gboolean training_busy(Workspace *app);
void training_stop(Workspace *app);
void training_cleanup(Workspace *app);
gboolean training_test(Workspace *app);
gboolean training_prepare(Workspace *app, const char *mode, const char *path);

char *sibling(Workspace *app, const char *name);
void dashboard_sync(Workspace *app);
void dashboard_generation(Workspace *app);
void build_dashboard(Workspace *app);
void dashboard_cleanup(Workspace *app);
GtkWidget *build_datasets(Workspace *app);
void datasets_cleanup(Workspace *app);
gboolean datasets_test(Workspace *app);
gboolean datasets_dirty(Workspace *app);
GtkWidget *build_resources(Workspace *app);
GtkWidget *build_context(Workspace *app);
GtkWidget *build_explore(Workspace *app);
void resources_cleanup(Workspace *app);
gboolean resources_test(Workspace *app);
gboolean resources_dirty(Workspace *app);
GtkWidget *build_tavern(Workspace *app);
gboolean tavern_flush(Workspace *app);
void tavern_cleanup(Workspace *app);
gboolean tavern_test(Workspace *app);
gboolean edit_resource(Workspace *app, const fyodor_resource_ref *ref);
void build_library(Workspace *app);
void refresh(Workspace *app);
void new_item(Workspace *app, fyodor_resource_kind kind);
void save_item(Workspace *app);
gboolean library_test(Workspace *app);
void configure_inference(Workspace *app);
GtkWidget *build_inference(Workspace *app);
void inference_sync(Workspace *app);
void inference_cleanup(Workspace *app);
gboolean inference_test(Workspace *app);
void playground_sync(Workspace *app);
void build_playground(Workspace *app);
void cancel_generation(Workspace *app);
void start_generation(Workspace *app);

#endif
