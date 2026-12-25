#include "gui.h"
#include "remote.h"
#include "resources.h"

static void stop_checked(Workspace *app, gboolean ok, const char *status)
{
    if (ok || app->run || app->generation_output || g_strcmp0(status, "Stopped")) {
        g_printerr("Generation cancellation failed.\n");
        app->exit_status = 1;
    }
    g_main_loop_quit(app->loop);
}

static gboolean provider_verified(Workspace *app, const char *stage)
{
    if (!g_strcmp0(app->launch_engine, "taffy") && g_strcmp0(app->metrics.engine, "taffy")) {
        g_printerr("%s did not run on Taffy.\n", stage);
        return FALSE;
    }
    if (!app->device) return TRUE;
    const char *actual = app->metrics.compute;
    const char *mode = app->metrics.execution;
    g_print("%s ran on %s / %s (%s)\n", stage, app->metrics.engine ? app->metrics.engine : "nya",
            actual ? actual : "unknown", mode ? mode : "unknown");
    return !g_strcmp0(actual, app->device) && mode &&
           (!g_strcmp0(actual, "cpu") || !g_str_has_prefix(mode, "cpu-"));
}

static void chat_checked(Workspace *app, gboolean ok, const char *status)
{
    if (ok && provider_verified(app, "Chat") && run_prompt(app, "Stop", app->output, stop_checked)) {
        cancel_generation(app);
        return;
    }
    g_printerr("Chat or cancellation test failed: %s\n", status);
    app->exit_status = 1;
    g_main_loop_quit(app->loop);
}

static void received(Workspace *app, gboolean ok, const char *status)
{
    gtk_label_set_text(GTK_LABEL(app->result), status);
    if (!app->testing) return;
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(app->tokens), 1);
    if (ok && provider_verified(app, "Playground") && models_test(app) && chat_start_test(app, chat_checked)) return;
    g_printerr("Playground, model or chat test failed: %s\n", status);
    app->exit_status = 1;
    g_main_loop_quit(app->loop);
}

void start_generation(Workspace *app)
{
    char *prompt = contents(app->prompt);
    gtk_spin_button_update(GTK_SPIN_BUTTON(app->tokens));
    gtk_spin_button_update(GTK_SPIN_BUTTON(app->temperature));
    if (remote_name(app) && *prompt) {
        char *messages = remote_messages(NULL, prompt);
        if (remote_chat(app, messages, app->output, received))
            gtk_label_set_text(GTK_LABEL(app->result), "Waiting for endpoint…");
        g_free(messages);
    } else if (run_prompt(app, prompt, app->output, received))
        gtk_label_set_text(GTK_LABEL(app->result), "Running locally…");
    g_free(prompt);
}

static void run_clicked(GtkWidget *source, Workspace *app)
{
    (void)source;
    if (app->generation_output == app->output) cancel_generation(app);
    else start_generation(app);
}

void playground_sync(Workspace *app)
{
    gboolean busy = app->generation_output == app->output;
    gboolean stopping = busy && g_cancellable_is_cancelled(app->run);
    gboolean ready = !app->loading && !app->run;
    if (busy) gtk_spinner_start(GTK_SPINNER(app->spinner));
    else gtk_spinner_stop(GTK_SPINNER(app->spinner));
    gtk_widget_set_visible(app->spinner, busy);
    gtk_button_set_label(GTK_BUTTON(app->generate), stopping ? "Stopping…" : busy ? "Stop" : "Generate");
    gtk_widget_set_sensitive(app->choose, ready);
    gtk_widget_set_sensitive(app->generate, ready || (busy && !stopping));
    gboolean has_text = !busy &&
        gtk_text_buffer_get_char_count(gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->output))) > 0;
    gtk_widget_set_sensitive(app->copy, has_text);
    gtk_widget_set_sensitive(app->save_output, has_text);
    gtk_widget_set_sensitive(app->append_output, has_text);
    char *name = remote_name(app) ? g_strdup_printf("Endpoint · %s", remote_name(app)) : app->model_path ? g_path_get_basename(app->model_path) : g_strdup("No model selected");
    gtk_label_set_text(GTK_LABEL(app->model_name), name);
    gtk_widget_set_tooltip_text(app->model_name, remote_name(app) ? remote_url(app) : app->model_path);
    gtk_widget_set_sensitive(app->choose, ready && !remote_name(app));
    g_free(name);
}

static void choose(GtkWidget *source, Workspace *app)
{
    (void)source;
    choose_model(app);
}

static void settings(GtkWidget *source, Workspace *app)
{
    (void)source;
    go_to(app, PAGE_INFERENCE);
}

static void copy_result(GtkWidget *source, Workspace *app)
{
    char *text = contents(app->output);
    gdk_clipboard_set_text(gtk_widget_get_clipboard(source), text);
    g_free(text);
}

static void save_output(GtkWidget *source, Workspace *app)
{
    (void)source;
    if (app->dirty) {
        notice(app, "Save or discard your writing draft first. The output will stay here.");
        return;
    }
    new_item(app, FYODOR_RESOURCE_NOTE);
    if (app->current.revision || app->current.ref.kind != FYODOR_RESOURCE_NOTE) return;
    char *text = contents(app->output);
    set_contents(app->body, text);
    g_free(text);
}

/* These explicit transfers only change drafts. A prompt never implicitly
 * includes library text, and generated text always needs a separate Save. */
static void append_text(GtkWidget *source, Workspace *app)
{
    gboolean writing = source == app->append_output;
    GtkWidget *target = writing ? app->body : app->prompt;
    GtkTextBuffer *from = gtk_text_view_get_buffer(GTK_TEXT_VIEW(writing ? app->output : app->body));
    GtkTextIter first, last;
    if (!gtk_text_buffer_get_selection_bounds(from, &first, &last))
        gtk_text_buffer_get_bounds(from, &first, &last);
    char *text = gtk_text_buffer_get_text(from, &first, &last, FALSE);
    if (!*text) {
        notice(app, "Write or open a draft first.");
    } else {
        show_page(app, writing);
        GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(target));
        gtk_text_buffer_get_end_iter(buffer, &last);
        gtk_text_buffer_begin_user_action(buffer);
        if (gtk_text_buffer_get_char_count(buffer)) gtk_text_buffer_insert(buffer, &last, "\n\n", 2);
        gtk_text_buffer_insert(buffer, &last, text, -1);
        gtk_text_buffer_place_cursor(buffer, &last);
        gtk_text_buffer_end_user_action(buffer);
        gtk_widget_grab_focus(target);
        gtk_text_view_scroll_mark_onscreen(GTK_TEXT_VIEW(target), gtk_text_buffer_get_insert(buffer));
    }
    g_free(text);
}

static void update_hint(GtkTextBuffer *buffer, GtkWidget *hint)
{
    gtk_widget_set_visible(hint, gtk_text_buffer_get_char_count(buffer) == 0);
}

static GtkWidget *editor(GtkWidget *view, const char *placeholder)
{
    GtkWidget *area = gtk_overlay_new();
    gtk_widget_add_css_class(area, "prompt");
    gtk_widget_set_vexpand(area, TRUE);
    gtk_widget_set_size_request(area, -1, 146);
    gtk_overlay_set_child(GTK_OVERLAY(area), scroll(view));
    GtkWidget *hint = resource_label(placeholder, "muted");
    gtk_widget_set_valign(hint, GTK_ALIGN_START);
    gtk_widget_set_can_target(hint, FALSE);
    gtk_overlay_add_overlay(GTK_OVERLAY(area), hint);
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(view));
    g_signal_connect_object(buffer, "changed", G_CALLBACK(update_hint), hint, 0);
    update_hint(buffer, hint);
    return area;
}

static void clear_prompt(GtkWidget *source, Workspace *app)
{
    (void)source;
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->prompt));
    GtkTextIter start, end;
    gtk_text_buffer_get_bounds(buffer, &start, &end);
    gtk_text_buffer_begin_user_action(buffer);
    gtk_text_buffer_delete(buffer, &start, &end);
    gtk_text_buffer_end_user_action(buffer);
    gtk_widget_grab_focus(app->prompt);
}

static GtkWidget *sampling_field(const char *name, GtkWidget *spin)
{
    GtkWidget *field = box(GTK_ORIENTATION_VERTICAL, 5, NULL);
    GtkWidget *title = resource_label(name, "muted");
    gtk_label_set_mnemonic_widget(GTK_LABEL(title), spin);
    append(field, title);
    append(field, spin);
    return field;
}

void build_playground(Workspace *app)
{
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 12, "surface");
    gtk_widget_add_css_class(page, "playground");
    GtkWidget *model = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
    app->choose = button("Choose model", NULL, G_CALLBACK(choose), app);
    append(model, app->choose);
    app->model_name = label("", "muted");
    gtk_widget_set_hexpand(app->model_name, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(app->model_name), PANGO_ELLIPSIZE_MIDDLE);
    append(model, app->model_name);
    append(model, button("Inference", "flat", G_CALLBACK(settings), app));
    append(page, model);
    GtkWidget *columns = box(GTK_ORIENTATION_VERTICAL, 20, NULL);
    GtkWidget *input = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    GtkWidget *output = box(GTK_ORIENTATION_VERTICAL, 10, NULL);
    append(page, columns);
    append(columns, input);
    append(columns, output);
    app->playground = responsive_page(page, columns, 830);
    GtkWidget *prompt_bar = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    GtkWidget *prompt_title = label("PROMPT", "eyebrow");
    gtk_widget_set_hexpand(prompt_title, TRUE);
    append(prompt_bar, prompt_title);
    GtkWidget *insert = button("Insert draft", "flat", G_CALLBACK(append_text), app);
    gtk_widget_set_tooltip_text(insert, "Add the selected writing text or the full draft to the prompt");
    append(prompt_bar, button("Clear", "flat", G_CALLBACK(clear_prompt), app));
    append(prompt_bar, insert);
    append(input, prompt_bar);
    app->prompt = text_view("output");
    append(input, editor(app->prompt, "Write a prompt or insert text from a draft…"));
    GtkWidget *options = box(GTK_ORIENTATION_HORIZONTAL, 12, NULL);
    gtk_box_set_homogeneous(GTK_BOX(options), TRUE);
    app->tokens = gtk_spin_button_new_with_range(1, 4096, 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(app->tokens), 128);
    append(options, sampling_field("Max tokens", app->tokens));
    app->temperature = gtk_spin_button_new_with_range(0, 5, 0.01);
    gtk_widget_set_tooltip_text(app->temperature, "Sampling temperature. Zero uses greedy decoding.");
    append(options, sampling_field("Temperature", app->temperature));
    app->generate = button("Generate", "primary", G_CALLBACK(run_clicked), app);
    gtk_widget_set_tooltip_text(app->generate, "Generate  •  Ctrl+Enter     Stop  •  Esc");
    append(input, options);
    GtkWidget *status = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    app->result = label("Ctrl+Enter to generate", "muted");
    gtk_label_set_wrap(GTK_LABEL(app->result), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(app->result), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_lines(GTK_LABEL(app->result), 3);
    gtk_label_set_ellipsize(GTK_LABEL(app->result), PANGO_ELLIPSIZE_END);
    app->spinner = gtk_spinner_new();
    append(status, app->spinner);
    gtk_widget_set_hexpand(app->result, TRUE);
    append(status, app->result);
    append(status, app->generate);
    append(input, status);
    GtkWidget *output_bar = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    GtkWidget *output_title = label("OUTPUT", "eyebrow");
    gtk_widget_set_hexpand(output_title, TRUE);
    append(output_bar, output_title);
    app->copy = button("Copy", "flat", G_CALLBACK(copy_result), app);
    append(output_bar, app->copy);
    append(output, output_bar);
    app->output = text_view("output");
    gtk_text_view_set_editable(GTK_TEXT_VIEW(app->output), FALSE);
    gtk_text_view_set_cursor_visible(GTK_TEXT_VIEW(app->output), FALSE);
    append(output, editor(app->output, "Generated text will appear here."));
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    app->save_output = button("Use as note", NULL, G_CALLBACK(save_output), app);
    app->append_output = button("Append to draft", NULL, G_CALLBACK(append_text), app);
    gtk_widget_set_tooltip_text(app->append_output, "Append selected output or the full answer to Writing");
    gtk_widget_set_sensitive(app->copy, FALSE);
    gtk_widget_set_sensitive(app->save_output, FALSE);
    gtk_widget_set_sensitive(app->append_output, FALSE);
    append(actions, app->save_output);
    append(actions, app->append_output);
    append(output, actions);
}
