#if !defined(_WIN32) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#endif
#include "gui.h"
#include "compute.h"
#include "gui_assets.h"
#include "fyodor_workspace.h"
#include <glib/gstdio.h>
#include <stdlib.h>
#ifdef G_OS_WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <string.h>

static GtkWidget *styled(GtkWidget *widget, const char *style)
{
    if (style) gtk_widget_add_css_class(widget, style);
    return widget;
}

GtkWidget *box(GtkOrientation orientation, int gap, const char *style)
{
    return styled(gtk_box_new(orientation, gap), style);
}

GtkWidget *label(const char *text, const char *style)
{
    GtkWidget *widget = styled(gtk_label_new(text), style);
    gtk_label_set_xalign(GTK_LABEL(widget), 0);
    return widget;
}

GtkWidget *button(const char *title, const char *style, GCallback action, Workspace *app)
{
    GtkWidget *widget = styled(gtk_button_new_with_label(title), style);
    if (action) g_signal_connect(widget, "clicked", action, app);
    return widget;
}

void append(GtkWidget *parent, GtkWidget *child)
{
    gtk_box_append(GTK_BOX(parent), child);
}

GtkWidget *scroll(GtkWidget *child)
{
    GtkWidget *view = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(view), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(view), child);
    gtk_widget_set_vexpand(view, TRUE);
    return view;
}

GtkWidget *text_view(const char *style)
{
    GtkWidget *view = styled(gtk_text_view_new(), style);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(view), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_pixels_below_lines(GTK_TEXT_VIEW(view), 6);
    gtk_text_view_set_pixels_inside_wrap(GTK_TEXT_VIEW(view), 4);
    gtk_text_view_set_accepts_tab(GTK_TEXT_VIEW(view), FALSE);
    return view;
}

char *contents(GtkWidget *view)
{
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(view));
    GtkTextIter start, end;
    gtk_text_buffer_get_bounds(buffer, &start, &end);
    return gtk_text_buffer_get_text(buffer, &start, &end, FALSE);
}

void set_contents(GtkWidget *view, const char *text)
{
    gtk_text_buffer_set_text(gtk_text_view_get_buffer(GTK_TEXT_VIEW(view)), text, -1);
}

void notice(Workspace *app, const char *message)
{
    gtk_label_set_text(GTK_LABEL(app->notice), message);
    gtk_widget_set_visible(app->notice, *message != '\0');
}


typedef struct { const char *key, *name, *icon, *group; } Destination;
static const Destination destinations[PAGE_COUNT] = {
    {"overview", "Overview", "go-home-symbolic", "WORKSPACE"},
    {"chat", "Chat", "user-available-symbolic", NULL},
    {"models", "Models", "drive-harddisk-symbolic", NULL},
    {"inference", "Inference", "preferences-system-symbolic", NULL},
    {"playground", "Playground", "media-playback-start-symbolic", NULL},
    {"writing", "Writing", "document-edit-symbolic", "LIBRARY"},
    {"resources", "Resources", "folder-symbolic", NULL},
    {"context", "Context", "view-list-symbolic", NULL},
    {"explore", "Explore", "system-search-symbolic", NULL},
    {"tavern", "Tavern", "system-users-symbolic", NULL},
    {"datasets", "Datasets", "view-grid-symbolic", "STUDIO"},
    {"training", "Training", "applications-engineering-symbolic", NULL},
    {"evaluations", "Evaluations", "object-select-symbolic", NULL},
    {"agents", "Agents", "system-run-symbolic", NULL},
    {"workflows", "Workflows", "view-sort-ascending-symbolic", NULL},
    {"benchmarks", "Benchmarks", "media-playlist-repeat-symbolic", NULL},
    {"logs", "Logs", "text-x-generic-symbolic", "SYSTEM"},
    {"api", "API access", "network-wired-symbolic", NULL},
    {"settings", "Settings", "emblem-system-symbolic", NULL}
};

static Page find_page(const char *key)
{
    for (int i = 0; key && i < PAGE_COUNT; ++i)
        if (!g_ascii_strcasecmp(key, destinations[i].key)) return (Page)i;
    return PAGE_COUNT;
}

void sidebar(Workspace *app, gboolean visible)
{
    visible = visible && app->active == PAGE_WRITING;
    gtk_widget_set_hexpand(app->rail, app->compact && visible);
    gtk_widget_set_visible(app->rail, visible);
    gtk_widget_set_visible(app->main, !app->compact || !visible);
    gtk_button_set_label(GTK_BUTTON(app->library_toggle), visible ? "Hide list" : "Library");
}

static void navigation(Workspace *app, gboolean visible)
{
    gtk_widget_set_hexpand(app->navigation, app->small && visible);
    gtk_widget_set_visible(app->navigation, visible);
    if (app->small && visible) {
        gtk_widget_set_visible(app->rail, FALSE);
        gtk_widget_set_visible(app->main, FALSE);
    } else sidebar(app, !app->compact && !app->focused);
}

static void on_layout(GdkSurface *surface, int width, int height, Workspace *app)
{
    (void)surface;
    if (height < 930) gtk_widget_add_css_class(app->root, "short-nav");
    else gtk_widget_remove_css_class(app->root, "short-nav");
    /* The surface can include decorations and shadows above the sidebar. */
    if (height < 790) gtk_widget_add_css_class(app->root, "compact-nav");
    else gtk_widget_remove_css_class(app->root, "compact-nav");
    if (height < 560) gtk_widget_add_css_class(app->root, "low");
    else gtk_widget_remove_css_class(app->root, "low");
    gboolean small = width < 850, compact = width < 1080;
    /* Keep room for the current page, Library and Stop on small displays. */
    gboolean tight = width < 500;
    if (tight != gtk_widget_has_css_class(app->root, "tight")) {
        if (tight) gtk_widget_add_css_class(app->root, "tight");
        else gtk_widget_remove_css_class(app->root, "tight");
        gtk_widget_set_visible(app->provider_label,
            !tight && *gtk_label_get_text(GTK_LABEL(app->provider_label)));
    }
    gtk_label_set_max_width_chars(GTK_LABEL(app->model_label), tight ? 11 : small ? 16 : 24);
    if (small == app->small && compact == app->compact) return;
    gboolean was_small = app->small;
    app->small = small;
    app->compact = compact;
    if (compact) gtk_widget_add_css_class(app->editor_box, "compact");
    else gtk_widget_remove_css_class(app->editor_box, "compact");
    if (small) gtk_widget_add_css_class(app->root, "narrow");
    else gtk_widget_remove_css_class(app->root, "narrow");
    navigation(app, small != was_small ? !small : gtk_widget_get_visible(app->navigation));
}

static void toggle_list(GtkWidget *source, Workspace *app)
{
    (void)source;
    gboolean show = !gtk_widget_get_visible(app->rail);
    if (!app->compact) app->focused = !show;
    sidebar(app, show);
}

static void toggle_nav(GtkWidget *source, Workspace *app)
{
    (void)source;
    navigation(app, !gtk_widget_get_visible(app->navigation));
}

void go_to(Workspace *app, Page page)
{
    if (!app->built || page >= PAGE_COUNT || !app->views[page]) return;
    app->active = page;
    gtk_stack_set_visible_child(GTK_STACK(app->page), app->views[page]);
    gtk_label_set_text(GTK_LABEL(app->heading), destinations[page].name);
    for (int i = 0; i < PAGE_COUNT; i++) {
        if (!app->links[i]) continue;
        if ((Page)i == page) gtk_widget_add_css_class(app->links[i], "active");
        else gtk_widget_remove_css_class(app->links[i], "active");
    }
    if (app->small) navigation(app, FALSE);
    gtk_widget_set_visible(app->library_toggle, page == PAGE_WRITING);
    sidebar(app, !app->compact && !app->focused);
    runtime_changed(app);
    notice(app, "");
}

void show_page(Workspace *app, gboolean writing)
{
    go_to(app, writing ? PAGE_WRITING : PAGE_PLAYGROUND);
}

static void change_page(GtkWidget *source, Workspace *app)
{
    Page target = (Page)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "page"));
    gtk_editable_set_text(GTK_EDITABLE(app->filter), "");
    go_to(app, target);
    gtk_widget_grab_focus(app->nav);
}

static void filter_pages(GtkWidget *source, Workspace *app)
{
    const char *query = gtk_editable_get_text(GTK_EDITABLE(source));
    gboolean any = FALSE;
    for (int i = 0; i < PAGE_COUNT; ++i) {
        if (!app->links[i]) continue;
        gboolean match = !*query || g_str_match_string(query, destinations[i].name, TRUE);
        if (!match && i == PAGE_SETTINGS)
            match = g_str_match_string(query, "Updates appearance keyboard shortcuts connections function atlas", TRUE);
        gtk_widget_set_visible(app->links[i], match);
        any |= match;
        GtkWidget *group = g_object_get_data(G_OBJECT(app->links[i]), "group");
        if (group) gtk_widget_set_visible(group, !*query);
    }
    gtk_widget_set_visible(app->no_pages, !any);
    gtk_entry_set_icon_from_icon_name(GTK_ENTRY(source), GTK_ENTRY_ICON_SECONDARY,
                                      *query ? "edit-clear-symbolic" : NULL);
}

static void clear_filter(GtkEntry *source, GtkEntryIconPosition position, Workspace *app)
{
    (void)app;
    if (position == GTK_ENTRY_ICON_SECONDARY) {
        gtk_editable_set_text(GTK_EDITABLE(source), "");
        gtk_widget_grab_focus(GTK_WIDGET(source));
    }
}

static void open_first(GtkWidget *source, Workspace *app)
{
    (void)source;
    for (int i = 0; i < PAGE_COUNT; i++) {
        if (app->links[i] && gtk_widget_get_visible(app->links[i])) {
            change_page(app->links[i], app);
            break;
        }
    }
}

static void toggle_theme(GtkButton *source, Workspace *app)
{
    gboolean dark = !gtk_widget_has_css_class(app->root, "dark");
    if (dark) gtk_widget_add_css_class(app->root, "dark");
    else gtk_widget_remove_css_class(app->root, "dark");
    gtk_button_set_label(source, dark ? "Light theme" : "Dark theme");
    g_key_file_set_boolean(app->prefs, "Desktop", "dark", dark);
}

static void stop_clicked(GtkWidget *source, Workspace *app)
{
    (void)source;
    cancel_generation(app);
}

void runtime_changed(Workspace *app)
{
    if (!app->built) return;
    char *title = app->loading ? g_strdup("Working…") : app->model_path ?
        g_path_get_basename(app->model_path) : g_strdup("Select model");
    gboolean remote = remote_name(app) && (app->active == PAGE_CHAT || app->active == PAGE_PLAYGROUND);
    if (remote) {
        g_free(title);
        title = g_strdup_printf("Endpoint · %s", remote_name(app));
    }
    g_object_set_data(G_OBJECT(app->model_button), "page", GINT_TO_POINTER(remote ? PAGE_SETTINGS : PAGE_MODELS));
    if (!app->run && !app->loading) {
        const char *name = remote ? NULL : inference_provider(app);
        char *provider = name ? g_ascii_strup(name, -1) : NULL;
        gtk_label_set_text(GTK_LABEL(app->provider_label), provider ? provider : "");
        gtk_widget_set_visible(app->provider_label, name && !gtk_widget_has_css_class(app->root, "tight"));
        g_free(provider);
    }
    gtk_label_set_text(GTK_LABEL(app->model_label), title);
    gtk_widget_set_tooltip_text(app->model_button, remote ? "Change endpoint in Settings" : app->model_path ? app->model_path : "Manage local models");
    g_free(title);
    gtk_widget_set_visible(app->global_stop, app->run != NULL);
    gtk_widget_set_sensitive(app->global_stop, app->run && !g_cancellable_is_cancelled(app->run));
    dashboard_sync(app);
    playground_sync(app);
    inference_sync(app);
    models_sync(app);
    chat_sync(app);
}

static gboolean keys(GtkEventControllerKey *controller, guint key, guint code,
                     GdkModifierType state, Workspace *app)
{
    (void)controller;
    (void)code;
    if (key == GDK_KEY_Escape) {
        if (app->run) cancel_generation(app);
        else if (*gtk_editable_get_text(GTK_EDITABLE(app->filter))) gtk_editable_set_text(GTK_EDITABLE(app->filter), "");
        else if (app->small && gtk_widget_get_visible(app->navigation)) navigation(app, FALSE);
        else if (app->compact && gtk_widget_get_visible(app->rail)) sidebar(app, FALSE);
        else return FALSE;
        return TRUE;
    }
    if (!(state & (GDK_CONTROL_MASK | GDK_META_MASK))) return FALSE;
    gboolean writing = app->active == PAGE_WRITING;
    switch (gdk_keyval_to_lower(key)) {
    case GDK_KEY_s:
        if (writing && app->dirty) save_item(app);
        else return FALSE;
        break;
    case GDK_KEY_n:
        if (app->active == PAGE_CHAT) chat_new(app);
        else new_item(app, FYODOR_RESOURCE_NOTE);
        break;
    case GDK_KEY_k:
        navigation(app, TRUE);
        gtk_widget_grab_focus(app->filter);
        break;
    case GDK_KEY_f:
        if (!writing) return FALSE;
        sidebar(app, TRUE);
        gtk_widget_grab_focus(app->search);
        break;
    case GDK_KEY_b:
        if (writing) toggle_list(NULL, app);
        else toggle_nav(NULL, app);
        break;
    case GDK_KEY_1: go_to(app, PAGE_WRITING); break;
    case GDK_KEY_2: go_to(app, PAGE_PLAYGROUND); break;
    case GDK_KEY_3: go_to(app, PAGE_CHAT); break;
    case GDK_KEY_Return:
        if (!gtk_widget_get_visible(app->main) || app->run) return FALSE;
        if (app->active == PAGE_PLAYGROUND) start_generation(app);
        else if (app->active == PAGE_CHAT) chat_send(app);
        else return FALSE;
        break;
    default: return FALSE;
    }
    return TRUE;
}

static void close_response(GtkDialog *dialog, int response, Workspace *app)
{
    gtk_window_destroy(GTK_WINDOW(dialog));
    if (response == GTK_RESPONSE_ACCEPT) g_main_loop_quit(app->loop);
}

static gboolean close_requested(GtkWindow *window, Workspace *app)
{
    if (app->run) cancel_generation(app);
    if (training_busy(app)) training_stop(app);
    if (comparison_busy(app)) comparison_stop(app);
    if (app->run || app->loading || training_busy(app) || comparison_busy(app)) {
        notice(app, "Waiting for local work to finish. Close again when it finishes.");
    } else if (!chat_flush(app)) {
        if (app->active != PAGE_CHAT) go_to(app, PAGE_CHAT);
        notice(app, "The chat could not be saved. Resolve the save error before closing.");
    } else if (!tavern_flush(app)) {
        go_to(app, PAGE_TAVERN);
        notice(app, "Your roleplay draft could not be saved. Check Tavern before closing.");
    } else if (app->dirty || datasets_dirty(app) || resources_dirty(app) || evaluations_dirty(app) ||
               workflows_dirty(app) || agents_dirty(app)) {
        GtkWidget *dialog = gtk_message_dialog_new(window, GTK_DIALOG_MODAL, GTK_MESSAGE_QUESTION,
            GTK_BUTTONS_NONE, "%s", "Discard all unsaved changes?");
        gtk_dialog_add_buttons(GTK_DIALOG(dialog), "Keep editing", GTK_RESPONSE_CANCEL,
                               "Discard and close", GTK_RESPONSE_ACCEPT, NULL);
        gtk_dialog_set_default_response(GTK_DIALOG(dialog), GTK_RESPONSE_CANCEL);
        g_signal_connect(dialog, "response", G_CALLBACK(close_response), app);
        gtk_window_present(GTK_WINDOW(dialog));
    } else g_main_loop_quit(app->loop);
    return TRUE;
}

GtkWidget *brand_icon(int pixels)
{
    GBytes *bytes = g_bytes_new_static(logo_png, sizeof(logo_png));
    GdkTexture *logo = gdk_texture_new_from_bytes(bytes, NULL);
    GtkWidget *icon = gtk_image_new_from_paintable(GDK_PAINTABLE(logo));
    gtk_image_set_pixel_size(GTK_IMAGE(icon), pixels);
    g_object_unref(logo);
    g_bytes_unref(bytes);
    return icon;
}

static void build_nav(Workspace *app)
{
    GtkWidget *nav = app->navigation;
    GtkWidget *brand = box(GTK_ORIENTATION_HORIZONTAL, 10, "mast");
    append(brand, brand_icon(34));
    GtkWidget *name = label("Fyodor", "brand");
    gtk_widget_set_hexpand(name, TRUE);
    append(brand, name);
    GtkWidget *back = button("Back", "flat", G_CALLBACK(toggle_nav), app);
    g_object_bind_property(app->main, "visible", back, "visible",
        G_BINDING_SYNC_CREATE | G_BINDING_INVERT_BOOLEAN);
    append(brand, back);
    append(nav, brand);
    app->filter = gtk_entry_new();
#ifdef __APPLE__
    gtk_entry_set_placeholder_text(GTK_ENTRY(app->filter), "Find a page   Cmd+K");
#else
    gtk_entry_set_placeholder_text(GTK_ENTRY(app->filter), "Find a page   Ctrl+K");
#endif
    gtk_widget_add_css_class(app->filter, "search");
    g_signal_connect(app->filter, "changed", G_CALLBACK(filter_pages), app);
    g_signal_connect(app->filter, "icon-release", G_CALLBACK(clear_filter), app);
    g_signal_connect(app->filter, "activate", G_CALLBACK(open_first), app);
    append(nav, app->filter);
    GtkWidget *links = box(GTK_ORIENTATION_VERTICAL, 1, NULL);
    append(nav, scroll(links));
    app->no_pages = label("No matching pages", "empty");
    gtk_widget_set_visible(app->no_pages, FALSE);
    append(links, app->no_pages);
    for (int i = 0; i < PAGE_COUNT; ++i) {
        if (!app->views[i]) continue;
        const Destination *d = &destinations[i];
        GtkWidget *item = app->links[i] = gtk_button_new();
        gtk_widget_add_css_class(item, "nav-item");
        GtkWidget *line = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
        GtkIconTheme *icons = gtk_icon_theme_get_for_display(gdk_display_get_default());
        if (gtk_icon_theme_has_icon(icons, d->icon)) append(line, gtk_image_new_from_icon_name(d->icon));
        else append(line, gtk_image_new_from_icon_name("view-list-symbolic"));
        append(line, label(d->name, NULL));
        gtk_button_set_child(GTK_BUTTON(item), line);
        g_object_set_data(G_OBJECT(item), "page", GINT_TO_POINTER(i));
        g_signal_connect(item, "clicked", G_CALLBACK(change_page), app);
        if (d->group) {
            GtkWidget *group = label(d->group, "eyebrow");
            gtk_widget_add_css_class(group, "nav-group");
            g_object_set_data(G_OBJECT(item), "group", group);
            append(links, group);
        }
        append(links, item);
    }
    app->theme = button("Dark theme", "flat", G_CALLBACK(toggle_theme), app);
    append(nav, updates_badge(app));
    append(nav, app->theme);
    if (g_key_file_get_boolean(app->prefs, "Desktop", "dark", NULL))
        toggle_theme(GTK_BUTTON(app->theme), app);
}

static void build_window(Workspace *app, Page initial)
{
    GtkCssProvider *provider = gtk_css_provider_new();
    gtk_css_provider_load_from_data(provider, style_css, -1);
    gtk_style_context_add_provider_for_display(gdk_display_get_default(), GTK_STYLE_PROVIDER(provider),
                                               GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(provider);
    app->window = GTK_WINDOW(gtk_window_new());
    gtk_window_set_title(app->window, "Fyodor");
    int width = g_key_file_get_integer(app->prefs, "Desktop", "width", NULL);
    int height = g_key_file_get_integer(app->prefs, "Desktop", "height", NULL);
    if (width < 360 || height < 300 || width > 8192 || height > 8192) {
        width = 1180;
        height = 810;
    }
    gtk_window_set_default_size(app->window, width, height);
    app->root = box(GTK_ORIENTATION_HORIZONTAL, 0, "fyodor");
    gtk_window_set_child(app->window, app->root);
    app->navigation = box(GTK_ORIENTATION_VERTICAL, 8, "navigation");
    gtk_widget_set_size_request(app->navigation, 204, -1);
    gtk_widget_set_hexpand(app->navigation, FALSE);
    append(app->root, app->navigation);
    app->rail = box(GTK_ORIENTATION_VERTICAL, 12, "rail");
    gtk_widget_set_size_request(app->rail, 276, -1);
    gtk_widget_set_hexpand(app->rail, FALSE);
    append(app->root, app->rail);
    app->main = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    gtk_widget_set_hexpand(app->main, TRUE);
    append(app->root, app->main);
    GtkWidget *back = button("Back to editor", "flat", G_CALLBACK(toggle_list), app);
    g_object_bind_property(app->main, "visible", back, "visible",
                           G_BINDING_SYNC_CREATE | G_BINDING_INVERT_BOOLEAN);
    append(app->rail, back);
    GtkWidget *bar = box(GTK_ORIENTATION_HORIZONTAL, 10, "bar");
    app->nav = gtk_button_new_from_icon_name("open-menu-symbolic");
    gtk_widget_add_css_class(app->nav, "flat");
    g_signal_connect(app->nav, "clicked", G_CALLBACK(toggle_nav), app);
    gtk_widget_set_tooltip_text(app->nav, "Show or hide navigation");
    append(bar, app->nav);
    app->heading = label("", "section");
    gtk_label_set_single_line_mode(GTK_LABEL(app->heading), TRUE);
    gtk_widget_set_hexpand(app->heading, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(app->heading), PANGO_ELLIPSIZE_END);
    append(bar, app->heading);
    app->library_toggle = button("Library", "flat", G_CALLBACK(toggle_list), app);
    append(bar, app->library_toggle);
    app->global_stop = button("Stop", "flat", G_CALLBACK(stop_clicked), app);
    append(bar, app->global_stop);
    app->model_button = gtk_button_new();
    GtkWidget *choice = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    app->model_label = label("Select model", NULL);
    gtk_label_set_max_width_chars(GTK_LABEL(app->model_label), 24);
    gtk_label_set_ellipsize(GTK_LABEL(app->model_label), PANGO_ELLIPSIZE_MIDDLE);
    app->provider_label = label("", "device");
    append(choice, app->provider_label);
    append(choice, app->model_label);
    append(choice, gtk_image_new_from_icon_name("pan-down-symbolic"));
    gtk_button_set_child(GTK_BUTTON(app->model_button), choice);
    g_object_set_data(G_OBJECT(app->model_button), "page", GINT_TO_POINTER(PAGE_MODELS));
    g_signal_connect(app->model_button, "clicked", G_CALLBACK(change_page), app);
    append(bar, app->model_button);
    append(app->main, bar);
    app->notice = label("", "notice");
    gtk_label_set_wrap(GTK_LABEL(app->notice), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(app->notice), PANGO_WRAP_WORD_CHAR);
    append(app->main, app->notice);
    app->page = gtk_stack_new();
    gtk_stack_set_hhomogeneous(GTK_STACK(app->page), FALSE);
    gtk_stack_set_vhomogeneous(GTK_STACK(app->page), FALSE);
    gtk_widget_set_vexpand(app->page, TRUE);
    append(app->main, app->page);
    build_library(app);
    build_playground(app);
    app->views[PAGE_WRITING] = app->editor;
    app->views[PAGE_PLAYGROUND] = app->playground;
    app->views[PAGE_INFERENCE] = build_inference(app);
    app->views[PAGE_MODELS] = build_models(app);
    app->views[PAGE_CHAT] = build_chat(app);
    app->views[PAGE_TRAINING] = build_training(app);
    app->views[PAGE_RESOURCES] = build_resources(app);
    app->views[PAGE_EXPLORE] = build_explore(app);
    app->views[PAGE_CONTEXT] = build_context(app);
    app->views[PAGE_DATASETS] = build_datasets(app);
    app->views[PAGE_TAVERN] = build_tavern(app);
    app->views[PAGE_EVALUATIONS] = build_evaluations(app);
    app->views[PAGE_API] = build_api(app);
    build_dashboard(app);
    app->views[PAGE_AGENTS] = build_agents(app);
    app->views[PAGE_WORKFLOWS] = build_workflows(app);
    for (int i = 0; i < PAGE_COUNT; ++i) {
        if (app->views[i]) gtk_stack_add_named(GTK_STACK(app->page), app->views[i], destinations[i].key);
    }
    build_nav(app);
    app->built = TRUE;
    new_item(app, FYODOR_RESOURCE_NOTE);
    refresh(app);
    go_to(app, initial < PAGE_COUNT && app->views[initial] ? initial : PAGE_OVERVIEW);
    runtime_changed(app);
    GtkEventController *controller = gtk_event_controller_key_new();
    gtk_event_controller_set_propagation_phase(controller, GTK_PHASE_CAPTURE);
    g_signal_connect(controller, "key-pressed", G_CALLBACK(keys), app);
    gtk_widget_add_controller(GTK_WIDGET(app->window), controller);
    g_signal_connect(app->window, "close-request", G_CALLBACK(close_requested), app);
    gtk_widget_realize(GTK_WIDGET(app->window));
    GdkSurface *surface = gtk_native_get_surface(GTK_NATIVE(app->window));
    g_signal_connect(surface, "layout", G_CALLBACK(on_layout), app);
    on_layout(surface, width, height, app);
    if (!app->exit_status) {
        gtk_window_present(app->window);
        gtk_widget_grab_focus(app->nav);
    }
}

static gboolean layout_test(Workspace *app)
{
    int width, height;
    gtk_window_get_default_size(app->window, &width, &height);
    Page previous = app->active;
    go_to(app, PAGE_WRITING);
    on_layout(NULL, 360, 480, app);
    gboolean ok = app->compact && app->small && !gtk_widget_get_visible(app->navigation) &&
        gtk_widget_get_visible(app->main) && !gtk_widget_get_visible(app->rail) &&
        gtk_widget_has_css_class(app->root, "low") && !gtk_widget_get_visible(app->provider_label);
    toggle_list(NULL, app);
    ok = ok && gtk_widget_get_visible(app->rail) && !gtk_widget_get_visible(app->main);
    toggle_list(NULL, app);
    toggle_nav(NULL, app);
    ok = ok && gtk_widget_get_visible(app->navigation) && !gtk_widget_get_visible(app->main);
    gtk_editable_set_text(GTK_EDITABLE(app->filter), "zzzz");
    ok = ok && gtk_widget_get_visible(app->no_pages);
    gtk_editable_set_text(GTK_EDITABLE(app->filter), "updates");
    ok = ok && !gtk_widget_get_visible(app->no_pages) && gtk_widget_get_visible(app->links[PAGE_SETTINGS]);
    open_first(NULL, app);
    ok = ok && app->active == PAGE_SETTINGS && !*gtk_editable_get_text(GTK_EDITABLE(app->filter));
    go_to(app, PAGE_CHAT);
    ok = ok && !gtk_widget_get_visible(app->navigation) && gtk_widget_get_visible(app->main);
    on_layout(NULL, 940, 720, app);
    ok = ok && !app->small && app->compact && gtk_widget_get_visible(app->navigation) &&
        !gtk_widget_has_css_class(app->root, "low");
    go_to(app, PAGE_WRITING);
    on_layout(NULL, 1280, 960, app);
    ok = ok && !app->compact && gtk_widget_get_visible(app->rail) &&
        gtk_widget_get_visible(app->main) && !gtk_widget_has_css_class(app->root, "short-nav");
    on_layout(NULL, width, height, app);
    go_to(app, previous);
    return ok;
}

static gboolean smoke_test(gpointer data)
{
    Workspace *app = data;
    static const struct { const char *name; gboolean (*check)(Workspace *); } tests[] = {
        {"responsive layout", layout_test},
        {"writing", library_test}, {"inference", inference_test}, {"chat", chat_test},
        {"updates", updates_test}, {"function atlas", atlas_test}, {"benchmarks", comparison_test}, {"API", api_test},
        {"agents", agents_test}, {"workflows", workflows_test}, {"tavern", tavern_test},
        {"evaluations", evaluations_test}, {"connections", remote_test},
        {"datasets", datasets_test}, {"resources", resources_test}, {"training", training_test}
    };
    for (int i = 0; i < PAGE_COUNT; ++i) {
        go_to(app, (Page)i);
        if (!app->links[i] || gtk_stack_get_visible_child(GTK_STACK(app->page)) != app->views[i]) {
            g_printerr("Navigation failed for %s\n", destinations[i].name);
            app->exit_status = 1;
            break;
        }
    }
    for (size_t i = 0; !app->exit_status && i < G_N_ELEMENTS(tests); ++i) {
        if (!tests[i].check(app)) {
            g_printerr("Desktop test failed in %s\n", tests[i].name);
            app->exit_status = 1;
        }
    }
    if (!app->model_path && !models_test(app)) app->exit_status = 1;
    show_page(app, FALSE);
    if (!app->exit_status && app->model_path) {
        set_contents(app->prompt, "Hello");
        start_generation(app);
        if (app->run) return G_SOURCE_REMOVE;
        app->exit_status = 1;
    }
    g_main_loop_quit(app->loop);
    return G_SOURCE_REMOVE;
}

static char *binary_dir(const char *argv0)
{
    char *path = NULL;
#ifdef G_OS_WIN32
    gunichar2 name[32768];
    DWORD len = GetModuleFileNameW(NULL, (wchar_t *)name, G_N_ELEMENTS(name));
    if (len && len < G_N_ELEMENTS(name)) path = g_utf16_to_utf8(name, (glong)len, NULL, NULL, NULL);
#elif defined(__APPLE__)
    uint32_t length = 0;
    _NSGetExecutablePath(NULL, &length);
    if (length) {
        path = g_malloc(length);
        if (_NSGetExecutablePath(path, &length)) g_clear_pointer(&path, g_free);
    }
#else
    path = g_file_read_link("/proc/self/exe", NULL);
#endif
    if (!path) path = g_find_program_in_path(argv0);
    if (!path) return NULL;
#ifdef __APPLE__
    /* The source installer links bin/fyodor-gui into the application. */
    char *resolved = realpath(path, NULL);
    if (resolved) {
        g_free(path);
        path = g_strdup(resolved);
        free(resolved);
    }
#endif
    char *dir = g_path_get_dirname(path);
    g_free(path);
    return dir;
}

#if defined(G_OS_WIN32) || defined(__APPLE__)
static void bundle_path(const char *key, const char *root, const char *relative)
{
    char *path = g_canonicalize_filename(relative, root);
    g_setenv(key, path, TRUE);
    g_free(path);
}

/* Resolve paths before GTK or GIO caches the host's installation directories.
 * Build-tree executables continue using the developer's installed runtime. */
static gboolean configure_bundle(const char *bin)
{
    if (!bin || !g_path_is_absolute(bin)) return FALSE;
#ifdef G_OS_WIN32
    char *root = g_build_filename(bin, "gtk", NULL);
#else
    if (!g_str_has_suffix(bin, "/Contents/MacOS")) return FALSE;
    char *root = g_canonicalize_filename("../Resources", bin);
#endif
    if (!g_file_test(root, G_FILE_TEST_IS_DIR)) {
        g_free(root);
        return FALSE;
    }
    g_setenv("GTK_DATA_PREFIX", root, TRUE);
    g_setenv("GTK_EXE_PREFIX", root, TRUE);
    bundle_path("XDG_DATA_DIRS", root, "share");
    bundle_path("GSETTINGS_SCHEMA_DIR", root, "share/glib-2.0/schemas");
    bundle_path("GTK_PATH", root, "lib/gtk-4.0");
    bundle_path("GIO_MODULE_DIR", root, "lib/gio/modules");
#ifdef __APPLE__
    g_setenv("GSETTINGS_BACKEND", "memory", TRUE);
    bundle_path("FONTCONFIG_PATH", root, "etc/fonts");
    bundle_path("FONTCONFIG_FILE", root, "etc/fonts/fonts.conf");
    bundle_path("LIBTHAI_DICTDIR", root, "share/libthai");
    bundle_path("GDK_PIXBUF_MODULE_FILE", root, "lib/gdk-pixbuf-2.0/loaders.cache");
    bundle_path("GDK_PIXBUF_MODULEDIR", root, "../Frameworks");
#endif
    g_free(root);
    return TRUE;
}

static gboolean check_bundle(gboolean smoke)
{
    GtkIconTheme *theme = gtk_icon_theme_get_for_display(gdk_display_get_default());
#ifdef G_OS_WIN32
    char *icons = g_build_filename(g_getenv("GTK_DATA_PREFIX"), "share", "gtk-icons.gresource", NULL);
    GError *error = NULL;
    GResource *resource = g_resource_load(icons, &error);
    g_free(icons);
    if (!resource) {
        g_printerr("Cannot load bundled GTK icons: %s\n", error->message);
        g_error_free(error);
        return FALSE;
    }
    g_resources_register(resource);
    g_resource_unref(resource);
    gtk_icon_theme_add_resource_path(theme, "/org/fyodor/icons");
#endif
    if (!smoke) return TRUE;
    GSettingsSchemaSource *source = g_settings_schema_source_get_default();
    GSettingsSchema *schema = source ? g_settings_schema_source_lookup(
        source, "org.gtk.gtk4.Settings.FileChooser", TRUE) : NULL;
    if (!schema) {
        g_printerr("Bundled GTK file chooser schema is missing.\n");
        return FALSE;
    }
    g_settings_schema_unref(schema);
    for (int i = 0; i < PAGE_COUNT; ++i) {
#ifdef __APPLE__
        if (i != PAGE_RESOURCES) continue;
#endif
        if (!gtk_icon_theme_has_icon(theme, destinations[i].icon)) {
            g_printerr("Missing GTK icon: %s\n", destinations[i].icon);
            return FALSE;
        }
    }
    return TRUE;
}
#endif

char *sibling(Workspace *app, const char *name)
{
    if (!app->bin || !g_path_is_absolute(app->bin)) return NULL;
#ifdef G_OS_WIN32
    char *exe = g_strconcat(name, ".exe", NULL);
    char *path = g_build_filename(app->bin, exe, NULL);
    if (!g_file_test(path, G_FILE_TEST_IS_REGULAR)) {
        g_free(path);
        path = g_build_filename(app->bin, "backend", exe, NULL);
    }
    g_free(exe);
#else
    char *path = g_build_filename(app->bin, name, NULL);
#endif
    return path;
}

static int run(int argc, char **argv)
{
    Workspace app = { .scope = FYODOR_DEFAULT_NAMESPACE };
    gboolean smoke = FALSE;
    Page initial = PAGE_COUNT;
    const char *usage = "fyodor gui [--store PATH] [--namespace NAME] [--model PATH] [--device NAME] [--engine nya|taffy] [--page NAME] [--smoke-test]\n"
        "  Devices (when built): cpu, cuda, vulkan, rocm, mlx.\n"
        "  Pages: overview, chat, models, inference, playground, writing, resources, context, explore,\n"
        "         tavern, datasets, training, evaluations, agents, workflows, benchmarks, logs, api, settings.\n";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { g_print("%s", usage); return 0; }
        if (!strcmp(argv[i], "--smoke-test")) { smoke = TRUE; continue; }
        if (i + 1 >= argc || !*argv[i + 1] || g_str_has_prefix(argv[i + 1], "--")) {
            g_printerr("%s", usage);
            return 2;
        }
        if (!strcmp(argv[i], "--page")) {
            initial = find_page(argv[++i]);
            if (initial == PAGE_COUNT) { g_printerr("%s", usage); return 2; }
        } else if (!strcmp(argv[i], "--store")) app.path = argv[++i];
        else if (!strcmp(argv[i], "--namespace")) app.scope = argv[++i];
        else if (!strcmp(argv[i], "--model")) app.model_path = argv[++i];
        else if (!strcmp(argv[i], "--engine")) {
            app.launch_engine = argv[++i];
            if (strcmp(app.launch_engine, "nya") && strcmp(app.launch_engine, "taffy")) {
                g_printerr("Choose --engine nya or --engine taffy.\n");
                return 2;
            }
        } else if (!strcmp(argv[i], "--device")) {
            app.device = argv[++i];
            if (!nya_compute_backend_compiled(app.device)) {
                g_printerr("Unknown or unavailable compute provider: %s\n", app.device);
                return 2;
            }
        } else { g_printerr("%s", usage); return 2; }
    }
    if (app.device && !app.launch_engine) app.launch_engine = "nya";
    if (app.device && !g_strcmp0(app.launch_engine, "taffy") &&
        strcmp(app.device, "cpu") && strcmp(app.device, "cuda")) {
        g_printerr("Taffy supports --device cpu and --device cuda.\n");
        return 2;
    }
    if (smoke && app.device && strcmp(app.device, "cpu")) {
        nya_compute_open_status status;
        nya_compute_context *probe = nya_compute_create_for_status(app.device, &status);
        if (!probe) {
            g_printerr("Cannot initialize %s for the desktop test (status %d).\n", app.device, (int)status);
            return status == NYA_COMPUTE_OPEN_INIT_FAILED ? 77 : 1;
        }
        nya_compute_free(probe);
    }
    if (!*app.scope || strlen(app.scope) > 64) { g_printerr("Invalid namespace length.\n"); return 2; }
    for (const char *p = app.scope; *p; ++p) {
        if (!g_ascii_isalnum(*p) && *p != '-' && *p != '_') {
            g_printerr("Use letters, digits, hyphens and underscores in a namespace.\n");
            return 2;
        }
    }
    char *tmp = smoke ? g_dir_make_tmp("fyodor-gui-XXXXXX", NULL) : NULL;
#ifndef G_OS_WIN32
    /* A macOS TMPDIR under /var passes through a symlink. Resolve just the
     * test directory so SQLite's no-follow policy still protects chat files. */
    if (tmp) {
        char *physical = realpath(tmp, NULL);
        if (!physical) g_rmdir(tmp);
        g_free(tmp);
        tmp = g_strdup(physical);
        free(physical);
    }
#endif
    if (smoke && !tmp) return 1;
    char *bin = binary_dir(argv[0]);
    app.bin = bin;
#if defined(G_OS_WIN32) || defined(__APPLE__)
    gboolean bundled = configure_bundle(bin);
#endif
    char *test_file = tmp ? g_build_filename(tmp, "workspace.db", NULL) : NULL;
    char *default_path = !app.path && !smoke ? fyodor_workspace_path() : NULL;
    if (smoke) app.path = test_file;
    else if (!app.path) app.path = default_path;
    if (!app.path || fyodor_store_open(app.path, &app.store) != FYODOR_STORE_OK) {
        g_printerr("Unable to open the workspace. Check the path and permissions.\n");
        app.exit_status = 1;
    } else {
        app.model_path = g_strdup(app.model_path);
        app.testing = smoke;
        app.loop = g_main_loop_new(NULL, FALSE);
        app.prefs = g_key_file_new();
        char *prefs = g_strdup_printf("%s.%s.ini", app.path, app.scope);
        if (!smoke) g_key_file_load_from_file(app.prefs, prefs, G_KEY_FILE_NONE, NULL);
        nya_model_registry_init(&app.models);
        configure_inference(&app);
        if (!gtk_init_check()) {
            g_printerr("Fyodor needs a graphical display.\n");
            app.exit_status = 1;
            g_free(prefs);
            goto finish;
        }
#if defined(G_OS_WIN32) || defined(__APPLE__)
        if (bundled && !check_bundle(smoke)) {
            app.exit_status = 1;
            g_free(prefs);
            goto finish;
        }
#endif
        char *trainer = sibling(&app, "fyodor-train");
        app.trainer = trainer;
        char *bench = sibling(&app, "fyodor-bench");
        app.bench = bench;
        if (initial == PAGE_COUNT && app.model_path) initial = PAGE_PLAYGROUND;
        if (initial == PAGE_COUNT) {
            char *last = g_key_file_get_string(app.prefs, "Desktop", "page", NULL);
            initial = find_page(last);
            g_free(last);
        }
        build_window(&app, initial);
        if (!app.exit_status) {
            if (smoke) g_timeout_add(350, smoke_test, &app);
            g_main_loop_run(app.loop);
        }
        app.closing = TRUE;
        int width, height;
        gtk_window_get_default_size(app.window, &width, &height);
        g_key_file_set_integer(app.prefs, "Desktop", "width", width);
        g_key_file_set_integer(app.prefs, "Desktop", "height", height);
        g_key_file_set_string(app.prefs, "Desktop", "page", destinations[app.active].key);
        updates_cleanup(&app);
        api_cleanup(&app);
        workflows_cleanup(&app);
        agents_cleanup(&app);
        tavern_cleanup(&app);
        evaluations_cleanup(&app);
        datasets_cleanup(&app);
        resources_cleanup(&app);
        remote_cleanup(&app);
        dashboard_cleanup(&app);
        training_cleanup(&app);
        models_cleanup(&app);
        chat_cleanup(&app);
        inference_cleanup(&app);
        if (!smoke && !app.exit_status) {
            gsize size;
            char *data = g_key_file_to_data(app.prefs, &size, NULL);
            if (!g_file_set_contents_full(prefs, data, (gssize)size, G_FILE_SET_CONTENTS_CONSISTENT, 0600, NULL))
                g_printerr("Unable to save desktop preferences.\n");
            g_free(data);
        }
        gtk_window_destroy(app.window);
        g_free(prefs);
        g_free(trainer);
        g_free(bench);
finish:
        g_key_file_free(app.prefs);
        g_main_loop_unref(app.loop);
        nya_model_registry_shutdown(&app.models);
        g_free(app.model_path);
        fyodor_resource_record_free(&app.current);
        fyodor_store_close(app.store);
    }
    g_free(bin);
    free(default_path);
    if (tmp) {
        g_remove(test_file);
        g_rmdir(tmp);
        g_free(test_file);
        g_free(tmp);
    }
    return app.exit_status;
}

int main(int argc, char **argv)
{
#ifdef G_OS_WIN32
    (void)argc;
    (void)argv;
    char **args = g_win32_get_command_line();
    int status = run((int)g_strv_length(args), args);
    g_strfreev(args);
    return status;
#else
    return run(argc, argv);
#endif
}
