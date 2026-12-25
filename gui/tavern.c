#include "gui.h"
#include "tavern_store.h"
#include <glib/gstdio.h>
#include <math.h>
#include <string.h>

typedef enum { ALPINE, MIDNIGHT, ROSE, PLAIN, THEME_COUNT } SceneTheme;
static const struct { const char *name; guint sky, horizon, shadow; } themes[] = {
    {"Alpine",   0x34596f, 0xe6b591, 0x1d394f},
    {"Midnight", 0x0a102b, 0x665383, 0x0a1632},
    {"Rose",     0x956284, 0xffe1b8, 0x412838},
    {"Plain",    0, 0, 0}
};

typedef enum { TEMPERATURE, TOP_P, TOP_K, TOKENS, SAMPLING_COUNT } Parameter;
typedef struct { double values[SAMPLING_COUNT]; } Sampling;
static const struct { const char *name; Sampling sampling; } presets[] = {
    {"Balanced", {{.85, .94, 40, 256}}},
    {"Creative", {{1.1, .98, 80, 256}}},
    {"Focused", {{.45, .88, 30, 192}}}
};
static const struct { const char *title; double min, max, step; } parameters[] = {
    {"Temperature", 0, 5, .01}, {"Top P", .001, 1, .001},
    {"Top K", 0, 1000000, 1}, {"Reply tokens", 1, 4096, 1}
};

typedef struct {
    TavernStore store;
    GtkWidget *top, *title, *portrait, *subtitle, *feed, *scroll, *output;
    GtkWidget *composer, *send, *actions, *status, *recovery, *background;
    GtkWidget *scene_buttons[THEME_COUNT], *image_button, *text_size, *hint, *mode_buttons[4];
    GtkWidget *stage, *speakers;
    GdkPixbuf *wallpaper;
    char *background_record;
    GRegex *format;
    SceneTheme theme;
    int message_px;
    Sampling sampling, custom;
    gboolean shared_sampling, has_custom;
    gboolean updating, dirty, pending;
    guint save_timer, scroll_timer, limit;
    TavernMode mode;
} Tavern;

typedef enum {
    CARDS, PERSONAS, STORIES, CREATE, DUPLICATE, EDIT, WORLD, NOTES, LORE, PREVIEW,
    MESSAGE, HELP, IMPORT_CARD, IMPORT_LORE, IMPORT_CHAT, EXPORT_CARD, EXPORT_PNG,
    EXPORT_LORE, EXPORT_CHAT, PORTRAIT, BACKDROP, GENERATION, INFERENCE, NEW_STORY
} Action;

static void paint(Workspace *app);
static void tv_send(GtkWidget *source, Workspace *app);
static void browser(Workspace *app, Action kind);
static void editor(Workspace *app, Action kind, const char *category, const char *doc, int index);
static void file_dialog(Workspace *app, Action action, const char *category);
static void ask_delete(Workspace *app, const char *kind, const char *doc);
static GdkPixbuf *from_text(const char *base64, int limit);
static void sync_backdrop(Tavern *tv);

static GtkWidget *compact_button(const char *name, GCallback action, Workspace *app)
{
    GtkWidget *b = button(name, "flat", action, app);
    gtk_widget_add_css_class(b, "chat-tool");
    return b;
}

static GtkWidget *caption(const char *text, const char *style)
{
    GtkWidget *w = label(text, style);
    gtk_widget_set_hexpand(w, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(w), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(w), 1);
    return w;
}

static GtkWidget *prose(const char *text, const char *style)
{
    GtkWidget *w = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(w), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(w), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_width_chars(GTK_LABEL(w), 1);
    gtk_label_set_selectable(GTK_LABEL(w), TRUE);
    return w;
}

static void report(Tavern *tv, const char *message)
{
    gtk_label_set_text(GTK_LABEL(tv->status), message);
    gtk_widget_set_tooltip_text(tv->status, message);
}

static void gradient_stop(cairo_pattern_t *gradient, double progress, guint color, double alpha)
{
    cairo_pattern_add_color_stop_rgba(gradient, progress, ((color >> 16) & 255) / 255.0,
                                     ((color >> 8) & 255) / 255.0, (color & 255) / 255.0, alpha);
}

/* Draw the same landscape in the picker and behind the conversation. The
 * silhouette uses normalized coordinates, but the sun always stays round. */
static void landscape(cairo_t *cr, int width, int height, SceneTheme theme)
{
    if (width <= 0 || height <= 0 || theme == PLAIN) return;
    static const double peaks[][2] = {
        {0,.38}, {.04,.42}, {.09,.33}, {.13,.41}, {.17,.37}, {.24,.52}, {.29,.50}, {.32,.53},
        {.45,.57}, {.49,.51}, {.64,.62}, {.70,.60}, {.80,.40}, {.84,.45}, {.91,.26}, {.95,.34},
        {1,.30}, {1,1}, {0,1}
    };
    cairo_pattern_t *sky = cairo_pattern_create_linear(0, 0, 0, height);
    gradient_stop(sky, 0, themes[theme].sky, 1);
    gradient_stop(sky, .62, themes[theme].horizon, 1);
    gradient_stop(sky, 1, themes[theme].shadow, 1);
    cairo_set_source(cr, sky);
    cairo_paint(cr);
    cairo_pattern_destroy(sky);
    double x = width > 1030 ? (width - 840) * .25 : .16 * width;
    double y = .21 * height, radius = .19 * MIN(width, height);
    if (theme == MIDNIGHT) {
        for (int i = 1; i < 76; i++) {
            double a = ((i * 2137) % 3571) / 3571.0, b = ((i * i * 29) % 1303) / 1303.0;
            cairo_set_source_rgba(cr, 1, .94, .84, .68 - .58 * b);
            cairo_arc(cr, a * width, b * height * .44, MAX(.28, width / 1380.0) * (1 + i % 3 * .35), 0, 2 * G_PI);
            cairo_fill(cr);
        }
    }
    cairo_pattern_t *sun = cairo_pattern_create_radial(x, y, 0, x, y, radius);
    gradient_stop(sun, 0, 0xfff2d3, 1);
    gradient_stop(sun, .22, 0xfff2d3, 1);
    gradient_stop(sun, .23, 0xffe8b6, .28);
    gradient_stop(sun, 1, 0xffe8b6, 0);
    cairo_set_source(cr, sun);
    cairo_paint(cr);
    cairo_pattern_destroy(sun);
    /* A faint ridge beyond the near silhouette adds depth through the pass. */
    cairo_set_source_rgba(cr, ((themes[theme].shadow >> 16) & 255) / 255.,
                          ((themes[theme].shadow >> 8) & 255) / 255., (themes[theme].shadow & 255) / 255., .18);
    cairo_move_to(cr, width, height);
    for (guint i = 0; i + 2 < G_N_ELEMENTS(peaks); ++i)
        cairo_line_to(cr, (1 - peaks[i][0]) * width, (.8 * peaks[i][1] + .02) * height);
    cairo_line_to(cr, 0, height);
    cairo_fill(cr);
    cairo_pattern_t *mountains = cairo_pattern_create_linear(0, .24 * height, .02 * width, .57 * height);
    gradient_stop(mountains, 0, themes[theme].horizon, 1);
    gradient_stop(mountains, 1, themes[theme].shadow, 1);
    cairo_set_source(cr, mountains);
    for (guint i = 0; i < G_N_ELEMENTS(peaks); ++i)
        cairo_line_to(cr, peaks[i][0] * width, peaks[i][1] * height);
    cairo_close_path(cr);
    cairo_fill(cr);
    cairo_pattern_destroy(mountains);
}

static void image_cover(cairo_t *cr, GdkPixbuf *image, int width, int height)
{
    int w = gdk_pixbuf_get_width(image), h = gdk_pixbuf_get_height(image);
    double scale = MAX((double)width / w, (double)height / h);
    if (scale <= 0) return;
    cairo_save(cr);
    cairo_translate(cr, (width - w * scale) / 2, (height - h * scale) / 2);
    cairo_scale(cr, scale, scale);
    gdk_cairo_set_source_pixbuf(cr, image, 0, 0);
    cairo_paint(cr);
    cairo_restore(cr);
}

static void draw_scene(GtkDrawingArea *area, cairo_t *cr, int width, int height, gpointer data)
{
    Tavern *tv = data;
    if (GTK_WIDGET(area) == tv->background) {
        if (tv->wallpaper) image_cover(cr, tv->wallpaper, width, height);
        else landscape(cr, width, height, tv->theme);
    } else {
        SceneTheme theme = (SceneTheme)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(area), "theme"));
        if (theme == PLAIN) {
            cairo_set_source_rgba(cr, .5, .5, .5, .12);
            cairo_paint(cr);
        } else landscape(cr, width, height, theme);
    }
}

static gboolean position_stage(GtkOverlay *overlay, GtkWidget *child, GtkAllocation *bounds, Tavern *tv)
{
    if (child != tv->stage) return FALSE;
    int width = gtk_widget_get_width(GTK_WIDGET(overlay));
    int height = gtk_widget_get_height(GTK_WIDGET(overlay));
    int gap = width < 550 ? 7 : 16;
    int w = MIN(840, MAX(1, width - gap * 2));
    *bounds = (GtkAllocation){(width - w) / 2, 0, w, height};
    return TRUE;
}

static void sync_backdrop(Tavern *tv)
{
    for (guint i = 0; i < THEME_COUNT; ++i) {
        gboolean selected = !tv->wallpaper && i == (guint)tv->theme;
        GtkWidget *button = tv->scene_buttons[i];
        if (selected) gtk_widget_add_css_class(button, "tavern-active");
        else gtk_widget_remove_css_class(button, "tavern-active");
        gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(button), selected);
    }
    gtk_button_set_label(GTK_BUTTON(tv->image_button), tv->wallpaper ? "Replace background image" : "Choose background image");
    gtk_widget_queue_draw(tv->background);
}

static void select_theme(GtkWidget *source, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    SceneTheme theme = (SceneTheme)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "theme"));
    /* A preset replaces a custom image. Don't remove another session's image
     * when this window was only displaying a built-in scene. */
    if (tv->background_record) {
        if (!tv_remove(s, "background", tv->background_record)) {
            sync_backdrop(tv);
            report(tv, "Could not clear the custom background.");
            return;
        }
        g_clear_pointer(&tv->background_record, g_free);
        g_clear_object(&tv->wallpaper);
    }
    tv->theme = theme;
    g_key_file_set_string(app->prefs, "Tavern", "theme", themes[theme].name);
    sync_backdrop(tv);
}

static void apply_size(GtkWidget *body, int px)
{
    PangoAttrList *styles = gtk_label_get_attributes(GTK_LABEL(body));
    PangoAttrList *next = styles ? pango_attr_list_copy(styles) : pango_attr_list_new();
    pango_attr_list_change(next, pango_attr_size_new_absolute(px * PANGO_SCALE));
    gtk_label_set_attributes(GTK_LABEL(body), next);
    pango_attr_list_unref(next);
}

static void change_size(GtkSpinButton *spin, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    tv->message_px = gtk_spin_button_get_value_as_int(spin);
    g_key_file_set_integer(app->prefs, "Tavern", "size", tv->message_px);
    for (GtkWidget *row = gtk_widget_get_first_child(tv->feed); row; row = gtk_widget_get_next_sibling(row)) {
        GtkWidget *body = g_object_get_data(G_OBJECT(row), "prose");
        if (body) apply_size(body, tv->message_px);
    }
}

static void pick_image(GtkWidget *source, Workspace *app)
{
    GtkWidget *popup = gtk_widget_get_ancestor(source, GTK_TYPE_POPOVER);
    if (popup) gtk_popover_popdown(GTK_POPOVER(popup));
    file_dialog(app, BACKDROP, NULL);
}

static GtkWidget *backdrop_menu(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    GtkWidget *menu = gtk_menu_button_new();
    gtk_menu_button_set_label(GTK_MENU_BUTTON(menu), "Backdrop");
    gtk_widget_set_tooltip_text(menu, "Tavern scene and text size");
    GtkWidget *popover = gtk_popover_new();
    GtkWidget *panel = box(GTK_ORIENTATION_VERTICAL, 9, "tavern-scenes");
    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_homogeneous(GTK_GRID(grid), TRUE);
    gtk_grid_set_column_spacing(GTK_GRID(grid), 8);
    gtk_grid_set_row_spacing(GTK_GRID(grid), 8);
    for (guint i = 0; i < THEME_COUNT; ++i) {
        GtkWidget *tile = gtk_toggle_button_new();
        GtkWidget *group = box(GTK_ORIENTATION_VERTICAL, 5, NULL);
        GtkWidget *swatch = gtk_drawing_area_new();
        gtk_widget_set_size_request(swatch, 112, 52);
        g_object_set_data(G_OBJECT(swatch), "theme", GUINT_TO_POINTER(i));
        gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(swatch), draw_scene, tv, NULL);
        append(group, swatch);
        GtkWidget *name = label(themes[i].name, "name");
        gtk_widget_set_halign(name, GTK_ALIGN_CENTER);
        append(group, name);
        gtk_button_set_child(GTK_BUTTON(tile), group);
        g_object_set_data(G_OBJECT(tile), "theme", GUINT_TO_POINTER(i));
        g_signal_connect(tile, "clicked", G_CALLBACK(select_theme), app);
        gtk_grid_attach(GTK_GRID(grid), tile, (int)(i % 2), (int)(i / 2), 1, 1);
        tv->scene_buttons[i] = tile;
    }
    append(panel, grid);
    tv->image_button = button("Choose background image", NULL, G_CALLBACK(pick_image), app);
    gtk_widget_set_tooltip_text(tv->image_button, "Local PNG, JPEG or WebP up to 12 MiB. Choose a theme to clear the image.");
    append(panel, tv->image_button);
    GtkWidget *line = box(GTK_ORIENTATION_HORIZONTAL, 8, NULL);
    GtkWidget *title = label("Message size (px)", "name");
    gtk_widget_set_hexpand(title, TRUE);
    append(line, title);
    tv->text_size = gtk_spin_button_new_with_range(12, 26, 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tv->text_size), tv->message_px);
    gtk_editable_set_width_chars(GTK_EDITABLE(tv->text_size), 2);
    g_signal_connect(tv->text_size, "value-changed", G_CALLBACK(change_size), app);
    append(line, tv->text_size);
    append(panel, line);
    GtkWidget *container = scroll(panel);
    gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(container), 322);
    gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(container), TRUE);
    gtk_popover_set_child(GTK_POPOVER(popover), container);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(menu), popover);
    return menu;
}

/* Parse a deliberately small subset of roleplay formatting. Text goes
 * straight into a label with Pango attributes. No HTML or links are active. */
static GtkWidget *message_text(Tavern *tv, const char *text)
{
    GMatchInfo *matches = NULL;
    g_regex_match(tv->format, text, 0, &matches);
    GString *result = g_string_new(NULL);
    PangoAttrList *styles = pango_attr_list_new();
    int cursor = 0;
    for (int i = 0; i < 2048 && g_match_info_matches(matches); ++i) {
        int start, end, first, last;
        g_match_info_fetch_pos(matches, 0, &start, &end);
        g_string_append_len(result, text + cursor, start - cursor);
        PangoAttribute *emphasis;
        if (g_match_info_fetch_pos(matches, 1, &first, &last) && first >= 0) emphasis = pango_attr_weight_new(PANGO_WEIGHT_BOLD);
        else if (g_match_info_fetch_pos(matches, 2, &first, &last) && first >= 0) emphasis = pango_attr_style_new(PANGO_STYLE_ITALIC);
        else { first = start; last = end; emphasis = pango_attr_weight_new(PANGO_WEIGHT_MEDIUM); }
        emphasis->start_index = (guint)result->len;
        g_string_append_len(result, text + first, last - first);
        emphasis->end_index = (guint)result->len;
        pango_attr_list_insert(styles, emphasis);
        cursor = end;
        g_match_info_next(matches, NULL);
    }
    g_match_info_free(matches);
    g_string_append(result, text + cursor);
    GtkWidget *body = prose(result->str, NULL);
    pango_attr_list_insert(styles, pango_attr_size_new_absolute(tv->message_px * PANGO_SCALE));
    gtk_label_set_attributes(GTK_LABEL(body), styles);
    pango_attr_list_unref(styles);
    g_string_free(result, TRUE);
    return body;
}

static void unqueue(guint *id)
{
    if (*id) g_source_remove(*id);
    *id = 0;
}

static gboolean store_change(Workspace *app, char *scene, gboolean create)
{
    Tavern *tv = app->tavern_state;
    if (!tv_commit(&tv->store, scene, create)) {
        report(tv, "Could not save this story. It may have changed elsewhere.");
        return FALSE;
    }
    if (create) tv->limit = 40;
    paint(app);
    return TRUE;
}

gboolean tavern_flush(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    if (!tv || !tv->dirty) return TRUE;
    unqueue(&tv->save_timer);
    TavernStore *s = &tv->store;
    char *draft = contents(tv->composer);
    char *scene = tv_json(s, "SELECT json_set(?1,'$.draft',?2)", s->scene, draft);
    g_free(draft);
    if (!tv_commit(s, scene, FALSE)) {
        report(tv, "Changes conflict with another revision. Save a copy or reload.");
        gtk_widget_set_visible(tv->recovery, TRUE);
        return FALSE;
    }
    tv->dirty = FALSE;
    gtk_widget_set_visible(tv->recovery, FALSE);
    return TRUE;
}

static gboolean flush_later(gpointer data)
{
    Workspace *app = data;
    Tavern *tv = app->tavern_state;
    tv->save_timer = 0;
    tavern_flush(app);
    return G_SOURCE_REMOVE;
}

static void draft_changed(GtkTextBuffer *source, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    gtk_widget_set_visible(tv->hint, !gtk_text_buffer_get_char_count(source));
    if (tv->updating || tv->pending) return;
    tv->dirty = TRUE;
    unqueue(&tv->save_timer);
    tv->save_timer = g_timeout_add(450, flush_later, app);
}

static void recover(GtkWidget *source, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    if (g_object_get_data(G_OBJECT(source), "copy")) {
        char *id = g_uuid_string_random(), *draft = contents(tv->composer);
        char *scene = tv_json(s, "SELECT json_set(?1,'$.id',?2,'$.title','Recovered story','$.draft',?3)",
                              s->scene, id, draft);
        g_free(id);
        g_free(draft);
        if (!tv_commit(s, scene, TRUE)) { report(tv, "Could not save a copy."); return; }
    } else {
        char *id = tv_field(s, s->scene, "$.id");
        gboolean ok = tv_switch(s, id);
        g_free(id);
        if (!ok) { report(tv, "Cannot reload this story."); return; }
    }
    tv->dirty = FALSE;
    unqueue(&tv->save_timer);
    gtk_widget_set_visible(tv->recovery, FALSE);
    paint(app);
}

static void new_story(Workspace *app, const char *card)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    char *scene = tv_new_scene(s, card ? card : s->card, s->persona);
    if (!card) {
        char *with_cast = tv_json(s, "SELECT json_set(?1,'$.cast',json(?2->'cast'))", scene, s->scene);
        g_free(scene);
        scene = with_cast;
    }
    store_change(app, scene, TRUE);
}

static const char *architecture(Workspace *app)
{
    if (app->run || app->loading || !app->model_path) return NULL;
    for (size_t i = 0; i < app->models.count; ++i)
        if (!strcmp(app->models.models[i].path, app->model_path)) return app->models.models[i].architecture;
    return NULL;
}

static void generated(Workspace *app, gboolean success, const char *message)
{
    Tavern *tv = app->tavern_state;
    char *reply = contents(tv->output);
    tv->pending = FALSE;
    gboolean saved = TRUE;
    if (*g_strstrip(reply)) {
        saved = tv_commit(&tv->store, tv_complete(&tv->store, tv->mode, reply), FALSE);
    }
    paint(app);
    if (!saved) {
        /* Keep the answer accessible even on a concurrent write or full disk. */
        char *draft = contents(tv->composer);
        char *both = g_strconcat(draft, *draft ? "\n\n" : "", reply, NULL);
        set_contents(tv->composer, both);
        g_free(draft);
        g_free(both);
        report(tv, "Reply kept in your draft. Saving the story failed.");
    } else report(tv, !*reply && success ? "The model returned an empty reply." : message);
    g_free(reply);
}

static void generate(Workspace *app, TavernMode mode)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    if (tv->pending || !tavern_flush(app)) return;
    if (app->run || app->loading) { report(tv, "Wait for the current request to finish."); return; }
    if (!app->model_path || !*app->model_path) { report(tv, "Choose a model in Models, then click Reply."); return; }
    char *role = tv_field(s, s->scene, "$.messages[#-1].role");
    gboolean valid = (mode != TV_CONTINUE && mode != TV_REGENERATE) || !strcmp(role, "assistant");
    g_free(role);
    if (!valid) { report(tv, "Choose a story ending with a character reply."); return; }
    char *draft = tv_field(s, s->scene, "$.draft");
    valid = mode != TV_IMPERSONATE || !*g_strstrip(draft);
    g_free(draft);
    if (!valid) { report(tv, "Send or clear your draft first."); return; }
    char *prompt = tv_prompt(s, mode, architecture(app));
    tv->mode = mode;
    tv->pending = TRUE;
    paint(app);
    report(tv, "Generating…");
    gboolean started;
    if (tv->shared_sampling) started = run_prompt(app, prompt, tv->output, generated);
    else {
        const double *values = tv->sampling.values;
        nya_generation_request request = {.prompt = prompt, .max_tokens = (size_t)values[TOKENS],
            .top_k = (size_t)values[TOP_K], .top_p = (float)values[TOP_P], .temperature = (float)values[TEMPERATURE],
            .seed = ((uint64_t)g_random_int() << 32) | g_random_int()};
        started = run_configured(app, &request, tv->output, generated);
    }
    if (!started) generated(app, FALSE, "Check the model and inference settings.");
    g_free(prompt);
}

static void generate_clicked(GtkWidget *source, Workspace *app)
{
    generate(app, (TavernMode)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "mode")));
}

static void tv_send(GtkWidget *source, Workspace *app)
{
    (void)source;
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    if (tv->pending) { cancel_generation(app); return; }
    if (!tavern_flush(app)) return;
    char *value = g_strstrip(contents(tv->composer));
    if (!*value) { g_free(value); return; }
    const char *commands[] = {"/sys","/as","/send","/note","/new","/continue","/regenerate","/impersonate","/help"};
    gsize n = strcspn(value, " \r\n\t");
    guint op = 0;
    while (op < G_N_ELEMENTS(commands) && (strlen(commands[op]) != n || strncmp(commands[op], value, n))) ++op;
    const char *argument = value + n;
    while (g_ascii_isspace(*argument)) ++argument;
    if (op < 3) {
        const char *roles[] = {"system", "assistant", "user"};
        if (!*argument) report(tv, "Add text after the command.");
        else store_change(app, tv_add(s, roles[op], argument, TRUE), FALSE);
    } else if (op == 3) {
        store_change(app, tv_json(s, "SELECT json_set(?1,'$.draft','','$.note',?2)", s->scene, argument), FALSE);
    } else if (op < G_N_ELEMENTS(commands)) {
        if (store_change(app, tv_json(s, "SELECT json_set(?1,'$.draft','')", s->scene), FALSE)) {
            if (op == 4) new_story(app, NULL);
            else if (op == 8) editor(app, HELP, NULL, NULL, -1);
            else generate(app, op == 5 ? TV_CONTINUE : op == 6 ? TV_REGENERATE : TV_IMPERSONATE);
        }
    } else if (store_change(app, tv_add(s, "user", value, TRUE), FALSE)) generate(app, TV_REPLY);
    g_free(value);
}

static gboolean on_key(GtkEventControllerKey *controller, guint key, guint code, GdkModifierType mods, Workspace *app)
{
    (void)controller;
    (void)code;
    if ((key != GDK_KEY_Return && key != GDK_KEY_KP_Enter) || (mods & GDK_SHIFT_MASK)) return FALSE;
    tv_send(NULL, app);
    return TRUE;
}

static void turn_action(GtkWidget *source, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    if (tv->pending || !tavern_flush(app)) return;
    int index = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "index"));
    int op = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "op"));
    char path[64];
    g_snprintf(path, sizeof(path), "$.messages[%d]", index);
    char *turn = tv_field(s, s->scene, path);
    char *text = tv_json(s, "SELECT json_extract(?1,'$.choices['||(?1->>'index')||']')", turn);
    if (!text) { g_free(turn); return; }
    if (op == 0) {
        gdk_clipboard_set_text(gtk_widget_get_clipboard(source), text);
        report(tv, "Message copied.");
    } else if (op == 1) editor(app, MESSAGE, "message", text, index);
    else if (op == 2) {
        char *id = g_uuid_string_random(), *pos = g_strdup_printf("%d", index);
        char *scene = tv_json(s, "SELECT json_set(?1,'$.id',?2,'$.title',substr(?1->>'title',1,140)||' · Branch',"
            "'$.draft','','$.messages',(SELECT json_group_array(json(value)) FROM json_each(?1,'$.messages') "
            "WHERE key<=cast(?3 AS INTEGER)))", s->scene, id, pos);
        store_change(app, scene, TRUE);
        g_free(id);
        g_free(pos);
    } else if (op == 3) ask_delete(app, "message", path);
    else {
        char *updated = tv_json(s, "WITH v(n) AS (SELECT json_array_length(?1,'$.choices')) SELECT json_set(?1,"
            "'$.index',((?1->>'index')+n+cast(?2 AS INTEGER))%n) FROM v", turn, op == 4 ? "-1" : "1");
        store_change(app, tv_json(s, "SELECT json_set(?1,?2,json(?3))", s->scene, path, updated), FALSE);
        g_free(updated);
    }
    g_free(text);
    g_free(turn);
}

static GtkWidget *turn_button(Workspace *app, const char *title, int index, int op)
{
    GtkWidget *b = compact_button(title, G_CALLBACK(turn_action), app);
    g_object_set_data(G_OBJECT(b), "index", GINT_TO_POINTER(index));
    g_object_set_data(G_OBJECT(b), "op", GINT_TO_POINTER(op));
    return b;
}

static gboolean to_end(gpointer data)
{
    Tavern *tv = data;
    tv->scroll_timer = 0;
    GtkAdjustment *pos = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(tv->scroll));
    gtk_adjustment_set_value(pos, gtk_adjustment_get_upper(pos));
    return G_SOURCE_REMOVE;
}

static void older(GtkWidget *source, Workspace *app)
{
    (void)source;
    Tavern *tv = app->tavern_state;
    tv->limit += 40;
    paint(app);
    unqueue(&tv->scroll_timer);
    GtkAdjustment *pos = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(tv->scroll));
    gtk_adjustment_set_value(pos, 0);
}

static char *initials(const char *text)
{
    GString *out = g_string_new(NULL);
    gboolean inside = FALSE;
    int letters = 0;
    for (const char *p = text; *p && letters < 2; p = g_utf8_next_char(p)) {
        gunichar ch = g_utf8_get_char(p);
        if (g_unichar_isspace(ch)) inside = FALSE;
        else if (!inside) {
            inside = TRUE;
            g_string_append_unichar(out, g_unichar_toupper(ch));
            ++letters;
        }
    }
    return g_string_free(out, FALSE);
}

static void draw_avatar(GtkDrawingArea *area, cairo_t *cr, int w, int h, gpointer data)
{
    (void)data;
    if (w <= 0 || h <= 0) return;
    GdkPixbuf *pixels = g_object_get_data(G_OBJECT(area), "pixels");
    const char *text = g_object_get_data(G_OBJECT(area), "name");
    double r = MIN(w, h) * .24;
    cairo_arc(cr, w - r, r, r, -G_PI_2, 0);
    cairo_arc(cr, w - r, h - r, r, 0, G_PI_2);
    cairo_arc(cr, r, h - r, r, G_PI_2, G_PI);
    cairo_arc(cr, r, r, r, G_PI, 1.5 * G_PI);
    cairo_close_path(cr);
    cairo_clip(cr);
    if (pixels) { image_cover(cr, pixels, w, h); return; }
    const guint tones[] = {0x365e76, 0x885030, 0x2f6660, 0x734a66, 0x4b4984};
    guint tone = tones[g_utf8_get_char(text) % G_N_ELEMENTS(tones)];
    cairo_pattern_t *fill = cairo_pattern_create_linear(0, 0, w, h);
    gradient_stop(fill, 0, tone, .80);
    gradient_stop(fill, 1, tone, 1);
    cairo_set_source(cr, fill);
    cairo_paint(cr);
    cairo_pattern_destroy(fill);
    char *monogram = initials(text);
    PangoLayout *layout = gtk_widget_create_pango_layout(GTK_WIDGET(area), monogram);
    PangoFontDescription *face = pango_font_description_from_string("Georgia Bold");
    pango_font_description_set_absolute_size(face, .37 * MIN(w, h) * PANGO_SCALE);
    pango_layout_set_font_description(layout, face);
    pango_font_description_free(face);
    int width, height;
    pango_layout_get_pixel_size(layout, &width, &height);
    cairo_move_to(cr, (w - width) * .5, (h - height) * .5);
    cairo_set_source_rgb(cr, 1, 1, 1);
    pango_cairo_show_layout(cr, layout);
    g_object_unref(layout);
    g_free(monogram);
}

static GtkWidget *avatar(const char *name, GdkPixbuf *image, int size)
{
    GtkWidget *view = gtk_drawing_area_new();
    gtk_widget_set_size_request(view, size, size);
    gtk_widget_set_valign(view, GTK_ALIGN_CENTER);
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(view), draw_avatar, NULL, NULL);
    g_object_set_data_full(G_OBJECT(view), "name", g_strdup(name), g_free);
    if (image) g_object_set_data_full(G_OBJECT(view), "pixels", g_object_ref(image), g_object_unref);
    return view;
}

static void speak_as(GtkWidget *source, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    if (tv->pending || !tavern_flush(app)) return;
    const char *id = g_object_get_data(G_OBJECT(source), "id");
    gtk_menu_button_popdown(GTK_MENU_BUTTON(tv->speakers));
    store_change(app, tv_json(&tv->store, "SELECT json_set(?1,'$.speaker',?2) WHERE "
        "?2 IN (SELECT value FROM json_each(?1,'$.cast'))", tv->store.scene, id), FALSE);
}

/* Each portrait is decoded once for the visible cast and shared between
 * the header and all turns. Historical actors still get their initials. */
static GHashTable *cast_portraits(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    GHashTable *pictures = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, g_object_unref);
    sqlite3_stmt *rows = tv_query(s, "SELECT id,body->>'name',body->>'portrait',kind='card' FROM tavern "
        "WHERE scope=?1 AND (id=(?2->>'persona') OR id IN (SELECT value FROM json_each(?2,'$.cast')))", app->scope, s->scene);
    GtkWidget *popover = gtk_popover_new();
    GtkWidget *list = box(GTK_ORIENTATION_VERTICAL, 2, NULL);
    guint count = 0;
    while (rows && sqlite3_step(rows) == SQLITE_ROW) {
        const char *id = tv_column(rows, 0), *name = tv_column(rows, 1);
        GdkPixbuf *picture = from_text(tv_column(rows, 2), 92);
        if (picture) g_hash_table_insert(pictures, g_strdup(id), picture);
        if (sqlite3_column_int(rows, 3)) {
            GtkWidget *item = button(name, "flat", G_CALLBACK(speak_as), app);
            GtkLabel *text = GTK_LABEL(gtk_button_get_child(GTK_BUTTON(item)));
            gtk_label_set_ellipsize(text, PANGO_ELLIPSIZE_END);
            gtk_label_set_max_width_chars(text, 20);
            g_object_set_data_full(G_OBJECT(item), "id", g_strdup(id), g_free);
            append(list, item);
            ++count;
        }
    }
    sqlite3_finalize(rows);
    GtkWidget *container = scroll(list);
    gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(container), 230);
    gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(container), TRUE);
    gtk_popover_set_child(GTK_POPOVER(popover), container);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(tv->speakers), popover);
    gtk_widget_set_visible(tv->speakers, count > 1);
    gtk_widget_set_sensitive(tv->speakers, !tv->pending);
    return pictures;
}

static void add_turn(Workspace *app, sqlite3_stmt *rows, GHashTable *pictures)
{
    Tavern *tv = app->tavern_state;
    int index = sqlite3_column_int(rows, 0);
    const char *name = tv_column(rows, 1), *role = tv_column(rows, 2);
    GtkWidget *card = box(GTK_ORIENTATION_VERTICAL, 6, "chat-card");
    gtk_widget_add_css_class(card, "tavern-glass");
    if (!strcmp(role, "user")) gtk_widget_add_css_class(card, "user-turn");
    GtkWidget *head = box(GTK_ORIENTATION_HORIZONTAL, 1, NULL);
    GtkWidget *face = avatar(*name ? name : role, g_hash_table_lookup(pictures, tv_column(rows, 6)), 30);
    gtk_widget_set_margin_end(face, 7);
    append(head, face);
    GtkWidget *author = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    append(author, caption(*name ? name : role, "name"));
    GDateTime *time = g_date_time_new_from_unix_local(sqlite3_column_int64(rows, 7) / 1000);
    if (time) {
        char *stamp = g_date_time_format(time, "%H:%M");
        append(author, caption(stamp, "muted"));
        g_free(stamp);
        g_date_time_unref(time);
    }
    append(head, author);
    const char *names[] = {"Copy", "Edit", "Branch", "Delete"};
    for (guint j = 0; j < G_N_ELEMENTS(names); ++j) append(head, turn_button(app, names[j], index, (int)j));
    gtk_widget_set_sensitive(head, !tv->pending);
    append(card, head);
    GtkWidget *body = message_text(tv, tv_column(rows, 3));
    g_object_set_data(G_OBJECT(card), "prose", body);
    append(card, body);
    int total = sqlite3_column_int(rows, 5);
    if (total > 1) {
        GtkWidget *choices = box(GTK_ORIENTATION_HORIZONTAL, 4, NULL);
        gtk_widget_set_sensitive(choices, !tv->pending);
        char *count = g_strdup_printf("%d of %d", sqlite3_column_int(rows, 4) + 1, total);
        append(choices, turn_button(app, "‹ Previous", index, 4));
        append(choices, label(count, "muted"));
        append(choices, turn_button(app, "Next ›", index, 5));
        g_free(count);
        append(card, choices);
    }
    append(tv->feed, card);
}

static void paint(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    char *summary = tv_json(s, "SELECT (?1->>'title')||'   ·   You are '||(?2->>'name')", s->scene, s->persona);
    char *hint = tv_json(s, "SELECT (?1->>'name')||'   ·   Write a reply or type /help'", s->persona);
    gtk_label_set_text(GTK_LABEL(tv->hint), hint);
    g_free(hint);
    char *title = tv_field(s, s->card, "$.name"), *draft = tv_field(s, s->scene, "$.draft");
    GHashTable *pictures = cast_portraits(app);
    char *speaker = tv_field(s, s->card, "$.id");
    GtkWidget *previous = gtk_widget_get_first_child(tv->portrait);
    if (previous) gtk_box_remove(GTK_BOX(tv->portrait), previous);
    append(tv->portrait, avatar(title, g_hash_table_lookup(pictures, speaker), 41));
    g_free(speaker);
    gtk_label_set_text(GTK_LABEL(tv->title), title);
    gtk_label_set_text(GTK_LABEL(tv->subtitle), summary);
    tv->updating = TRUE;
    set_contents(tv->composer, draft);
    gtk_widget_set_visible(tv->hint, !*draft);
    tv->updating = FALSE;
    g_free(summary);
    g_free(draft);
    g_free(title);
    GtkWidget *child;
    while ((child = gtk_widget_get_first_child(tv->feed))) gtk_box_remove(GTK_BOX(tv->feed), child);
    char *limit = g_strdup_printf("%u", tv->limit);
    sqlite3_stmt *rows = tv_query(s, "SELECT key,value->>'name',value->>'role',json_extract(value,"
        "'$.choices['||(value->>'index')||']'),value->>'index',json_array_length(value,'$.choices'),"
        "value->>'speaker',value->>'time' "
        "FROM json_each(?1,'$.messages') WHERE key>=json_array_length(?1,'$.messages')-cast(?2 AS INTEGER)",
        s->scene, limit);
    g_free(limit);
    gboolean first = TRUE, assistant = FALSE;
    while (rows && sqlite3_step(rows) == SQLITE_ROW) {
        if (first && sqlite3_column_int(rows, 0)) {
            GtkWidget *more = button("Show earlier messages", "flat", G_CALLBACK(older), app);
            gtk_widget_set_sensitive(more, !tv->pending);
            append(tv->feed, more);
        }
        first = FALSE;
        assistant = !strcmp(tv_column(rows, 2), "assistant");
        add_turn(app, rows, pictures);
    }
    sqlite3_finalize(rows);
    g_hash_table_unref(pictures);
    if (first) {
        GtkWidget *intro = box(GTK_ORIENTATION_VERTICAL, 5, "chat-card");
        gtk_widget_add_css_class(intro, "tavern-glass");
        append(intro, prose("Begin the story with your first line or click Reply.", "muted"));
        append(tv->feed, intro);
    }
    gtk_widget_set_visible(tv->mode_buttons[TV_REPLY], !assistant);
    gtk_widget_set_visible(tv->mode_buttons[TV_CONTINUE], assistant);
    gtk_widget_set_visible(tv->mode_buttons[TV_REGENERATE], assistant);
    tv->output = NULL;
    if (tv->pending) {
        tv->output = text_view("output");
        gtk_text_view_set_editable(GTK_TEXT_VIEW(tv->output), FALSE);
        GtkWidget *view = scroll(tv->output);
        gtk_widget_add_css_class(view, "tavern-glass");
        gtk_widget_set_vexpand(view, FALSE);
        gtk_scrolled_window_set_min_content_height(GTK_SCROLLED_WINDOW(view), 112);
        append(tv->feed, view);
    }
    gtk_widget_set_sensitive(tv->top, !tv->pending);
    gtk_widget_set_sensitive(tv->actions, !tv->pending);
    gtk_widget_set_sensitive(tv->composer, !tv->pending);
    gtk_button_set_label(GTK_BUTTON(tv->send), tv->pending ? "Stop" : "Send");
    report(tv, "Enter to send  ·  Shift+Enter for a new line  ·  /help");
    unqueue(&tv->scroll_timer);
    tv->scroll_timer = g_timeout_add(25, to_end, tv);
}

static GtkWidget *dialog_box(Workspace *app, const char *title, gboolean editable, GtkWidget **area)
{
    GtkWidget *dialog = gtk_dialog_new_with_buttons(title, app->window, GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT,
        editable ? "Cancel" : "Close", GTK_RESPONSE_CANCEL, NULL);
    if (editable) gtk_dialog_add_button(GTK_DIALOG(dialog), "Save", GTK_RESPONSE_ACCEPT);
    gtk_window_set_default_size(GTK_WINDOW(dialog), 460, editable ? 520 : 415);
    GtkWidget *content = gtk_dialog_get_content_area(GTK_DIALOG(dialog));
    gtk_widget_add_css_class(content, "fyodor");
    if (gtk_widget_has_css_class(app->root, "dark")) gtk_widget_add_css_class(content, "dark");
    *area = box(GTK_ORIENTATION_VERTICAL, 9, "dialog");
    append(content, scroll(*area));
    return dialog;
}

typedef struct {
    GtkWidget *input;
    const char *key;
    gboolean json;
} Field;

typedef struct {
    Workspace *app;
    Action kind;
    const char *category;
    char *original;
    GtkWidget *area, *error, *openings, *add_opening;
    int index;
    Field fields[16];
    guint count;
} Editor;

static void free_editor(gpointer data)
{
    Editor *ed = data;
    g_free(ed->original);
    g_free(ed);
}

static const char *json_bool(GtkWidget *check)
{
    return gtk_check_button_get_active(GTK_CHECK_BUTTON(check)) ? "true" : "false";
}

static char *list_text(TavernStore *s, const char *json)
{
    char *result = tv_json(s, "SELECT group_concat(value,', ') FROM json_each(?1) WHERE type='text'", json);
    return result ? result : g_strdup("");
}

static char *list_json(TavernStore *s, const char *text, const char *original)
{
    /* Keep an imported list intact if the user didn't change the field.
     * This preserves literal commas in keys from another card editor. */
    char *previous = list_text(s, original);
    gboolean same = !strcmp(previous, text);
    g_free(previous);
    if (same && original && *original == '[') return g_strdup(original);
    GString *array = g_string_new("[");
    char **parts = g_strsplit(text, ",", -1);
    for (guint i = 0; parts[i]; ++i) {
        const char *item = g_strstrip(parts[i]);
        if (!*item) continue;
        char *quoted = tv_json(s, "SELECT json_quote(?1)", item);
        if (!quoted) { g_string_free(array, TRUE); g_strfreev(parts); return NULL; }
        if (array->len > 1) g_string_append_c(array, ',');
        g_string_append(array, quoted);
        g_free(quoted);
    }
    g_strfreev(parts);
    g_string_append_c(array, ']');
    return g_string_free(array, FALSE);
}

typedef struct {
    Workspace *app;
    char *book;
    guint selected, count;
    gboolean loading;
    GtkWidget *depth, *budget, *recursive, *picker, *entry, *summary, *add;
    GtkWidget *title, *body, *keys, *secondary, *enabled, *always, *sensitive, *selective, *error;
} World;

static void world_free(gpointer data)
{
    World *world = data;
    g_free(world->book);
    g_free(world);
}

static const char *entry_value(GtkWidget *entry)
{
    return gtk_editable_get_text(GTK_EDITABLE(entry));
}

static char *world_keys(TavernStore *s, const char *entry, gboolean secondary)
{
    return tv_json(s, secondary ? "SELECT coalesce(?1->'secondary_keys',?1->'keysecondary','[]')" :
                   "SELECT coalesce(?1->'keys',?1->'key','[]')", entry);
}

static gboolean world_capture(World *world)
{
    Tavern *tv = world->app->tavern_state;
    TavernStore *s = &tv->store;
    gtk_spin_button_update(GTK_SPIN_BUTTON(world->depth));
    gtk_spin_button_update(GTK_SPIN_BUTTON(world->budget));
    char *book = tv_json(s, "SELECT json_set(?1,'$.scan_depth',cast(?2 AS INTEGER),"
        "'$.token_budget',cast(?3 AS INTEGER),'$.recursive_scanning',json(?4))", world->book,
        entry_value(world->depth), entry_value(world->budget), json_bool(world->recursive));
    if (book && world->selected < world->count) {
        char *path = g_strdup_printf("$.entries[%u]", world->selected);
        char *old = tv_field(s, book, path);
        char *primary = world_keys(s, old, FALSE), *secondary = world_keys(s, old, TRUE);
        char *keys = list_json(s, entry_value(world->keys), primary);
        char *extra = list_json(s, entry_value(world->secondary), secondary);
        char *body = contents(world->body);
        char *updated = tv_json(s, "SELECT json_set(?1,?2,json_set(json_extract(?1,?2),'$.comment',?3,"
            "'$.content',?4,'$.keys',json(?5),'$.secondary_keys',json(?6),'$.enabled',json(?7),"
            "'$.constant',json(?8),'$.case_sensitive',json(?9),'$.selective',json(?10)))",
            book, path, entry_value(world->title), body, keys, extra, json_bool(world->enabled),
            json_bool(world->always), json_bool(world->sensitive), json_bool(world->selective));
        g_free(book);
        book = updated;
        g_free(body);
        g_free(old);
        g_free(primary);
        g_free(secondary);
        g_free(keys);
        g_free(extra);
        g_free(path);
    }
    gtk_widget_set_visible(world->error, !book);
    if (!book) return FALSE;
    g_free(world->book);
    world->book = book;
    return TRUE;
}

static void world_load(World *world, guint index)
{
    Tavern *tv = world->app->tavern_state;
    TavernStore *s = &tv->store;
    world->selected = index;
    gtk_widget_set_visible(world->entry, index < world->count);
    if (index >= world->count) return;
    char *path = g_strdup_printf("$.entries[%u]", index);
    char *entry = tv_field(s, world->book, path);
    char *primary = world_keys(s, entry, FALSE), *secondary = world_keys(s, entry, TRUE);
    char *keys = list_text(s, primary), *extra = list_text(s, secondary);
    gtk_editable_set_text(GTK_EDITABLE(world->keys), keys);
    gtk_editable_set_text(GTK_EDITABLE(world->secondary), extra);
    sqlite3_stmt *fields = tv_query(s, "SELECT coalesce(?1->>'comment',?1->>'name',''),?1->>'content',"
        "coalesce(?1->>'enabled',NOT coalesce(?1->>'disable',0)),?1->>'constant',"
        "?1->>'case_sensitive',?1->>'selective'", entry);
    if (fields && sqlite3_step(fields) == SQLITE_ROW) {
        gtk_editable_set_text(GTK_EDITABLE(world->title), tv_column(fields, 0));
        set_contents(world->body, tv_column(fields, 1));
        GtkWidget *checks[] = {world->enabled, world->always, world->sensitive, world->selective};
        for (guint i = 0; i < G_N_ELEMENTS(checks); ++i)
            gtk_check_button_set_active(GTK_CHECK_BUTTON(checks[i]), sqlite3_column_int(fields, (int)i + 2));
    }
    sqlite3_finalize(fields);
    g_free(path);
    g_free(entry);
    g_free(primary);
    g_free(secondary);
    g_free(keys);
    g_free(extra);
}

static void world_refresh(World *world, guint index)
{
    Tavern *tv = world->app->tavern_state;
    TavernStore *s = &tv->store;
    gboolean active[TV_LORE_LIMIT];
    tv_active_lore(s, world->book, active);
    GtkStringList *titles = gtk_string_list_new(NULL);
    sqlite3_stmt *rows = tv_query(s, "SELECT substr(coalesce(nullif(value->>'comment',''),value->>'name',"
        "json_extract(value,'$.keys[0]'),'New entry'),1,26) FROM json_each(?1,'$.entries') LIMIT 1000", world->book);
    guint count = 0, matched = 0;
    while (rows && sqlite3_step(rows) == SQLITE_ROW && count < TV_LORE_LIMIT) {
        char *title = g_strdup_printf("%s%u  ·  %s", active[count] ? "✓ " : "", count + 1, tv_column(rows, 0));
        gtk_string_list_append(titles, title);
        g_free(title);
        if (active[count]) ++matched;
        ++count;
    }
    sqlite3_finalize(rows);
    char *summary = g_strdup_printf("%u of %u entries match the current story", matched, count);
    gtk_label_set_text(GTK_LABEL(world->summary), summary);
    g_free(summary);
    world->count = count;
    world->loading = TRUE;
    index = count ? MIN(index, count - 1) : GTK_INVALID_LIST_POSITION;
    gtk_drop_down_set_model(GTK_DROP_DOWN(world->picker), G_LIST_MODEL(titles));
    gtk_drop_down_set_selected(GTK_DROP_DOWN(world->picker), index);
    g_object_unref(titles);
    gtk_widget_set_visible(world->picker, count > 0);
    gtk_widget_set_sensitive(world->add, count < TV_LORE_LIMIT);
    world_load(world, index);
    world->loading = FALSE;
}

static void world_switch(GObject *picker, GParamSpec *spec, World *world)
{
    (void)spec;
    if (world->loading) return;
    guint index = gtk_drop_down_get_selected(GTK_DROP_DOWN(picker));
    if (index >= world->count || index == world->selected) return;
    if (world_capture(world)) world_load(world, index);
    else {
        world->loading = TRUE;
        gtk_drop_down_set_selected(GTK_DROP_DOWN(picker), world->selected);
        world->loading = FALSE;
    }
}

static void world_change(GtkWidget *source, World *world)
{
    if (!world_capture(world)) return;
    Tavern *tv = world->app->tavern_state;
    guint index = world->selected;
    char *book;
    if (source == world->add && world->count < TV_LORE_LIMIT) {
        index = world->count;
        book = tv_json(&tv->store, "SELECT json_insert(?1,'$.entries[#]',json_object())", world->book);
    } else if (g_object_get_data(G_OBJECT(source), "remove")) {
        char *path = g_strdup_printf("$.entries[%u]", index);
        book = tv_json(&tv->store, "SELECT json_remove(?1,?2)", world->book, path);
        g_free(path);
    } else {
        world_refresh(world, index);
        return;
    }
    if (!book) { gtk_widget_set_visible(world->error, TRUE); return; }
    g_free(world->book);
    world->book = book;
    world_refresh(world, index);
    if (source == world->add) gtk_widget_grab_focus(world->title);
}

static void world_response(GtkDialog *dialog, int response, World *world)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        Tavern *tv = world->app->tavern_state;
        TavernStore *s = &tv->store;
        if (!world_capture(world)) return;
        char *card = tv_json(s, "SELECT json_set(?1,'$.character_book',json(?2))", s->card, world->book);
        if (!card || !tv_record(s, "card", s->card, card)) {
            g_free(card);
            gtk_widget_set_visible(world->error, TRUE);
            return;
        }
        g_free(s->card);
        s->card = card;
        report(tv, "World info saved.");
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static GtkWidget *world_entry(GtkWidget *area, const char *label_text)
{
    append(area, label(label_text, "name"));
    GtkWidget *entry = gtk_entry_new();
    append(area, entry);
    return entry;
}

static GtkWidget *world_check(GtkWidget *area, const char *label_text)
{
    GtkWidget *check = gtk_check_button_new_with_label(label_text);
    append(area, check);
    return check;
}

static void world_dialog(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    World *world = g_new0(World, 1);
    world->app = app;
    world->book = tv_json(s, "SELECT ?1->'character_book' WHERE json_type(?1,'$.character_book.entries')='array'", s->card);
    if (!world->book) world->book = g_strdup("{\"entries\":[]}");
    GtkWidget *area;
    GtkWidget *dialog = dialog_box(app, "World info", TRUE, &area);
    g_object_set_data_full(G_OBJECT(dialog), "world", world, world_free);
    gtk_window_set_default_size(GTK_WINDOW(dialog), 412, 610);
    GtkWidget *limits = box(GTK_ORIENTATION_HORIZONTAL, 10, NULL);
    GtkWidget *recent = box(GTK_ORIENTATION_VERTICAL, 4, NULL), *budget = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    append(recent, label("Recent messages", "name"));
    append(budget, label("Token budget", "name"));
    world->depth = gtk_spin_button_new_with_range(1, 100, 1);
    world->budget = gtk_spin_button_new_with_range(1, 8192, 1);
    gtk_widget_set_hexpand(recent, TRUE);
    gtk_widget_set_hexpand(budget, TRUE);
    append(recent, world->depth);
    append(budget, world->budget);
    append(limits, recent);
    append(limits, budget);
    append(area, limits);
    world->recursive = world_check(area, "Scan matched entries too");
    sqlite3_stmt *settings = tv_query(s, "SELECT coalesce(?1->>'scan_depth',6),coalesce(?1->>'token_budget',1024),"
        "?1->>'recursive_scanning'", world->book);
    if (settings && sqlite3_step(settings) == SQLITE_ROW) {
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(world->depth), sqlite3_column_int(settings, 0));
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(world->budget), sqlite3_column_int(settings, 1));
        gtk_check_button_set_active(GTK_CHECK_BUTTON(world->recursive), sqlite3_column_int(settings, 2));
    }
    sqlite3_finalize(settings);
    world->summary = label("", "muted");
    append(area, world->summary);
    GtkWidget *actions = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
    world->add = button("+ Entry", NULL, NULL, app);
    GtkWidget *scan = button("Check matches", NULL, NULL, app);
    append(actions, world->add);
    append(actions, scan);
    append(area, actions);
    world->picker = gtk_drop_down_new(NULL, NULL);
    gtk_drop_down_set_enable_search(GTK_DROP_DOWN(world->picker), TRUE);
    append(area, world->picker);
    world->entry = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
    append(area, world->entry);
    world->title = world_entry(world->entry, "Entry title");
    world->keys = world_entry(world->entry, "Keys, comma separated");
    append(world->entry, label("Content", "name"));
    world->body = text_view("output");
    GtkWidget *container = scroll(world->body);
    gtk_widget_set_vexpand(container, FALSE);
    gtk_widget_set_size_request(container, -1, 104);
    gtk_widget_add_css_class(container, "prompt");
    append(world->entry, container);
    world->enabled = world_check(world->entry, "Enabled");
    world->always = world_check(world->entry, "Always include");
    world->sensitive = world_check(world->entry, "Match case");
    world->selective = world_check(world->entry, "Also require a secondary key");
    world->secondary = world_entry(world->entry, "Secondary keys, comma separated");
    GtkWidget *remove = button("Remove entry", "flat", NULL, app);
    g_object_set_data(G_OBJECT(remove), "remove", GINT_TO_POINTER(1));
    append(world->entry, remove);
    world->error = prose("Could not save this book. Check the current revision and file size.", "notice");
    gtk_widget_set_visible(world->error, FALSE);
    append(gtk_dialog_get_content_area(GTK_DIALOG(dialog)), world->error);
    world_refresh(world, 0);
    g_signal_connect(world->picker, "notify::selected", G_CALLBACK(world_switch), world);
    g_signal_connect(world->add, "clicked", G_CALLBACK(world_change), world);
    g_signal_connect(scan, "clicked", G_CALLBACK(world_change), world);
    g_signal_connect(remove, "clicked", G_CALLBACK(world_change), world);
    g_signal_connect(dialog, "response", G_CALLBACK(world_response), world);
    gtk_window_present(GTK_WINDOW(dialog));
}

static void input(Editor *ed, const char *title, const char *key, int pixels, const char *fallback)
{
    Tavern *tv = ed->app->tavern_state;
    char *value = key ? tv_field(&tv->store, ed->original, key) : g_strdup(ed->original);
    gboolean tags = !g_strcmp0(key, "$.tags");
    if (tags) {
        char *text = list_text(&tv->store, value);
        g_free(value);
        value = text;
    }
    gboolean json = fallback && *fallback;
    if (json) {
        char *pretty = tv_json(&tv->store, "SELECT json_pretty(?1)", *value ? value : fallback);
        if (pretty) { g_free(value); value = pretty; }
    }
    append(ed->area, label(title, "name"));
    GtkWidget *control;
    if (!pixels) {
        control = gtk_entry_new();
        if (!tags) gtk_entry_set_max_length(GTK_ENTRY(control), 120);
        gtk_editable_set_text(GTK_EDITABLE(control), value);
        append(ed->area, control);
    } else if (pixels < 0) {
        control = gtk_spin_button_new_with_range(!strcmp(key, "$.depth") ? 0 : 1, -pixels, 1);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(control), g_ascii_strtod(value, NULL));
        append(ed->area, control);
    } else {
        control = text_view(json ? "console" : "output");
        set_contents(control, value);
        GtkWidget *wrapper = scroll(control);
        gtk_widget_set_vexpand(wrapper, FALSE);
        gtk_widget_set_size_request(wrapper, -1, pixels);
        gtk_widget_add_css_class(wrapper, "prompt");
        append(ed->area, wrapper);
    }
    ed->fields[ed->count++] = (Field){control, key, json};
    g_free(value);
}

static void remove_opening(GtkWidget *source, Editor *ed)
{
    GtkWidget *row = g_object_get_data(G_OBJECT(source), "row");
    gtk_box_remove(GTK_BOX(ed->openings), row);
    gtk_widget_set_sensitive(ed->add_opening, TRUE);
}

static void add_opening(Editor *ed, const char *value, gboolean focus)
{
    GtkWidget *row = box(GTK_ORIENTATION_VERTICAL, 4, NULL);
    GtkWidget *view = text_view("output");
    set_contents(view, value);
    GtkWidget *container = scroll(view);
    gtk_widget_set_vexpand(container, FALSE);
    gtk_widget_set_size_request(container, -1, 88);
    gtk_widget_add_css_class(container, "prompt");
    append(row, container);
    GtkWidget *remove = button("Remove opening", "flat", NULL, ed->app);
    gtk_widget_set_halign(remove, GTK_ALIGN_END);
    g_object_set_data(G_OBJECT(remove), "row", row);
    g_object_set_data(G_OBJECT(row), "view", view);
    g_signal_connect(remove, "clicked", G_CALLBACK(remove_opening), ed);
    append(row, remove);
    append(ed->openings, row);
    if (focus) gtk_widget_grab_focus(view);
}

static void new_opening(GtkWidget *source, Editor *ed)
{
    add_opening(ed, "", TRUE);
    guint count = 0;
    for (GtkWidget *row = gtk_widget_get_first_child(ed->openings); row; row = gtk_widget_get_next_sibling(row)) ++count;
    gtk_widget_set_sensitive(source, count < 100);
}

static void openings(Editor *ed)
{
    Tavern *tv = ed->app->tavern_state;
    sqlite3_stmt *rows = tv_query(&tv->store, "SELECT value FROM json_each(?1,'$.alternate_greetings') "
        "WHERE type='text' LIMIT 101", ed->original);
    GPtrArray *lines = g_ptr_array_new_with_free_func(g_free);
    while (rows && sqlite3_step(rows) == SQLITE_ROW) g_ptr_array_add(lines, g_strdup(tv_column(rows, 0)));
    sqlite3_finalize(rows);
    /* A very large imported list should stay editable without constructing
     * hundreds of text views. Retain the original interchange editor. */
    if (lines->len > 100) input(ed, "Alternate openings (JSON array)", "$.alternate_greetings", 140, "[]");
    else {
        append(ed->area, label("Alternate openings", "name"));
        ed->openings = box(GTK_ORIENTATION_VERTICAL, 6, NULL);
        append(ed->area, ed->openings);
        for (guint i = 0; i < lines->len; ++i) add_opening(ed, g_ptr_array_index(lines, i), FALSE);
        ed->add_opening = button("+ Add opening", NULL, NULL, ed->app);
        gtk_widget_set_sensitive(ed->add_opening, lines->len < 100);
        g_signal_connect(ed->add_opening, "clicked", G_CALLBACK(new_opening), ed);
        append(ed->area, ed->add_opening);
    }
    g_ptr_array_unref(lines);
}

static char *save_openings(Editor *ed, const char *doc)
{
    Tavern *tv = ed->app->tavern_state;
    TavernStore *s = &tv->store;
    GString *array = g_string_new("[");
    for (GtkWidget *row = gtk_widget_get_first_child(ed->openings); row; row = gtk_widget_get_next_sibling(row)) {
        char *text = contents(g_object_get_data(G_OBJECT(row), "view"));
        if (*text) {
            char *quoted = tv_json(s, "SELECT json_quote(?1)", text);
            if (!quoted) { g_free(text); g_string_free(array, TRUE); return NULL; }
            if (array->len > 1) g_string_append_c(array, ',');
            g_string_append(array, quoted);
            g_free(quoted);
        }
        g_free(text);
    }
    g_string_append_c(array, ']');
    char *updated = tv_json(s, "SELECT json_set(?1,'$.alternate_greetings',json(?2))", doc, array->str);
    g_string_free(array, TRUE);
    return updated;
}

static gboolean apply_editor(Editor *ed)
{
    Tavern *tv = ed->app->tavern_state;
    TavernStore *s = &tv->store;
    char *doc = ed->openings ? save_openings(ed, ed->original) : g_strdup(ed->original);
    for (guint i = 0; doc && i < ed->count; i++) {
        Field field = ed->fields[i];
        char *value = GTK_IS_TEXT_VIEW(field.input) ? contents(field.input) :
            g_strdup(gtk_editable_get_text(GTK_EDITABLE(field.input)));
        char *next = NULL;
        if (!field.key) {
            if (*g_strstrip(value)) {
                char *pos = g_strdup_printf("$.messages[%d]", ed->index);
                next = tv_json(s, "SELECT json_set(?1,?2||'.choices['||json_extract(?1,?2||'.index')||']',?3)",
                               s->scene, pos, value);
                g_free(pos);
            }
        } else if (GTK_IS_SPIN_BUTTON(field.input)) {
            next = tv_json(s, "SELECT json_set(?1,?2,cast(?3 AS INTEGER))", doc, field.key, value);
        } else if (field.json && !strcmp(field.key, "$.character_book")) {
            next = tv_json(s, "SELECT json_set(?1,?2,json(?3)) WHERE json_valid(?3) AND "
                "json_type(?3,'$.entries')='array' AND json_array_length(?3,'$.entries')<=1000 AND "
                "NOT EXISTS(SELECT 1 FROM json_each(?3,'$.entries') WHERE type!='object')", doc, field.key, value);
        } else if (field.json) {
            next = tv_json(s, "SELECT json_set(?1,?2,json(?3)) WHERE json_valid(?3) AND json_type(?3)='array' AND "
                "NOT EXISTS(SELECT 1 FROM json_each(?3) WHERE type!='text')", doc, field.key, value);
        } else if (!strcmp(field.key, "$.tags")) {
            char *old = tv_field(s, doc, field.key);
            char *tags = list_json(s, value, old);
            next = tv_json(s, "SELECT json_set(?1,?2,json(?3))", doc, field.key, tags);
            g_free(old);
            g_free(tags);
        } else if ((strcmp(field.key, "$.name") && strcmp(field.key, "$.title")) || *g_strstrip(value)) {
            next = tv_json(s, "SELECT json_set(?1,?2,?3)", doc, field.key, value);
        }
        g_free(value);
        g_free(doc);
        doc = next;
    }
    if (!doc) return FALSE;
    if (ed->kind == NOTES || ed->kind == MESSAGE) return store_change(ed->app, doc, FALSE);
    gboolean create = ed->kind == CREATE || ed->kind == DUPLICATE;
    gboolean ok = tv_record(s, ed->category, create ? NULL : ed->original, doc);
    if (ok && create && !strcmp(ed->category, "card")) {
        ok = store_change(ed->app, tv_new_scene(s, doc, s->persona), TRUE);
    } else if (ok && create) {
        char *updated = tv_json(s, "SELECT json_set(?1,'$.persona',?2->>'id')", s->scene, doc);
        ok = store_change(ed->app, updated, FALSE);
    } else if (ok) {
        char **person = !strcmp(ed->category, "card") ? &s->card : &s->persona;
        if (!strcmp(ed->original, *person)) {
            g_free(*person);
            *person = g_steal_pointer(&doc);
        }
        paint(ed->app);
    }
    g_free(doc);
    return ok;
}

static void editor_response(GtkDialog *dialog, int response, Editor *ed)
{
    if (response == GTK_RESPONSE_ACCEPT && !apply_editor(ed)) {
        gtk_widget_set_visible(ed->error, TRUE);
        return;
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void editor(Workspace *app, Action kind, const char *category, const char *doc, int index)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    Editor *ed = g_new0(Editor, 1);
    ed->kind = kind;
    ed->category = category;
    ed->app = app;
    ed->index = index;
    if (kind == CREATE) ed->original = tv_read_card(s, !strcmp(category, "card") ?
        "{\"name\":\"New character\"}" : "{\"name\":\"New persona\"}");
    else if (kind == DUPLICATE) {
        char *id = g_uuid_string_random();
        ed->original = tv_json(s, "SELECT json_set(?1,'$.id',?2,'$.name',substr(?1->>'name',1,110)||' copy')", doc, id);
        g_free(id);
    } else ed->original = g_strdup(doc);
    const char *heading = kind == NOTES ? "Story settings" : kind == MESSAGE ? "Edit message" :
        kind == HELP ? "Tavern commands" : kind == PREVIEW ? "Prompt preview" :
        kind == LORE ? "World info" : !g_strcmp0(category, "card") ? "Character card" : "Persona";
    gboolean editable = kind != HELP && kind != PREVIEW;
    GtkWidget *dialog = dialog_box(app, heading, editable, &ed->area);
    g_object_set_data_full(G_OBJECT(dialog), "editor", ed, free_editor);
    if (kind == PREVIEW) {
        char *prompt = tv_prompt(s, TV_REPLY, architecture(app));
        append(ed->area, prose(prompt, "console"));
        g_free(prompt);
    } else if (kind == HELP) {
        append(ed->area, prose("/sys   Narrate a scene\n/as   Speak as the character\n/send   Add your line without a reply"
            "\n/note   Set the author’s note\n/new   Start a new story\n/continue   Extend a reply"
            "\n/regenerate   Add another take\n/impersonate   Draft your next line\n\n"
            "Use {{char}}, {{user}}, {{persona}}, {{scenario}}, {{description}} and {{personality}} in cards and messages.", "output"));
    } else if (kind == MESSAGE) input(ed, "Selected take", NULL, 240, NULL);
    else if (kind == NOTES) {
        input(ed, "Story title", "$.title", 0, NULL);
        input(ed, "Author’s note", "$.note", 100, NULL);
        input(ed, "Insert this many messages from the end", "$.depth", -100, NULL);
        input(ed, "Insert every N user messages", "$.interval", -100, NULL);
        input(ed, "Recent messages to include", "$.history", -200, NULL);
    } else if (kind == LORE) {
        append(ed->area, prose("Entries activate when their keys appear in recent messages. Set constant to true for permanent entries. Use up to 1,000 entries.", "muted"));
        input(ed, "Character book (JSON)", "$.character_book", 315, "{\"entries\":[]}");
    } else {
        input(ed, "Name", "$.name", 0, NULL);
        input(ed, "Description", "$.description", 110, NULL);
        if (!strcmp(category, "card")) {
            input(ed, "Personality", "$.personality", 85, NULL);
            input(ed, "Scenario", "$.scenario", 85, NULL);
            input(ed, "Opening message", "$.first_mes", 128, NULL);
            openings(ed);
            input(ed, "Example dialogue", "$.mes_example", 110, NULL);
            input(ed, "System prompt · {{original}} includes the default", "$.system_prompt", 93, NULL);
            input(ed, "Post-history instructions", "$.post_history_instructions", 93, NULL);
            input(ed, "Tags, comma separated", "$.tags", 0, NULL);
            input(ed, "Creator", "$.creator", 0, NULL);
            input(ed, "Character version", "$.character_version", 0, NULL);
            input(ed, "Creator notes", "$.creator_notes", 93, NULL);
        }
    }
    ed->error = prose("Check names, JSON fields and the current revision. Changes could not be saved.", "notice");
    gtk_widget_set_visible(ed->error, FALSE);
    append(gtk_dialog_get_content_area(GTK_DIALOG(dialog)), ed->error);
    g_signal_connect(dialog, "response", G_CALLBACK(editor_response), ed);
    gtk_window_present(GTK_WINDOW(dialog));
}

static void delete_response(GtkDialog *dialog, int response, Workspace *app)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        Tavern *tv = app->tavern_state;
        TavernStore *s = &tv->store;
        const char *kind = g_object_get_data(G_OBJECT(dialog), "kind");
        const char *doc = g_object_get_data(G_OBJECT(dialog), "doc");
        if (!strcmp(kind, "message")) {
            store_change(app, tv_json(s, "SELECT json_remove(?1,?2)", s->scene, doc), FALSE);
        } else if (!strcmp(kind, "scene")) {
            char *other = tv_json(s, "SELECT id FROM tavern WHERE scope=?1 AND kind='scene' AND body!=?2 "
                "ORDER BY touched DESC LIMIT 1", s->book.scope, doc);
            if (!other) {
                char *fresh = tv_new_scene(s, s->card, s->persona);
                if (tv_record(s, "scene", NULL, fresh)) other = tv_field(s, fresh, "$.id");
                g_free(fresh);
            }
            if (other && tv_remove(s, kind, doc) && tv_switch(s, other)) paint(app);
            else report(tv, "Could not delete this story.");
            g_free(other);
        } else if (!tv_remove(s, kind, doc)) report(tv, "This person is in a saved story. Update the cast or delete that story first.");
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void ask_delete(Workspace *app, const char *kind, const char *doc)
{
    const char *question = !strcmp(kind, "message") ? "Delete this message and all its takes?" :
        !strcmp(kind, "scene") ? "Delete this story?" : !strcmp(kind, "card") ? "Delete this character?" : "Delete this persona?";
    GtkWidget *dialog = gtk_message_dialog_new(app->window, GTK_DIALOG_MODAL, GTK_MESSAGE_QUESTION, GTK_BUTTONS_NONE,
                                               "%s", question);
    gtk_dialog_add_buttons(GTK_DIALOG(dialog), "Cancel", GTK_RESPONSE_CANCEL, "Delete", GTK_RESPONSE_ACCEPT, NULL);
    gtk_dialog_set_default_response(GTK_DIALOG(dialog), GTK_RESPONSE_CANCEL);
    g_object_set_data(G_OBJECT(dialog), "kind", (gpointer)kind);
    g_object_set_data_full(G_OBJECT(dialog), "doc", g_strdup(doc), g_free);
    g_signal_connect(dialog, "response", G_CALLBACK(delete_response), app);
    gtk_window_present(GTK_WINDOW(dialog));
}

static void choose(GtkWidget *source, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    const char *kind = g_object_get_data(G_OBJECT(source), "kind");
    const char *op = g_object_get_data(G_OBJECT(source), "op");
    char *doc = g_strdup(g_object_get_data(G_OBJECT(source), "doc"));
    gtk_window_destroy(GTK_WINDOW(gtk_widget_get_root(source)));
    if (!strcmp(op, "delete")) ask_delete(app, kind, doc);
    else if (!strcmp(op, "edit")) editor(app, EDIT, kind, doc, -1);
    else if (!strcmp(op, "create")) editor(app, CREATE, kind, NULL, -1);
    else if (!strcmp(op, "duplicate")) editor(app, DUPLICATE, kind, doc, -1);
    else if (!strcmp(op, "import")) file_dialog(app, !strcmp(kind, "card") ? IMPORT_CARD : IMPORT_CHAT, kind);
    else if (!strcmp(op, "portrait")) file_dialog(app, PORTRAIT, kind);
    else if (!strcmp(op, "cast")) {
        char *scene = tv_json(s, "WITH position(n) AS (SELECT key FROM json_each(?1,'$.cast') WHERE value=(?2->>'id')) "
            "SELECT CASE WHEN EXISTS(SELECT 1 FROM position) THEN json_remove(?1,'$.cast['||(SELECT n FROM position)||']') "
            "ELSE json_insert(?1,'$.cast[#]',?2->>'id') END", s->scene, doc);
        if (store_change(app, scene, FALSE)) browser(app, CARDS);
    } else if (!strcmp(kind, "scene")) {
        char *id = tv_field(s, doc, "$.id");
        if (tv_switch(s, id)) { tv->limit = 40; paint(app); }
        else report(tv, "This story could not be opened.");
        g_free(id);
    } else if (!strcmp(kind, "persona")) store_change(app, tv_json(s, "SELECT json_set(?1,'$.persona',?2->>'id')", s->scene, doc), FALSE);
    else if (!strcmp(op, "speak")) store_change(app, tv_json(s, "SELECT json_set(?1,'$.speaker',?2->>'id')", s->scene, doc), FALSE);
    else new_story(app, doc);
    g_free(doc);
}

static GtkWidget *choice(Workspace *app, const char *label_text, const char *kind, const char *op, const char *doc)
{
    GtkWidget *b = compact_button(label_text, G_CALLBACK(choose), app);
    g_object_set_data(G_OBJECT(b), "kind", (gpointer)kind);
    g_object_set_data(G_OBJECT(b), "op", (gpointer)op);
    /* The containing row owns its one card or transcript, shared by all
     * buttons. choose() takes a copy before closing the browser. */
    g_object_set_data(G_OBJECT(b), "doc", (gpointer)doc);
    return b;
}

static void close_dialog(GtkDialog *dialog, int response, gpointer data)
{
    (void)response;
    (void)data;
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void filter_browser(GtkSearchEntry *entry, GtkWidget *rows)
{
    const char *query = gtk_editable_get_text(GTK_EDITABLE(entry));
    char *needle = g_utf8_casefold(query, -1);
    for (GtkWidget *row = gtk_widget_get_first_child(rows); row; row = gtk_widget_get_next_sibling(row)) {
        const char *name = g_object_get_data(G_OBJECT(row), "name");
        gtk_widget_set_visible(row, !name || strstr(name, needle) != NULL);
    }
    g_free(needle);
}

static void browser(Workspace *app, Action type)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    const char *kind = type == CARDS ? "card" : type == STORIES ? "scene" : "persona";
    GtkWidget *area;
    GtkWidget *dialog = dialog_box(app, type == CARDS ? "Characters" : type == STORIES ? "Stories" : "Personas", FALSE, &area);
    GtkWidget *tools = box(GTK_ORIENTATION_HORIZONTAL, 4, NULL);
    if (type != STORIES) {
        append(tools, choice(app, "+ New", kind, "create", NULL));
        append(tools, choice(app, "Set active portrait", kind, "portrait", NULL));
    }
    if (type != PERSONAS) append(tools, choice(app, type == CARDS ? "Import card" : "Import JSONL", kind, "import", NULL));
    append(area, tools);
    GtkWidget *search = gtk_search_entry_new();
    append(area, search);
    GtkWidget *rows = box(GTK_ORIENTATION_VERTICAL, 8, NULL);
    append(area, rows);
    g_signal_connect_object(search, "search-changed", G_CALLBACK(filter_browser), rows, 0);
    sqlite3_stmt *records = tv_query(s, "SELECT body,coalesce(body->>'name',body->>'title'),"
        "id IN (SELECT value FROM json_each(?3,'$.cast')),id IN (?3->>'speaker',?3->>'persona',?3->>'id'),"
        "body->>'portrait',json_array_length(body,'$.messages') "
        "FROM tavern WHERE scope=?1 AND kind=?2 ORDER BY touched DESC", s->book.scope, kind, s->scene);
    while (records && sqlite3_step(records) == SQLITE_ROW) {
        char *doc = g_strdup(tv_column(records, 0));
        const char *name = tv_column(records, 1);
        gboolean cast = sqlite3_column_int(records, 2), active = sqlite3_column_int(records, 3);
        GtkWidget *row = box(GTK_ORIENTATION_VERTICAL, 5, "chat-card");
        g_object_set_data_full(G_OBJECT(row), "doc", doc, g_free);
        g_object_set_data_full(G_OBJECT(row), "name", g_utf8_casefold(name, -1), g_free);
        GtkWidget *heading = box(GTK_ORIENTATION_HORIZONTAL, 6, NULL);
        if (type != STORIES) {
            GdkPixbuf *photo = from_text(tv_column(records, 4), 64);
            append(heading, avatar(name, photo, 32));
            g_clear_object(&photo);
        }
        append(heading, caption(name, "name"));
        if (type == STORIES) {
            int count = sqlite3_column_int(records, 5);
            char *detail = g_strdup_printf("%d message%s", count, count == 1 ? "" : "s");
            append(heading, label(detail, "muted"));
            g_free(detail);
        }
        if (active) append(heading, label("Active", "type"));
        append(row, heading);
        GtkWidget *buttons = box(GTK_ORIENTATION_HORIZONTAL, 0, NULL);
        if (type == CARDS) {
            append(buttons, choice(app, "New story", kind, "new", doc));
            if (!active && cast) append(buttons, choice(app, "Speak", kind, "speak", doc));
            if (!active) append(buttons, choice(app, cast ? "Leave cast" : "Join cast", kind, "cast", doc));
            append(buttons, choice(app, "Copy", kind, "duplicate", doc));
        } else append(buttons, choice(app, type == STORIES ? "Open" : "Select", kind, "open", doc));
        if (type != STORIES) append(buttons, choice(app, "Edit", kind, "edit", doc));
        append(buttons, choice(app, "Delete", kind, "delete", doc));
        append(row, buttons);
        append(rows, row);
    }
    sqlite3_finalize(records);
    g_signal_connect(dialog, "response", G_CALLBACK(close_dialog), NULL);
    gtk_window_present(GTK_WINDOW(dialog));
}

/* Restrict portraits to local raster images. Persist only a newly encoded
 * thumbnail, independent of the source file and its private metadata. */
static GdkPixbuf *decode_image(const guchar *bytes, gsize size, int limit)
{
    if (!((size >= 8 && !memcmp(bytes, "\x89PNG\r\n\x1a\n", 8)) ||
          (size >= 3 && !memcmp(bytes, "\xff\xd8\xff", 3)) ||
          (size >= 12 && !memcmp(bytes, "RIFF", 4) && !memcmp(bytes + 8, "WEBP", 4)))) return NULL;
    GInputStream *stream = g_memory_input_stream_new_from_data(bytes, (gssize)size, NULL);
    GdkPixbuf *image = gdk_pixbuf_new_from_stream_at_scale(stream, limit, limit, TRUE, NULL, NULL);
    g_object_unref(stream);
    return image;
}

static char *image_text(GdkPixbuf *image)
{
    char *data = NULL;
    gsize length = 0;
    if (!image || !gdk_pixbuf_save_to_buffer(image, &data, &length, "png", NULL, NULL)) return NULL;
    char *base64 = g_base64_encode((const guchar *)data, length);
    g_free(data);
    return base64;
}

static GdkPixbuf *from_text(const char *base64, int limit)
{
    if (!base64 || !*base64) return NULL;
    gsize length;
    guchar *data = g_base64_decode(base64, &length);
    GdkPixbuf *image = decode_image(data, length, limit);
    g_free(data);
    return image;
}

static char *card_png(TavernStore *s, const char *json, gsize *length)
{
    char *portrait = tv_field(s, s->card, "$.portrait");
    GdkPixbuf *image = from_text(portrait, 384);
    g_free(portrait);
    if (!image) {
        image = gdk_pixbuf_new(GDK_COLORSPACE_RGB, FALSE, 8, 384, 480);
        gdk_pixbuf_fill(image, 0x213d53ff);
    }
    char *base64 = g_base64_encode((const guchar *)json, strlen(json));
    char *bytes = NULL;
    gdk_pixbuf_save_to_buffer(image, &bytes, length, "png", NULL, "tEXt::chara", base64, NULL);
    g_free(base64);
    g_object_unref(image);
    return bytes;
}

/* A streaming decoder can expose a tEXt field before the entire image
 * arrives. Refuse a truncated card before using that embedded JSON. */
static gboolean complete_png(const char *data, gsize size)
{
    if (size < 20 || memcmp(data, "\x89PNG\r\n\x1a\n", 8)) return FALSE;
    for (gsize offset = 8; size - offset >= 12; ) {
        guint32 length;
        memcpy(&length, data + offset, sizeof(length));
        length = GUINT32_FROM_BE(length);
        if ((gsize)length > size - offset - 12) return FALSE;
        if (!memcmp(data + offset + 4, "IEND", 4)) return !length;
        offset += length + 12;
    }
    return FALSE;
}

static char *decode_card(TavernStore *s, const char *data, gsize size)
{
    if (!size || size > TV_FILE_MAX) return NULL;
    if ((guchar)data[0] != 137) return g_utf8_validate(data, (gssize)size, NULL) ? tv_read_card(s, data) : NULL;
    if (!complete_png(data, size)) return NULL;
    GdkPixbuf *image = decode_image((const guchar *)data, size, 384);
    if (!image) return NULL;
    const char *payload = gdk_pixbuf_get_option(image, "tEXt::chara");
    if (!payload) payload = gdk_pixbuf_get_option(image, "tEXt::ccv3");
    char *card = NULL;
    if (payload && strlen(payload) <= TV_FILE_MAX) {
        gsize bytes;
        char *json = (char *)g_base64_decode(payload, &bytes);
        if (json && bytes && g_utf8_validate(json, (gssize)bytes, NULL)) {
            json = g_realloc(json, bytes + 1);
            json[bytes] = '\0';
            char *raw = tv_read_card(s, json), *portrait = image_text(image);
            card = tv_json(s, "SELECT json_set(?1,'$.portrait',?2)", raw, portrait);
            g_free(raw);
            g_free(portrait);
        }
        g_free(json);
    }
    g_object_unref(image);
    return card;
}

static gboolean import_data(Workspace *app, Action action, const char *category, const char *data, gsize size)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    if (!size || size > TV_FILE_MAX) return FALSE;
    if (action == IMPORT_CARD) {
        char *card = decode_card(s, data, size);
        gboolean ok = card && tv_record(s, "card", NULL, card) && store_change(app, tv_new_scene(s, card, s->persona), TRUE);
        g_free(card);
        return ok;
    }
    if (action == PORTRAIT || action == BACKDROP) {
        GdkPixbuf *image = decode_image((const guchar *)data, size, action == BACKDROP ? 1600 : 384);
        char *encoded = image_text(image);
        g_clear_object(&image);
        if (!encoded) return FALSE;
        gboolean ok;
        if (action == BACKDROP) {
            char *next = tv_json(s, "SELECT json_object('id','background','image',?1)", encoded);
            ok = tv_record(s, "background", tv->background_record, next);
            if (ok) {
                g_free(tv->background_record);
                tv->background_record = g_steal_pointer(&next);
                g_clear_object(&tv->wallpaper);
                tv->wallpaper = from_text(encoded, 1600);
                sync_backdrop(tv);
            }
            g_free(next);
        } else {
            const char *doc = !strcmp(category, "card") ? s->card : s->persona;
            char *updated = tv_json(s, "SELECT json_set(?1,'$.portrait',?2)", doc, encoded);
            ok = tv_record(s, category, doc, updated) && store_change(app, g_strdup(s->scene), FALSE);
            g_free(updated);
        }
        g_free(encoded);
        return ok;
    }
    if (!g_utf8_validate(data, (gssize)size, NULL)) return FALSE;
    if (action == IMPORT_CHAT) return store_change(app, tv_read_chat(s, data), TRUE);
    char *updated = tv_json(s, "WITH entries(v) AS (SELECT value FROM json_each(?1,'$.character_book.entries') "
        "UNION ALL SELECT value FROM json_each(?2,'$.entries') WHERE type='object') "
        "SELECT json_set(?1,'$.character_book.entries',json_group_array(json(v))) FROM entries "
        "HAVING count(*)<=1000 AND json_valid(?2) AND json_type(?2,'$.entries') IN ('object','array')", s->card, data);
    gboolean ok = updated && tv_record(s, "card", s->card, updated) && store_change(app, g_strdup(s->scene), FALSE);
    g_free(updated);
    return ok;
}

static char *export_data(TavernStore *s, Action action, gsize *size)
{
    char *data = NULL;
    if (action == EXPORT_CHAT) data = tv_export_chat(s);
    else if (action == EXPORT_LORE) data = tv_json(s, "SELECT ?1->'character_book'", s->card);
    else {
        data = tv_json(s, "SELECT json_object('spec','chara_card_v2','spec_version','2.0',"
            "'data',json_remove(?1,'$.id','$.portrait'))", s->card);
        if (data && action == EXPORT_PNG) {
            char *bytes = card_png(s, data, size);
            g_free(data);
            return bytes;
        }
    }
    *size = data ? strlen(data) : 0;
    return data;
}

static void file_response(GtkNativeDialog *dialog, int response, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    if (response == GTK_RESPONSE_ACCEPT) {
        Action op = (Action)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(dialog), "action"));
        const char *category = g_object_get_data(G_OBJECT(dialog), "kind");
        GtkFileChooser *chooser = GTK_FILE_CHOOSER(dialog);
        GFile *file = gtk_file_chooser_get_file(chooser);
        gboolean save = gtk_file_chooser_get_action(chooser) == GTK_FILE_CHOOSER_ACTION_SAVE;
        gboolean ok = FALSE;
        if (file && g_file_is_native(file)) {
            gsize size = 0;
            if (save) {
                char *data = export_data(&tv->store, op, &size);
                char *name = g_file_get_basename(file);
                const char *suffix = op == EXPORT_PNG ? ".png" : op == EXPORT_CHAT ? ".jsonl" : ".json";
                ok = data && size && name && g_str_has_suffix(name, suffix) &&
                    g_file_replace_contents(file, data, size, NULL, FALSE, G_FILE_CREATE_PRIVATE, NULL, NULL, NULL);
                g_free(name);
                g_free(data);
            } else {
                GFileInputStream *stream = g_file_read(file, NULL, NULL);
                if (stream) {
                    char *data = g_malloc(TV_FILE_MAX + 1);
                    if (g_input_stream_read_all(G_INPUT_STREAM(stream), data, TV_FILE_MAX + 1, &size, NULL, NULL) &&
                        size <= TV_FILE_MAX) {
                        data[size] = 0;
                        ok = import_data(app, op, category, data, size);
                    }
                    g_free(data);
                    g_object_unref(stream);
                }
            }
        }
        g_clear_object(&file);
        report(tv, ok ? (save ? "Exported." : "Imported.") : save ?
            "Check the file extension and folder permissions." : "Could not import. Choose a valid local file up to 12 MiB.");
    }
    g_object_unref(dialog);
}

static void file_dialog(Workspace *app, Action action, const char *category)
{
    gboolean save = action >= EXPORT_CARD && action <= EXPORT_CHAT;
    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(save ? "Export" : "Import", app->window,
        save ? GTK_FILE_CHOOSER_ACTION_SAVE : GTK_FILE_CHOOSER_ACTION_OPEN, save ? "Export" : "Open", "Cancel");
    const char *filename = action == EXPORT_PNG ? "character.png" : action == EXPORT_CHAT ? "story.jsonl" :
        action == EXPORT_LORE ? "world.json" : "character.json";
    if (save) gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(dialog), filename);
    GtkFileFilter *filter = gtk_file_filter_new();
    if (g_object_is_floating(filter)) g_object_ref_sink(filter);
    if (action == PORTRAIT || action == BACKDROP) {
        const char *suffixes[] = {"jpg", "jpeg", "png", "webp"};
        for (guint i = 0; i < G_N_ELEMENTS(suffixes); ++i) gtk_file_filter_add_suffix(filter, suffixes[i]);
    } else if (action == IMPORT_CARD) {
        gtk_file_filter_add_suffix(filter, "json");
        gtk_file_filter_add_suffix(filter, "png");
    } else gtk_file_filter_add_suffix(filter, action == IMPORT_CHAT ? "jsonl" : strchr(filename, '.') + 1);
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(dialog), filter);
    g_object_unref(filter);
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);
    g_object_set_data(G_OBJECT(dialog), "kind", (gpointer)category);
    g_object_set_data(G_OBJECT(dialog), "action", GINT_TO_POINTER((int)action));
    g_signal_connect(dialog, "response", G_CALLBACK(file_response), app);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

static gboolean load_sampling(GKeyFile *prefs, const char *key, Sampling *target)
{
    gsize length = 0;
    double *values = g_key_file_get_double_list(prefs, "Tavern", key, &length, NULL);
    gboolean ok = length == SAMPLING_COUNT;
    for (guint i = 0; ok && i < SAMPLING_COUNT; ++i) {
        ok = isfinite(values[i]) && values[i] >= parameters[i].min && values[i] <= parameters[i].max;
        if (ok && parameters[i].step == 1) ok = values[i] == (int)values[i];
    }
    if (ok) memcpy(target->values, values, sizeof(target->values));
    g_free(values);
    return ok;
}

static void load_preferences(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    char *theme = g_key_file_get_string(app->prefs, "Tavern", "theme", NULL);
    tv->theme = ALPINE;
    for (guint i = 0; i < THEME_COUNT; ++i)
        if (!g_strcmp0(theme, themes[i].name)) tv->theme = (SceneTheme)i;
    g_free(theme);
    int size = g_key_file_get_integer(app->prefs, "Tavern", "size", NULL);
    tv->message_px = size >= 12 && size <= 26 ? size : 16;
    if (!load_sampling(app->prefs, "sampling", &tv->sampling)) tv->sampling = presets[0].sampling;
    tv->has_custom = load_sampling(app->prefs, "custom", &tv->custom);
    tv->shared_sampling = g_key_file_get_boolean(app->prefs, "Tavern", "shared", NULL);
}

typedef struct {
    Workspace *app;
    GtkWidget *shared, *controls, *save_custom, *choices[4], *values[SAMPLING_COUNT];
    gboolean updating;
} SamplingDialog;

static Sampling sampling_values(SamplingDialog *ed)
{
    Sampling result;
    for (guint i = 0; i < SAMPLING_COUNT; ++i)
        result.values[i] = gtk_spin_button_get_value(GTK_SPIN_BUTTON(ed->values[i]));
    return result;
}

static void mark_preset(GtkWidget *source, SamplingDialog *ed)
{
    (void)source;
    if (ed->updating) return;
    Tavern *tv = ed->app->tavern_state;
    gboolean shared = gtk_check_button_get_active(GTK_CHECK_BUTTON(ed->shared));
    gtk_widget_set_sensitive(ed->controls, !shared);
    Sampling current = sampling_values(ed);
    for (guint i = 0; i < G_N_ELEMENTS(ed->choices); ++i) {
        const Sampling *candidate = i < G_N_ELEMENTS(presets) ? &presets[i].sampling : &tv->custom;
        gboolean selected = !shared;
        for (guint j = 0; j < SAMPLING_COUNT; ++j)
            if (fabs(current.values[j] - candidate->values[j]) > .00001) selected = FALSE;
        if (selected) gtk_widget_add_css_class(ed->choices[i], "tavern-active");
        else gtk_widget_remove_css_class(ed->choices[i], "tavern-active");
    }
}

static void preset_clicked(GtkWidget *source, SamplingDialog *ed)
{
    Tavern *tv = ed->app->tavern_state;
    guint i = GPOINTER_TO_UINT(g_object_get_data(G_OBJECT(source), "index"));
    const Sampling *profile = i < G_N_ELEMENTS(presets) ? &presets[i].sampling : &tv->custom;
    ed->updating = TRUE;
    for (guint j = 0; j < SAMPLING_COUNT; ++j)
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(ed->values[j]), profile->values[j]);
    ed->updating = FALSE;
    mark_preset(NULL, ed);
}

static void save_sampling(Workspace *app, Sampling settings, gboolean shared, gboolean custom)
{
    Tavern *tv = app->tavern_state;
    tv->shared_sampling = shared;
    tv->sampling = settings;
    g_key_file_set_boolean(app->prefs, "Tavern", "shared", shared);
    g_key_file_set_double_list(app->prefs, "Tavern", "sampling", settings.values, SAMPLING_COUNT);
    if (!shared && custom) {
        tv->custom = settings;
        tv->has_custom = TRUE;
        g_key_file_set_double_list(app->prefs, "Tavern", "custom", settings.values, SAMPLING_COUNT);
    }
    report(tv, shared ? "Using shared inference settings." : "Tavern generation settings saved.");
}

static void sampling_response(GtkDialog *dialog, int response, SamplingDialog *ed)
{
    if (response == GTK_RESPONSE_ACCEPT) {
        for (guint i = 0; i < SAMPLING_COUNT; ++i) gtk_spin_button_update(GTK_SPIN_BUTTON(ed->values[i]));
        save_sampling(ed->app, sampling_values(ed), gtk_check_button_get_active(GTK_CHECK_BUTTON(ed->shared)),
                      gtk_check_button_get_active(GTK_CHECK_BUTTON(ed->save_custom)));
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void sampling_dialog(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    GtkWidget *area;
    GtkWidget *dialog = dialog_box(app, "Tavern generation", TRUE, &area);
    gtk_window_set_default_size(GTK_WINDOW(dialog), 382, 440);
    SamplingDialog *ed = g_new0(SamplingDialog, 1);
    ed->app = app;
    g_object_set_data_full(G_OBJECT(dialog), "sampling", ed, g_free);
    ed->shared = gtk_check_button_new_with_label("Use shared inference settings");
    gtk_check_button_set_active(GTK_CHECK_BUTTON(ed->shared), tv->shared_sampling);
    append(area, ed->shared);
    ed->controls = box(GTK_ORIENTATION_VERTICAL, 9, NULL);
    append(area, ed->controls);
    append(ed->controls, label("Reply style", "section"));
    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_column_homogeneous(GTK_GRID(grid), TRUE);
    for (guint i = 0; i < G_N_ELEMENTS(ed->choices); ++i) {
        gboolean custom = i == G_N_ELEMENTS(presets);
        GtkWidget *b = button(custom ? "Custom" : presets[i].name, "compact-row", NULL, app);
        gtk_widget_set_hexpand(b, TRUE);
        g_object_set_data(G_OBJECT(b), "index", GUINT_TO_POINTER(i));
        g_signal_connect(b, "clicked", G_CALLBACK(preset_clicked), ed);
        gtk_grid_attach(GTK_GRID(grid), b, (int)(i % 2), (int)(i / 2), 1, 1);
        if (custom) gtk_widget_set_sensitive(b, tv->has_custom);
        ed->choices[i] = b;
    }
    append(ed->controls, grid);
    for (guint i = 0; i < SAMPLING_COUNT; ++i) {
        GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 7, NULL);
        GtkWidget *name = label(parameters[i].title, "name");
        gtk_widget_set_hexpand(name, TRUE);
        append(row, name);
        ed->values[i] = gtk_spin_button_new_with_range(parameters[i].min, parameters[i].max, parameters[i].step);
        gtk_editable_set_width_chars(GTK_EDITABLE(ed->values[i]), 7);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(ed->values[i]), tv->sampling.values[i]);
        g_signal_connect(ed->values[i], "value-changed", G_CALLBACK(mark_preset), ed);
        append(row, ed->values[i]);
        append(ed->controls, row);
    }
    ed->save_custom = gtk_check_button_new_with_label(tv->has_custom ? "Replace custom preset" : "Save as custom preset");
    append(ed->controls, ed->save_custom);
    append(area, prose("Tavern presets apply to all stories and use a fresh seed for each local reply.", "muted"));
    g_signal_connect(ed->shared, "toggled", G_CALLBACK(mark_preset), ed);
    g_signal_connect(dialog, "response", G_CALLBACK(sampling_response), ed);
    mark_preset(NULL, ed);
    gtk_window_present(GTK_WINDOW(dialog));
}

static void action_clicked(GtkWidget *source, Workspace *app)
{
    Tavern *tv = app->tavern_state;
    TavernStore *s = &tv->store;
    Action action = (Action)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(source), "action"));
    GtkWidget *popup = gtk_widget_get_ancestor(source, GTK_TYPE_POPOVER);
    if (popup) gtk_popover_popdown(GTK_POPOVER(popup));
    if (tv->pending || !tavern_flush(app)) return;
    switch (action) {
    case NEW_STORY: new_story(app, NULL); break;
    case CARDS: case PERSONAS: case STORIES: browser(app, action); break;
    case WORLD: world_dialog(app); break;
    case LORE: case EDIT: editor(app, action, "card", s->card, -1); break;
    case NOTES: editor(app, action, "scene", s->scene, -1); break;
    case PREVIEW: case HELP: editor(app, action, NULL, NULL, -1); break;
    case INFERENCE: go_to(app, PAGE_INFERENCE); break;
    case GENERATION: sampling_dialog(app); break;
    default: file_dialog(app, action, "card");
    }
}

static GtkWidget *action_button(Workspace *app, const char *title, Action action)
{
    GtkWidget *b = compact_button(title, G_CALLBACK(action_clicked), app);
    g_object_set_data(G_OBJECT(b), "action", GINT_TO_POINTER((int)action));
    return b;
}

static GtkWidget *menu(Workspace *app)
{
    const struct {const char *name; Action action;} items[] = {
        {"Edit character", EDIT}, {"World info", WORLD}, {"Story settings", NOTES}, {"Prompt preview", PREVIEW},
        {"Generation", GENERATION}, {"Inference", INFERENCE}, {"Commands", HELP}, {"Import lore", IMPORT_LORE},
        {"Export lore", EXPORT_LORE}, {"Edit lore JSON", LORE}, {"Export character JSON", EXPORT_CARD}, {"Export character PNG", EXPORT_PNG},
        {"Export story JSONL", EXPORT_CHAT}
    };
    GtkWidget *b = gtk_menu_button_new();
    gtk_menu_button_set_icon_name(GTK_MENU_BUTTON(b), "view-more-symbolic");
    gtk_widget_set_tooltip_text(b, "More Tavern actions");
    GtkWidget *popover = gtk_popover_new();
    GtkWidget *list = box(GTK_ORIENTATION_VERTICAL, 2, NULL);
    for (guint i = 0; i < G_N_ELEMENTS(items); ++i) append(list, action_button(app, items[i].name, items[i].action));
    GtkWidget *container = scroll(list);
    gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(container), 335);
    gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(container), TRUE);
    gtk_popover_set_child(GTK_POPOVER(popover), container);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(b), popover);
    return b;
}

GtkWidget *build_tavern(Workspace *app)
{
    Tavern *tv = g_new0(Tavern, 1);
    if (!tv_open(&tv->store, app->path, app->scope)) {
        g_free(tv);
        return prose("Could not open Tavern. Check the workspace folder and permissions.", "notice");
    }
    app->tavern_state = tv;
    tv->limit = 40;
    tv->format = g_regex_new("\\*\\*([^*\\n]+)\\*\\*|\\*([^*\\n]+)\\*|“[^”\\n]+”|\"[^\"\\n]+\"",
                             0, 0, NULL);
    load_preferences(app);
    GtkWidget *page = box(GTK_ORIENTATION_VERTICAL, 0, NULL);
    tv->top = box(GTK_ORIENTATION_HORIZONTAL, 2, "tavern-toolbar");
    gtk_widget_set_halign(tv->top, GTK_ALIGN_CENTER);
    gtk_widget_set_margin_top(tv->top, 5);
    gtk_widget_set_margin_bottom(tv->top, 5);
    append(tv->top, action_button(app, "Characters", CARDS));
    append(tv->top, action_button(app, "Personas", PERSONAS));
    append(tv->top, action_button(app, "Stories", STORIES));
    append(tv->top, backdrop_menu(app));
    append(tv->top, menu(app));
    append(page, tv->top);
    GtkWidget *overlay = gtk_overlay_new();
    tv->background = gtk_drawing_area_new();
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(tv->background), draw_scene, tv, NULL);
    gtk_overlay_set_child(GTK_OVERLAY(overlay), tv->background);
    tv->stage = box(GTK_ORIENTATION_VERTICAL, 7, NULL);
    gtk_overlay_add_overlay(GTK_OVERLAY(overlay), tv->stage);
    gtk_overlay_set_measure_overlay(GTK_OVERLAY(overlay), tv->stage, TRUE);
    g_signal_connect(overlay, "get-child-position", G_CALLBACK(position_stage), tv);
    gtk_widget_set_vexpand(overlay, TRUE);
    append(page, overlay);
    tv->background_record = tv_json(&tv->store, "SELECT body FROM tavern WHERE scope=?1 AND kind='background'", app->scope);
    char *back = tv_field(&tv->store, tv->background_record, "$.image");
    tv->wallpaper = from_text(back, 1600);
    g_free(back);
    sync_backdrop(tv);
    GtkWidget *head = box(GTK_ORIENTATION_HORIZONTAL, 8, "chat-card");
    gtk_widget_add_css_class(head, "tavern-glass");
    gtk_widget_set_margin_top(head, 9);
    tv->portrait = box(GTK_ORIENTATION_HORIZONTAL, 0, NULL);
    append(head, tv->portrait);
    GtkWidget *name = box(GTK_ORIENTATION_VERTICAL, 2, NULL);
    tv->title = caption("", "section");
    tv->subtitle = caption("", "muted");
    append(name, tv->title);
    append(name, tv->subtitle);
    append(head, name);
    tv->speakers = gtk_menu_button_new();
    gtk_menu_button_set_label(GTK_MENU_BUTTON(tv->speakers), "Cast");
    gtk_widget_set_tooltip_text(tv->speakers, "Choose who speaks next");
    append(head, tv->speakers);
    append(head, action_button(app, "Story", NOTES));
    append(head, action_button(app, "+ New", NEW_STORY));
    append(tv->stage, head);
    tv->feed = box(GTK_ORIENTATION_VERTICAL, 11, NULL);
    tv->scroll = scroll(tv->feed);
    gtk_widget_add_css_class(tv->scroll, "tavern-list");
    append(tv->stage, tv->scroll);
    GtkWidget *composer = box(GTK_ORIENTATION_VERTICAL, 5, "prompt");
    gtk_widget_add_css_class(composer, "chat-card");
    gtk_widget_add_css_class(composer, "tavern-glass");
    gtk_widget_set_margin_bottom(composer, 10);
    tv->status = caption("", "muted");
    tv->recovery = box(GTK_ORIENTATION_HORIZONTAL, 5, NULL);
    GtkWidget *copy = button("Save a copy", NULL, G_CALLBACK(recover), app);
    g_object_set_data(G_OBJECT(copy), "copy", GINT_TO_POINTER(1));
    append(tv->recovery, copy);
    append(tv->recovery, button("Reload", NULL, G_CALLBACK(recover), app));
    gtk_widget_set_visible(tv->recovery, FALSE);
    append(composer, tv->recovery);
    tv->actions = box(GTK_ORIENTATION_HORIZONTAL, 1, NULL);
    const char *modes[] = {"Reply", "Regenerate", "Continue", "Impersonate"};
    for (guint i = 0; i < G_N_ELEMENTS(modes); ++i) {
        GtkWidget *b = compact_button(modes[i], G_CALLBACK(generate_clicked), app);
        tv->mode_buttons[i] = b;
        g_object_set_data(G_OBJECT(b), "mode", GUINT_TO_POINTER(i));
        append(tv->actions, b);
    }
    GtkWidget *generation = action_button(app, "Tune", GENERATION);
    gtk_widget_set_tooltip_text(generation, "Generation presets and sampling");
    gtk_widget_set_hexpand(generation, TRUE);
    gtk_widget_set_halign(generation, GTK_ALIGN_END);
    append(tv->actions, generation);
    append(composer, tv->actions);
    GtkWidget *row = box(GTK_ORIENTATION_HORIZONTAL, 7, NULL);
    tv->composer = text_view("output");
    GtkWidget *entry = scroll(tv->composer);
    gtk_widget_set_hexpand(entry, TRUE);
    gtk_widget_set_vexpand(entry, FALSE);
    gtk_scrolled_window_set_min_content_height(GTK_SCROLLED_WINDOW(entry), 52);
    gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(entry), 97);
    gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(entry), TRUE);
    GtkWidget *prompt = gtk_overlay_new();
    gtk_widget_set_hexpand(prompt, TRUE);
    gtk_overlay_set_child(GTK_OVERLAY(prompt), entry);
    tv->hint = caption("", "muted");
    gtk_widget_set_valign(tv->hint, GTK_ALIGN_START);
    gtk_widget_set_can_target(tv->hint, FALSE);
    gtk_overlay_add_overlay(GTK_OVERLAY(prompt), tv->hint);
    append(row, prompt);
    tv->send = button("Send", "primary", G_CALLBACK(tv_send), app);
    gtk_widget_set_valign(tv->send, GTK_ALIGN_END);
    append(row, tv->send);
    append(composer, row);
    append(composer, tv->status);
    append(tv->stage, composer);
    g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv->composer)), "changed", G_CALLBACK(draft_changed), app);
    GtkEventController *keys = gtk_event_controller_key_new();
    gtk_event_controller_set_propagation_phase(keys, GTK_PHASE_CAPTURE);
    g_signal_connect(keys, "key-pressed", G_CALLBACK(on_key), app);
    gtk_widget_add_controller(tv->composer, keys);
    paint(app);
    return page;
}

void tavern_cleanup(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    if (!tv) return;
    unqueue(&tv->save_timer);
    unqueue(&tv->scroll_timer);
    g_clear_object(&tv->wallpaper);
    g_free(tv->background_record);
    g_regex_unref(tv->format);
    char *temporary = app->testing && !app->chat_state ? g_strdup(tv->store.book.path) : NULL;
    tv_close(&tv->store);
    if (temporary) { g_remove(temporary); g_free(temporary); }
    g_free(tv);
    app->tavern_state = NULL;
}

gboolean tavern_test(Workspace *app)
{
    Tavern *tv = app->tavern_state;
    if (!tv || !app->testing) return FALSE;
    TavernStore *s = &tv->store;
    set_contents(tv->composer, "/send Look, {{char}}!");
    tv_send(NULL, app);
    char *prompt = tv_prompt(s, TV_REPLY, NULL);
    gboolean ok = prompt && strstr(prompt, "Look, Mira Vale!") && strstr(prompt, "Nightjar vanished") &&
        strstr(prompt, "Traveler") && !strstr(prompt, "lantern");
    g_free(prompt);
    ok = ok && tv_commit(s, tv_complete(s, TV_REPLY, "Yes."), FALSE) &&
        tv_commit(s, tv_complete(s, TV_CONTINUE, "I hear it."), FALSE) &&
        tv_commit(s, tv_complete(s, TV_REGENERATE, "Listen."), FALSE);
    char *jsonl = tv_export_chat(s);
    char *scene = jsonl ? tv_read_chat(s, jsonl) : NULL;
    ok = ok && scene && strstr(scene, "Yes. I hear it.") && strstr(scene, "Listen.");
    g_free(jsonl);
    g_free(scene);
    gsize size = 0;
    char *png = export_data(s, EXPORT_PNG, &size);
    char *card = png ? decode_card(s, png, size) : NULL;
    ok = ok && card && strstr(card, "Mira Vale") && size > 4 && !complete_png(png, size - 4);
    /* The smoke workspace is disposable. Exercise the actual image, picker,
     * font and sampler persistence paths without needing a model or a GPU. */
    ok = ok && import_data(app, BACKDROP, NULL, png, size) && tv->wallpaper && tv->background_record;
    char *stored = tv_json(s, "SELECT body FROM tavern WHERE scope=?1 AND kind='background'", app->scope);
    ok = ok && stored && !g_strcmp0(stored, tv->background_record);
    g_free(stored);
    const char lore[] = "{\"recursive_scanning\":true,\"entries\":["
        "{\"keys\":[\"Nightjar\"],\"content\":\"The blue box\"},"
        "{\"keys\":[\"BLUE\"],\"content\":\"An echo\"},"
        "{\"keys\":[\"BLUE\"],\"case_sensitive\":true,\"content\":\"Not included\"},"
        "{\"keys\":[\"Mira\"],\"selective\":true,\"secondary_keys\":[\"lantern\"],\"content\":\"Hidden\"}]}";
    gboolean active[TV_LORE_LIMIT];
    tv_active_lore(s, lore, active);
    ok = ok && active[0] && active[1] && !active[2] && !active[3];
    select_theme(tv->scene_buttons[MIDNIGHT], app);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tv->text_size), 21);
    save_sampling(app, presets[1].sampling, FALSE, TRUE);
    save_sampling(app, presets[2].sampling, FALSE, FALSE);
    load_preferences(app);
    stored = tv_json(s, "SELECT body FROM tavern WHERE scope=?1 AND kind='background'", app->scope);
    ok = ok && !stored && !tv->wallpaper && tv->theme == MIDNIGHT && tv->message_px == 21 &&
        tv->has_custom && tv->custom.values[TOP_K] == 80 && tv->sampling.values[TOKENS] == 192 &&
        gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(tv->scene_buttons[MIDNIGHT]));
    g_free(stored);
    double invalid[] = {-1, 0, 0, 0};
    g_key_file_set_double_list(app->prefs, "Tavern", "sampling", invalid, SAMPLING_COUNT);
    g_key_file_set_integer(app->prefs, "Tavern", "size", 999);
    load_preferences(app);
    ok = ok && tv->sampling.values[TOP_K] == 40 && tv->message_px == 16;
    GtkWidget *markup = g_object_ref_sink(message_text(tv, "*Rain* and **fog** <script>"));
    ok = ok && !strcmp(gtk_label_get_text(GTK_LABEL(markup)), "Rain and fog <script>");
    g_object_unref(markup);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tv->text_size), 16);
    select_theme(tv->scene_buttons[ALPINE], app);
    g_free(card);
    g_free(png);
    paint(app);
    return ok;
}
