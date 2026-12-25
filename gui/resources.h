#ifndef FYODOR_GUI_RESOURCES_H
#define FYODOR_GUI_RESOURCES_H

#include "gui.h"
#include "fyodor_context.h"

/* Shared controls for the three views over the local store. */
GtkWidget *resource_label(const char *text, const char *style);
void fit_string_dropdown(GtkWidget *menu, int max_chars);
GtkWidget *resource_scroll(GtkWidget *child, int height);
GtkWidget *responsive_page(GtkWidget *body, GtkWidget *columns, int breakpoint);
GtkWidget *resource_page(GtkWidget *body, GtkWidget *columns);
void resource_clear(GtkWidget *list);
void resource_fit_list(GtkWidget *list);
void resource_message(GtkWidget *status, const char *message);
const char *resource_error(fyodor_store_result status);
const char *resource_kind_title(fyodor_resource_kind kind);

void context_add(Workspace *app, const fyodor_resource_ref *ref);
void context_cleanup(Workspace *app);
gboolean context_test(Workspace *app, const fyodor_resource_ref *ref);

#endif
