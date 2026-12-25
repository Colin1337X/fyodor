#ifndef FYODOR_REMOTE_H
#define FYODOR_REMOTE_H
#include "gui.h"
#include "chat_store.h"

/* A connection is only enabled for the current session. Credentials stay in
 * memory and are sent to curl over its private input pipe. */
typedef struct {
    char *url, *model, *key, *messages, *tools, *reply;
    gboolean stream, llama, fixed_seed;
} Connection;
Connection *remote_connection(Workspace *app, const char *messages, const char *tools, const char *model);
const char *remote_url(Workspace *app);
const char *remote_reply(Workspace *app);
char *remote_messages(const ChatThread *thread, const char *prompt);
void remote_free(Connection *connection);
gboolean remote_generate(Connection *connection, const nya_generation_request *request, GCancellable *cancel,
                         nya_generation_response *response, char *error, size_t capacity);
void remote_record(Workspace *app, Connection *connection);
gboolean run_conversation(Workspace *app, const ChatThread *thread, GtkWidget *output, PromptDone done);
gboolean remote_invoke(Workspace *app, const char *messages, const char *tools, const char *model,
                       const nya_generation_request *settings, GtkWidget *output, PromptDone done);
char *json_quote(const char *value);
#endif
