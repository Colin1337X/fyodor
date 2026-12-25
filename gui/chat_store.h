#ifndef FYODOR_CHAT_STORE_H
#define FYODOR_CHAT_STORE_H

#include <glib.h>
#include <sqlite3.h>

#define CHAT_IMPORT_MAX (4 * 1024 * 1024)
#define CHAT_MAX_MESSAGES 2000
#define CHAT_MAX_DRAFT 200000
#define CHAT_MAX_INSTRUCTION 32768

typedef enum { CHAT_AUTO, CHAT_PLAIN, CHAT_GEMMA, CHAT_ML, CHAT_LLAMA3, CHAT_FORMAT_COUNT } ChatFormat;
typedef struct {
    char *role, *text;
    gint64 tokens;
    double seconds;
    gboolean stopped;
} ChatMessage;

typedef struct {
    gint64 id, revision, created;
    char *title, *draft, *instruction;
    ChatFormat format;
    GPtrArray *messages;
    gboolean modified_messages;
} ChatThread;

typedef struct {
    sqlite3 *db;
    const char *scope;
    char *path;
} ChatBook;

typedef struct {
    gint64 id;
    int count;
    char *title;
} ChatSummary;

struct Workspace;
const ChatThread *chat_current(struct Workspace *app);
ChatThread *chat_thread_new(void);
void chat_thread_free(ChatThread *thread);
void chat_add_message(ChatThread *thread, const char *role, const char *text, gint64 tokens,
                      double seconds, gboolean stopped);
ChatThread *chat_branch(const ChatThread *original, guint index);
char *chat_prompt(const ChatThread *thread, const char *architecture);
gboolean chat_book_open(ChatBook *book, const char *path, const char *scope);
void chat_book_close(ChatBook *book);
GPtrArray *chat_book_list(ChatBook *book);
ChatThread *chat_book_load(ChatBook *book, gint64 id);
gboolean chat_book_save(ChatBook *book, ChatThread *thread);
gboolean chat_book_delete(ChatBook *book, const ChatThread *thread);
ChatThread *chat_import_json(ChatBook *book, const char *json, gsize bytes);
char *chat_export_json(ChatBook *book, const ChatThread *thread);

#endif
