#include "chat_store.h"
#include <math.h>
#include <string.h>

/* Keep conversations separate from the versioned resource schema. Never
 * adopt an existing SQLite file owned by a different application. */
#define CHAT_APP_ID 0x46434854
#define CHAT_HISTORY_MAX (16 * 1024 * 1024)

static void free_message(gpointer data)
{
    ChatMessage *m = data;
    g_free(m->role);
    g_free(m->text);
    g_free(m);
}

ChatThread *chat_thread_new(void)
{
    ChatThread *t = g_new0(ChatThread, 1);
    t->created = g_get_real_time() / 1000;
    t->title = g_strdup("New chat");
    t->draft = g_strdup("");
    t->instruction = g_strdup("");
    t->messages = g_ptr_array_new_with_free_func(free_message);
    return t;
}

void chat_thread_free(ChatThread *t)
{
    if (!t) return;
    g_ptr_array_unref(t->messages);
    g_free(t->title);
    g_free(t->draft);
    g_free(t->instruction);
    g_free(t);
}

void chat_add_message(ChatThread *t, const char *role, const char *text, gint64 tokens,
                      double seconds, gboolean stopped)
{
    ChatMessage *m = g_new0(ChatMessage, 1);
    m->role = g_strdup(role);
    m->text = g_strdup(text);
    m->tokens = tokens;
    m->seconds = seconds;
    m->stopped = stopped;
    g_ptr_array_add(t->messages, m);
    t->modified_messages = TRUE;
}

ChatThread *chat_branch(const ChatThread *original, guint index)
{
    if (index >= original->messages->len) return NULL;
    ChatThread *t = chat_thread_new();
    g_free(t->title);
    char *prefix = g_utf8_substring(original->title, 0, MIN(g_utf8_strlen(original->title, -1), 150));
    t->title = g_strconcat("Branch · ", prefix, NULL);
    g_free(prefix);
    g_free(t->instruction);
    t->instruction = g_strdup(original->instruction);
    t->format = original->format;
    for (guint i = 0; i < index; i++) {
        const ChatMessage *m = g_ptr_array_index(original->messages, i);
        chat_add_message(t, m->role, m->text, m->tokens, m->seconds, m->stopped);
    }
    const ChatMessage *source = g_ptr_array_index(original->messages, index);
    g_free(t->draft);
    t->draft = g_strdup(source->text);
    return t;
}

/* Each request carries its full visible history. Tool output is untrusted
 * text supplied as a user turn, matching the browser conversation adapter. */
char *chat_prompt(const ChatThread *t, const char *architecture)
{
    ChatFormat fmt = t->format;
    if (fmt == CHAT_AUTO)
        fmt = g_strcmp0(architecture, "gemma4") == 0 ? CHAT_GEMMA : CHAT_PLAIN;
    GString *prompt = g_string_new(NULL);
    for (guint i = 0; i <= t->messages->len; i++) {
        const ChatMessage *m = i ? g_ptr_array_index(t->messages, i - 1) : NULL;
        const char *role = !m || !strcmp(m->role, "system") ? "system" :
            !strcmp(m->role, "assistant") ? "assistant" : "user";
        const char *body = m ? m->text : (*t->instruction ? t->instruction : "You are Fyodor.");
        switch (fmt) {
        case CHAT_GEMMA:
            g_string_append_printf(prompt, "<|turn>%s\n%s<turn|>\n",
                                   !strcmp(role, "assistant") ? "model" : role, body);
            break;
        case CHAT_ML:
            g_string_append_printf(prompt, "<|im_start|>%s\n%s<|im_end|>\n", role, body);
            break;
        case CHAT_LLAMA3:
            g_string_append_printf(prompt, "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>", role, body);
            break;
        default:
            g_string_append_printf(prompt, "%s: %s\n", role, body);
        }
    }
    g_string_append(prompt, fmt == CHAT_GEMMA ? "<|turn>model\n<|channel>thought\n<channel|>" :
                    fmt == CHAT_ML ? "<|im_start|>assistant\n" :
                    fmt == CHAT_LLAMA3 ? "<|start_header_id|>assistant<|end_header_id|>\n\n" : "assistant: ");
    return g_string_free(prompt, FALSE);
}

static sqlite3_stmt *prepare(ChatBook *book, const char *sql)
{
    sqlite3_stmt *stmt = NULL;
    if (book->db) sqlite3_prepare_v2(book->db, sql, -1, &stmt, NULL);
    return stmt;
}

static gboolean bind_text(sqlite3_stmt *stmt, int index, const char *value)
{
    return sqlite3_bind_text(stmt, index, value, -1, SQLITE_TRANSIENT) == SQLITE_OK;
}

static const char *field(sqlite3_stmt *stmt, int index)
{
    if (sqlite3_column_type(stmt, index) != SQLITE_TEXT) return NULL;
    const char *text = (const char *)sqlite3_column_text(stmt, index);
    int n = sqlite3_column_bytes(stmt, index);
    return text && g_utf8_validate(text, n, NULL) && !memchr(text, '\0', (size_t)n) ? text : NULL;
}

gboolean chat_book_open(ChatBook *book, const char *path, const char *scope)
{
    *book = (ChatBook){.scope = scope, .path = g_strconcat(path, ".chats.db", NULL)};
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOFOLLOW;
    if (sqlite3_open_v2(book->path, &book->db, flags, NULL) != SQLITE_OK) goto failed;
    sqlite3_limit(book->db, SQLITE_LIMIT_LENGTH, 2 * CHAT_HISTORY_MAX);
    sqlite3_busy_timeout(book->db, 500);
    if (sqlite3_exec(book->db, "PRAGMA trusted_schema=OFF; BEGIN IMMEDIATE", NULL, NULL, NULL) != SQLITE_OK)
        goto failed;
    sqlite3_stmt *info = prepare(book, "SELECT application_id, user_version, "
        "(SELECT count(*) FROM sqlite_schema) FROM pragma_application_id, pragma_user_version");
    gboolean valid = FALSE, fresh = FALSE;
    if (info && sqlite3_step(info) == SQLITE_ROW) {
        int id = sqlite3_column_int(info, 0), version = sqlite3_column_int(info, 1);
        valid = id == CHAT_APP_ID && version == 1;
        fresh = id == 0 && version == 0 && sqlite3_column_int(info, 2) == 0;
    }
    sqlite3_finalize(info);
    if (fresh) {
        valid = sqlite3_exec(book->db,
            "CREATE TABLE chats(id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL, "
            "revision INTEGER NOT NULL, created INTEGER NOT NULL, touched INTEGER NOT NULL, "
            "title TEXT NOT NULL, draft TEXT NOT NULL, instruction TEXT NOT NULL, "
            "format INTEGER NOT NULL, messages TEXT NOT NULL, turns INTEGER NOT NULL) STRICT;"
            "CREATE INDEX chat_scope ON chats(scope,touched DESC);"
            "PRAGMA application_id=0x46434854; PRAGMA user_version=1;", NULL, NULL, NULL) == SQLITE_OK;
    }
    if (valid && sqlite3_exec(book->db, "COMMIT", NULL, NULL, NULL) == SQLITE_OK) return TRUE;
failed:
    chat_book_close(book);
    return FALSE;
}

void chat_book_close(ChatBook *book)
{
    if (book->db) sqlite3_close(book->db);
    g_free(book->path);
    *book = (ChatBook){0};
}

static void free_summary(gpointer data)
{
    ChatSummary *s = data;
    g_free(s->title);
    g_free(s);
}

GPtrArray *chat_book_list(ChatBook *book)
{
    sqlite3_stmt *stmt = prepare(book, "SELECT id,title,turns FROM chats WHERE scope=?1 ORDER BY touched DESC,id DESC");
    if (!stmt || !bind_text(stmt, 1, book->scope)) {
        sqlite3_finalize(stmt);
        return NULL;
    }
    GPtrArray *items = g_ptr_array_new_with_free_func(free_summary);
    int rc;
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const char *title = field(stmt, 1);
        if (!title || g_utf8_strlen(title, -1) > 160) continue;
        ChatSummary *summary = g_new0(ChatSummary, 1);
        summary->id = sqlite3_column_int64(stmt, 0);
        summary->title = g_strdup(title);
        summary->count = sqlite3_column_int(stmt, 2);
        g_ptr_array_add(items, summary);
    }
    sqlite3_finalize(stmt);
    if (rc == SQLITE_DONE) return items;
    g_ptr_array_unref(items);
    return NULL;
}

static gboolean parse_messages(ChatBook *book, ChatThread *t, const char *json)
{
    sqlite3_stmt *stmt = prepare(book,
        "SELECT type, value->>'role', value->>'text', value->>'tokens', value->>'seconds', "
        "json_type(value,'$.stopped')='true',json_type(value,'$.text') FROM json_each(?1)");
    if (!stmt || !bind_text(stmt, 1, json)) {
        sqlite3_finalize(stmt);
        return FALSE;
    }
    int rc;
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const char *role = field(stmt, 1), *text = field(stmt, 2);
        if (t->messages->len >= CHAT_MAX_MESSAGES || g_strcmp0(field(stmt, 0), "object") ||
            !role || !text || g_strcmp0(field(stmt, 6), "text") || strlen(text) > 2000000 ||
            (strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "tool"))) break;
        gint64 tokens = sqlite3_column_type(stmt, 3) == SQLITE_INTEGER ? sqlite3_column_int64(stmt, 3) : 0;
        int kind = sqlite3_column_type(stmt, 4);
        double seconds = kind == SQLITE_FLOAT || kind == SQLITE_INTEGER ? sqlite3_column_double(stmt, 4) : 0;
        gboolean stopped = !strcmp(role, "assistant") && sqlite3_column_int(stmt, 5);
        chat_add_message(t, role, text, MAX(tokens, 0), isfinite(seconds) && seconds > 0 ? seconds : 0, stopped);
    }
    sqlite3_finalize(stmt);
    return rc == SQLITE_DONE;
}

static char *messages_json(ChatBook *book, const ChatThread *t)
{
    sqlite3_stmt *stmt = prepare(book, "SELECT json_object('role',?1,'text',?2,'tokens',?3,"
        "'seconds',?4,'stopped',json(CASE WHEN ?5 THEN 'true' ELSE 'false' END))");
    if (!stmt) return NULL;
    GString *json = g_string_new("[");
    for (guint i = 0; i < t->messages->len; ++i) {
        const ChatMessage *m = g_ptr_array_index(t->messages, i);
        sqlite3_reset(stmt);
        if (!bind_text(stmt, 1, m->role) || !bind_text(stmt, 2, m->text) ||
            sqlite3_bind_int64(stmt, 3, m->tokens) || sqlite3_bind_double(stmt, 4, m->seconds) ||
            sqlite3_bind_int(stmt, 5, m->stopped) || sqlite3_step(stmt) != SQLITE_ROW || !field(stmt, 0)) {
            sqlite3_finalize(stmt);
            g_string_free(json, TRUE);
            return NULL;
        }
        if (i) g_string_append_c(json, ',');
        g_string_append(json, field(stmt, 0));
    }
    sqlite3_finalize(stmt);
    g_string_append_c(json, ']');
    return g_string_free(json, FALSE);
}

static ChatThread *read_thread(ChatBook *book, sqlite3_stmt *stmt)
{
    const char *title = field(stmt, 0), *draft = field(stmt, 1);
    const char *instruction = field(stmt, 2), *messages = field(stmt, 3);
    if (!title || !draft || !instruction || !messages || *messages != '[' ||
        g_utf8_strlen(draft, -1) > CHAT_MAX_DRAFT || g_utf8_strlen(instruction, -1) > CHAT_MAX_INSTRUCTION)
        return NULL;
    ChatThread *t = chat_thread_new();
    g_free(t->title);
    g_free(t->draft);
    g_free(t->instruction);
    t->title = g_utf8_substring(title, 0, MIN(160, g_utf8_strlen(title, -1)));
    g_strdelimit(t->title, "\r\n\t", ' ');
    t->draft = g_strdup(draft);
    t->instruction = g_strdup(instruction);
    gint64 created = sqlite3_column_int64(stmt, 4);
    if (created > 0 && created < G_GINT64_CONSTANT(8640000000000000)) t->created = created;
    int fmt = sqlite3_column_int(stmt, 5);
    if (fmt >= 0 && fmt < CHAT_FORMAT_COUNT) t->format = (ChatFormat)fmt;
    if (parse_messages(book, t, messages)) return t;
    chat_thread_free(t);
    return NULL;
}

ChatThread *chat_import_json(ChatBook *book, const char *json, gsize bytes)
{
    if (!bytes || bytes > CHAT_IMPORT_MAX || !g_utf8_validate(json, (gssize)bytes, NULL)) return NULL;
    sqlite3_stmt *stmt = prepare(book,
        "SELECT CASE WHEN json_type(?1,'$.title')='text' THEN ?1->>'title' ELSE 'Imported chat' END,"
        "CASE WHEN json_type(?1,'$.draft')='text' THEN ?1->>'draft' ELSE '' END,"
        "CASE WHEN json_type(?1,'$.instruction')='text' THEN ?1->>'instruction' ELSE '' END,"
        "?1->'messages',?1->>'created',?1->>'format' "
        "WHERE json_valid(?1) AND json_type(?1,'$.messages')='array' "
        "AND json_array_length(?1,'$.messages')<=2000");
    ChatThread *t = NULL;
    if (stmt && sqlite3_bind_text(stmt, 1, json, (int)bytes, SQLITE_TRANSIENT) == SQLITE_OK &&
        sqlite3_step(stmt) == SQLITE_ROW) t = read_thread(book, stmt);
    sqlite3_finalize(stmt);
    return t;
}

char *chat_export_json(ChatBook *book, const ChatThread *t)
{
    char *messages = messages_json(book, t);
    if (!messages) return NULL;
    sqlite3_stmt *stmt = prepare(book, "SELECT json_object('title',?1,'draft',?2,'instruction',?3,"
        "'messages',json(?4),'created',?5,'format',?6)");
    char *json = NULL;
    if (stmt && bind_text(stmt, 1, t->title) && bind_text(stmt, 2, t->draft) &&
        bind_text(stmt, 3, t->instruction) && bind_text(stmt, 4, messages) &&
        !sqlite3_bind_int64(stmt, 5, t->created) && !sqlite3_bind_int(stmt, 6, (int)t->format) &&
        sqlite3_step(stmt) == SQLITE_ROW) json = g_strdup(field(stmt, 0));
    sqlite3_finalize(stmt);
    g_free(messages);
    return json;
}

ChatThread *chat_book_load(ChatBook *book, gint64 id)
{
    sqlite3_stmt *stmt = prepare(book, "SELECT title,draft,instruction,messages,created,format,revision "
        "FROM chats WHERE scope=?1 AND id=?2");
    ChatThread *t = NULL;
    if (stmt && bind_text(stmt, 1, book->scope) && !sqlite3_bind_int64(stmt, 2, id) &&
        sqlite3_step(stmt) == SQLITE_ROW) {
        t = read_thread(book, stmt);
        if (t) {
            t->id = id;
            t->revision = sqlite3_column_int64(stmt, 6);
            t->modified_messages = FALSE;
        }
    }
    sqlite3_finalize(stmt);
    return t;
}

gboolean chat_book_save(ChatBook *book, ChatThread *t)
{
    if (!book->db || t->messages->len > CHAT_MAX_MESSAGES || g_utf8_strlen(t->draft, -1) > CHAT_MAX_DRAFT ||
        g_utf8_strlen(t->instruction, -1) > CHAT_MAX_INSTRUCTION) return FALSE;
    gboolean full = !t->id || t->modified_messages;
    char *messages = full ? messages_json(book, t) : NULL;
    if (full && (!messages || strlen(messages) > CHAT_HISTORY_MAX)) {
        g_free(messages);
        return FALSE;
    }
    sqlite3_stmt *stmt = prepare(book, t->id ?
        "UPDATE chats SET touched=?2,title=?3,draft=?4,instruction=?5,format=?6,turns=?7,"
        "messages=coalesce(?8,messages),revision=revision+1 WHERE scope=?1 AND id=?9 AND revision=?10" :
        "INSERT INTO chats(scope,touched,title,draft,instruction,format,turns,messages,created,revision)"
        " VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,1)");
    gboolean ok = stmt && bind_text(stmt, 1, book->scope) &&
        !sqlite3_bind_int64(stmt, 2, g_get_real_time()) && bind_text(stmt, 3, t->title) &&
        bind_text(stmt, 4, t->draft) && bind_text(stmt, 5, t->instruction) &&
        !sqlite3_bind_int(stmt, 6, (int)t->format) && !sqlite3_bind_int(stmt, 7, (int)t->messages->len) &&
        (!full || bind_text(stmt, 8, messages)) && !sqlite3_bind_int64(stmt, 9, t->id ? t->id : t->created) &&
        (!t->id || !sqlite3_bind_int64(stmt, 10, t->revision)) &&
        sqlite3_step(stmt) == SQLITE_DONE && sqlite3_changes(book->db) == 1;
    sqlite3_finalize(stmt);
    g_free(messages);
    if (ok) {
        if (!t->id) t->id = sqlite3_last_insert_rowid(book->db);
        ++t->revision;
        t->modified_messages = FALSE;
    }
    return ok;
}

gboolean chat_book_delete(ChatBook *book, const ChatThread *t)
{
    sqlite3_stmt *stmt = prepare(book, "DELETE FROM chats WHERE scope=?1 AND id=?2 AND revision=?3");
    gboolean ok = stmt && bind_text(stmt, 1, book->scope) && !sqlite3_bind_int64(stmt, 2, t->id) &&
        !sqlite3_bind_int64(stmt, 3, t->revision) && sqlite3_step(stmt) == SQLITE_DONE &&
        sqlite3_changes(book->db) == 1;
    sqlite3_finalize(stmt);
    return ok;
}
