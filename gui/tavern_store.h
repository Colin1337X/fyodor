#ifndef FYODOR_TAVERN_STORE_H
#define FYODOR_TAVERN_STORE_H

#include "chat_store.h"

#define TV_FILE_MAX (12 * 1024 * 1024)
#define TV_LORE_LIMIT 1000

typedef enum { TV_REPLY, TV_REGENERATE, TV_CONTINUE, TV_IMPERSONATE } TavernMode;
typedef struct {
    ChatBook book;
    char *scene, *card, *persona;
} TavernStore;

gboolean tv_open(TavernStore *store, const char *path, const char *scope);
void tv_close(TavernStore *store);
sqlite3_stmt *tv_query(TavernStore *store, const char *sql, ...);
const char *tv_column(sqlite3_stmt *stmt, int index);
char *tv_json(TavernStore *store, const char *sql, ...);
char *tv_field(TavernStore *store, const char *doc, const char *path);
gboolean tv_switch(TavernStore *store, const char *scene_id);
gboolean tv_record(TavernStore *store, const char *kind, const char *previous, const char *body);
gboolean tv_remove(TavernStore *store, const char *kind, const char *doc);
/* Takes ownership of the new document on both success and failure. */
gboolean tv_commit(TavernStore *store, char *scene, gboolean create);
char *tv_new_scene(TavernStore *store, const char *card, const char *persona);
char *tv_add(TavernStore *store, const char *role, const char *text, gboolean expand);
char *tv_complete(TavernStore *store, TavernMode mode, const char *text);
char *tv_prompt(TavernStore *store, TavernMode mode, const char *architecture);
void tv_active_lore(TavernStore *store, const char *book, gboolean active[TV_LORE_LIMIT]);
char *tv_read_card(TavernStore *store, const char *json);
char *tv_read_chat(TavernStore *store, const char *jsonl);
char *tv_export_chat(TavernStore *store);

#endif
