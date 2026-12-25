#ifndef FYODOR_REPORT_JSON_H
#define FYODOR_REPORT_JSON_H

#include <glib.h>
#include <sqlite3.h>
#include <string.h>

typedef struct Json Json;
struct Json {
    char *type, *value;
    GHashTable *children;
    guint depth;
};

static void json_free(gpointer data)
{
    Json *node = data;
    if (!node) return;
    g_free(node->value);
    g_free(node->type);
    if (node->children) g_hash_table_unref(node->children);
    g_free(node);
}

static const char *column(sqlite3_stmt *statement, int index)
{
    return (const char *)sqlite3_column_text(statement, index);
}

/* Use the bundled SQLite parser. Each child is addressed by its literal
 * object key or decimal array index. A pointer never becomes SQL or JSONPath. */
static Json *parse_document(const char *text, guint max_nodes)
{
    if (!text) return NULL;
    sqlite3 *db = NULL;
    sqlite3_stmt *rows = NULL;
    Json *root = NULL;
    const char sql[] = "SELECT id,parent,key,type,atom FROM json_tree(?1) WHERE json_valid(?1)";
    gboolean ok = sqlite3_open(":memory:", &db) == SQLITE_OK &&
                  sqlite3_prepare_v2(db, sql, -1, &rows, NULL) == SQLITE_OK &&
                  sqlite3_bind_text(rows, 1, text, -1, SQLITE_STATIC) == SQLITE_OK;
    GHashTable *index = g_hash_table_new(g_direct_hash, g_direct_equal);
    int rc = SQLITE_OK;
    guint count = 0;
    while (ok && (rc = sqlite3_step(rows)) == SQLITE_ROW) {
        Json *parent = root ? g_hash_table_lookup(index, GINT_TO_POINTER(sqlite3_column_int(rows, 1))) : NULL;
        const char *value = column(rows, 4), *key = column(rows, 2);
        if (++count > max_nodes || (root && (!parent || !parent->children || !key || parent->depth >= 32)) ||
            (key && !g_utf8_validate(key, sqlite3_column_bytes(rows, 2), NULL)) ||
            (value && !g_utf8_validate(value, sqlite3_column_bytes(rows, 4), NULL))) {
            ok = FALSE;
            break;
        }
        Json *node = g_new0(Json, 1);
        node->type = g_strdup(column(rows, 3));
        node->value = g_strdup(value);
        if (!strcmp(node->type, "object") || !strcmp(node->type, "array"))
            node->children = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, json_free);
        if (parent) {
            node->depth = parent->depth + 1;
            g_hash_table_replace(parent->children, g_strdup(key), node);
        } else root = node;
        g_hash_table_insert(index, GINT_TO_POINTER(sqlite3_column_int(rows, 0)), node);
    }
    g_hash_table_unref(index);
    sqlite3_finalize(rows);
    sqlite3_close(db);
    if (!ok || rc != SQLITE_DONE) g_clear_pointer(&root, json_free);
    return root;
}

static Json *child(const Json *node, const char *key)
{
    return node && node->children ? g_hash_table_lookup(node->children, key) : NULL;
}

static Json *item(const Json *node, guint i)
{
    char key[16];
    g_snprintf(key, sizeof(key), "%u", i);
    return child(node, key);
}

static guint length(const Json *node)
{
    return node && node->children ? g_hash_table_size(node->children) : 0;
}

static const char *get(const Json *node, const char *key)
{
    Json *value = child(node, key);
    return value && value->value ? value->value : "";
}

static gboolean typed(const Json *node, const char *type)
{
    return node && !strcmp(node->type, type);
}

static void quote(GString *json, const char *text)
{
    if (!text) { g_string_append(json, "null"); return; }
    g_string_append_c(json, '"');
    for (const char *p = text; *p; ++p) {
        if (*p == '"' || *p == '\\') g_string_append_c(json, '\\');
        if (*p == '\n') g_string_append(json, "\\n");
        else if (*p == '\t') g_string_append(json, "\\t");
        else if (*p == '\r') g_string_append(json, "\\r");
        else if ((guchar)*p < 32u) g_string_append_printf(json, "\\u%04x", (unsigned)*p);
        else g_string_append_c(json, *p);
    }
    g_string_append_c(json, '"');
}

#endif
