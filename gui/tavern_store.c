#include "tavern_store.h"
#include <stdarg.h>
#include <string.h>

/* JSON documents preserve card extensions and alternate takes across edits.
 * SQL syntax is static. Bind all values as UTF-8 strings, using json() in
 * queries where a parameter represents a structured value. */
static sqlite3_stmt *prepare(TavernStore *s, const char *sql, va_list args)
{
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(s->book.db, sql, -1, &stmt, NULL) != SQLITE_OK) return NULL;
    int count = sqlite3_bind_parameter_count(stmt);
    for (int i = 1; i <= count; i++) {
        const char *value = va_arg(args, const char *);
        if (!value || sqlite3_bind_text(stmt, i, value, -1, SQLITE_TRANSIENT) != SQLITE_OK) {
            sqlite3_finalize(stmt);
            return NULL;
        }
    }
    return stmt;
}

sqlite3_stmt *tv_query(TavernStore *s, const char *sql, ...)
{
    va_list args;
    va_start(args, sql);
    sqlite3_stmt *stmt = prepare(s, sql, args);
    va_end(args);
    return stmt;
}

static const char *column_text(sqlite3_stmt *stmt, int index)
{
    const char *value = (const char *)sqlite3_column_text(stmt, index);
    return value && g_utf8_validate(value, sqlite3_column_bytes(stmt, index), NULL) ? value : NULL;
}

const char *tv_column(sqlite3_stmt *stmt, int index)
{
    const char *value = column_text(stmt, index);
    return value ? value : "";
}

char *tv_json(TavernStore *s, const char *sql, ...)
{
    va_list args;
    va_start(args, sql);
    sqlite3_stmt *stmt = prepare(s, sql, args);
    va_end(args);
    char *value = stmt && sqlite3_step(stmt) == SQLITE_ROW ? g_strdup(column_text(stmt, 0)) : NULL;
    sqlite3_finalize(stmt);
    return value;
}

char *tv_field(TavernStore *s, const char *doc, const char *path)
{
    char *value = tv_json(s, "SELECT json_extract(?1,?2)", doc, path);
    return value ? value : g_strdup("");
}

static gboolean execute(TavernStore *s, sqlite3_stmt *stmt)
{
    gboolean ok = stmt && sqlite3_step(stmt) == SQLITE_DONE && sqlite3_changes(s->book.db) == 1;
    sqlite3_finalize(stmt);
    return ok;
}

gboolean tv_record(TavernStore *s, const char *kind, const char *previous, const char *body)
{
    if (!body || strlen(body) > 16 * 1024 * 1024) return FALSE;
    sqlite3_stmt *stmt = tv_query(s, previous ?
        "UPDATE tavern SET body=?3,touched=unixepoch('subsec') WHERE scope=?1 AND kind=?2 "
        "AND id=(?3->>'id') AND body=?4" :
        "INSERT INTO tavern(scope,kind,id,body,touched) VALUES(?1,?2,?3->>'id',?3,unixepoch('subsec'))",
        s->book.scope, kind, body, previous);
    return execute(s, stmt);
}

gboolean tv_remove(TavernStore *s, const char *kind, const char *doc)
{
    /* Keep referenced people intact. Scene deletion is also revision-checked. */
    sqlite3_stmt *stmt = tv_query(s, "DELETE FROM tavern WHERE scope=?1 AND kind=?2 AND body=?3 "
        "AND NOT EXISTS (SELECT 1 FROM tavern t WHERE t.scope=?1 AND t.kind='scene' AND "
        "((?3->>'id')=(t.body->>'persona') OR (?3->>'id') IN (SELECT value FROM json_each(t.body,'$.cast'))))",
        s->book.scope, kind, doc);
    return execute(s, stmt);
}

static char *lookup(TavernStore *s, const char *kind, const char *id)
{
    return tv_json(s, "SELECT body FROM tavern WHERE scope=?1 AND kind=?2 AND id=?3", s->book.scope, kind, id);
}

static gboolean activate(TavernStore *s, char *scene, gboolean save, gboolean create)
{
    if (!scene) return FALSE;
    char *actor_id = tv_field(s, scene, "$.speaker"), *persona_id = tv_field(s, scene, "$.persona");
    char *card = lookup(s, "card", actor_id), *persona = lookup(s, "persona", persona_id);
    g_free(actor_id);
    g_free(persona_id);
    if (!card || !persona || (save && !tv_record(s, "scene", create ? NULL : s->scene, scene))) {
        g_free(card);
        g_free(persona);
        g_free(scene);
        return FALSE;
    }
    g_free(s->scene);
    g_free(s->card);
    g_free(s->persona);
    s->scene = scene;
    s->card = card;
    s->persona = persona;
    return TRUE;
}

gboolean tv_commit(TavernStore *s, char *scene, gboolean create)
{
    return activate(s, scene, TRUE, create);
}

gboolean tv_switch(TavernStore *s, const char *scene_id)
{
    return activate(s, lookup(s, "scene", scene_id), FALSE, FALSE);
}

static char *expand(TavernStore *s, const char *card, const char *persona, const char *text, const char *original)
{
    /* Only these literal placeholders are substituted, once. Card content is
     * inert data, never a scripting language or a formatting expression. */
    const char *keys[] = {"char", "user", "persona", "scenario", "description", "personality", "original"};
    const char *paths[] = {"$.name", "$.name", "$.description", "$.scenario", "$.description", "$.personality"};
    char *values[G_N_ELEMENTS(keys)] = {0};
    GString *out = g_string_new(NULL);
    const char *p = text;
    while (*p && out->len < 1024 * 1024) {
        if (p[0] != '{' || p[1] != '{') { g_string_append_c(out, *p++); continue; }
        const char *key = p + 2;
        while (g_ascii_isspace(*key)) key++;
        gboolean found = FALSE;
        for (guint i = 0; i < G_N_ELEMENTS(keys); ++i) {
            size_t n = strlen(keys[i]);
            if (g_ascii_strncasecmp(key, keys[i], n)) continue;
            const char *end = key + n;
            while (g_ascii_isspace(*end)) end++;
            if (end[0] != '}' || end[1] != '}') continue;
            if (!values[i]) values[i] = i == 6 ? g_strdup(original ? original : "") :
                tv_field(s, i == 1 || i == 2 ? persona : card, paths[i]);
            g_string_append(out, values[i]);
            p = end + 2;
            found = TRUE;
            break;
        }
        if (!found) g_string_append_c(out, *p++);
    }
    for (guint i = 0; i < G_N_ELEMENTS(values); ++i) g_free(values[i]);
    if (*p || out->len > 1024 * 1024) {
        g_string_free(out, TRUE);
        return g_strdup("");
    }
    return g_string_free(out, FALSE);
}

static char *append_turn(TavernStore *s, const char *scene, const char *role, const char *name,
                         const char *actor, const char *choices)
{
    return tv_json(s, "SELECT json_set(?1,'$.draft','','$.messages[#]',"
        "json_object('role',?2,'name',?3,'speaker',?4,'choices',json(?5),'index',0,"
        "'time',cast(unixepoch('subsec')*1000 AS INTEGER))) WHERE json_array_length(?1,'$.messages')<2000",
        scene, role, name, actor, choices);
}

char *tv_new_scene(TavernStore *s, const char *card, const char *persona)
{
    char *id = g_uuid_string_random();
    char *scene = tv_json(s, "SELECT json_object('id',?1,'title','New chat','speaker',?2->>'id',"
        "'cast',json_array(?2->>'id'),'persona',?3->>'id','draft','','note','','depth',4,"
        "'interval',1,'history',48,'messages',json_array())", id, card, persona);
    g_free(id);
    sqlite3_stmt *stmt = tv_query(s, "SELECT ?1->>'first_mes' UNION ALL "
        "SELECT value FROM json_each(?1,'$.alternate_greetings') WHERE type='text'", card);
    char *choices = g_strdup("[]");
    guint count = 0;
    while (stmt && choices && sqlite3_step(stmt) == SQLITE_ROW && count < 100) {
        const char *greeting = tv_column(stmt, 0);
        if (!*greeting) continue;
        char *body = expand(s, card, persona, greeting, NULL);
        if (*body) {
            char *next = tv_json(s, "SELECT json_insert(?1,'$[#]',?2)", choices, body);
            g_free(choices);
            choices = next;
            ++count;
        }
        g_free(body);
    }
    sqlite3_finalize(stmt);
    if (count) {
        char *name = tv_field(s, card, "$.name"), *speaker = tv_field(s, card, "$.id");
        char *next = append_turn(s, scene, "assistant", name, speaker, choices);
        g_free(name);
        g_free(speaker);
        g_free(scene);
        scene = next;
    }
    g_free(choices);
    return scene;
}

char *tv_add(TavernStore *s, const char *role, const char *text, gboolean replace)
{
    const char *person = !strcmp(role, "user") ? s->persona : !strcmp(role, "assistant") ? s->card : NULL;
    char *name = person ? tv_field(s, person, "$.name") : g_strdup("Narrator");
    char *id = person ? tv_field(s, person, "$.id") : g_strdup("");
    char *body = replace ? expand(s, s->card, s->persona, text, NULL) : g_strdup(text);
    char *choices = tv_json(s, "SELECT json_array(?1)", body);
    char *scene = *body ? append_turn(s, s->scene, role, name, id, choices) : NULL;
    if (scene && !strcmp(role, "user")) {
        char *next = tv_json(s, "SELECT CASE WHEN (?1->>'title')='New chat' THEN "
            "json_set(?1,'$.title',substr(replace(?2,char(10),' '),1,48)) ELSE ?1 END", scene, body);
        g_free(scene);
        scene = next;
    }
    g_free(name);
    g_free(id);
    g_free(body);
    g_free(choices);
    return scene;
}

char *tv_complete(TavernStore *s, TavernMode mode, const char *text)
{
    if (mode == TV_IMPERSONATE) return tv_json(s, "SELECT json_set(?1,'$.draft',?2)", s->scene, text);
    if (mode == TV_REPLY) return tv_add(s, "assistant", text, FALSE);
    return tv_json(s, "WITH turn(m) AS (SELECT json_extract(?1,'$.messages[#-1]')) "
        "SELECT json_set(?1,'$.messages[#-1].index',json_array_length(m,'$.choices'),"
        "'$.messages[#-1].choices[#]',CASE WHEN ?3='continue' THEN "
        "(json_extract(m,'$.choices['||(m->>'index')||']'))||' '||?2 ELSE ?2 END) "
        "FROM turn WHERE (m->>'role')='assistant'", s->scene, text, mode == TV_CONTINUE ? "continue" : "retry");
}

char *tv_read_card(TavernStore *s, const char *json)
{
    char *id = g_uuid_string_random();
    char *card = tv_json(s, "WITH raw(c) AS (SELECT CASE WHEN json_type(?1,'$.data')='object' THEN "
        "?1->'data' ELSE ?1 END WHERE json_valid(?1)) "
        "SELECT json_set(json_remove(c,'$.portrait'),'$.id',?2,'$.name',trim(c->>'name'),"
        "'$.character_book.entries',json(coalesce((SELECT json_group_array(json(value)) "
        "FROM json_each(c,'$.character_book.entries') WHERE type='object'),'[]'))) FROM raw "
        "WHERE json_type(c,'$.name')='text' AND length(trim(c->>'name')) BETWEEN 1 AND 120 "
        "AND (SELECT count(*) FROM json_each(c,'$.character_book.entries'))<=1000", json, id);
    g_free(id);
    return card;
}

static gboolean seed(TavernStore *s)
{
    const char *cards[] = {
        "{\"name\":\"Mira Vale\",\"tags\":[\"Mystery\",\"Mountains\"],"
        "\"description\":\"Mira keeps the last telegraph station on the north pass. She knows every call sign in the valley.\","
        "\"scenario\":\"A signal has arrived from a train that disappeared twenty years ago. The mountain pass is closed by snow.\","
        "\"personality\":\"Alert and dryly funny. She speaks in short sentences and counts quietly as she listens.\","
        "\"first_mes\":\"*Mira turns down the oil lamp. Somewhere beneath the hiss of the blizzard, a brass key taps out three slow notes.*\\n\\n“Did you hear that, {{user}}? That’s the call sign of the Nightjar.”\\n\\n*She slides a strip of paper across the desk. Your name is on it.*\","
        "\"alternate_greetings\":[\"*A red lantern swings outside the telegraph office.*\\n\\n“Come in, {{user}}. We have until dawn to get that train off the mountain.”\"],"
        "\"character_book\":{\"entries\":[{\"comment\":\"The missing train\",\"keys\":[\"Nightjar\",\"train\"],\"content\":\"The Nightjar vanished at mile 41. Its final passenger manifest is sealed in a blue dispatch box.\"}]}}",
        "{\"name\":\"Orin\",\"tags\":[\"Adventure\",\"Airships\"],"
        "\"description\":\"A retired sky captain who trades impossible maps for good stories.\","
        "\"first_mes\":\"*Orin holds the map up to the window. An island of gold leaf drifts east across the page.*\\n\\n“Quick, {{user}}. Hold this corner before we lose the coast again.”\"}",
        "{\"name\":\"June Park\",\"tags\":[\"Slice of life\",\"Music\"],"
        "\"description\":\"The owner of a tiny record shop by the sea. She knows the stories behind every secondhand album.\","
        "\"first_mes\":\"*The needle skips. June smiles and lifts it off the record.*\\n\\n“Perfect timing. I found something in this sleeve that I think belongs to you.”\"}"
    };
    char *persona = tv_read_card(s, "{\"name\":\"Traveler\"}");
    gboolean ok = tv_record(s, "persona", NULL, persona);
    for (guint i = 0; ok && i < G_N_ELEMENTS(cards); i++) {
        char *card = tv_read_card(s, cards[i]);
        ok = tv_record(s, "card", NULL, card);
        if (ok && !i) {
            char *scene = tv_new_scene(s, card, persona);
            ok = tv_commit(s, tv_json(s, "SELECT json_set(?1,'$.title','The last signal')", scene), TRUE);
            g_free(scene);
        }
        g_free(card);
    }
    g_free(persona);
    return ok;
}

gboolean tv_open(TavernStore *s, const char *path, const char *scope)
{
    *s = (TavernStore){0};
    if (!chat_book_open(&s->book, path, scope)) return FALSE;
    if (sqlite3_exec(s->book.db, "BEGIN IMMEDIATE; CREATE TABLE IF NOT EXISTS tavern("
            "scope TEXT NOT NULL,id TEXT NOT NULL,kind TEXT NOT NULL,body TEXT NOT NULL,"
            "touched REAL NOT NULL,PRIMARY KEY(scope,id)) STRICT", NULL, NULL, NULL) != SQLITE_OK)
        goto failed;
    char *id = tv_json(s, "SELECT id FROM tavern WHERE scope=?1 AND kind='scene' ORDER BY touched DESC,rowid DESC LIMIT 1", scope);
    gboolean ok = id ? tv_switch(s, id) : seed(s);
    g_free(id);
    if (ok && sqlite3_exec(s->book.db, "COMMIT", NULL, NULL, NULL) == SQLITE_OK) return TRUE;
failed:
    tv_close(s);
    return FALSE;
}

void tv_close(TavernStore *s)
{
    g_free(s->scene);
    g_free(s->card);
    g_free(s->persona);
    chat_book_close(&s->book);
    *s = (TavernStore){0};
}

static gboolean matches(TavernStore *s, const char *keys, const char *context, const char *folded, gboolean sensitive)
{
    sqlite3_stmt *stmt = tv_query(s, "SELECT value FROM json_each(?1) WHERE type='text'", keys);
    gboolean match = FALSE;
    while (stmt && sqlite3_step(stmt) == SQLITE_ROW) {
        const char *value = tv_column(stmt, 0);
        if (!*value) continue;
        char *key = sensitive ? g_strdup(value) : g_utf8_casefold(value, -1);
        match = strstr(sensitive ? context : folded, key) != NULL;
        g_free(key);
        if (match) break;
    }
    sqlite3_finalize(stmt);
    return match;
}

static void section(GString *out, const char *text)
{
    if (!text || !*text || out->len > 2 * 1024 * 1024) return;
    if (out->len) g_string_append(out, "\n\n");
    g_string_append(out, text);
}

/* Preserve lore insertion order and limit both context size and recursion.
 * Only the selected take of a turn can trigger a world entry. */
static void lore(TavernStore *s, const char *book, ChatThread *t, GString *before, GString *after,
                 gboolean selected[TV_LORE_LIMIT])
{
    sqlite3_stmt *settings = tv_query(s, "SELECT min(100,max(1,coalesce(?1->>'scan_depth',6))),"
        "min(8192,max(1,coalesce(?1->>'token_budget',1024))),?1->>'recursive_scanning' "
        "FROM (SELECT 1)", book);
    guint depth = 6;
    glong remaining = 4096;
    int passes = 1;
    if (settings && sqlite3_step(settings) == SQLITE_ROW) {
        depth = (guint)sqlite3_column_int(settings, 0);
        remaining = 4 * sqlite3_column_int(settings, 1);
        if (sqlite3_column_int(settings, 2)) passes = 4;
    }
    sqlite3_finalize(settings);
    GString *context = g_string_new(NULL);
    guint count = t->messages->len;
    for (guint i = count > depth ? count - depth : 0; i < count; i++) {
        ChatMessage *m = g_ptr_array_index(t->messages, i);
        section(context, m->text);
    }
    sqlite3_stmt *entries = tv_query(s, "SELECT key,value->>'content',value->>'constant',value->>'selective',"
        "value->>'case_sensitive',coalesce(value->'keys',value->'key','[]'),"
        "coalesce(value->'secondary_keys',value->'keysecondary','[]') "
        "FROM json_each(?1,'$.entries') WHERE type='object' AND coalesce(value->>'enabled',NOT coalesce(value->>'disable',0)) "
        "LIMIT 1000", book);
    memset(selected, 0, sizeof(*selected) * TV_LORE_LIMIT);
    for (int pass = 0; entries && pass < passes; ++pass) {
        char *folded = g_utf8_casefold(context->str, -1);
        GString *next = g_string_new(NULL);
        while (sqlite3_step(entries) == SQLITE_ROW && remaining > 0) {
            guint index = (guint)sqlite3_column_int(entries, 0);
            if (index >= TV_LORE_LIMIT || selected[index]) continue;
            const char *text = tv_column(entries, 1);
            glong length = g_utf8_strlen(text, -1);
            if (length <= 0 || length > remaining) continue;
            gboolean sensitive = sqlite3_column_int(entries, 4);
            const char *keys = tv_column(entries, 5), *extra = tv_column(entries, 6);
            if (!sqlite3_column_int(entries, 2) && (!matches(s, keys, context->str, folded, sensitive) ||
                (sqlite3_column_int(entries, 3) && strcmp(extra, "[]") &&
                 !matches(s, extra, context->str, folded, sensitive)))) continue;
            selected[index] = TRUE;
            remaining -= length;
            section(next, text);
        }
        g_free(folded);
        g_string_free(context, TRUE);
        context = next;
        sqlite3_reset(entries);
        if (!context->len) break;
    }
    sqlite3_finalize(entries);
    g_string_free(context, TRUE);
    if (!before || !after) return;
    /* Activation consumes the budget in book order. Only the final prompt
     * is sorted by the requested insertion order. */
    entries = tv_query(s, "SELECT key,value->>'content',value->>'position' FROM json_each(?1,'$.entries') "
        "WHERE type='object' ORDER BY coalesce(value->>'insertion_order',value->>'order',key) LIMIT 1000", book);
    while (entries && sqlite3_step(entries) == SQLITE_ROW) {
        guint i = (guint)sqlite3_column_int(entries, 0);
        if (i < TV_LORE_LIMIT && selected[i])
            section(!strcmp(tv_column(entries, 2), "before_char") ? before : after, tv_column(entries, 1));
    }
    sqlite3_finalize(entries);
}

static void prompt_section(TavernStore *s, GString *out, const char *card, const char *prefix, const char *source)
{
    if (!*source) return;
    char *value = expand(s, card, s->persona, source, NULL);
    if (prefix) {
        section(out, prefix);
        g_string_append_c(out, '\n');
        g_string_append(out, value);
    } else section(out, value);
    g_free(value);
}

static ChatThread *recent_turns(TavernStore *s, TavernMode mode)
{
    ChatThread *t = chat_thread_new();
    char *cut = mode == TV_REGENERATE ? "1" : "0";
    sqlite3_stmt *turns = tv_query(s, "WITH turns AS (SELECT value AS m FROM json_each(?1,'$.messages') "
        "WHERE key < json_array_length(?1,'$.messages')-cast(?2 AS INTEGER) ORDER BY key DESC LIMIT (?1->>'history')) "
        "SELECT m->>'role',json_extract(m,'$.choices['||(m->>'index')||']'),"
        "CASE WHEN json_array_length(?1,'$.cast')>1 THEN m->>'name' END FROM turns", s->scene, cut);
    while (turns && sqlite3_step(turns) == SQLITE_ROW) {
        const char *name = tv_column(turns, 2);
        char *value = g_strconcat(name, *name ? ": " : "", tv_column(turns, 1), NULL);
        chat_add_message(t, tv_column(turns, 0), value, 0, 0, FALSE);
        g_free(value);
    }
    sqlite3_finalize(turns);
    for (guint i = 0; i < t->messages->len / 2; ++i) {
        guint j = t->messages->len - i - 1;
        gpointer swap = t->messages->pdata[i];
        t->messages->pdata[i] = t->messages->pdata[j];
        t->messages->pdata[j] = swap;
    }
    return t;
}

void tv_active_lore(TavernStore *s, const char *book, gboolean active[TV_LORE_LIMIT])
{
    ChatThread *t = recent_turns(s, TV_REPLY);
    lore(s, book, t, NULL, NULL, active);
    chat_thread_free(t);
}

char *tv_prompt(TavernStore *s, TavernMode mode, const char *architecture)
{
    char *actor = NULL;
    if (mode == TV_CONTINUE || mode == TV_REGENERATE) {
        char *speaker = tv_field(s, s->scene, "$.messages[#-1].speaker");
        actor = lookup(s, "card", speaker);
        g_free(speaker);
    }
    const char *card = actor ? actor : s->card;
    ChatThread *t = recent_turns(s, mode);
    GString *system = g_string_new(NULL), *before = g_string_new(NULL), *after = g_string_new(NULL);
    char *book = tv_field(s, card, "$.character_book");
    gboolean active[TV_LORE_LIMIT];
    lore(s, book, t, before, after, active);
    g_free(book);
    char *original = expand(s, card, s->persona, "Write the next reply as {{char}} in a roleplay with {{user}}. "
        "Stay in character, put actions between asterisks, and leave {{user}}’s choices and words to them.", NULL);
    char *custom = tv_field(s, card, "$.system_prompt");
    char *instructions = *custom ? expand(s, card, s->persona, custom, original) : g_strdup(original);
    section(system, instructions);
    g_free(instructions);
    g_free(original);
    g_free(custom);
    prompt_section(s, system, card, NULL, before->str);
    const char *keys[] = {"$.description", "$.personality", "$.scenario"};
    for (guint i = 0; i < G_N_ELEMENTS(keys); i++) {
        char *value = tv_field(s, card, keys[i]);
        prompt_section(s, system, card, NULL, value);
        g_free(value);
    }
    prompt_section(s, system, card, NULL, after->str);
    g_string_free(before, TRUE);
    g_string_free(after, TRUE);
    char *persona = tv_field(s, s->persona, "$.description"), *name = tv_field(s, s->persona, "$.name");
    char *about = g_strconcat("About ", name, NULL);
    prompt_section(s, system, card, about, persona);
    g_free(persona);
    g_free(name);
    g_free(about);
    char *example = tv_field(s, card, "$.mes_example");
    prompt_section(s, system, card, "Example dialogue", example);
    g_free(example);
    sqlite3_stmt *cast = tv_query(s, "SELECT body,body->>'name',body->>'description' FROM tavern "
        "WHERE scope=?1 AND kind='card' AND id IN (SELECT value FROM json_each(?2,'$.cast')) AND id!=(?3->>'id')",
        s->book.scope, s->scene, card);
    while (cast && sqlite3_step(cast) == SQLITE_ROW) {
        char *title = g_strconcat("Also present — ", tv_column(cast, 1), NULL);
        section(system, title);
        prompt_section(s, system, tv_column(cast, 0), NULL, tv_column(cast, 2));
        g_free(title);
    }
    sqlite3_finalize(cast);
    g_free(t->instruction);
    t->instruction = g_string_free(system, FALSE);
    sqlite3_stmt *note = tv_query(s, "SELECT ?1->>'note',?1->>'depth' WHERE (?1->>'note')!='' AND "
        "(SELECT count(*) FROM json_each(?1,'$.messages') WHERE (value->>'role')='user')%(?1->>'interval')=0", s->scene);
    if (note && sqlite3_step(note) == SQLITE_ROW) {
        char *body = expand(s, card, s->persona, tv_column(note, 0), NULL);
        int pos = MAX(0, (int)t->messages->len - sqlite3_column_int(note, 1));
        chat_add_message(t, "system", body, 0, 0, FALSE);
        gpointer last = g_ptr_array_steal_index(t->messages, t->messages->len - 1);
        g_ptr_array_insert(t->messages, pos, last);
        g_free(body);
    }
    sqlite3_finalize(note);
    char *post = tv_field(s, card, "$.post_history_instructions");
    if (*post) {
        char *body = expand(s, card, s->persona, post, NULL);
        chat_add_message(t, "system", body, 0, 0, FALSE);
        g_free(body);
    }
    g_free(post);
    ChatMessage *last = t->messages->len ? g_ptr_array_index(t->messages, t->messages->len - 1) : NULL;
    const char *follow = mode == TV_CONTINUE ? "Continue the last reply from where it ended. Write only the continuation." :
        mode == TV_IMPERSONATE ? "For this turn only, draft the next message as {{user}}, not {{char}}. Return only the draft." :
        !last || strcmp(last->role, "user") ? "Write the next reply as {{char}}." : NULL;
    if (follow) {
        char *body = expand(s, card, s->persona, follow, NULL);
        chat_add_message(t, "user", body, 0, 0, FALSE);
        g_free(body);
    }
    char *prompt = chat_prompt(t, architecture);
    chat_thread_free(t);
    g_free(actor);
    return prompt;
}

char *tv_read_chat(TavernStore *s, const char *jsonl)
{
    GString *messages = g_string_new("[");
    guint count = 0;
    const char *cursor = jsonl;
    gboolean valid = TRUE;
    while (*cursor && valid) {
        const char *end = strchr(cursor, '\n');
        if (!end) end = cursor + strlen(cursor);
        char *row = g_strstrip(g_strndup(cursor, (gsize)(end - cursor)));
        cursor = *end ? end + 1 : end;
        if (!*row) { g_free(row); continue; }
        char *turn = tv_json(s, "WITH data AS (SELECT coalesce(?1->>'role',CASE WHEN ?1->>'is_user' THEN 'user' "
            "WHEN ?1->>'is_system' THEN 'system' ELSE 'assistant' END) role,coalesce(?1->>'index',?1->>'swipe_id',0) n,"
            "coalesce(?1->'choices',?1->'swipes',json_array(coalesce(?1->>'mes',?1->>'content'))) choices "
            "WHERE json_valid(?1)) SELECT CASE WHEN ?1->'chat_metadata' IS NOT NULL OR ?1->'character_name' IS NOT NULL "
            "OR ?1->'user_name' IS NOT NULL THEN 'header' ELSE json_object('role',role,'name',coalesce(?1->>'name',''),"
            "'index',n,'choices',json(choices),'time',coalesce(?1->>'time',unixepoch(?1->>'send_date','subsec')*1000,"
            "unixepoch('subsec')*1000)) END FROM data WHERE role IN ('user','system','assistant') AND "
            "(?1->'chat_metadata' IS NOT NULL OR ?1->'character_name' IS NOT NULL OR ?1->'user_name' IS NOT NULL OR "
            "(typeof(n)='integer' AND n>=0 AND n<json_array_length(choices) AND "
            "NOT EXISTS(SELECT 1 FROM json_each(choices) WHERE type!='text') AND "
            "trim(json_extract(choices,'$['||n||']'))!=''))", row);
        g_free(row);
        if (!turn || count >= CHAT_MAX_MESSAGES) valid = FALSE;
        else if (!strcmp(turn, "header")) valid = !count;
        else {
            if (count++) g_string_append_c(messages, ',');
            g_string_append(messages, turn);
        }
        g_free(turn);
    }
    g_string_append_c(messages, ']');
    char *id = g_uuid_string_random();
    char *scene = valid && count ? tv_json(s, "SELECT json_set(?1,'$.id',?2,'$.title','Imported chat',"
        "'$.draft','','$.messages',json(?3))", s->scene, id, messages->str) : NULL;
    g_string_free(messages, TRUE);
    g_free(id);
    return scene;
}

char *tv_export_chat(TavernStore *s)
{
    char *header = tv_json(s, "SELECT json_object('character_name',?1->>'name','user_name',?2->>'name',"
        "'chat_metadata',json_object(),'create_date',strftime('%Y-%m-%dT%H:%M:%fZ','now'))", s->card, s->persona);
    GString *out = g_string_new(header);
    g_free(header);
    sqlite3_stmt *rows = tv_query(s, "SELECT json_object('name',value->>'name','is_user',"
        "json(CASE WHEN (value->>'role')='user' THEN 'true' ELSE 'false' END),'is_system',"
        "json(CASE WHEN (value->>'role')='system' THEN 'true' ELSE 'false' END),"
        "'send_date',strftime('%Y-%m-%dT%H:%M:%fZ',(value->>'time')/1000.0,'unixepoch'),"
        "'mes',json_extract(value,'$.choices['||(value->>'index')||']'),'swipes',json(value->'choices'),"
        "'swipe_id',value->>'index') FROM json_each(?1,'$.messages')", s->scene);
    int rc = SQLITE_ERROR;
    while (rows && (rc = sqlite3_step(rows)) == SQLITE_ROW) {
        g_string_append_c(out, '\n');
        g_string_append(out, tv_column(rows, 0));
    }
    sqlite3_finalize(rows);
    return g_string_free(out, rc != SQLITE_DONE);
}
