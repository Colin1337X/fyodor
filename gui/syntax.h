#ifndef FYODOR_CHAT_SYNTAX_H
#define FYODOR_CHAT_SYNTAX_H

/* Style UTF-8 byte ranges on a plain label. Model output is never markup. */
typedef enum { CODE_TEXT, CODE_C, CODE_JS, CODE_JSON, CODE_PY } CodeLanguage;
typedef enum { TOKEN_KEYWORD, TOKEN_NUMBER, TOKEN_STRING, TOKEN_COMMENT, TOKEN_COUNT } CodeToken;

static CodeLanguage code_language(const char *name)
{
    static const struct { const char *name; CodeLanguage language; } aliases[] = {
        {"c", CODE_C}, {"h", CODE_C}, {"cpp", CODE_C}, {"c++", CODE_C}, {"hpp", CODE_C},
        {"js", CODE_JS}, {"javascript", CODE_JS}, {"ts", CODE_JS}, {"typescript", CODE_JS},
        {"json", CODE_JSON}, {"py", CODE_PY}, {"python", CODE_PY}
    };
    for (guint i = 0; i < G_N_ELEMENTS(aliases); ++i)
        if (!g_ascii_strcasecmp(name, aliases[i].name)) return aliases[i].language;
    return CODE_TEXT;
}

static gboolean code_keyword(const char *word, gsize length, CodeLanguage language)
{
    static const char *const keywords[] = {
        "",
        " auto break case char const continue default do double else enum extern float for goto if int long "
        "register return short signed sizeof static struct switch typedef union unsigned void volatile while "
        "bool true false NULL nullptr class new delete this public protected private namespace using template "
        "typename constexpr try catch throw inline include define ",
        " as async await break case catch class const continue default delete do else enum export extends false "
        "finally for from function if import in instanceof interface let new null of return static super switch "
        "this throw true try type typeof undefined var void while yield ",
        " false true null ",
        " and as assert async await break class continue def del elif else except False finally for from global "
        "if import in is lambda None nonlocal not or pass raise return True try while with yield match case "
    };
    if (length > 12) return FALSE;
    char needle[16] = " ";
    memcpy(needle + 1, word, length);
    needle[length + 1] = ' ';
    return strstr(keywords[language], needle) != NULL;
}

static const char *number_end(const char *p)
{
    if (*p == '0' && (p[1] == 'x' || p[1] == 'X') && g_ascii_isxdigit(p[2])) {
        p += 2;
        while (g_ascii_isxdigit(*p)) ++p;
        return p;
    }
    while (g_ascii_isdigit(*p)) ++p;
    if (*p == '.' && g_ascii_isdigit(p[1])) {
        ++p;
        while (g_ascii_isdigit(*p)) ++p;
    }
    if (*p == 'e' || *p == 'E') {
        const char *exponent = p + 1;
        if (*exponent == '+' || *exponent == '-') ++exponent;
        if (g_ascii_isdigit(*exponent)) {
            p = exponent;
            while (g_ascii_isdigit(*p)) ++p;
        }
    }
    return p;
}

static PangoAttrList *code_attributes(const char *text, CodeLanguage language, gboolean dark)
{
    if (language == CODE_TEXT || strlen(text) > 65536) return NULL;
    static const char *const palette[][TOKEN_COUNT] = {
        {"#6435a3", "#99421a", "#116440", "#526881"},
        {"#d4b1ff", "#ffb982", "#89e4b0", "#afc3d7"}
    };
    PangoColor colors[TOKEN_COUNT];
    for (int i = 0; i < TOKEN_COUNT; ++i) pango_color_parse(&colors[i], palette[dark ? 1 : 0][i]);
    PangoAttrList *attrs = pango_attr_list_new();
    guint spans = 0;
    const char *p = text;
    while (*p) {
        const char *start = p;
        CodeToken token;
        if ((language == CODE_PY && *p == '#') || (language != CODE_PY && *p == '/' && p[1] == '/')) {
            while (*p && *p != '\n') ++p;
            token = TOKEN_COMMENT;
        } else if (language != CODE_PY && *p == '/' && p[1] == '*') {
            p += 2;
            while (*p && !(*p == '*' && p[1] == '/')) ++p;
            if (*p) p += 2;
            token = TOKEN_COMMENT;
        } else if (*p == '"' || *p == '\'' || (language == CODE_JS && *p == '\x60')) {
            const char quote = *p++;
            while (*p && *p != quote) {
                if (*p == '\\' && p[1]) ++p;
                ++p;
            }
            if (*p) ++p;
            token = TOKEN_STRING;
        } else if (g_ascii_isdigit(*p)) {
            p = number_end(p);
            token = TOKEN_NUMBER;
        } else if (g_ascii_isalpha(*p) || *p == '_') {
            while (g_ascii_isalnum(*p) || *p == '_') ++p;
            if (!code_keyword(start, (gsize)(p - start), language)) continue;
            token = TOKEN_KEYWORD;
        } else {
            ++p;
            continue;
        }
        /* A dense synthetic input should not create thousands of layout runs. */
        if (++spans > 4096) {
            pango_attr_list_unref(attrs);
            return NULL;
        }
        PangoColor c = colors[token];
        PangoAttribute *attr = pango_attr_foreground_new(c.red, c.green, c.blue);
        attr->start_index = (guint)(start - text);
        attr->end_index = (guint)(p - text);
        pango_attr_list_insert(attrs, attr);
    }
    return attrs;
}

static void code_theme(GtkWidget *root, GParamSpec *spec, GtkLabel *body)
{
    (void)spec;
    gboolean dark = gtk_widget_has_css_class(root, "dark");
    int theme = dark ? 2 : 1;
    if (GPOINTER_TO_INT(g_object_get_data(G_OBJECT(body), "code-theme")) == theme) return;
    g_object_set_data(G_OBJECT(body), "code-theme", GINT_TO_POINTER(theme));
    CodeLanguage language = (CodeLanguage)GPOINTER_TO_INT(g_object_get_data(G_OBJECT(body), "code-language"));
    PangoAttrList *attrs = code_attributes(gtk_label_get_text(body), language, dark);
    /* Soft-wrapped identifiers must never gain visible punctuation. */
    if (!attrs) attrs = pango_attr_list_new();
    pango_attr_list_insert_before(attrs, pango_attr_insert_hyphens_new(FALSE));
    gtk_label_set_attributes(body, attrs);
    pango_attr_list_unref(attrs);
}

#endif
