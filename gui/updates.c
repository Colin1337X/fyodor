#include "gui.h"
#include "sqlite3.h"
#include <glib/gstdio.h>
#include <string.h>
#ifdef G_OS_WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

/* Checks read public release metadata. Downloads, including those explicitly
 * enabled for scheduled checks, pin the version, platform, size and digest. */
#define REPOSITORY "Colin1337X/fyodor"
#define RELEASE_API "https://api.github.com/repos/" REPOSITORY "/releases/latest"
#define ASSET_BASE "https://github.com/" REPOSITORY "/releases/download"
#define METADATA_LIMIT (2u * 1024u * 1024u)
#define PACKAGE_LIMIT (1024u * 1024u * 1024u)
#define INTERVAL (24 * 60 * 60)
#define PREFS "Updates"

typedef struct {
    char version[33], file[112], sha256[65];
    gint64 size;
} Release;

typedef enum { CHECK_RELEASE, DOWNLOAD_PACKAGE, OPEN_PACKAGE } Operation;

typedef struct {
    Operation operation;
    gboolean scheduled;
    Release release;
    const char *suffix, *error;
    char *folder, *path;
    GCancellable *cancel;
    gint done, received;
} Transfer;

typedef struct {
    Workspace *app;
    GtkWidget *automatic, *fetch, *manual, *download, *show, *open, *cancel;
    GtkWidget *status, *last, *details, *progress, *badge;
    const char *suffix;
    char *saved;
    Release release;
    guint timer, poll;
    Transfer *job;
    GThread *thread;
} Updates;

static gboolean parse_version(const char *text, guint32 parts[3])
{
    if (!text || strlen(text) > 32) return FALSE;
    for (int i = 0; i < 3; ++i) {
        if (!g_ascii_isdigit(*text) || (*text == '0' && g_ascii_isdigit(text[1]))) return FALSE;
        char *end = NULL;
        guint64 n = g_ascii_strtoull(text, &end, 10);
        if (n > G_MAXUINT32 || *end != (i == 2 ? '\0' : '.')) return FALSE;
        parts[i] = (guint32)n;
        if (i < 2) text = end + 1;
    }
    return TRUE;
}

static gboolean newer(const char *candidate, const char *current)
{
    guint32 a[3], b[3];
    if (!parse_version(candidate, a) || !parse_version(current, b)) return FALSE;
    for (int i = 0; i < 3; ++i) {
        if (a[i] != b[i]) return a[i] > b[i];
    }
    return FALSE;
}

static gboolean marked(const char *bin, const char *marker, int levels)
{
    char *dir = g_strdup(bin);
    gboolean found = FALSE;
    for (int i = 0; i < levels && !found; ++i) {
        char *path = g_build_filename(dir, marker, NULL);
        found = g_file_test(path, G_FILE_TEST_IS_REGULAR);
        char *parent = g_path_get_dirname(dir);
        g_free(path);
        g_free(dir);
        dir = parent;
    }
    g_free(dir);
    return found;
}

static const char *package_for(const char *os, const char *cpu, const char *bin)
{
    if (!bin || !cpu || (strcmp(cpu, "x64") && strcmp(cpu, "arm64"))) return NULL;
    gboolean arm = !strcmp(cpu, "arm64");
    if (!strcmp(os, "windows")) {
        if (arm) return NULL;
        return marked(bin, ".fyodor-install.manifest", 1) ?
            "windows-x64-installer.exe" : "windows-x64-portable.zip";
    }
    gboolean source = marked(bin, ".fyodor-source-install", 5);
    if (!strcmp(os, "linux")) {
        if (source) return "linux-source-installer.sh";
        if (!strcmp(bin, "/usr/lib/fyodor") || !strcmp(bin, "/usr/bin"))
            return arm ? "linux-arm64.deb" : "linux-x64.deb";
        return arm ? "linux-arm64.tar.gz" : "linux-x64.tar.gz";
    }
    if (!strcmp(os, "macos")) {
        if (source) return "macos-source-installer.zip";
        return arm ? "macos-arm64.dmg" : "macos-x64.dmg";
    }
    return NULL;
}

static const char *platform_package(const char *bin)
{
#if defined(_M_X64) || defined(__x86_64__)
    const char *cpu = "x64";
#elif defined(_M_ARM64) || defined(__aarch64__) || defined(__arm64__)
    const char *cpu = "arm64";
#else
    const char *cpu = NULL;
#endif
#if defined(G_OS_WIN32)
    const char *os = "windows";
#elif defined(__APPLE__)
    const char *os = "macos";
#elif defined(__linux__)
    const char *os = "linux";
#else
    const char *os = "";
#endif
    return package_for(os, cpu, bin);
}

static gboolean valid_hash(const char *hash)
{
    if (!hash || strlen(hash) != 64) return FALSE;
    for (int i = 0; i < 64; ++i) if (!g_ascii_isxdigit(hash[i])) return FALSE;
    return TRUE;
}

static const char *string_field(sqlite3_stmt *stmt, int i)
{
    if (sqlite3_column_type(stmt, i) != SQLITE_TEXT) return NULL;
    const char *s = (const char *)sqlite3_column_text(stmt, i);
    return s && strlen(s) == (size_t)sqlite3_column_bytes(stmt, i) ? s : NULL;
}

/* Parse only data fields. In particular, URLs and paths supplied by the
 * release (or workspace preferences) never become download destinations. */
static const char *parse_release(const char *json, const char *current, const char *suffix, Release *result)
{
    static const char header[] =
        "SELECT json_extract(?1,'$.tag_name') WHERE json_valid(?1) "
        "AND json_type(?1,'$.draft')='false' AND json_type(?1,'$.prerelease')='false' "
        "AND json_type(?1,'$.assets')='array' AND json_array_length(?1,'$.assets')<=512 "
        "AND NOT EXISTS(SELECT 1 FROM json_each(?1) GROUP BY key HAVING count(*)>1)";
    static const char assets[] =
        "SELECT json_extract(value,'$.state'),json_extract(value,'$.size'),json_extract(value,'$.digest'),"
        "json_type(value,'$.size'),(SELECT count(*)-count(DISTINCT key) FROM json_each(a.value)) "
        "FROM json_each(?1,'$.assets') a WHERE type='object' AND json_extract(value,'$.name')=?2";
    sqlite3 *db = NULL;
    sqlite3_stmt *stmt = NULL;
    Release release = {0};
    guint32 parts[3];
    const char *error = "GitHub did not return a valid stable release.";
    if (!suffix || !parse_version(current, parts) || !json || strlen(json) > METADATA_LIMIT ||
        !g_utf8_validate(json, -1, NULL) || sqlite3_open(":memory:", &db) != SQLITE_OK) goto done;
    if (sqlite3_prepare_v2(db, header, -1, &stmt, NULL) != SQLITE_OK ||
        sqlite3_bind_text(stmt, 1, json, -1, SQLITE_STATIC) != SQLITE_OK ||
        sqlite3_step(stmt) != SQLITE_ROW) goto done;
    const char *tag = string_field(stmt, 0);
    if (!tag || *tag != 'v' || !parse_version(tag + 1, parts)) goto done;
    if (!newer(tag + 1, current)) {
        error = NULL;
        goto done;
    }
    g_strlcpy(release.version, tag + 1, sizeof(release.version));
    g_snprintf(release.file, sizeof(release.file), "Fyodor-%s-%s", release.version, suffix);
    sqlite3_finalize(stmt);
    stmt = NULL;
    if (sqlite3_prepare_v2(db, assets, -1, &stmt, NULL) != SQLITE_OK ||
        sqlite3_bind_text(stmt, 1, json, -1, SQLITE_STATIC) != SQLITE_OK ||
        sqlite3_bind_text(stmt, 2, release.file, -1, SQLITE_STATIC) != SQLITE_OK) goto done;
    error = "A new release exists, but this installation has no matching package yet.";
    if (sqlite3_step(stmt) != SQLITE_ROW) goto done;
    error = "The release package has invalid metadata or lacks a SHA-256 digest.";
    const char *hash = string_field(stmt, 2);
    release.size = sqlite3_column_int64(stmt, 1);
    if (g_strcmp0(string_field(stmt, 0), "uploaded") || g_strcmp0(string_field(stmt, 3), "integer") ||
        release.size <= 0 || release.size > PACKAGE_LIMIT || sqlite3_column_int(stmt, 4) ||
        !hash || !g_str_has_prefix(hash, "sha256:") || !valid_hash(hash + 7)) goto done;
    for (int i = 0; i < 64; ++i) release.sha256[i] = g_ascii_tolower(hash[i+7]);
    if (sqlite3_step(stmt) != SQLITE_DONE) goto done;
    error = NULL;
done:
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    if (!error) *result = release;
    return error;
}

static gboolean same_release(const Release *a, const Release *b)
{
    return a->size > 0 && a->size == b->size && !strcmp(a->version, b->version) &&
        !strcmp(a->file, b->file) && !strcmp(a->sha256, b->sha256);
}

static char *system_curl(void)
{
#ifdef G_OS_WIN32
    wchar_t system[MAX_PATH];
    UINT length = GetSystemDirectoryW(system, G_N_ELEMENTS(system));
    if (!length || length >= G_N_ELEMENTS(system)) return NULL;
    char *dir = g_utf16_to_utf8((const gunichar2 *)system, (glong)length, NULL, NULL, NULL);
    char *path = dir ? g_build_filename(dir, "curl.exe", NULL) : NULL;
    g_free(dir);
    return path;
#else
    return g_strdup("/usr/bin/curl");
#endif
}

static void stop_download(GCancellable *cancel, GSubprocess *process)
{
    (void)cancel;
    g_subprocess_force_exit(process);
}

static const char *read_package(Transfer *job, GInputStream *input, GOutputStream *target)
{
    GChecksum *checksum = g_checksum_new(G_CHECKSUM_SHA256);
    unsigned char block[65536];
    gint64 total = 0;
    const char *error = "The package failed its size or SHA-256 check.";
    for (;;) {
        gssize n = g_input_stream_read(input, block, sizeof(block), job->cancel, NULL);
        if (n < 0) {
            error = "The package transfer was interrupted.";
            break;
        }
        if (!n) {
            if (total == job->release.size && !strcmp(g_checksum_get_string(checksum), job->release.sha256))
                error = NULL;
            break;
        }
        total += n;
        if (total > job->release.size) break;
        if (target && !g_output_stream_write_all(target, block, (gsize)n, NULL, job->cancel, NULL)) {
            error = "Could not save the update. Check free space in Downloads.";
            break;
        }
        g_checksum_update(checksum, block, n);
        g_atomic_int_set(&job->received, (gint)total);
    }
    g_checksum_free(checksum);
    return error;
}

static const char *fetch(Transfer *job, GString *metadata, GOutputStream *target)
{
    char *curl = system_curl();
    if (!curl) return "Cannot locate system curl.";
    char size[32];
    g_snprintf(size, sizeof(size), "%" G_GINT64_FORMAT, metadata ? (gint64)METADATA_LIMIT : job->release.size);
    char *url = metadata ? g_strdup(RELEASE_API) :
        g_strdup_printf(ASSET_BASE "/v%s/%s", job->release.version, job->release.file);
    GSubprocess *process = g_subprocess_new(G_SUBPROCESS_FLAGS_STDOUT_PIPE | G_SUBPROCESS_FLAGS_STDERR_SILENCE,
        NULL, curl, "--disable", "--globoff", "--silent", "--fail", "--proto", "=https",
        "--proto-redir", "=https", "--location", "--max-redirs", metadata ? "0" : "5",
        "--connect-timeout", "12", "--max-time", metadata ? "30" : "600",
        "--max-filesize", size, "--user-agent", "Fyodor-Desktop", "--url", url, NULL);
    g_free(curl);
    g_free(url);
    if (!process) return "Install system curl to check for updates.";
    gulong signal = g_cancellable_connect(job->cancel, G_CALLBACK(stop_download), process, NULL);
    GInputStream *stream = g_subprocess_get_stdout_pipe(process);
    const char *error = NULL;
    if (metadata) {
        char block[8192];
        for (;;) {
            gssize n = g_input_stream_read(stream, block, sizeof(block), job->cancel, NULL);
            if (!n) break;
            if (n < 0 || metadata->len + (gsize)n > METADATA_LIMIT || memchr(block, 0, (gsize)n)) {
                error = "Could not read the release metadata.";
                break;
            }
            g_string_append_len(metadata, block, n);
        }
    } else error = read_package(job, stream, target);
    if (error) g_subprocess_force_exit(process);
    if (!g_subprocess_wait_check(process, NULL, NULL) && !error)
        error = "Could not reach GitHub Releases. Check your connection and try again.";
    g_cancellable_disconnect(job->cancel, signal);
    g_object_unref(process);
    return error;
}

static const char *verify_saved(Transfer *job)
{
    GFile *file = g_file_new_for_path(job->path);
    GFileInfo *info = g_file_query_info(file, "standard::type,standard::size,standard::is-symlink",
        G_FILE_QUERY_INFO_NOFOLLOW_SYMLINKS, job->cancel, NULL);
    const char *error = "A different file already exists in Downloads. No files were replaced.";
    if (info && g_file_info_get_file_type(info) == G_FILE_TYPE_REGULAR &&
        !g_file_info_get_is_symlink(info) && g_file_info_get_size(info) == job->release.size) {
        GFileInputStream *input = g_file_read(file, job->cancel, NULL);
        if (input) {
            error = read_package(job, G_INPUT_STREAM(input), NULL);
            g_object_unref(input);
        }
    }
    g_clear_object(&info);
    g_object_unref(file);
    return error;
}

/* Publish the completed file in one no-replace operation. A conflicting path
 * (including a symlink) can never be replaced, even by simultaneous checks. */
static gboolean publish_file(const char *partial, const char *path)
{
#ifdef G_OS_WIN32
    gunichar2 *source = g_utf8_to_utf16(partial, -1, NULL, NULL, NULL);
    gunichar2 *target = g_utf8_to_utf16(path, -1, NULL, NULL, NULL);
    gboolean ok = source && target && CreateHardLinkW((LPCWSTR)target, (LPCWSTR)source, NULL);
    g_free(source);
    g_free(target);
    return ok;
#else
    return link(partial, path) == 0;
#endif
}

typedef const char *(*PackageWriter)(Transfer *, GOutputStream *);

static const char *download(Transfer *job, GOutputStream *target)
{
    return fetch(job, NULL, target);
}

static const char *save_package(Transfer *job, PackageWriter write_package)
{
    if (g_mkdir_with_parents(job->folder, 0700) != 0) return "Could not create the Downloads folder.";
    if (g_file_test(job->path, G_FILE_TEST_EXISTS | G_FILE_TEST_IS_SYMLINK)) return verify_saved(job);
    char *id = g_uuid_string_random();
    char *name = g_strdup_printf(".fyodor-%s.part", id);
    char *path = g_build_filename(job->folder, name, NULL);
    GFile *file = g_file_new_for_path(path);
    GFileOutputStream *output = g_file_create(file, G_FILE_CREATE_PRIVATE, job->cancel, NULL);
    const char *error = "Could not create a private file in Downloads.";
    if (output) {
        error = write_package(job, G_OUTPUT_STREAM(output));
        if (!g_output_stream_close(G_OUTPUT_STREAM(output), NULL, NULL) && !error)
            error = "Could not finish saving the download.";
        g_object_unref(output);
        if (!error && !g_cancellable_is_cancelled(job->cancel) && !publish_file(path, job->path))
            error = "Cannot save the verified file without replacing another file. Check Downloads.";
        g_file_delete(file, NULL, NULL);
    }
    g_object_unref(file);
    g_free(id);
    g_free(name);
    g_free(path);
    return error;
}

static gpointer transfer_worker(gpointer data)
{
    Transfer *job = data;
    if (job->operation == OPEN_PACKAGE) job->error = verify_saved(job);
    else {
        GString *metadata = g_string_new(NULL);
        Release latest = {0};
        job->error = fetch(job, metadata, NULL);
        if (!job->error) job->error = parse_release(metadata->str, FYODOR_VERSION, job->suffix, &latest);
        g_string_free(metadata, TRUE);
        if (!job->error && job->operation == CHECK_RELEASE) job->release = latest;
        else if (!job->error && !same_release(&latest, &job->release))
            job->error = "The release changed. Check for updates and review the new package.";
        else if (!job->error && !g_cancellable_is_cancelled(job->cancel))
            job->error = save_package(job, download);
    }
    g_atomic_int_set(&job->done, TRUE);
    return NULL;
}

static gint64 now_seconds(void)
{
    return g_get_real_time() / G_USEC_PER_SEC;
}

static gboolean due(gint64 last, gint64 now)
{
    return last <= 0 || last > now || now - last >= INTERVAL;
}

static gboolean can_open(const char *file)
{
    return g_str_has_suffix(file, ".deb") || g_str_has_suffix(file, ".dmg");
}

static const char *instructions(const char *file)
{
    if (g_str_has_suffix(file, ".exe"))
        return "Close Fyodor and its tools. Run Setup and choose Update or repair.";
    if (g_str_has_suffix(file, ".sh"))
        return "Close Fyodor. Rerun the source installer with the same prefix and options.";
    if (g_str_has_suffix(file, "source-installer.zip"))
        return "Close Fyodor. Extract the ZIP and run Install Fyodor.command with your original options.";
    if (g_str_has_suffix(file, ".deb"))
        return "Close Fyodor before approving installation in the system package manager.";
    if (g_str_has_suffix(file, ".dmg"))
        return "Open the disk image, quit Fyodor and replace the application in Applications.";
    return "Extract to a new folder. Keep the existing copy until you have tested the update.";
}

static void status(Updates *u, const char *text)
{
    gtk_label_set_text(GTK_LABEL(u->status), text);
}

static void refresh_panel(Updates *u)
{
    gboolean idle = !u->job;
    gboolean available = u->release.size > 0;
    gtk_widget_set_sensitive(u->manual, idle);
    gtk_widget_set_visible(u->download, idle && available && !u->saved);
    gtk_widget_set_visible(u->show, idle && u->saved);
    gtk_widget_set_visible(u->open, idle && u->saved && can_open(u->release.file));
    gtk_widget_set_visible(u->progress, !idle);
    gtk_widget_set_visible(u->cancel, !idle);
    gtk_button_set_label(GTK_BUTTON(u->badge), u->saved ? "Update ready" : "Update available");
    gtk_widget_set_visible(u->badge, available);
    gtk_widget_set_visible(u->details, available);
    if (available) {
        char *size = g_format_size_full((guint64)u->release.size, G_FORMAT_SIZE_IEC_UNITS);
        char *text = u->saved ? g_strdup_printf("%s\n%s", u->saved, instructions(u->release.file)) :
            g_strdup_printf("%s  ·  %s\nDownload to your Downloads folder and verify against GitHub’s SHA-256 digest.",
                u->release.file, size);
        gtk_label_set_text(GTK_LABEL(u->details), text);
        gtk_widget_set_tooltip_text(u->details, u->release.sha256);
        gtk_button_set_label(GTK_BUTTON(u->open), g_str_has_suffix(u->release.file, ".dmg") ?
            "Open disk image" : "Open in package manager");
        g_free(size);
        g_free(text);
    }
    gint64 last = g_key_file_get_int64(u->app->prefs, PREFS, "LastCheck", NULL);
    GDateTime *time = last > 0 && last <= now_seconds() ? g_date_time_new_from_unix_local(last) : NULL;
    gtk_widget_set_visible(u->last, time != NULL);
    if (time) {
        char *date = g_date_time_format(time, "Last checked  ·  %Y-%m-%d  %H:%M");
        gtk_label_set_text(GTK_LABEL(u->last), date);
        g_free(date);
        g_date_time_unref(time);
    }
}

static void remember_result(Updates *u)
{
    GKeyFile *prefs = u->app->prefs;
    g_key_file_set_int64(prefs, PREFS, "LastCheck", now_seconds());
    g_key_file_set_string(prefs, PREFS, "Version", u->release.version);
    g_key_file_set_string(prefs, PREFS, "Package", u->release.file);
    g_key_file_set_string(prefs, PREFS, "SHA256", u->release.sha256);
    g_key_file_set_int64(prefs, PREFS, "Bytes", u->release.size);
}

/* Cached information is only a reminder. A download must fetch fresh GitHub
 * metadata and match all four fields before it can create any files. */
static void restore_result(Updates *u)
{
    GKeyFile *prefs = u->app->prefs;
    char *version = g_key_file_get_string(prefs, PREFS, "Version", NULL);
    char *file = g_key_file_get_string(prefs, PREFS, "Package", NULL);
    char *hash = g_key_file_get_string(prefs, PREFS, "SHA256", NULL);
    gint64 size = g_key_file_get_int64(prefs, PREFS, "Bytes", NULL);
    if (u->suffix && newer(version, FYODOR_VERSION) && valid_hash(hash) && size > 0 && size <= PACKAGE_LIMIT) {
        char *expected = g_strdup_printf("Fyodor-%s-%s", version, u->suffix);
        if (!g_strcmp0(file, expected)) {
            g_strlcpy(u->release.version, version, sizeof(u->release.version));
            g_strlcpy(u->release.file, expected, sizeof(u->release.file));
            g_strlcpy(u->release.sha256, hash, sizeof(u->release.sha256));
            u->release.size = size;
            status(u, "A newer version was available at the last check.");
        }
        g_free(expected);
    }
    g_free(version);
    g_free(file);
    g_free(hash);
}

static void handoff(Updates *u, gboolean folder)
{
    if (u->app->testing || !u->saved) return;
    if (!folder && (!can_open(u->release.file) || u->app->run || u->app->loading || training_busy(u->app))) {
        status(u, "Finish model and training work before opening the package.");
        return;
    }
    char *path = folder ? g_path_get_dirname(u->saved) : g_strdup(u->saved);
    char *uri = g_filename_to_uri(path, NULL, NULL);
    if (!uri || !g_app_info_launch_default_for_uri(uri, NULL, NULL))
        status(u, "No application opened this location. Use the saved path below.");
    g_free(uri);
    g_free(path);
}

static void free_transfer(Transfer *job)
{
    g_free(job->folder);
    g_free(job->path);
    g_object_unref(job->cancel);
    g_free(job);
}

static void begin_transfer(Updates *u, Operation operation, gboolean scheduled);

static gboolean automatic_download(Updates *u, const Transfer *job)
{
    return job->scheduled && job->operation == CHECK_RELEASE && u->release.size > 0 && !u->saved &&
           gtk_check_button_get_active(GTK_CHECK_BUTTON(u->automatic)) &&
           gtk_check_button_get_active(GTK_CHECK_BUTTON(u->fetch));
}

static gboolean poll_transfer(gpointer data)
{
    Updates *u = data;
    Transfer *job = u->job;
    if (!g_atomic_int_get(&job->done)) {
        gint bytes = g_atomic_int_get(&job->received);
        if (bytes > 0 && job->operation != CHECK_RELEASE)
            gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(u->progress), (double)bytes / (double)job->release.size);
        else gtk_progress_bar_pulse(GTK_PROGRESS_BAR(u->progress));
        return G_SOURCE_CONTINUE;
    }
    g_thread_join(u->thread);
    u->thread = NULL;
    u->poll = 0;
    u->job = NULL;
    gboolean download = FALSE;
    if (g_cancellable_is_cancelled(job->cancel)) status(u, "Update request cancelled.");
    else if (job->error) {
        status(u, job->error);
        if (job->operation == OPEN_PACKAGE) g_clear_pointer(&u->saved, g_free);
    } else if (job->operation == CHECK_RELEASE) {
        GStatBuf file;
        if (!same_release(&job->release, &u->release) ||
            (u->saved && (g_stat(u->saved, &file) != 0 || file.st_size != job->release.size)))
            g_clear_pointer(&u->saved, g_free);
        u->release = job->release;
        remember_result(u);
        download = automatic_download(u, job);
        if (u->saved) status(u, "This update has already been downloaded.");
        else if (u->release.size) {
            char *text = g_strdup_printf("Fyodor %s is available.", u->release.version);
            status(u, text);
            g_free(text);
        } else status(u, "You’re up to date.");
    } else if (job->operation == DOWNLOAD_PACKAGE) {
        g_free(u->saved);
        u->saved = g_steal_pointer(&job->path);
        status(u, "The package size and SHA-256 digest match GitHub Releases.");
    } else {
        status(u, "Verified the saved package again.");
        handoff(u, FALSE);
    }
    free_transfer(job);
    refresh_panel(u);
    if (download) begin_transfer(u, DOWNLOAD_PACKAGE, TRUE);
    return G_SOURCE_REMOVE;
}

static void begin_transfer(Updates *u, Operation operation, gboolean scheduled)
{
    if (u->app->testing || !u->suffix || u->job) return;
    if (operation != CHECK_RELEASE && !u->release.size) return;
    if (operation == OPEN_PACKAGE && (!u->saved || !can_open(u->release.file))) return;
    Transfer *job = g_new0(Transfer, 1);
    job->operation = operation;
    job->scheduled = scheduled;
    job->cancel = g_cancellable_new();
    job->suffix = u->suffix;
    job->release = u->release;
    if (operation == DOWNLOAD_PACKAGE) {
        const char *downloads = g_get_user_special_dir(G_USER_DIRECTORY_DOWNLOAD);
        job->folder = downloads ? g_strdup(downloads) : g_build_filename(g_get_home_dir(), "Downloads", NULL);
        if (!job->folder || !g_path_is_absolute(job->folder)) {
            status(u, "Could not locate your Downloads folder.");
            free_transfer(job);
            return;
        }
        job->path = g_build_filename(job->folder, job->release.file, NULL);
        status(u, "Rechecking the release and verifying the download…");
    } else if (operation == OPEN_PACKAGE) {
        job->path = g_strdup(u->saved);
        status(u, "Rechecking the saved file…");
    } else {
        g_key_file_set_int64(u->app->prefs, PREFS, "LastAttempt", now_seconds());
        status(u, "Checking GitHub Releases…");
    }
    u->job = job;
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(u->progress), 0);
    refresh_panel(u);
    u->thread = g_thread_new("fyodor-updates", transfer_worker, job);
    u->poll = g_timeout_add(120, poll_transfer, u);
}

static void start_transfer(Updates *u, Operation operation)
{
    begin_transfer(u, operation, FALSE);
}

static void action(GtkWidget *source, Workspace *app)
{
    Updates *u = app->updates_state;
    if (!u || app->testing) return;
    if (source == u->badge) {
        go_to(app, PAGE_SETTINGS);
        gtk_widget_grab_focus(u->job ? u->cancel : u->saved ? u->show : u->download);
    } else if (source == u->cancel) {
        if (u->job) g_cancellable_cancel(u->job->cancel);
    } else if (source == u->show) handoff(u, TRUE);
    else if (source == u->open) start_transfer(u, OPEN_PACKAGE);
    else if (source == u->download) start_transfer(u, DOWNLOAD_PACKAGE);
    else if (source == u->manual) start_transfer(u, CHECK_RELEASE);
}

static gboolean scheduled_check(gpointer data)
{
    Updates *u = data;
    u->timer = 0;
    if (!gtk_check_button_get_active(GTK_CHECK_BUTTON(u->automatic)) || u->app->testing) return G_SOURCE_REMOVE;
    gint64 last = g_key_file_get_int64(u->app->prefs, PREFS, "LastAttempt", NULL);
    if (due(last, now_seconds())) begin_transfer(u, CHECK_RELEASE, TRUE);
    /* Re-evaluate after sleep or a changed wall clock, without polling GitHub. */
    u->timer = g_timeout_add_seconds(15 * 60, scheduled_check, u);
    return G_SOURCE_REMOVE;
}

static void download_preference(GtkCheckButton *source, Updates *u)
{
    gboolean enabled = gtk_check_button_get_active(source);
    g_key_file_set_boolean(u->app->prefs, PREFS, "Download", enabled);
    if (!enabled && u->job && u->job->scheduled && u->job->operation == DOWNLOAD_PACKAGE)
        g_cancellable_cancel(u->job->cancel);
}

static void schedule(GtkCheckButton *source, Updates *u)
{
    if (u->timer) g_source_remove(u->timer);
    u->timer = 0;
    if (u->app->testing || !u->suffix) return;
    gboolean enabled = gtk_check_button_get_active(source);
    g_key_file_set_boolean(u->app->prefs, PREFS, "Daily", enabled);
    gtk_widget_set_sensitive(u->fetch, enabled);
    if (!enabled) {
        gtk_check_button_set_active(GTK_CHECK_BUTTON(u->fetch), FALSE);
        if (u->job && u->job->scheduled) g_cancellable_cancel(u->job->cancel);
    }
    if (!u->job && !u->release.size)
        status(u, enabled ? "Daily checks are on." : "Automatic checks are off.");
    if (enabled) u->timer = g_timeout_add_seconds(10, scheduled_check, u);
}

static GtkWidget *wrapped(const char *text, const char *style)
{
    GtkWidget *widget = label(text, style);
    gtk_label_set_wrap(GTK_LABEL(widget), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(widget), PANGO_WRAP_WORD_CHAR);
    gtk_widget_set_hexpand(widget, TRUE);
    return widget;
}

GtkWidget *build_updates(Workspace *app)
{
    Updates *u = g_new0(Updates, 1);
    app->updates_state = u;
    u->app = app;
    u->suffix = platform_package(app->bin);
    GtkWidget *card = box(GTK_ORIENTATION_VERTICAL, 10, "card");
    append(card, wrapped("UPDATES  ·  FYODOR " FYODOR_VERSION, "eyebrow"));
    u->automatic = gtk_check_button_new_with_label("Check daily while Fyodor is open");
    append(card, u->automatic);
    u->fetch = gtk_check_button_new_with_label("Download and verify on daily checks");
    append(card, u->fetch);
    append(card, wrapped("Checks GitHub Releases for stable versions. Packages go to Downloads. You decide when to install.", "muted"));
    append(card, u->status = wrapped("Automatic checks are off.", "name"));
    append(card, u->last = wrapped("", "muted"));
    append(card, u->details = wrapped("", "muted"));
    gtk_label_set_selectable(GTK_LABEL(u->details), TRUE);
    append(card, u->progress = gtk_progress_bar_new());
    append(card, u->cancel = button("Cancel", NULL, G_CALLBACK(action), app));
    append(card, u->manual = button("Check for updates", NULL, G_CALLBACK(action), app));
    append(card, u->download = button("Download and verify", "primary", G_CALLBACK(action), app));
    append(card, u->show = button("Show in Downloads", NULL, G_CALLBACK(action), app));
    append(card, u->open = button("Open package", NULL, G_CALLBACK(action), app));
    append(card, gtk_link_button_new_with_label("https://github.com/" REPOSITORY "/releases/latest",
        "Review release on GitHub"));
    u->badge = button("Update available", "primary", G_CALLBACK(action), app);
    gtk_widget_set_tooltip_text(u->badge, "Review the new release in Settings");
    if (!u->suffix || app->testing) {
        gtk_widget_set_visible(u->manual, FALSE);
        gtk_widget_set_visible(u->automatic, FALSE);
        gtk_widget_set_visible(u->fetch, FALSE);
        if (app->testing) gtk_widget_set_sensitive(card, FALSE);
        status(u, app->testing ? "Disabled during tests." : "No desktop package for this system.");
    } else {
        gboolean enabled = g_key_file_get_boolean(app->prefs, PREFS, "Daily", NULL);
        gtk_check_button_set_active(GTK_CHECK_BUTTON(u->automatic), enabled);
        gtk_check_button_set_active(GTK_CHECK_BUTTON(u->fetch),
            enabled && g_key_file_get_boolean(app->prefs, PREFS, "Download", NULL));
        if (enabled) status(u, "Daily checks are on.");
        restore_result(u);
        g_signal_connect(u->fetch, "toggled", G_CALLBACK(download_preference), u);
        g_signal_connect(u->automatic, "toggled", G_CALLBACK(schedule), u);
        schedule(GTK_CHECK_BUTTON(u->automatic), u);
    }
    refresh_panel(u);
    return card;
}

GtkWidget *updates_badge(Workspace *app)
{
    Updates *u = app->updates_state;
    return u->badge;
}

void updates_cleanup(Workspace *app)
{
    Updates *u = app->updates_state;
    if (!u) return;
    if (u->timer) g_source_remove(u->timer);
    if (u->poll) g_source_remove(u->poll);
    if (u->job) {
        g_cancellable_cancel(u->job->cancel);
        g_thread_join(u->thread);
        free_transfer(u->job);
    }
    g_free(u->saved);
    g_free(u);
    app->updates_state = NULL;
}

/* Offline smoke fixtures exercise the same bounded stream verifier and
 * publication code. They do not invoke curl or a package handler. */
static const char *fixture_bytes(Transfer *job, GOutputStream *target, const char *bytes)
{
    GInputStream *input = g_memory_input_stream_new_from_data(bytes, -1, NULL);
    const char *error = read_package(job, input, target);
    g_object_unref(input);
    return error;
}

static const char *fixture_package(Transfer *job, GOutputStream *target)
{
    return fixture_bytes(job, target, "abc");
}

gboolean updates_test(Workspace *app)
{
    Updates *u = app->updates_state;
    if (!app->testing || !u || u->job || u->timer || u->poll || gtk_widget_get_visible(u->badge)) return FALSE;
    start_transfer(u, CHECK_RELEASE);
    if (u->job || u->timer || u->poll) return FALSE;
    Transfer daily = {.operation = CHECK_RELEASE, .scheduled = TRUE};
    Transfer manual = {.operation = CHECK_RELEASE};
    u->release.size = 10;
    gtk_check_button_set_active(GTK_CHECK_BUTTON(u->automatic), TRUE);
    if (automatic_download(u, &daily)) return FALSE;
    gtk_check_button_set_active(GTK_CHECK_BUTTON(u->fetch), TRUE);
    if (!automatic_download(u, &daily) || automatic_download(u, &manual)) return FALSE;
    gtk_check_button_set_active(GTK_CHECK_BUTTON(u->automatic), FALSE);
    if (automatic_download(u, &daily)) return FALSE;
    gtk_check_button_set_active(GTK_CHECK_BUTTON(u->fetch), FALSE);
    u->release.size = 0;
    const char *suffix = "windows-x64-installer.exe";
    const char *digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    guint32 parsed[3];
    if (!parse_version(FYODOR_VERSION, parsed) || !newer("0.10.0", "0.9.9") || newer("1.0.0", "1.0.0") ||
        !due(0, 200000) || !due(300000, 200000) || due(199999, 200000) || !due(200000 - INTERVAL, 200000) ||
        !can_open("desktop.dmg") || !can_open("desktop.deb") || can_open("Setup.exe") || can_open("install.sh"))
        return FALSE;
    const char *invalid[] = {"1.0.0-beta", "01.0.0", "1.0", "../1.0.1", "1.0.1/../app", "4294967296.0.1", "1..3"};
    for (gsize i = 0; i < G_N_ELEMENTS(invalid); ++i)
        if (parse_version(invalid[i], parsed)) return FALSE;
    char *asset = g_strdup_printf("{\"name\":\"Fyodor-0.10.0-%s\",\"state\":\"uploaded\",\"size\":3,"
        "\"digest\":\"sha256:%s\"}", suffix, digest);
    const char *format = "{\"tag_name\":\"v0.10.0\",\"draft\":false,\"prerelease\":false,\"assets\":[%s%s]}";
    char *json = g_strdup_printf(format, asset, "");
    char *other = g_strdup_printf(",%s", asset);
    char *duplicate = g_strdup_printf(format, asset, other);
    Transfer job = {0};
    Release previous = {0};
    gboolean ok = !parse_release(json, "0.9.9", suffix, &job.release) && job.release.size == 3 &&
        !strcmp(job.release.sha256, digest) &&
        !parse_release(json, "0.10.1", suffix, &previous) && !previous.size &&
        !same_release(&job.release, &previous) && parse_release(json, "0.8.1", "macos-x64.dmg", &previous) &&
        parse_release(duplicate, "0.8.1", suffix, &previous);
    char *hash = strstr(json, digest);
    *hash = 'z';
    ok = ok && parse_release(json, "0.8.1", suffix, &previous);
    g_free(asset);
    g_free(json);
    g_free(other);
    g_free(duplicate);
    if (!ok) return FALSE;
    job.folder = g_dir_make_tmp("fyodor-update-test-XXXXXX", NULL);
    if (!job.folder) return FALSE;
    char *marker = g_build_filename(job.folder, ".fyodor-source-install", NULL);
    char *manifest = g_build_filename(job.folder, ".fyodor-install.manifest", NULL);
    ok = g_file_set_contents(marker, "", 0, NULL) && g_file_set_contents(manifest, "", 0, NULL) &&
        !g_strcmp0(package_for("windows", "x64", job.folder), suffix) &&
        !g_strcmp0(package_for("linux", "arm64", job.folder), "linux-source-installer.sh") &&
        !g_strcmp0(package_for("macos", "x64", job.folder), "macos-source-installer.zip") &&
        !package_for("windows", "arm64", job.folder) && !package_for("linux", "x86", job.folder);
    g_remove(marker);
    g_remove(manifest);
    g_free(marker);
    g_free(manifest);
    job.path = g_build_filename(job.folder, "test.fixture", NULL);
    job.cancel = g_cancellable_new();
    ok = ok && !g_strcmp0(package_for("windows", "x64", job.folder), "windows-x64-portable.zip") &&
        fixture_bytes(&job, NULL, "bad") && fixture_bytes(&job, NULL, "ab") && fixture_bytes(&job, NULL, "abcd") &&
        !save_package(&job, fixture_package) && !save_package(&job, fixture_package) &&
        g_file_set_contents(job.path, "xyz", 3, NULL) && save_package(&job, fixture_package);
    char *retained = NULL;
    ok = ok && g_file_get_contents(job.path, &retained, NULL, NULL) && !g_strcmp0(retained, "xyz");
    g_free(retained);
    g_remove(job.path);
    g_cancellable_cancel(job.cancel);
    ok = ok && save_package(&job, fixture_package) && !g_file_test(job.path, G_FILE_TEST_EXISTS);
    g_object_unref(job.cancel);
    g_free(job.path);
    ok = g_rmdir(job.folder) == 0 && ok;
    g_free(job.folder);
    return ok;
}
