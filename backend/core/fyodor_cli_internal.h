#ifndef FYODOR_CLI_INTERNAL_H
#define FYODOR_CLI_INTERNAL_H

#include "fyodor_client.h"
#include "fyodor_store.h"

/* All entry points use caller-owned streams, including TUI captures. */
int fy_cli_help(int argc, char **argv, FILE *output, FILE *error);
int fy_cli_usage_error(FILE *error, const char *group, const char *name, const char *reason);
int fy_cli_status(fyodor_store_result result, FILE *error);
int fy_cli_revision(const char *text, uint64_t *value);
fyodor_resource_kind fy_cli_kind(const char *name);
void fy_cli_json_string(FILE *output, const char *text);
void fy_cli_summary(FILE *output, const char *uri, const fyodor_resource_summary *item);

/* argv starts at the resource verb or 'overview'. A NULL path indicates
 * that only the store-independent operations are available. */
int fy_cli_workspace(const char *path, const char *name_space, int argc, char **argv,
                     FILE *output, FILE *error);

#endif
