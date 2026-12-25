#ifndef FYODOR_WORKSPACE_H
#define FYODOR_WORKSPACE_H

#define FYODOR_DEFAULT_NAMESPACE "workspace"

/* Returns a caller-owned UTF-8 path, or NULL on failure. Creates the app
 * data directory only for the default, never for FYODOR_STORE_PATH. */
char *fyodor_workspace_path(void);

#endif
