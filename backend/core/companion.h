#ifndef NYA_COMPANION_H
#define NYA_COMPANION_H

#include "fyodor_companion.h"
#include "generation.h"
#include "model.h"
#include <string.h>

#define NYA_TAFFY_ENGINE "taffy"
#ifdef _WIN32
#define NYA_TAFFY_MODULE "taffy/taffy.dll"
#elif defined(__APPLE__)
#define NYA_TAFFY_MODULE "taffy/libtaffy.dylib"
#else
#define NYA_TAFFY_MODULE "taffy/libtaffy.so"
#endif

/* Old settings, API clients and launchers may still send the original ID. */
static inline int nya_companion_engine(const char *name)
{
    return name && (!strcmp(name, NYA_TAFFY_ENGINE) || !strcmp(name, "llama-fyodor"));
}

/* The optional module is selected once by the process owner, never by HTTP.
   A missing or incompatible module leaves the native engine available. */
typedef struct nya_companion {
    void *library;
    const fy_companion_api *api;
    const char *error;
} nya_companion;

void nya_companion_open(nya_companion *companion);
void nya_companion_close(nya_companion *companion);
int nya_companion_generate(const nya_companion *companion, const nya_model *model,
    const nya_generation_request *request, nya_generation_response *response, char *error, size_t capacity);

#endif
