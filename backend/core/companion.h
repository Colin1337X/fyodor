#ifndef NYA_COMPANION_H
#define NYA_COMPANION_H

#include "fyodor_companion.h"
#include "generation.h"
#include "model.h"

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
