#ifndef NYA_PLACEMENT_H
#define NYA_PLACEMENT_H

#include "llm_internal.h"

/* Only a temporary read-only mapping, model directory and tokenizer. */
int nya_llm_inspect(const char *path, uint64_t size, nya_llm_context **output,
    char *error, size_t error_capacity);
int nya_plan_json(const char *path, uint32_t capacity, const char *compute,
    char *out, size_t length, char *error, size_t error_capacity);
int nya_plan_admit(const nya_llm_context *model, size_t capacity,
    char *error, size_t error_capacity);
int nya_plan_admit_companion(const nya_llm_context *model, size_t capacity,
    char *error, size_t error_capacity);
int nya_plan_ffn_layers(const nya_llm_context *model, uint32_t *layers, uint64_t *bytes);

#endif
