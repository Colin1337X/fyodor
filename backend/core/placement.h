#ifndef NYA_PLACEMENT_H
#define NYA_PLACEMENT_H

#include "llm_internal.h"
#include "generation.h"

/* Only a temporary read-only mapping, model directory and tokenizer. */
int nya_llm_inspect(const char *path, uint64_t size, nya_llm_context **output,
    char *error, size_t error_capacity);
/* Planning accepts NULL request and diagnostic buffers. A supplied request
   must be zero-initialized before setting options. JSON output requires a
   writable nonempty buffer. Admission and FFN sizing require a bound model. */
int nya_plan_json(const char *path, uint32_t capacity, const char *compute,
    char *out, size_t length, char *error, size_t error_capacity);
int nya_plan_admit(const nya_llm_context *model, size_t capacity,
    char *error, size_t error_capacity);
int nya_plan_admit_companion(const nya_llm_context *model, size_t capacity,
    const nya_generation_request *request, char *error, size_t error_capacity);
/* Live device checks for split capability. Admission checks free VRAM again. */
int nya_plan_split_available(void);
int nya_plan_json_request(const char *path, uint32_t capacity, const char *compute,
    const nya_generation_request *r, const char *fallback_reason,
    char *out, size_t length, char *error, size_t error_capacity);
int nya_plan_admit_request(const nya_llm_context *model, size_t capacity,
    const nya_generation_request *r, char *error, size_t error_capacity);
int nya_plan_ffn_layers(const nya_llm_context *model, const nya_generation_request *r, uint32_t *layers, uint64_t *bytes);

#endif
