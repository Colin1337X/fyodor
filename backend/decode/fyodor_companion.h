#ifndef FYODOR_COMPANION_H
#define FYODOR_COMPANION_H

#include <stdint.h>

#define FY_COMPANION_ABI 1u
#define FY_COMPANION_GREEDY_CPU_F16 1u
#define FY_COMPANION_SPLIT_F16 2u
enum {
    FY_COMPANION_OK = 0, FY_COMPANION_INVALID = -1, FY_COMPANION_MODEL = -2,
    FY_COMPANION_CONTEXT = -3, FY_COMPANION_DECODE = -4, FY_COMPANION_ABORT = -5,
    FY_COMPANION_NO_DISPATCH = -6
};

/* Serialized, synchronous one-sequence decode. The host owns all arguments
   through return. sample may mask the borrowed last-row F32 logits in place,
   writes the next token, and returns 0 to continue, 1 to stop, <0 to abort.
   The companion owns its mapping, context and workspaces only for this run. */
typedef struct fy_companion_request {
    uint32_t struct_size, abi;
    const char *path;
    const uint32_t *prompt;
    uint32_t prompt_count, max_tokens, vocabulary;
    void *user;
    int32_t (*cancelled)(void *user);
    int32_t (*sample)(void *user, float *logits, uint32_t vocabulary, uint32_t *token);
} fy_companion_request;

typedef struct fy_companion_result {
    uint32_t struct_size, abi;
    uint32_t page_size;
    uint64_t paged_heads, kv_bytes, prompt_us, decode_us;
} fy_companion_result;

/* Optional v1 extension. Pass &result.base and advertise sizeof(result) only
   after capability negotiation. The base total includes host and device KV.
   All measurements refer to GGML buffer sizes, excluding driver overhead. */
typedef struct fy_companion_split_result {
    fy_companion_result base;
    uint64_t device_kv_bytes, device_weights_bytes, device_scratch_bytes;
} fy_companion_split_result;

/* The module owns this table until unload. The caller pairs each successful
   start with one shutdown after all active calls have returned. */
typedef struct fy_companion_api {
    uint32_t struct_size, abi, decode_abi, capabilities;
    int32_t (*start)(void);
    void (*shutdown)(void);
    int32_t (*run)(const fy_companion_request *request, fy_companion_result *result);
} fy_companion_api;

typedef const fy_companion_api *(*fy_companion_query)(void);

#endif
