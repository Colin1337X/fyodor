#ifndef FYODOR_COMPANION_H
#define FYODOR_COMPANION_H

#include <stdint.h>

#define FY_COMPANION_ABI 1u
#define FY_COMPANION_GREEDY_CPU_F16 1u
#define FY_COMPANION_SPLIT_F16 2u
#define FY_COMPANION_OPTIONS 4u
#define FY_COMPANION_MTP 8u
#define FY_COMPANION_TURBOQUANT 16u
#define FY_COMPANION_DRAFT 32u
#define FY_COMPANION_TURBOQUANT_CUDA 64u

#define FY_COMPANION_KV_F16  0u
#define FY_COMPANION_KV_F32  1u
#define FY_COMPANION_KV_Q8_0 2u
#define FY_COMPANION_KV_Q4_0 3u
#define FY_COMPANION_KV_TURBOQUANT3 4u
#define FY_COMPANION_KV_TURBOQUANT4 5u
#define FY_COMPANION_HOST_FFN UINT32_MAX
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

/* Optional v1 extension negotiated via FY_COMPANION_OPTIONS. Set
   base.struct_size = sizeof(fy_companion_options_request) and pass &base.
   Zero threads/batch select defaults, otherwise use 1..512 / 1..8192.
   Both caches use kv_type. Explicit placement supersedes FYODOR_SPLIT.
   split = 0 keeps attention on CPU, 1..256 offloads that many final blocks,
   FY_COMPANION_HOST_FFN offloads attention across all blocks.
   For CPU or HOST_FFN placement, gpu_ffn can independently offload the
   final N dense FFNs. Supply the model's actual block count in layers.
   With either split or gpu_ffn nonzero, require FY_COMPANION_SPLIT_F16
   and a split result. GPU FFN-only placement keeps KV on the host. */
typedef struct fy_companion_options_request {
    fy_companion_request base;
    uint32_t kv_type, threads, batch, gpu_ffn, split, layers;
} fy_companion_options_request;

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

/* Negotiate MTP (assistant=1) or DRAFT (assistant=0) independently.
   Pass &options.base and &target.base with the full enclosing sizes.
   The host validates token equivalence before dispatch. Both models and
   the draft path are borrowed for the synchronous call. Proposal counts
   cover verified and discarded drafts. Target timings include verification. */
typedef struct fy_companion_spec_request {
    fy_companion_options_request options;
    const char *draft_path;
    uint32_t assistant, speculative_tokens;
} fy_companion_spec_request;

typedef struct fy_companion_spec_result {
    fy_companion_split_result target;
    uint64_t draft_tokens, accepted_draft_tokens, target_steps, verification_batches;
    uint64_t draft_us, verification_us, rollback_us;
    uint64_t draft_kv_bytes, draft_device_kv_bytes, draft_device_weights_bytes;
} fy_companion_spec_result;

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
