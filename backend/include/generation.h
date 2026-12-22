#ifndef NYA_GENERATION_H
#define NYA_GENERATION_H

#include <stddef.h>
#include <stdint.h>

/* Forward declaration keeps model ownership out of the public request types. */
struct nya_model;

/* Replace a contiguous span of tokenized prompt positions with projected
   embeddings. Values are already in language-model space (no sqrt(D) rescale).
   Each vision span is one image/frame; local attention is bidirectional inside
   that span. Audio spans retain causal attention. The caller owns all storage. */
typedef struct nya_generation_soft_tokens {
    size_t position;
    size_t count;
    size_t embedding_length;
    const float *embeddings;
    size_t embedding_count;
    int vision;
} nya_generation_soft_tokens;

/* Optional synchronous output controls, borrowed through generation. Return
   nonzero from either callback to abort and release all request state.
   text receives only committed, complete UTF-8, valid until it returns. */
#define NYA_GENERATION_MAX_STOPS 4
#define NYA_GENERATION_MAX_STOP_BYTES 128
typedef struct nya_generation_stream {
    void *user;
    int (*cancelled)(void *user);
    int (*text)(void *user, const char *bytes, size_t length);
    const char *stop[NYA_GENERATION_MAX_STOPS];
} nya_generation_stream;

/* Always zero-initialize the entire request before setting individual fields,
   e.g. nya_generation_request request = {0}. Unset optional pointers must be
   NULL. All borrowed objects remain valid until synchronous generation ends. */
typedef struct nya_generation_request {
    /* The prompt is borrowed UTF-8 text and must remain valid for the call. */
    const char *prompt;

    /* This many new tokens may be sampled after the complete prompt. */
    size_t max_tokens;

    /* Zero selects greedy decoding; positive values scale model logits. */
    float temperature;

    /* Nucleus sampling retains this probability mass after the top-k filter. */
    float top_p;

    /* Zero disables the top-k filter; positive values keep at most this many. */
    size_t top_k;

    /* The caller supplies the exact seed so responses can be reproduced. */
    uint64_t seed;

    /* Generated UTF-8 bytes may not exceed this caller-selected boundary. */
    size_t max_output_bytes;
    /* Optional separately loaded draft. Its tokenizer must have exactly the
       same token IDs and normalization rules as the target. Both model objects
       and their mappings must stay alive for this synchronous call. */
    struct nya_model *draft_model;
    /* Maximum proposals per round, 1..32; zero chooses four when a draft exists. */
    size_t speculative_tokens;
    /* Spans must be sorted, non-overlapping, and fit the tokenized prompt.
       The prompt's placeholder IDs still occupy one position per soft token. */
    const nya_generation_soft_tokens *soft_tokens;
    size_t soft_token_spans;
    const nya_generation_stream *stream;
    /* Ordinary decoding subtracts presence + frequency * count from each
       previously generated token's logit, before temperature and filtering.
       Both controls default to zero and range from -2 to 2. */
    float presence_penalty, frequency_penalty;
    /* Borrowed through generation. NULL uses NYA_KV_TYPE or f32. A supplied
       value overrides the environment for both target and draft. */
    const char *kv_type;
    /* Set gpu_ffn_layers_set to 1 to select a CPU target's CUDA FFN suffix.
       A present zero explicitly disables an environment-configured split. */
    uint32_t gpu_ffn_layers;
    int gpu_ffn_layers_set;
    /* Optional Taffy execution controls. Zero keeps the module defaults. */
    uint32_t taffy_threads, taffy_batch;
} nya_generation_request;

/* Exact native KV names: f32, f16, q8_0, q4_0, turboquant3, turboquant4.
   Provider, model shape and paging restrictions are checked at allocation. */
int nya_generation_kv_type_valid(const char *kv_type);

/* These stable reasons explain why generation stopped. */
typedef enum nya_generation_stop_reason {
    NYA_GENERATION_STOP_LENGTH = 0,
    NYA_GENERATION_STOP_EOS = 1,
    NYA_GENERATION_STOP_CONTEXT = 2,
    NYA_GENERATION_STOP_SEQUENCE = 3
} nya_generation_stop_reason;

/* Diagnostic request timing and target buffer sizes. These are allocations,
   not measurements of resident RAM, driver overhead or a process-wide peak.
   All implementation names refer to static strings. */
typedef struct nya_generation_metrics {
    const char *engine, *compute, *execution, *kv_type;
    size_t page_size, decode_tokens, verification_batches;
    uint64_t paged_attention_calls;
    uint64_t host_kv_bytes, device_kv_bytes, device_weights_bytes, device_scratch_bytes;
    double prompt_ms, ttft_ms, decode_ms;
    double verification_ms, rollback_ms, draft_ms;
    uint32_t gpu_ffn_layers;
    uint64_t gpu_ffn_calls;
    /* Set when the requested engine delegated execution to another provider. */
    const char *requested_engine, *fallback_reason;
    const char *draft_mode;
    uint64_t draft_kv_bytes, draft_device_kv_bytes, draft_device_weights_bytes;
    uint32_t taffy_threads, taffy_batch;
} nya_generation_metrics;

/* The generation provider owns the returned text until it is explicitly freed. */
typedef struct nya_generation_response {
    char *text;
    size_t text_length;
    size_t prompt_tokens;
    size_t generated_tokens;
    uint64_t seed;
    nya_generation_stop_reason stop_reason;
    size_t draft_tokens;
    size_t accepted_draft_tokens;
    size_t target_steps;
    nya_generation_metrics metrics;
} nya_generation_response;

/* Attach a generation provider when the model is a supported local LLM. */
int nya_generation_attach(struct nya_model *model, char *error, size_t error_capacity);

/* Release one model's tokenizer, tensor bindings, and memory mapping. */
void nya_generation_detach(struct nya_model *model);

/* Generate synchronously using CPU kernels and any selected accelerator. */
int nya_generation_run(
    struct nya_model *model,
    const nya_generation_request *request,
    nya_generation_response *response,
    char *error,
    size_t error_capacity
);

/* Release text allocated by the generation provider. */
void nya_generation_response_free(nya_generation_response *response);

/* Count with the exact native generation tokenizer (including model BOS/EOS
 * policy), without inference. Outputs are unchanged on error. */
int nya_generation_prompt_info(const struct nya_model *model,const char *prompt,
    size_t *token_count,size_t *context_length,char *error,size_t error_capacity);

/* Convert a stop reason into its stable JSON name. */
const char *nya_generation_stop_reason_name(nya_generation_stop_reason reason);

#endif
