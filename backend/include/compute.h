#ifndef NYA_COMPUTE_H
#define NYA_COMPUTE_H

#include <stddef.h>

/* The core only sees a C handle. Vulkan/CUDA types never cross this boundary.
 * A context owns cached immutable weight copies and must be used by one thread
 * at a time. Its lifetime must end before the model's mapped weights are freed. */
typedef struct nya_compute_context nya_compute_context;
typedef enum nya_backend_type { NYA_BACKEND_CPU, NYA_BACKEND_CUDA, NYA_BACKEND_VULKAN, NYA_BACKEND_ROCM, NYA_BACKEND_MLX } nya_backend_type;
enum { NYA_COMPUTE_MATVEC = 1U, NYA_COMPUTE_QUANTIZED = 2U, NYA_COMPUTE_RESIDENT = 4U,
       NYA_COMPUTE_MATMUL = 8U };
/* Additional operation bits returned by nya_compute_backend_features. */
enum { NYA_COMPUTE_ATTENTION = 16U, NYA_COMPUTE_FFN = 32U,
       NYA_COMPUTE_PREFILL = 64U, NYA_COMPUTE_VERIFY = 128U,
       NYA_COMPUTE_REWIND = 256U, NYA_COMPUTE_BORROW = 512U,
       NYA_COMPUTE_READ_KV = 1024U };
typedef enum nya_compute_open_status {
    NYA_COMPUTE_OPEN_READY,
    NYA_COMPUTE_OPEN_UNKNOWN_PROVIDER,
    NYA_COMPUTE_OPEN_NOT_COMPILED,
    NYA_COMPUTE_OPEN_NO_MEMORY,
    NYA_COMPUTE_OPEN_INIT_FAILED
} nya_compute_open_status;
typedef struct nya_compute_stats {
    size_t weights_bytes, kv_bytes, scratch_bytes, prefill_batch;
    size_t external_matmul_bytes; /* included in scratch_bytes, never additive */
    unsigned long long kernel_launches, uploads, downloads, synchronizations;
    unsigned long long external_matmul_calls; /* opaque library dispatches */
    unsigned long long graph_captures, graph_replays; /* resident decode graph work */
    unsigned external_matmul_kind; /* 0 native, 1 cuBLAS, 2 CUTLASS 3xTF32, 3 rocBLAS F32, 4 MLX F32 */
    unsigned long long cutlass_matmul_calls; /* subset of external_matmul_calls */
    unsigned long long tiled_attention_calls; /* native query-tiled prefill */
    size_t page_size, paged_kv_bytes; /* CPU pool payload, separate from device KV */
    unsigned long long paged_attention_calls, paged_attention_256, paged_attention_512;
    unsigned long long decode_ffn_calls;
} nya_compute_stats;
typedef struct nya_compute_plan nya_compute_plan;
/* Optional synchronous gated feed-forward chain. Matrices are row-major
   [hidden,width], [hidden,width], [width,hidden], with checked storage bytes.
   Zero means output is ready; -1 requires complete caller recomputation.
   No backend handles or ownership escape this plain C descriptor. */
typedef struct nya_compute_ffn {
    const void *gate, *up, *down;
    size_t gate_bytes, up_bytes, down_bytes, width, hidden;
    unsigned gate_type, up_type, down_type, gelu;
    const float *input;
    float *output;
    unsigned offload;
} nya_compute_ffn;
int nya_compute_ffn_f32(nya_compute_context *context, const nya_compute_ffn *ffn);
/* Host F32 attention view: query/output are [batch,heads,width], KV is
   [capacity,kv_heads,width]. Only the causal prefix through position+batch is
   read. A nonzero window bounds that prefix per query. Inputs/output must not
   alias. The caller retains all buffers until synchronous dispatch returns. */
typedef struct nya_compute_attention {
    const float *query, *keys, *values;
    float *output;
    size_t batch, heads, kv_heads, width, capacity, position, window;
    float scale;
} nya_compute_attention;
int nya_compute_attention_f32(nya_compute_context *context, const nya_compute_attention *attention);
struct nya_llm_context;
unsigned nya_compute_capabilities(const nya_compute_context *context);
/* A plan is a request-local inference graph with persistent KV and scratch.
   NULL means the graph cannot run resident; it is not a successful no-op. */
nya_compute_plan *nya_compute_plan_create(nya_compute_context *context,
    const struct nya_llm_context *model, size_t capacity);
void nya_compute_plan_free(nya_compute_plan *plan);
int nya_compute_plan_token(nya_compute_plan *plan, unsigned int token, size_t position,
    int logits, float *output);
int nya_compute_plan_prefill(nya_compute_plan *plan, const unsigned int *tokens,
    size_t count, size_t position, float *output);
/* Optional verification: output is [count,vocabulary] logits AFTER consuming
   each input token. elements is the output capacity in floats. Unsupported
   providers return -1 without execution; check support before dispatch.
   Failure may partially write output/advance KV: discard output and reset or
   destroy the caller's session. Input and output buffers must not overlap. */
int nya_compute_plan_can_verify(const nya_compute_plan *plan);
int nya_compute_plan_verify(nya_compute_plan *plan, const unsigned int *tokens,
    size_t count, size_t position, float *output, size_t elements);
/* Truncate the valid prefix to position (the next input index). Failure leaves
   the plan unchanged; evicted KV and forward movement are rejected. No logits
   are recovered. Unsupported providers return -1. */
/* Serialized MTP bridge: read the current normalized final hidden vector,
   or attend a query against a retained prefix of a selected layer's KV.
   Query is already head-normalized/RoPE-transformed; attention scale is 1.
   elements must equal heads * the selected layer's head width. No KV readback.
   These operations overwrite plan scratch, never its valid KV or raw hidden.
   Hidden reads reject rewound/discarded hidden state. Failure invalidates output. */
int nya_compute_plan_can_borrow(const nya_compute_plan *plan);
int nya_compute_plan_hidden(nya_compute_plan *plan,float *output,size_t elements);
int nya_compute_plan_borrow_attention(nya_compute_plan *plan,size_t layer,size_t prefix,
    const float *query,size_t heads,size_t window,float *output,size_t elements);
int nya_compute_plan_can_rewind(const nya_compute_plan *plan);
int nya_compute_plan_rewind(nya_compute_plan *plan, size_t position);
void nya_compute_plan_stats(const nya_compute_plan *plan, nya_compute_stats *stats);
/* Explicit synchronous diagnostic snapshot, expanded to F32. The two output
   arrays each hold exactly elements values and must not overlap. Normal
   inference never calls this readback. Only already valid, retained rows are readable; bounded caches reject evicted rows. */
int nya_compute_plan_read_kv(nya_compute_plan *plan, size_t layer, size_t position,
    size_t count, float *keys, float *values, size_t elements);

/* Default is CPU. NYA_COMPUTE selects cpu, vulkan, cuda, rocm or mlx.
 * Failure or unavailable hardware returns NULL, leaving CPU execution intact. */
nya_compute_context *nya_compute_create(void);
/* Explicit selection for applications with per-model controls. This does not
 * mutate the process environment or affect other loaded models. NULL denotes
 * unavailable hardware or initialization failure. A CPU handle owns SIMD
 * dispatch and a worker pool; NULL remains the scalar-reference fallback. */
nya_compute_context *nya_compute_create_for(const char *provider);
/* Same explicit selection and ownership as create_for. If status is non-NULL,
 * report why no context was returned. INIT_FAILED covers provider startup
 * failure, including unavailable runtime libraries or hardware. */
nya_compute_context *nya_compute_create_for_status(const char *provider,
    nya_compute_open_status *status);
/* Compiled inference operations for a named provider, or zero if absent.
 * This query does not initialize the provider. Individual operations can
 * still decline a device, model, shape, storage type or runtime option. */
unsigned nya_compute_backend_features(const char *provider);
int nya_compute_backend_known(const char *provider);
int nya_compute_backend_compiled(const char *provider);
/* Assisted providers own a context cache rather than a resident transformer
   plan. This snapshot reports their actual retained resources and dispatches. */
void nya_compute_context_stats(const nya_compute_context *context, nya_compute_stats *stats);
void nya_compute_free(nya_compute_context *context);

/* Try row-major F32 matrix-vector multiplication. Zero means output is ready;
 * -1 means the caller must execute its CPU kernel. Weights are borrowed,
 * immutable, and must remain alive until context destruction. Input/output
 * contain columns/rows floats respectively and must not alias the weights. */
int nya_compute_matvec(nya_compute_context *context, const void *weights,
    size_t rows, size_t columns, const float *input, float *output);

/* GGML storage IDs: 0 F32, 1 F16, 2 Q4_0, 8 Q8_0, 12 Q4_K, 14 Q6_K,
   30 BF16. CUDA can keep these compressed on device; other providers decline
   unsupported types so the caller executes the native CPU kernel. */
int nya_compute_matvec_typed(nya_compute_context *context, const void *weights,
    size_t rows, size_t columns, unsigned int type, const float *input, float *output);
/* Batch-major activations/output; each batch entry is a contiguous vector.
   Weights retain their GGUF row-major storage. */
int nya_compute_matmul_typed(nya_compute_context *context, const void *weights,
    size_t rows, size_t columns, unsigned type, const float *input, float *output, size_t batch);

/* These report the actual active provider, not merely a compiled capability. */
const char *nya_compute_name(const nya_compute_context *context);
int nya_compute_vulkan_compiled(void);
int nya_compute_cuda_compiled(void);

#endif
