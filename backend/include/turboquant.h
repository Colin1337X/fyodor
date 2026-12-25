#ifndef NYA_TURBOQUANT_H
#define NYA_TURBOQUANT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Experimental native C TurboQuant cache. Lossy, opt-in, not F32 parity.
 * Keys: (bits-1)-bit MSE + one QJL residual bit. Values: bits-bit MSE.
 * Seed fixes the shared Gaussian rotation/sketch; no model calibration.
 * Width 32..512, bits 2..4. Objects are request-owned. Only the graph
 * task functions below support concurrent use on one cache.
 * Buffers must not alias. All functions return -1 on invalid input/failure.
 * This CPU reference does not select a GPU provider or change model defaults. */
typedef struct nya_turboquant_cache nya_turboquant_cache;
/* Exact device storage for the packed rows, two transforms and centroids.
 * The CUDA bridge copies these borrowed parameters once, then frees the
 * reference cache. No per-token CPU copy is retained. */
size_t nya_turboquant_device_bytes(size_t width, size_t kv_heads, size_t capacity, unsigned bits);
/* CUDA uses structured projections for eligible 4-bit layers unless
 * NYA_TQ_FAST_TRANSFORM=0 selects the original dense format. The planner
 * and runtime must choose the same table size for every physical layer. */
int nya_turboquant_cuda_fast_enabled(size_t width, unsigned bits);
size_t nya_turboquant_fast_device_bytes(size_t width, size_t kv_heads, size_t capacity, unsigned bits);
typedef struct nya_turboquant_tables {
    const double *rotation, *sketch, *key_book, *value_book;
} nya_turboquant_tables;
/* Each accessor rejects the other layout. The fast rotation and sketch
 * each hold two width-sized diagonals, never a dense width-by-width matrix. */
nya_turboquant_tables nya_turboquant_parameters(const nya_turboquant_cache *cache);
nya_turboquant_tables nya_turboquant_fast_parameters(const nya_turboquant_cache *cache);
size_t nya_turboquant_required_bytes(size_t width, size_t kv_heads, size_t capacity, unsigned bits);
nya_turboquant_cache *nya_turboquant_create(size_t width, size_t kv_heads,
    size_t capacity, unsigned bits, uint64_t seed);
/* Experimental CPU-only structured transforms. Requires 4 bits and a
 * power-of-two width. This changes the projection and can change logits. */
nya_turboquant_cache *nya_turboquant_create_fast(size_t width, size_t kv_heads,
    size_t capacity, unsigned bits, uint64_t seed);
/* A new empty cache with independent token storage. Only the read-only
 * transforms are borrowed. The owner must be created directly (regular or
 * fast) and outlive every borrower. Byte reporting includes the shared tables. */
nya_turboquant_cache *nya_turboquant_from_tables(const nya_turboquant_cache *owner,
    size_t kv_heads, size_t capacity);
void nya_turboquant_free(nya_turboquant_cache *cache);
/* Exact allocated bytes, including shared transforms and scratch. */
size_t nya_turboquant_bytes(const nya_turboquant_cache *cache);
size_t nya_turboquant_token_bytes(const nya_turboquant_cache *cache);
/* Append or overwrite an existing token; no gaps. Invalid input leaves cache
 * unchanged. Rewriting a token retains the subsequent prefix. */
int nya_turboquant_store(nya_turboquant_cache *cache, size_t position,
    const float *keys, const float *values);
int nya_turboquant_read(nya_turboquant_cache *cache, size_t position,
    float *keys, float *values);
/* Single-query causal GQA with optional sliding window. Decodes packed codes
 * inside online softmax, never materializes a full F32 KV cache/score matrix.
 * On numerical failure output is unspecified, cache remains usable. */
int nya_turboquant_attention(nya_turboquant_cache *cache, const float *query,
    size_t heads, size_t position, size_t window, float scale, float *output);

/* Taffy graph tasks. A single request owns each cache. Run every store task
 * once with identical contiguous input rows and distinct task IDs [0,tasks).
 * Join all writers before reading. These tasks write in place, so discard the
 * request on any failure. Ordinary callers should use the atomic store above.
 * Attention tasks read a shared cache and write disjoint query head ranges.
 * Both query and output point at the start of the full row. */
int nya_turboquant_store_task(nya_turboquant_cache *cache, size_t first, size_t rows,
    const float *keys, const float *values, size_t task, size_t tasks);
int nya_turboquant_attention_heads(const nya_turboquant_cache *cache, const float *query,
    size_t heads, size_t position, size_t window, float scale, float *output,
    size_t first_head, size_t count);
#ifdef __cplusplus
}
#endif
#endif
