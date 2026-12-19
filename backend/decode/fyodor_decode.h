#ifndef FYODOR_DECODE_H
#define FYODOR_DECODE_H

#include <stdint.h>

#define FY_DECODE_ABI 1u
enum { FY_OK = 0, FY_INVALID = -1, FY_EXHAUSTED = -2, FY_NUMERIC = -3 };
enum { FY_F32 = 0, FY_F16 = 1 };

/* Synchronous CPU call. All pointers are borrowed until return. One contiguous
   F32 query head and a separate output head, byte strides for K/V and mask.
   page_ids[logical_page] gives the physical page in both key and value arrays.
   The optional additive mask uses absolute logical row indices. */
typedef struct fy_attention {
    uint32_t struct_size, abi;
    uint32_t width, page_size, kv_type, mask_type;
    uint32_t begin, end; /* [begin, end) */
    uint32_t page_count, physical_rows;
    const uint32_t *page_ids;
    const float *query;
    const void *keys, *values, *mask;
    uint64_t key_stride, value_stride, mask_stride;
    uint64_t value_element_stride; /* 0 for contiguous, or bytes per lane */
    float scale;
    float *output;
} fy_attention;

uint32_t fy_decode_abi(void);
int32_t fy_decode_supports(uint32_t width, uint32_t page_size, uint32_t kv_type);
int32_t fy_decode_attention(const fy_attention *a);

/* Single-owner sequence/layer, F32 KV. The pool and tables are bounded at
   creation. A zero window keeps every row. A sliding cache retains at least
   32 additional rows for target verification and borrowed draft prefixes.
   extra_pages provides optional headroom for branches and copy on write. */
typedef struct fy_pages fy_pages;
typedef struct fy_page_spec {
    uint32_t struct_size, abi;
    uint32_t capacity, window, page_size, batch, width, kv_heads, extra_pages;
} fy_page_spec;

uint32_t fy_pages_rows(uint32_t capacity, uint32_t window, uint32_t page_size, uint32_t batch);
uint64_t fy_pages_bytes(const fy_pages *pages);
uint32_t fy_pages_length(const fy_pages *pages);
int32_t fy_pages_create(const fy_page_spec *spec, fy_pages **out);
void fy_pages_free(fy_pages *pages);

/* Branches pin their pages until released. Retain a branch through the last
   asynchronous reader's completion event. The owner serializes mutations.
   Commit consumes the branch on success. Free the branch to abort instead. */
int32_t fy_pages_fork(fy_pages *source, fy_pages **out);
int32_t fy_pages_commit(fy_pages *destination, fy_pages *branch);
int32_t fy_pages_can_rewind(const fy_pages *pages, uint32_t length);
int32_t fy_pages_rewind(fy_pages *pages, uint32_t length);

/* Fill the returned row before any further call. On cancelled or failed
   writes rewind or release the sequence. Returned pointers are borrowed. */
int32_t fy_pages_append(fy_pages *pages, float **key, float **value);
int32_t fy_pages_read(const fy_pages *pages, uint32_t position, uint32_t count,
    float *keys, float *values, uint64_t elements);
int32_t fy_pages_attention(const fy_pages *pages, uint32_t begin, uint32_t end,
    const float *queries, float *output, uint32_t heads, float scale);

/* Exclusive contiguous prefill view into the same arena. Owner layers append
   count rows, sharing layers request the identical range with append = 0.
   Element zero corresponds to absolute row origin. No intervening mutations. */
typedef struct fy_prefill_view {
    uint32_t struct_size, abi;
    float *keys, *values;
    uint32_t origin, capacity;
} fy_prefill_view;
int32_t fy_pages_prefill(fy_pages *pages, uint32_t start, uint32_t count,
    int32_t append, fy_prefill_view *view);

#endif
