/* Private to the patched GGML CPU backend and the Taffy companion.
 * Use an unused flag in the pinned GGML revision rather than interpreting
 * unrelated backend-specific extra pointers as packed weights. */
#ifndef FYODOR_FUSED_BINDING_H
#define FYODOR_FUSED_BINDING_H

#include "fyodor_fused_pack.h"
#define FY_FUSED_WEIGHT_FLAG (1 << 20)

struct fy_fused_binding {
    const struct fy_fused_matrix * matrix;
    bool trace;
    uint64_t singles, pairs, original, stored;
};

#ifdef FYODOR_VERIFY_AVX2
#include "fyodor_fused_avx2.h"

static inline void fy_fused_run(const struct ggml_tensor * w, int row, int n,
                                const void * a, const void * b, float * o0, float * o1) {
    struct fy_fused_binding * binding = (struct fy_fused_binding *) w->extra;
    if (binding->trace) {
        __atomic_fetch_add(b ? &binding->pairs : &binding->singles, (uint64_t)n, __ATOMIC_RELAXED);
        // Count each weight row once even if two token columns consume it.
        // These are logical bytes, not a measurement of DRAM bus activity.
        const uint32_t * offsets = binding->matrix->offsets;
        const uint64_t size = offsets[row + n] - offsets[row] + (uint64_t)n*sizeof(uint32_t);
        __atomic_fetch_add(&binding->stored, size, __ATOMIC_RELAXED);
        __atomic_fetch_add(&binding->original, w->nb[1]*(uint64_t)n, __ATOMIC_RELAXED);
    }
    fy_fused_rows(binding->matrix, row, n, a, b, o0, o1);
}
#endif
#endif
