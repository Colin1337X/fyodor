/* Internal greedy draft-token selection. Targets still use the host sampler. */
#ifndef FYODOR_PROPOSAL_HPP
#define FYODOR_PROPOSAL_HPP

#include <cmath>
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>

// Skip a block only when all eight entries are ordered and <= the best.
// Compare candidates in token order so ties favor the earliest token.
__attribute__((target("avx2")))
static inline bool fyodor_proposal_avx2(const float * logits, uint32_t vocab, uint32_t & proposal) {
    proposal = 0;
    __m256 best = _mm256_set1_ps(logits[0]);
    uint32_t j = 0;
    for (; vocab - j >= 8; j += 8) {
        const __m256 v = _mm256_loadu_ps(logits + j);
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, best, _CMP_NLE_UQ))) {
            for (uint32_t i = j; i < j + 8; ++i) {
                if (std::isnan(logits[i])) { return false; }
                if (logits[i] > logits[proposal]) { proposal = i; }
            }
            best = _mm256_set1_ps(logits[proposal]);
        }
    }
    for (; j < vocab; ++j) {
        if (std::isnan(logits[j])) { return false; }
        if (logits[j] > logits[proposal]) { proposal = j; }
    }
    return std::isfinite(logits[proposal]);
}
#endif

static inline bool fyodor_proposal(const float * logits, uint32_t vocab, uint32_t & proposal) {
    if (!logits || !vocab) { return false; }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (__builtin_cpu_supports("avx2")) { return fyodor_proposal_avx2(logits, vocab, proposal); }
#endif
    proposal = 0;
    for (uint32_t j = 0; j < vocab; ++j) {
        if (std::isnan(logits[j])) { return false; }
        if (logits[j] > logits[proposal]) { proposal = j; }
    }
    return std::isfinite(logits[proposal]);
}

#endif
