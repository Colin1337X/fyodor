/* Included by the pinned GGML CPU backend on AVX2/FMA/F16C builds.
 * Short verification batches fall below GGML's tiled matmul threshold.
 * Unpack each weight block once for a pair of token columns. Keep GGML's
 * integer lanes, per-block FMA order and final reductions unchanged. */
#ifndef FYODOR_VERIFY_AVX2_H
#define FYODOR_VERIFY_AVX2_H

#include <immintrin.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

static inline float fy_verify_sum(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}

/* Two products of an unsigned weight (at most 63) and a signed byte
 * always fit in a signed 16-bit lane, so maddubs cannot saturate. */
static inline __m256i fy_verify_dot(__m256i q, const int8_t * y, __m256i scale) {
    const __m256i p = _mm256_maddubs_epi16(q, _mm256_loadu_si256((const __m256i *) y));
    return _mm256_madd_epi16(p, scale);
}

static void fy_verify_q4_pair(const block_q4_K * x, const block_q8_K * a, const block_q8_K * b,
                              int blocks, float * out0, float * out1) {
    const block_q8_K * y[2] = { a, b };
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    __m128 min_acc[2] = { _mm_setzero_ps(), _mm_setzero_ps() };
    const __m256i mask = _mm256_set1_epi8(15);
    for (int i = 0; i < blocks; ++i) {
        /* Eight 6-bit scales and eight 6-bit minima in twelve bytes. */
        uint64_t low;
        uint32_t high;
        memcpy(&low, x[i].scales, 8);
        memcpy(&high, x[i].scales + 8, 4);
        // The high four nibbles share a word with the low four. After
        // shifting by 28 their low bits occupy the next four byte lanes.
        const uint64_t upper = (high | ((uint64_t) high << 28)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
        const uint64_t extra = (low >> 2) & UINT64_C(0x3030303030303030);
        const __m128i packed = _mm_unpacklo_epi32(
                _mm_set_epi64x(0, low & UINT64_C(0x3f3f3f3f3f3f3f3f)),
                _mm_set_epi64x(0, upper | extra));
        const __m256i scales = _mm256_broadcastsi128_si256(packed);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(packed, 8));
        const __m128 dd = _mm_cvtph_ps(_mm_cvtsi32_si128(x[i].dm));
        const float d = _mm_cvtss_f32(dd), dm = _mm_cvtss_f32(_mm_movehdup_ps(dd));
        __m256i sum[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
        for (int j = 0; j < 4; ++j) {
            const __m256i w = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32*j));
            const __m256i lo = _mm256_and_si256(w, mask);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask);
            // The high bit of the second shuffle index zero-extends each scale.
            const __m256i sl = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(INT16_MIN + 2*j));
            const __m256i sh = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(INT16_MIN + 2*j + 1));
            for (int c = 0; c < 2; ++c) {
                const int8_t * q = y[c][i].qs + 64*j;
                const __m256i l = fy_verify_dot(lo, q, sl);
                const __m256i h = fy_verify_dot(hi, q + 32, sh);
                sum[c] = _mm256_add_epi32(sum[c], _mm256_add_epi32(l, h));
            }
#if defined(__GNUC__)
            // Finish each pair of partial sums before unpacking more weights.
            // Without this constraint GCC can spill the individual products.
            __asm__("" : "+x" (sum[0]), "+x" (sum[1]));
#endif
        }
        for (int c = 0; c < 2; ++c) {
            const __m256i bs = _mm256_loadu_si256((const __m256i *) y[c][i].bsums);
            const __m128i pairs = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
            const __m128 m = _mm_cvtepi32_ps(_mm_madd_epi16(mins, pairs));
            min_acc[c] = _mm_fmadd_ps(_mm_set1_ps(-y[c][i].d * dm), m, min_acc[c]);
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(y[c][i].d * d), _mm256_cvtepi32_ps(sum[c]), acc[c]);
        }
    }
    for (int c = 0; c < 2; ++c) {
        const __m128 m = _mm_add_ps(min_acc[c], _mm_movehl_ps(min_acc[c], min_acc[c]));
        *(c ? out1 : out0) = fy_verify_sum(acc[c]) + _mm_cvtss_f32(_mm_add_ss(m, _mm_movehdup_ps(m)));
    }
}

static inline __m256i fy_verify_q6_scale(__m256i scales, int j) {
    // Broadcast consecutive signed 16-bit scales in the low and high halves.
    const int64_t repeat = INT64_C(0x0001000100010001);
    const int64_t lo = repeat * (0x0100 + j*0x0404);
    const int64_t hi = lo + repeat * 0x0202;
    return _mm256_shuffle_epi8(scales, _mm256_setr_epi64x(lo, lo, hi, hi));
}

static void fy_verify_q6_pair(const block_q6_K * x, const block_q8_K * a, const block_q8_K * b,
                              int blocks, float * out0, float * out1) {
    const block_q8_K * y[2] = { a, b };
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    const __m256i mask = _mm256_set1_epi8(15);
    for (int i = 0; i < blocks; ++i) {
        const __m256i full = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) x[i].scales));
        const float d = _cvtsh_ss(x[i].d);
        __m256i sum[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
        for (int j = 0; j < 2; ++j) {
            const __m256i scales = j ? _mm256_permute2x128_si256(full, full, 0x11) :
                                       _mm256_permute2x128_si256(full, full, 0x00);
            const __m256i l0 = _mm256_loadu_si256((const __m256i *) (x[i].ql + 64*j));
            const __m256i l1 = _mm256_loadu_si256((const __m256i *) (x[i].ql + 64*j + 32));
            const __m256i h = _mm256_loadu_si256((const __m256i *) (x[i].qh + 32*j));
            const __m256i high = _mm256_set1_epi8(48);
            const __m256i w0 = _mm256_or_si256(_mm256_and_si256(l0, mask), _mm256_and_si256(_mm256_slli_epi16(h, 4), high));
            const __m256i w1 = _mm256_or_si256(_mm256_and_si256(l1, mask), _mm256_and_si256(_mm256_slli_epi16(h, 2), high));
            const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), mask), _mm256_and_si256(h, high));
            const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), mask), _mm256_and_si256(_mm256_srli_epi16(h, 2), high));
            for (int c = 0; c < 2; ++c) {
                const int8_t * q = y[c][i].qs + 128*j;
                const __m256i p0 = fy_verify_dot(w0, q,      fy_verify_q6_scale(scales, 0));
                const __m256i p1 = fy_verify_dot(w1, q + 32, fy_verify_q6_scale(scales, 1));
                const __m256i p2 = fy_verify_dot(w2, q + 64, fy_verify_q6_scale(scales, 2));
                const __m256i p3 = fy_verify_dot(w3, q + 96, fy_verify_q6_scale(scales, 3));
                sum[c] = _mm256_add_epi32(sum[c], _mm256_add_epi32(p0, p1));
                sum[c] = _mm256_add_epi32(sum[c], _mm256_add_epi32(p2, p3));
            }
#if defined(__GNUC__)
            // Finish each pair of partial sums before unpacking more weights.
            // Without this constraint GCC can spill the individual products.
            __asm__("" : "+x" (sum[0]), "+x" (sum[1]));
#endif
        }
        for (int c = 0; c < 2; ++c) {
            const __m256i bs = _mm256_loadu_si256((const __m256i *) y[c][i].bsums);
            const __m256i bias = _mm256_slli_epi32(_mm256_madd_epi16(bs, full), 5);
            const __m256 dot = _mm256_cvtepi32_ps(_mm256_sub_epi32(sum[c], bias));
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(y[c][i].d * d), dot, acc[c]);
        }
    }
    *out0 = fy_verify_sum(acc[0]);
    *out1 = fy_verify_sum(acc[1]);
}

// The 704-wide expert down projection uses 32-value blocks. In Q5_0 a
// clear high bit means the low nibble represents a negative value.
static inline __m256i fy_verify_unpack_q5(const block_q5_0 * x) {
    const __m128i q = _mm_loadu_si128((const __m128i *) x->qs);
    const __m256i both = _mm256_set_m128i(_mm_srli_epi16(q, 4), q);
    const __m256i lo = _mm256_and_si256(both, _mm256_set1_epi8(15));
    uint32_t bits;
    memcpy(&bits, x->qh, sizeof(bits));
    const __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits),
            _mm256_setr_epi64x(0, INT64_C(0x0101010101010101),
                    INT64_C(0x0202020202020202), INT64_C(0x0303030303030303)));
    const __m256i hi = _mm256_and_si256(bytes, _mm256_set1_epi64x(INT64_C(-0x7fbfdfeff7fbfdff)));
    const __m256i neg = _mm256_cmpeq_epi8(hi, _mm256_setzero_si256());
    return _mm256_or_si256(lo, _mm256_and_si256(neg, _mm256_set1_epi8(-16)));
}

static inline void fy_verify_32_pair(const void * x, const block_q8_0 * a, const block_q8_0 * b,
                                     int blocks, float * out0, float * out1, bool q5) {
    const block_q5_0 * x5 = (const block_q5_0 *) x;
    const block_q8_0 * x8 = (const block_q8_0 *) x;
    const block_q8_0 * y[2] = { a, b };
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int i = 0; i < blocks; ++i) {
        const __m256i w = q5 ? fy_verify_unpack_q5(x5 + i) : _mm256_loadu_si256((const __m256i *) x8[i].qs);
        const float d = _cvtsh_ss(q5 ? x5[i].d : x8[i].d);
        for (int c = 0; c < 2; ++c) {
            const __m256i q = _mm256_loadu_si256((const __m256i *) y[c][i].qs);
#if defined(__AVXVNNIINT8__)
            const __m256i dot = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w, q);
#else
            const __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w));
            const __m256i dot = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
#endif
            const __m256 scale = _mm256_set1_ps(d * _cvtsh_ss(y[c][i].d));
            acc[c] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dot), acc[c]);
        }
    }
    *out0 = fy_verify_sum(acc[0]);
    *out1 = fy_verify_sum(acc[1]);
}

static inline bool fy_verify_supported(enum ggml_type type, enum ggml_type input, int64_t k) {
    if (k > INT_MAX) return false;
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) return input == GGML_TYPE_Q8_K && k % QK_K == 0;
    if (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q8_0) return input == GGML_TYPE_Q8_0 && k % QK8_0 == 0;
    return false;
}

static void fy_verify_rows(enum ggml_type type, int k, const char * weights, size_t stride,
                           const void * a, const void * b, float * out0, float * out1, int64_t rows) {
    for (int64_t row = 0; row < rows; ++row) {
        const void * x = weights + row * stride;
        if (type == GGML_TYPE_Q4_K) {
            fy_verify_q4_pair(x, a, b, k/QK_K, out0 + row, out1 + row);
        } else if (type == GGML_TYPE_Q6_K) {
            fy_verify_q6_pair(x, a, b, k/QK_K, out0 + row, out1 + row);
        } else {
            fy_verify_32_pair(x, a, b, k/QK8_0, out0 + row, out1 + row, type == GGML_TYPE_Q5_0);
        }
    }
}

#endif
