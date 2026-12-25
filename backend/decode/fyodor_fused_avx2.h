/* Included after fyodor_verify_avx2.h and fyodor_fused_pack.h in the
 * AVX2/FMA/F16C CPU backend. Only the in-process packer supplies records.
 * Both Q5_0 and Q8_0 use signed values and a Q8_0 right-hand side. */
#ifndef FYODOR_FUSED_AVX2_H
#define FYODOR_FUSED_AVX2_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

static inline __m256i fy_fused_unpack(const uint8_t * ids, const uint8_t * table) {
    // A 16-byte record stores codes 0..15 in the low nibbles, 16..31
    // in the high nibbles. Broadcast both halves for one in-register lookup.
    const __m256i both = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) ids));
    const __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i keys = _mm256_and_si256(_mm256_srlv_epi32(both, shift), _mm256_set1_epi8(15));
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) table));
    return _mm256_shuffle_epi8(lut, keys);
}

static inline __m256 fy_fused_dot(__m256i w, const int8_t * values) {
    const __m256i y = _mm256_loadu_si256((const __m256i *) values);
#if defined(__AVXVNNIINT8__)
    const __m256i dot = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w, y);
#else
    const __m256i mag = _mm256_abs_epi8(w);
    const __m256i q = _mm256_sign_epi8(y, w);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const __m256i dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), mag, q);
#elif defined(__AVXVNNI__)
    const __m256i dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), mag, q);
#else
    const __m256i products = _mm256_maddubs_epi16(mag, q);
    const __m256i dot = _mm256_madd_epi16(products, _mm256_set1_epi16(1));
#endif
#endif
    return _mm256_cvtepi32_ps(dot);
}

static inline __m256 fy_fused_scale(const void * p) {
    // Packed records are byte-aligned, including their half-precision scales.
    int16_t half;
    memcpy(&half, p, sizeof(half));
    return _mm256_cvtph_ps(_mm_set1_epi16(half));
}

static inline void fy_fused_row(const uint8_t * p, const uint8_t * tables, int blocks,
                                const block_q8_0 * a, const block_q8_0 * b, float * out0,
                                float * out1, bool escapes, bool pair,
                                const float * scale0, const float * scale1) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int i = 0; i < blocks; ++i) {
        const __m256 d = fy_fused_scale(p);
        const unsigned id = p[2];
        __m256i w;
        if (escapes && id == 255) {
            w = _mm256_loadu_si256((const __m256i *) (p + 3));
            p += 35;
        } else {
            w = fy_fused_unpack(p + 3, tables + id*16);
            p += 19;
        }
        // Keep GGML's reduction order. Both verification columns consume
        // the same 32 signed weights before advancing to the next block.
        const __m256 da = scale0 ? _mm256_set1_ps(scale0[i]) : fy_fused_scale(&a[i].d);
        acc0 = _mm256_fmadd_ps(_mm256_mul_ps(d, da), fy_fused_dot(w, a[i].qs), acc0);
        if (pair) {
            const __m256 db = scale1 ? _mm256_set1_ps(scale1[i]) : fy_fused_scale(&b[i].d);
            acc1 = _mm256_fmadd_ps(_mm256_mul_ps(d, db), fy_fused_dot(w, b[i].qs), acc1);
        }
    }
    *out0 = fy_verify_sum(acc0);
    if (pair) *out1 = fy_verify_sum(acc1);
}

/* Decode two adjacent rows together. Both rows share the activation vectors
 * and each weight vector serves both columns during MTP verification. */
static inline void fy_fused_two_rows(const uint8_t * p, const uint8_t * tables, int blocks,
                                     const block_q8_0 * a, const block_q8_0 * b,
                                     const float * sa, const float * sb,
                                     float * out0, float * out1) {
    __m256 x0 = _mm256_setzero_ps(), x1 = _mm256_setzero_ps();
    __m256 y0 = _mm256_setzero_ps(), y1 = _mm256_setzero_ps();
    for (int i = 0; i < blocks; ++i, p += 19) {
        const uint8_t * q = p + blocks*19;
        const __m256i w0 = fy_fused_unpack(p + 3, tables + p[2]*16u);
        const __m256i w1 = fy_fused_unpack(q + 3, tables + q[2]*16u);
        const __m256 d0 = fy_fused_scale(p), d1 = fy_fused_scale(q);
        const __m256 ax = _mm256_set1_ps(sa[i]);
        x0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, ax), fy_fused_dot(w0, a[i].qs), x0);
        x1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, ax), fy_fused_dot(w1, a[i].qs), x1);
        if (b) {
            const __m256 by = _mm256_set1_ps(sb[i]);
            y0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, by), fy_fused_dot(w0, b[i].qs), y0);
            y1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, by), fy_fused_dot(w1, b[i].qs), y1);
        }
    }
    out0[0] = fy_verify_sum(x0);
    out0[1] = fy_verify_sum(x1);
    if (b) {
        out1[0] = fy_verify_sum(y0);
        out1[1] = fy_verify_sum(y1);
    }
}

// The scheduler supplies an absolute matrix row and already-offset output
// pointers. A row range may begin or end inside a 64-row palette segment.
static void fy_fused_rows(const struct fy_fused_matrix * m, int row, int count,
                          const void * a, const void * b, float * out0, float * out1) {
    if (count <= 0) return;
    // Hoist activation half conversions out of the row loop. The common
    // 704/2112/2816-wide projections fit. Wider layers convert on demand.
    enum { max_scales = 96 };
    float scales0[max_scales], scales1[max_scales];
    const bool cache = m->blocks <= max_scales;
    if (cache) {
        for (int i = 0; i < m->blocks; ++i) {
            scales0[i] = _cvtsh_ss(((const block_q8_0 *) a)[i].d);
            if (b) scales1[i] = _cvtsh_ss(((const block_q8_0 *) b)[i].d);
        }
    }
    const float * sa = cache ? scales0 : NULL;
    const float * sb = cache && b ? scales1 : NULL;
    while (count > 0) {
        const int base = row & ~63;
        const uint8_t * segment = m->data + m->offsets[base];
        const uint8_t * tables = segment + 1;
        const uint8_t * p = row == base ? tables + 16*segment[0] : m->data + m->offsets[row];
        // An escape adds 16 bytes. Check a whole subrange using its end
        // offset and omit all selector branches when the stride is fixed.
        const int n = count < 64 - (row & 63) ? count : 64 - (row & 63);
        // Gemma 4 expert and dense projections have 704 and 2112 inputs.
        // Keep both loop bounds constant in the common case.
        const int width = m->blocks;
        if ((width == 22 || width == 66) && (m->data + m->offsets[row + n]) - p == n*width*19) {
            if (b) {
                if (width == 22) {
                    for (int k = 0; k+1 < n; k += 2, p += 2*22*19, out0 += 2, out1 += 2)
                        fy_fused_two_rows(p, tables, 22, a, b, scales0, scales1, out0, out1);
                } else {
                    for (int k = 0; k+1 < n; k += 2, p += 2*66*19, out0 += 2, out1 += 2)
                        fy_fused_two_rows(p, tables, 66, a, b, scales0, scales1, out0, out1);
                }
                if (n & 1) fy_fused_row(p, tables, width, a, b, out0++, out1++, false, true, scales0, scales1);
            } else {
                if (width == 22) {
                    for (int k = 0; k+1 < n; k += 2, p += 2*22*19, out0 += 2)
                        fy_fused_two_rows(p, tables, 22, a, NULL, scales0, NULL, out0, NULL);
                } else {
                    for (int k = 0; k+1 < n; k += 2, p += 2*66*19, out0 += 2)
                        fy_fused_two_rows(p, tables, 66, a, NULL, scales0, NULL, out0, NULL);
                }
                if (n & 1) fy_fused_row(p, tables, width, a, NULL, out0++, NULL, false, false, scales0, NULL);
            }
            row += n;
            count -= n;
            continue;
        }
        do {
            const uint8_t * end = m->data + m->offsets[++row];
            // For rows without escapes the compiler can use a fixed stride.
            const bool packed = (size_t) (end - p) == (size_t) m->blocks * 19;
            if (b) {
                if (packed) fy_fused_row(p, tables, m->blocks, a, b, out0, out1, false, true, sa, sb);
                else        fy_fused_row(p, tables, m->blocks, a, b, out0, out1, true, true, sa, sb);
                ++out1;
            } else {
                if (packed) fy_fused_row(p, tables, m->blocks, a, NULL, out0, NULL, false, false, sa, NULL);
                else        fy_fused_row(p, tables, m->blocks, a, NULL, out0, NULL, true, false, sa, NULL);
            }
            ++out0;
            p = end;
        } while (--count && (row & 63));
    }
}
#endif
