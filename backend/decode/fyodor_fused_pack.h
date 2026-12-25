/* Internal, lossless random-access packing for Taffy's AVX2 dot kernels.
 * A 64-row segment begins with a palette count and 16 signed bytes per
 * palette. offsets[64*k] addresses that header, all other row offsets
 * address their first record. A record retains both scale bytes and uses
 * one selector byte followed by either 16 paired indices (i, i+16) or
 * 32 signed coefficients for selector 255. Q5_0 codes are biased by -16
 * during packing so both formats have the same register representation. */
#ifndef FYODOR_FUSED_PACK_H
#define FYODOR_FUSED_PACK_H

#if defined(__AVX2__)
#include <immintrin.h>
#define FY_PACK_SIMD
#define FY_PACK_HAS_SIMD() true
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define FY_PACK_SIMD __attribute__((target("avx2,popcnt")))
#define FY_PACK_HAS_SIMD() (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt"))
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct fy_fused_matrix {
    uint8_t * data;
    uint32_t * offsets;
    size_t bytes;
    int rows, blocks;
};

static void fy_fused_free(struct fy_fused_matrix * m) {
    if (!m) return;
    free(m->data);
    free(m->offsets);
    memset(m, 0, sizeof(*m));
}

struct fy_pack_tables {
#if defined(FY_PACK_SIMD)
    uint64_t masks[256][4];
#endif
    uint64_t used[255][4];
    uint8_t values[255][16];
    uint8_t indices[255][256];
};

#if defined(FY_FUSED_HOST_POPCNT) && (defined(__GNUC__) || defined(__clang__))
#define FY_PACK_POPCNT __attribute__((target("popcnt")))
#else
#define FY_PACK_POPCNT
#endif

static inline FY_PACK_POPCNT unsigned fy_pack_pop(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned) __builtin_popcountll(x);
#else
    unsigned n = 0;
    for (; x; x &= x-1) ++n;
    return n;
#endif
}

static inline unsigned fy_pack_low_bit(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned) __builtin_ctzll(x);
#else
    unsigned n = 0;
    while (!(x & 1)) { ++n; x >>= 1; }
    return n;
#endif
}

/* Match a palette by set union. Every bit corresponds to one exact code.
 * In particular there is no approximate matching of rare coefficients. */
static inline FY_PACK_POPCNT unsigned fy_pack_selector(struct fy_pack_tables * t, unsigned * count,
                                        const uint64_t * bits, bool five) {
    const int words = five ? 1 : 4;
    const uint64_t a = bits[0];
    const uint64_t b = bits[1], c = bits[2], d = bits[3];
    const unsigned n = fy_pack_pop(a) + (five ? 0 : fy_pack_pop(b) + fy_pack_pop(c) + fy_pack_pop(d));
    if (n > 16) return 255;
    unsigned id = 0;
    for (; id < *count; ++id) {
        const uint64_t * u = t->used[id];
        if (fy_pack_pop(a | u[0]) + (five ? 0 :
            fy_pack_pop(b | u[1]) + fy_pack_pop(c | u[2]) + fy_pack_pop(d | u[3])) <= 16) break;
    }
    if (id == 255) return 255;
    if (id == *count) {
        ++*count;
        if (five) memset(t->indices[id], 0, 32);
        memset(t->used[id], 0, sizeof(t->used[id]));
        memset(t->values[id], 0, sizeof(t->values[id]));
    }
    uint64_t * u = t->used[id];
    unsigned next = fy_pack_pop(u[0]) + (five ? 0 : fy_pack_pop(u[1]) + fy_pack_pop(u[2]) + fy_pack_pop(u[3]));
    if (next < 16) {
        for (int w = 0; w < words; ++w) {
            for (uint64_t missing = bits[w] & ~u[w]; missing; missing &= missing - 1) {
                const unsigned code = fy_pack_low_bit(missing) + 64u*(unsigned)w;
                t->values[id][next] = (uint8_t)(five ? code - 16u : code);
                t->indices[id][code] = (uint8_t)next++;
            }
            u[w] |= bits[w];
        }
    }
    return id;
}

#if defined(FY_PACK_SIMD)
/* Unpack Q5 high bits in parallel. Shift one bit per code to build the
 * exact 32-bit set, then shuffle both halves of the inverse palette. */
static FY_PACK_SIMD size_t fy_pack_5_avx2(struct fy_pack_tables * t, unsigned * count,
                                         const uint8_t * src, uint8_t * dst, size_t limit) {
    uint64_t bits[4] = { 0, 0, 0, 0 };
    size_t pos = 0;
    const __m128i x = _mm_loadu_si128((const __m128i *)(src+6));
    const __m256i lo = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(x,4),x),_mm256_set1_epi8(15));
    int32_t hb;
    memcpy(&hb, src+2, 4);
    const __m256i mask = _mm256_set1_epi64x(INT64_C(-0x7fbfdfeff7fbfdff));
    const __m256i hi = _mm256_shuffle_epi8(_mm256_set1_epi32(hb),
            _mm256_setr_epi64x(0,INT64_C(0x0101010101010101),INT64_C(0x0202020202020202),INT64_C(0x0303030303030303)));
    const __m256i set = _mm256_cmpeq_epi8(mask, _mm256_and_si256(mask,hi));
    const __m256i val = _mm256_or_si256(lo,_mm256_and_si256(set,_mm256_set1_epi8(16)));
    __m256i v = _mm256_setzero_si256();
    for(int shift=0; shift<32; shift+=8) {
        const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(val, _mm256_set1_epi32(shift)),_mm256_set1_epi32(31));
        v = _mm256_or_si256(v, _mm256_sllv_epi32(_mm256_set1_epi32(1),idx));
    }
    __m128i z = _mm_or_si128(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    z = _mm_or_si128(z,_mm_srli_si128(z,8));
    z = _mm_or_si128(z,_mm_srli_si128(z,4));
    bits[0] = (uint32_t)_mm_cvtsi128_si32(z);
    const unsigned id = fy_pack_selector(t,count,bits,true);
    uint8_t * out = dst + pos;
    memcpy(out,src,2);
    out[2] = (uint8_t)id;
    if (id==255) {
        if (limit-pos < 35) return 0;
        _mm256_storeu_si256((__m256i *)(out+3),_mm256_sub_epi8(val,_mm256_set1_epi8(16)));
        pos+=35;
    } else {
        const uint8_t * lut = t->indices[id];
        const __m256i a = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut)),lo);
        const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut+16))),lo);
        const __m256i idx = _mm256_blendv_epi8(a,b,set);
        const __m128i pair = _mm_or_si128(_mm256_castsi256_si128(idx),_mm_slli_epi16(_mm256_extracti128_si256(idx,1),4));
        _mm_storeu_si128((__m128i *)(out+3),pair);
        pos+=19;
    }

    return pos;
}
#endif

#if defined(FY_PACK_SIMD)
/* One entry per possible signed byte, kept in the same four 64-bit
 * words as the palette matcher. Accumulate independent lanes to avoid
 * serialized read/modify/write updates to those four words. */
static FY_PACK_SIMD void fy_pack_8_bits(uint64_t masks[256][4], const uint8_t * code, uint64_t * bits) {
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (unsigned j = 0; j < 32; j += 4) {
        a = _mm256_or_si256(a, _mm256_loadu_si256((const __m256i *) masks[code[j]]));
        b = _mm256_or_si256(b, _mm256_loadu_si256((const __m256i *) masks[code[j+1]]));
        c = _mm256_or_si256(c, _mm256_loadu_si256((const __m256i *) masks[code[j+2]]));
        d = _mm256_or_si256(d, _mm256_loadu_si256((const __m256i *) masks[code[j+3]]));
    }
    _mm256_storeu_si256((__m256i *)bits, _mm256_or_si256(_mm256_or_si256(a,b),_mm256_or_si256(c,d)));
}
#endif

static inline size_t fy_pack_segment(struct fy_pack_tables * t, const uint8_t * src,
                                     uint8_t * dst, size_t limit, uint32_t * offsets,
                                     int rows, int blocks, bool five) {
    const size_t stride = five ? 22 : 34;
    size_t pos = 0;
#if defined(FY_PACK_SIMD)
    const bool use_simd = FY_PACK_HAS_SIMD();
#endif
    unsigned count = 0;
    for (int row = 0; row < rows; ++row) {
        offsets[row] = (uint32_t)pos;
        for (int i = 0; i < blocks; ++i, src += stride) {
            if (limit - pos < 19) return 0;
            uint64_t bits[4] = { 0, 0, 0, 0 };
            uint8_t q[32];
            const uint8_t * code = src + 2;
#if defined(FY_PACK_SIMD)
            if (five && use_simd) {
                size_t bytes = fy_pack_5_avx2(t, &count, src, dst+pos, limit-pos);
                if (!bytes) return 0;
                pos += bytes;
                continue;
            }
#endif
            if (five) {
                for (int j = 0; j < 16; ++j) {
                    q[j] = (uint8_t)((src[6+j] & 15) | (((src[2+j/8] >> (j & 7)) & 1) << 4));
                    q[j+16] = (uint8_t)((src[6+j] >> 4) | (((src[4+j/8] >> (j & 7)) & 1) << 4));
                }
                code = q;
                for (int j = 0; j < 32; ++j) bits[0] |= UINT64_C(1) << code[j];
            } else {
#if defined(FY_PACK_SIMD)
                if (use_simd) {
                    fy_pack_8_bits(t->masks, code, bits);
                } else
#endif
                {
                    for (int j = 0; j < 32; ++j) bits[code[j] >> 6] |= UINT64_C(1) << (code[j] & 63);
                }
            }
            const unsigned id = fy_pack_selector(t, &count, bits, five);
            uint8_t * out = dst + pos;
            memcpy(out, src, 2);
            out[2] = (uint8_t)id;
            if (id == 255) {
                if (limit - pos < 35) return 0;
                if (five) {
                    for (int j = 0; j < 32; ++j) out[3+j] = (uint8_t)(q[j] - 16);
                } else memcpy(out + 3, code, 32);
                pos += 35;
            } else {
                const uint8_t * lut = t->indices[id];
                for (int j = 0; j < 16; ++j) out[3+j] = (uint8_t)(lut[code[j]] | (lut[code[j+16]] << 4));
                pos += 19;
            }
        }
    }
    const size_t header = 1 + 16*count;
    if (limit - pos < header) return 0;
    memmove(dst + header, dst, pos);
    dst[0] = (uint8_t)count;
    memcpy(dst + 1, t->values, 16*count);
    for (int row = 1; row < rows; ++row) offsets[row] += (uint32_t)header;
    return header + pos;
}

/* Input is a contiguous matrix of GGML blocks. Supply a fresh output or
 * release its previous allocation first. On failure the caller can use
 * GGML's original weights. No source storage is modified or borrowed. */
static inline bool fy_fused_pack(struct fy_fused_matrix * m, const void * src, int rows, int blocks, bool five) {
    if (!m) return false;
    memset(m, 0, sizeof(*m));
    const size_t stride = five ? 22 : 34;
    if (!src || rows <= 0 || blocks <= 0 ||
        (size_t)blocks > UINT32_MAX / stride / (size_t)rows ||
        (size_t)rows >= SIZE_MAX / sizeof(uint32_t)) return false;
    const size_t row_bytes = stride * (size_t)blocks;
    const size_t raw = row_bytes * (size_t)rows;
    const size_t index = ((size_t)rows + 1) * sizeof(uint32_t);
    if (raw <= index + 1 || raw - index - 1 < 19u * (size_t)blocks * (size_t)rows) return false;
    const size_t limit = raw - index - 1;
    struct fy_pack_tables * tables = (struct fy_pack_tables *)malloc(sizeof(*tables));
    m->data = (uint8_t *)malloc(limit);
    m->offsets = (uint32_t *)malloc(index);
    bool ok = tables && m->data && m->offsets;
#if defined(FY_PACK_SIMD)
    if (ok && !five && FY_PACK_HAS_SIMD()) {
        memset(tables->masks, 0, sizeof(tables->masks));
        for (unsigned k = 0; k < 256; ++k) tables->masks[k][k >> 6] = UINT64_C(1) << (k & 63);
    }
#endif
    for (int row = 0; ok && row < rows; row += 64) {
        const int n = rows - row < 64 ? rows - row : 64;
        const uint8_t * first = (const uint8_t *)src + (size_t)row*row_bytes;
        const size_t bytes = fy_pack_segment(tables, first, m->data + m->bytes,
                                            limit - m->bytes, m->offsets + row, n, blocks, five);
        if (!bytes) { ok = false; break; }
        for (int i = 0; i < n; ++i) m->offsets[row+i] += (uint32_t)m->bytes;
        m->bytes += bytes;
    }
    free(tables);
    uint8_t * data = ok ? (uint8_t *)realloc(m->data, m->bytes) : NULL;
    if (!data) { fy_fused_free(m); return false; }
    m->data = data;
    m->offsets[rows] = (uint32_t)m->bytes;
    m->rows = rows;
    m->blocks = blocks;
    return true;
}

#undef FY_PACK_SIMD
#undef FY_PACK_HAS_SIMD
#endif
