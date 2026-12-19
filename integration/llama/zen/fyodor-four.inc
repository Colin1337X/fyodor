/* Optional Zen 5 four-column GGML MUL_MAT, AVX512F/BW/DQ/VNNI.
   Caller gates dispatch to plain 2D K-quant x Q8_K with 4 columns.
   Keep the original 8-lane FP reduction and separate Q4_K minima.
   The integer reduction combines two 32-element groups per register. */
#include <immintrin.h>
#include <intrin.h>
static bool fy_four_enabled = false;
static __declspec(align(8)) volatile __int64 fy_four_count = 0;

/* One increment per dispatched matrix. No counting in the inner product. */
__declspec(dllexport) uint64_t fyodor_cpu_four_calls(void) {
    return (uint64_t)_InterlockedCompareExchange64(&fy_four_count, 0, 0);
}

static bool fy_four_available(void) {
    int cpuid[4];
    __cpuid(cpuid,0);
    if (cpuid[0] < 7) return false;
    __cpuid(cpuid,1);
    if (!(cpuid[2] & (1u<<27)) || (_xgetbv(0) & 0xe6) != 0xe6) return false;
    __cpuidex(cpuid,7,0);
    const unsigned flags=(1u<<16)|(1u<<17)|(1u<<28)|(1u<<30)|(1u<<31);
    return ((unsigned)cpuid[1]&flags)==flags && (cpuid[2]&(1u<<11));
}

static inline float fy_hsum(__m256 x) {
    __m128 a = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}

static inline __m256i fy_halves(__m512i x) {
    return _mm256_add_epi32(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64(x,1));
}

static inline __m512i fy_dot_64(__m512i acc, __m512i x, const int8_t * y, __m512i sc) {
    /* Unsigned weights <= 63, signed activations >= -128. A pair fits
       in int16 without saturating. VNNI applies signed int16 scales and
       accumulates pairs into signed int32 without any floating-point work. */
    const __m512i prod = _mm512_maddubs_epi16(x, _mm512_loadu_si512(y));
    return _mm512_dpwssd_epi32(acc, prod, sc);
}

static inline float fy_half(ggml_fp16_t x) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x)));
}

#define FY_REPEAT_4(op) op(0); op(1); op(2); op(3)
#define FY_COLUMN(p) const block_q8_K *y##p=(const block_q8_K *)(y + (p)*ys)
#define FY_ACC(p) __m256 acc##p=_mm256_setzero_ps()
#define FY_SUM(p) __m512i sum##p=_mm512_setzero_si512()
#define FY_DOT(p) sum##p=fy_dot_64(sum##p,q,y##p[i].qs+64*j,sc)

static void fy_q4_four(const block_q4_K *x, const char *y, size_t ys, char *out, size_t os, int blocks) {
    FY_REPEAT_4(FY_COLUMN);
    FY_REPEAT_4(FY_ACC);
#define FY_MIN(p) __m128 min##p=_mm_setzero_ps()
    FY_REPEAT_4(FY_MIN);
    for (int i=0; i<blocks; ++i) {
        uint32_t a[4];
        memcpy(a,x[i].scales,12);
        a[3]=((a[2]>>4)&0x0f0f0f0f) | (((a[1]>>6)&0x03030303)<<4);
        uint32_t b=a[1]&0x3f3f3f3f;
        a[1]=(a[2]&0x0f0f0f0f) | (((a[0]>>6)&0x03030303)<<4);
        a[2]=b;
        a[0]&=0x3f3f3f3f;
        const uint8_t *scales=(const uint8_t *)a;
        const __m128i mins=_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(a+2)));
        const float d=fy_half(x[i].d), dm=fy_half(x[i].dmin);
        FY_REPEAT_4(FY_SUM);
        for(int j=0;j<4;++j) {
            const __m256i w=_mm256_loadu_si256((const __m256i *)(x[i].qs+32*j));
            const __m512i split=_mm512_inserti64x4(_mm512_castsi256_si512(w), _mm256_srli_epi16(w,4), 1);
            const __m512i q=_mm512_and_si512(split,_mm512_set1_epi8(15));
            const __m512i sc=_mm512_mask_blend_epi16(0xffff0000,_mm512_set1_epi16(scales[2*j]),_mm512_set1_epi16(scales[2*j+1]));
            FY_REPEAT_4(FY_DOT);
        }
#define FY_FINISH4(p) do { \
            __m256i sums=_mm256_loadu_si256((const __m256i *)y##p[i].bsums); \
            __m128i pairs=_mm_hadd_epi16(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1)); \
            __m128i m=_mm_madd_epi16(mins,pairs); \
            min##p=_mm_fmadd_ps(_mm_set1_ps(-y##p[i].d * dm),_mm_cvtepi32_ps(m),min##p); \
            acc##p=_mm256_fmadd_ps(_mm256_set1_ps(y##p[i].d * d),_mm256_cvtepi32_ps(fy_halves(sum##p)),acc##p); \
        }while(0)
        FY_REPEAT_4(FY_FINISH4);
    }
#define FY_STORE4(p) do { \
        __m128 v=_mm_add_ps(min##p,_mm_movehl_ps(min##p,min##p)); \
        *(float *)(out+(p)*os)=fy_hsum(acc##p)+_mm_cvtss_f32(_mm_add_ss(v,_mm_movehdup_ps(v))); \
    }while(0)
    FY_REPEAT_4(FY_STORE4);
}

static void fy_q6_four(const block_q6_K *x, const char *y, size_t ys, char *out, size_t os, int blocks) {
    FY_REPEAT_4(FY_COLUMN);
    FY_REPEAT_4(FY_ACC);
    for(int i=0;i<blocks;++i) {
        const float d=fy_half(x[i].d);
        const __m256i s=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x[i].scales));
        const __m512i wide=_mm512_broadcast_i64x4(s);
        FY_REPEAT_4(FY_SUM);
        for(int j=0;j<4;++j) {
            const __m512i low=_mm512_loadu_si512(x[i].ql+64*(j/2));
            const __m512i high=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x[i].qh+32*(j/2))));
            const __m512i lo=_mm512_and_si512((j&1)?_mm512_srli_epi16(low,4):low,_mm512_set1_epi8(15));
            const __m512i h=(j&1)?_mm512_srli_epi16(high,4):high;
            const __m512i hi=_mm512_and_si512(_mm512_mask_srli_epi16(h,0xffff0000,h,2),_mm512_set1_epi8(3));
            const __m512i q=_mm512_or_si512(lo,_mm512_slli_epi16(hi,4));
            const __m512i idx=_mm512_add_epi16(_mm512_set1_epi16(4*j),_mm512_setr_epi32(0,0,0,0,0x10001,0x10001,0x10001,0x10001,0x20002,0x20002,0x20002,0x20002,0x30003,0x30003,0x30003,0x30003));
            const __m512i sc=_mm512_permutexvar_epi16(idx,wide);
            FY_REPEAT_4(FY_DOT);
        }
#define FY_FINISH6(p) do { \
            const __m256i sums=_mm256_loadu_si256((const __m256i *)y##p[i].bsums); \
            const __m256i bias=_mm256_slli_epi32(_mm256_madd_epi16(sums,s),5); \
            const __m256i sum=_mm256_sub_epi32(fy_halves(sum##p),bias); \
            acc##p=_mm256_fmadd_ps(_mm256_set1_ps(y##p[i].d*d),_mm256_cvtepi32_ps(sum),acc##p); \
        }while(0)
        FY_REPEAT_4(FY_FINISH6);
    }
#define FY_STORE6(p) *(float *)(out+(p)*os)=fy_hsum(acc##p)
    FY_REPEAT_4(FY_STORE6);
}
#undef FY_COLUMN
#undef FY_REPEAT_4
#undef FY_ACC
#undef FY_SUM
#undef FY_DOT
#undef FY_FINISH4
#undef FY_FINISH6
#undef FY_STORE4
#undef FY_STORE6
#undef FY_MIN
