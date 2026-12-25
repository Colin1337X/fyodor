/* Original implementation of Zandieh et al., TurboQuant (2025), algorithms
 * 1/2 and QJL, https://arxiv.org/abs/2504.19874. No upstream source copied.
 * Dense Gaussian QR reference plus an opt-in structured CPU variant. */
#include "turboquant.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TQ_AVX2 __attribute__((target("avx2")))
#endif

struct nya_turboquant_cache {
    size_t width, heads, capacity, length, key_bytes, value_bytes, token_bytes, bytes;
    unsigned bits;
    int avx2, borrowed, fast;
    double *rotation, *sketch;
    double key_book[8], value_book[16];
    unsigned char *data, *pending;
};
static uint64_t random64(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
static double uniform(uint64_t *s)
{ return ((double)(random64(s) >> 11) + 0.5) * 0x1p-53; }
static double gaussian(uint64_t *s)
{ return sqrt(-2 * log(uniform(s))) * cos(6.2831853071795864769 * uniform(s)); }

/* Midpoint quadrature of the exact sphere-coordinate density. Normalization
 * cancels in centroid ratios. Setup only; independent of observed KV data. */
enum { TQ_QUADRATURE_POINTS = 8192 };
static double coordinate(unsigned j)
{
    return -1+2*((double)j+0.5)/(double)TQ_QUADRATURE_POINTS;
}
static void codebook(double *book, unsigned bits, size_t width, const double *density)
{
    unsigned n = 1U << bits;
    double sums[16], weights[16];
    for (unsigned i=0;i<n;++i) book[i]=(4.0*((double)i+0.5)/(double)n-2)/sqrt((double)width);
    for (unsigned iteration=0;iteration<256;++iteration) {
        memset(sums,0,sizeof(sums)); memset(weights,0,sizeof(weights));
        unsigned cell=0;
        for (unsigned j=0;j<TQ_QUADRATURE_POINTS;++j) {
            double x=coordinate(j),weight=density[j];
            while (cell+1<n && x>(book[cell]+book[cell+1])*0.5) ++cell;
            sums[cell]+=x*weight; weights[cell]+=weight;
        }
        double change=0;
        for (unsigned i=0;i<n;++i) if (weights[i]>0) {
            double next=sums[i]/weights[i];
            change=fmax(change,fabs(next-book[i]));book[i]=next;
        }
        if (change<1e-12) break;
    }
}
void nya_turboquant_free(nya_turboquant_cache *c)
{
    if (!c) return;
    if (!c->borrowed) { free(c->rotation);free(c->sketch); }
    free(c->data);free(c->pending);free(c);
}
size_t nya_turboquant_required_bytes(size_t width,size_t heads,size_t capacity,unsigned bits)
{
    if (width<32 || width>512 || !heads || !capacity || bits<2 || bits>4) return 0;
    size_t kb=8+(width*(bits-1)+7)/8+(width+7)/8, vb=4+(width*bits+7)/8;
    if (heads>SIZE_MAX/(kb+vb)) return 0;
    size_t token=heads*(kb+vb), overhead=sizeof(nya_turboquant_cache)+2*width*width*sizeof(double);
    if (token>SIZE_MAX-overhead || capacity>(SIZE_MAX-overhead-token)/token) return 0;
    return overhead+token+capacity*token;
}
size_t nya_turboquant_device_bytes(size_t width,size_t heads,size_t capacity,unsigned bits)
{
    size_t bytes=nya_turboquant_required_bytes(width,heads,capacity,bits);
    if (!bytes) return 0;
    size_t token=heads*(12+(width*(bits-1)+7)/8+(width+7)/8+(width*bits+7)/8);
    return bytes-sizeof(nya_turboquant_cache)-token+sizeof(double)*((1u<<(bits-1))+(1u<<bits));
}
int nya_turboquant_cuda_fast_enabled(size_t width,unsigned bits)
{
    const char *mode=getenv("NYA_TQ_FAST_TRANSFORM");
    return bits==4 && width>=32 && width<=512 && !(width&(width-1)) &&
           (!mode || !*mode || !strcmp(mode,"1"));
}
size_t nya_turboquant_fast_device_bytes(size_t width,size_t heads,size_t capacity,unsigned bits)
{
    if (bits!=4 || width<32 || width>512 || (width&(width-1))) return 0;
    size_t bytes=nya_turboquant_device_bytes(width,heads,capacity,bits);
    if (!bytes) return 0;
    return bytes-2*(width*width-2*width)*sizeof(double);
}
nya_turboquant_tables nya_turboquant_fast_parameters(const nya_turboquant_cache *c)
{
    if (!c || !c->fast) return (nya_turboquant_tables){0};
    return (nya_turboquant_tables){c->rotation,c->sketch,c->key_book,c->value_book};
}
nya_turboquant_tables nya_turboquant_parameters(const nya_turboquant_cache *c)
{
    if (!c || c->fast) return (nya_turboquant_tables){0};
    return (nya_turboquant_tables){c->rotation,c->sketch,c->key_book,c->value_book};
}
static int tq_create_transforms(nya_turboquant_cache *c,uint64_t seed)
{
    const size_t width=c->width;
    if (c->fast) {
        /* For unnormalized Walsh-Hadamard H, the rotation is H D2 H D1 / d,
         * where D1,D2 are independent random sign diagonals. Its columns are
         * orthonormal but it is not Haar distributed. The independent sketch
         * H diag(g) H D3 / sqrt(d) has standard Gaussian rows because each
         * is an orthogonal transformation of g. QJL keeps its expectation,
         * although sketch rows are correlated and variance can change. */
        const double inv=1.0/(double)width,scale=sqrt(inv);
        for (size_t j=0;j<width;++j) {
            c->rotation[j]=(random64(&seed)&1)?1.0:-1.0;
            c->rotation[width+j]=(random64(&seed)&1)?inv:-inv;
            c->sketch[j]=(random64(&seed)&1)?1.0:-1.0;
            c->sketch[width+j]=gaussian(&seed)*scale;
        }
        return 0;
    }
    /* Twice-reorthogonalized modified Gram-Schmidt of Gaussian rows. Positive
     * norms fix QR signs and yield a Haar orthogonal frame. */
    for (size_t i=0;i<width;++i) {
        double *r=c->rotation+i*width;
        for (size_t j=0;j<width;++j) r[j]=gaussian(&seed);
        for (unsigned pass=0;pass<2;++pass) for (size_t k=0;k<i;++k) {
            const double *prev=c->rotation+k*width;double dot=0;
            for (size_t j=0;j<width;++j) dot+=r[j]*prev[j];
            for (size_t j=0;j<width;++j) r[j]-=dot*prev[j];
        }
        double norm=0;for (size_t j=0;j<width;++j) norm+=r[j]*r[j];
        norm=sqrt(norm);if (!(norm>1e-12) || !isfinite(norm)) return -1;
        for (size_t j=0;j<width;++j) r[j]/=norm;
    }
    for (size_t i=0;i<width*width;++i) c->sketch[i]=gaussian(&seed);
    return 0;
}
static nya_turboquant_cache *create_cache(size_t width,size_t heads,size_t capacity,unsigned bits,
                                         uint64_t seed,const nya_turboquant_cache *tables,int fast)
{
    size_t bytes=nya_turboquant_required_bytes(width,heads,capacity,bits);
    if (!bytes) return NULL;
    if (fast && (bits!=4 || (width&(width-1)))) return NULL;
    const size_t elements=fast?2*width:width*width;
    bytes-=2*(width*width-elements)*sizeof(double);
    size_t kb=8+(width*(bits-1)+7)/8+(width+7)/8, vb=4+(width*bits+7)/8;
    size_t token=heads*(kb+vb);
    nya_turboquant_cache *c=calloc(1,sizeof(*c));
    if (!c) return NULL;
    c->width=width;c->heads=heads;c->capacity=capacity;c->bits=bits;
#ifdef TQ_AVX2
    const char *isa=getenv("NYA_CPU_ISA");
    c->avx2=(!isa || !strcmp(isa,"avx2") || !strcmp(isa,"avx512")) && __builtin_cpu_supports("avx2");
#endif
    c->key_bytes=kb;c->value_bytes=vb;c->token_bytes=token;
    c->bytes=bytes;c->fast=fast;
    c->data=malloc(capacity*token);c->pending=malloc(token);
    if (!c->data || !c->pending) goto fail;
    if (tables) {
        c->borrowed=1;
        c->rotation=tables->rotation;
        c->sketch=tables->sketch;
        memcpy(c->key_book,tables->key_book,sizeof(c->key_book));
        memcpy(c->value_book,tables->value_book,sizeof(c->value_book));
        return c;
    }
    c->rotation=malloc(elements*sizeof(double));
    c->sketch=malloc(elements*sizeof(double));
    if (!c->rotation || !c->sketch || tq_create_transforms(c,seed)) goto fail;
    /* Both codebooks use the same density at every refinement. Reuse the
     * samples without changing the order in which centroids accumulate. */
    double *density=malloc(TQ_QUADRATURE_POINTS*sizeof(*density));
    if (!density) goto fail;
    for (unsigned i=0;i<TQ_QUADRATURE_POINTS;++i) {
        double x=coordinate(i);
        density[i]=exp(((double)width-3)*0.5*log1p(-x*x));
    }
    codebook(c->key_book,bits-1,width,density);
    codebook(c->value_book,bits,width,density);
    free(density);
    return c;
fail: nya_turboquant_free(c);return NULL;
}
nya_turboquant_cache *nya_turboquant_create(size_t width,size_t heads,size_t capacity,unsigned bits,uint64_t seed)
{
    return create_cache(width,heads,capacity,bits,seed,NULL,0);
}
nya_turboquant_cache *nya_turboquant_create_fast(size_t width,size_t heads,size_t capacity,unsigned bits,uint64_t seed)
{
    return create_cache(width,heads,capacity,bits,seed,NULL,1);
}
nya_turboquant_cache *nya_turboquant_from_tables(const nya_turboquant_cache *tables,size_t heads,size_t capacity)
{
    if (!tables || tables->borrowed) return NULL;
    return create_cache(tables->width,heads,capacity,tables->bits,0,tables,tables->fast);
}
size_t nya_turboquant_bytes(const nya_turboquant_cache *c) { return c?c->bytes:0; }
size_t nya_turboquant_token_bytes(const nya_turboquant_cache *c) { return c?c->token_bytes:0; }

#ifdef TQ_AVX2
/* Each lane sums one row, in index order like the scalar codec. Reassociating
 * a dot product or contracting it into FMA can change a packed threshold. */
static TQ_AVX2 void tq_matvec_avx2(const double *a,const double *x,double *out,size_t d)
{
    for (size_t i=0;i<d;i+=4) {
        __m256d sum=_mm256_setzero_pd();
        for (size_t j=0;j<d;j+=4) {
            const double *p=a+i*d+j;
            __m256d v=_mm256_loadu_pd(x+j);
            __m256d r0=_mm256_mul_pd(_mm256_loadu_pd(p),v);
            __m256d r1=_mm256_mul_pd(_mm256_loadu_pd(p+d),v);
            __m256d r2=_mm256_mul_pd(_mm256_loadu_pd(p+2*d),v);
            __m256d r3=_mm256_mul_pd(_mm256_loadu_pd(p+3*d),v);
            __m256d lo01=_mm256_unpacklo_pd(r0,r1), hi01=_mm256_unpackhi_pd(r0,r1);
            __m256d lo23=_mm256_unpacklo_pd(r2,r3), hi23=_mm256_unpackhi_pd(r2,r3);
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(lo01,lo23,0x20));
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(hi01,hi23,0x20));
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(lo01,lo23,0x31));
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(hi01,hi23,0x31));
        }
        _mm256_storeu_pd(out+i,sum);
    }
}

/* Stream four complete rows at a time. For a pair of heads, both outputs
 * use the same matrix loads before moving on to the next four columns. */
static TQ_AVX2 void tq_transpose_avx2(const double *a,const double *x,double *out,size_t d,int pair)
{
    const double *y=pair?x+d:x;
    for (size_t i=0;i<d;i+=4) {
        const double *p=a+i*d;
        __m256d x0=_mm256_set1_pd(x[i]), x1=_mm256_set1_pd(x[i+1]);
        __m256d x2=_mm256_set1_pd(x[i+2]), x3=_mm256_set1_pd(x[i+3]);
        __m256d y0=_mm256_set1_pd(y[i]), y1=_mm256_set1_pd(y[i+1]);
        __m256d y2=_mm256_set1_pd(y[i+2]), y3=_mm256_set1_pd(y[i+3]);
        for (size_t j=0;j<d;j+=4) {
            __m256d w0=_mm256_loadu_pd(p+j),w1=_mm256_loadu_pd(p+d+j);
            __m256d w2=_mm256_loadu_pd(p+2*d+j),w3=_mm256_loadu_pd(p+3*d+j);
            __m256d sum=_mm256_loadu_pd(out+j);
            sum=_mm256_add_pd(sum,_mm256_mul_pd(x0,w0));
            sum=_mm256_add_pd(sum,_mm256_mul_pd(x1,w1));
            sum=_mm256_add_pd(sum,_mm256_mul_pd(x2,w2));
            sum=_mm256_add_pd(sum,_mm256_mul_pd(x3,w3));
            _mm256_storeu_pd(out+j,sum);
            if (pair) {
                sum=_mm256_loadu_pd(out+d+j);
                sum=_mm256_add_pd(sum,_mm256_mul_pd(y0,w0));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(y1,w1));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(y2,w2));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(y3,w3));
                _mm256_storeu_pd(out+d+j,sum);
            }
        }
    }
}

/* Keep eight output vectors in registers while streaming one panel of
 * matrix rows. Each matrix element serves all four query heads. */
static TQ_AVX2 void tq_transpose4_avx2(const double *a,const double *x,double *out,size_t d)
{
    for (size_t row=0;row<d;row+=16) {
        const size_t end=row+16<d?row+16:d;
        for (size_t j=0;j<d;j+=8) {
            double *p=out+j;
            __m256d a0=_mm256_loadu_pd(p),b0=_mm256_loadu_pd(p+4);
            __m256d a1=_mm256_loadu_pd(p+d),b1=_mm256_loadu_pd(p+d+4);
            __m256d a2=_mm256_loadu_pd(p+2*d),b2=_mm256_loadu_pd(p+2*d+4);
            __m256d a3=_mm256_loadu_pd(p+3*d),b3=_mm256_loadu_pd(p+3*d+4);
            for (size_t i=row;i<end;++i) {
                const double *w=a+i*d+j;
                __m256d u=_mm256_loadu_pd(w),v=_mm256_loadu_pd(w+4);
                __m256d t=_mm256_set1_pd(x[i]);
                a0=_mm256_add_pd(a0,_mm256_mul_pd(u,t));
                b0=_mm256_add_pd(b0,_mm256_mul_pd(v,t));
                t=_mm256_set1_pd(x[i+d]);
                a1=_mm256_add_pd(a1,_mm256_mul_pd(u,t));
                b1=_mm256_add_pd(b1,_mm256_mul_pd(v,t));
                t=_mm256_set1_pd(x[i+2*d]);
                a2=_mm256_add_pd(a2,_mm256_mul_pd(u,t));
                b2=_mm256_add_pd(b2,_mm256_mul_pd(v,t));
                t=_mm256_set1_pd(x[i+3*d]);
                a3=_mm256_add_pd(a3,_mm256_mul_pd(u,t));
                b3=_mm256_add_pd(b3,_mm256_mul_pd(v,t));
            }
            _mm256_storeu_pd(p,a0);_mm256_storeu_pd(p+4,b0);
            _mm256_storeu_pd(p+d,a1);_mm256_storeu_pd(p+d+4,b1);
            _mm256_storeu_pd(p+2*d,a2);_mm256_storeu_pd(p+2*d+4,b2);
            _mm256_storeu_pd(p+3*d,a3);_mm256_storeu_pd(p+3*d+4,b3);
        }
    }
}

/* Grouped queries share both dense transforms. Pack a coordinate from each
 * head into one vector so one matrix load serves up to four queries. */
static TQ_AVX2 void tq_batch_avx2(const double *a,const double *x,double *out,size_t d,size_t count)
{
    __m256d input[512];
    for (size_t j=0;j<d;++j)
        input[j]=_mm256_setr_pd(x[j],x[d+j],count>2?x[2*d+j]:0,count>3?x[3*d+j]:0);
    for (size_t i=0;i<d;i+=4) {
        const double *p=a+i*d;
        __m256d s0=_mm256_setzero_pd(),s1=s0,s2=s0,s3=s0;
        for (size_t j=0;j<d;++j) {
            s0=_mm256_add_pd(s0,_mm256_mul_pd(input[j],_mm256_broadcast_sd(p+j)));
            s1=_mm256_add_pd(s1,_mm256_mul_pd(input[j],_mm256_broadcast_sd(p+d+j)));
            s2=_mm256_add_pd(s2,_mm256_mul_pd(input[j],_mm256_broadcast_sd(p+2*d+j)));
            s3=_mm256_add_pd(s3,_mm256_mul_pd(input[j],_mm256_broadcast_sd(p+3*d+j)));
        }
        __m256d lo01=_mm256_unpacklo_pd(s0,s1), hi01=_mm256_unpackhi_pd(s0,s1);
        __m256d lo23=_mm256_unpacklo_pd(s2,s3), hi23=_mm256_unpackhi_pd(s2,s3);
        _mm256_storeu_pd(out+i,_mm256_permute2f128_pd(lo01,lo23,0x20));
        _mm256_storeu_pd(out+d+i,_mm256_permute2f128_pd(hi01,hi23,0x20));
        if (count>2) _mm256_storeu_pd(out+2*d+i,_mm256_permute2f128_pd(lo01,lo23,0x31));
        if (count>3) _mm256_storeu_pd(out+3*d+i,_mm256_permute2f128_pd(hi01,hi23,0x31));
    }
}

static inline TQ_AVX2 __m256d tq_hadamard4(__m256d v)
{
    const __m256d pair=_mm256_addsub_pd(_mm256_movedup_pd(v),_mm256_permute_pd(v,15));
    const __m256d lo=_mm256_permute4x64_pd(pair,0x11);
    const __m256d hi=_mm256_permute4x64_pd(pair,0xbb);
    return _mm256_blend_pd(_mm256_add_pd(lo,hi),_mm256_sub_pd(lo,hi),12);
}

/* Two adjacent stages in registers. Inputs are four runs separated by
 * the first stage's stride. Keep the scalar order within each butterfly. */
static inline TQ_AVX2 void tq_butterflies(double *p,size_t stride,__m256d a,__m256d b,
                                         __m256d c,__m256d d)
{
    const __m256d lo=_mm256_add_pd(a,b),hi=_mm256_sub_pd(a,b);
    const __m256d lo2=_mm256_add_pd(c,d),hi2=_mm256_sub_pd(c,d);
    _mm256_storeu_pd(p,_mm256_add_pd(lo,lo2));
    _mm256_storeu_pd(p+stride,_mm256_add_pd(hi,hi2));
    _mm256_storeu_pd(p+2*stride,_mm256_sub_pd(lo,lo2));
    _mm256_storeu_pd(p+3*stride,_mm256_sub_pd(hi,hi2));
}

/* Apply the sign/scale as each vector enters the first butterfly.
 * On the second pass src and x alias, with all 16 loads before stores. */
static inline TQ_AVX2 __m256d tq_hadamard_load(const double *src,const double *diag,size_t j)
{
    const __m256d v=_mm256_loadu_pd(src+j);
    return tq_hadamard4(diag?_mm256_mul_pd(v,_mm256_loadu_pd(diag+j)):v);
}

static inline TQ_AVX2 void tq_hadamard_avx2(double *x,const double *src,const double *diag,size_t d)
{
    for (size_t i=0;i<d;i+=16) {
        tq_butterflies(x+i,4,tq_hadamard_load(src,diag,i),
                            tq_hadamard_load(src,diag,i+4),
                            tq_hadamard_load(src,diag,i+8),
                            tq_hadamard_load(src,diag,i+12));
    }
    size_t stride=16;
    for (;stride<=d/4;stride*=4)
        for (size_t base=0;base<d;base+=4*stride)
            for (size_t j=base;j<base+stride;j+=4) {
                tq_butterflies(x+j,stride,_mm256_loadu_pd(x+j),_mm256_loadu_pd(x+j+stride),
                              _mm256_loadu_pd(x+j+2*stride),_mm256_loadu_pd(x+j+3*stride));
            }
    if (stride<d)
        for (size_t j=0;j<stride;j+=4) {
            const __m256d a=_mm256_loadu_pd(x+j),b=_mm256_loadu_pd(x+j+stride);
            _mm256_storeu_pd(x+j,_mm256_add_pd(a,b));
            _mm256_storeu_pd(x+j+stride,_mm256_sub_pd(a,b));
        }
}

static TQ_AVX2 void tq_structured_avx2(size_t d,const double *a,const double *x,
                                       double *restrict out,size_t count,int transpose)
{
    for (size_t h=0;h<count;++h,x+=d,out+=d) {
        tq_hadamard_avx2(out,x,transpose?NULL:a,d);
        tq_hadamard_avx2(out,out,a+d,d);
        if (transpose) for (size_t j=0;j<d;j+=4)
            _mm256_storeu_pd(out+j,_mm256_mul_pd(_mm256_loadu_pd(out+j),_mm256_loadu_pd(a+j)));
    }
}
#endif

static void tq_hadamard(const nya_turboquant_cache *c,double *x)
{
    const size_t d=c->width;
    for (size_t stride=1;stride<d;stride*=2)
        for (size_t base=0;base<d;base+=2*stride)
            for (size_t j=base;j<base+stride;++j) {
                const double a=x[j],b=x[j+stride];
                x[j]=a+b;x[j+stride]=a-b;
            }
}

/* Both H and the diagonal factors are symmetric. Apply them in reverse
 * order for the transpose. No matrix-sized workspace or GPU table. */
static void tq_structured(const nya_turboquant_cache *c,const double *a,const double *x,
                          double *restrict out,size_t count,int transpose)
{
    const size_t d=c->width;
#ifdef TQ_AVX2
    if (c->avx2) { tq_structured_avx2(d,a,x,out,count,transpose);return; }
#endif
    for (size_t h=0;h<count;++h,x+=d,out+=d) {
        if (transpose) memcpy(out,x,d*sizeof(*out));
        else for (size_t j=0;j<d;++j) out[j]=x[j]*a[j];
        tq_hadamard(c,out);
        for (size_t j=0;j<d;++j) out[j]*=a[d+j];
        tq_hadamard(c,out);
        if (transpose) for (size_t j=0;j<d;++j) out[j]*=a[j];
    }
}

static void tq_matvec(const nya_turboquant_cache *c,const double *a,const double *x,double *out)
{
    const size_t d=c->width;
#ifdef TQ_AVX2
    if (c->avx2 && !(d%4)) { tq_matvec_avx2(a,x,out,d);return; }
#endif
    for (size_t i=0;i<d;++i) {
        double sum=0;
        for (size_t j=0;j<d;++j) sum+=a[i*d+j]*x[j];
        out[i]=sum;
    }
}

static void tq_matvec_transpose(const nya_turboquant_cache *c,const double *a,const double *x,double *restrict out)
{
    if (c->fast) { tq_structured(c,a,x,out,1,1);return; }
    const size_t d=c->width;
    memset(out,0,d*sizeof(*out));
#ifdef TQ_AVX2
    if (c->avx2 && !(d%4)) { tq_transpose_avx2(a,x,out,d,0);return; }
#endif
    for (size_t i=0;i<d;++i)
        for (size_t j=0;j<d;++j) out[j]+=a[i*d+j]*x[i];
}

static void tq_matvec_batch(const nya_turboquant_cache *c,const double *a,const double *x,double *out,size_t count)
{
    if (c->fast) { tq_structured(c,a,x,out,count,0);return; }
    const size_t d=c->width;
#ifdef TQ_AVX2
    if (c->avx2 && !(d%4) && count>=2 && count<=4 && (count>2 || d>=128)) {
        tq_batch_avx2(a,x,out,d,count);return;
    }
#endif
    for (size_t h=0;h<count;++h) tq_matvec(c,a,x+h*d,out+h*d);
}

static void tq_matvec_transpose_batch(const nya_turboquant_cache *c,const double *a,const double *x,double *out,size_t count)
{
    if (c->fast) { tq_structured(c,a,x,out,count,1);return; }
    const size_t d=c->width;
    size_t h=0;
#ifdef TQ_AVX2
    if (c->avx2 && !(d%4)) {
        memset(out,0,(count-count%2)*d*sizeof(*out));
        if (count==4 && !(d%8)) { tq_transpose4_avx2(a,x,out,d);return; }
        for (;h+2<=count;h+=2) tq_transpose_avx2(a,x+h*d,out+h*d,d,1);
    }
#endif
    for (;h<count;++h) tq_matvec_transpose(c,a,x+h*d,out+h*d);
}

/* Eight codes consume exactly 'bits' bytes, even at three bits per code.
 * Only the short final group can be padded. Never read into the next row. */
static void tq_unpack(const unsigned char *codes,unsigned bits,const double *book,double *out,size_t d)
{
    const unsigned mask=(1U<<bits)-1;
    size_t i=0;
    for (;i+8<=d;i+=8,codes+=bits) {
        unsigned word=codes[0];
        if (bits>=2) word|=(unsigned)codes[1]<<8;
        if (bits>=3) word|=(unsigned)codes[2]<<16;
        if (bits>=4) word|=(unsigned)codes[3]<<24;
        for (unsigned k=0;k<8;++k) { out[i+k]=book[word&mask];word>>=bits; }
    }
    unsigned word=0;
    for (size_t j=0;j<((d-i)*bits+7)/8;++j) word|=(unsigned)codes[j]<<(8*j);
    for (;i<d;++i) { out[i]=book[word&mask];word>>=bits; }
}
static float norm_at(const unsigned char *p) { float f;memcpy(&f,p,4);return f; }
#ifdef TQ_AVX2
/* Sum two independent rows in parallel, keeping each reduction in
 * coordinate order. The residual uses the rounded, stored key norm.
 * Nonfinite inputs propagate to the norms and fail the ordered check. */
static TQ_AVX2 int tq_norm_pair_avx2(const float *a,const float *b,double *x,size_t d,
                                     double *norm,const unsigned char *ka,const unsigned char *kb)
{
    const __m256d na=_mm256_set1_pd(ka?norm_at(ka):0),nb=_mm256_set1_pd(kb?norm_at(kb):0);
    __m128d sum=_mm_setzero_pd();
    for (size_t j=0;j<d;j+=4) {
        __m256d u=_mm256_cvtps_pd(_mm_loadu_ps(a+j)),v=_mm256_cvtps_pd(_mm_loadu_ps(b+j));
        if (ka) {
            u=_mm256_sub_pd(u,_mm256_mul_pd(na,_mm256_loadu_pd(x+j)));
            v=_mm256_sub_pd(v,_mm256_mul_pd(nb,_mm256_loadu_pd(x+d+j)));
        }
        _mm256_storeu_pd(x+j,u);_mm256_storeu_pd(x+d+j,v);
        u=_mm256_mul_pd(u,u);v=_mm256_mul_pd(v,v);
        const __m256d even=_mm256_unpacklo_pd(u,v),odd=_mm256_unpackhi_pd(u,v);
        sum=_mm_add_pd(sum,_mm256_castpd256_pd128(even));
        sum=_mm_add_pd(sum,_mm256_castpd256_pd128(odd));
        sum=_mm_add_pd(sum,_mm256_extractf128_pd(even,1));
        sum=_mm_add_pd(sum,_mm256_extractf128_pd(odd,1));
    }
    sum=_mm_sqrt_pd(sum);
    _mm_storeu_pd(norm,sum);
    return _mm_movemask_pd(_mm_cmp_pd(sum,_mm_set1_pd(FLT_MAX),_CMP_LE_OQ))==3?0:-1;
}

/* Fast rows have one nibble per component, including keys (three bits
 * before the sign is added). Count the same strict midpoint comparisons
 * as the scalar search. Only key centroids are needed for the residual. */
static TQ_AVX2 void tq_encode4_avx2(double *x,size_t d,double norm,unsigned key,
                                   const double *cut,const double *book,unsigned char *dst)
{
    const __m256d n=_mm256_set1_pd(norm>0?norm:1);
    for (size_t i=0;i<d;i+=4) {
        const __m256d y=_mm256_div_pd(_mm256_loadu_pd(x+i),n);
        __m256i cell=_mm256_setzero_si256();
        for (unsigned k=0;k<7;++k) {
            const __m256d gt=_mm256_cmp_pd(y,_mm256_broadcast_sd(cut+k),_CMP_GT_OQ);
            cell=_mm256_sub_epi64(cell,_mm256_castpd_si256(gt));
        }
        if (!key) for (unsigned k=7;k<15;++k) {
            const __m256d gt=_mm256_cmp_pd(y,_mm256_broadcast_sd(cut+k),_CMP_GT_OQ);
            cell=_mm256_sub_epi64(cell,_mm256_castpd_si256(gt));
        }
        const __m256i pairs=_mm256_sllv_epi64(cell,_mm256_setr_epi64x(0,4,8,12));
        const __m128i both=_mm_or_si128(_mm256_castsi256_si128(pairs),_mm256_extracti128_si256(pairs,1));
        const unsigned word=(unsigned)_mm_cvtsi128_si32(_mm_or_si128(both,_mm_srli_si128(both,8)));
        dst[i/2]=(unsigned char)word;
        dst[i/2+1]=(unsigned char)(word>>8);
        if (key) for (unsigned k=0;k<4;++k) x[i+k]=book[(word>>(4*k))&7];
    }
}
static TQ_AVX2 void tq_sign4_avx2(const double *x,size_t d,unsigned char *p)
{
    /* movemask bit i goes into bit 3 of nibble i. */
    static const uint16_t spread[16]={0,8,128,136,2048,2056,2176,2184,
        32768,32776,32896,32904,34816,34824,34944,34952};
    for (size_t i=0;i<d;i+=4) {
        const __m256d pos=_mm256_cmp_pd(_mm256_loadu_pd(x+i),_mm256_setzero_pd(),_CMP_GE_OQ);
        const uint16_t mask=spread[_mm256_movemask_pd(pos)];
        p[i/2]|=(unsigned char)mask;
        p[i/2+1]|=(unsigned char)(mask>>8);
    }
}
#endif
/* Each worker owns a strided sequence of head vectors. Reuse one dense
 * matrix pass for up to four of them, without changing the reduction order
 * within a vector or writing to another worker's records. */
enum { TQ_ENCODE_TILE=4 };
static int encode_rows(const nya_turboquant_cache *c,const float *keys,const float *values,
                       unsigned char *base,size_t n,size_t task,size_t tasks)
{
    const size_t d=c->width,record=c->key_bytes+c->value_bytes;
    if (!d) return -1;
    double norm[TQ_ENCODE_TILE],rotated[TQ_ENCODE_TILE*512],residual[TQ_ENCODE_TILE*512],cut[2][15];
    for (unsigned key=0;key<2;++key) {
        const double *book=key?c->key_book:c->value_book;
        for (unsigned i=1;i<(1U<<(c->bits-key));++i) cut[key][i-1]=(book[i-1]+book[i])*0.5;
    }
    /* Keys precede values, so the vectors needing a second transform
     * always form a contiguous prefix, even in mixed K/V tiles. */
    for (size_t cursor=task;cursor<2*n;) {
        size_t count=0,nkeys=0;
        const float *input[TQ_ENCODE_TILE];
        unsigned char *output[TQ_ENCODE_TILE];
        do {
            const int key=cursor<n;
            const size_t index=key?cursor:cursor-n;
            input[count]=(key?keys:values)+index*d;
            output[count]=base+index*record+(key?0:c->key_bytes);
            nkeys+=(size_t)key;
            ++count;
            cursor+=tasks;
        } while (cursor<2*n && count<TQ_ENCODE_TILE);
        size_t paired=0;
#ifdef TQ_AVX2
        if (c->fast && c->avx2) for (;paired+1<count;paired+=2)
            if (tq_norm_pair_avx2(input[paired],input[paired+1],residual+paired*d,d,
                                  norm+paired,NULL,NULL)) return -1;
#endif
        for (size_t h=paired;h<count;++h) {
            const float *src=input[h];
            double sum=0;
            for (size_t j=0;j<d;++j) {
                if (!isfinite(src[j])) return -1;
                double v=src[j];residual[h*d+j]=v;sum+=v*v;
            }
            norm[h]=sqrt(sum);if (norm[h]>(double)FLT_MAX) return -1;
        }
        tq_matvec_batch(c,c->rotation,residual,rotated,count);
        for (size_t h=0;h<count;++h) {
            const unsigned key=h<nkeys,bits=c->bits-key;
            const double *book=key?c->key_book:c->value_book;
            unsigned char *dst=output[h],*codes=dst+(key?8:4);
            float stored=(float)norm[h];memcpy(dst,&stored,4);
            unsigned word=0,used=0;
#ifdef TQ_AVX2
            if (c->fast && c->avx2) {
                tq_encode4_avx2(rotated+h*d,d,norm[h],key,cut[key],book,codes);
                continue;
            }
#endif
            const unsigned stored_bits=bits+(key && c->fast);
            for (size_t i=0;i<d;++i) {
                double y=norm[h]>0?rotated[h*d+i]/norm[h]:0;
                unsigned cell=0;
                for (unsigned step=1U<<(bits-1);step;step/=2)
                    if (y>cut[key][cell+step-1]) cell+=step;
                rotated[h*d+i]=book[cell];
                word|=cell<<used;used+=stored_bits;
                if (used>=8) { *codes++=(unsigned char)word;word>>=8;used-=8; }
            }
            if (used) *codes=(unsigned char)word;
        }
        if (!nkeys) continue;
        tq_matvec_transpose_batch(c,c->rotation,rotated,residual,nkeys);
        paired=0;
#ifdef TQ_AVX2
        if (c->fast && c->avx2) for (;paired+1<nkeys;paired+=2) {
            if (tq_norm_pair_avx2(input[paired],input[paired+1],residual+paired*d,d,
                                  norm+paired,output[paired],output[paired+1])) return -1;
            const float r0=(float)norm[paired],r1=(float)norm[paired+1];
            memcpy(output[paired]+4,&r0,4);memcpy(output[paired+1]+4,&r1,4);
        }
#endif
        for (size_t h=paired;h<nkeys;++h) {
            const float *src=input[h];
            unsigned char *dst=output[h];
            /* Correct the actual stored norm, including its rounding. */
            double stored=norm_at(dst),rn=0;
            for (size_t j=0;j<d;++j) {
                double v=(double)src[j]-stored*residual[h*d+j];
                residual[h*d+j]=v;rn+=v*v;
            }
            rn=sqrt(rn);if (rn>(double)FLT_MAX) return -1;
            float r=(float)rn;memcpy(dst+4,&r,4);
        }
        tq_matvec_batch(c,c->sketch,residual,rotated,nkeys);
        for (size_t h=0;h<nkeys;++h) {
            /* Fast 4-bit caches interleave the three-bit centroid and
             * QJL sign in a nibble, keeping the same exact storage size.
             * The initial packing leaves each high bit clear. */
            if (c->fast) {
                unsigned char *p=output[h]+8;
#ifdef TQ_AVX2
                if (c->avx2) { tq_sign4_avx2(rotated+h*d,d,p);continue; }
#endif
                for (size_t i=0;i<d;i+=2)
                    p[i/2]|=(unsigned char)((rotated[h*d+i]>=0?8:0)|(rotated[h*d+i+1]>=0?128:0));
                continue;
            }
            unsigned char *codes=output[h]+8+(d*(c->bits-1)+7)/8;
            unsigned word=0;
            for (size_t i=0;i<d;++i) {
                word|=(unsigned)(rotated[h*d+i]>=0)<<(i%8);
                if (i%8==7) { *codes++=(unsigned char)word;word=0; }
            }
            if (d%8) *codes=(unsigned char)word;
        }
    }
    return 0;
}
int nya_turboquant_store(nya_turboquant_cache *c,size_t pos,const float *keys,const float *values)
{
    if (!c || !keys || !values || pos>=c->capacity || pos>c->length) return -1;
    if (encode_rows(c,keys,values,c->pending,c->heads,0,1)) return -1;
    memcpy(c->data+pos*c->token_bytes,c->pending,c->token_bytes);
    if (pos==c->length) ++c->length;
    return 0;
}
int nya_turboquant_store_task(nya_turboquant_cache *c,size_t first,size_t rows,
                             const float *keys,const float *values,size_t task,size_t tasks)
{
    if (!c || !keys || !values || !rows || first>=c->capacity || rows>c->capacity-first ||
        rows>SIZE_MAX/c->heads/c->width/sizeof(float) || task>=tasks || tasks>SIZE_MAX/2) return -1;
    /* Only task zero touches length. GGML joins all tasks before attention.
     * A rejected speculative suffix is replaced at its original positions. */
    if (task==0) {
        if (first>c->length) return -1;
        if (first+rows>c->length) c->length=first+rows;
    }
    const size_t n=rows*c->heads;
    unsigned char *base=c->data+first*c->token_bytes;
    /* Keys cost more than values. Distribute keys first, including when
     * there is only one KV head and another worker can encode its value. */
    return encode_rows(c,keys,values,base,n,task,tasks);
}
static void tq_unpack_key(const nya_turboquant_cache *c,const unsigned char *codes,double *key,double *signs)
{
    const size_t d=c->width;
    if (c->fast) {
        for (size_t j=0;j<d;++j) {
            const unsigned nibble=(codes[j/2]>>(4*(j%2)))&15;
            key[j]=c->key_book[nibble&7];
            signs[j]=nibble<8?-1.0:1.0;
        }
        return;
    }
    static const double sign_book[2]={-1,1};
    tq_unpack(codes,c->bits-1,c->key_book,key,d);
    tq_unpack(codes+(d*(c->bits-1)+7)/8,1,sign_book,signs,d);
}

static void decode(const nya_turboquant_cache *c,const unsigned char *p,double *x,int key)
{
    const size_t d=c->width;
    const double scale=norm_at(p);
    double row[512],signs[512],correction[512];
    if (key) tq_unpack_key(c,p+8,row,signs);
    else tq_unpack(p+4,c->bits,c->value_book,row,d);
    tq_matvec_transpose(c,c->rotation,row,x);
    if (key) {
        const double residual=(double)norm_at(p+4)*1.2533141373155002512/(double)d;
        tq_matvec_transpose(c,c->sketch,signs,correction);
        for (size_t j=0;j<d;++j) x[j]=scale*x[j]+residual*correction[j];
    } else {
        for (size_t j=0;j<d;++j) x[j]=scale*x[j]+0.0;
    }
}
int nya_turboquant_read(nya_turboquant_cache *c,size_t pos,float *keys,float *values)
{
    if (!c || !keys || !values || pos>=c->length) return -1;
    double x[512];
    for (size_t h=0;h<c->heads;++h) {
        const unsigned char *p=c->data+pos*c->token_bytes+h*(c->key_bytes+c->value_bytes);
        decode(c,p,x,1);
        for (size_t j=0;j<c->width;++j) { if (fabs(x[j])>(double)FLT_MAX) return -1;keys[h*c->width+j]=(float)x[j]; }
        decode(c,p+c->key_bytes,x,0);
        for (size_t j=0;j<c->width;++j) { if (fabs(x[j])>(double)FLT_MAX) return -1;values[h*c->width+j]=(float)x[j]; }
    }
    return 0;
}
enum { TQ_TILE=4 };

/* Keep the dot products, softmax updates and value sums in their original
 * order even when a worker starts or ends partway through a GQA group. */
static int tq_weight(size_t d,double scale,double dot,double correction,double kn,double rn,
                     double vn,double *maximum,double *den,double *old,double *weight)
{
    const double score=(dot*kn+correction*rn*1.2533141373155002512/(double)d)*scale;
    if (!isfinite(score)) return -1;
    if (score>*maximum) {
        const double rescale=exp(*maximum-score);
        *old=rescale;
        *den=*den*rescale+1;
        *maximum=score;
        *weight=vn;
    } else {
        const double w=exp(score-*maximum);
        *old=1;
        *den+=w;
        *weight=w*vn;
    }
    return 0;
}

#ifdef TQ_AVX2
/* Keep double precision through division and round to float just once.
 * The ordered bounds test also rejects non-finite results. */
static TQ_AVX2 int tq_finish_avx2(const double *x,double den,float *output,size_t d)
{
    const __m256d norm=_mm256_set1_pd(den),limit=_mm256_set1_pd(FLT_MAX);
    __m256d invalid=_mm256_setzero_pd();
    for (size_t i=0;i<d;i+=4) {
        const __m256d sum=_mm256_div_pd(_mm256_loadu_pd(x+i),norm);
        const __m256d mag=_mm256_andnot_pd(_mm256_set1_pd(-0.0),sum);
        invalid=_mm256_or_pd(invalid,_mm256_cmp_pd(mag,limit,_CMP_NLE_UQ));
        _mm_storeu_ps(output+i,_mm256_cvtpd_ps(sum));
    }
    return _mm256_movemask_pd(invalid)?-1:0;
}

/* Independent row accumulators hide the serial latency of a dot product.
 * Fill unused lanes from the first row of a short tail. The caller consumes
 * only actual rows, in causal order, retaining the exact scalar reduction. */
enum { TQ_SCORE_ROWS=4 };
static TQ_AVX2 void tq_fast_scores(const nya_turboquant_cache *c,const unsigned char *p,size_t rows,
                                  const __m256d *q,const __m256d *q2,const __m256d *keys,
                                  __m256d *dots,__m256d *corrections)
{
    const unsigned char *codes[TQ_SCORE_ROWS];
    __m256d first[TQ_SCORE_ROWS],second[TQ_SCORE_ROWS];
    for (size_t i=0;i<TQ_SCORE_ROWS;++i) {
        codes[i]=p+8+(i<rows?i:0)*c->token_bytes;
        first[i]=second[i]=_mm256_setzero_pd();
    }
    for (size_t j=0;j<c->width;j+=2) {
        for (size_t i=0;i<TQ_SCORE_ROWS;++i) {
            const unsigned byte=codes[i][j/2];
            const __m256d lo=keys[byte&15],hi=keys[byte>>4];
            first[i]=_mm256_add_pd(first[i],_mm256_mul_pd(q[j],lo));
            second[i]=_mm256_add_pd(second[i],_mm256_mul_pd(q2[j],lo));
            first[i]=_mm256_add_pd(first[i],_mm256_mul_pd(q[j+1],hi));
            second[i]=_mm256_add_pd(second[i],_mm256_mul_pd(q2[j+1],hi));
        }
    }
    for (size_t i=0;i<TQ_SCORE_ROWS;++i) {
        dots[i]=_mm256_permute2f128_pd(first[i],second[i],0x20);
        corrections[i]=_mm256_permute2f128_pd(first[i],second[i],0x31);
    }
}

/* For a pair, put both QJL corrections alongside the key products and
 * use both nibbles of each value byte to update consecutive coordinates. */
static TQ_AVX2 int tq_pair_avx2(const nya_turboquant_cache *c,const unsigned char *p,
                               size_t rows,double scale,const double *rq,
                               const double *sq,double *acc,double *den)
{
    const size_t d=c->width;
    __m256d q[512],a[256],keys[16],values[256];
    double maximum[2]={-INFINITY,-INFINITY};
    /* Transpose four coordinates into [rq0,rq1,sq0,sq1] vectors. */
    for (size_t j=0;j<d;j+=4) {
        const __m256d r0=_mm256_loadu_pd(rq+j),r1=_mm256_loadu_pd(rq+d+j);
        const __m256d s0=_mm256_loadu_pd(sq+j),s1=_mm256_loadu_pd(sq+d+j);
        const __m256d re=_mm256_unpacklo_pd(r0,r1),ro=_mm256_unpackhi_pd(r0,r1);
        const __m256d se=_mm256_unpacklo_pd(s0,s1),so=_mm256_unpackhi_pd(s0,s1);
        q[j]=_mm256_permute2f128_pd(re,se,0x20);
        q[j+1]=_mm256_permute2f128_pd(ro,so,0x20);
        q[j+2]=_mm256_permute2f128_pd(re,se,0x31);
        q[j+3]=_mm256_permute2f128_pd(ro,so,0x31);
    }
    for (size_t j=0;j<d/2;++j) a[j]=_mm256_setzero_pd();
    for (unsigned i=0;i<16;++i) {
        double k=c->key_book[i&7],s=i<8?-1.0:1.0;
        keys[i]=_mm256_setr_pd(k,k,s,s);
    }
    for (unsigned hi=0;hi<16;++hi) {
        const __m128d h=_mm_loaddup_pd(c->value_book+hi);
        for (unsigned lo=0;lo<16;++lo) {
            const __m128d l=_mm_loaddup_pd(c->value_book+lo);
            values[hi*16+lo]=_mm256_set_m128d(h,l);
        }
    }
    enum { TQ_PAIR_ROWS=8 };
    __m256d batch[TQ_PAIR_ROWS],weights[4];
    size_t pending=0;
    for (size_t t=0;t<rows;++t) {
        const unsigned char *k=p+t*c->token_bytes,*v=k+c->key_bytes;
        __m256d dot=_mm256_setzero_pd();
        if (c->fast) {
            const size_t lane=t%TQ_PAIR_ROWS;
            if (!lane) {
                /* One accumulator per row keeps eight reductions independent.
                 * For a short tail, duplicate the first row in unused lanes. */
                const unsigned char *code[TQ_PAIR_ROWS];
                for (size_t i=0;i<TQ_PAIR_ROWS;++i) {
                    code[i]=k+8+(i<rows-t?i:0)*c->token_bytes;
                    batch[i]=_mm256_setzero_pd();
                }
                for (size_t j=0;j<d/2;++j) {
                    for (size_t i=0;i<TQ_PAIR_ROWS;++i) {
                        const unsigned byte=code[i][j];
                        batch[i]=_mm256_add_pd(batch[i],_mm256_mul_pd(q[2*j],keys[byte&15]));
                        batch[i]=_mm256_add_pd(batch[i],_mm256_mul_pd(q[2*j+1],keys[byte>>4]));
                    }
                }
            }
            dot=batch[lane];
        } else {
            const unsigned char *codes=k+8,*signs=codes+3*d/8;
            for (size_t j=0;j<d;j+=8,codes+=3) {
                unsigned word=codes[0]|(unsigned)codes[1]<<8|(unsigned)codes[2]<<16;
                unsigned sign=signs[j/8];
                for (unsigned b=0;b<8;++b) {
                    const __m256d key=keys[(word&7)|((sign&1)<<3)];
                    dot=_mm256_add_pd(dot,_mm256_mul_pd(q[j+b],key));
                    word>>=3; sign>>=1;
                }
            }
        }
        double dots[4],old[2],weight[2];
        _mm256_storeu_pd(dots,dot);
        const double kn=norm_at(k),rn=norm_at(k+4),vn=norm_at(v);
        if (tq_weight(d,scale,dots[0],dots[2],kn,rn,vn,maximum,den,old,weight) ||
            tq_weight(d,scale,dots[1],dots[3],kn,rn,vn,maximum+1,den+1,old+1,weight+1))
            return -1;
        const __m256d o=_mm256_setr_pd(old[0],old[1],old[0],old[1]);
        const __m256d w=_mm256_setr_pd(weight[0],weight[1],weight[0],weight[1]);
        /* Scores do not depend on the weighted value sum. While neither
         * head needs rescaling, update four rows in one pass over a[].
         * Flush a short run in order before a rescale or at the tail. */
        if (c->fast && old[0]==1 && old[1]==1 && rows-t+pending>=4) {
            weights[pending++]=w;
            if (pending==4) {
                const size_t stride=c->token_bytes;
                const unsigned char *v0=v+4-3*stride,*v1=v0+stride,*v2=v1+stride,*v3=v2+stride;
                #pragma GCC unroll 4
                for (size_t j=0;j<d/2;++j) {
                    __m256d z=a[j];
                    z=_mm256_add_pd(z,_mm256_mul_pd(values[v0[j]],weights[0]));
                    z=_mm256_add_pd(z,_mm256_mul_pd(values[v1[j]],weights[1]));
                    z=_mm256_add_pd(z,_mm256_mul_pd(values[v2[j]],weights[2]));
                    a[j]=_mm256_add_pd(z,_mm256_mul_pd(values[v3[j]],weights[3]));
                }
                pending=0;
            }
            continue;
        }
        for (size_t i=0;i<pending;++i) {
            const unsigned char *u=v+4-(pending-i)*c->token_bytes;
            for (size_t j=0;j<d/2;++j)
                a[j]=_mm256_add_pd(a[j],_mm256_mul_pd(values[u[j]],weights[i]));
        }
        pending=0;
        for (size_t j=0;j<d/2;++j) {
            const __m256d val=values[v[4+j]];
            a[j]=_mm256_add_pd(_mm256_mul_pd(a[j],o),_mm256_mul_pd(val,w));
        }
    }
    /* Unpack the two heads, then restore coordinate order [0,2,1,3]. */
    for (size_t j=0;j<d/2;j+=2) {
        const __m256d lo=_mm256_unpacklo_pd(a[j],a[j+1]);
        const __m256d hi=_mm256_unpackhi_pd(a[j],a[j+1]);
        _mm256_storeu_pd(acc+2*j,_mm256_permute4x64_pd(lo,0xd8));
        _mm256_storeu_pd(acc+d+2*j,_mm256_permute4x64_pd(hi,0xd8));
    }
    return 0;
}

/* In the structured path each key lookup serves both pairs of queries.
 * The lower lanes hold the centroid, the upper lanes the QJL sign.
 * Restore one lane per head after the last coordinate of each score. */
static TQ_AVX2 int tq_scan4_avx2(const nya_turboquant_cache *c,const unsigned char *p,
                               size_t rows,size_t n,double scale,const double *rq,
                               const double *sq,double *acc,double *den)
{
    const size_t d=c->width;
    /* XOR with negative zero flips only the sign bit for a negative QJL sign. */
    static const double flip[2]={-0.0,0.0};
    __m256d r[512],s[512],a[512];
    double maximum[TQ_TILE]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    __m256d keys[16];
    if (c->fast) {
        for (size_t j=0;j<d;++j) {
            r[j]=_mm256_setr_pd(rq[j],rq[d+j],sq[j],sq[d+j]);
            s[j]=_mm256_setr_pd(rq[2*d+j],n>3?rq[3*d+j]:0,sq[2*d+j],n>3?sq[3*d+j]:0);
            a[j]=_mm256_setzero_pd();
        }
        for (unsigned i=0;i<16;++i) {
            double k=c->key_book[i&7],sign=i<8?-1.0:1.0;
            keys[i]=_mm256_setr_pd(k,k,sign,sign);
        }
    } else {
        for (size_t j=0;j<d;++j) {
            r[j]=_mm256_setr_pd(rq[j],rq[d+j],n>2?rq[2*d+j]:0,n>3?rq[3*d+j]:0);
            s[j]=_mm256_setr_pd(sq[j],sq[d+j],n>2?sq[2*d+j]:0,n>3?sq[3*d+j]:0);
            a[j]=_mm256_setzero_pd();
        }
    }
    __m256d values[TQ_SCORE_ROWS][16];
    const unsigned char *packed[TQ_SCORE_ROWS];
    size_t pending=0;
    __m256d batch[TQ_SCORE_ROWS],correction_batch[TQ_SCORE_ROWS];
    for (size_t t=0;t<rows;++t) {
        const unsigned char *k=p+t*c->token_bytes,*v=k+c->key_bytes;
        __m256d dot=_mm256_setzero_pd(),correction=dot;
        if (c->fast) {
            const size_t lane=t%TQ_SCORE_ROWS;
            if (!lane) tq_fast_scores(c,k,rows-t,r,s,keys,batch,correction_batch);
            dot=batch[lane];correction=correction_batch[lane];
        } else {
            const unsigned char *codes=k+8,*signs=codes+3*d/8;
            for (size_t j=0;j<d;j+=8,codes+=3) {
                unsigned word=codes[0]|(unsigned)codes[1]<<8|(unsigned)codes[2]<<16;
                unsigned sign=signs[j/8];
                for (unsigned b=0;b<8;++b) {
                    const __m256d key=_mm256_broadcast_sd(c->key_book+(word&7));
                    const __m256d mask=_mm256_broadcast_sd(flip+(sign&1));
                    dot=_mm256_add_pd(dot,_mm256_mul_pd(r[j+b],key));
                    correction=_mm256_add_pd(correction,_mm256_xor_pd(s[j+b],mask));
                    word>>=3; sign>>=1;
                }
            }
        }
        double dots[TQ_TILE],corrections[TQ_TILE],old[TQ_TILE]={0},weight[TQ_TILE]={0};
        _mm256_storeu_pd(dots,dot);
        _mm256_storeu_pd(corrections,correction);
        const double kn=norm_at(k),rn=norm_at(k+4),vn=norm_at(v);
        for (size_t i=0;i<n;++i) {
            if (tq_weight(d,scale,dots[i],corrections[i],kn,rn,vn,maximum+i,den+i,old+i,weight+i))
                return -1;
        }
        const __m256d o=_mm256_loadu_pd(old),w=_mm256_loadu_pd(weight);
        if (!c->fast) {
            for (size_t j=0;j<d;j+=2) {
                const unsigned pair=v[4+j/2];
                const __m256d lo=_mm256_broadcast_sd(c->value_book+(pair&15));
                const __m256d hi=_mm256_broadcast_sd(c->value_book+(pair>>4));
                a[j]=_mm256_add_pd(_mm256_mul_pd(a[j],o),_mm256_mul_pd(lo,w));
                a[j+1]=_mm256_add_pd(_mm256_mul_pd(a[j+1],o),_mm256_mul_pd(hi,w));
            }
            continue;
        }
        /* Scale all 16 centroids once per row. Accumulate four rows
         * in a single pass when no head needs rescaling. Flush shorter
         * runs in order before applying a new maximum or at the tail. */
        const int unit=old[0]==1 && old[1]==1 && old[2]==1 && (n==3 || old[3]==1);
        for (size_t i=0;i<16;++i)
            values[pending][i]=_mm256_mul_pd(_mm256_broadcast_sd(c->value_book+i),w);
        packed[pending]=v+4;
        if (unit && rows-t+pending>=TQ_SCORE_ROWS) {
            if (++pending<TQ_SCORE_ROWS) continue;
            for (size_t j=0;j<d/2;++j) {
                __m256d lo=a[2*j],hi=a[2*j+1];
                for (size_t i=0;i<TQ_SCORE_ROWS;++i) {
                    const unsigned pair=packed[i][j];
                    lo=_mm256_add_pd(lo,values[i][pair&15]);
                    hi=_mm256_add_pd(hi,values[i][pair>>4]);
                }
                a[2*j]=lo;a[2*j+1]=hi;
            }
            pending=0;
            continue;
        }
        for (size_t i=0;i<=pending;++i) {
            const __m256d factor=i==pending?o:_mm256_set1_pd(1);
            for (size_t j=0;j<d/2;++j) {
                const unsigned pair=packed[i][j];
                a[2*j]=_mm256_add_pd(_mm256_mul_pd(a[2*j],factor),values[i][pair&15]);
                a[2*j+1]=_mm256_add_pd(_mm256_mul_pd(a[2*j+1],factor),values[i][pair>>4]);
            }
        }
        pending=0;
    }
    for (size_t j=0;j<d;++j) {
        double sums[TQ_TILE];
        _mm256_storeu_pd(sums,a[j]);
        for (size_t i=0;i<n;++i) acc[i*d+j]=sums[i];
    }
    return 0;
}
#endif

static int tq_scan(const nya_turboquant_cache *c,const unsigned char *p,size_t rows,
                   size_t n,double scale,const double *rq,const double *sq,double *acc,double *den)
{
    const size_t d=c->width;
#ifdef TQ_AVX2
    if (c->avx2 && c->bits==4 && !(d%8) && n>=2) {
        if (n==2) return tq_pair_avx2(c,p,rows,scale,rq,sq,acc,den);
        return tq_scan4_avx2(c,p,rows,n,scale,rq,sq,acc,den);
    }
#endif
    double maximum[TQ_TILE],key[512],signs[512],value[512];
    memset(acc,0,n*d*sizeof(*acc));
    for (size_t i=0;i<n;++i) maximum[i]=-INFINITY;
    for (size_t t=0;t<rows;++t) {
        const unsigned char *k=p+t*c->token_bytes,*v=k+c->key_bytes;
        tq_unpack_key(c,k+8,key,signs);
        tq_unpack(v+4,c->bits,c->value_book,value,d);
        const double kn=norm_at(k),rn=norm_at(k+4),vn=norm_at(v);
        for (size_t i=0;i<n;++i) {
            double dot=0,correction=0,old,w;
            for (size_t j=0;j<d;++j) {
                dot+=rq[i*d+j]*key[j];
                correction+=sq[i*d+j]*signs[j];
            }
            if (tq_weight(d,scale,dot,correction,kn,rn,vn,maximum+i,den+i,&old,&w)) return -1;
            double *a=acc+i*d;
            if (old==1) {
                for (size_t j=0;j<d;++j) a[j]+=w*value[j];
            } else {
                for (size_t j=0;j<d;++j) a[j]=a[j]*old+w*value[j];
            }
        }
    }
    return 0;
}

int nya_turboquant_attention_heads(const nya_turboquant_cache *c,const float *query,size_t heads,
                                  size_t pos,size_t window,float scale,float *out,size_t first_head,size_t count)
{
    if (!c || !query || !out || !heads || heads%c->heads || heads>SIZE_MAX/c->width/sizeof(float) ||
        first_head>heads || count>heads-first_head || pos>=c->length || !isfinite(scale)) return -1;
    const size_t d=c->width,first=window && pos>=window?pos-window+1:0;
    const size_t group=heads/c->heads,end=first_head+count;
    /* All heads share the transforms. Fill the dense tile even across KV
     * groups, then scan each group's own packed rows independently. */
    double x[TQ_TILE*512],rq[TQ_TILE*512],sq[TQ_TILE*512],acc[TQ_TILE*512];
    for (size_t h=first_head;h<end;) {
        const size_t n=end-h<TQ_TILE?end-h:TQ_TILE;
        double den[TQ_TILE]={0};
        for (size_t i=0;i<n*d;++i) {
            if (!isfinite(query[h*d+i])) return -1;
            x[i]=query[h*d+i];
        }
        tq_matvec_batch(c,c->rotation,x,rq,n);
        tq_matvec_batch(c,c->sketch,x,sq,n);
        for (size_t i=0;i<n;) {
            const size_t kv=(h+i)/group,left=group-(h+i)%group;
            const size_t run=left<n-i?left:n-i;
            const unsigned char *p=c->data+first*c->token_bytes+kv*(c->key_bytes+c->value_bytes);
            if (tq_scan(c,p,pos-first+1,run,scale,rq+i*d,sq+i*d,acc+i*d,den+i)) return -1;
            i+=run;
        }
        tq_matvec_transpose_batch(c,c->rotation,acc,x,n);
#ifdef TQ_AVX2
        if (c->avx2 && c->fast) {
            for (size_t i=0;i<n;++i)
                if (tq_finish_avx2(x+i*d,den[i],out+(h+i)*d,d)) return -1;
            h+=n;
            continue;
        }
#endif
        for (size_t i=0;i<n;++i) for (size_t j=0;j<d;++j) {
            const double sum=x[i*d+j]/den[i];
            if (!isfinite(sum) || fabs(sum)>(double)FLT_MAX) return -1;
            out[(h+i)*d+j]=(float)sum;
        }
        h+=n;
    }
    return 0;
}
int nya_turboquant_attention(nya_turboquant_cache *c,const float *query,size_t heads,size_t pos,size_t window,float scale,float *out)
{
    return nya_turboquant_attention_heads(c,query,heads,pos,window,scale,out,0,heads);
}
