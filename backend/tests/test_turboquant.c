#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "turboquant.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"TurboQuant line %d: %s\n",__LINE__,#x); return 1; } } while(0)

static int shape(size_t d,unsigned bits,int fast)
{
    const size_t tokens=7,kvheads=2,heads=4;
    float k[7*2*512],v[7*2*512],dk[7*2*512],dv[7*2*512],q[4*512],out[4*512+2];
    nya_turboquant_cache *c=(fast?nya_turboquant_create_fast:nya_turboquant_create)(d,kvheads,tokens,bits,617);
    CHECK(c);
    size_t dense=nya_turboquant_required_bytes(d,kvheads,tokens,bits);
    CHECK(nya_turboquant_bytes(c)==dense-(fast?2*(d*d-2*d)*sizeof(double):0));
    nya_turboquant_tables parameters=nya_turboquant_parameters(c);
    if (fast) CHECK(!parameters.rotation && !parameters.sketch && !parameters.key_book && !parameters.value_book);
    else CHECK(parameters.rotation && parameters.sketch && parameters.key_book && parameters.value_book);
    parameters=nya_turboquant_fast_parameters(c);
    if (fast) {
        CHECK(parameters.rotation && parameters.sketch && parameters.key_book && parameters.value_book);
        CHECK(nya_turboquant_fast_device_bytes(d,kvheads,tokens,bits)==
              tokens*nya_turboquant_token_bytes(c)+(4*d+24)*sizeof(double));
    } else CHECK(!parameters.rotation && !parameters.sketch && !parameters.key_book && !parameters.value_book);
    CHECK(nya_turboquant_token_bytes(c)<2*kvheads*d*sizeof(float));
    CHECK(nya_turboquant_bytes(c)>tokens*nya_turboquant_token_bytes(c));
    for (size_t i=0;i<tokens*kvheads*d;++i) {k[i]=sinf((float)i*0.123f);v[i]=cosf((float)i*0.231f);}
    for (size_t i=0;i<heads*d;++i) q[i]=sinf((float)i*0.37f);
    CHECK(nya_turboquant_store(c,1,k,v)==-1);
    CHECK(nya_turboquant_read(c,0,dk,dv)==-1);
    for (size_t t=0;t<tokens;++t) {
        CHECK(!nya_turboquant_store(c,t,k+t*kvheads*d,v+t*kvheads*d));
        CHECK(!nya_turboquant_read(c,t,dk+t*kvheads*d,dv+t*kvheads*d));
    }
    /* Borrowing shares the immutable transforms, never the owner's tokens. */
    nya_turboquant_cache *shared=nya_turboquant_from_tables(c,kvheads,1);
    CHECK(shared && !nya_turboquant_from_tables(shared,1,1));
    CHECK(!nya_turboquant_from_tables(c,0,1) && !nya_turboquant_from_tables(NULL,1,1));
    CHECK(nya_turboquant_parameters(shared).rotation==nya_turboquant_parameters(c).rotation);
    float sk[1024],sv[1024];
    CHECK(nya_turboquant_read(shared,0,sk,sv)==-1);
    CHECK(!nya_turboquant_store(shared,0,k+2*d,v+2*d));
    CHECK(!nya_turboquant_read(shared,0,sk,sv));
    CHECK(!memcmp(sk,dk+2*d,2*d*sizeof(float)) && !memcmp(sv,dv+2*d,2*d*sizeof(float)));
    nya_turboquant_free(shared);
    CHECK(!nya_turboquant_read(c,0,sk,sv));
    CHECK(!memcmp(sk,dk,2*d*sizeof(float)) && !memcmp(sv,dv,2*d*sizeof(float)));
    double err=0,norm=0;
    for (size_t i=0;i<tokens*kvheads*d;++i) {double delta=(double)v[i]-dv[i];err+=delta*delta;norm+=(double)v[i]*v[i];}
    double bound=bits==2?0.19:bits==3?0.06:0.02;
    CHECK(err/norm<bound);
    printf("width=%zu bits=%u value_relative_mse=%.9g bytes/token=%zu fast=%d\n",d,bits,err/norm,nya_turboquant_token_bytes(c),fast);
    for (size_t window=0;window<8;window+=3) {
        const size_t pos=6,first=window?pos-window+1:0;
        out[0]=out[heads*d+1]=12345;
        CHECK(!nya_turboquant_attention(c,q,heads,pos,window,0.25f,out+1));
        CHECK(out[0]==12345 && out[heads*d+1]==12345);
        for (size_t h=0;h<heads;++h) {
            double scores[7],maximum=-INFINITY,den=0;
            for (size_t t=first;t<=pos;++t) {
                double dot=0;for (size_t j=0;j<d;++j) dot+=(double)q[h*d+j]*dk[(t*kvheads+h/2)*d+j];
                scores[t]=dot*0.25;maximum=fmax(maximum,scores[t]);
            }
            for (size_t t=first;t<=pos;++t) {scores[t]=exp(scores[t]-maximum);den+=scores[t];}
            for (size_t j=0;j<d;++j) {
                double expected=0;
                for (size_t t=first;t<=pos;++t) expected+=scores[t]/den*dv[(t*kvheads+h/2)*d+j];
                CHECK(fabs((double)out[1+h*d+j]-expected)<2e-6*(1+fabs(expected)));
            }
        }
    }
    /* Failed overwrite is atomic, including a bad final head. */
    float save=k[2*d-1];k[2*d-1]=NAN;
    CHECK(nya_turboquant_store(c,0,k,v)==-1);k[2*d-1]=save;
    float rk[1024],rv[1024];CHECK(!nya_turboquant_read(c,0,rk,rv));
    CHECK(!memcmp(rk,dk,2*d*sizeof(float)) && !memcmp(rv,dv,2*d*sizeof(float)));
    CHECK(nya_turboquant_store(c,tokens,k,v)==-1);
    CHECK(nya_turboquant_attention(c,q,3,0,0,1,out)==-1);
    CHECK(nya_turboquant_attention(c,q,4,tokens,0,1,out)==-1);
    CHECK(nya_turboquant_attention(c,q,4,0,0,NAN,out)==-1);
    q[0]=INFINITY;CHECK(nya_turboquant_attention(c,q,4,0,0,1,out)==-1);
    /* Zero and signed zero must remain exactly zero despite nonzero centroids. */
    memset(k,0,2*d*sizeof(float));memset(v,0,2*d*sizeof(float));
    CHECK(!nya_turboquant_store(c,0,k,v));CHECK(!nya_turboquant_read(c,0,rk,rv));
    for (size_t j=0;j<2*d;++j) CHECK(rk[j]==0 && rv[j]==0);
    nya_turboquant_free(c);return 0;
}

/* A graph stores its whole verification batch before the first causal
 * query. Replay an overlap and a rejected suffix against tokenwise stores.
 * Seven queries per KV head exercise full tiles and split head groups. */
static int graph_tasks(unsigned bits,int fast)
{
    enum { d=64,kv=2,heads=14,rows=9,ks=kv*d,qs=heads*d };
    float k[rows*ks]={0},v[rows*ks]={0},q[qs],expected[qs],actual[qs];
    nya_turboquant_cache *ref=(fast?nya_turboquant_create_fast:nya_turboquant_create)(d,kv,rows,bits,19);
    nya_turboquant_cache *c=(fast?nya_turboquant_create_fast:nya_turboquant_create)(d,kv,rows,bits,19);
    CHECK(ref && c);
    const size_t first[]={0,3,5},length[]={6,6,1},workers[]={3,4,5};
    CHECK(nya_turboquant_store_task(c,1,1,k,v,0,1)==-1);
    CHECK(nya_turboquant_store_task(c,0,rows+1,k,v,0,1)==-1);
    CHECK(nya_turboquant_store_task(c,0,1,k,v,1,1)==-1);
    for (size_t b=0;b<3;++b) {
        const size_t tasks=workers[b];
        for (size_t i=0;i<length[b]*ks;++i) {
            k[i]=sinf((float)(i+b)*0.13f);v[i]=cosf((float)(i+2*b)*0.23f);
        }
        /* Workers may finish before the one that tracks the logical length. */
        for (size_t i=tasks;i>0;--i)
            CHECK(!nya_turboquant_store_task(c,first[b],length[b],k,v,i-1,tasks));
        for (size_t row=0;row<length[b];++row) {
            const size_t pos=first[b]+row,window=row%2?3:0;
            for (size_t i=0;i<qs;++i) q[i]=sinf((float)(i+pos)*0.37f);
            CHECK(!nya_turboquant_store(ref,pos,k+row*ks,v+row*ks));
            CHECK(!nya_turboquant_attention(ref,q,heads,pos,window,0.25f,expected));
            memset(actual,0,sizeof(actual));
            for (size_t task=0;task<tasks;++task) {
                const size_t start=heads*task/tasks,end=heads*(task+1)/tasks;
                CHECK(!nya_turboquant_attention_heads(c,q,heads,pos,window,0.25f,actual,start,end-start));
            }
            CHECK(!memcmp(actual,expected,sizeof(actual)));
        }
    }
    CHECK(nya_turboquant_attention_heads(c,q,heads,0,0,1,actual,heads-1,2)==-1);
    CHECK(nya_turboquant_attention_heads(c,q,heads,0,0,1,actual,0,SIZE_MAX)==-1);
    nya_turboquant_free(c);nya_turboquant_free(ref);return 0;
}

/* Gemma 4 26B local (GQA 2) and global (GQA 8) shapes. A single head
 * uses the generic packed scan. Full tiles must produce the same floats
 * across KV boundaries, through max changes and sliding-window cutoffs. */
static int gemma26_attention(size_t d,size_t kv,int fast)
{
    enum { heads=16 };
    const size_t rows=fast?184:17;
    float k[8*256],v[8*256],q[heads*512],expected[heads*512],actual[heads*512];
    nya_turboquant_cache *c=(fast?nya_turboquant_create_fast:nya_turboquant_create)(d,kv,rows,4,12345);
    CHECK(c && kv*d<=8*256 && d<=512);
    for (size_t t=0;t<rows;++t) {
        for (size_t i=0;i<kv*d;++i) {
            k[i]=sinf((float)i*0.151f+(float)t*0.83f);
            v[i]=cosf((float)i*0.257f+(float)t*0.41f);
        }
        CHECK(!nya_turboquant_store(c,t,k,v));
    }
    for (size_t i=0;i<heads*d;++i) q[i]=sinf((float)i*0.153f);
    /* Exercise each incomplete four-row score block as well as the full
     * 55+129-token benchmark length. Single-head reads use scalar unpack. */
    const size_t windows[]={0,7,1,2,3,4,55};
    for (size_t w=0;w<sizeof(windows)/sizeof(windows[0]);++w) {
        for (size_t h=0;h<heads;++h)
            CHECK(!nya_turboquant_attention_heads(c,q,heads,rows-1,windows[w],0.125f,expected,h,1));
        CHECK(!nya_turboquant_attention(c,q,heads,rows-1,windows[w],0.125f,actual));
        CHECK(!memcmp(actual,expected,heads*d*sizeof(float)));
    }
    nya_turboquant_free(c);return 0;
}

/* Cache creation snapshots the selected ISA. Borrow the same transforms
 * for a scalar control so the check includes encoding, both directions of
 * the structured transform, QJL signs and final float conversion. */
static int structured_isa_parity(size_t d)
{
    enum { rows=11,heads=4 };
    float k[512],v[512],q[heads*512],a[heads*512],b[heads*512];
    nya_turboquant_cache *c=nya_turboquant_create_fast(d,1,rows,4,881);
    CHECK(c);
    const char *isa=getenv("NYA_CPU_ISA");
    char *saved=isa?malloc(strlen(isa)+1):NULL;
    if (isa) { CHECK(saved);memcpy(saved,isa,strlen(isa)+1); }
#ifdef _WIN32
    CHECK(!_putenv_s("NYA_CPU_ISA","scalar"));
#else
    CHECK(!setenv("NYA_CPU_ISA","scalar",1));
#endif
    nya_turboquant_cache *ref=nya_turboquant_from_tables(c,1,rows);
    const size_t kv=d==256?8:2;
    nya_turboquant_cache *serial=nya_turboquant_from_tables(c,kv,2);
#ifdef _WIN32
    CHECK(!_putenv_s("NYA_CPU_ISA",saved?saved:""));
#else
    CHECK(!(saved?setenv("NYA_CPU_ISA",saved,1):unsetenv("NYA_CPU_ISA")));
#endif
    free(saved);
    CHECK(ref && serial);
    for (size_t t=0;t<rows;++t) {
        for (size_t j=0;j<d;++j) {
            k[j]=t%3?sinf((float)(t*d+j)*0.109f):-0.0f;
            v[j]=t%5?cosf((float)(t*d+j)*0.173f):0.0f;
        }
        CHECK(!nya_turboquant_store(c,t,k,v));
        CHECK(!nya_turboquant_store(ref,t,k,v));
        CHECK(!nya_turboquant_read(c,t,a,a+d));
        CHECK(!nya_turboquant_read(ref,t,b,b+d));
        CHECK(!memcmp(a,b,2*d*sizeof(float)));
        for (size_t j=0;j<heads*d;++j) q[j]=cosf((float)(j+7*t)*0.207f);
        for (size_t n=1;n<=heads;++n) {
            CHECK(!nya_turboquant_attention(c,q,n,t,0,0.125f,a));
            CHECK(!nya_turboquant_attention(ref,q,n,t,0,0.125f,b));
            CHECK(!memcmp(a,b,n*d*sizeof(float)));
        }
    }
    /* Four graph workers write the assistant row and the two-row
     * verification batch. Compare each head to scalar tokenwise writes,
     * including mixed key/value tiles, unaligned inputs and zero norms. */
    nya_turboquant_cache *parallel=nya_turboquant_from_tables(c,kv,2);
    CHECK(parallel);
    const size_t stride=kv*d;
    float keys[2*2048+1],values[2*2048+1],got[2*2048],want[2*2048];
    CHECK(stride<=2048);
    for (size_t n=1;n<=2;++n) {
        for (size_t j=0;j<n*stride;++j) {
            keys[1+j]=j/d==n?0:sinf((float)(n+j)*0.23f);
            values[1+j]=j<d?-0.0f:cosf((float)(2*n+j)*0.07f);
        }
        for (size_t lane=4;lane>0;--lane)
            CHECK(!nya_turboquant_store_task(parallel,0,n,keys+1,values+1,lane-1,4));
        for (size_t t=0;t<n;++t) {
            CHECK(!nya_turboquant_store(serial,t,keys+1+t*stride,values+1+t*stride));
            CHECK(!nya_turboquant_read(serial,t,want,want+stride));
            CHECK(!nya_turboquant_read(parallel,t,got,got+stride));
            CHECK(!memcmp(got,want,2*stride*sizeof(float)));
        }
    }
    /* A bad value in the final vector must not partially replace row 1. */
    values[2*stride]=NAN;
    CHECK(nya_turboquant_store(parallel,1,keys+1+stride,values+1+stride)==-1);
    values[2*stride]=INFINITY;
    CHECK(nya_turboquant_store(parallel,1,keys+1+stride,values+1+stride)==-1);
    values[2*stride]=values[2*stride-1]=FLT_MAX;
    CHECK(nya_turboquant_store(parallel,1,keys+1+stride,values+1+stride)==-1);
    CHECK(!nya_turboquant_read(parallel,1,got,got+stride));
    CHECK(!memcmp(got,want,2*stride*sizeof(float)));
    nya_turboquant_free(parallel);nya_turboquant_free(serial);
    nya_turboquant_free(ref);nya_turboquant_free(c);
    return 0;
}

/* The one nonzero key changes some heads' maxima while zero queries
 * keep theirs. Interrupt every partial batch of value updates, varying
 * the suffix to exercise all eight score tail lengths. */
static int structured_rescale(void)
{
    enum { d=256,rows=18 };
    float k[d]={0},v[d],q[4*d]={0},expected[4*d],actual[4*d];
    nya_turboquant_cache *c=nya_turboquant_create_fast(d,1,rows,4,617);
    CHECK(c);
    for (size_t j=0;j<d;++j) {
        q[j]=sinf((float)j*0.19f);
        q[d+j]=-q[j];
    }
    for (size_t t=0;t<rows;++t) {
        for (size_t j=0;j<d;++j) v[j]=cosf((float)(j+17*t)*0.37f);
        CHECK(!nya_turboquant_store(c,t,t==5?q:k,v));
    }
    for (size_t heads=2;heads<=4;++heads)
        for (size_t first=0;first<4;++first) for (size_t pos=10;pos<rows;++pos) {
            const size_t window=pos-first+1;
            for (size_t h=0;h<heads;++h)
                CHECK(!nya_turboquant_attention_heads(c,q,heads,pos,window,0.01f,expected,h,1));
            CHECK(!nya_turboquant_attention(c,q,heads,pos,window,0.01f,actual));
            CHECK(!memcmp(actual,expected,heads*d*sizeof(float)));
        }
    nya_turboquant_free(c);
    return 0;
}

static int qjl_seeds(int fast)
{
    /* QJL expectation is across independently seeded sketches, not across the
     * coordinates of a single fixed cache. This detects omitted residual scale,
     * incorrect transpose and biased MSE-only key reconstruction. */
    double sum=0,squares=0;float x[32],v[32],k[32],rv[32];
    for (unsigned j=0;j<32;++j) x[j]=v[j]=(j==0?1.0f:0.0f);
    const unsigned samples=fast?64:256;
    for (uint64_t seed=0;seed<samples;++seed) {
        nya_turboquant_cache *c=fast?nya_turboquant_create_fast(32,1,1,4,seed):nya_turboquant_create(32,1,1,2,seed);
        CHECK(c);
        CHECK(!nya_turboquant_store(c,0,x,v));CHECK(!nya_turboquant_read(c,0,k,rv));
        sum+=k[0];squares+=(double)k[0]*k[0];nya_turboquant_free(c);
    }
    double mean=sum/samples,variance=squares/samples-mean*mean;
    printf("QJL mean %.9g variance %.9g fast=%d\n",mean,variance,fast);
    CHECK(fabs(mean-1)<0.025 && variance<0.04);
    return 0;
}

int main(void)
{
    CHECK(!nya_turboquant_create(0,1,1,3,1));CHECK(!nya_turboquant_create(513,1,1,3,1));
    CHECK(!nya_turboquant_create(64,SIZE_MAX,1,3,1));CHECK(!nya_turboquant_create(64,1,SIZE_MAX,3,1));
    CHECK(!nya_turboquant_create(64,1,1,1,1));CHECK(!nya_turboquant_create(64,0,1,3,1));
    nya_turboquant_free(NULL);
    CHECK(!nya_turboquant_create_fast(63,1,1,4,1));
    CHECK(!nya_turboquant_create_fast(64,1,1,3,1));
    CHECK(!nya_turboquant_create_fast(64,1,1,2,1));
    CHECK(!nya_turboquant_fast_device_bytes(63,1,1,4));
    CHECK(!nya_turboquant_fast_device_bytes(256,8,1,3));
    CHECK(!nya_turboquant_fast_device_bytes(512,2,SIZE_MAX,4));
    CHECK(!nya_turboquant_fast_device_bytes(512,SIZE_MAX,1,4));
    CHECK(!nya_turboquant_cuda_fast_enabled(48,4));
    CHECK(!nya_turboquant_cuda_fast_enabled(256,3));
    for (int fast=0;fast<=1;++fast) {
        CHECK(!gemma26_attention(256,8,fast));CHECK(!gemma26_attention(512,2,fast));
        CHECK(!qjl_seeds(fast));
    }
    for (unsigned bits=2;bits<=4;++bits) {
        CHECK(!graph_tasks(bits,0));
        CHECK(!shape(32,bits,0));CHECK(!shape(63,bits,0));CHECK(!shape(128,bits,0));CHECK(!shape(512,bits,0));
    }
    CHECK(!graph_tasks(4,1));
    CHECK(!structured_rescale());
    for (size_t d=32;d<=512;d*=2) {
        CHECK(!shape(d,4,1));
        CHECK(!structured_isa_parity(d));
    }
    return 0;
}
