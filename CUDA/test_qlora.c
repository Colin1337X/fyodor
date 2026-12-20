/* Small deterministic native CUDA fixture. No model files or Python runtime.
   Link with nya-engine, include backend/core and backend/include. */
#include "llm_internal.h"
#include "training.h"
#include "training_device.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"QLoRA line %d: %s (%s)\n",__LINE__,#x,nya_train_device_error(d)); return 1; } } while (0)

static float bf16(float value)
{
    uint32_t bits;
    memcpy(&bits,&value,4);
    bits=(bits+0x7fffu+((bits>>16)&1u))&0xffff0000u;
    memcpy(&value,&bits,4);
    return value;
}
static int compare(nya_train_device *d, nya_train_buffer output, const double *expected, size_t n)
{
    float *actual=malloc(n*4);
    CHECK(actual && !nya_train_device_read(d,output,0,actual,n*4));
    for (size_t i=0;i<n;++i) {
        if (!isfinite(actual[i]) || fabs(actual[i]-expected[i])>0.0005*(1+fabs(expected[i]))) {
            fprintf(stderr,"Mismatch at %zu: got %.9g, expected %.9g\n",i,(double)actual[i],expected[i]);
            free(actual); return 1;
        }
    }
    free(actual);
    return 0;
}
static int matrix(nya_train_device *d, unsigned type, size_t r, size_t k, int resident)
{
    size_t n=7, bytes=r*k;
    size_t unit=type==12?144:type==14?210:type==2?18:4;
    bytes=bytes/(type==2?32:type?256:1)*unit;
    unsigned char *w=malloc(bytes);
    float *x=malloc(n*k*4), *dy=malloc(n*r*4);
    double *y=calloc(n*r,sizeof(double)), *dx=calloc(n*k,sizeof(double));
    double *dw=type?NULL:calloc(r*k,sizeof(double));
    CHECK(w && x && dy && y && dx && (type || dw));
    for (size_t i=0;i<n*k;++i) x[i]=(float)((int)(i%31)-15)/19;
    for (size_t i=0;i<n*r;++i) dy[i]=(float)((int)(i%41)-20)/23;
    if (!type) {
        for (size_t i=0;i<r*k;++i) ((float *)w)[i]=(float)((int)(i%27)-12)/13;
    } else {
        for (size_t i=0;i<bytes;++i) w[i]=(unsigned char)((i*71+13)%251);
        for (size_t start=0;start<bytes;start+=unit) {
            size_t pos=start+(type==14?208:0);
            w[pos]=71; w[pos+1]=0x0d;
            if (type==12) { w[pos+2]=59; w[pos+3]=0x10; }
        }
    }
    nya_llm_tensor tensor={0};
    tensor.data=w; tensor.type=type;
    for (size_t i=0;i<r;++i) for (size_t j=0;j<k;++j) {
        float v=nya_llm_tensor_value(&tensor,i*k+j);
        for (size_t row=0;row<n;++row) {
            float a=x[row*k+j], b=dy[row*r+i];
            if (type) { v=bf16(v); a=bf16(a); b=bf16(b); }
            y[row*r+i]+=(double)a*v;
            dx[row*k+j]+=2*(double)b*v;
            if (dw) dw[i*k+j]+=2*(double)a*b;
        }
    }
    nya_train_device_stats before,after;
    nya_train_device_get_stats(d,&before);
    nya_train_buffer weight=type?nya_train_device_frozen(d,w,bytes,resident):nya_train_device_alloc(d,bytes);
    CHECK(weight);
    if (type) CHECK(nya_train_device_zero(d,weight));
    else CHECK(!nya_train_device_write(d,weight,0,w,bytes));
    memset(w,0,bytes);
    free(w);
    nya_train_scope scope=nya_train_device_scratch_begin(d);
    CHECK(scope);
    nya_train_buffer bx=nya_train_device_alloc(d,n*k*4), by=nya_train_device_alloc(d,n*r*4);
    nya_train_buffer bdx=nya_train_device_alloc(d,n*k*4), bdy=nya_train_device_alloc(d,n*r*4);
    nya_train_buffer bdw=type?0:nya_train_device_alloc(d,r*k*4);
    CHECK(bx && by && bdx && bdy && (type || bdw));
    CHECK(!nya_train_device_write(d,bx,0,x,n*k*4) && !nya_train_device_write(d,bdy,0,dy,n*r*4));
    CHECK(!nya_train_device_linear(d,by,weight,type,r,k,bx,n));
    for (unsigned pass=0;pass<2;++pass) {
        CHECK(!nya_train_device_linear_dx(d,bdx,weight,type,r,k,bdy,n));
        if (!type) CHECK(!nya_train_device_linear_dw(d,bdw,bx,bdy,r,k,n));
    }
    CHECK(!compare(d,by,y,n*r) && !compare(d,bdx,dx,n*k));
    if (!type) CHECK(!compare(d,bdw,dw,r*k));
    nya_train_device_get_stats(d,&after);
    if (type) {
        CHECK(after.frozen_gemms>=before.frozen_gemms+3);
        CHECK(after.frozen_device_bytes==before.frozen_device_bytes+(resident?bytes:0));
        CHECK(after.frozen_host_bytes==before.frozen_host_bytes+(resident?0:bytes));
        CHECK(after.frozen_streamed_bytes==before.frozen_streamed_bytes+(resident?0:3*bytes));
    }
    CHECK(!nya_train_device_scratch_end(d,scope));
    free(x); free(dy); free(y); free(dx); free(dw);
    printf("type=%u rows=%zu cols=%zu %s forward and accumulated gradients passed\n",
        type,r,k,type?(resident?"GPU-resident":"CPU-offloaded"):"FP32 adapter");
    return 0;
}

/* Check the batched QLoRA path against the native CPU graph. In particular
   each shared K/V head gets contributions from all of its query heads. */
static int attention(nya_train_device *d,size_t n,size_t heads,size_t kv,size_t dim,size_t window,int grouped)
{
    size_t nq=n*heads*dim, nk=n*kv*dim, counts[3]={nq,nk,nk};
    float *values=malloc(nq*4), *seed=malloc(nq*4), *actual=malloc((nq+1)*4);
    uint32_t *groups=malloc(n*4);
    nya_train_scope scope=nya_train_device_scratch_begin(d);
    nya_train_graph *graph=nya_train_graph_create(64*1024*1024);
    CHECK(values && seed && actual && groups && scope && graph);
    nya_train_parameter *parameters[3];
    nya_train_buffer inputs[3],gradients[3];
    for (size_t a=0;a<3;++a) {
        for (size_t j=0;j<counts[a];++j) {
            values[j]=(float)((int)((j*7+a*3)%37)-18)/16;
            actual[j]=0.125f;
        }
        actual[counts[a]]=12345;
        parameters[a]=nya_train_parameter_create(n,counts[a]/n,values);
        inputs[a]=nya_train_device_alloc(d,counts[a]*4);
        gradients[a]=nya_train_device_alloc(d,(counts[a]+1)*4);
        CHECK(parameters[a] && inputs[a] && gradients[a]);
        CHECK(!nya_train_device_write(d,inputs[a],0,values,counts[a]*4));
        CHECK(!nya_train_device_write(d,gradients[a],0,actual,(counts[a]+1)*4));
    }
    for (size_t j=0;j<nq;++j) seed[j]=(float)((int)(j%19)-9)/16;
    for (size_t j=0;j<n;++j) groups[j]=j%5?(uint32_t)(j/3+1):0;
    float scale=0.7f;
    nya_train_tensor *out=nya_train_attention(nya_train_leaf(graph,parameters[0]),
        nya_train_leaf(graph,parameters[1]),nya_train_leaf(graph,parameters[2]),
        heads,kv,dim,scale,window,grouped?groups:NULL);
    CHECK(out);
    CHECK(!nya_train_backward(nya_train_linear(nya_train_reshape(out,1,nq),nya_train_input(graph,1,nq,seed))));
    nya_train_buffer y=nya_train_device_alloc(d,nq*4),dy=nya_train_device_alloc(d,nq*4);
    nya_train_buffer state=nya_train_device_alloc(d,n*heads*16);
    nya_train_buffer workspace=nya_train_device_alloc(d,nya_train_attention_workspace_bytes(n,heads));
    nya_train_buffer bg=grouped?nya_train_device_alloc(d,n*4):0;
    CHECK(y && dy && state && workspace && !nya_train_device_write(d,dy,0,seed,nq*4));
    if (grouped) CHECK(bg && !nya_train_device_write(d,bg,0,groups,n*4));
    nya_train_attention_desc desc={{inputs[0],n,heads*dim},{inputs[1],n,kv*dim},{inputs[2],n,kv*dim},
        heads,kv,dim,window,scale,bg};
    nya_train_device_stats before,after;
    nya_train_device_get_stats(d,&before);
    CHECK(!nya_train_device_attention(d,y,state,desc));
    CHECK(!nya_train_device_attention_backward(d,gradients[0],gradients[1],gradients[2],state,dy,workspace,desc));
    nya_train_device_get_stats(d,&after);
    /* Two softmaxes and seven GEMMs per query group. A silent fallback
       would otherwise pass all numerical checks. */
    const char *flag=getenv("NYA_TRAIN_QLORA_ATTENTION");
    int fast=!flag || strcmp(flag,"0");
    size_t launches=fast?2+7*(heads/kv):1+3*((n+15)/16);
    CHECK(after.kernel_launches-before.kernel_launches==launches);
    CHECK(after.uploads==before.uploads && after.downloads==before.downloads &&
        after.synchronizations==before.synchronizations && after.used_bytes==before.used_bytes);
    for (size_t a=0;a<4;++a) {
        size_t count=a?counts[a-1]:nq;
        const float *reference=a?nya_train_parameter_gradient(parameters[a-1]):nya_train_data(out);
        CHECK(!nya_train_device_read(d,a?gradients[a-1]:y,0,actual,(count+(a!=0))*4));
        if (a) CHECK(actual[count]==12345);
        for (size_t j=0;j<count;++j) {
            double expected=reference[j]+(a?0.125:0);
            if (!isfinite(actual[j]) || fabs(expected-actual[j])>2e-4*(1+fabs(expected))) {
                fprintf(stderr,"attention n=%zu dim=%zu tensor=%zu at %zu: got %.9g expected %.9g\n",
                    n,dim,a,j,(double)actual[j],expected);
                return 1;
            }
        }
    }
    nya_train_graph_free(graph);
    for (size_t a=0;a<3;++a) nya_train_parameter_free(parameters[a]);
    free(values); free(seed); free(actual); free(groups);
    CHECK(!nya_train_device_scratch_end(d,scope));
    printf("attention %s tokens=%zu heads=%zu kv=%zu dim=%zu window=%zu groups=%d passed\n",
        fast?"batched":"tiled",n,heads,kv,dim,window,grouped);
    return 0;
}
/* The session creates AdamW before binding frozen matrices. Its stage may
   overlap a closed graph, never live scratch or a later persistent buffer. */
static int optimizer_reuse(nya_train_device *d)
{
    const size_t count=2049,bytes=count*4;
    nya_train_adamw_tensor p={nya_train_device_alloc(d,bytes),nya_train_device_alloc(d,bytes),
        nya_train_device_alloc(d,bytes),nya_train_device_alloc(d,bytes),count};
    nya_train_buffer step=nya_train_device_alloc(d,8),status=nya_train_device_alloc(d,4),norm=nya_train_device_alloc(d,8);
    nya_train_device_stats before,after;
    nya_train_device_get_stats(d,&before);
    nya_train_optimizer_plan plan=nya_train_device_adamw_plan(d,&p,1);
    CHECK(plan && step && status && norm);
    nya_train_device_get_stats(d,&after);
    CHECK(after.used_bytes==((before.used_bytes+255)&~(size_t)255)+nya_train_adamw_plan_bytes(&p,1)-3*bytes);
    nya_train_buffer guard=nya_train_device_alloc(d,1);
    unsigned char sentinel=197;
    float one=1;
    CHECK(guard && !nya_train_device_write(d,guard,0,&sentinel,1));
    CHECK(!nya_train_device_write(d,p.gradient,0,&one,4));
    nya_train_adamw_config config={0.05f,0,0.5f,1e-8f,0,0};
    nya_train_device_get_stats(d,&before);
    size_t room=before.capacity_bytes-((before.used_bytes+255)&~(size_t)255);
    CHECK(room>3*bytes && !nya_train_device_alloc(d,room));
    nya_train_scope scope=nya_train_device_scratch_begin(d);
    CHECK(scope && nya_train_device_alloc(d,room));
    nya_train_device_get_stats(d,&before);
    CHECK(nya_train_device_adamw(d,plan,config,step,status,norm,17));
    nya_train_device_get_stats(d,&after);
    CHECK(!after.failed && after.kernel_launches==before.kernel_launches);
    CHECK(!nya_train_device_scratch_end(d,scope));
    nya_train_device_get_stats(d,&before);
    CHECK(!nya_train_device_adamw(d,plan,config,step,status,norm,17));
    nya_train_device_get_stats(d,&after);
    CHECK(after.used_bytes==before.used_bytes && after.buffers==before.buffers &&
          after.kernel_launches==before.kernel_launches+5 && after.uploads==before.uploads &&
          after.downloads==before.downloads && after.synchronizations==before.synchronizations);
    float first=0,actual=0,invalid=-1;
    CHECK(!nya_train_device_read(d,p.values,0,&first,4) && fabs(first+0.05)<1e-6);
    /* Reject the second chunk after a successful step. Stale staged values
       and partial results must not update even the first element. */
    CHECK(!nya_train_device_write(d,p.variance,bytes-4,&invalid,4));
    CHECK(!nya_train_device_adamw(d,plan,config,step,status,norm,17));
    uint64_t completed=0;
    uint32_t tag=0;
    CHECK(!nya_train_device_read(d,status,0,&tag,4) && tag==17);
    CHECK(!nya_train_device_read(d,step,0,&completed,8) && completed==1);
    CHECK(!nya_train_device_read(d,p.values,0,&actual,4) && actual==first);
    CHECK(!nya_train_device_read(d,guard,0,&sentinel,1) && sentinel==197);
    return 0;
}

/* A packed tied head owns its raw logits. Compare its in-place derivative
   to separate softcap and loss kernels with ordinary accumulating gradients. */
static int terminal_loss(nya_train_device *d)
{
    enum { rows=5, cols=521, n=rows*cols };
    const double cap=30;
    const float seed=-0.375f, sentinel=12345;
    float input[n+1], expected[n], actual[n+1];
    unsigned char mask[rows]={1,0,255,2,0};
    for (size_t i=0;i<n;++i) input[i]=(float)((int)(i%79)-39)/4;
    /* Span multiple 256-thread iterations, including a partial tail.
       Saturation gives zero derivative even for an extremely unlikely label. */
    input[0]=1e30f; input[cols-1]=-1e30f; input[n]=sentinel;
    for (size_t j=0;j<cols;++j) input[4*cols+j]=1e20f;
    for (int masked=0;masked<2;++masked) for (int mode=0;mode<2;++mode) {
        nya_train_loss_op op=mode?NYA_TRAIN_LOSS_LOGPROB:NYA_TRAIN_LOSS_CE;
        uint32_t labels[rows]={cols-1,masked?UINT32_MAX:256u,0,257,cols-2};
        nya_train_scope scope=nya_train_device_scratch_begin(d);
        CHECK(scope);
        size_t state_bytes=nya_train_loss_state_bytes(rows);
        nya_train_buffer raw=nya_train_device_alloc(d,sizeof(input)),capped=nya_train_device_alloc(d,sizeof(expected));
        nya_train_buffer dc=nya_train_device_alloc(d,sizeof(expected)),dx=nya_train_device_alloc(d,sizeof(expected));
        nya_train_buffer state=nya_train_device_alloc(d,state_bytes),refstate=nya_train_device_alloc(d,state_bytes);
        nya_train_buffer y=nya_train_device_alloc(d,4),refy=nya_train_device_alloc(d,4),dy=nya_train_device_alloc(d,4);
        nya_train_buffer ids=nya_train_device_alloc(d,sizeof(labels)),m=masked?nya_train_device_alloc(d,sizeof(mask)):0;
        CHECK(raw && capped && dc && dx && state && refstate && y && refy && dy && ids);
        CHECK(!nya_train_device_write(d,raw,0,input,sizeof(input)));
        CHECK(!nya_train_device_write(d,dy,0,&seed,4) && !nya_train_device_write(d,ids,0,labels,sizeof(labels)));
        if (masked) CHECK(m && !nya_train_device_write(d,m,0,mask,sizeof(mask)));
        nya_train_view x={raw,rows,cols},c={capped,rows,cols};
        CHECK(!nya_train_device_unary(d,capped,raw,n,NYA_TRAIN_UNARY_SOFTCAP,cap));
        CHECK(!nya_train_device_loss(d,refy,refstate,c,ids,m,op));
        CHECK(!nya_train_device_loss_backward(d,dc,refstate,c,ids,m,dy));
        CHECK(!nya_train_device_unary_backward(d,dx,raw,dc,n,NYA_TRAIN_UNARY_SOFTCAP,cap));
        CHECK(!nya_train_device_read(d,dx,0,expected,sizeof(expected)));
        /* Ordinary backward accumulates into existing buffers. The second
           loss call gives 2*dC, which adds another 2*dX to the first dX. */
        CHECK(!nya_train_device_loss_backward(d,dc,refstate,c,ids,m,dy));
        CHECK(!nya_train_device_unary_backward(d,dx,raw,dc,n,NYA_TRAIN_UNARY_SOFTCAP,cap));
        CHECK(!nya_train_device_read(d,dx,0,actual,sizeof(expected)));
        for (size_t i=0;i<n;++i) CHECK(fabs(actual[i]-3.0*expected[i])<=1e-6*(1+fabs(expected[i])));
        CHECK(fabs(expected[2*cols])>0.01);
        /* Only the private backward call can overwrite its own logits. */
        CHECK(nya_train_device_loss_backward(d,capped,refstate,c,ids,m,dy));
        CHECK(nya_train_device_terminal_loss(d,raw,state,x,ids,m,0,op,cap));
        CHECK(nya_train_device_terminal_loss(d,dx,state,x,ids,m,dy,op,cap));
        CHECK(nya_train_device_terminal_loss(d,y,state,x,ids,m,0,op,0));
        CHECK(nya_train_device_terminal_loss(d,y,state,x,ids,m,0,op,INFINITY));
        nya_train_device_stats before,after;
        nya_train_device_get_stats(d,&before);
        CHECK(!nya_train_device_terminal_loss(d,y,state,x,ids,m,0,op,cap));
        CHECK(!nya_train_device_terminal_loss(d,raw,state,x,ids,m,dy,op,cap));
        nya_train_device_get_stats(d,&after);
        CHECK(after.kernel_launches==before.kernel_launches+3 && after.used_bytes==before.used_bytes &&
              after.uploads==before.uploads && after.downloads==before.downloads &&
              after.synchronizations==before.synchronizations);
        float loss,reference;
        CHECK(!nya_train_device_read(d,y,0,&loss,4) && !nya_train_device_read(d,refy,0,&reference,4));
        CHECK(isfinite(loss) && (mode?loss<0:loss>0) && fabs(loss-reference)<=1e-6*(1+fabs(reference)));
        CHECK(!nya_train_device_read(d,raw,0,actual,sizeof(actual)) && actual[n]==sentinel);
        for (size_t i=0;i<n;++i) {
            if ((masked && !mask[i/cols]) || i==0 || i==cols-1 || i>=4*cols) CHECK(actual[i]==0);
            if (!isfinite(actual[i]) || fabs(actual[i]-expected[i])>1e-6*(1+fabs(expected[i]))) {
                fprintf(stderr,"terminal loss mode=%d mask=%d index=%zu got %.9g expected %.9g\n",
                        mode,masked,i,(double)actual[i],(double)expected[i]);
                return 1;
            }
        }
        CHECK(!nya_train_device_scratch_end(d,scope));
    }
    puts("terminal CE and log probability matched softcap and loss, masked and unmasked");
    return 0;
}

int main(void)
{
    size_t capacity=32*1024*1024;
    nya_train_device *d=nya_train_device_create("cuda-qlora",capacity);
    if (!d) return 77;
    nya_train_device_stats stats;
    nya_train_device_get_stats(d,&stats);
    CHECK(stats.capacity_bytes && stats.capacity_bytes<=capacity);
    CHECK(!optimizer_reuse(d));
    if (nya_train_device_qlora(d,65536,512)) {
        const char *why=nya_train_device_error(d);
        if (why && (strstr(why,"requires CUDA BF16 support") || strstr(why,"requires cuBLAS"))) {
            fprintf(stderr,"Skipping QLoRA on this device: %s\n",why);
            nya_train_device_free(d);
            return 77;
        }
        CHECK(0);
    }
    CHECK(!terminal_loss(d));
    CHECK(!matrix(d,14,17,512,1));
    /* Exercise both staging slots and reuse slot zero with a partial tile. */
    CHECK(!matrix(d,12,13201,512,0));
    CHECK(!matrix(d,14,13201,512,0));
    CHECK(!matrix(d,2,13201,512,0));
    CHECK(!matrix(d,0,4,5376,0));
    CHECK(!matrix(d,0,5376,4,0));
    CHECK(!attention(d,33,4,2,256,9,1));
    CHECK(!attention(d,256,4,2,256,1024,0));
    CHECK(!attention(d,256,4,1,512,0,0));
    CHECK(!attention(d,297,4,2,64,21,0));
    nya_train_device_free(d);
    return 0;
}
