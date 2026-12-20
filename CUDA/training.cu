/* Native training derivatives. Each output has one writer, so accumulation is
   stream ordered without floating-point atomics. Packed frozen weights stay
   compressed for dX. These are original Fyodor kernels. */
extern "C" __global__ void nya_train_slice(float *destination,const float *source,
    unsigned long long elements,unsigned long long columns,unsigned long long first,unsigned long long count,int backward)
{
    unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    unsigned long long j=i/count*columns+first+i%count;
    if (backward) destination[j]=__fadd_rn(destination[j],source[i]);
    else destination[i]=source[j];
}
/* Original multi-tensor AdamW kernels. Immutable metadata maps each block to
   a 2048-element parameter chunk, following the scheduling idea studied in
   PyTorch MultiTensorApply. Unlike its in-place fused update, Fyodor stages
   every proposed value/moment before a separate globally guarded commit. */
extern "C" __global__ void nya_train_adamw_norm(const unsigned long long *tensors,
    const unsigned long long *mapping, double *partials, unsigned *status, unsigned tag)
{
    const unsigned long long *tensor=tensors+mapping[2*blockIdx.x]*6;
    unsigned long long start=mapping[2*blockIdx.x+1],count=tensor[4]-start;
    if (count>2048) count=2048;
    const float *gradient=reinterpret_cast<const float *>(tensor[1])+start;
    unsigned lane=threadIdx.x;
    __shared__ double sums[256];
    double square=0; int bad=0;
    for (unsigned long long i=lane;i<count;i+=256) {
        double g=gradient[i];
        if (!isfinite(g)) bad=1;
        else square=__dadd_rn(square,__dmul_rn(g,g));
    }
    if (__syncthreads_or(bad) && !lane) atomicCAS(status,0u,tag);
    sums[lane]=square; __syncthreads();
    for (unsigned stride=128;stride;stride>>=1) {
        if (lane<stride) sums[lane]=__dadd_rn(sums[lane],sums[lane+stride]);
        __syncthreads();
    }
    if (!lane) partials[blockIdx.x]=sums[0];
}
extern "C" __global__ void nya_train_adamw_prepare(const double *partials, double *scalar,
    const unsigned long long *step, unsigned *status, unsigned long long chunks,
    double limit, double beta1, double beta2, unsigned tag)
{
    if (*status) return;
    if (*step==~0ull) { atomicCAS(status,0u,tag); return; }
    double square=0;
    for (unsigned long long i=0;i<chunks;++i) square=__dadd_rn(square,partials[i]);
    double norm=sqrt(square),c1=1.0-pow(beta1,(double)(*step+1)),c2=1.0-pow(beta2,(double)(*step+1));
    if (!isfinite(norm) || !isfinite(c1) || c1<=0 || !isfinite(c2) || c2<=0) { atomicCAS(status,0u,tag); return; }
    scalar[0]=norm; scalar[1]=limit>0 && norm>limit ? limit/norm : 1.0;
    scalar[2]=c1; scalar[3]=c2;
}
extern "C" __global__ void nya_train_adamw_stage(const unsigned long long *tensors,
    const unsigned long long *mapping, const double *scalar, float *next, unsigned *status,
    unsigned long long total, double lr, double beta1, double beta2, double epsilon, double decay, unsigned tag)
{
    /* Other blocks may publish failure concurrently. Use an atomic read and
       block-uniform branch; partial scratch writes are never committed. */
    __shared__ unsigned skip;
    if (!threadIdx.x) skip=atomicAdd(status,0u);
    __syncthreads();
    if (skip) return;
    const unsigned long long *tensor=tensors+mapping[2*blockIdx.x]*6;
    unsigned long long start=mapping[2*blockIdx.x+1],count=tensor[4]-start,offset=tensor[5]+start;
    if (count>2048) count=2048;
    const float *w=reinterpret_cast<const float *>(tensor[0])+start;
    const float *g=reinterpret_cast<const float *>(tensor[1])+start;
    const float *m=reinterpret_cast<const float *>(tensor[2])+start;
    const float *v=reinterpret_cast<const float *>(tensor[3])+start;
    int bad=0;
    for (unsigned long long i=threadIdx.x;i<count;i+=256) {
        double grad=__dmul_rn((double)g[i],scalar[1]);
        double moment=__dadd_rn(__dmul_rn(beta1,(double)m[i]),__dmul_rn(1.0-beta1,grad));
        double variance=__dadd_rn(__dmul_rn(beta2,(double)v[i]),__dmul_rn(__dmul_rn(1.0-beta2,grad),grad));
        double value=__dsub_rn(__dmul_rn((double)w[i],1.0-__dmul_rn(lr,decay)),
            __dmul_rn(lr,moment/scalar[2])/(sqrt(variance/scalar[3])+epsilon));
        double largest=(double)__int_as_float(0x7f7fffff);
        if (!isfinite(moment) || !isfinite(variance) || !isfinite(value) ||
            fabs(moment)>largest || variance<0 || variance>largest || fabs(value)>largest) bad=1;
        else { next[offset+i]=(float)value; next[total+offset+i]=(float)moment; next[2*total+offset+i]=(float)variance; }
    }
    if (bad) atomicCAS(status,0u,tag);
}
extern "C" __global__ void nya_train_adamw_commit(const unsigned long long *tensors,
    const unsigned long long *mapping, const float *next, const unsigned *status, unsigned long long total)
{
    if (*status) return;
    const unsigned long long *tensor=tensors+mapping[2*blockIdx.x]*6;
    unsigned long long start=mapping[2*blockIdx.x+1],count=tensor[4]-start,offset=tensor[5]+start;
    if (count>2048) count=2048;
    float *w=reinterpret_cast<float *>(tensor[0])+start;
    float *m=reinterpret_cast<float *>(tensor[2])+start;
    float *v=reinterpret_cast<float *>(tensor[3])+start;
    for (unsigned long long i=threadIdx.x;i<count;i+=256) {
        w[i]=next[offset+i]; m[i]=next[total+offset+i]; v[i]=next[2*total+offset+i];
    }
}
extern "C" __global__ void nya_train_adamw_finish(const double *scalar, unsigned long long *step,
    const unsigned *status, double *norm)
{
    if (!*status) { ++*step; *norm=scalar[0]; }
}
/* Stable hard-label log softmax: double reductions, O(rows) saved state.
   Inspired by the row/block reduction organization studied in PyTorch's
   SoftMax.cu; original implementation, preserving Fyodor masking/precision. */
__device__ __forceinline__ float nya_train_capped_logit(float x, double cap)
{
    return cap>0 ? (float)(cap*tanh((double)x/cap)) : x;
}
extern "C" __global__ void nya_train_loss_rows(const float *x, const unsigned *labels,
    const unsigned char *mask, double *state, unsigned long long columns, double cap)
{
    unsigned lane=threadIdx.x;
    unsigned long long row=blockIdx.x, base=row*columns;
    double *saved=state+row*4;
    if (mask && !mask[row]) {
        if (!lane) { saved[0]=0; saved[1]=1; saved[2]=0; saved[3]=0; }
        return;
    }
    if ((unsigned long long)labels[row]>=columns) {
        if (!lane) { saved[0]=__int_as_float(0x7fc00000); saved[1]=__int_as_float(0x7fc00000); saved[2]=__int_as_float(0x7fc00000); saved[3]=1; }
        return;
    }
    __shared__ double values[256];
    double maximum=-1.7976931348623157e308;
    int bad=0;
    for (unsigned long long j=lane;j<columns;j+=256) {
        double v=x[base+j]; bad|=!isfinite(v); maximum=fmax(maximum,v);
    }
    if (__syncthreads_or(bad)) {
        if (!lane) { saved[0]=__int_as_float(0x7fc00000); saved[1]=__int_as_float(0x7fc00000); saved[2]=__int_as_float(0x7fc00000); saved[3]=1; }
        return;
    }
    values[lane]=maximum; __syncthreads();
    for (unsigned stride=128;stride;stride>>=1) {
        if (lane<stride) values[lane]=fmax(values[lane],values[lane+stride]);
        __syncthreads();
    }
    /* Softcapping is monotone. Transform only the maximum in this pass. */
    maximum=nya_train_capped_logit((float)values[0],cap); __syncthreads();
    double mass=0;
    for (unsigned long long j=lane;j<columns;j+=256)
        mass+=exp((double)nya_train_capped_logit(x[base+j],cap)-maximum);
    values[lane]=mass; __syncthreads();
    for (unsigned stride=128;stride;stride>>=1) {
        if (lane<stride) values[lane]+=values[lane+stride];
        __syncthreads();
    }
    if (!lane) {
        saved[0]=maximum; saved[1]=values[0];
        saved[2]=((double)nya_train_capped_logit(x[base+labels[row]],cap)-maximum)-log(values[0]); saved[3]=1;
    }
}
extern "C" __global__ void nya_train_loss_reduce(double *state, float *y,
    unsigned long long rows, unsigned operation)
{
    double total=0; unsigned long long active=0;
    for (unsigned long long row=0;row<rows;++row) {
        if (state[row*4+3]!=0) { ++active; total+=state[row*4+2]; }
    }
    double coefficient=active ? (operation ? 1.0 : -1.0/(double)active) : __int_as_float(0x7fc00000);
    state[rows*4]=coefficient; *y=(float)(total*coefficient);
}
extern "C" __global__ void nya_train_loss_back(const float *x, const unsigned *labels,
    const double *state, const float *dy, float *dx, unsigned long long rows, unsigned long long columns, double cap)
{
    unsigned long long row=blockIdx.x,base=row*columns;
    if (state[row*4+3]==0) {
        if (cap>0) for (unsigned long long j=threadIdx.x;j<columns;j+=256) dx[base+j]=0;
        return;
    }
    double maximum=state[row*4],mass=state[row*4+1],scale=(double)*dy*state[rows*4];
    for (unsigned long long j=threadIdx.x;j<columns;j+=256) {
        float raw=x[base+j];
        double z=cap>0 ? tanh((double)raw/cap) : 0;
        float logit=cap>0 ? (float)(cap*z) : raw;
        double p=exp((double)logit-maximum)/mass;
        float contribution=(float)(scale*((j==labels[row]?1.0:0.0)-p));
        if (cap>0) dx[base+j]=(float)((double)contribution*(1.0-z*z));
        else dx[base+j]=__fadd_rn(dx[base+j],contribution);
    }
}
extern "C" __global__ void nya_train_dpo(const float *chosen, const float *rejected,
    float *y, double *state, double reference_chosen, double reference_rejected, double beta)
{
    double margin=beta*(((double)*chosen-*rejected)-(reference_chosen-reference_rejected));
    if (!isfinite(margin)) { *y=__int_as_float(0x7fc00000); *state=__int_as_float(0x7fc00000); return; }
    *y=(float)(fmax(-margin,0.0)+log1p(exp(-fabs(margin))));
    double e=exp(-fabs(margin));
    *state=-beta*(margin>=0 ? e/(1.0+e) : 1.0/(1.0+e));
}
extern "C" __global__ void nya_train_dpo_back(const double *state, const float *dy,
    float *dchosen, float *drejected)
{
    float contribution=(float)((double)(*dy)*(*state));
    if (dchosen) *dchosen=__fadd_rn(*dchosen,contribution);
    if (drejected) *drejected=__fsub_rn(*drejected,contribution);
}
extern "C" __global__ void nya_train_zero(unsigned char *data, unsigned long long bytes)
{
    /* Arena buffers start on a 256-byte boundary. A vectorized store covers
       a full warp cache line without launching one thread per byte. */
    unsigned long long i = (unsigned long long)blockIdx.x*256+threadIdx.x;
    if (i < bytes/16) ((uint4 *)data)[i]=make_uint4(0,0,0,0);
    else if (i == bytes/16) for (unsigned long long j=i*16;j<bytes;++j) data[j]=0;
}
/* Classify F32 storage bits so subnormals and signed zero remain finite, while
   both signs and every payload of infinity/NaN are rejected. All threads join
   the vote, including the tail. Only one thread per failing block publishes. */
extern "C" __global__ void nya_train_check_finite(const float *data, unsigned *status,
    unsigned long long count, unsigned tag)
{
    unsigned long long i = (unsigned long long)blockIdx.x*256+threadIdx.x;
    int bad = i < count && (__float_as_uint(data[i]) & 0x7f800000u) == 0x7f800000u;
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicCAS(status,0u,tag);
}
/* Token maps are validated, sorted and sealed at the explicit upload boundary.
   The backward grid visits only unique referenced rows. Each element has one
   writer and adds occurrences in token order, preserving CPU F32 rounding. */
extern "C" __global__ void nya_train_embedding(const unsigned char *table, const unsigned *ids,
    float *out, unsigned long long columns, unsigned long long row_bytes, unsigned type)
{
    unsigned long long token=blockIdx.x;
    const unsigned char *row=table+(unsigned long long)ids[token]*row_bytes;
    for (unsigned long long j=threadIdx.x;j<columns;j+=256)
        out[token*columns+j]=nya_weight(row,j,type);
}
extern "C" __global__ void nya_train_embedding_back(const float *dy, const unsigned *map, float *dt,
    unsigned long long columns, unsigned long long count, unsigned long long groups)
{
    unsigned long long group=blockIdx.x;
    const unsigned *keys=map+count, *offsets=keys+groups, *positions=offsets+groups+1;
    unsigned long long base=(unsigned long long)keys[group]*columns;
    for (unsigned long long j=threadIdx.x;j<columns;j+=256) {
        float sum=dt[base+j];
        for (unsigned long long k=offsets[group];k<offsets[group+1];++k)
            sum+=dy[(unsigned long long)positions[k]*columns+j];
        dt[base+j]=sum;
    }
}
/* One row per block, fixed-order double reduction, with saved inverse RMS.
   This keeps extreme finite F32 squares representable and avoids a separate
   norm recomputation in the per-column weight-gradient kernel. */
extern "C" __global__ void nya_train_rms(const float *x, const float *weight, float *y,
    double *inverse, unsigned long long columns, double epsilon)
{
    __shared__ double sums[256];
    unsigned lane = threadIdx.x;
    unsigned long long base = (unsigned long long)blockIdx.x*columns;
    double sum = 0;
    for (unsigned long long j = lane; j < columns; j += 256) { double v = x[base+j]; sum += v*v; }
    sums[lane] = sum;
    __syncthreads();
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (lane < stride) sums[lane] += sums[lane+stride];
        __syncthreads();
    }
    double scale = 1.0/sqrt(sums[0]/(double)columns+epsilon);
    if (!lane) inverse[blockIdx.x] = scale;
    for (unsigned long long j = lane; j < columns; j += 256)
        y[base+j] = (float)((double)x[base+j]*scale*(weight ? weight[j] : 1.0));
}
extern "C" __global__ void nya_train_rms_dx(const float *x, const float *weight, const float *dy,
    const double *inverse, float *dx, unsigned long long columns)
{
    __shared__ double sums[256];
    unsigned lane = threadIdx.x;
    unsigned long long base = (unsigned long long)blockIdx.x*columns;
    double dot = 0;
    for (unsigned long long j = lane; j < columns; j += 256)
        dot += (double)dy[base+j]*(weight ? weight[j] : 1.0)*x[base+j];
    sums[lane] = dot;
    __syncthreads();
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (lane < stride) sums[lane] += sums[lane+stride];
        __syncthreads();
    }
    double scale = inverse[blockIdx.x];
    for (unsigned long long j = lane; j < columns; j += 256)
        dx[base+j] += (float)(scale*((double)dy[base+j]*(weight ? weight[j] : 1.0) -
            (double)x[base+j]*scale*scale*sums[0]/(double)columns));
}
/* One writer per weight, ordered F32 accumulation across rows as on CPU.
   A shared dx/dweight is safe for one row: stream order adds dx before dw. */
extern "C" __global__ void nya_train_rms_dw(const float *x, const float *dy, const double *inverse,
    float *dw, unsigned long long rows, unsigned long long columns)
{
    unsigned long long j = (unsigned long long)blockIdx.x*256+threadIdx.x;
    if (j >= columns) return;
    float sum = dw[j];
    for (unsigned long long row = 0; row < rows; ++row)
        sum += (float)((double)dy[row*columns+j]*x[row*columns+j]*inverse[row]);
    dw[j] = sum;
}
/* Match the CPU graph's double intermediates and stable negative SiLU branch.
   Storage and accumulated gradients stay F32. */
extern "C" __global__ void nya_train_unary(const float *x, const float *dy, float *out,
    unsigned long long count, unsigned operation, double scalar, int backward)
{
    unsigned long long i = (unsigned long long)blockIdx.x*256+threadIdx.x;
    if (i >= count) return;
    double v = x[i], result;
    if (!backward) {
        if (operation == 0) result = v*scalar;
        else if (operation == 1) result = v*(v >= 0 ? 1.0/(1.0+exp(-v)) : exp(v)/(1.0+exp(v)));
        else if (operation == 2) result = 0.5*v*(1.0+tanh(0.7978845608028654*(v+0.044715*v*v*v)));
        else result = scalar*tanh(v/scalar);
        out[i] = (float)result;
    } else {
        if (operation == 0) result = scalar;
        else if (operation == 1) {
            double s = v >= 0 ? 1.0/(1.0+exp(-v)) : exp(v)/(1.0+exp(v));
            result = s*(1.0+v*(1.0-s));
        } else if (operation == 2) {
            double z = tanh(0.7978845608028654*(v+0.044715*v*v*v));
            result = 0.5*(1.0+z)+0.5*v*(1.0-z*z)*0.7978845608028654*(1.0+0.134145*v*v);
        } else {
            double z = tanh(v/scalar); result = 1.0-z*z;
        }
        out[i] += (float)((double)dy[i]*result);
    }
}
__device__ __forceinline__ unsigned long long nya_train_broadcast_index(unsigned long long row,
    unsigned long long col, unsigned long long rows, unsigned long long cols)
{
    return (rows == 1 ? 0 : row)*cols+(cols == 1 ? 0 : col);
}
/* A gradient element has exactly one writer. Broadcast reductions visit the
   same row-major contributions as the CPU graph, without atomic float sums.
   Shared gradient destinations interleave a/b contributions at each position. */
__device__ __forceinline__ float nya_train_binary_gradient(const float *a, const float *b,
    const float *dy, float initial, unsigned long long i, unsigned long long ar, unsigned long long ac,
    unsigned long long br, unsigned long long bc, unsigned long long rows, unsigned long long cols,
    unsigned operation, unsigned side, int shared)
{
    unsigned long long own_rows = side ? br : ar, own_cols = side ? bc : ac;
    unsigned long long first_row = own_rows == 1 ? 0 : i/own_cols;
    unsigned long long last_row = own_rows == 1 ? rows : first_row+1;
    unsigned long long first_col = own_cols == 1 ? 0 : i%own_cols;
    unsigned long long last_col = own_cols == 1 ? cols : first_col+1;
    float sum = initial;
    for (unsigned long long row = first_row; row < last_row; ++row)
        for (unsigned long long col = first_col; col < last_col; ++col) {
            float g = dy[row*cols+col];
            unsigned long long ia = nya_train_broadcast_index(row,col,ar,ac);
            unsigned long long ib = nya_train_broadcast_index(row,col,br,bc);
            sum += operation == 0 ? g : g*(side ? a[ia] : b[ib]);
            if (shared) sum += operation == 0 ? g : g*a[ia];
        }
    return sum;
}
extern "C" __global__ void nya_train_binary(const float *a, const float *b, const float *dy,
    float *out_a, float *out_b, unsigned long long ar, unsigned long long ac,
    unsigned long long br, unsigned long long bc, unsigned long long rows, unsigned long long cols,
    unsigned operation, int backward)
{
    unsigned long long i = (unsigned long long)blockIdx.x*256+threadIdx.x;
    /* Residual adds, LoRA sums, gates and frozen scalar scales dominate the
       training graph. These shapes need no division or broadcast reduction. */
    bool same=ar==br && ac==bc;
    if (same || (br==1 && bc==1 && !out_b)) {
        if (i>=rows*cols) return;
        if (!backward) {
            float v=b[same?i:0];
            out_a[i]=operation==0?a[i]+v:a[i]*v;
        } else {
            if (out_a) out_a[i]+=operation==0?dy[i]:dy[i]*b[same?i:0];
            if (out_b) out_b[i]+=operation==0?dy[i]:dy[i]*a[i];
        }
        return;
    }
    if (!backward) {
        if (i >= rows*cols) return;
        float x = a[nya_train_broadcast_index(i/cols,i%cols,ar,ac)];
        float y = b[nya_train_broadcast_index(i/cols,i%cols,br,bc)];
        out_a[i] = operation == 0 ? x+y : x*y;
    } else {
        int shared = out_a && out_a == out_b;
        if (out_a && i < ar*ac)
            out_a[i] = nya_train_binary_gradient(a,b,dy,out_a[i],i,ar,ac,br,bc,rows,cols,operation,0,shared);
        if (out_b && !shared && i < br*bc)
            out_b[i] = nya_train_binary_gradient(a,b,dy,out_b[i],i,ar,ac,br,bc,rows,cols,operation,1,0);
    }
}
/* QLoRA projects frozen weights with BF16 inputs and F32 accumulation. One
   warp unpacks adjacent lanes of complete GGML groups. K-block offsets match
   nya_weight in matvec.cu, but each thread shares its bytes across 2/4 values. */
__device__ __forceinline__ unsigned short nya_train_bf16(float x)
{
#if __CUDA_ARCH__ >= 800
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
#else
    unsigned bits=__float_as_uint(x);
    if ((bits & 0x7fffffffU)>0x7f800000U) return 0x7fc0U;
    return (unsigned short)((bits+0x7fffU+((bits>>16)&1U))>>16);
#endif
}
extern "C" __global__ void nya_train_unpack_bf16(const unsigned char *packed, unsigned short *expanded,
    unsigned workers, unsigned type)
{
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=workers) return;
    unsigned lane=i%32;
    if (type==12) {
        const unsigned char *b=packed+(i/128)*144, *s=b+4;
        const unsigned q=b[16+i%128];
        const float d=nya_half(b), dmin=nya_half(b+2);
        #pragma unroll
        for (unsigned j=0;j<2;++j) {
            unsigned g=(i/32)%4*2+j;
            unsigned scale=g<4?s[g]&63U:(s[g+4]&15U)|((s[g-4]>>6)<<4);
            unsigned minimum=g<4?s[g+4]&63U:(s[g+4]>>4)|((s[g]>>6)<<4);
            expanded[(i/32)*64+lane+j*32]=nya_train_bf16(d*scale*((q>>(j*4))&15U)-dmin*minimum);
        }
    } else if (type==14) {
        const unsigned char *b=packed+(i/64)*210;
        unsigned h=(i/32)%2, high=b[128+h*32+lane];
        float d=nya_half(b+208);
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            unsigned lo=b[h*64+(j%2)*32+lane]>>((j/2)*4);
            int q=(int)((lo&15U)|(((high>>(j*2))&3U)<<4))-32;
            int scale=((const signed char *)(b+192))[h*8+j*2+lane/16];
            expanded[(i/32)*128+lane+j*32]=nya_train_bf16(d*scale*q);
        }
    } else expanded[i]=nya_train_bf16(nya_weight(packed,i,type));
}
/* For dX, each projection tile consumes only its own columns of dY. This
   bounds conversion scratch even for a 262144-token tied output head. */
extern "C" __global__ void nya_train_activation_bf16(const float *x, unsigned short *out,
    unsigned elements, unsigned columns, unsigned stride)
{
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<elements) {
        unsigned long long offset=columns==stride?i:(unsigned long long)(i/columns)*stride+i%columns;
        out[i]=nya_train_bf16(x[offset]);
    }
}

/* Match CPU training forward semantics: dense F32 uses ordered double dots;
   mapped lower-precision formats use ordered F32 products/additions, including
   Q4_0's interleaved nibble order. Inference retains its separate faster kernels.
   AdamW can amplify otherwise tiny forward differences near zero gradients. */
__device__ __forceinline__ void nya_train_forward(const unsigned char *w, const float *x, float *y,
    unsigned long long columns, unsigned long long row_bytes, unsigned rows, unsigned tokens, unsigned TYPE)
{
    /* Low-rank projections have at most eight output rows. Give each actual
       output its own lane instead of loading a mostly empty 32-row tile and
       synchronizing twice per input tile. Keep the ordered double dot exactly
       as in the general dense path: this is a scheduling change only. Small
       independent blocks spread small batches over multiple SMs. Larger
       batches retain 32-token blocks to avoid excessive partial warps. */
    if (TYPE==0 && rows<=8) {
        unsigned long long output=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
        unsigned row=(unsigned)(output%rows);
        unsigned long long token=output/rows;
        if (blockDim.y!=1) {
            unsigned local=threadIdx.y*32+threadIdx.x;
            if (local/rows>=32) return;
            row=local%rows; token=(unsigned long long)blockIdx.y*32+local/rows;
        }
        if (token<tokens) {
            double sum=0;
            for (unsigned long long k=0;k<columns;++k)
                sum=__dadd_rn(sum,__dmul_rn((double)nya_weight(w+(unsigned long long)row*row_bytes,k,0),
                    (double)x[(unsigned long long)token*columns+k]));
            y[(unsigned long long)token*rows+row]=(float)sum;
        }
        return;
    }
    __shared__ float weights[32][33],inputs[32][33];
    unsigned lane=threadIdx.y*32+threadIdx.x,row=blockIdx.x*32+threadIdx.x,token=blockIdx.y*32+threadIdx.y;
    double precise[4]={0}; float sum[4]={0};
    for (unsigned long long base=0;base<columns;base+=32) {
        #pragma unroll
        for (unsigned slot=0;slot<4;++slot) {
            unsigned r=lane/32+slot*8,k=lane%32,wr=blockIdx.x*32+r,xr=blockIdx.y*32+r;
            weights[r][k]=wr<rows && base+k<columns?nya_weight(w+(unsigned long long)wr*row_bytes,base+k,TYPE):0;
            inputs[r][k]=xr<tokens && base+k<columns?x[(unsigned long long)xr*columns+base+k]:0;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned j=0;j<32;++j) {
            unsigned k=TYPE==2?j/2+(j%2)*16:j;
            if (row<rows && base+k<columns) {
                float weight=weights[threadIdx.x][k];
                #pragma unroll
                for (unsigned slot=0;slot<4;++slot) if (token+slot*8<tokens) {
                    float input=inputs[threadIdx.y+slot*8][k];
                    if (TYPE==0) precise[slot]=__dadd_rn(precise[slot],__dmul_rn((double)weight,(double)input));
                    else sum[slot]=__fadd_rn(sum[slot],__fmul_rn(weight,input));
                }
            }
        }
        __syncthreads();
    }
    if (row<rows) {
        #pragma unroll
        for (unsigned slot=0;slot<4;++slot) if (token+slot*8<tokens)
            y[(unsigned long long)(token+slot*8)*rows+row]=TYPE==0?(float)precise[slot]:sum[slot];
    }
}
#define NYA_TRAIN_FORWARD(TYPE) extern "C" __global__ void nya_train_forward_##TYPE(const unsigned char *w,const float *x,float *y,unsigned long long c,unsigned long long s,unsigned o,unsigned n) { nya_train_forward(w,x,y,c,s,o,n,TYPE); }
NYA_TRAIN_FORWARD(0) NYA_TRAIN_FORWARD(1) NYA_TRAIN_FORWARD(2) NYA_TRAIN_FORWARD(8) NYA_TRAIN_FORWARD(12) NYA_TRAIN_FORWARD(14) NYA_TRAIN_FORWARD(30)
#undef NYA_TRAIN_FORWARD
template<unsigned TILE>
__device__ __forceinline__ void nya_train_dx(const unsigned char *w, const float *dy, float *dx,
    unsigned long long inputs, unsigned long long row_bytes, unsigned outputs, unsigned tokens, unsigned TYPE)
{
    __shared__ float weights[32][TILE+1], gradients[32][TILE+1];
    unsigned linear = threadIdx.y*32+threadIdx.x;
    unsigned long long column = (unsigned long long)blockIdx.x*32+threadIdx.x;
    unsigned token = blockIdx.y*32+threadIdx.y;
    /* Preserve CPU backward's F32 product/addition order, including the
       gradient already present from an earlier branch or microbatch. */
    float sum[4];
    #pragma unroll
    for (unsigned slot = 0; slot < 4; ++slot)
        sum[slot] = column < inputs && token+slot*8 < tokens ?
            dx[(unsigned long long)(token+slot*8)*inputs+column] : 0;
    for (unsigned long long base = 0; base < outputs; base += TILE) {
        #pragma unroll
        for (unsigned slot = 0; slot < TILE/8; ++slot) {
            unsigned row = linear%32, k = linear/32+slot*8;
            unsigned long long source_column = (unsigned long long)blockIdx.x*32+row;
            /* Lanes read adjacent original weight columns, then transpose into
               padded shared memory for the W^T multiply. */
            weights[row][k] = source_column < inputs && base+k < outputs ?
                nya_weight(w+(base+k)*row_bytes,source_column,TYPE) : 0;
            unsigned gradient_row=linear/TILE+slot*(256/TILE), gradient_column=linear%TILE;
            unsigned source_token = blockIdx.y*32+gradient_row;
            gradients[gradient_row][gradient_column] = source_token < tokens && base+gradient_column < outputs ?
                dy[(unsigned long long)source_token*outputs+base+gradient_column] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned k = 0; k < TILE; ++k) {
            float weight = weights[threadIdx.x][k];
            #pragma unroll
            for (unsigned slot = 0; slot < 4; ++slot)
                if (base+k < outputs)
                    sum[slot] = __fadd_rn(sum[slot],__fmul_rn(weight,gradients[threadIdx.y+slot*8][k]));
        }
        __syncthreads();
    }
    if (column < inputs) {
        #pragma unroll
        for (unsigned slot = 0; slot < 4; ++slot)
            if (token+slot*8 < tokens) dx[(unsigned long long)(token+slot*8)*inputs+column] = sum[slot];
    }
}
/* Q4_K benefits from fewer synchronization points; Q6_K and other formats
   retain the smaller tile. Both specializations preserve ordered F32 dots. */
#define NYA_TRAIN_DX(TYPE) extern "C" __global__ void nya_train_dx_##TYPE(const unsigned char *w, const float *dy, float *dx, unsigned long long i, unsigned long long s, unsigned o, unsigned n) { nya_train_dx<(TYPE==12?64:32)>(w,dy,dx,i,s,o,n,TYPE); }
NYA_TRAIN_DX(0) NYA_TRAIN_DX(1) NYA_TRAIN_DX(2) NYA_TRAIN_DX(8) NYA_TRAIN_DX(12) NYA_TRAIN_DX(14) NYA_TRAIN_DX(30)
#undef NYA_TRAIN_DX

extern "C" __global__ void nya_train_dw(const float *x, const float *dy, float *dw,
    unsigned inputs, unsigned outputs, unsigned tokens)
{
    __shared__ float gradients[32][33], inputs_tile[32][33];
    unsigned linear = threadIdx.y*32+threadIdx.x;
    unsigned column = blockIdx.x*32+threadIdx.x, row = blockIdx.y*32+threadIdx.y;
    float sum[4];
    #pragma unroll
    for (unsigned slot = 0; slot < 4; ++slot)
        sum[slot] = column < inputs && row+slot*8 < outputs ?
            dw[(unsigned long long)(row+slot*8)*inputs+column] : 0;
    for (unsigned long long base = 0; base < tokens; base += 32) {
        #pragma unroll
        for (unsigned slot = 0; slot < 4; ++slot) {
            unsigned lane = linear%32, k = linear/32+slot*8;
            unsigned source_row = blockIdx.y*32+lane, source_column = blockIdx.x*32+lane;
            gradients[lane][k] = source_row < outputs && base+k < tokens ? dy[(base+k)*outputs+source_row] : 0;
            inputs_tile[k][lane] = source_column < inputs && base+k < tokens ? x[(base+k)*inputs+source_column] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned k = 0; k < 32; ++k) {
            float input = inputs_tile[k][threadIdx.x];
            #pragma unroll
            for (unsigned slot = 0; slot < 4; ++slot)
                if (base+k < tokens)
                    sum[slot] = __fadd_rn(sum[slot],__fmul_rn(gradients[threadIdx.y+slot*8][k],input));
        }
        __syncthreads();
    }
    if (column < inputs) {
        #pragma unroll
        for (unsigned slot = 0; slot < 4; ++slot)
            if (row+slot*8 < outputs) dw[(unsigned long long)(row+slot*8)*inputs+column] = sum[slot];
    }
}

/* One thread owns each pair. Double trigonometry and intermediate products
   preserve the CPU graph contract; only storage and gradient addition are F32.
   No atomics, saved activation, or synchronization is needed for the adjoint. */
extern "C" __global__ void nya_train_rope(const float *source, const float *frequencies, float *out,
    unsigned long long pairs, unsigned long long columns, unsigned long long dimension,
    int split_half, int backward)
{
    unsigned long long pair=(unsigned long long)blockIdx.x*256+threadIdx.x;
    if (pair>=pairs) return;
    unsigned long long half=dimension/2, j=pair%half;
    unsigned long long base=(pair/half)*dimension;
    unsigned long long i=base+(split_half ? j : 2*j), k=i+(split_half ? half : 1);
    double angle=(double)(base/columns)*(double)frequencies[j];
    double c=cos(angle), s=sin(angle), a=source[i], b=source[k];
    float first=(float)(backward ? a*c+b*s : a*c-b*s);
    float second=(float)(backward ? b*c-a*s : b*c+a*s);
    if (backward) { out[i]=__fadd_rn(out[i],first); out[k]=__fadd_rn(out[k],second); }
    else { out[i]=first; out[k]=second; }
}

/* Attention saves O(tokens*heads) normalization state. Backward recomputes
   probabilities into a bounded 16-query workspace, then gives every gradient
   element one writer. Tile order preserves row/head accumulation across tiles. */
__device__ __forceinline__ bool nya_train_attn_visible(unsigned long long row, unsigned long long col,
    unsigned long long window, const unsigned *groups)
{
    if (window && row>=window && col<row-window+1) return false;
    return col<=row || (window && groups && groups[row] && groups[row]==groups[col]);
}
/* QLoRA short-context attention. Strided batched SGEMM owns the dense dots.
   One block masks and normalizes a complete row, or recomputes probabilities
   and applies the softmax Jacobian using the saved max and mass. */
template<bool MAXIMUM>
__device__ __forceinline__ float nya_train_attn_reduce(float value,float *partials)
{
    unsigned lane=threadIdx.x%32;
    #pragma unroll
    for (unsigned offset=16;offset;offset>>=1) {
        float other=__shfl_down_sync(0xffffffffu,value,offset);
        value=MAXIMUM?fmaxf(value,other):value+other;
    }
    if (!lane) partials[threadIdx.x/32]=value;
    __syncthreads();
    value=lane<8?partials[lane]:(MAXIMUM?-__int_as_float(0x7f800000):0.f);
    __syncthreads();
    #pragma unroll
    for (unsigned offset=4;offset;offset>>=1) {
        float other=__shfl_down_sync(0xffffffffu,value,offset);
        value=MAXIMUM?fmaxf(value,other):value+other;
    }
    return __shfl_sync(0xffffffffu,value,0);
}
extern "C" __global__ void nya_train_qlora_softmax(float *p,float *ds,const unsigned *groups,
    double *state,unsigned n,unsigned heads,unsigned long long window,float scale,int backward)
{
    __shared__ float partials[8];
    unsigned row=blockIdx.x/heads, head=blockIdx.x%heads, base=(head*n+row)*n;
    float v[2], maximum=-__int_as_float(0x7f800000), mass=0;
    #pragma unroll
    for (unsigned i=0;i<2;++i) {
        unsigned col=threadIdx.x+i*256;
        v[i]=col<n && nya_train_attn_visible(row,col,window,groups)?p[base+col]:-__int_as_float(0x7f800000);
        maximum=fmaxf(maximum,v[i]);
    }
    if (backward) maximum=(float)state[blockIdx.x*2];
    else maximum=nya_train_attn_reduce<true>(maximum,partials);
    #pragma unroll
    for (unsigned i=0;i<2;++i) {
        v[i]=expf(v[i]-maximum);
        mass+=v[i];
    }
    if (backward) mass=(float)state[blockIdx.x*2+1];
    else {
        mass=nya_train_attn_reduce<false>(mass,partials);
        if (!threadIdx.x) {
            state[blockIdx.x*2]=maximum;
            state[blockIdx.x*2+1]=mass;
        }
    }
    float average=0;
    #pragma unroll
    for (unsigned i=0;i<2;++i) {
        unsigned col=threadIdx.x+i*256;
        if (col<n) {
            v[i]/=mass;
            p[base+col]=v[i];
            if (ds && v[i]!=0.f) average+=ds[base+col]*v[i];
        }
    }
    if (ds) {
        average=nya_train_attn_reduce<false>(average,partials);
        #pragma unroll
        for (unsigned i=0;i<2;++i) {
            unsigned col=threadIdx.x+i*256;
            if (col<n) ds[base+col]=v[i]==0.f?0.f:v[i]*(ds[base+col]-average)*scale;
        }
    }
}
__device__ __forceinline__ float nya_train_attn_score(const float *q,const float *k,
    unsigned long long row,unsigned long long head,unsigned long long col,
    unsigned long long heads,unsigned long long kv_heads,unsigned long long dim,double scale)
{
    unsigned long long qi=(row*heads+head)*dim,ki=(col*kv_heads+head/(heads/kv_heads))*dim;
    double dot=0;
    for (unsigned long long j=0;j<dim;++j) dot+=(double)q[qi+j]*(double)k[ki+j];
    double score=dot*scale;
    /* Check before the F32 cast: a slight overflow can round back to FLT_MAX. */
    if (!isfinite(score) || fabs(score)>(double)__int_as_float(0x7f7fffff)) return __int_as_float(0x7fc00000);
    return (float)score;
}
extern "C" __global__ void nya_train_attention(const float *q,const float *k,const float *v,
    const unsigned *groups,float *out,double *state,unsigned long long n,unsigned long long heads,
    unsigned long long kv_heads,unsigned long long dim,unsigned long long window,double scale)
{
    __shared__ double reduction[256];
    __shared__ float probability[256];
    unsigned lane=threadIdx.x;
    unsigned long long row=blockIdx.x/heads,head=blockIdx.x%heads,kh=head/(heads/kv_heads);
    unsigned long long first=window && row>=window?row-window+1:0;
    unsigned long long end=window && groups?n:row+1;
    double maximum=-(double)__int_as_float(0x7f800000);
    int bad=0;
    for (unsigned long long col=first+lane;col<end;col+=256) if (nya_train_attn_visible(row,col,window,groups)) {
        float score=nya_train_attn_score(q,k,row,head,col,heads,kv_heads,dim,scale);
        if (!isfinite(score)) bad=1;
        else if (score>maximum) maximum=score;
    }
    if (__syncthreads_or(bad)) {
        if (!lane) { state[2*blockIdx.x]=__int_as_float(0x7fc00000); state[2*blockIdx.x+1]=__int_as_float(0x7fc00000); }
        for (unsigned long long j=lane;j<dim;j+=256) out[((unsigned long long)blockIdx.x)*dim+j]=__int_as_float(0x7fc00000);
        return;
    }
    reduction[lane]=maximum; __syncthreads();
    for (unsigned stride=128;stride;stride>>=1) {
        if (lane<stride && reduction[lane+stride]>reduction[lane]) reduction[lane]=reduction[lane+stride];
        __syncthreads();
    }
    maximum=reduction[0];
    double mass=0;
    for (unsigned long long col=first+lane;col<end;col+=256) if (nya_train_attn_visible(row,col,window,groups)) {
        float score=nya_train_attn_score(q,k,row,head,col,heads,kv_heads,dim,scale);
        mass+=(float)exp((double)score-maximum);
    }
    /* Every lane has read the shared maximum before overwriting reduction. */
    __syncthreads(); reduction[lane]=mass; __syncthreads();
    for (unsigned stride=128;stride;stride>>=1) {
        if (lane<stride) reduction[lane]+=reduction[lane+stride];
        __syncthreads();
    }
    mass=reduction[0];
    if (!lane) { state[2*blockIdx.x]=maximum; state[2*blockIdx.x+1]=mass; }
    for (unsigned long long base_dim=0;base_dim<dim;base_dim+=256) {
        unsigned long long j=base_dim+lane;
        double sum=0;
        for (unsigned long long base=first;base<end;base+=256) {
            unsigned long long col=base+lane;
            float p=0;
            if (col<end && nya_train_attn_visible(row,col,window,groups)) {
                float score=nya_train_attn_score(q,k,row,head,col,heads,kv_heads,dim,scale);
                p=(float)((float)exp((double)score-maximum)/mass);
            }
            probability[lane]=p; __syncthreads();
            if (j<dim) for (unsigned t=0;t<256 && base+t<end;++t)
                sum+=(double)probability[t]*v[((base+t)*kv_heads+kh)*dim+j];
            __syncthreads();
        }
        if (j<dim) out[(row*heads+head)*dim+j]=(float)sum;
    }
}
extern "C" __global__ void nya_train_attention_prepare(const float *q,const float *k,const float *v,
    const unsigned *groups,const float *dy,const double *state,double *workspace,
    unsigned long long n,unsigned long long heads,unsigned long long kv_heads,unsigned long long dim,
    unsigned long long window,double scale,unsigned long long start,int scores)
{
    __shared__ double reduction[256];
    unsigned lane=threadIdx.x;
    unsigned long long row=start+blockIdx.x/heads,head=blockIdx.x%heads,kh=head/(heads/kv_heads);
    unsigned long long qi=(row*heads+head)*dim,base=(unsigned long long)blockIdx.x*n;
    double maximum=state[2*(row*heads+head)],mass=state[2*(row*heads+head)+1],average=0;
    for (unsigned long long col=lane;col<n;col+=256) {
        float p=0; double dp=0;
        if (nya_train_attn_visible(row,col,window,groups)) {
            float score=nya_train_attn_score(q,k,row,head,col,heads,kv_heads,dim,scale);
            p=(float)((float)exp((double)score-maximum)/mass);
            if (scores && p!=0) {
                unsigned long long ki=(col*kv_heads+kh)*dim;
                for (unsigned long long j=0;j<dim;++j) dp+=(double)dy[qi+j]*(double)v[ki+j];
                average+=(double)p*dp;
            }
        }
        workspace[2*(base+col)]=p; workspace[2*(base+col)+1]=dp;
    }
    reduction[lane]=average; __syncthreads();
    for (unsigned stride=128;stride;stride>>=1) {
        if (lane<stride) reduction[lane]+=reduction[lane+stride];
        __syncthreads();
    }
    average=reduction[0];
    for (unsigned long long col=lane;col<n;col+=256) {
        double p=workspace[2*(base+col)],dp=workspace[2*(base+col)+1];
        workspace[2*(base+col)+1]=p!=0?p*(dp-average)*scale:0;
    }
}
extern "C" __global__ void nya_train_attention_dq(const float *k,const double *workspace,float *dq,
    unsigned long long n,unsigned long long heads,unsigned long long kv_heads,unsigned long long dim,unsigned long long start)
{
    unsigned long long row=start+blockIdx.x/heads,head=blockIdx.x%heads,kh=head/(heads/kv_heads);
    unsigned long long base=(unsigned long long)blockIdx.x*n;
    for (unsigned long long j=threadIdx.x;j<dim;j+=256) {
        unsigned long long qi=(row*heads+head)*dim+j;
        float sum=dq[qi];
        for (unsigned long long col=0;col<n;++col) if (workspace[2*(base+col)]!=0) {
            double ds=workspace[2*(base+col)+1];
            sum=__fadd_rn(sum,(float)(ds*(double)k[(col*kv_heads+kh)*dim+j]));
        }
        dq[qi]=sum;
    }
}
extern "C" __global__ void nya_train_attention_dkv(const float *q,const float *dy,const double *workspace,
    float *dk,float *dv,unsigned long long n,unsigned long long heads,unsigned long long kv_heads,
    unsigned long long dim,unsigned long long start,unsigned long long count)
{
    unsigned long long col=blockIdx.x/kv_heads,kh=blockIdx.x%kv_heads,group=heads/kv_heads;
    for (unsigned long long j=threadIdx.x;j<dim;j+=256) {
        unsigned long long ki=(col*kv_heads+kh)*dim+j;
        float sum_k=dk?dk[ki]:0,sum_v=dv?dv[ki]:0;
        for (unsigned long long r=0;r<count;++r) for (unsigned long long h=kh*group;h<(kh+1)*group;++h) {
            unsigned long long index=(r*heads+h)*n+col,qi=((start+r)*heads+h)*dim+j;
            float p=(float)workspace[2*index];
            if (p==0) continue;
            if (dk) sum_k=__fadd_rn(sum_k,(float)(workspace[2*index+1]*(double)q[qi]));
            if (dv) sum_v=__fadd_rn(sum_v,__fmul_rn(p,dy[qi]));
        }
        if (dk) dk[ki]=sum_k;
        if (dv) dv[ki]=sum_v;
    }
}
