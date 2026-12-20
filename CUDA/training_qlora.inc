/* Optional mixed-precision path for explicitly registered, immutable GGUF
   matrices. All device storage, including staging and cuBLAS workspace, comes
   from the caller's arena. Only packed bytes are retained between operations. */
typedef struct nya_cuda_training_qlora {
    size_t cache_bytes, max_tokens, chunk;
    CUdeviceptr expanded, activations, packed[2];
    CUfunction unpack, convert;
    CUstream transfer;
    CUevent ready[2], consumed[2];
    void *staging[2];
    unsigned slot, busy[2];
    CUresult (CUDAAPI *host_alloc)(void **, size_t, unsigned);
    CUresult (CUDAAPI *host_free)(void *);
    CUresult (CUDAAPI *upload_async)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (CUDAAPI *wait_event)(CUstream, CUevent, unsigned);
    CUresult (CUDAAPI *event_sync)(CUevent);
    nya_blas_status (CUDAAPI *gemm)(nya_blas_handle, nya_blas_operation, nya_blas_operation,
        int, int, int, const void *, const void *, int, int, const void *, int, int,
        const void *, void *, int, int, int, int);
} nya_cuda_training_qlora;

static void nya_ct_qlora_close(nya_cuda_train *t)
{
    nya_cuda_training_qlora *q=t->qlora;
    if (!q) return;
    nya_cuda_context *c=t->cuda;
    if (q->transfer) c->stream_sync(q->transfer);
    for (unsigned i=0;i<2;++i) {
        if (q->ready[i]) c->event_free(q->ready[i]);
        if (q->consumed[i]) c->event_free(q->consumed[i]);
        if (q->staging[i]) q->host_free(q->staging[i]);
    }
    if (q->transfer) c->stream_destroy(q->transfer);
    nya_blas_close(c);
}

static int nya_ct_qlora(void *context, size_t cache_bytes, size_t max_tokens)
{
    nya_cuda_train *t=context;
    nya_cuda_context *c=t->cuda;
    if (t->stats.failed) return -1;
    /* The frozen cache and conversion workspace persist through AdamW. */
    size_t limit=nya_ct_alloc_limit(t);
    if (t->qlora || t->scope || !max_tokens || max_tokens>INT_MAX ||
        t->stats.used_bytes>limit || cache_bytes>limit-t->stats.used_bytes)
        return nya_ct_error(t,"invalid QLoRA cache, context or active scope",0);
    /* 4 MiB BLAS workspace plus two packed staging slots, four units of
       decoded W, and two of converted X or dY. Scale down on small devices. */
    size_t available=limit-t->stats.used_bytes-cache_bytes;
    if (available<NYA_BLAS_WORKSPACE+1024u*1024u)
        return nya_ct_error(t,"QLoRA workspace exceeds the device budget",0);
    size_t chunk=((available-NYA_BLAS_WORKSPACE)/16)&~(size_t)255;
    if (chunk>16u*1024u*1024u) chunk=16u*1024u*1024u;
    int major=0;
    if (c->attribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,c->device)!=CUDA_SUCCESS || major<8)
        return nya_ct_error(t,"QLoRA requires CUDA BF16 support (SM 80 or newer)",0);
    nya_cuda_training_qlora *q=calloc(1,sizeof(*q));
    if (!q) return nya_ct_error(t,"QLoRA state allocation failed",0);
    nya_train_buffer id=nya_ct_alloc(t,NYA_BLAS_WORKSPACE+chunk*8);
    if (!id || nya_ct_enter(t)) { free(q); return -1; }
    t->qlora=q;
    q->max_tokens=max_tokens; q->cache_bytes=cache_bytes; q->chunk=chunk;
    CUdeviceptr workspace=nya_ct_find(t,id)->memory;
    q->packed[0]=workspace+NYA_BLAS_WORKSPACE;
    q->packed[1]=q->packed[0]+chunk;
    q->expanded=q->packed[1]+chunk;
    q->activations=q->expanded+chunk*4;
    nya_blas_open(c);
    if (!c->blas.handle ||
        nya_cuda_symbol(c->blas.library,"cublasGemmEx",&q->gemm,sizeof(q->gemm)) ||
        c->blas.set_workspace(c->blas.handle,(void *)(uintptr_t)workspace,NYA_BLAS_WORKSPACE)!=NYA_BLAS_SUCCESS)
        return nya_ct_leave(t,nya_ct_error(t,"QLoRA requires cuBLAS with cublasGemmEx and workspace support",1));
    if (c->function_get(&q->unpack,c->module,"nya_train_unpack_bf16")!=CUDA_SUCCESS ||
        c->function_get(&q->convert,c->module,"nya_train_activation_bf16")!=CUDA_SUCCESS)
        return nya_ct_leave(t,nya_ct_error(t,"QLoRA conversion kernels unavailable",1));
    nya_ct_attention_init(t,"NYA_TRAIN_QLORA_ATTENTION");
    t->attention_blas.scores=q->expanded;
    t->attention_blas.bytes=4*q->chunk;
    return nya_ct_leave(t,0);
}

/* Allocate the bounded host bounce buffers only for a session that actually
   spills to RAM. Pinning the entire offloaded model would starve the OS. */
static int nya_ct_staging(nya_cuda_train *t)
{
    nya_cuda_training_qlora *q=t->qlora;
    nya_cuda_context *c=t->cuda;
    if (q->transfer) return 0;
    if (nya_ct_enter(t)) return -1;
#define NYA_OFFLOAD_API(field,name) nya_cuda_symbol(c->driver_library,name,&q->field,sizeof(q->field))
    if (NYA_OFFLOAD_API(host_alloc,"cuMemHostAlloc") || NYA_OFFLOAD_API(host_free,"cuMemFreeHost") ||
        NYA_OFFLOAD_API(upload_async,"cuMemcpyHtoDAsync_v2") || NYA_OFFLOAD_API(wait_event,"cuStreamWaitEvent") ||
        NYA_OFFLOAD_API(event_sync,"cuEventSynchronize") ||
        c->stream_create(&q->transfer,CU_STREAM_NON_BLOCKING)!=CUDA_SUCCESS)
        return nya_ct_leave(t,nya_ct_error(t,"QLoRA asynchronous transfers unavailable",1));
#undef NYA_OFFLOAD_API
    for (unsigned i=0;i<2;++i) {
        if (c->event_create(&q->ready[i],CU_EVENT_DISABLE_TIMING)!=CUDA_SUCCESS ||
            c->event_create(&q->consumed[i],CU_EVENT_DISABLE_TIMING)!=CUDA_SUCCESS ||
            q->host_alloc(&q->staging[i],q->chunk,0)!=CUDA_SUCCESS)
            return nya_ct_leave(t,nya_ct_error(t,"QLoRA pinned staging allocation failed",1));
    }
    /* The arena was initially zeroed on the compute stream, including both
       packed slots. Order the first transfer after that initialization. */
    if (c->event_record(q->consumed[0],c->stream)!=CUDA_SUCCESS ||
        q->wait_event(q->transfer,q->consumed[0],0)!=CUDA_SUCCESS)
        return nya_ct_leave(t,nya_ct_error(t,"QLoRA initial staging dependency failed",1));
    return nya_ct_leave(t,0);
}

static nya_train_buffer nya_ct_frozen(void *context, const void *host, size_t bytes, int require_resident)
{
    nya_cuda_train *t=context;
    if (t->stats.failed) return 0;
    if (!t->qlora || t->scope || !host || !bytes || t->stats.buffers==NYA_TRAIN_BUFFERS ||
        (require_resident!=0 && require_resident!=1)) {
        nya_ct_error(t,"invalid frozen training matrix",0); return 0;
    }
    if (bytes<=t->qlora->cache_bytes-t->stats.frozen_device_bytes) {
        nya_train_buffer id=nya_ct_alloc(t,bytes);
        if (!id || nya_ct_transfer(t,id,0,(void *)host,bytes,1)) return 0;
        nya_ct_find(t,id)->frozen=1;
        t->stats.frozen_device_bytes+=bytes;
        return id;
    }
    if (require_resident) {
        nya_ct_error(t,"QLoRA cache too small for the resident embedding table",0); return 0;
    }
    if (nya_ct_staging(t)) return 0;
    nya_train_buffer id=nya_ct_id(t);
    if (!id) return 0;
    unsigned char *copy=malloc(bytes);
    if (!copy) { nya_ct_error(t,"QLoRA packed host cache allocation failed",0); return 0; }
    memcpy(copy,host,bytes);
    t->buffers[t->stats.buffers++]=(nya_cuda_train_buffer){.id=id,.bytes=bytes,.frozen=1,.host=copy};
    t->stats.frozen_host_bytes+=bytes;
    return id;
}

/* The host may refill a pinned slot after its copy completes. The transfer
   stream waits for the previous unpack before reusing the paired GPU slot.
   New copies can overlap the previous tile's unpack and GEMM. */
static int nya_ct_prefetch(nya_cuda_train *t, const void *source, size_t bytes, unsigned slot)
{
    nya_cuda_training_qlora *q=t->qlora;
    nya_cuda_context *c=t->cuda;
    if (q->busy[slot]) {
        ++t->stats.synchronizations;
        if (q->event_sync(q->ready[slot])!=CUDA_SUCCESS ||
            q->wait_event(q->transfer,q->consumed[slot],0)!=CUDA_SUCCESS)
            return nya_ct_error(t,"QLoRA staging slot synchronization failed",1);
    }
    memcpy(q->staging[slot],source,bytes);
    if (q->upload_async(q->packed[slot],q->staging[slot],bytes,q->transfer)!=CUDA_SUCCESS ||
        c->event_record(q->ready[slot],q->transfer)!=CUDA_SUCCESS ||
        q->wait_event(c->stream,q->ready[slot],0)!=CUDA_SUCCESS)
        return nya_ct_error(t,"QLoRA asynchronous upload failed",1);
    q->busy[slot]=1;
    ++t->stats.uploads; t->stats.upload_bytes+=bytes;
    t->stats.frozen_streamed_bytes+=bytes;
    return 0;
}

static int nya_ct_convert(nya_cuda_train *t, CUdeviceptr input, size_t tokens, size_t columns, size_t stride)
{
    nya_cuda_training_qlora *q=t->qlora;
    unsigned n=(unsigned)(tokens*columns), width=(unsigned)columns, pitch=(unsigned)stride;
    void *args[]={&input,&q->activations,&n,&width,&pitch};
    return nya_ct_launch(t,q->convert,(n+255)/256,1,256,1,args);
}

/* Row-major W[O,I], X[T,I], dY[T,O] are column-major Wt[I,O], Xt[I,T],
   dYt[O,T] to cuBLAS. Forward overwrites slices of Yt. Every backward tile
   adds Wt_tile*dYt_tile to dXt, preserving gradients from sibling branches. */
static int nya_ct_frozen_gemm(nya_cuda_train *t, CUdeviceptr out, const nya_cuda_train_buffer *w,
    CUdeviceptr input, unsigned type, size_t stride, size_t outputs, size_t inputs,
    size_t tokens, unsigned backward)
{
    nya_cuda_training_qlora *q=t->qlora;
    nya_cuda_context *c=t->cuda;
    size_t tile=q->chunk*2/inputs;
    if (w->host && tile>q->chunk/stride) tile=q->chunk/stride;
    if (tile>q->chunk) tile=q->chunk;
    if (tile<outputs && tile>=128) tile-=tile%128;
    if (!tile || (!backward && inputs>q->chunk))
        return nya_ct_error(t,"QLoRA row exceeds the conversion workspace",0);
    const float alpha=1, beta=backward?1:0;
    int reuse=!backward && tokens<=q->chunk/inputs;
    if (reuse && nya_ct_convert(t,input,tokens,inputs,inputs)) return -1;
    for (size_t start=0;start<outputs;start+=tile) {
        size_t rows=outputs-start<tile?outputs-start:tile;
        CUdeviceptr src=w->memory+start*stride;
        unsigned slot=q->slot;
        if (w->host) {
            if (nya_ct_prefetch(t,w->host+start*stride,rows*stride,slot)) return -1;
            src=q->packed[slot];
            q->slot^=1;
        }
        unsigned workers=(unsigned)(rows*inputs)/(type==12?2u:type==14?4u:1u);
        void *args[]={&src,&q->expanded,&workers,&type};
        if (nya_ct_launch(t,q->unpack,(workers+255)/256,1,256,1,args)) return -1;
        if (w->host && c->event_record(q->consumed[slot],c->stream)!=CUDA_SUCCESS)
            return nya_ct_error(t,"QLoRA staging completion event failed",1);

        size_t width=backward?rows:inputs, pitch=backward?outputs:inputs;
        size_t token_tile=q->chunk/width;
        for (size_t first=0;first<tokens;first+=token_tile) {
            size_t n=tokens-first<token_tile?tokens-first:token_tile;
            CUdeviceptr x=input+4*(first*pitch+(backward?start:0));
            if (!reuse && nya_ct_convert(t,x,n,width,pitch)) return -1;
            size_t ldc=backward?inputs:outputs;
            CUdeviceptr y=out+4*(first*ldc+(backward?0:start));
            /* CUDA_R_16BF=14, CUDA_R_32F=0, CUBLAS_COMPUTE_32F=68,
               CUBLAS_GEMM_DEFAULT=-1 in the dynamic cuBLAS ABI. */
            if (t->stats.kernel_launches>=t->fail_after ||
                q->gemm(c->blas.handle,backward?NYA_BLAS_N:NYA_BLAS_T,NYA_BLAS_N,
                    (int)(backward?inputs:rows),(int)n,(int)width,&alpha,
                    (void *)(uintptr_t)q->expanded,14,(int)inputs,
                    (void *)(uintptr_t)q->activations,14,(int)width,&beta,
                    (void *)(uintptr_t)y,0,(int)ldc,68,-1)!=NYA_BLAS_SUCCESS)
                return nya_ct_error(t,"QLoRA BF16 cuBLAS GEMM failed",1);
            ++t->stats.kernel_launches;
            ++t->stats.frozen_gemms;
        }
    }
    return 0;
}

/* Keep dense weights, trainable A/B and their gradients in FP32. For dW the two inputs
   are X and dY, and dWt += Xt * dY. All three calls use the compute stream. */
static int nya_ct_fp32_gemm(nya_cuda_train *t, CUdeviceptr out, CUdeviceptr a, CUdeviceptr b,
    int outputs, int inputs, int tokens, unsigned operation)
{
    nya_cuda_blas *blas=&t->cuda->blas;
    const float alpha=1, beta=operation?1:0;
    int m=operation?inputs:outputs, n=operation==2?outputs:tokens;
    int k=operation==2?tokens:operation?outputs:inputs;
    if (t->stats.kernel_launches>=t->fail_after ||
        (!t->batch.replay && blas->sgemm(blas->handle,operation?NYA_BLAS_N:NYA_BLAS_T,operation==2?NYA_BLAS_T:NYA_BLAS_N,
            m,n,k,&alpha,(const float *)(uintptr_t)a,inputs,(const float *)(uintptr_t)b,
            operation?outputs:inputs,&beta,(float *)(uintptr_t)out,m)!=NYA_BLAS_SUCCESS))
        return nya_ct_error(t,"training FP32 GEMM failed",1);
    ++t->stats.kernel_launches;
    return 0;
}

/* cuBLAS sees one [head_width,tokens] matrix per head. The physical layout
   interleaves heads inside each token, so a matrix column advances by the
   complete token width. Scratch probabilities are contiguous per head. */
typedef struct nya_ct_head_matrix {
    CUdeviceptr data;
    int leading;
    long long stride;
} nya_ct_head_matrix;

static int nya_ct_head_gemm(nya_cuda_train *t, int m, int n, int k, int batch,
    nya_blas_operation ta, nya_blas_operation tb, float alpha, nya_ct_head_matrix a,
    nya_ct_head_matrix b, float beta, nya_ct_head_matrix dst)
{
    if (t->stats.kernel_launches>=t->fail_after ||
        (!t->batch.replay && t->attention_blas.batched(t->cuda->blas.handle,ta,tb,m,n,k,&alpha,
            (const float *)(uintptr_t)a.data,a.leading,a.stride,
            (const float *)(uintptr_t)b.data,b.leading,b.stride,&beta,
            (float *)(uintptr_t)dst.data,dst.leading,dst.stride,batch)!=NYA_BLAS_SUCCESS))
        return nya_ct_error(t,"training attention batched SGEMM failed",1);
    ++t->stats.kernel_launches;
    return 0;
}

/* Bound the quadratic scratch to the conversion slab or dense arena tail.
   Long sequences and unsupported shapes retain the tiled exact kernel.
   Eligibility depends only on input shape so backward uses the same path. */
static int nya_ct_fast_attention(const nya_cuda_train *t, nya_train_attention_desc d)
{
    size_t n=d.q.rows, h=d.heads;
    size_t half=t->attention_blas.bytes/2;
    return t->attention_blas.batched && n<=512 && n>=16 && d.q.columns<=INT_MAX &&
           h/d.kv_heads<=8 && half>=255 && h*n<=(half-255)/sizeof(float)/n;
}
static int nya_ct_batched_attention(nya_cuda_train *t, nya_train_attention_desc d,
    CUdeviceptr query, CUdeviceptr key, CUdeviceptr value, CUdeviceptr groups, CUdeviceptr state,
    CUdeviceptr out_q, CUdeviceptr out_k, CUdeviceptr out_v, CUdeviceptr gradient, int backward)
{
    int n=(int)d.q.rows, h=(int)d.heads, kv=(int)d.kv_heads, width=(int)d.dimension, group=h/kv;
    size_t bytes=((size_t)h*(size_t)n*(size_t)n*4+255)&~(size_t)255;
    CUdeviceptr scores=t->attention_blas.scores;
    CUdeviceptr deriv=backward && (out_q || out_k)?scores+bytes:0;
    if (t->batch.blas) {
        size_t peak=(size_t)(scores-t->arena)+bytes*(deriv?2u:1u)+NYA_BLAS_WORKSPACE;
        if (peak>t->stats.peak_bytes) t->stats.peak_bytes=peak;
    }
    nya_ct_head_matrix k={key,kv*width,width},v={value,kv*width,width};
    nya_ct_head_matrix dk={out_k,kv*width,width},dv={out_v,kv*width,width};
    /* Each batched call visits one query head per KV group. This reuses the
       original K/V matrices without allocating repeated heads. */
    for (int g=0;g<group;++g) {
        size_t offset=(size_t)g*(size_t)width*4, column=(size_t)g*(size_t)n*(size_t)n*4;
        nya_ct_head_matrix q={query+offset,h*width,group*width};
        nya_ct_head_matrix p={scores+column,n,group*n*n};
        if (nya_ct_head_gemm(t,n,n,width,kv,NYA_BLAS_T,NYA_BLAS_N,d.scale,k,q,0,p)) return -1;
        if (deriv) {
            nya_ct_head_matrix dy={gradient+offset,h*width,group*width};
            nya_ct_head_matrix dp={deriv+column,n,group*n*n};
            if (nya_ct_head_gemm(t,n,n,width,kv,NYA_BLAS_T,NYA_BLAS_N,1,v,dy,0,dp)) return -1;
        }
    }
    unsigned long long window=d.window;
    void *args[]={&scores,&deriv,&groups,&state,&n,&h,&window,&d.scale,&backward};
    if (nya_ct_launch(t,t->attention_blas.softmax,(unsigned)(h*n),1,256,1,args)) return -1;
    for (int g=0;g<group;++g) {
        size_t offset=(size_t)g*(size_t)width*4, column=(size_t)g*(size_t)n*(size_t)n*4;
        nya_ct_head_matrix p={scores+column,n,group*n*n};
        nya_ct_head_matrix y={out_q+offset,h*width,group*width};
        if (!backward) {
            if (nya_ct_head_gemm(t,width,n,n,kv,NYA_BLAS_N,NYA_BLAS_N,1,v,p,0,y)) return -1;
        } else {
            /* Gradient destinations can already contain residual contributions.
               Group iterations accumulate K/V serially on one CUDA stream. */
            nya_ct_head_matrix q={query+offset,h*width,group*width};
            nya_ct_head_matrix dy={gradient+offset,h*width,group*width};
            nya_ct_head_matrix ds={deriv+column,n,group*n*n};
            if (out_q && nya_ct_head_gemm(t,width,n,n,kv,NYA_BLAS_N,NYA_BLAS_N,1,k,ds,1,y)) return -1;
            if (out_k && nya_ct_head_gemm(t,width,n,n,kv,NYA_BLAS_N,NYA_BLAS_T,1,q,ds,1,dk)) return -1;
            if (out_v && nya_ct_head_gemm(t,width,n,n,kv,NYA_BLAS_N,NYA_BLAS_T,1,dy,p,1,dv)) return -1;
        }
    }
    return 0;
}
