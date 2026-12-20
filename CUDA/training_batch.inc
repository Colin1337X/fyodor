/* Only the CLI wraps a dense microbatch. Public device calls outside a batch
   retain their individual context lifetimes, eager clears and exact kernels.
   The CLI owns one thread and one immutable dataset per training session. */
static void nya_ct_attention_init(nya_cuda_train *t,const char *option)
{
    nya_ct_attention_blas *a=&t->attention_blas;
    const char *mode=getenv(option);
    if ((!mode || strcmp(mode,"0")) &&
        !nya_cuda_symbol(t->cuda->blas.library,"cublasSgemmStridedBatched",&a->batched,sizeof(a->batched)) &&
        t->cuda->function_get(&a->softmax,t->cuda->module,"nya_train_qlora_softmax")!=CUDA_SUCCESS)
        a->batched=NULL;
}

/* During graph construction no kernels consume the scratch allocations.
   Clear each contiguous run once, including padding, before a host transfer
   or the first reader. Never cover an earlier upload or a persistent tensor. */
static int nya_ct_batch_flush(nya_cuda_train *t)
{
    if (!t->batch.preparing || t->batch.zero_from>=t->stats.used_bytes) return 0;
    size_t first=(t->batch.zero_from+255)&~(size_t)255;
    if (first>=t->stats.used_bytes) return nya_ct_error(t,"invalid scratch clear range",1);
    nya_cuda_train_buffer run={.memory=t->arena+first,.bytes=t->stats.used_bytes-first};
    t->batch.zero_from=t->stats.used_bytes;
    return nya_ct_zero_buffer(t,&run);
}

/* Borrow the unused arena tail for vendor scratch only after the final graph
   allocation. If it does not fit, keep the original tiled Fyodor kernels. */
static int nya_ct_batch_ready(nya_cuda_train *t)
{
    nya_ct_batch_state *b=&t->batch;
    if (nya_ct_batch_flush(t)) return -1;
    b->preparing=0;
    if (t->stats.buffers-t->scope_buffers>1024) b->key=0;
    if (!t->cuda->blas.handle || t->stats.capacity_bytes<NYA_BLAS_WORKSPACE) return 0;
    size_t offset=(t->stats.capacity_bytes-NYA_BLAS_WORKSPACE)&~(size_t)255;
    if (offset<t->stats.used_bytes) return 0;
    CUdeviceptr workspace=t->arena+offset;
    if (t->cuda->blas.set_workspace(t->cuda->blas.handle,(void *)(uintptr_t)workspace,NYA_BLAS_WORKSPACE)!=NYA_BLAS_SUCCESS)
        return nya_ct_error(t,"training cuBLAS workspace setup failed",1);
    b->blas=1;
    size_t first=(t->stats.used_bytes+255)&~(size_t)255;
    t->attention_blas.scores=t->arena+first;
    t->attention_blas.bytes=offset-first;
    size_t peak=first+NYA_BLAS_WORKSPACE;
    if (peak>t->stats.peak_bytes) t->stats.peak_bytes=peak;
    return 0;
}

/* A different record, different scratch layout or changing accumulation
   weight must never share a capture. Uploads, timing events, observations,
   clipping and optimizer updates remain outside the two compute graphs.
   On replay the normal C walk still validates every descriptor, advances
   the tensor state and counts launches, but dispatches just one executable. */
static int nya_ct_batch_start(nya_cuda_train *t,int backward)
{
    nya_ct_batch_state *b=&t->batch;
    if (!b->key) return 0;
    nya_ct_record *r=&b->records[b->key-1][backward];
    if (r->executable) {
        if (r->start!=t->scope_bytes || r->end!=t->stats.used_bytes || r->buffers!=t->stats.buffers)
            return 0;
        b->replay=1;
    } else {
        if (t->cuda->capture_begin(t->cuda->stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)!=CUDA_SUCCESS) {
            b->key=0; b->graphs=0; return 0;
        }
        b->capture=1;
        r->start=t->scope_bytes; r->end=t->stats.used_bytes; r->buffers=t->stats.buffers;
    }
    b->first_launch=t->stats.kernel_launches;
    b->record=r;
    return 0;
}

static int nya_ct_batch_submit(nya_cuda_train *t)
{
    nya_ct_batch_state *b=&t->batch;
    nya_ct_record *r=b->record;
    if (!r) return 0;
    nya_cuda_context *c=t->cuda;
    uint64_t count=t->stats.kernel_launches-b->first_launch;
    int replay=b->replay;
    b->record=NULL;
    if (b->capture) {
        b->capture=0;
        CUgraph graph=NULL;
        CUresult status=c->capture_end(c->stream,&graph);
        if (status==CUDA_SUCCESS) status=c->graph_instantiate(&r->executable,graph,0);
        if (graph) c->graph_free(graph);
        if (status!=CUDA_SUCCESS)
            return nya_ct_error(t,"training graph capture failed (NYA_TRAIN_CUDA_GRAPHS=0 disables capture)",1);
        r->launches=count;
    } else {
        b->replay=0;
        if (count!=r->launches) return nya_ct_error(t,"training graph launch count changed",1);
    }
    if (c->graph_launch(r->executable,c->stream)!=CUDA_SUCCESS)
        return nya_ct_error(t,"training graph launch failed",1);
    if (replay) ++b->replays; else ++b->captures;
    return 0;
}

static int nya_ct_batch(void *context,nya_train_batch_stage stage,size_t key)
{
    nya_cuda_train *t=context;
    nya_ct_batch_state *b=&t->batch;
    if (stage==NYA_BATCH_OPEN) {
        if (b->active || t->scope || t->qlora_device || t->qlora)
            return nya_ct_error(t,"invalid dense batch scope",0);
        if (nya_ct_enter(t)) return -1;
        if (!b->initialized) {
            const char *mode=getenv("NYA_TRAIN_CUDA_GRAPHS");
            b->graphs=(!mode || strcmp(mode,"0")) && !getenv("NYA_TRAIN_PROFILE") &&
                !t->cuda->reference && t->fail_after==UINT64_MAX;
            nya_blas_open(t->cuda);
            if (t->cuda->blas.handle) nya_ct_attention_init(t,"NYA_TRAIN_CUDA_ATTENTION");
            b->initialized=1;
        }
        b->active=b->preparing=1;
        b->zero_from=t->stats.used_bytes;
        b->key=b->graphs && key<=NYA_CT_RECORDS ? key : 0;
        return 0;
    }
    if (!b->active) return nya_ct_error(t,"missing dense batch scope",0);
    if (stage==NYA_BATCH_CLOSE) {
        if (b->capture) {
            CUgraph discarded=NULL;
            t->cuda->capture_end(t->cuda->stream,&discarded);
            if (discarded) t->cuda->graph_free(discarded);
        }
        b->active=b->preparing=b->capture=b->replay=b->blas=0;
        b->record=NULL;
        t->attention_blas.bytes=0;
        return nya_ct_leave(t,t->stats.failed?-1:0);
    }
    if (t->stats.failed) return -1;
    if (stage==NYA_BATCH_READY) return nya_ct_batch_ready(t);
    if (stage==NYA_BATCH_FORWARD || stage==NYA_BATCH_BACKWARD)
        return nya_ct_batch_start(t,stage==NYA_BATCH_BACKWARD);
    if (stage==NYA_BATCH_SUBMIT) return nya_ct_batch_submit(t);
    return nya_ct_error(t,"invalid dense batch stage",0);
}
