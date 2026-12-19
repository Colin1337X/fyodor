#include "compute_backend.h"
#include <stdlib.h>
#include <string.h>

struct nya_compute_context { const nya_backend_interface *api; void *state; };
struct nya_compute_plan { const nya_backend_interface *api; void *state; };
#ifdef NYA_ENABLE_CUDA
const nya_backend_interface *nya_cuda_backend(void);
#endif
#ifdef NYA_ENABLE_VULKAN
const nya_backend_interface *nya_vulkan_backend(void);
#endif
#ifdef NYA_ENABLE_ROCM
const nya_backend_interface *nya_rocm_backend(void);
#endif
#ifdef NYA_ENABLE_MLX
const nya_backend_interface *nya_mlx_backend(void);
#endif
typedef const nya_backend_interface *(*nya_backend_factory)(void);
const nya_backend_interface *nya_cpu_backend(void);

/* A known name stays discoverable in builds that omit its factory. */
static const struct {
    const char *name;
    nya_backend_factory factory;
} providers[] = {
    {"cpu", nya_cpu_backend},
#ifdef NYA_ENABLE_CUDA
    {"cuda", nya_cuda_backend},
#else
    {"cuda", NULL},
#endif
#ifdef NYA_ENABLE_VULKAN
    {"vulkan", nya_vulkan_backend},
#else
    {"vulkan", NULL},
#endif
#ifdef NYA_ENABLE_ROCM
    {"rocm", nya_rocm_backend},
#else
    {"rocm", NULL},
#endif
#ifdef NYA_ENABLE_MLX
    {"mlx", nya_mlx_backend},
#else
    {"mlx", NULL},
#endif
};

static const size_t provider_count = sizeof(providers) / sizeof(providers[0]);

static size_t find_provider(const char *name)
{
    if (name) {
        for (size_t i = 0; i < provider_count; ++i)
            if (!strcmp(name, providers[i].name)) return i;
    }
    return provider_count;
}

nya_compute_context *nya_compute_create(void) { return nya_compute_create_for(getenv("NYA_COMPUTE")); }
int nya_compute_backend_known(const char *provider)
{
    return find_provider(provider) < provider_count;
}
int nya_compute_backend_compiled(const char *provider)
{
    const size_t i = find_provider(provider);
    return i < provider_count && providers[i].factory != NULL;
}
unsigned nya_compute_backend_features(const char *provider)
{
    const size_t i = find_provider(provider);
    if (i == provider_count || !providers[i].factory) return 0;
    const nya_backend_interface *api = providers[i].factory();
    unsigned features = api->capabilities;
    if (api->attention_f32) features |= NYA_COMPUTE_ATTENTION;
    if (api->ffn_f32) features |= NYA_COMPUTE_FFN;
    if (api->plan_prefill) features |= NYA_COMPUTE_PREFILL;
    if (api->plan_verify) features |= NYA_COMPUTE_VERIFY;
    if (api->plan_rewind) features |= NYA_COMPUTE_REWIND;
    if (api->plan_hidden && api->plan_borrow_attention) features |= NYA_COMPUTE_BORROW;
    if (api->plan_read_kv) features |= NYA_COMPUTE_READ_KV;
    return features;
}
void nya_compute_context_stats(const nya_compute_context *c, nya_compute_stats *stats)
{
    if (!stats) return;
    memset(stats,0,sizeof(*stats));
    if (c && c->api->context_stats) c->api->context_stats(c->state,stats);
}
int nya_compute_ffn_f32(nya_compute_context *c, const nya_compute_ffn *f)
{
    if(!c || !f || !f->gate || !f->up || !f->down || !f->input || !f->output ||
       !f->width || !f->hidden || f->gelu>1 || !c->api->ffn_f32) return -1;
    return c->api->ffn_f32(c->state,f);
}
nya_compute_context *nya_compute_create_for(const char *selection)
{
    return nya_compute_create_for_status(selection, NULL);
}
nya_compute_context *nya_compute_create_for_status(const char *selection,
    nya_compute_open_status *status)
{
    const size_t i = find_provider(selection ? selection : "cpu");
    if (i == provider_count) {
        if (status) *status = NYA_COMPUTE_OPEN_UNKNOWN_PROVIDER;
        return NULL;
    }
    if (!providers[i].factory) {
        if (status) *status = NYA_COMPUTE_OPEN_NOT_COMPILED;
        return NULL;
    }
    nya_compute_context *c = calloc(1, sizeof(*c));
    if (!c) {
        if (status) *status = NYA_COMPUTE_OPEN_NO_MEMORY;
        return NULL;
    }
    c->api = providers[i].factory();
    c->state = c->api->create();
    if (!c->state || !c->api->active(c->state)) {
        if (c->state) c->api->destroy(c->state);
        free(c);
        if (status) *status = NYA_COMPUTE_OPEN_INIT_FAILED;
        return NULL;
    }
    if (status) *status = NYA_COMPUTE_OPEN_READY;
    return c;
}
void nya_compute_free(nya_compute_context *c)
{
    if (c != NULL) { c->api->destroy(c->state); free(c); }
}
const char *nya_compute_name(const nya_compute_context *c)
{
    return c != NULL && c->api->active(c->state) ? c->api->name : "cpu";
}
unsigned nya_compute_capabilities(const nya_compute_context *c)
{
    return c != NULL && c->api->active(c->state) ? c->api->capabilities : 0;
}
int nya_compute_matvec_typed(nya_compute_context *c, const void *w, size_t rows,
    size_t cols, unsigned type, const float *x, float *y)
{
    return c != NULL && c->api->active(c->state) ? c->api->matvec(c->state, w, rows, cols, type, x, y) : -1;
}
int nya_compute_matvec(nya_compute_context *c, const void *w, size_t rows, size_t cols, const float *x, float *y)
{
    return nya_compute_matvec_typed(c, w, rows, cols, 0, x, y);
}
int nya_compute_matmul_typed(nya_compute_context *c, const void *w, size_t rows, size_t cols,
    unsigned type, const float *x, float *y, size_t batch)
{
    return c != NULL && c->api->active(c->state) && c->api->matmul != NULL ?
        c->api->matmul(c->state, w, rows, cols, type, x, y, batch) : -1;
}
int nya_compute_attention_f32(nya_compute_context *c, const nya_compute_attention *a)
{
    return c && c->api->active(c->state) && c->api->attention_f32 ? c->api->attention_f32(c->state,a) : -1;
}
nya_compute_plan *nya_compute_plan_create(nya_compute_context *c, const struct nya_llm_context *model, size_t capacity)
{
    if (c == NULL || !c->api->active(c->state) || c->api->plan_create == NULL) return NULL;
    nya_compute_plan *p = (nya_compute_plan *)calloc(1, sizeof(*p));
    if (p == NULL) return NULL;
    p->api = c->api; p->state = c->api->plan_create(c->state, model, capacity);
    if (p->state != NULL) return p;
    free(p); return NULL;
}
void nya_compute_plan_free(nya_compute_plan *p)
{
    if (p != NULL) { p->api->plan_free(p->state); free(p); }
}
int nya_compute_plan_token(nya_compute_plan *p, unsigned int token, size_t position, int logits, float *output)
{
    return p != NULL ? p->api->plan_token(p->state, token, position, logits, output) : -1;
}
int nya_compute_plan_prefill(nya_compute_plan *p, const unsigned int *tokens, size_t count, size_t position, float *output)
{
    return p != NULL && p->api->plan_prefill != NULL ? p->api->plan_prefill(p->state, tokens, count, position, output) : -1;
}
int nya_compute_plan_can_borrow(const nya_compute_plan *p)
{ return p && p->api->plan_hidden && p->api->plan_borrow_attention; }
int nya_compute_plan_hidden(nya_compute_plan *p,float *out,size_t elements)
{ return p && p->api->plan_hidden ? p->api->plan_hidden(p->state,out,elements) : -1; }
int nya_compute_plan_borrow_attention(nya_compute_plan *p,size_t layer,size_t prefix,
    const float *query,size_t heads,size_t window,float *out,size_t elements)
{ return p && p->api->plan_borrow_attention ? p->api->plan_borrow_attention(p->state,layer,prefix,query,heads,window,out,elements) : -1; }
int nya_compute_plan_can_rewind(const nya_compute_plan *p)
{ return p && p->api->plan_rewind != NULL; }
int nya_compute_plan_rewind(nya_compute_plan *p, size_t position)
{ return p && p->api->plan_rewind ? p->api->plan_rewind(p->state,position) : -1; }
int nya_compute_plan_can_verify(const nya_compute_plan *p)
{ return p && p->api->plan_verify != NULL; }
int nya_compute_plan_verify(nya_compute_plan *p, const unsigned int *tokens,
    size_t count, size_t position, float *output, size_t elements)
{
    return nya_compute_plan_can_verify(p) ? p->api->plan_verify(p->state,tokens,count,position,output,elements) : -1;
}
void nya_compute_plan_stats(const nya_compute_plan *p, nya_compute_stats *stats)
{
    if (stats == NULL) return;
    memset(stats, 0, sizeof(*stats));
    if (p != NULL && p->api->plan_stats != NULL) p->api->plan_stats(p->state, stats);
}
/* Provider-owned indexing and validity checks prevent exposing raw pointers. */
int nya_compute_plan_read_kv(nya_compute_plan *p, size_t layer, size_t position,
    size_t count, float *keys, float *values, size_t elements)
{
    return p && p->api->plan_read_kv ? p->api->plan_read_kv(p->state,layer,position,count,keys,values,elements) : -1;
}
int nya_compute_vulkan_compiled(void)
{
    return nya_compute_backend_compiled("vulkan");
}
int nya_compute_cuda_compiled(void)
{
    return nya_compute_backend_compiled("cuda");
}
