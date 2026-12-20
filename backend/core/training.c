#include "training.h"
#include "training_internal.h"
#include "training_parameter.h"
#include "training_graph_device.h"
#include "train_clock.h"
#include "train_executor.h"
#include "cpu_kernels.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* MinGW's static trigonometric routines can lose argument-reduction accuracy
   for huge finite angles. The already-linked Windows CRT imports retain it.
   Keep the ordinary-angle path and non-MinGW platforms on standard C math. */
#if defined(__MINGW32__)
extern double (*__imp_cos)(double);
extern double (*__imp_sin)(double);
#endif
static void tr_rope_trig(double angle, double *co, double *si)
{
#if defined(__MINGW32__)
    if (fabs(angle) >= 0x1p16) { *co=__imp_cos(angle); *si=__imp_sin(angle); return; }
#endif
    *co=cos(angle); *si=sin(angle);
}

enum nya_train_op { TR_INPUT, TR_LEAF, TR_ADD, TR_MUL, TR_SCALE, TR_LINEAR,
    TR_GELU, TR_SILU, TR_RMS, TR_EMBED, TR_LOGP, TR_DPO, TR_RESHAPE, TR_ROPE, TR_ATTENTION, TR_MAPPED_LINEAR,
    TR_SOFTCAP, TR_SLICE };

typedef struct tr_block_buffer {
    struct tr_block_buffer *next;
    nya_train_buffer buffer;
    size_t count;
    int gradient, busy;
} tr_block_buffer;

struct nya_train_tensor {
    nya_train_graph *graph;
    struct nya_train_tensor *previous, *a, *b, *c;
    enum nya_train_op operation;
    size_t rows, columns, count;
    float *data, *gradient;
    uint32_t *indices;
    unsigned char *mask;
    float *saved;
    double *scratch;
    size_t dimensions[4];
    const nya_llm_tensor *mapped;
    double scalar;
    int borrowed;
    nya_train_parameter *parameter;
    struct nya_train_tensor *next;
    nya_train_buffer device_data, device_gradient, state, metadata, extra, workspace;
    double reference_chosen, reference_rejected;
    /* Only intermediate nodes in a packed decoder block defer allocation. */
    int local, needs_gradient, save_value;
    nya_train_tensor *final_reader, *first_writer, *replay;
    nya_train_buffer alternate_residual;
    double terminal_cap;
    tr_block_buffer *data_slot, *gradient_slot;
};

enum { TR_MATRIX_PROFILE_CAPACITY = 64 };
struct tr_matrix_profile {
    size_t inputs, outputs, tokens, calls[2];
    unsigned type;
    int mapped, dx, dw;
    double seconds[2];
};

struct nya_train_graph {
    nya_train_executor *executor;
    nya_train_tensor *last;
    size_t used, limit;
    int backward, profile, evaluation;
    size_t allocations;
    size_t mapped_columns;
    float *mapped_scratch;
    double forward_linear, forward_mapped, backward_seconds[TR_SLICE + 1];
    double resident_forward_seconds[TR_SLICE + 1];
    size_t resident_forward_calls[TR_SLICE + 1], resident_backward_calls[TR_SLICE + 1];
    char error[160];
    nya_train_session *session;
    nya_train_device *device;
    nya_train_scope scope;
    nya_train_buffer seed;
    nya_train_tensor *first, *executed;
    nya_train_tensor *block_input;
    tr_block_buffer *pool;
    nya_train_buffer attention_scratch;
    size_t attention_bytes;
    struct tr_matrix_profile *matrix_profile;
};

/* Diagnostics only: bounded shape attribution with a final overflow bucket.
   Optional allocation failure preserves the existing aggregate profile. */
static void tr_profile_matrix(nya_train_tensor *t, int backward, double seconds)
{
    nya_train_graph *g=t->graph;
    if (!g->matrix_profile || (t->operation!=TR_LINEAR && t->operation!=TR_MAPPED_LINEAR)) return;
    int mapped=t->operation==TR_MAPPED_LINEAR;
    unsigned type=mapped?t->mapped->type:0;
    int dx=t->a->device_gradient!=0, dw=!mapped && t->b->device_gradient!=0;
    size_t i=0;
    for (;i<TR_MATRIX_PROFILE_CAPACITY-1;++i) {
        struct tr_matrix_profile *p=&g->matrix_profile[i];
        if (!p->calls[0] && !p->calls[1]) {
            p->inputs=t->a->columns; p->outputs=t->columns; p->tokens=t->rows;
            p->type=type; p->mapped=mapped; p->dx=dx; p->dw=dw; break;
        }
        if (p->inputs==t->a->columns && p->outputs==t->columns && p->tokens==t->rows &&
            p->type==type && p->mapped==mapped && p->dx==dx && p->dw==dw) break;
    }
    ++g->matrix_profile[i].calls[backward];
    g->matrix_profile[i].seconds[backward]+=seconds;
}

static int tr_gradient(const nya_train_tensor *t) { return t && (t->gradient || t->device_gradient || t->needs_gradient); }
static int tr_gpu_backward(nya_train_tensor *loss);
static const float *tr_gpu_data(nya_train_tensor *t);
static nya_train_tensor *tr_gpu_prepare(nya_train_tensor *t);

static void tr_error(nya_train_graph *g, const char *text)
{
    if (g != NULL && g->error[0] == '\0') snprintf(g->error, sizeof(g->error), "%s", text);
}

void nya_train_graph_fail(nya_train_graph *g, const char *text) { tr_error(g, text); }

/* Every intermediate allocation is charged to a caller-set graph budget. Failed
   construction stays on the graph's cleanup list, so short-circuited operation
   chains cannot leak partially allocated nodes. */
static void *tr_alloc(nya_train_graph *g, size_t count, size_t width)
{
    if (g == NULL || g->error[0] != '\0') return NULL;
    if (count == 0 || width == 0 || count > SIZE_MAX / width || count * width > g->limit - g->used) {
        tr_error(g, "training graph memory budget exceeded"); return NULL;
    }
    void *p = calloc(count, width);
    if (p == NULL) { tr_error(g, "training graph allocation failed"); return NULL; }
    g->used += count * width;
    ++g->allocations;
    return p;
}

static nya_train_buffer tr_gpu_alloc(nya_train_graph *g,size_t count,size_t width)
{
    if (!g || g->error[0]) return 0;
    if (!count || !width || count>SIZE_MAX/width || count*width>g->limit-g->used) {
        tr_error(g,"resident graph memory budget exceeded"); return 0;
    }
    nya_train_buffer buffer=nya_train_device_alloc(g->device,count*width);
    if (!buffer) tr_error(g,nya_train_device_error(g->device));
    else { g->used+=count*width; ++g->allocations; }
    return buffer;
}
static nya_train_buffer tr_gpu_upload(nya_train_graph *g,const void *data,size_t count,size_t width)
{
    nya_train_buffer buffer=tr_gpu_alloc(g,count,width);
    if (buffer && nya_train_device_write(g->device,buffer,0,data,count*width)) {
        tr_error(g,nya_train_device_error(g->device)); return 0;
    }
    return buffer;
}
static nya_train_indices tr_gpu_indices(nya_train_graph *g,const uint32_t *ids,size_t count,size_t rows)
{
    /* Upper bound includes one group per token; the sealed map may be smaller
       when IDs repeat. Charge this conservative bound to the graph budget. */
    if (g->error[0]) return 0;
    if (!count || count>(SIZE_MAX-4)/16 || count*16+4>g->limit-g->used) {
        tr_error(g,"resident token map exceeds graph memory budget"); return 0;
    }
    nya_train_indices map=nya_train_device_indices(g->device,ids,count,rows);
    if (!map) tr_error(g,nya_train_device_error(g->device));
    else { g->used+=count*16+4; ++g->allocations; }
    return map;
}

static nya_train_tensor *tr_node(nya_train_graph *g, size_t rows, size_t columns, int gradient, int borrowed)
{
    if (g == NULL) return NULL;
    if (g->evaluation) gradient = 0;
    if (g->backward || rows == 0 || columns == 0 || rows > SIZE_MAX / columns || rows*columns>SIZE_MAX/sizeof(float)) {
        tr_error(g, "invalid tensor shape or graph already used for backward"); return NULL;
    }
    nya_train_tensor *t = (nya_train_tensor *)tr_alloc(g, 1, sizeof(*t));
    if (t == NULL) return NULL;
    t->graph = g; t->rows = rows; t->columns = columns; t->count = rows * columns;
    t->previous = g->last;
    if (g->last) g->last->next=t; else g->first=t;
    g->last = t; t->borrowed = borrowed;
    if (!borrowed) {
        if (g->device) {
            if (g->block_input) {
                t->local=1;
                t->needs_gradient=gradient;
                return t;
            }
            t->device_data=tr_gpu_alloc(g,t->count,4);
            if (gradient) t->device_gradient=tr_gpu_alloc(g,t->count,4);
            return t->device_data && (!gradient || t->device_gradient) ? t : NULL;
        }
        t->data = (float *)tr_alloc(g, t->count, sizeof(float));
        if (gradient) t->gradient = (float *)tr_alloc(g, t->count, sizeof(float));
        if (t->data == NULL || (gradient && !tr_gradient(t))) return NULL;
    }
    return t;
}

static nya_train_tensor *tr_finite(nya_train_tensor *t)
{
    if (t && t->graph->device) return t;
    if (t != NULL) for (size_t i = 0; i < t->count; ++i) if (!isfinite(t->data[i])) {
        tr_error(t->graph, "training operation produced a non-finite value"); return NULL;
    }
    return t;
}

nya_train_graph *nya_train_graph_create_with_executor(size_t limit, nya_train_executor *executor)
{
    if (limit < sizeof(nya_train_graph)) return NULL;
    nya_train_graph *g = (nya_train_graph *)calloc(1, sizeof(*g));
    if (g != NULL) {
        g->limit = limit; g->used = sizeof(*g); g->executor = executor;
        const char *profile = getenv("NYA_TRAIN_PROFILE");
        g->profile = profile != NULL && strcmp(profile,"1") == 0;
    }
    return g;
}

nya_train_graph *nya_train_graph_create(size_t limit)
{
    return nya_train_graph_create_with_executor(limit,NULL);
}

nya_train_graph *nya_train_graph_create_for_evaluation(size_t limit, nya_train_executor *executor)
{
    nya_train_graph *g = nya_train_graph_create_with_executor(limit,executor);
    if (g != NULL) g->evaluation = 1;
    return g;
}

nya_train_graph *nya_train_graph_create_resident(size_t limit,nya_train_session *session,int evaluation)
{
    if (!session || (evaluation!=0 && evaluation!=1)) return NULL;
    nya_train_graph *g=nya_train_graph_create(limit);
    if (!g) return NULL;
    g->scope=nya_train_session_graph_begin(session,evaluation);
    if (!g->scope) { free(g); return NULL; }
    g->session=session; g->device=nya_train_session_device(session); g->evaluation=evaluation;
    if (g->profile) g->matrix_profile=calloc(TR_MATRIX_PROFILE_CAPACITY,sizeof(*g->matrix_profile));
    float one=1;
    g->seed=tr_gpu_upload(g,&one,1,4);
    if (!g->seed) { nya_train_graph_free(g); return NULL; }
    return g;
}

/* Avoid worker wakeups for small operations. Compare the product without
   overflowing, even for shape descriptors close to SIZE_MAX. */
static int tr_parallel_work(size_t rows, size_t columns, size_t tokens)
{
    const size_t threshold = 1024*1024;
    if (!rows || !columns || !tokens) return 0;
    if (rows > threshold/columns) return 1;
    size_t matrix = rows*columns;
    return tokens >= threshold/matrix+(threshold%matrix != 0);
}

void nya_train_graph_free(nya_train_graph *g)
{
    if (g == NULL) return;
    if (g->profile) {
        static const char *names[] = {"input","leaf","add","mul","scale","linear",
            "gelu","silu","rms","embed","logp","dpo","reshape","rope","attention",
            "mapped_linear","softcap","slice"};
        if (g->device) {
            fprintf(stderr,"train_profile_resident timing=synchronized_host_diagnostic graph_bytes=%zu allocations=%zu",g->used,g->allocations);
            for (size_t i=0;i<=TR_SLICE;++i) {
                if (g->resident_forward_calls[i]) fprintf(stderr," forward_%s_ms=%.6f forward_%s_calls=%zu",
                    names[i],g->resident_forward_seconds[i]*1000,names[i],g->resident_forward_calls[i]);
                if (g->resident_backward_calls[i]) fprintf(stderr," backward_%s_ms=%.6f backward_%s_calls=%zu",
                    names[i],g->backward_seconds[i]*1000,names[i],g->resident_backward_calls[i]);
            }
        } else {
            fprintf(stderr,"train_profile graph_bytes=%zu allocations=%zu forward_linear_ms=%.6f forward_mapped_ms=%.6f",
                g->used,g->allocations,g->forward_linear*1000,g->forward_mapped*1000);
            for (size_t i = 0; i <= TR_SLICE; ++i)
                if (g->backward_seconds[i] > 0) fprintf(stderr," backward_%s_ms=%.6f",names[i],g->backward_seconds[i]*1000);
        }
        fputc('\n',stderr);
        if (g->device) {
            fprintf(stderr,"train_profile_matrix_table available=%d capacity=%d bytes=%zu\n",
                g->matrix_profile!=NULL,TR_MATRIX_PROFILE_CAPACITY,
                g->matrix_profile?TR_MATRIX_PROFILE_CAPACITY*sizeof(*g->matrix_profile):0);
            if (g->matrix_profile) for (size_t i=0;i<TR_MATRIX_PROFILE_CAPACITY;++i) {
                const struct tr_matrix_profile *p=&g->matrix_profile[i];
                if (!p->calls[0] && !p->calls[1]) continue;
                fprintf(stderr,"train_profile_matrix timing=synchronized_host_diagnostic overflow=%d mapped=%d type=%u inputs=%zu outputs=%zu tokens=%zu dx=%d dw=%d forward_calls=%zu forward_ms=%.6f backward_calls=%zu backward_ms=%.6f\n",
                    i==TR_MATRIX_PROFILE_CAPACITY-1,p->mapped,p->type,p->inputs,p->outputs,p->tokens,
                    p->dx,p->dw,p->calls[0],p->seconds[0]*1000,p->calls[1],p->seconds[1]*1000);
            }
        }
    }
    nya_train_tensor *t = g->last;
    while (t != NULL) {
        nya_train_tensor *previous = t->previous;
        if (g->device || !t->borrowed) { free(t->data); free(t->gradient); }
        if (t->parameter) { --t->parameter->cpu_leaves; nya_train_parameter_free(t->parameter); }
        free(t->indices); free(t->mask); free(t->saved); free(t->scratch); free(t); t = previous;
    }
    if (g->session) {
        if (g->error[0] || (!g->evaluation && !g->backward)) nya_train_session_graph_fail(g->session);
        nya_train_session_graph_end(g->session,g->scope);
    }
    while (g->pool) { tr_block_buffer *next=g->pool->next; free(g->pool); g->pool=next; }
    free(g->matrix_profile); free(g->mapped_scratch); free(g);
}

const char *nya_train_error(const nya_train_graph *g) { return g == NULL ? "missing training graph" : g->error; }
size_t nya_train_memory_used(const nya_train_graph *g) { return g == NULL ? 0 : g->used; }

nya_train_parameter *nya_train_parameter_create(size_t rows, size_t columns, const float *initial)
{
    if (rows == 0 || columns == 0 || rows > SIZE_MAX / columns || rows * columns > SIZE_MAX / sizeof(float)) return NULL;
    size_t count = rows * columns;
    if (initial != NULL) for (size_t i = 0; i < count; ++i) if (!isfinite(initial[i])) return NULL;
    nya_train_parameter *p = (nya_train_parameter *)calloc(1, sizeof(*p));
    if (p == NULL) return NULL;
    p->rows = rows; p->columns = columns; p->count = count; p->references = 1;
    p->data = (float *)calloc(count, sizeof(float)); p->gradient = (float *)calloc(count, sizeof(float));
    p->moment = (float *)calloc(count, sizeof(float)); p->variance = (float *)calloc(count, sizeof(float));
    if (p->data == NULL || p->gradient == NULL || p->moment == NULL || p->variance == NULL) {
        nya_train_parameter_free(p); return NULL;
    }
    if (initial != NULL) memcpy(p->data, initial, count * sizeof(float));
    return p;
}

void nya_train_parameter_free(nya_train_parameter *p)
{
    if (p == NULL) return;
    if (--p->references != 0) return;
    free(p->data); free(p->gradient); free(p->moment); free(p->variance); free(p);
}
float *nya_train_parameter_data(nya_train_parameter *p) { return p == NULL || p->resident_owner ? NULL : p->data; }
const float *nya_train_parameter_gradient(const nya_train_parameter *p) { return p == NULL || p->resident_owner ? NULL : p->gradient; }
void nya_train_zero_grad(nya_train_parameter *p) { if (p != NULL && !p->resident_owner) memset(p->gradient, 0, p->count * sizeof(float)); }

nya_train_tensor *nya_train_input(nya_train_graph *g, size_t rows, size_t columns, const float *data)
{
    if (data == NULL) { tr_error(g, "missing training input"); return NULL; }
    nya_train_tensor *t = tr_node(g, rows, columns, 0, 0);
    if (t == NULL) return NULL;
    if (g->device) {
        for (size_t i=0;i<t->count;++i) if (!isfinite(data[i])) { tr_error(g,"non-finite resident graph input"); return NULL; }
        if (nya_train_device_write(g->device,t->device_data,0,data,t->count*4)) { tr_error(g,nya_train_device_error(g->device)); return NULL; }
        return t;
    }
    memcpy(t->data, data, t->count * sizeof(float));
    return tr_finite(t);
}

nya_train_tensor *nya_train_leaf(nya_train_graph *g, nya_train_parameter *p)
{
    if (p == NULL) { tr_error(g, "missing training parameter"); return NULL; }
    if (g && g->device) {
        nya_train_adamw_tensor binding;
        if (nya_train_session_parameter(g->session,p,&binding)) { tr_error(g,nya_train_session_error(g->session)); return NULL; }
        nya_train_tensor *t=tr_node(g,p->rows,p->columns,1,1);
        if (!t) return NULL;
        t->operation=TR_LEAF; t->device_data=binding.values; t->device_gradient=g->evaluation?0:binding.gradient;
        return t;
    }
    if (p->resident_owner) { tr_error(g, "training parameter is owned by a resident session"); return NULL; }
    if (p->references == SIZE_MAX || p->cpu_leaves == SIZE_MAX) { tr_error(g, "too many parameter references"); return NULL; }
    nya_train_tensor *t = tr_node(g, p->rows, p->columns, 1, 1);
    if (t == NULL) return NULL;
    t->operation = TR_LEAF; t->data = p->data; t->gradient = g->evaluation ? NULL : p->gradient;
    t->parameter = p; ++p->references; ++p->cpu_leaves;
    return tr_finite(t);
}
const float *nya_train_data(const nya_train_tensor *t)
{ return t == NULL ? NULL : t->graph->device ? tr_gpu_data((nya_train_tensor *)t) : t->data; }
size_t nya_train_rows(const nya_train_tensor *t) { return t == NULL ? 0 : t->rows; }
size_t nya_train_columns(const nya_train_tensor *t) { return t == NULL ? 0 : t->columns; }

/* Broadcast indexing is also used during backward: all expanded rows sum into
   the original scalar/vector gradient instead of overwriting one another. */
static size_t tr_index(const nya_train_tensor *t, size_t row, size_t col)
{
    return (t->rows == 1 ? 0 : row) * t->columns + (t->columns == 1 ? 0 : col);
}
static nya_train_tensor *tr_binary(nya_train_tensor *a, nya_train_tensor *b, enum nya_train_op op)
{
    if (a == NULL || b == NULL) return NULL;
    if (a->graph != b->graph || (a->rows != b->rows && a->rows != 1 && b->rows != 1) ||
        (a->columns != b->columns && a->columns != 1 && b->columns != 1)) {
        tr_error(a->graph, "incompatible binary tensor shapes or graphs"); return NULL;
    }
    size_t rows = a->rows > b->rows ? a->rows : b->rows, columns = a->columns > b->columns ? a->columns : b->columns;
    nya_train_tensor *t = tr_node(a->graph, rows, columns, tr_gradient(a) || tr_gradient(b), 0);
    if (t == NULL) return NULL;
    t->a = a; t->b = b; t->operation = op;
    if (t->graph->device) return tr_gpu_prepare(t);
    for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < columns; ++j) {
        float x = a->data[tr_index(a, i, j)], y = b->data[tr_index(b, i, j)];
        t->data[i * columns + j] = op == TR_ADD ? x + y : x * y;
    }
    return tr_finite(t);
}
nya_train_tensor *nya_train_add(nya_train_tensor *a, nya_train_tensor *b) { return tr_binary(a, b, TR_ADD); }
nya_train_tensor *nya_train_mul(nya_train_tensor *a, nya_train_tensor *b) { return tr_binary(a, b, TR_MUL); }

static nya_train_tensor *tr_unary(nya_train_tensor *a, enum nya_train_op op, double scalar)
{
    if (a == NULL) return NULL;
    if (!isfinite(scalar)) { tr_error(a->graph, "non-finite operation parameter"); return NULL; }
    nya_train_tensor *t = tr_node(a->graph, a->rows, a->columns, tr_gradient(a), 0);
    if (t == NULL) return NULL;
    t->a = a; t->operation = op; t->scalar = scalar;
    if (t->graph->device) return tr_gpu_prepare(t);
    for (size_t i = 0; i < a->count; ++i) {
        double x = a->data[i];
        if (op == TR_SCALE) t->data[i] = (float)(x * scalar);
        else if (op == TR_SOFTCAP) t->data[i] = (float)(scalar * tanh(x / scalar));
        else if (op == TR_GELU) t->data[i] = (float)(0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))));
        else t->data[i] = (float)(x * (x >= 0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x))));
    }
    return tr_finite(t);
}
nya_train_tensor *nya_train_scale(nya_train_tensor *a, float scale) { return tr_unary(a, TR_SCALE, scale); }
nya_train_tensor *nya_train_gelu(nya_train_tensor *a) { return tr_unary(a, TR_GELU, 0); }
nya_train_tensor *nya_train_silu(nya_train_tensor *a) { return tr_unary(a, TR_SILU, 0); }
nya_train_tensor *nya_train_softcap(nya_train_tensor *a, float cap)
{
    if (a == NULL) return NULL;
    if (!isfinite(cap) || cap <= 0) { tr_error(a->graph,"invalid softcap"); return NULL; }
    return tr_unary(a,TR_SOFTCAP,cap);
}

nya_train_tensor *nya_train_slice_columns(nya_train_tensor *a, size_t first, size_t count)
{
    if (a == NULL) return NULL;
    if (first >= a->columns || count == 0 || count > a->columns-first) {
        tr_error(a->graph,"invalid column slice"); return NULL;
    }
    nya_train_tensor *t = tr_node(a->graph,a->rows,count,tr_gradient(a),0);
    if (t == NULL) return NULL;
    t->operation = TR_SLICE; t->a = a; t->dimensions[0] = first;
    if (t->graph->device) return tr_gpu_prepare(t);
    for (size_t i = 0; i < a->rows; ++i)
        memcpy(t->data+i*count,a->data+i*a->columns+first,count*sizeof(float));
    return t;
}

static void tr_linear_forward(void *argument, size_t worker, size_t workers)
{
    nya_train_tensor *t = argument, *x = t->a, *w = t->b;
    size_t begin, end;
    nya_train_partition(w->rows,worker,workers,&begin,&end);
    /* Four independent token accumulators reuse each weight load and expose
       SIMD without reassociating any dot product. Keep the original ascending
       double reduction and F32 store, including the scalar token tail. */
    size_t n = 0;
    for (; x->rows-n >= 4; n += 4) for (size_t o = begin; o < end; ++o) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const float *a = x->data+n*x->columns, *b = w->data+o*w->columns;
        for (size_t i = 0; i < x->columns; ++i) {
            double v = b[i];
            s0 += (double)a[i]*v;
            s1 += (double)a[x->columns+i]*v;
            s2 += (double)a[2*x->columns+i]*v;
            s3 += (double)a[3*x->columns+i]*v;
        }
        t->data[n*w->rows+o] = (float)s0;
        t->data[(n+1)*w->rows+o] = (float)s1;
        t->data[(n+2)*w->rows+o] = (float)s2;
        t->data[(n+3)*w->rows+o] = (float)s3;
    }
    for (; n < x->rows; ++n) for (size_t o = begin; o < end; ++o) {
        double sum = 0.0;
        for (size_t i = 0; i < x->columns; ++i) sum += (double)x->data[n * x->columns + i] * w->data[o * w->columns + i];
        t->data[n * w->rows + o] = (float)sum;
    }
}

nya_train_tensor *nya_train_linear(nya_train_tensor *x, nya_train_tensor *w)
{
    if (x == NULL || w == NULL) return NULL;
    if (x->graph != w->graph || x->columns != w->columns) { tr_error(x->graph, "invalid linear weight shape"); return NULL; }
    nya_train_tensor *t = tr_node(x->graph, x->rows, w->rows, tr_gradient(x) || tr_gradient(w), 0);
    if (t == NULL) return NULL;
    t->a = x; t->b = w; t->operation = TR_LINEAR;
    if (t->graph->device) return tr_gpu_prepare(t);
    double start = t->graph->profile ? tr_seconds() : 0;
    nya_train_execute(t->graph->executor,tr_linear_forward,t,
        w->rows > 1 && tr_parallel_work(w->rows,x->columns,x->rows));
    if (t->graph->profile) t->graph->forward_linear += tr_seconds()-start;
    return tr_finite(t);
}

/* Reuse a bounded decoded tile across four tokens. Quantized accumulators keep
   the mapped reference's F32 addition order, including Q4_0's interleaved
   low/high nibbles. F32 weights use the dense trainer's double accumulation.
   There is no whole-weight expansion or graph allocation. */
typedef struct tr_mapped_job {
    nya_train_tensor *tensor;
    size_t block, block_bytes;
    nya_cpu_decode_function decode;
} tr_mapped_job;

static void tr_mapped_forward(void *argument, size_t worker, size_t workers)
{
    const tr_mapped_job *job = argument;
    nya_train_tensor *t = job->tensor;
    const nya_llm_tensor *w = t->mapped;
    float *output = t->data; const float *input = t->a->data;
    size_t tokens = t->rows, columns = t->a->columns, rows = t->columns;
    size_t block = job->block, block_bytes = job->block_bytes, begin, end;
    nya_cpu_decode_function decode = job->decode;
    nya_train_partition(rows,worker,workers,&begin,&end);
    if (begin == end) return;
    size_t n = 0, row_bytes = columns/block*block_bytes;
    if (decode != NULL) for (; tokens-n >= 4; n += 4) for (size_t o = begin; o < end; ++o) {
        float sums[4] = {0}, decoded[256]; double precise[4] = {0};
        for (size_t first = 0; first < columns;) {
            size_t count = columns-first < 256 ? columns-first : 256;
            decode(w->data+o*row_bytes+first/block*block_bytes,decoded,count,w->type);
            if (w->type == NYA_LLM_TENSOR_F32) for (size_t j = 0; j < count; ++j) {
                for (size_t lane = 0; lane < 4; ++lane)
                    precise[lane] += (double)decoded[j]*input[(n+lane)*columns+first+j];
            }
            else for (size_t j = 0; j < count; ++j) {
                size_t i = w->type == NYA_LLM_TENSOR_Q4_0 ? (j/32)*32+(j%32)/2+(j%2)*16 : j;
                for (size_t lane = 0; lane < 4; ++lane)
                    sums[lane] += decoded[i]*input[(n+lane)*columns+first+i];
            }
            first += count;
        }
        for (size_t lane = 0; lane < 4; ++lane)
            output[(n+lane)*rows+o] = w->type == NYA_LLM_TENSOR_F32 ? (float)precise[lane] : sums[lane];
    }
    nya_llm_tensor tail = *w;
    tail.data += begin*row_bytes; tail.data_size = (end-begin)*row_bytes; tail.dimensions[1] = end-begin;
    for (; n < tokens; ++n) nya_llm_matvec(NULL,output+n*rows+begin,&tail,input+n*columns,columns,end-begin);
}

static nya_train_tensor *tr_linear_mapped(nya_train_tensor *x, const nya_llm_tensor *w, int terminal)
{
    if (x == NULL) return NULL;
    if (w == NULL || w->data == NULL || w->dimension_count != 2 || w->dimensions[0] != x->columns ||
        w->dimensions[1] == 0 || w->dimensions[1] > SIZE_MAX) {
        tr_error(x->graph, "invalid frozen matrix shape"); return NULL;
    }
    /* The internal caller passes a loader-bound tensor. Recheck its type and
       row alignment so an unsupported block cannot reach a decoder fallback. */
    size_t block = 1, block_bytes = 4;
    switch (w->type) {
        case NYA_LLM_TENSOR_F32: break;
        case NYA_LLM_TENSOR_F16: case NYA_LLM_TENSOR_BF16: block_bytes = 2; break;
        case NYA_LLM_TENSOR_Q4_0: block = 32; block_bytes = 18; break;
        case NYA_LLM_TENSOR_Q8_0: block = 32; block_bytes = 34; break;
        case NYA_LLM_TENSOR_Q4_K: block = 256; block_bytes = 144; break;
        case NYA_LLM_TENSOR_Q6_K: block = 256; block_bytes = 210; break;
        default: tr_error(x->graph, "unsupported frozen matrix quantization"); return NULL;
    }
    size_t rows = (size_t)w->dimensions[1];
    if (x->columns % block != 0 || x->columns / block > SIZE_MAX / block_bytes ||
        rows > SIZE_MAX / (x->columns / block * block_bytes) ||
        rows * (x->columns / block * block_bytes) != w->data_size) {
        tr_error(x->graph, "frozen matrix extent or block alignment is invalid"); return NULL;
    }
    nya_train_tensor *t = tr_node(x->graph, x->rows, rows, !terminal && tr_gradient(x), 0);
    if (t == NULL) return NULL;
    if (terminal && tr_gradient(x)) t->device_gradient=t->device_data;
    t->a = x; t->mapped = w; t->operation = TR_MAPPED_LINEAR;
    if (t->graph->device) return tr_gpu_prepare(t);
    if (tr_gradient(x) && x->columns > x->graph->mapped_columns) x->graph->mapped_columns = x->columns;
    double start = t->graph->profile ? tr_seconds() : 0;
    tr_mapped_job job = {t,block,block_bytes,x->rows >= 4 ? nya_cpu_select_decode() : NULL};
    nya_train_execute(t->graph->executor,tr_mapped_forward,&job,
        rows > 1 && tr_parallel_work(rows,x->columns,x->rows));
    if (t->graph->profile) t->graph->forward_mapped += tr_seconds()-start;
    return tr_finite(t);
}

nya_train_tensor *nya_train_linear_mapped(nya_train_tensor *x, const nya_llm_tensor *w)
{ return tr_linear_mapped(x,w,0); }

nya_train_tensor *nya_train_embedding_mapped(nya_train_graph *g, const nya_llm_tensor *w, const uint32_t *ids, size_t count)
{
    if (w == NULL || !w->bound || w->data == NULL || w->dimension_count != 2 || w->dimensions[0] > SIZE_MAX || ids == NULL || count == 0) {
        tr_error(g, "invalid frozen embedding table"); return NULL;
    }
    for (size_t i = 0; i < count; ++i) if (ids[i] >= w->dimensions[1]) { tr_error(g, "frozen embedding ID out of range"); return NULL; }
    nya_train_tensor *t = tr_node(g, count, (size_t)w->dimensions[0], 0, 0);
    if (t == NULL) return NULL;
    if (g->device) {
        t->mapped=w; t->operation=TR_EMBED;
        t->metadata=tr_gpu_indices(g,ids,count,(size_t)w->dimensions[1]);
        return tr_gpu_prepare(t);
    }
    for (size_t i = 0; i < count; ++i) for (size_t j = 0; j < t->columns; ++j)
        t->data[i * t->columns + j] = nya_llm_tensor_value(w, (size_t)ids[i] * t->columns + j);
    return tr_finite(t);
}

nya_train_tensor *nya_train_constant_mapped(nya_train_graph *g, const nya_llm_tensor *w)
{
    if (w == NULL || !w->bound || w->data == NULL || w->dimension_count != 1 || w->dimensions[0] > SIZE_MAX) {
        tr_error(g, "invalid frozen normalization vector"); return NULL;
    }
    nya_train_tensor *t = tr_node(g, 1, (size_t)w->dimensions[0], 0, g && g->device);
    if (t == NULL) return NULL;
    if (g->device) {
        t->device_data=nya_train_session_lookup(g->session,w,t->count*4);
        if (!t->device_data) { tr_error(g,nya_train_session_error(g->session)); return NULL; }
        return t;
    }
    for (size_t i = 0; i < t->count; ++i) t->data[i] = nya_llm_tensor_value(w, i);
    return tr_finite(t);
}

nya_train_tensor *nya_train_rms_norm(nya_train_tensor *x, nya_train_tensor *w, float epsilon)
{
    if (x == NULL) return NULL;
    if (!isfinite(epsilon) || epsilon <= 0 || (w != NULL && (w->graph != x->graph || w->rows != 1 || w->columns != x->columns))) {
        tr_error(x->graph, "invalid RMSNorm parameters"); return NULL;
    }
    nya_train_tensor *t = tr_node(x->graph, x->rows, x->columns, tr_gradient(x) || (w != NULL && tr_gradient(w)), 0);
    if (t == NULL) return NULL;
    t->a = x; t->b = w; t->operation = TR_RMS; t->scalar = epsilon;
    if (t->graph->device) return tr_gpu_prepare(t);
    for (size_t row = 0; row < x->rows; ++row) {
        double square = 0.0;
        for (size_t j = 0; j < x->columns; ++j) { double v = x->data[row * x->columns + j]; square += v * v; }
        double inverse = 1.0 / sqrt(square / (double)x->columns + epsilon);
        for (size_t j = 0; j < x->columns; ++j) t->data[row * x->columns + j] =
            (float)((double)x->data[row * x->columns + j] * inverse * (w == NULL ? 1.0 : w->data[j]));
    }
    return tr_finite(t);
}

nya_train_tensor *nya_train_embedding(nya_train_tensor *table, const uint32_t *ids, size_t count)
{
    if (table == NULL) return NULL;
    if (ids == NULL || count == 0) { tr_error(table->graph, "invalid embedding IDs"); return NULL; }
    for (size_t i = 0; i < count; ++i) if (ids[i] >= table->rows) { tr_error(table->graph, "embedding ID out of range"); return NULL; }
    nya_train_tensor *t = tr_node(table->graph, count, table->columns, tr_gradient(table), 0);
    if (t == NULL) return NULL;
    t->a = table; t->operation = TR_EMBED;
    if (t->graph->device) {
        t->metadata=tr_gpu_indices(t->graph,ids,count,table->rows);
        return tr_gpu_prepare(t);
    }
    if (!t->graph->evaluation) {
        t->indices = (uint32_t *)tr_alloc(t->graph, count, sizeof(uint32_t));
        if (t->indices == NULL) return NULL;
        memcpy(t->indices, ids, count * sizeof(uint32_t));
    }
    for (size_t i = 0; i < count; ++i) memcpy(t->data + i * t->columns, table->data + (size_t)ids[i] * t->columns, t->columns * sizeof(float));
    return tr_finite(t);
}

nya_train_tensor *nya_train_reshape(nya_train_tensor *x, size_t rows, size_t columns)
{
    if (x == NULL) return NULL;
    if (rows == 0 || columns == 0 || rows > SIZE_MAX / columns || rows * columns != x->count) {
        tr_error(x->graph, "reshape changes the tensor element count"); return NULL;
    }
    nya_train_tensor *t = tr_node(x->graph, rows, columns, tr_gradient(x), 0);
    if (t == NULL) return NULL;
    t->a = x; t->operation = TR_RESHAPE;
    if (t->graph->device) return tr_gpu_prepare(t);
    memcpy(t->data, x->data, x->count * sizeof(float));
    return t;
}

nya_train_tensor *nya_train_rope(nya_train_tensor *x, size_t heads, size_t dimension,
    const float *frequencies, int split_half)
{
    if (x == NULL) return NULL;
    if (heads == 0 || dimension == 0 || dimension % 2 != 0 || heads > SIZE_MAX / dimension ||
        heads * dimension != x->columns || frequencies == NULL || (split_half != 0 && split_half != 1)) {
        tr_error(x->graph, "invalid rotary embedding dimensions"); return NULL;
    }
    for (size_t i = 0; i < dimension / 2; ++i) if (!isfinite(frequencies[i])) {
        tr_error(x->graph, "non-finite rotary frequency"); return NULL;
    }
    nya_train_tensor *t = tr_node(x->graph, x->rows, x->columns, tr_gradient(x), 0);
    if (t == NULL) return NULL;
    t->a = x; t->operation = TR_ROPE; t->dimensions[0] = heads;
    t->dimensions[1] = dimension; t->dimensions[2] = (size_t)split_half;
    if (t->graph->device) {
        t->metadata=tr_gpu_upload(t->graph,frequencies,dimension/2,4);
        return tr_gpu_prepare(t);
    }
    if (!t->graph->evaluation) {
        t->saved = (float *)tr_alloc(x->graph, dimension / 2, sizeof(float));
        if (t->saved == NULL) return NULL;
        memcpy(t->saved, frequencies, dimension / 2 * sizeof(float));
    }
    for (size_t n = 0; n < x->rows; ++n) for (size_t h = 0; h < heads; ++h) for (size_t j = 0; j < dimension / 2; ++j) {
        size_t i = n * x->columns + h * dimension + (split_half ? j : 2 * j);
        size_t k = i + (split_half ? dimension / 2 : 1);
        double angle = (double)n * frequencies[j], co, si;
        tr_rope_trig(angle,&co,&si);
        t->data[i] = (float)((double)x->data[i] * co - (double)x->data[k] * si);
        t->data[k] = (float)((double)x->data[k] * co + (double)x->data[i] * si);
    }
    return tr_finite(t);
}

nya_train_tensor *nya_train_attention(nya_train_tensor *q, nya_train_tensor *k,
    nya_train_tensor *v, size_t heads, size_t kv_heads, size_t dimension,
    float scale, size_t window, const uint32_t *groups)
{
    if (q == NULL || k == NULL || v == NULL) return NULL;
    if (q->graph != k->graph || q->graph != v->graph || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 ||
        dimension == 0 || heads > SIZE_MAX / dimension || heads * dimension != q->columns ||
        kv_heads * dimension != k->columns || k->columns != v->columns || q->rows != k->rows || k->rows != v->rows ||
        !isfinite(scale) || scale <= 0 || q->rows > SIZE_MAX / q->rows || q->rows * q->rows > SIZE_MAX / heads) {
        tr_error(q->graph, "invalid grouped-query attention shapes"); return NULL;
    }
    nya_train_tensor *t = tr_node(q->graph, q->rows, q->columns,
        tr_gradient(q) || tr_gradient(k) || tr_gradient(v), 0);
    if (t == NULL) return NULL;
    t->a = q; t->b = k; t->c = v; t->operation = TR_ATTENTION; t->scalar = scale;
    t->dimensions[0] = heads; t->dimensions[1] = kv_heads; t->dimensions[2] = dimension;
    size_t n = q->rows;
    if (t->graph->device) {
        t->dimensions[3]=window;
        if (groups) t->metadata=tr_gpu_upload(t->graph,groups,n,4);
        return tr_gpu_prepare(t);
    }
    t->saved = (float *)tr_alloc(q->graph, q->graph->evaluation ? n : n * n * heads, sizeof(float));
    if (t->saved == NULL) return NULL;
    if (tr_gradient(t)) {
        t->scratch = (double *)tr_alloc(q->graph,n,sizeof(double));
        if (t->scratch == NULL) return NULL;
    }
    t->dimensions[3] = window == 0 || groups == NULL;
    /* Backward retains each probability matrix. Evaluation reuses one row;
       both modes retain the exact same score/softmax/value reduction order. */
    for (size_t row = 0; row < n; ++row) for (size_t head = 0; head < heads; ++head) {
        float *probability = t->saved + (q->graph->evaluation ? 0 : (head * n + row) * n);
        if (q->graph->evaluation) memset(probability,0,n*sizeof(float));
        size_t first = window != 0 && row >= window ? row - window + 1 : 0;
        size_t end = t->dimensions[3] ? row+1 : n;
        size_t kh = head / (heads / kv_heads);
        double maximum = -INFINITY, mass = 0.0;
        for (size_t col = first; col < end; ++col) {
            if (col > row && !(window != 0 && groups != NULL && groups[row] != 0 && groups[row] == groups[col])) continue;
            double score = 0.0;
            for (size_t j = 0; j < dimension; ++j) score +=
                (double)q->data[row * q->columns + head * dimension + j] * k->data[col * k->columns + kh * dimension + j];
            score *= scale;
            if (!isfinite(score) || fabs(score) > FLT_MAX) { tr_error(q->graph, "attention score overflow"); return NULL; }
            probability[col] = (float)score;
            if (probability[col] > maximum) maximum = probability[col];
        }
        for (size_t col = first; col < end; ++col) {
            if (col < first || (col > row && !(window != 0 && groups != NULL && groups[row] != 0 && groups[row] == groups[col]))) {
                probability[col] = 0.0f; continue;
            }
            probability[col] = (float)exp((double)probability[col] - maximum); mass += probability[col];
        }
        for (size_t col = first; col < end; ++col) probability[col] = (float)(probability[col] / mass);
        /* Adjacent value lanes keep their independent double reduction order.
           Causal future positions are known zero and need no value reads. */
        size_t j = 0;
        for (; dimension-j >= 4; j += 4) {
            double sums[4] = {0};
            for (size_t col = first; col < end; ++col) {
                const float *value = v->data+col*v->columns+kh*dimension+j;
                for (size_t lane = 0; lane < 4; ++lane) sums[lane] += (double)probability[col]*value[lane];
            }
            for (size_t lane = 0; lane < 4; ++lane)
                t->data[row*t->columns+head*dimension+j+lane] = (float)sums[lane];
        }
        for (; j < dimension; ++j) {
            double sum = 0.0;
            for (size_t col = first; col < end; ++col) sum += (double)probability[col] * v->data[col * v->columns + kh * dimension + j];
            t->data[row * t->columns + head * dimension + j] = (float)sum;
        }
    }
    return tr_finite(t);
}

static nya_train_tensor *tr_logprob(nya_train_tensor *x, const uint32_t *labels,
    const unsigned char *mask, size_t count, int mean_loss)
{
    if (x == NULL) return NULL;
    size_t active = 0;
    if (count != x->rows || labels == NULL) { tr_error(x->graph, "label count differs from logit rows"); return NULL; }
    for (size_t n = 0; n < count; ++n) if (mask == NULL || mask[n]) {
        if (labels[n] >= x->columns) { tr_error(x->graph, "training label out of range"); return NULL; }
        ++active;
    }
    if (active == 0) { tr_error(x->graph, "loss has no unmasked labels"); return NULL; }
    nya_train_tensor *t = tr_node(x->graph, 1, 1, tr_gradient(x), 0);
    if (t == NULL) return NULL;
    t->a = x; t->operation = TR_LOGP; t->scalar = mean_loss ? -1.0 / (double)active : 1.0;
    if (t->graph->device) {
        t->dimensions[0]=(size_t)mean_loss;
        t->metadata=tr_gpu_upload(t->graph,labels,count,4);
        if (mask) t->extra=tr_gpu_upload(t->graph,mask,count,1);
        return tr_gpu_prepare(t);
    }
    if (!t->graph->evaluation) {
        t->indices = (uint32_t *)tr_alloc(t->graph, count, sizeof(uint32_t));
        t->mask = (unsigned char *)tr_alloc(t->graph, count, 1);
        if (t->indices == NULL || t->mask == NULL) return NULL;
        memcpy(t->indices, labels, count * sizeof(uint32_t));
    }
    double total = 0.0;
    for (size_t n = 0; n < count; ++n) {
        int active_row = mask == NULL || mask[n];
        if (t->mask != NULL) t->mask[n] = (unsigned char)active_row;
        if (!active_row) continue;
        const float *row = x->data + n * x->columns;
        double maximum = row[0], sum = 0.0;
        for (size_t j = 1; j < x->columns; ++j) if (row[j] > maximum) maximum = row[j];
        for (size_t j = 0; j < x->columns; ++j) sum += exp((double)row[j] - maximum);
        total += ((double)row[labels[n]] - maximum) - log(sum);
    }
    t->data[0] = (float)(total * t->scalar);
    return tr_finite(t);
}
nya_train_tensor *nya_train_cross_entropy(nya_train_tensor *x, const uint32_t *labels, const unsigned char *mask, size_t count)
{ return tr_logprob(x, labels, mask, count, 1); }
nya_train_tensor *nya_train_logprob(nya_train_tensor *x, const uint32_t *labels, const unsigned char *mask, size_t count)
{ return tr_logprob(x, labels, mask, count, 0); }

/* This private head has exactly one consumer. The loss replaces raw logits
   with their derivative after the reductions. A frozen matmul needs only
   that derivative and its weights for backward. Public logits never alias. */
nya_train_tensor *nya_train_terminal_loss(nya_train_tensor *input,const nya_llm_tensor *w,
    double cap,const uint32_t *labels,const unsigned char *mask,size_t count,int logprob)
{
    if (!input || !input->graph->device || input->graph->block_input || !(cap>0) || !isfinite(cap))
        return NULL;
    nya_train_tensor *raw=tr_linear_mapped(input,w,1);
    nya_train_tensor *loss=tr_logprob(raw,labels,mask,count,!logprob);
    if (loss) loss->terminal_cap=cap;
    return loss;
}

nya_train_tensor *nya_train_dpo(nya_train_tensor *chosen, nya_train_tensor *rejected,
    double ref_chosen, double ref_rejected, float beta)
{
    if (chosen == NULL || rejected == NULL) return NULL;
    if (chosen->graph != rejected->graph || chosen->count != 1 || rejected->count != 1 ||
        !isfinite(ref_chosen) || !isfinite(ref_rejected) || !isfinite(beta) || beta <= 0) {
        tr_error(chosen->graph, "invalid DPO scalar inputs"); return NULL;
    }
    nya_train_tensor *t = tr_node(chosen->graph, 1, 1, tr_gradient(chosen) || tr_gradient(rejected), 0);
    if (t == NULL) return NULL;
    t->a = chosen; t->b = rejected; t->operation = TR_DPO;
    if (t->graph->device) {
        t->reference_chosen=ref_chosen; t->reference_rejected=ref_rejected; t->scalar=beta;
        return tr_gpu_prepare(t);
    }
    double margin = (double)beta * (((double)chosen->data[0] - rejected->data[0]) - (ref_chosen - ref_rejected));
    if (!isfinite(margin)) { tr_error(t->graph, "DPO margin overflow"); return NULL; }
    /* softplus(-margin) and its derivative remain finite at extreme margins. */
    t->data[0] = (float)(fmax(-margin, 0.0) + log1p(exp(-fabs(margin))));
    t->scalar = -(double)beta * (margin >= 0 ? exp(-margin) / (1.0 + exp(-margin)) : 1.0 / (1.0 + exp(margin)));
    return tr_finite(t);
}

/* The two linear adjoints have different cache-friendly iteration orders.
   Each destination retains its original F32 addition order. No shared weight
   gradients are written concurrently, and no allocation or packing is needed. */
static void tr_linear_input_gradient(float *restrict dx, const float *restrict dy,
    const float *restrict w, size_t tokens, size_t inputs, size_t outputs)
{
    for (size_t n = 0; n < tokens; ++n) for (size_t o = 0; o < outputs; ++o) {
        float scale = dy[n*outputs+o];
        for (size_t i = 0; i < inputs; ++i) dx[n*inputs+i] += scale*w[o*inputs+i];
    }
}

static void tr_linear_weight_gradient(float *restrict dw, const float *restrict dy,
    const float *restrict x, size_t tokens, size_t inputs, size_t outputs, size_t begin, size_t end)
{
    for (size_t o = begin; o < end; ++o) for (size_t n = 0; n < tokens; ++n) {
        float scale = dy[n*outputs+o];
        for (size_t i = 0; i < inputs; ++i) dw[o*inputs+i] += scale*x[n*inputs+i];
    }
}

static void tr_linear_dx(void *argument, size_t worker, size_t workers)
{
    nya_train_tensor *t = argument, *a = t->a, *b = t->b;
    size_t begin, end; nya_train_partition(a->rows,worker,workers,&begin,&end);
    tr_linear_input_gradient(a->gradient+begin*a->columns,t->gradient+begin*t->columns,
        b->data,end-begin,a->columns,b->rows);
}

static void tr_linear_dw(void *argument, size_t worker, size_t workers)
{
    nya_train_tensor *t = argument, *a = t->a, *b = t->b;
    size_t begin, end; nya_train_partition(b->rows,worker,workers,&begin,&end);
    tr_linear_weight_gradient(b->gradient,t->gradient,a->data,a->rows,a->columns,b->rows,begin,end);
}

static void tr_add_scaled(float *restrict destination, const float *restrict source, float scale, size_t count)
{
    for (size_t i = 0; i < count; ++i) destination[i] += scale*source[i];
}

static void tr_mapped_backward(void *argument, size_t worker, size_t workers)
{
    const tr_mapped_job *job = argument;
    nya_train_tensor *t = job->tensor, *a = t->a;
    size_t begin, end, row_bytes = t->mapped->data_size/t->columns;
    nya_train_partition(a->columns/job->block,worker,workers,&begin,&end);
    begin *= job->block; end *= job->block;
    if (begin == end) return;
    float *scratch = t->graph->mapped_scratch+begin;
    for (size_t o = 0; o < t->columns; ++o) {
        if (job->decode) job->decode(t->mapped->data+o*row_bytes+begin/job->block*job->block_bytes,
                                    scratch,end-begin,t->mapped->type);
        else for (size_t i = begin; i < end; ++i)
            scratch[i-begin] = nya_llm_tensor_value(t->mapped,o*a->columns+i);
        for (size_t n = 0; n < a->rows; ++n)
            tr_add_scaled(a->gradient+n*a->columns+begin,scratch,t->gradient[n*t->columns+o],end-begin);
    }
}

int nya_train_backward(nya_train_tensor *loss)
{
    if (loss == NULL) return -1;
    if (loss->graph->device) return tr_gpu_backward(loss);
    nya_train_graph *g = loss->graph;
    if (g->backward || g->error[0] != '\0' || loss->count != 1 || !tr_gradient(loss)) {
        tr_error(g, "backward requires an unused graph and a differentiable scalar loss"); return -1;
    }
    g->backward = 1; loss->gradient[0] += 1.0f;
    /* One reusable decoded row for the whole graph, allocated only after graph
       construction. If the budget has no room or malloc fails, retain the
       allocation-free scalar backward path instead of rejecting a valid graph. */
    nya_cpu_decode_function decode = NULL;
    if (g->mapped_columns && g->mapped_columns <= (g->limit-g->used)/sizeof(float)) {
        g->mapped_scratch = (float *)malloc(g->mapped_columns*sizeof(float));
        if (g->mapped_scratch != NULL) {
            g->used += g->mapped_columns*sizeof(float); ++g->allocations;
            decode = nya_cpu_select_decode();
        }
    }
    /* Construction order is a topological ordering: an operation can only
       reference existing nodes. Reverse traversal therefore handles branches
       and shared parameters without recursion or an extra sorting allocation. */
    for (nya_train_tensor *t = g->last; t != NULL; t = t->previous) {
        if (!tr_gradient(t)) continue;
        double start = g->profile ? tr_seconds() : 0;
        for (size_t i = 0; i < t->count; ++i) if (!isfinite(t->gradient[i])) { tr_error(g, "non-finite training gradient"); return -1; }
        nya_train_tensor *a = t->a, *b = t->b;
        switch (t->operation) {
        case TR_INPUT: case TR_LEAF: break;
        case TR_SLICE:
            if (tr_gradient(a)) for (size_t row = 0; row < t->rows; ++row)
                for (size_t col = 0; col < t->columns; ++col)
                    a->gradient[row*a->columns+t->dimensions[0]+col] += t->gradient[row*t->columns+col];
            break;
        case TR_RESHAPE:
            if (tr_gradient(a)) for (size_t i = 0; i < t->count; ++i) a->gradient[i] += t->gradient[i];
            break;
        case TR_ROPE: {
            size_t heads = t->dimensions[0], dimension = t->dimensions[1]; int split = t->dimensions[2] != 0;
            if (tr_gradient(a)) for (size_t n = 0; n < a->rows; ++n) for (size_t h = 0; h < heads; ++h)
                for (size_t j = 0; j < dimension / 2; ++j) {
                    size_t i = n * a->columns + h * dimension + (split ? j : 2 * j), k = i + (split ? dimension / 2 : 1);
                    double angle = (double)n * t->saved[j], co, si;
                    tr_rope_trig(angle,&co,&si);
                    a->gradient[i] += (float)((double)t->gradient[i] * co + (double)t->gradient[k] * si);
                    a->gradient[k] += (float)((double)t->gradient[k] * co - (double)t->gradient[i] * si);
                }
            break;
        }
        case TR_ATTENTION: {
            nya_train_tensor *v = t->c;
            size_t n = a->rows, heads = t->dimensions[0], kv_heads = t->dimensions[1], dimension = t->dimensions[2];
            for (size_t row = 0; row < n; ++row) for (size_t head = 0; head < heads; ++head) {
                size_t kh = head / (heads / kv_heads);
                const float *probability = t->saved + (head * n + row) * n;
                const float *dy = t->gradient + row * t->columns + head * dimension;
                size_t end = t->dimensions[3] ? row+1 : n;
                double average = 0.0;
                for (size_t col = 0; col < end; ++col) if (probability[col] != 0.0f) {
                    double dp = 0.0;
                    for (size_t j = 0; j < dimension; ++j) dp += (double)dy[j] * v->data[col * v->columns + kh * dimension + j];
                    t->scratch[col] = dp;
                    average += probability[col] * dp;
                }
                for (size_t col = 0; col < end; ++col) if (probability[col] != 0.0f) {
                    double dp = t->scratch[col];
                    double ds = probability[col] * (dp - average) * t->scalar;
                    for (size_t j = 0; j < dimension; ++j) {
                        size_t qi = row * a->columns + head * dimension + j, ki = col * b->columns + kh * dimension + j;
                        if (tr_gradient(a)) a->gradient[qi] += (float)(ds * b->data[ki]);
                        if (tr_gradient(b)) b->gradient[ki] += (float)(ds * a->data[qi]);
                        if (tr_gradient(v)) v->gradient[ki] += probability[col] * dy[j];
                    }
                }
            }
            break;
        }
        case TR_ADD: case TR_MUL:
            for (size_t row = 0; row < t->rows; ++row) for (size_t col = 0; col < t->columns; ++col) {
                size_t ia = tr_index(a, row, col), ib = tr_index(b, row, col);
                float dy = t->gradient[row * t->columns + col];
                if (tr_gradient(a)) a->gradient[ia] += dy * (t->operation == TR_ADD ? 1.0f : b->data[ib]);
                if (tr_gradient(b)) b->gradient[ib] += dy * (t->operation == TR_ADD ? 1.0f : a->data[ia]);
            }
            break;
        case TR_SCALE: case TR_GELU: case TR_SILU: case TR_SOFTCAP:
            if (tr_gradient(a)) for (size_t i = 0; i < t->count; ++i) {
                double x = a->data[i], derivative;
                if (t->operation == TR_SCALE) derivative = t->scalar;
                else if (t->operation == TR_SOFTCAP) {
                    double z = tanh(x/t->scalar); derivative = 1.0-z*z;
                }
                else if (t->operation == TR_GELU) {
                    double z = tanh(0.7978845608028654 * (x + 0.044715 * x * x * x));
                    derivative = 0.5 * (1.0 + z) + 0.5 * x * (1.0 - z * z) * 0.7978845608028654 * (1.0 + 0.134145 * x * x);
                } else {
                    double sigmoid = x >= 0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
                    derivative = sigmoid * (1.0 + x * (1.0 - sigmoid));
                }
                a->gradient[i] += (float)((double)t->gradient[i] * derivative);
            }
            break;
        case TR_LINEAR:
            if (!tr_gradient(a) || a->gradient != b->gradient) {
                int parallel = tr_parallel_work(b->rows,a->columns,a->rows);
                if (tr_gradient(a)) nya_train_execute(g->executor,tr_linear_dx,t,parallel && a->rows > 1);
                if (tr_gradient(b)) nya_train_execute(g->executor,tr_linear_dw,t,parallel && b->rows > 1);
                break;
            }
            /* Distinct leaves can borrow the same parameter. Preserve the
               interleaved accumulation order for this aliasing corner case. */
            for (size_t n = 0; n < a->rows; ++n) for (size_t o = 0; o < b->rows; ++o) {
                float dy = t->gradient[n * b->rows + o];
                for (size_t i = 0; i < a->columns; ++i) {
                    if (tr_gradient(a)) a->gradient[n * a->columns + i] += dy * b->data[o * b->columns + i];
                    if (tr_gradient(b)) b->gradient[o * b->columns + i] += dy * a->data[n * a->columns + i];
                }
            }
            break;
        case TR_MAPPED_LINEAR:
            if (tr_gradient(a) && g->mapped_scratch != NULL) {
                uint32_t type = t->mapped->type;
                size_t block = type == NYA_LLM_TENSOR_Q4_0 || type == NYA_LLM_TENSOR_Q8_0 ? 32 :
                    type == NYA_LLM_TENSOR_Q4_K || type == NYA_LLM_TENSOR_Q6_K ? 256 : 1;
                size_t block_bytes = t->mapped->data_size/t->columns/(a->columns/block);
                tr_mapped_job job = {t,block,block_bytes,decode};
                nya_train_execute(g->executor,tr_mapped_backward,&job,
                    a->columns/block > 1 && tr_parallel_work(t->columns,a->columns,a->rows));
                break;
            }
            /* Backward multiplies by W, not W^T. Decode a scalar only as it is
               used; no dense copy or gradient of the frozen base is allocated. */
            if (tr_gradient(a)) for (size_t o = 0; o < t->columns; ++o) for (size_t i = 0; i < a->columns; ++i) {
                float weight = nya_llm_tensor_value(t->mapped, o * a->columns + i);
                for (size_t n = 0; n < a->rows; ++n) a->gradient[n * a->columns + i] += t->gradient[n * t->columns + o] * weight;
            }
            break;
        case TR_RMS:
            for (size_t row = 0; row < a->rows; ++row) {
                double square = 0.0, dot = 0.0;
                for (size_t j = 0; j < a->columns; ++j) {
                    size_t i = row * a->columns + j;
                    square += (double)a->data[i] * a->data[i];
                    dot += (double)t->gradient[i] * (b == NULL ? 1.0 : b->data[j]) * a->data[i];
                }
                double inverse = 1.0 / sqrt(square / (double)a->columns + t->scalar);
                for (size_t j = 0; j < a->columns; ++j) {
                    size_t i = row * a->columns + j;
                    if (tr_gradient(a)) a->gradient[i] += (float)(inverse * ((double)t->gradient[i] * (b == NULL ? 1.0 : b->data[j]) -
                        (double)a->data[i] * inverse * inverse * dot / (double)a->columns));
                    if (b != NULL && tr_gradient(b)) b->gradient[j] += (float)((double)t->gradient[i] * a->data[i] * inverse);
                }
            }
            break;
        case TR_EMBED:
            if (tr_gradient(a)) for (size_t row = 0; row < t->rows; ++row) for (size_t j = 0; j < t->columns; ++j)
                a->gradient[(size_t)t->indices[row] * t->columns + j] += t->gradient[row * t->columns + j];
            break;
        case TR_LOGP:
            if (tr_gradient(a)) for (size_t row = 0; row < a->rows; ++row) {
                if (!t->mask[row]) continue;
                double maximum = a->data[row * a->columns], sum = 0.0;
                for (size_t j = 1; j < a->columns; ++j) if (a->data[row * a->columns + j] > maximum) maximum = a->data[row * a->columns + j];
                for (size_t j = 0; j < a->columns; ++j) sum += exp((double)a->data[row * a->columns + j] - maximum);
                for (size_t j = 0; j < a->columns; ++j) {
                    double probability = exp((double)a->data[row * a->columns + j] - maximum) / sum;
                    a->gradient[row * a->columns + j] += (float)((double)t->gradient[0] * t->scalar * ((j == t->indices[row] ? 1.0 : 0.0) - probability));
                }
            }
            break;
        case TR_DPO:
            if (tr_gradient(a)) a->gradient[0] += (float)((double)t->gradient[0] * t->scalar);
            if (tr_gradient(b)) b->gradient[0] -= (float)((double)t->gradient[0] * t->scalar);
            break;
        }
        if (g->profile) g->backward_seconds[t->operation] += tr_seconds()-start;
    }
    return 0;
}

void nya_train_adamw_defaults(nya_train_adamw *o)
{
    if (o == NULL) return;
    *o = (nya_train_adamw){0.0003f, 0.9f, 0.999f, 1e-8f, 0.01f, 1.0f, 0};
}

int nya_train_adamw_step(nya_train_adamw *o, nya_train_parameter *const *parameters,
    size_t count, char *error, size_t capacity)
{
    const char *failure = "invalid AdamW settings or parameter list";
    size_t total = 0;
    double square = 0.0;
    float *next = NULL;
    if (o == NULL || parameters == NULL || count == 0 || o->step == UINT64_MAX ||
        !isfinite(o->learning_rate) || o->learning_rate <= 0 || !isfinite(o->beta1) || o->beta1 < 0 || o->beta1 >= 1 ||
        !isfinite(o->beta2) || o->beta2 < 0 || o->beta2 >= 1 || !isfinite(o->epsilon) || o->epsilon <= 0 ||
        !isfinite(o->weight_decay) || o->weight_decay < 0 || !isfinite(o->max_grad_norm) || o->max_grad_norm < 0) goto fail;
    for (size_t p = 0; p < count; ++p) {
        if (parameters[p] == NULL || parameters[p]->resident_owner || parameters[p]->count > SIZE_MAX - total) goto fail;
        for (size_t j = 0; j < p; ++j) if (parameters[j] == parameters[p]) goto fail;
        total += parameters[p]->count;
        for (size_t i = 0; i < parameters[p]->count; ++i) {
            double v = parameters[p]->gradient[i];
            if (!isfinite(v)) { failure = "AdamW rejected a non-finite gradient"; goto fail; }
            square += v * v;
        }
    }
    failure = "AdamW staging allocation failed";
    if (total > SIZE_MAX / (3 * sizeof(float))) goto fail;
    next = (float *)malloc(total * 3 * sizeof(float));
    if (next == NULL) goto fail;
    double norm = sqrt(square), clip = o->max_grad_norm > 0 && norm > o->max_grad_norm ? o->max_grad_norm / norm : 1.0;
    double correction1 = 1.0 - pow(o->beta1, (double)(o->step + 1));
    double correction2 = 1.0 - pow(o->beta2, (double)(o->step + 1));
    size_t offset = 0;
    for (size_t p = 0; p < count; ++p) for (size_t i = 0; i < parameters[p]->count; ++i, ++offset) {
        nya_train_parameter *w = parameters[p];
        double grad = w->gradient[i] * clip;
        double m = (double)o->beta1 * w->moment[i] + (1.0 - o->beta1) * grad;
        double v = (double)o->beta2 * w->variance[i] + (1.0 - o->beta2) * grad * grad;
        double value = (double)w->data[i] * (1.0 - (double)o->learning_rate * o->weight_decay) -
            o->learning_rate * (m / correction1) / (sqrt(v / correction2) + o->epsilon);
        if (!isfinite(m) || !isfinite(v) || !isfinite(value) || fabs(m) > FLT_MAX || v < 0 || v > FLT_MAX || fabs(value) > FLT_MAX) {
            failure = "AdamW rejected a non-finite or overflowing update"; goto fail;
        }
        next[offset] = (float)value; next[total + offset] = (float)m; next[2 * total + offset] = (float)v;
    }
    offset = 0;
    for (size_t p = 0; p < count; ++p) {
        nya_train_parameter *w = parameters[p];
        memcpy(w->data, next + offset, w->count * sizeof(float));
        memcpy(w->moment, next + total + offset, w->count * sizeof(float));
        memcpy(w->variance, next + 2 * total + offset, w->count * sizeof(float));
        offset += w->count;
    }
    ++o->step; free(next);
    return 0;
fail:
    free(next);
    if (error != NULL && capacity > 0) snprintf(error, capacity, "%s", failure);
    return -1;
}

/* Checkpoints use explicit bytes, never struct dumps: host padding, enum size,
   pointer values and endianness cannot leak into the on-disk representation.
   FNV-1a detects accidental corruption; it is not an authentication mechanism. */
static int tr_checkpoint_bytes(FILE *file, int writing, unsigned char *bytes, size_t count, uint64_t *hash)
{
    if ((writing ? fwrite(bytes, 1, count, file) : fread(bytes, 1, count, file)) != count) return -1;
    if (hash != NULL) {
        uint64_t h = *hash;
        for (size_t i = 0; i < count; ++i) { h ^= bytes[i]; h *= UINT64_C(1099511628211); }
        *hash = h;
    }
    return 0;
}

static int tr_checkpoint_u64(FILE *file, int writing, uint64_t *value, uint64_t *hash)
{
    unsigned char bytes[8];
    if (writing) for (size_t i = 0; i < 8; ++i) bytes[i] = (unsigned char)(*value >> (8 * i));
    if (tr_checkpoint_bytes(file, writing, bytes, 8, hash) != 0) return -1;
    if (!writing) {
        *value = 0;
        for (size_t i = 0; i < 8; ++i) *value |= (uint64_t)bytes[i] << (8 * i);
    }
    return 0;
}

/* Keep the v1 little-endian representation, including signed zeros. Batch
   conversions and I/O so no per-float file calls or tensor-sized buffers
   are needed. Reads target temporary state until the whole file validates. */
static int tr_checkpoint_floats(FILE *file, int writing, float *values, size_t count,
    int nonnegative, uint64_t *hash)
{
    unsigned char bytes[16384];
    while (count) {
        size_t n = count < sizeof(bytes)/4 ? count : sizeof(bytes)/4;
        if (!writing && tr_checkpoint_bytes(file,0,bytes,n*4,hash)) return -1;
        for (size_t i = 0; i < n; ++i) {
            unsigned char *p = bytes+4*i;
            if (writing) {
                uint32_t bits;
                memcpy(&bits,values+i,4);
                for (size_t j = 0; j < 4; ++j) p[j] = (unsigned char)(bits >> (8*j));
            } else {
                uint32_t bits = 0;
                for (size_t j = 0; j < 4; ++j) bits |= (uint32_t)p[j] << (8*j);
                memcpy(values+i,&bits,4);
            }
            if (!isfinite(values[i]) || (nonnegative && values[i] < 0)) return -1;
        }
        if (writing && tr_checkpoint_bytes(file,1,bytes,n*4,hash)) return -1;
        values += n;
        count -= n;
    }
    return 0;
}

static int tr_optimizer_valid(const nya_train_adamw *o)
{
    return o != NULL && isfinite(o->learning_rate) && o->learning_rate > 0 &&
        isfinite(o->beta1) && o->beta1 >= 0 && o->beta1 < 1 && isfinite(o->beta2) && o->beta2 >= 0 && o->beta2 < 1 &&
        isfinite(o->epsilon) && o->epsilon > 0 && isfinite(o->weight_decay) && o->weight_decay >= 0 &&
        isfinite(o->max_grad_norm) && o->max_grad_norm >= 0;
}

static int tr_checkpoint(FILE *file, int writing, nya_train_adamw *optimizer,
    nya_train_parameter *const *parameters, size_t count)
{
    static const unsigned char expected_magic[8] = {'N','Y','A','T','R','N',1,0};
    unsigned char magic[8];
    size_t total = 0, offset = 0;
    uint64_t hash = UINT64_C(14695981039346656037), checksum, stored_count = count;
    nya_train_adamw temporary = {0};
    float *staging = NULL;
    int result = -1;
    if (file == NULL || optimizer == NULL || parameters == NULL || count == 0 ||
        sizeof(float) != 4 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128) return -1;
    for (size_t p = 0; p < count; ++p) {
        if (parameters[p] == NULL || parameters[p]->resident_owner || parameters[p]->count > SIZE_MAX - total) return -1;
        for (size_t j = 0; j < p; ++j) if (parameters[p] == parameters[j]) return -1;
        total += parameters[p]->count;
    }
    if (total > SIZE_MAX / (4 * sizeof(float))) return -1;
    if (writing) {
        if (!tr_optimizer_valid(optimizer)) return -1;
        temporary = *optimizer;
        memcpy(magic, expected_magic, 8);
    } else {
        staging = (float *)malloc(total * 4 * sizeof(float));
        if (staging == NULL) return -1;
    }
    if (tr_checkpoint_bytes(file, writing, magic, 8, &hash) != 0 || memcmp(magic, expected_magic, 8) != 0 ||
        tr_checkpoint_u64(file, writing, &stored_count, &hash) != 0 || stored_count != count ||
        tr_checkpoint_u64(file, writing, &temporary.step, &hash) != 0) goto cleanup;
    float *settings[] = {&temporary.learning_rate, &temporary.beta1, &temporary.beta2,
        &temporary.epsilon, &temporary.weight_decay, &temporary.max_grad_norm};
    for (size_t i = 0; i < 6; ++i) if (tr_checkpoint_floats(file,writing,settings[i],1,0,&hash)) goto cleanup;
    if (!tr_optimizer_valid(&temporary)) goto cleanup;
    for (size_t p = 0; p < count; ++p) {
        nya_train_parameter *w = parameters[p];
        uint64_t rows = w->rows, columns = w->columns;
        if (tr_checkpoint_u64(file, writing, &rows, &hash) != 0 || tr_checkpoint_u64(file, writing, &columns, &hash) != 0 ||
            rows != w->rows || columns != w->columns) goto cleanup;
        float *arrays[] = {w->data, w->gradient, w->moment, w->variance};
        for (size_t state = 0; state < 4; ++state) {
            float *values = writing ? arrays[state] : staging+offset;
            if (tr_checkpoint_floats(file,writing,values,w->count,state == 3,&hash)) goto cleanup;
            offset += w->count;
        }
    }
    checksum = hash;
    if (tr_checkpoint_u64(file, writing, &checksum, NULL) != 0 || checksum != hash) goto cleanup;
    if (writing) { if (fflush(file) != 0) goto cleanup; }
    else {
        if (fgetc(file) != EOF || ferror(file)) goto cleanup;
        offset = 0;
        for (size_t p = 0; p < count; ++p) {
            nya_train_parameter *w = parameters[p];
            float *arrays[] = {w->data, w->gradient, w->moment, w->variance};
            for (size_t state = 0; state < 4; ++state) {
                memcpy(arrays[state],staging+offset,w->count*sizeof(float));
                offset += w->count;
            }
        }
        *optimizer = temporary;
    }
    result = 0;
cleanup:
    free(staging);
    return result;
}

int nya_train_checkpoint_write(FILE *file, const nya_train_adamw *optimizer,
    nya_train_parameter *const *parameters, size_t count)
{
    if (optimizer == NULL) return -1;
    nya_train_adamw copy = *optimizer;
    return tr_checkpoint(file, 1, &copy, parameters, count);
}

int nya_train_checkpoint_read(FILE *file, nya_train_adamw *optimizer,
    nya_train_parameter *const *parameters, size_t count)
{
    return tr_checkpoint(file, 0, optimizer, parameters, count);
}


static nya_train_view tr_gpu_view(const nya_train_tensor *t)
{ return (nya_train_view){t->device_data,t->rows,t->columns}; }
static nya_train_unary_op tr_gpu_unary(enum nya_train_op operation)
{
    return operation==TR_SILU?NYA_TRAIN_UNARY_SILU:operation==TR_GELU?NYA_TRAIN_UNARY_GELU:
        operation==TR_SOFTCAP?NYA_TRAIN_UNARY_SOFTCAP:NYA_TRAIN_UNARY_SCALE;
}
static nya_train_attention_desc tr_gpu_attention(const nya_train_tensor *t)
{
    return (nya_train_attention_desc){tr_gpu_view(t->a),tr_gpu_view(t->b),tr_gpu_view(t->c),
        t->dimensions[0],t->dimensions[1],t->dimensions[2],t->dimensions[3],(float)t->scalar,t->metadata};
}
static nya_train_tensor *tr_gpu_prepare(nya_train_tensor *t)
{
    nya_train_graph *g=t->graph;
    if (g->error[0]) return NULL;
    switch (t->operation) {
    case TR_LINEAR:
        if (t->a->device_gradient && t->a->device_gradient==t->b->device_gradient) {
            tr_error(g,"resident linear does not support aliased input/weight gradients"); return NULL;
        }
        break;
    case TR_MAPPED_LINEAR:
        t->extra=nya_train_session_lookup(g->session,t->mapped,t->mapped->data_size);
        if (!t->extra) tr_error(g,nya_train_session_error(g->session));
        break;
    case TR_EMBED:
        if (t->mapped) {
            t->extra=nya_train_session_lookup(g->session,t->mapped,t->mapped->data_size);
            if (!t->extra) tr_error(g,nya_train_session_error(g->session));
        }
        if (!t->metadata) tr_error(g,"missing resident embedding map");
        break;
    case TR_RMS:
        t->state=tr_gpu_alloc(g,t->rows,8);
        break;
    case TR_ATTENTION: {
        nya_train_buffer gradients[]={t->a->device_gradient,t->b->device_gradient,t->c->device_gradient};
        for (size_t i=0;i<3;++i) for (size_t j=0;j<i;++j) if (gradients[i] && gradients[i]==gradients[j]) {
            tr_error(g,"resident attention requires distinct query/key/value gradients"); return NULL;
        }
        t->state=tr_gpu_alloc(g,t->rows*t->dimensions[0],16);
        if (tr_gradient(t)) {
            size_t bytes=nya_train_attention_workspace_bytes(t->rows,t->dimensions[0]);
            if (!g->block_input) t->workspace=tr_gpu_alloc(g,bytes,1);
            else {
                if (!bytes || bytes>g->attention_bytes) {
                    g->attention_scratch=tr_gpu_alloc(g,bytes,1);
                    g->attention_bytes=bytes;
                }
                t->workspace=g->attention_scratch;
            }
        }
        break;
    }
    case TR_LOGP:
        t->state=tr_gpu_alloc(g,nya_train_loss_state_bytes(t->a->rows),1);
        break;
    case TR_DPO:
        t->state=tr_gpu_alloc(g,1,8);
        break;
    default: break;
    }
    return g->error[0]?NULL:t;
}

/* Block-local data and adjoints have disjoint pools. A data slot can be
   reused after its last forward reader unless its value is used in backward.
   An adjoint slot is cleared at its first writer and reused after the node
   consuming that adjoint. Both schedules run on the same ordered stream. */
static tr_block_buffer *tr_block_slot(nya_train_graph *g,size_t count,int gradient)
{
    for (tr_block_buffer *s=g->pool;s;s=s->next) {
        if (!s->busy && s->count==count && s->gradient==gradient) { s->busy=1; return s; }
    }
    tr_block_buffer *s=tr_alloc(g,1,sizeof(*s));
    if (!s) return NULL;
    s->count=count; s->gradient=gradient; s->busy=1;
    s->next=g->pool; g->pool=s;
    s->buffer=tr_gpu_alloc(g,count,4);
    return s->buffer?s:NULL;
}

void nya_train_block_begin(nya_train_graph *g)
{
    if (!g || !g->device || !g->last || g->block_input || g->backward) {
        tr_error(g,"invalid packed decoder block boundary"); return;
    }
    g->block_input=g->last;
}

static int tr_block_escapes(nya_train_tensor *t,nya_train_tensor *output,
                            nya_train_tensor *key,nya_train_tensor *value)
{ return t==output || t==key || t==value; }

int nya_train_block_end(nya_train_graph *g,nya_train_tensor *output,nya_train_tensor *key,
                        nya_train_tensor *value,int recompute)
{
    if (!g || g->error[0] || !g->block_input || !output || output!=g->last) {
        tr_error(g,"incomplete packed decoder block"); return -1;
    }
    nya_train_tensor *before=g->block_input, *first=before->next;
    g->block_input=NULL;
    if (!first) { tr_error(g,"empty packed decoder block"); return -1; }
    if (recompute && !g->evaluation) output->replay=first;
    for (nya_train_tensor *t=first;t;t=t->next) {
        nya_train_tensor *inputs[]={t->a,t->b,t->c};
        for (size_t i=0;i<3;++i) {
            nya_train_tensor *p=inputs[i];
            if (!p || !p->local) continue;
            p->final_reader=t;
            if (!tr_gradient(t)) continue;
            switch (t->operation) {
            case TR_LINEAR: case TR_MUL: case TR_RMS: case TR_GELU:
            case TR_SILU: case TR_SOFTCAP: case TR_ATTENTION:
                p->save_value=1;
                break;
            default: break;
            }
        }
    }
    for (nya_train_tensor *t=first;t;t=t->next) {
        if (!t->local) continue;
        int escape=tr_block_escapes(t,output,key,value);
        if (escape || (t->save_value && !recompute)) {
            t->device_data=tr_gpu_alloc(g,t->count,4);
        } else {
            t->data_slot=tr_block_slot(g,t->count,0);
            if (!t->data_slot) return -1;
            t->device_data=t->data_slot->buffer;
        }
        if (escape && t->needs_gradient) {
            /* A chain of decoder blocks only needs its incoming and outgoing
               residual adjoints. A new sequence starts a fresh pair. Shared
               keys and values still have independent accumulation buffers. */
            if (t==output && before->count==t->count && before->needs_gradient) {
                t->alternate_residual=before->device_gradient;
                t->device_gradient=before->alternate_residual;
            }
            if (!t->device_gradient) t->device_gradient=tr_gpu_alloc(g,t->count,4);
        }
        if (g->error[0]) return -1;
        nya_train_tensor *inputs[]={t->a,t->b,t->c};
        for (size_t i=0;i<3;++i) {
            nya_train_tensor *p=inputs[i];
            if (p && p->local && p->data_slot && !p->save_value && p->final_reader==t) p->data_slot->busy=0;
        }
    }
    for (nya_train_tensor *t=output;t!=before;t=t->previous) {
        if (!t->needs_gradient) continue;
        nya_train_tensor *inputs[]={t->a,t->b,t->c};
        for (size_t i=0;i<3;++i) {
            nya_train_tensor *p=inputs[i];
            if (p==before && output->alternate_residual && !p->first_writer) p->first_writer=t;
            if (!p || !p->local || !p->needs_gradient || p->device_gradient) continue;
            p->gradient_slot=tr_block_slot(g,p->count,1);
            if (!p->gradient_slot) return -1;
            p->device_gradient=p->gradient_slot->buffer;
            p->first_writer=t;
        }
        if (t->gradient_slot) t->gradient_slot->busy=0;
    }
    for (nya_train_tensor *t=first;t;t=t->next) t->local=0;
    for (tr_block_buffer *s=g->pool;s;s=s->next) s->busy=0;
    return 0;
}

static int tr_gpu_forward_range(nya_train_graph *g,nya_train_tensor *first,nya_train_tensor *stop,int replay)
{
    nya_train_device *d=g->device;
    for (nya_train_tensor *t=first;t!=stop;t=t->next) {
        /* Opt-in diagnostics deliberately serialize operations. Drain earlier
           uploads/allocations before starting; include dispatch, finite checks
           and completion in the sample. Never interpret this as kernel time. */
        if (g->profile && nya_train_device_finish(d)) { tr_error(g,nya_train_device_error(d)); return -1; }
        double profile_start=g->profile?tr_seconds():0;
        nya_train_tensor *a=t->a,*b=t->b;
        int result=0;
        switch (t->operation) {
        case TR_INPUT: case TR_LEAF: break;
        case TR_ADD: case TR_MUL:
            result=nya_train_device_binary(d,t->device_data,tr_gpu_view(a),tr_gpu_view(b),
                t->operation==TR_ADD?NYA_TRAIN_BINARY_ADD:NYA_TRAIN_BINARY_MUL); break;
        case TR_SCALE: case TR_GELU: case TR_SILU: case TR_SOFTCAP:
            result=nya_train_device_unary(d,t->device_data,a->device_data,t->count,tr_gpu_unary(t->operation),t->scalar); break;
        case TR_RESHAPE:
            result=nya_train_device_unary(d,t->device_data,a->device_data,t->count,NYA_TRAIN_UNARY_SCALE,1); break;
        case TR_SLICE:
            result=nya_train_device_slice(d,t->device_data,a->device_data,a->rows,a->columns,t->dimensions[0],t->columns,0); break;
        case TR_LINEAR:
            result=nya_train_device_linear(d,t->device_data,b->device_data,0,b->rows,a->columns,a->device_data,a->rows); break;
        case TR_MAPPED_LINEAR:
            result=nya_train_device_linear(d,t->device_data,t->extra,t->mapped->type,t->columns,a->columns,a->device_data,a->rows); break;
        case TR_RMS:
            result=nya_train_device_rms_norm(d,t->device_data,t->state,tr_gpu_view(a),b?b->device_data:0,(float)t->scalar); break;
        case TR_EMBED:
            result=nya_train_device_embedding(d,t->device_data,t->mapped?t->extra:a->device_data,
                t->mapped?t->mapped->type:0,t->columns,t->metadata); break;
        case TR_ROPE:
            result=nya_train_device_rope(d,t->device_data,tr_gpu_view(a),t->dimensions[0],t->dimensions[1],t->metadata,(int)t->dimensions[2]); break;
        case TR_ATTENTION:
            result=nya_train_device_attention(d,t->device_data,t->state,tr_gpu_attention(t)); break;
        case TR_LOGP:
            if (t->terminal_cap) result=nya_train_device_terminal_loss(d,t->device_data,t->state,tr_gpu_view(a),
                t->metadata,t->extra,0,t->dimensions[0]?NYA_TRAIN_LOSS_CE:NYA_TRAIN_LOSS_LOGPROB,t->terminal_cap);
            else result=nya_train_device_loss(d,t->device_data,t->state,tr_gpu_view(a),t->metadata,t->extra,
                t->dimensions[0]?NYA_TRAIN_LOSS_CE:NYA_TRAIN_LOSS_LOGPROB);
            break;
        case TR_DPO:
            result=nya_train_device_dpo(d,t->device_data,t->state,a->device_data,b->device_data,t->reference_chosen,t->reference_rejected,(float)t->scalar); break;
        }
        if (result || nya_train_device_check_finite(d,nya_train_session_status(g->session),t->device_data,t->count,(uint32_t)t->operation+2)) {
            tr_error(g,nya_train_device_error(d)); return -1;
        }
        if (g->profile) {
            if (nya_train_device_finish(d)) { tr_error(g,nya_train_device_error(d)); return -1; }
            double seconds=tr_seconds()-profile_start;
            g->resident_forward_seconds[t->operation]+=seconds;
            ++g->resident_forward_calls[t->operation];
            tr_profile_matrix(t,0,seconds);
        }
        if (!replay) g->executed=t;
    }
    return 0;
}
int nya_train_graph_forward_resident(nya_train_graph *g)
{
    if (!g || !g->device || g->error[0] || g->block_input) return -1;
    return tr_gpu_forward_range(g,g->executed?g->executed->next:g->first,NULL,0);
}
static const float *tr_gpu_data(nya_train_tensor *t)
{
    nya_train_graph *g=t->graph;
    if (nya_train_graph_forward_resident(g)) return NULL;
    uint32_t status=0;
    if (nya_train_device_read(g->device,nya_train_session_status(g->session),0,&status,4)) {
        tr_error(g,nya_train_device_error(g->device)); return NULL;
    }
    if (status) { tr_error(g,"resident training operation produced a non-finite value"); return NULL; }
    if (!t->data) {
        t->data=tr_alloc(g,t->count,4);
        if (!t->data) return NULL;
        if (nya_train_device_read(g->device,t->device_data,0,t->data,t->count*4)) {
            tr_error(g,nya_train_device_error(g->device)); return NULL;
        }
    }
    return t->data;
}
static int tr_gpu_backward(nya_train_tensor *loss)
{
    nya_train_graph *g=loss->graph; nya_train_device *d=g->device;
    if (g->backward || g->evaluation || g->error[0] || loss->count!=1 || !loss->device_gradient) {
        tr_error(g,"resident backward requires an unused graph and a differentiable scalar loss"); return -1;
    }
    if (nya_train_graph_forward_resident(g)) return -1;
    g->backward=1;
    if (nya_train_device_unary_backward(d,loss->device_gradient,g->seed,g->seed,1,NYA_TRAIN_UNARY_SCALE,1)) {
        tr_error(g,nya_train_device_error(d)); return -1;
    }
    for (nya_train_tensor *t=g->last;t;t=t->previous) {
        if (!t->device_gradient) continue;
        if (t->replay && tr_gpu_forward_range(g,t->replay,t->next,1)) return -1;
        nya_train_tensor *inputs[]={t->a,t->b,t->c};
        for (size_t i=0;i<3;++i) {
            nya_train_tensor *p=inputs[i];
            if (p && p->first_writer==t && nya_train_device_zero(d,p->device_gradient)) {
                tr_error(g,nya_train_device_error(d)); return -1;
            }
        }
        if (g->profile && nya_train_device_finish(d)) { tr_error(g,nya_train_device_error(d)); return -1; }
        double profile_start=g->profile?tr_seconds():0;
        nya_train_tensor *a=t->a,*b=t->b;
        int result=nya_train_device_check_finite(d,nya_train_session_status(g->session),t->device_gradient,t->count,(uint32_t)t->operation+32);
        if (result) { tr_error(g,nya_train_device_error(d)); return -1; }
        switch (t->operation) {
        case TR_INPUT: case TR_LEAF: break;
        case TR_ADD: case TR_MUL:
            result=nya_train_device_binary_backward(d,a->device_gradient,b->device_gradient,tr_gpu_view(a),tr_gpu_view(b),t->device_gradient,
                t->operation==TR_ADD?NYA_TRAIN_BINARY_ADD:NYA_TRAIN_BINARY_MUL); break;
        case TR_SCALE: case TR_GELU: case TR_SILU: case TR_SOFTCAP:
            if (a->device_gradient) result=nya_train_device_unary_backward(d,a->device_gradient,a->device_data,t->device_gradient,t->count,tr_gpu_unary(t->operation),t->scalar);
            break;
        case TR_RESHAPE:
            if (a->device_gradient) result=nya_train_device_unary_backward(d,a->device_gradient,a->device_data,t->device_gradient,t->count,NYA_TRAIN_UNARY_SCALE,1);
            break;
        case TR_SLICE:
            if (a->device_gradient) result=nya_train_device_slice(d,a->device_gradient,t->device_gradient,a->rows,a->columns,t->dimensions[0],t->columns,1);
            break;
        case TR_LINEAR:
            if (a->device_gradient) result=nya_train_device_linear_dx(d,a->device_gradient,b->device_data,0,b->rows,a->columns,t->device_gradient,a->rows);
            if (!result && b->device_gradient) result=nya_train_device_linear_dw(d,b->device_gradient,a->device_data,t->device_gradient,b->rows,a->columns,a->rows);
            break;
        case TR_MAPPED_LINEAR:
            if (a->device_gradient) result=nya_train_device_linear_dx(d,a->device_gradient,t->extra,t->mapped->type,t->columns,a->columns,t->device_gradient,a->rows);
            break;
        case TR_RMS:
            result=nya_train_device_rms_norm_backward(d,a->device_gradient,b?b->device_gradient:0,t->state,tr_gpu_view(a),b?b->device_data:0,t->device_gradient); break;
        case TR_EMBED:
            if (a && a->device_gradient) result=nya_train_device_embedding_backward(d,a->device_gradient,t->device_gradient,t->columns,t->metadata);
            break;
        case TR_ROPE:
            if (a->device_gradient) result=nya_train_device_rope_backward(d,a->device_gradient,(nya_train_view){t->device_gradient,t->rows,t->columns},
                t->dimensions[0],t->dimensions[1],t->metadata,(int)t->dimensions[2]);
            break;
        case TR_ATTENTION:
            result=nya_train_device_attention_backward(d,a->device_gradient,b->device_gradient,t->c->device_gradient,t->state,t->device_gradient,t->workspace,tr_gpu_attention(t)); break;
        case TR_LOGP:
            if (a->device_gradient && t->terminal_cap)
                result=nya_train_device_terminal_loss(d,a->device_gradient,t->state,tr_gpu_view(a),
                    t->metadata,t->extra,t->device_gradient,
                    t->dimensions[0]?NYA_TRAIN_LOSS_CE:NYA_TRAIN_LOSS_LOGPROB,t->terminal_cap);
            else if (a->device_gradient) result=nya_train_device_loss_backward(d,a->device_gradient,t->state,tr_gpu_view(a),t->metadata,t->extra,t->device_gradient);
            break;
        case TR_DPO:
            result=nya_train_device_dpo_backward(d,a->device_gradient,b->device_gradient,t->state,t->device_gradient); break;
        }
        if (result) { tr_error(g,nya_train_device_error(d)); return -1; }
        if (g->profile) {
            if (nya_train_device_finish(d)) { tr_error(g,nya_train_device_error(d)); return -1; }
            double seconds=tr_seconds()-profile_start;
            g->backward_seconds[t->operation]+=seconds;
            ++g->resident_backward_calls[t->operation];
            tr_profile_matrix(t,1,seconds);
        }
    }
    return 0;
}
