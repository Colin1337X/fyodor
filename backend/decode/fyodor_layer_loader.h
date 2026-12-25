/* Opt-in GGML CPU experiment. Include in ggml-cpu.c after the GGML headers.
 * One graph owns the plan, the worker and all borrowed weight lifetimes.
 * Only GGML thread zero calls begin/step/end. No model data is modified. */
#ifndef FYODOR_LAYER_LOADER_H
#define FYODOR_LAYER_LOADER_H

#if defined(__linux__) && !defined(__ANDROID__)
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct fy_layer_range {
    const unsigned char * data;
    size_t size;
    struct fy_layer_range * next;
};

struct fy_layer_job {
    int layer;
    int node;
    struct fy_layer_range * first;
};

struct fy_layer_loader {
    struct fy_layer_job * jobs;
    struct fy_layer_range * spans;
    int count, current;
    bool dense, trace;

    pthread_t thread;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    const struct fy_layer_job * pending;
    bool stop;

    int submitted, completed, waits;
    int64_t wait_us, read_us;
    uint64_t bytes;
    volatile uint64_t digest;
};

static int fy_layer_number(const char * name) {
    if (strncmp(name, "blk.", 4) || name[4] < '0' || name[4] > '9') return -1;
    int n = 0;
    for (name += 4; *name >= '0' && *name <= '9'; ++name) {
        const int digit = *name - '0';
        if (n > (INT_MAX - digit)/10) return -1;
        n = n*10 + digit;
    }
    return *name == '.' ? n : -1;
}

static bool fy_layer_cpu_buffer(ggml_backend_buffer_t buf) {
    if (ggml_backend_buffer_is_host(buf)) return true;
    /* The pinned CPU_REPACK backend allocates normal CPU memory but
     * deliberately hides its internal packed layout from host operations. */
    if (strcmp(ggml_backend_buffer_name(buf), "CPU_REPACK")) return false;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

/* Collect every referenced block weight in first-use order. Actual graphs
 * can interleave blocks, repeat sources and contain multiple tensors with
 * the same name. Deduplicate only identical storage within one layer. */
static bool fy_layer_plan(struct fy_layer_loader * l, const struct ggml_cgraph * graph) {
    size_t used = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const struct ggml_tensor * node = graph->nodes[i];
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const struct ggml_tensor * t = node->src[k];
            if (!t) continue;
            if (t->view_src) t = t->view_src;
            const int id = fy_layer_number(t->name);
            if (id < 0 || !t->buffer || !t->data ||
                ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                !fy_layer_cpu_buffer(t->buffer)) continue;
            if (l->dense && strstr(t->name, "_exps.")) continue;
            const size_t bytes = ggml_nbytes(t);
            if (!bytes) continue;

            int j = l->count - 1;
            while (j >= 0 && l->jobs[j].layer != id) --j;
            if (j < 0) {
                if (l->count == graph->n_nodes) return false;
                j = l->count++;
                l->jobs[j].layer = id;
                l->jobs[j].node = i;
            }
            struct fy_layer_range ** p = &l->jobs[j].first;
            while (*p && (*p)->data != t->data) p = &(*p)->next;
            if (!*p) {
                *p = &l->spans[used++];
                (*p)->data = t->data;
            }
            if ((*p)->size < bytes) (*p)->size = bytes;
        }
    }
    return l->count >= 2;
}

/* An actual read of every byte, including unaligned tails. The reduction
 * vectorizes and is consumed by a volatile sink, even with tracing off.
 * GGML continues to use the original mapping, without a full model copy. */
static uint64_t fy_layer_read(const unsigned char * p, size_t n) {
    uint64_t sum = 0;
    while (n >= sizeof(uint64_t)) {
        uint64_t word;
        memcpy(&word, p, sizeof(word));
        sum ^= word;
        p += sizeof(word);
        n -= sizeof(word);
    }
    while (n--) sum ^= *p++;
    return sum;
}

static void * fy_layer_worker(void * arg) {
    struct fy_layer_loader * l = arg;
    pthread_mutex_lock(&l->mutex);
    for (;;) {
        while (!l->pending && !l->stop) pthread_cond_wait(&l->changed, &l->mutex);
        if (!l->pending) break;
        const struct fy_layer_job * job = l->pending;
        pthread_mutex_unlock(&l->mutex);

        const int64_t start = ggml_time_us();
        uint64_t digest = 0;
        for (const struct fy_layer_range * r = job->first; r; r = r->next) {
            digest ^= fy_layer_read(r->data, r->size);
            l->bytes += r->size;
        }
        l->digest = digest;
        l->read_us += ggml_time_us() - start;

        pthread_mutex_lock(&l->mutex);
        l->pending = NULL;
        ++l->completed;
        pthread_cond_signal(&l->changed);
    }
    pthread_mutex_unlock(&l->mutex);
    return NULL;
}

static struct fy_layer_loader * fy_layer_begin(const struct ggml_cgraph * graph) {
    const char * mode = getenv("FYODOR_LAYER_LOAD");
    if (!mode || (strcmp(mode, "full") && strcmp(mode, "dense"))) return NULL;
    if (graph->n_nodes < 2 || (size_t) graph->n_nodes > SIZE_MAX/GGML_MAX_SRC) return NULL;
    struct fy_layer_loader * l = calloc(1, sizeof(*l));
    if (!l) return NULL;
    const char * trace = getenv("FYODOR_LAYER_TRACE");
    l->trace = trace && !strcmp(trace, "1");
    l->dense = !strcmp(mode, "dense");
    l->jobs = calloc((size_t) graph->n_nodes, sizeof(*l->jobs));
    l->spans = calloc((size_t) graph->n_nodes * GGML_MAX_SRC, sizeof(*l->spans));
    if (!l->jobs || !l->spans || !fy_layer_plan(l, graph)) goto fail;
    if (pthread_mutex_init(&l->mutex, NULL)) goto fail;
    if (pthread_cond_init(&l->changed, NULL)) goto fail_mutex;
    l->pending = &l->jobs[0];
    l->submitted = 1;
    if (!pthread_create(&l->thread, NULL, fy_layer_worker, l)) return l;
    pthread_cond_destroy(&l->changed);
fail_mutex:
    pthread_mutex_destroy(&l->mutex);
fail:
    if (l->trace) fprintf(stderr, "fyodor-layer skipped nodes=%d layers=%d\n", graph->n_nodes, l->count);
    free(l->spans);
    free(l->jobs);
    free(l);
    return NULL;
}

/* A single outstanding layer bounds read-ahead. The first block can load
 * during graph setup. Each following block loads during its predecessor.
 * Thread zero waits for any unfinished read at the next layer boundary. */
static inline void fy_layer_step(struct fy_layer_loader * l, int node) {
    while (l->current < l->count && node >= l->jobs[l->current].node) {
        pthread_mutex_lock(&l->mutex);
        if (l->pending) {
            const int64_t start = ggml_time_us();
            ++l->waits;
            while (l->pending) pthread_cond_wait(&l->changed, &l->mutex);
            l->wait_us += ggml_time_us() - start;
        }
        if (++l->current < l->count) {
            l->pending = &l->jobs[l->current];
            ++l->submitted;
            pthread_cond_signal(&l->changed);
        }
        pthread_mutex_unlock(&l->mutex);
    }
}

static void fy_layer_end(struct fy_layer_loader * l) {
    /* Even on a graph abort the worker must release all borrowed memory
     * before GGML can return to its caller. */
    pthread_mutex_lock(&l->mutex);
    l->stop = true;
    pthread_cond_signal(&l->changed);
    pthread_mutex_unlock(&l->mutex);
    pthread_join(l->thread, NULL);
    if (l->trace) {
        fprintf(stderr, "fyodor-layer mode=%s layers=%d submitted=%d completed=%d bytes=%" PRIu64
                " waits=%d wait_us=%" PRId64 " read_us=%" PRId64 "\n",
                l->dense ? "dense" : "full", l->count, l->submitted, l->completed, l->bytes,
                l->waits, l->wait_us, l->read_us);
    }
    pthread_cond_destroy(&l->changed);
    pthread_mutex_destroy(&l->mutex);
    free(l->spans);
    free(l->jobs);
    free(l);
}

#else
struct fy_layer_loader;
static inline struct fy_layer_loader * fy_layer_begin(const struct ggml_cgraph * graph) {
    (void) graph;
    return NULL;
}
static inline void fy_layer_step(struct fy_layer_loader * l, int node) { (void) l; (void) node; }
static inline void fy_layer_end(struct fy_layer_loader * l) { (void) l; }
#endif
#endif
