#include "fyodor_decode.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

uint32_t fy_decode_abi(void) { return FY_DECODE_ABI; }

int32_t fy_decode_supports(uint32_t width, uint32_t page_size, uint32_t kv_type)
{
    return width && width <= 512 && (page_size == 16 || page_size == 32 || page_size == 64) &&
        (kv_type == FY_F32 || kv_type == FY_F16);
}

static float load_scalar(const unsigned char *src, uint32_t type)
{
    float result;
    if (type == FY_F32) {
        memcpy(&result, src, sizeof(result));
        return result;
    }
    uint16_t h;
    memcpy(&h, src, sizeof(h));
    uint32_t exp = (h >> 10) & 31u, fraction = h & 1023u;
    if (!exp) return (h & 32768u ? -0x1p-24f : 0x1p-24f) * (float)fraction;
    uint32_t bits = ((uint32_t)(h & 32768u) << 16) |
        ((exp == 31 ? 255u : exp + 112u) << 23) | (fraction << 13);
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static int valid_span(uint32_t count, uint64_t stride, uint64_t bytes)
{
    return count && bytes <= SIZE_MAX && stride &&
        (count == 1 || stride <= (SIZE_MAX - bytes) / (count - 1));
}

/* One tile at a time. Apply the additive mask before loading K/V so a masked
   padding row never contributes uninitialized data. All offsets are bytes. */
int32_t fy_decode_attention(const fy_attention *a)
{
    if (!a || a->struct_size < sizeof(*a) || a->abi != FY_DECODE_ABI ||
        !fy_decode_supports(a->width, a->page_size, a->kv_type) ||
        !a->query || !a->keys || !a->values || !a->output || !a->page_ids ||
        a->begin >= a->end || (a->end - 1) / a->page_size >= a->page_count ||
        !isfinite(a->scale)) return FY_INVALID;
    const uint32_t size = a->kv_type == FY_F16 ? 2u : 4u;
    const uint32_t mask_size = a->mask_type == FY_F16 ? 2u : 4u;
    const uint64_t lane = a->value_element_stride ? a->value_element_stride : size;
    if (a->key_stride < size * a->width || a->value_stride < size || lane < size ||
        !valid_span(a->physical_rows, a->key_stride, size * a->width) ||
        !valid_span(a->width, lane, size) ||
        !valid_span(a->physical_rows, a->value_stride, (a->width - 1) * lane + size) ||
        (a->mask && ((a->mask_type != FY_F16 && a->mask_type != FY_F32) ||
        a->mask_stride < mask_size || !valid_span(a->end, a->mask_stride, mask_size)))) return FY_INVALID;

    const unsigned char *keys = a->keys, *values = a->values, *mask = a->mask;
    float maximum = -INFINITY, sum = 0.0f;
    memset(a->output, 0, a->width * sizeof(float));
    for (uint32_t at = a->begin; at < a->end; ) {
        uint32_t offset = at % a->page_size, n = a->page_size - offset;
        if (n > a->end - at) n = a->end - at;
        uint64_t base = (uint64_t)a->page_ids[at / a->page_size] * a->page_size + offset;
        if (base + n > a->physical_rows) return FY_INVALID;
        float scores[64], next = maximum;
        for (uint32_t i = 0; i < n; ++i) {
            float bias = mask ? load_scalar(mask + (at + i) * a->mask_stride, a->mask_type) : 0.0f;
            if (bias == -INFINITY) { scores[i] = -INFINITY; continue; }
            const unsigned char *k = keys + (base + i) * a->key_stride;
            float dot = 0.0f;
            for (uint32_t j = 0; j < a->width; ++j)
                dot += a->query[j] * load_scalar(k + j * size, a->kv_type);
            scores[i] = dot * a->scale + bias;
            if (!isfinite(scores[i])) return FY_NUMERIC;
            if (scores[i] > next) next = scores[i];
        }
        at += n;
        if (next == -INFINITY) continue;
        if (maximum != next) {
            float rescale = expf(maximum - next);
            for (uint32_t j = 0; j < a->width; ++j) a->output[j] *= rescale;
            sum *= rescale;
            maximum = next;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (scores[i] == -INFINITY) continue;
            float weight = expf(scores[i] - maximum);
            sum += weight;
            const unsigned char *v = values + (base + i) * a->value_stride;
            for (uint32_t j = 0; j < a->width; ++j)
                a->output[j] += weight * load_scalar(v + j * lane, a->kv_type);
        }
    }
    if (!(sum > 0.0f) || !isfinite(sum)) return FY_NUMERIC;
    for (uint32_t j = 0; j < a->width; ++j) {
        a->output[j] /= sum;
        if (!isfinite(a->output[j])) return FY_NUMERIC;
    }
    return FY_OK;
}

typedef struct fy_pool {
    fy_page_spec spec;
    float *keys, *values;
    uint32_t *refs, *available;
    uint32_t owners, count, free_count, table_size;
    size_t row, block;
} fy_pool;

struct fy_pages {
    fy_pool *pool;
    uint32_t *ids;
    uint32_t first, length;
    int linear;
};

uint32_t fy_pages_rows(uint32_t capacity, uint32_t window, uint32_t page_size, uint32_t batch)
{
    if (!capacity || !fy_decode_supports(1, page_size, FY_F32) || batch > capacity) return 0;
    uint64_t rows = capacity;
    if (window) {
        uint64_t retained = (uint64_t)window + 32 + batch + page_size - 1;
        if (retained < 2ull * window) retained = 2ull * window;
        if (rows > retained) rows = retained;
    }
    rows = (rows + page_size - 1) / page_size * page_size;
    return rows <= UINT32_MAX ? (uint32_t)rows : 0;
}

static uint32_t blocks(const fy_pages *p, uint32_t length)
{
    return length ? (length - 1) / p->pool->spec.page_size + 1 : 0;
}

uint64_t fy_pages_bytes(const fy_pages *p)
{
    return p ? (uint64_t)p->pool->count * p->pool->block * 2 * sizeof(float) : 0;
}

uint32_t fy_pages_length(const fy_pages *p) { return p ? p->length : 0; }

static void dispose_pool(fy_pool *pool)
{
    free(pool->refs);
    free(pool->available);
    free(pool->keys);
    free(pool->values);
    free(pool);
}

static fy_pages *new_table(fy_pool *pool)
{
    fy_pages *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->ids = calloc(pool->table_size, sizeof(*p->ids));
    if (!p->ids) { free(p); return NULL; }
    p->pool = pool;
    ++pool->owners;
    return p;
}

/* Lowest IDs first keeps the prefill matrix contiguous. */
static void reset_free_list(fy_pool *pool, uint32_t used)
{
    pool->free_count = pool->count - used;
    for (uint32_t i = 0; i < pool->free_count; ++i) pool->available[i] = pool->count - i - 1;
}

int32_t fy_pages_create(const fy_page_spec *s, fy_pages **out)
{
    if (!out) return FY_INVALID;
    *out = NULL;
    if (!s || s->struct_size < sizeof(*s) || s->abi != FY_DECODE_ABI || !s->kv_heads ||
        !fy_decode_supports(s->width, s->page_size, FY_F32)) return FY_INVALID;
    uint32_t rows = fy_pages_rows(s->capacity, s->window, s->page_size, s->batch);
    if (!rows || s->extra_pages > (UINT32_MAX - rows) / s->page_size) return FY_INVALID;
    rows += s->extra_pages * s->page_size;
    uint64_t row = (uint64_t)s->width * s->kv_heads;
    if (row > SIZE_MAX / sizeof(float) / 2 / rows) return FY_INVALID;
    fy_pool *pool = calloc(1, sizeof(*pool));
    if (!pool) return FY_EXHAUSTED;
    pool->spec = *s;
    pool->row = (size_t)row;
    pool->block = pool->row * s->page_size;
    pool->count = rows / s->page_size;
    pool->table_size = (s->capacity - 1) / s->page_size + 1;
    pool->keys = malloc(pool->row * rows * sizeof(float));
    pool->values = malloc(pool->row * rows * sizeof(float));
    pool->refs = calloc(pool->count, sizeof(uint32_t));
    pool->available = calloc(pool->count, sizeof(uint32_t));
    if (!pool->keys || !pool->values || !pool->refs || !pool->available ||
        !(*out = new_table(pool))) {
        dispose_pool(pool);
        return FY_EXHAUSTED;
    }
    reset_free_list(pool, 0);
    (*out)->linear = 1;
    return FY_OK;
}

static void release(fy_pool *pool, uint32_t id)
{
    if (!--pool->refs[id]) pool->available[pool->free_count++] = id;
}

void fy_pages_free(fy_pages *p)
{
    if (!p) return;
    fy_pool *pool = p->pool;
    if (!--pool->owners) dispose_pool(pool);
    else for (uint32_t i = p->first; i < blocks(p, p->length); ++i) release(pool, p->ids[i]);
    free(p->ids);
    free(p);
}

int32_t fy_pages_fork(fy_pages *source, fy_pages **out)
{
    if (!source || !out || source->pool->owners == UINT32_MAX) return FY_INVALID;
    fy_pages *p = new_table(source->pool);
    if (!p) return FY_EXHAUSTED;
    p->length = source->length;
    p->first = source->first;
    for (uint32_t i = p->first; i < blocks(p, p->length); ++i) {
        p->ids[i] = source->ids[i];
        ++p->pool->refs[p->ids[i]];
    }
    source->linear = 0;
    *out = p;
    return FY_OK;
}

int32_t fy_pages_commit(fy_pages *dst, fy_pages *branch)
{
    if (!dst || !branch || dst == branch || dst->pool != branch->pool) return FY_INVALID;
    fy_pages old = *dst;
    *dst = *branch;
    *branch = old;
    fy_pages_free(branch);
    return FY_OK;
}

int32_t fy_pages_can_rewind(const fy_pages *p, uint32_t length)
{
    if (!p || length > p->length) return 0;
    uint32_t window = p->pool->spec.window;
    uint32_t first = window && length > window ? length - window : 0;
    return !length || first / p->pool->spec.page_size >= p->first;
}

int32_t fy_pages_rewind(fy_pages *p, uint32_t length)
{
    if (!fy_pages_can_rewind(p, length)) return FY_INVALID;
    uint32_t keep = length ? blocks(p, length) : p->first;
    for (uint32_t i = blocks(p, p->length); i > keep; ) release(p->pool, p->ids[--i]);
    p->length = length;
    if (!length) {
        p->first = 0;
        if (p->pool->owners == 1) {
            reset_free_list(p->pool, 0);
            p->linear = 1;
        }
    }
    return FY_OK;
}

static uint32_t oldest_needed(const fy_pages *p, uint32_t length)
{
    uint32_t window = p->pool->spec.window;
    if (!window || length <= window || length - window <= 32) return 0;
    return (length - window - 32) / p->pool->spec.page_size;
}

static uint32_t allocate_page(fy_pages *p)
{
    fy_pool *pool = p->pool;
    if (!pool->free_count) {
        /* The appended row is part of the new window. At a page boundary,
           the previous window can still include the last row of a dead page. */
        uint32_t keep = oldest_needed(p, p->length + 1);
        uint32_t i = p->first;
        while (i < keep && pool->refs[p->ids[i]] > 1) ++i;
        if (i >= keep) return UINT32_MAX;
        while (p->first <= i) release(pool, p->ids[p->first++]);
        p->linear = 0;
    }
    uint32_t id = pool->available[--pool->free_count];
    pool->refs[id] = 1;
    return id;
}

int32_t fy_pages_append(fy_pages *p, float **key, float **value)
{
    if (!p || !key || !value || key == value || p->length == p->pool->spec.capacity) return FY_INVALID;
    fy_pool *pool = p->pool;
    uint32_t logical = p->length / pool->spec.page_size;
    uint32_t tail = p->length % pool->spec.page_size;
    if (!tail || pool->refs[p->ids[logical]] > 1) {
        uint32_t id = allocate_page(p);
        if (id == UINT32_MAX) return FY_EXHAUSTED;
        if (tail) {
            uint32_t old = p->ids[logical];
            size_t bytes = pool->row * tail * sizeof(float);
            memcpy(pool->keys + id * pool->block, pool->keys + old * pool->block, bytes);
            memcpy(pool->values + id * pool->block, pool->values + old * pool->block, bytes);
            release(pool, old);
        }
        p->ids[logical] = id;
    }
    size_t offset = p->ids[logical] * pool->block + tail * pool->row;
    *key = pool->keys + offset;
    *value = pool->values + offset;
    ++p->length;
    return FY_OK;
}

int32_t fy_pages_read(const fy_pages *p, uint32_t position, uint32_t count,
    float *keys, float *values, uint64_t elements)
{
    if (!p || !keys || !values || !count || position >= p->length || count > p->length - position ||
        position / p->pool->spec.page_size < p->first || elements != (uint64_t)count * p->pool->row) return FY_INVALID;
    fy_pool *pool = p->pool;
    uint32_t size = pool->spec.page_size;
    while (count) {
        uint32_t n = size - position % size;
        if (n > count) n = count;
        size_t offset = p->ids[position / size] * pool->block + (position % size) * pool->row;
        memcpy(keys, pool->keys + offset, n * pool->row * sizeof(float));
        memcpy(values, pool->values + offset, n * pool->row * sizeof(float));
        keys += n * pool->row;
        values += n * pool->row;
        count -= n;
        position += n;
    }
    return FY_OK;
}

int32_t fy_pages_attention(const fy_pages *p, uint32_t begin, uint32_t end,
    const float *queries, float *output, uint32_t heads, float scale)
{
    if (!p || !queries || !output || !heads || end > p->length || begin >= end ||
        begin / p->pool->spec.page_size < p->first || heads % p->pool->spec.kv_heads ||
        heads > SIZE_MAX / sizeof(float) / p->pool->spec.width) return FY_INVALID;
    fy_pool *pool = p->pool;
    uint32_t width = pool->spec.width;
    fy_attention a = {0};
    a.struct_size = sizeof(a);
    a.abi = FY_DECODE_ABI;
    a.width = width;
    a.page_size = pool->spec.page_size;
    a.begin = begin;
    a.end = end;
    a.page_count = pool->table_size;
    a.physical_rows = pool->count * a.page_size;
    a.page_ids = p->ids;
    a.key_stride = a.value_stride = pool->row * sizeof(float);
    a.scale = scale;
    for (uint32_t h = 0; h < heads; ++h) {
        size_t offset = (size_t)(h / (heads / pool->spec.kv_heads)) * width;
        a.keys = pool->keys + offset;
        a.values = pool->values + offset;
        a.query = queries + (size_t)h * width;
        a.output = output + (size_t)h * width;
        int32_t status = fy_decode_attention(&a);
        if (status != FY_OK) return status;
    }
    return FY_OK;
}

static void swap_page(float *data, size_t block, uint32_t left, uint32_t right)
{
    unsigned char tmp[256];
    unsigned char *a = (unsigned char *)(data + left * block);
    unsigned char *b = (unsigned char *)(data + right * block);
    for (size_t bytes = block * sizeof(float); bytes; ) {
        size_t n = bytes < sizeof(tmp) ? bytes : sizeof(tmp);
        memcpy(tmp, a, n);
        memcpy(a, b, n);
        memcpy(b, tmp, n);
        a += n; b += n; bytes -= n;
    }
}

/* Only batched prefill requires a linear view. The normal path moves a
   contiguous window once per arena wrap. If prefill resumes after a branch
   or decode wrap, reuse the free stack as an inverse map for in-place swaps. */
static void compact(fy_pages *p)
{
    fy_pool *pool = p->pool;
    uint32_t first = oldest_needed(p, p->length);
    if (first < p->first) first = p->first;
    uint32_t live = blocks(p, p->length) - first;
    if (p->linear) {
        size_t offset = (first - p->first) * pool->block;
        size_t bytes = live * pool->block * sizeof(float);
        memmove(pool->keys, pool->keys + offset, bytes);
        memmove(pool->values, pool->values + offset, bytes);
    } else {
        uint32_t *inverse = pool->available;
        for (uint32_t i = 0; i < pool->count; ++i) inverse[i] = UINT32_MAX;
        for (uint32_t i = 0; i < live; ++i) inverse[p->ids[first + i]] = first + i;
        for (uint32_t i = 0; i < live; ++i) {
            uint32_t src = p->ids[first + i];
            if (src == i) continue;
            swap_page(pool->keys, pool->block, src, i);
            swap_page(pool->values, pool->block, src, i);
            if (inverse[i] != UINT32_MAX) p->ids[inverse[i]] = src;
            inverse[src] = inverse[i];
        }
    }
    for (uint32_t i = 0; i < live; ++i) p->ids[first + i] = i;
    for (uint32_t i = 0; i < pool->count; ++i) pool->refs[i] = i < live ? 1u : 0u;
    reset_free_list(pool, live);
    p->first = first;
    p->linear = 1;
}

int32_t fy_pages_prefill(fy_pages *p, uint32_t start, uint32_t count,
    int32_t append, fy_prefill_view *view)
{
    if (!p || !view || view->struct_size < sizeof(*view) || view->abi != FY_DECODE_ABI ||
        p->pool->owners != 1 || !count || count > p->pool->spec.batch ||
        start > p->pool->spec.capacity - count ||
        p->length != (append ? start : start + count)) return FY_INVALID;
    fy_pool *pool = p->pool;
    if (append) {
        uint32_t end = blocks(p, start + count);
        if (!p->linear || end - p->first > pool->count) compact(p);
        if (end - p->first > pool->count) return FY_EXHAUSTED;
        for (uint32_t i = blocks(p, start); i < end; ++i) p->ids[i] = allocate_page(p);
        p->length += count;
    }
    if (!p->linear || start / pool->spec.page_size < p->first) return FY_INVALID;
    view->keys = pool->keys;
    view->values = pool->values;
    view->origin = p->first * pool->spec.page_size;
    view->capacity = pool->count * pool->spec.page_size;
    return FY_OK;
}
