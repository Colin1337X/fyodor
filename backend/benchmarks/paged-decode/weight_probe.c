/* Offline sample only. Mapping and tensor validation use the native loader.
   Never writes a model or cache. 8 blocks per independently accessible group. */
#include "placement.h"
#include "file.h"
#include "runtime.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BLOCKS = 8, CODES = BLOCKS * 256, MAX_RAW = BLOCKS * 210, SAMPLES = 32, ROUNDS = 8 };
typedef struct {
    uint64_t offset;
    uint32_t checksum;
    uint16_t length;
    uint8_t packed, base;
} index_entry;
_Static_assert(sizeof(index_entry) == 16, "index size");

typedef struct {
    uint64_t tensors, bytes, groups, raw_groups, escapes, raw, stored, padding, metadata;
    uint64_t codes[256], meta[256], scales[256], minima[256];
    double direct_time, unpack_time;
} stats;

static uint32_t checksum(const uint8_t *p, size_t n)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 16777619u;
    return h;
}

static double entropy(const uint64_t counts[256])
{
    uint64_t n = 0;
    double bits = 0;
    for (unsigned i = 0; i < 256; ++i) n += counts[i];
    for (unsigned i = 0; i < 256; ++i) if (counts[i]) {
        double p = (double)counts[i] / (double)n;
        bits -= p * log2(p);
    }
    return bits;
}

static void put(uint8_t *dst, unsigned bit, unsigned width, unsigned value)
{
    dst[bit/8] |= (uint8_t)(value << (bit%8));
    if (bit%8 + width > 8) dst[bit/8+1] |= (uint8_t)(value >> (8-bit%8));
}

static unsigned get(const uint8_t *src, unsigned bit, unsigned width)
{
    unsigned value = src[bit/8];
    if (bit%8 + width > 8) value |= (unsigned)src[bit/8+1] << 8;
    return (value >> (bit%8)) & ((1u << width) - 1);
}

/* Q6_K stores low nibbles and the upper two bits in separate planes. */
static unsigned code(const uint8_t *block, unsigned i, unsigned bits)
{
    if (bits == 4) return get(block + 16, 4*i, 4);
    unsigned h = i/128, q = i/32%4, lane = i%32;
    return get(block + h*64 + (q%2)*32 + lane, q/2*4, 4) |
        (get(block + 128 + h*32 + lane, q*2, 2) << 4);
}

static void restore(uint8_t *block, unsigned i, unsigned bits, unsigned value)
{
    if (bits == 4) { put(block + 16, 4*i, 4, value); return; }
    unsigned h = i/128, q = i/32%4, lane = i%32;
    put(block + h*64 + (q%2)*32 + lane, q/2*4, 4, value & 15u);
    put(block + 128 + h*32 + lane, q*2, 2, value >> 4);
}

static unsigned encode(const uint8_t *src, unsigned bits, uint8_t *dst, uint8_t *base, stats *s)
{
    const unsigned size = bits == 4 ? 144u : 210u, meta = bits == 4 ? 16u : 18u;
    unsigned histogram[64] = {0}, best = 0, escape = (1u << (bits-1)) - 1;
    uint8_t codes[CODES];
    *base = 0;
    memset(dst, 0, 3072);
    for (unsigned b = 0; b < BLOCKS; ++b) {
        const uint8_t *block = src + b*size, *header = block + (bits == 4 ? 0 : 192);
        memcpy(dst + b*meta, header, meta);
        s->metadata += meta;
        for (unsigned j = 0; j < meta; ++j) ++s->meta[header[j]];
        if (bits == 4) {
            const uint8_t *m = header + 4;
            for (unsigned g = 0; g < 8; ++g) {
                unsigned scale = g < 4 ? (m[g] & 63u) : (m[g+4] & 15u) | ((unsigned)(m[g-4] >> 6) << 4);
                unsigned min = g < 4 ? (m[g+4] & 63u) : (m[g+4] >> 4) | ((unsigned)(m[g] >> 6) << 4);
                ++s->scales[scale]; ++s->minima[min];
            }
        } else for (unsigned g = 0; g < 16; ++g) ++s->scales[header[g]];
        for (unsigned j = 0; j < 256; ++j) {
            unsigned q = code(block, j, bits);
            codes[256*b+j] = (uint8_t)q;
            ++histogram[q]; ++s->codes[q];
        }
    }
    /* Recenter the most populated contiguous band. One code escapes to an
       appended stream at original precision, including every outlier. */
    for (unsigned start = 0; start + escape <= (1u << bits); ++start) {
        unsigned count = 0;
        for (unsigned i = start; i < start + escape; ++i) count += histogram[i];
        if (count > best) { best = count; *base = (uint8_t)start; }
    }
    uint8_t *main = dst + BLOCKS*meta;
    unsigned end = CODES*(bits-1);
    for (unsigned i = 0; i < CODES; ++i) {
        unsigned v = (unsigned)codes[i] - *base;
        if (v >= escape) { put(main, end, bits, codes[i]); end += bits; ++s->escapes; v = escape; }
        put(main, i*(bits-1), bits-1, v);
    }
    return BLOCKS*meta + (end+7)/8;
}

static int decode(const uint8_t *src, unsigned n, uint8_t base, unsigned bits, uint8_t *dst)
{
    const unsigned size = bits == 4 ? 144u : 210u, meta = bits == 4 ? 16u : 18u;
    unsigned escape = (1u << (bits-1)) - 1, end = CODES*(bits-1);
    if (n < BLOCKS*meta + end/8 || base + escape > (1u << bits)) return -1;
    const uint8_t *main = src + BLOCKS*meta;
    memset(dst, 0, size*BLOCKS);
    for (unsigned b = 0; b < BLOCKS; ++b) {
        uint8_t *block = dst + b*size;
        memcpy(block + (bits == 4 ? 0 : 192), src + b*meta, meta);
        for (unsigned j = 0; j < 256; ++j) {
            unsigned q = get(main, (b*256+j)*(bits-1), bits-1);
            if (q == escape) {
                if (end + bits > (n-BLOCKS*meta)*8) return -1;
                q = get(main, end, bits);
                end += bits;
            } else q += base;
            restore(block, j, bits, q);
        }
    }
    return BLOCKS*meta + (end+7)/8 == n ? 0 : -1;
}

static unsigned aligned(unsigned bytes) { return (bytes + 31u) & ~31u; }

static int sample(const nya_llm_tensor *tensor, unsigned bits, stats *s)
{
    unsigned raw = BLOCKS * (bits == 4 ? 144u : 210u);
    size_t groups = tensor->data_size / raw;
    if (!groups) return 0;
    unsigned count = groups < SAMPLES ? (unsigned)groups : SAMPLES;
    uint8_t blob[SAMPLES * (MAX_RAW+32)], buf[MAX_RAW], candidate[3072];
    const uint8_t *original[SAMPLES];
    index_entry index[SAMPLES];
    unsigned used = 0;
    ++s->tensors;
    s->bytes += tensor->data_size;
    /* One deterministic contiguous stripe per tensor limits random disk I/O. */
    uint32_t seed = checksum((const uint8_t *)tensor->name, strlen(tensor->name));
    size_t begin = (size_t)seed % (groups - count + 1);
    for (unsigned i = 0; i < count; ++i) {
        size_t at = begin + i;
        const uint8_t *src = original[i] = tensor->data + at*raw;
        index_entry *e = index + i;
        unsigned length = encode(src, bits, candidate, &e->base, s);
        if (decode(candidate, length, e->base, bits, buf) || memcmp(buf, src, raw) ||
            !decode(candidate, length-1, e->base, bits, buf)) return -1;
        e->offset = used;
        e->checksum = checksum(src, raw);
        e->packed = aligned(length) < aligned(raw);
        if (!e->packed) { ++s->raw_groups; length = raw; }
        e->length = (uint16_t)length;
        memcpy(blob+used, e->packed ? candidate : src, length);
        used += aligned(length);
        s->padding += aligned(length) - length;
        ++s->groups;
    }
    s->raw += count*raw;
    s->stored += used + count*sizeof(index_entry);
    /* Repeat a deterministic permutation over a hot working set. Compare the
       full output on each iteration to force observable materialization. */
    for (unsigned packed = 0; packed < 2; ++packed) {
        double start = nya_runtime_monotonic_seconds();
        for (unsigned r = 0; r < ROUNDS; ++r) for (unsigned i = 0; i < count; ++i) {
            unsigned j = (i*37+r) % count;
            const index_entry *e = index + j;
            if (!packed) memcpy(buf, original[j], raw);
            else if (e->offset > used || e->length > used-e->offset) return -1;
            else if (e->packed) {
                if (decode(blob+e->offset, e->length, e->base, bits, buf)) return -1;
            } else memcpy(buf, blob+e->offset, raw);
            if (memcmp(buf, original[j], raw) || (!r && checksum(buf, raw) != e->checksum)) return -1;
        }
        double elapsed = nya_runtime_monotonic_seconds() - start;
        if (packed) s->unpack_time += elapsed;
        else s->direct_time += elapsed;
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) return 2;
    FILE *f = nya_file_open_read(argv[1]);
    if (!f) return 1;
    uint64_t bytes;
    int failed = nya_file_regular_size(f, &bytes);
    fclose(f);
    char error[512] = {0};
    nya_llm_context *model = NULL;
    if (failed || nya_llm_inspect(argv[1], bytes, &model, error, sizeof(error))) {
        fprintf(stderr, "inspection failed: %s\n", error);
        return 1;
    }
    printf("{\"kind\":\"exploratory\",\"file_bytes\":%" PRIu64 ",\"blocks_per_group\":%d,"
        "\"sample_limit_per_tensor\":%d,\"rounds\":%d,\"classes\":[\n", bytes, BLOCKS, SAMPLES, ROUNDS);
    for (unsigned bits = 4; bits <= 6; bits += 2) {
        stats s = {0};
        for (size_t t = 0; t < model->tensor_count; ++t) {
            const nya_llm_tensor *tensor = model->tensors + t;
            if (tensor->type == (bits == 4 ? NYA_LLM_TENSOR_Q4_K : NYA_LLM_TENSOR_Q6_K) &&
                sample(tensor, bits, &s)) {
                fprintf(stderr, "reconstruction or validation failed\n");
                nya_llm_free(model);
                return 1;
            }
        }
        if (!s.raw) { nya_llm_free(model); fprintf(stderr,"missing sampled class\n"); return 1; }
        printf("%s{\"type\":\"Q%u_K\",\"tensors\":%" PRIu64 ",\"class_bytes\":%" PRIu64
            ",\"groups\":%" PRIu64 ",\"raw_fallback_groups\":%" PRIu64 ",\"candidate_escapes\":%" PRIu64
            ",\"metadata_bytes\":%" PRIu64 ",\"index_bytes\":%" PRIu64 ",\"padding_bytes\":%" PRIu64
            ",\"sample_bytes\":%" PRIu64 ",\"layout_bytes\":%" PRIu64 ",\"savings_percent\":%.6f,"
            "\"entropy_bits\":{\"code\":%.6f,\"scale\":%.6f,\"minimum\":%.6f,\"metadata_byte\":%.6f},"
            "\"direct_check_ms\":%.6f,\"unpack_check_ms\":%.6f,\"byte_exact\":true}",
            bits == 4 ? "" : ",\n", bits, s.tensors, s.bytes, s.groups, s.raw_groups, s.escapes,
            s.metadata, s.groups*16, s.padding, s.raw, s.stored, 100*(1-(double)s.stored/(double)s.raw),
            entropy(s.codes), entropy(s.scales), entropy(s.minima), entropy(s.meta),
            1000*s.direct_time, 1000*s.unpack_time);
    }
    puts("\n]}");
    nya_llm_free(model);
    return 0;
}
