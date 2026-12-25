/* Run against the same GGML AVX2/FMA/F16C libraries as verify_avx2.c.
 * cc -std=c17 -O3 -mavx2 -mfma -mf16c -Ibackend/decode -I"$LLAMA/ggml/include" \
 *    -I"$LLAMA/ggml/src" -c integration/llama/tests/verify_fused.c -o fused.o
 * c++ fused.o -L"$BUILD/ggml/src" -lggml -lggml-cpu -lggml-base -pthread -o fused
 * ./fused
 */
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "fyodor_verify_avx2.h"
#include "fyodor_fused_pack.h"
#include "fyodor_fused_avx2.h"
#include "fyodor_fused_binding.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Failed line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static uint32_t next_random(void) {
    static uint32_t state = 179;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static uint16_t half_scale(int i) {
    // Zero, subnormal, negative scales and non-powers of two.
    static const uint16_t scales[] = { 0, 1, 0x8000, 0x3c00, 0xbacd, 0x1011, 0x3bff };
    return i % 11 < 7 ? scales[i % 11] : (uint16_t) (0x2000 + (next_random() & 0x1fff));
}

// Each ordinary block uses one of two disjoint 16-entry palettes. A block
// with 32 unique codes cannot use either table and must take the escape path.
static int8_t code(bool five, int i, int j, bool escape) {
    const int v = escape ? (i + j) & 31 : 16 * (i & 1) + ((j * 7 + i + j / 16) & 15);
    return (int8_t) (five ? v - 16 : (v * 255 / 31) - 128);
}

static void weights(void * src, bool five, int count, int period) {
    for (int i = 0; i < count; ++i) {
        const bool escape = period && i % period == 0;
        if (five) {
            block_q5_0 * x = (block_q5_0 *) src + i;
            x->d = half_scale(i);
            for (int j = 0; j < 32; ++j) {
                const unsigned q = (unsigned) (code(true, i, j, escape) + 16);
                x->qs[j & 15] |= (uint8_t) ((q & 15) << (4 * (j / 16)));
                x->qh[j / 8] |= (uint8_t) ((q >> 4) << (j & 7));
            }
        } else {
            block_q8_0 * x = (block_q8_0 *) src + i;
            x->d = half_scale(i);
            for (int j = 0; j < 32; ++j) x->qs[j] = code(false, i, j, escape);
        }
    }
}

// Independently verify every scale and signed code, including rows whose
// zero scale would hide a bad palette or index from a dot-product check.
static void inspect(const struct fy_fused_matrix * m, const void * src, bool five, int period) {
    CHECK(m->offsets[0] == 0 && m->offsets[m->rows] == m->bytes);
    const uint8_t * tables = NULL;
    unsigned n = 0;
    for (int row = 0; row < m->rows; ++row) {
        CHECK(m->offsets[row] < m->offsets[row+1] && m->offsets[row+1] <= m->bytes);
        const uint8_t * p = m->data + m->offsets[row];
        const uint8_t * end = m->data + m->offsets[row+1];
        if (row % 64 == 0) {
            n = *p++;
            CHECK(end - p >= 16 * n);
            tables = p;
            p += 16 * n;
        }
        for (int k = 0; k < m->blocks; ++k) {
            const int i = row * m->blocks + k;
            const bool escape = period && i % period == 0;
            const uint16_t scale = five ? ((const block_q5_0 *) src)[i].d : ((const block_q8_0 *) src)[i].d;
            CHECK(end - p >= (escape ? 35 : 19) && !memcmp(p, &scale, sizeof(scale)));
            const unsigned id = p[2];
            CHECK(escape ? id == 255 : id < n);
            p += 3;
            for (int j = 0; j < 32; ++j) {
                const unsigned idx = (p[j & 15] >> (4 * (j / 16))) & 15;
                const uint8_t v = escape ? p[j] : tables[16 * id + idx];
                CHECK(v == (uint8_t) code(five, i, j, escape));
            }
            p += escape ? 32 : 16;
        }
        CHECK(p == end);
    }
}

static void test(bool five, int rows, int blocks, int period) {
    const enum ggml_type type = five ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0;
    const int k = blocks * QK8_0;
    const size_t stride = ggml_row_size(type, k);
    void * src = calloc(rows, stride);
    CHECK(src);
    weights(src, five, rows * blocks, period);
    struct fy_fused_matrix m = {0};
    bool packed = fy_fused_pack(&m, src, rows, blocks, five);
    if (period == 1) {
        CHECK(!packed && !m.data && !m.offsets && !m.bytes);
        fy_fused_free(&m);
        free(src);
        return;
    }
    CHECK(packed && m.rows == rows && m.blocks == blocks);
    CHECK(m.bytes + sizeof(*m.offsets) * (rows + 1) < stride * rows);
    inspect(&m, src, five, period);

    block_q8_0 * y = malloc((2 * blocks + 1) * sizeof(*y));
    float * ref = malloc(2 * rows * sizeof(*ref));
    float * out = malloc((2 * rows + 4) * sizeof(*out));
    CHECK(y && ref && out);
    const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(type);
    CHECK(traits->vec_dot_type == GGML_TYPE_Q8_0 && traits->vec_dot);
    for (int col = 0; col < 2; ++col) {
        block_q8_0 * v = y + col * (blocks + 1);
        for (int j = 0; j < blocks; ++j) {
            v[j].d = half_scale(j + 4 + col);
            for (int l = 0; l < QK8_0; ++l) v[j].qs[l] = (int8_t) ((int) (next_random() % 255) - 127);
        }
        for (int r = 0; r < rows; ++r)
            traits->vec_dot(k, ref + col * rows + r, 0, (const char *) src + stride * r, 0, v, 0, 1);
    }
    fy_verify_rows(type, k, src, stride, y, y + blocks + 1, out, out + rows, rows);
    CHECK(!memcmp(out, ref, 2 * rows * sizeof(float)));
    free(src); // Direct calls below must consume only the packed weights.

    for (int pair = 0; pair <= 1; ++pair) {
        const block_q8_0 * b = pair ? y + blocks + 1 : NULL;
        for (int step = 0; step < 2; ++step) {
            for (int start = 0; start < rows;) {
                // Cross segment boundaries and start inside palette segments.
                int count = step ? (int) (next_random() % 79) + 1 : rows;
                if (count > rows - start) count = rows - start;
                float * u = out + 1, * v = u + count + 2;
                u[-1] = v[-1] = u[count] = v[count] = -123.25f;
                memset(u, 0xff, sizeof(float) * count);
                memset(v, 0xff, sizeof(float) * count);
                fy_fused_rows(&m, start, count, y, b, u, pair ? v : NULL);
                CHECK(!memcmp(ref + start, u, sizeof(float) * count));
                if (pair) CHECK(!memcmp(ref + rows + start, v, sizeof(float) * count));
                CHECK(u[-1] == -123.25f && u[count] == -123.25f && v[-1] == -123.25f && v[count] == -123.25f);
                start += count;
            }
        }
    }
    fy_fused_free(&m);
    free(out);
    free(ref);
    free(y);
}

#if defined(__x86_64__) && (defined(__linux__) || defined(__MINGW64__))
// Dispatch through the patched GGML scheduler. Destroy the raw weight payload
// after computing the control so a silent fallback cannot produce the answer.
static void graph_test(bool five, int slots, int cols) {
    const int rows = 193, experts = slots ? 4 : 1;
    const int blocks = slots ? 22 : 66, k = blocks*32;
    struct ggml_context * ctx = ggml_init((struct ggml_init_params){8u << 20, NULL, false});
    CHECK(ctx);
    struct ggml_tensor * w = ggml_new_tensor_3d(ctx, five ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0, k, rows, experts);
    memset(w->data, 0, ggml_nbytes(w));
    weights(w->data, five, rows*experts*blocks, 41);
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, slots ? slots : cols, slots ? cols : 1);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) {
        ((float *)x->data)[i] = (float)((int)(next_random() & 2047) - 1024)/512;
    }
    struct ggml_tensor * y;
    if (slots) {
        const int32_t routes[] = {0, 1, 2, 3, -1, 0};
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, cols);
        memcpy(ids->data, routes, ggml_nbytes(ids));
        struct ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts);
        for (int j = 0; j < experts; ++j) ((float *)scale->data)[j] = 0.25f*(j+1);
        y = ggml_mul_mat_id_ext(ctx, w, x, ids, scale, NULL);
    } else {
        y = ggml_mul_mat(ctx, w, x);
    }
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    struct ggml_cplan plan = ggml_graph_plan(graph, 2, NULL);
    if (plan.work_size) {
        plan.work_data = malloc(plan.work_size);
        CHECK(plan.work_data);
    }
    plan.use_ref = true;
    CHECK(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    void * ref = malloc(ggml_nbytes(y));
    CHECK(ref);
    memcpy(ref, y->data, ggml_nbytes(y));
    struct fy_fused_matrix m;
    CHECK(fy_fused_pack(&m, w->data, rows*experts, blocks, five));
    struct fy_fused_binding binding = {&m, true, 0, 0, 0, 0};
    w->flags |= FY_FUSED_WEIGHT_FLAG;
    w->extra = &binding;
    memset(w->data, 0, ggml_nbytes(w));
    memset(y->data, 0xff, ggml_nbytes(y));
    plan.use_ref = false;
    CHECK(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    CHECK(!memcmp(ref, y->data, ggml_nbytes(y)));
    CHECK(binding.singles + 2*binding.pairs == (uint64_t)rows*(slots ? (cols == 2 ? 5 : 3) : cols));
    CHECK(binding.original == w->nb[1]*(binding.singles + binding.pairs));
    CHECK(binding.stored && binding.stored < binding.original);
    w->extra = NULL;
    w->flags &= ~FY_FUSED_WEIGHT_FLAG;
    fy_fused_free(&m);
    free(ref);
    free(plan.work_data);
    ggml_free(ctx);
}
#endif

int main(void) {
    ggml_cpu_init();
    const int shapes[][2] = {
        {63,7}, {64,22}, {65,23}, {129,66}, {143,88}, {2816,22},
        {127,95}, {128,96}, {129,97}, {65,256},
    };
    for (int five = 0; five <= 1; ++five) {
        for (size_t i = 0; i < sizeof(shapes)/sizeof(*shapes); ++i) {
            test(five, shapes[i][0], shapes[i][1], 0);
            test(five, shapes[i][0], shapes[i][1], 41);
        }
        test(five, 65, 22, 1);
    }
    printf("%zu packed matrices matched GGML for one and two columns, 2 incompressible matrices fell back\n",
           4*sizeof(shapes)/sizeof(*shapes));
#if defined(__x86_64__) && (defined(__linux__) || defined(__MINGW64__))
    for (int five = 0; five <= 1; ++five) {
        for (int cols = 1; cols <= 2; ++cols) {
            graph_test(five, 0, cols);
            graph_test(five, 1, cols);
            graph_test(five, 3, cols);
        }
    }
    puts("12 GGML graph runs matched with the original weight payload zeroed");
#endif
}
