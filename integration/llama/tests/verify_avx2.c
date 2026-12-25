/* Build against a patched AVX2/FMA/F16C CPU tree with GGML_CPU_TILED_MM_FORCE unset.
 * cc -std=c17 -O3 -mavx2 -mfma -mf16c -Ibackend/decode -I"$LLAMA/ggml/include" \
 *    -I"$LLAMA/ggml/src" -c integration/llama/tests/verify_avx2.c -o verify.o
 * c++ verify.o -L"$BUILD/ggml/src" -lggml -lggml-cpu -lggml-base -pthread -o verify
 * On MinGW replace the three -l options with the full paths to the GGML .a files.
 */
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "fyodor_verify_avx2.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Failed line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static float sample(void) {
    static uint32_t state = 42;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return ((int)(state & 65535) - 32768) / 16384.0f;
}

// slots = 0 for dense, 1 for shared gate/up inputs, 3 for expert-specific down inputs.
static void test(enum ggml_type type, int k, int cols, int strided, int slots) {
    const int rows = 73; // ragged last chunk, two workers
    const int experts = slots ? 4 : 1;
    const int inputs = slots ? slots : 1;
    const enum ggml_type input_type = ggml_get_type_traits_cpu(type)->vec_dot_type;
    CHECK(fy_verify_supported(type, input_type, k));
    const int stride = k + (strided ? QK_K : 0);
    struct ggml_context * ctx = ggml_init((struct ggml_init_params){ 8u << 20, NULL, false });
    CHECK(ctx);
    struct ggml_tensor * weights = ggml_new_tensor_3d(ctx, type, stride, rows, experts);
    struct ggml_tensor * data = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, inputs, cols);
    struct ggml_tensor * packed = ggml_new_tensor_3d(ctx, input_type, stride, inputs, cols);
    float * tmp = malloc((size_t)stride * rows * experts * sizeof(float));
    CHECK(tmp);
    for (int j = 0; j < stride * rows * experts; ++j) tmp[j] = j < stride ? 0.0f : sample();
    CHECK(ggml_quantize_chunk(type, tmp, weights->data, 0, rows * experts, stride, NULL) == ggml_nbytes(weights));
    free(tmp);
    for (int c = 0; c < inputs * cols; ++c) {
        float * f = (float *)data->data + k*c;
        for (int j = 0; j < k; ++j) f[j] = sample();
        ggml_get_type_traits_cpu(input_type)->from_float(f, (char *)packed->data + packed->nb[1]*c, k);
    }

    struct ggml_tensor * z;
    if (slots) {
        // Same expert, different slot; odd counts; skipped slots and unused experts.
        static const int32_t routes[][3] = {
            {0, 1, 2}, {3, -1, 0}, {1, 0, 3}, {2, 1, 0}, {0, 3, 2}, {3, 0, -1}, {1, 3, 0}
        };
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, cols);
        memcpy(ids->data, routes, cols * sizeof(routes[0]));
        struct ggml_tensor * x = ggml_view_3d(ctx, weights, k, rows, experts, weights->nb[1], weights->nb[2], 0);
        struct ggml_tensor * y = strided ? ggml_view_3d(ctx, packed, k, inputs, cols, packed->nb[1], packed->nb[2], 0) : data;
        struct ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts);
        for (int j = 0; j < experts; ++j) ((float *)scale->data)[j] = sample();
        z = ggml_mul_mat_id_ext(ctx, x, y, ids, scale, NULL);
    } else {
        struct ggml_tensor * x = ggml_view_2d(ctx, weights, k, rows, weights->nb[1], 0);
        struct ggml_tensor * y = strided ? ggml_view_2d(ctx, packed, k, cols, packed->nb[1], 0) : data;
        z = ggml_mul_mat(ctx, x, y);
    }
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, z);
    struct ggml_cplan plan = ggml_graph_plan(g, 2, NULL);
    if (plan.work_size) {
        plan.work_data = malloc(plan.work_size);
        CHECK(plan.work_data);
    }
    plan.use_ref = true;
    CHECK(ggml_graph_compute(g, &plan) == GGML_STATUS_SUCCESS);
    float * ref = malloc(ggml_nbytes(z));
    CHECK(ref);
    memcpy(ref, z->data, ggml_nbytes(z));
    memset(z->data, 0xff, ggml_nbytes(z));
    plan.use_ref = false;
    CHECK(ggml_graph_compute(g, &plan) == GGML_STATUS_SUCCESS);
    CHECK(!memcmp(ref, z->data, ggml_nbytes(z)));

    // Exercise the kernels directly too, so a skipped dispatch cannot hide a wrong result.
    for (int c = 0; !slots && c + 1 < cols; c += 2) {
        const char * a = (char *)packed->data + packed->nb[1]*c;
        float u[73], v[73];
        fy_verify_rows(type, k, weights->data, weights->nb[1], a, a + packed->nb[1], u, v, rows);
        CHECK(!memcmp(u, ref + c*rows, sizeof(u)));
        CHECK(!memcmp(v, ref + (c + 1)*rows, sizeof(v)));
    }
    free(ref);
    free(plan.work_data);
    ggml_free(ctx);
}

int main(void) {
    ggml_cpu_init();
    const enum ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0 };
    const int lengths[][3] = { { QK_K, 3840, 15360 }, { QK8_0, 704, 2112 } };
    for (int t = 0; t < 4; ++t)
        for (int cols = 1; cols <= 7; ++cols)
            for (int stride = 0; stride < 2; ++stride) {
                for (int k = 0; k < 3; ++k)
                    test(types[t], lengths[t/2][k], cols, stride, 0);
                test(types[t], t < 2 ? 2816 : 704, cols, stride, 1);
                test(types[t], t < 2 ? 2816 : 704, cols, stride, 3);
            }
    puts("168 dense and 112 expert AVX2 verification matrices matched GGML byte for byte");
}
