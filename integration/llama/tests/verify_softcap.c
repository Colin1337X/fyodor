/* Build against a patched CPU tree.
 * cc -std=c17 -O3 -I"$LLAMA/ggml/include" -c integration/llama/tests/verify_softcap.c -o softcap.o
 * c++ softcap.o -L"$BUILD/ggml/src" -lggml -lggml-cpu -lggml-base -pthread -o softcap
 * ./softcap
 */
#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Failed line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static void check(int width, int rows, int threads, bool inplace) {
    struct ggml_context * ctx = ggml_init((struct ggml_init_params){ 32u << 20, NULL, false });
    CHECK(ctx);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    float * data = x->data;
    for (int i = 0; i < width*rows; ++i) data[i] = ((i * 991) % 8191 - 4095) / 125.0f;
    data[0] = -0.0f;
    data[1] = INFINITY;
    data[2] = -INFINITY;
    data[3] = NAN;

    // Include a parallel producer so GGML uses the whole worker pool, as
    // for Gemma's output projection. A lone tanh node gets one worker.
    struct ggml_tensor * logits = ggml_mul(ctx, x, ggml_new_f32(ctx, 1.0f));
    struct ggml_tensor * v = ggml_scale(ctx, logits, 1.0f/30.0f);
    v = inplace ? ggml_tanh_inplace(ctx, v) : ggml_tanh(ctx, v);
    struct ggml_tensor * y = ggml_scale(ctx, v, 30.0f);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    // One worker always takes the original whole-row path.
    CHECK(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
    const size_t bytes = ggml_nbytes(y);
    void * reference = malloc(bytes);
    CHECK(reference);
    memcpy(reference, y->data, bytes);
    memset(v->data, 0xff, bytes);
    memset(y->data, 0xff, bytes);
    CHECK(ggml_graph_plan(graph, threads, NULL).n_threads == threads);
    CHECK(ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS);
    CHECK(!memcmp(reference, y->data, bytes));
    free(reference);
    ggml_free(ctx);
}

int main(void) {
    for (int inplace = 0; inplace <= 1; ++inplace) {
        check(262144, 1, 4, inplace);
        check(262144, 2, 4, inplace);
        check(65537, 2, 3, inplace);
        check(65536, 1, 4, inplace);
        check(65535, 1, 4, inplace);
        check(65536, 4, 4, inplace);
    }
    puts("12 softcap graphs matched the single-thread result byte for byte");
}
