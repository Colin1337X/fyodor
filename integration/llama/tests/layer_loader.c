/* Standalone Linux test using the pinned llama.cpp headers, no GGML library or model.
 * From the Fyodor root, set LLAMA to the llama.cpp source directory and run
 * cc -std=c17 -O2 -pthread -Ibackend/decode -isystem "$LLAMA/ggml/include" \
 *    -isystem "$LLAMA/ggml/src" integration/llama/tests/layer_loader.c -o /tmp/layer-loader
 * timeout 30s /tmp/layer-loader
 * For sanitizer runs add -fsanitize=address,undefined or separately -fsanitize=thread.
 */
#define _POSIX_C_SOURCE 200809L
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "fyodor_layer_loader.h"
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Failed line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

/* The test supplies only the buffer metadata and clock used by the real loader.
 * Every synthetic tensor is a byte vector, so ne[0] is also its size. */
static struct ggml_backend_device cpu;
static struct ggml_backend_buffer_type packed_type = { .device = &cpu };
static struct ggml_backend_buffer packed = { .buft = &packed_type, .usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS };
static struct ggml_backend_buffer host = { .usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS };
static struct ggml_backend_buffer device = { .usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS };
static struct ggml_backend_buffer scratch = { .usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE };

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b == &host || b == &scratch; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t b) { return b == &packed ? "CPU_REPACK" : "DEVICE"; }
ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t b) { return b->buft; }
ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t t) { return t->device; }
enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t d) {
    return d == &cpu ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t b) { return b->usage; }
size_t ggml_nbytes(const struct ggml_tensor * t) { return (size_t) t->ne[0]; }
int64_t ggml_time_us(void) {
    struct timespec ts;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return ts.tv_sec*1000000 + ts.tv_nsec/1000;
}

int main(void) {
    CHECK(fy_layer_number("blk.2147483647.x") == INT_MAX);
    CHECK(fy_layer_number("blk.2147483648.x") == -1);
    CHECK(fy_layer_number("blk.-1.x") == -1);
    CHECK(fy_layer_number("blk..x") == -1);

    unsigned char data[513];
    for (size_t i = 0; i < sizeof(data); ++i) data[i] = (unsigned char) (i*113);
    for (size_t n = 1; n <= 512; ++n) {
        uint64_t expected = 0;
        const size_t aligned = n - n%8;
        for (size_t i = 0; i < aligned; ++i) ((unsigned char *) &expected)[i%8] ^= data[1+i];
        for (size_t i = aligned; i < n; ++i) expected ^= data[1+i];
        CHECK(fy_layer_read(data+1, n) == expected);
    }

    struct ggml_tensor a = { .name="blk.0.ffn_up.weight", .data=data+1, .ne={51}, .buffer=&host };
    struct ggml_tensor b = { .name="blk.1.ffn_down_exps.weight", .data=data+61, .ne={64}, .buffer=&host };
    struct ggml_tensor c = { .name="blk.1.attn_q.weight", .data=data+151, .ne={99}, .buffer=&packed };
    struct ggml_tensor d = { .name="blk.1.attn_q.weight", .data=data+250, .ne={50}, .buffer=&host };
    struct ggml_tensor e = { .name="blk.3.attn_q.weight", .data=data+302, .ne={211}, .buffer=&host };
    struct ggml_tensor view = { .view_src=&c };
    struct ggml_tensor x = { .name="blk.5.attn_q.weight", .data=data, .ne={64}, .buffer=&device };
    struct ggml_tensor y = { .name="blk.5.ffn_up.weight", .data=data, .ne={64}, .buffer=&scratch };
    struct ggml_tensor z = { .name="output.weight", .data=data, .ne={64}, .buffer=&host };
    struct ggml_tensor ops[] = {
        { .src={&a,&x,&y,&z}, .flags=GGML_TENSOR_FLAG_COMPUTE },
        { .src={&a,&view,&d}, .flags=GGML_TENSOR_FLAG_COMPUTE },
        { .src={&a,&c,&b},    .flags=GGML_TENSOR_FLAG_COMPUTE },
        { .src={&e},          .flags=GGML_TENSOR_FLAG_COMPUTE },
        { .src={&view,&b,&c,&d}, .flags=GGML_TENSOR_FLAG_COMPUTE },
    };
    struct ggml_tensor * nodes[] = { ops, ops+1, ops+2, ops+3, ops+4 };
    struct ggml_cgraph graph = { .n_nodes=5, .nodes=nodes };
    CHECK(unsetenv("FYODOR_LAYER_LOAD") == 0 && !fy_layer_begin(&graph));
    CHECK(setenv("FYODOR_LAYER_LOAD", "unknown", 1) == 0 && !fy_layer_begin(&graph));
    for (int i = 0; i < 128; ++i) {
        const bool full = (i & 1) != 0;
        CHECK(setenv("FYODOR_LAYER_LOAD", full ? "full" : "dense", 1) == 0);
        CHECK(setenv("FYODOR_LAYER_TRACE", i < 2 ? "1" : "0", 1) == 0);
        struct fy_layer_loader * l = fy_layer_begin(&graph);
        CHECK(l && l->count == 3);
        CHECK(l->jobs[0].layer == 0 && l->jobs[0].node == 0);
        CHECK(l->jobs[1].layer == 1 && l->jobs[1].node == 1);
        CHECK(l->jobs[2].layer == 3 && l->jobs[2].node == 3);
        /* Exercise early shutdown both before the first node and mid-graph. */
        if (i%8 < 6) fy_layer_step(l, 0);
        if (i%8 < 4) {
            fy_layer_step(l, 2);  /* fusion can skip node 1 */
            fy_layer_step(l, 4);
            CHECK(l->completed == l->count && l->submitted == l->completed);
            CHECK(l->bytes == 51u + 99u + 50u + 211u + (full ? 64u : 0u));
            CHECK(l->digest == fy_layer_read(e.data, 211));
        }
        fy_layer_end(l);
    }
    puts("Passed 512 read lengths and 128 complete or aborted graph runs");
}
