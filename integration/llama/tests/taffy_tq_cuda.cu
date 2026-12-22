// Standalone CUDA regression. Compile this file twice, as C17 with
// FYODOR_TQ_TEST_CPU defined, then as CUDA C++17 with the patched llama.cpp
// src directory on the include path. Link the two objects into one executable.
// The C-only helper exposes packed bytes without changing the public codec ABI.
#ifdef FYODOR_TQ_TEST_CPU
#include "turboquant.c"

const unsigned char * fyodor_test_packed_bytes(const nya_turboquant_cache * cache) {
    return cache->data;
}
#else
#include "turboquant.h"
#include "fyodor-tq-cuda.cu"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

extern "C" const unsigned char * fyodor_test_packed_bytes(const nya_turboquant_cache *);

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #expr); return false; \
} } while (0)

struct geometry {
    int width, rows, kv_heads, query_heads, window;
};

static bool verify(const geometry & g, unsigned bits) {
    const int d = g.width, capacity = g.rows + 4;
    const int nq = d * g.query_heads, nk = d * g.kv_heads;
    const float scale = 1.0f / std::sqrt(float(d));
    std::printf("TQ%u, width %d, rows %d, KV/query heads %d/%d, window %d\n",
                bits, d, g.rows, g.kv_heads, g.query_heads, g.window);
    std::fflush(stdout);
    std::unique_ptr<nya_turboquant_cache, decltype(&nya_turboquant_free)> cpu(
        nya_turboquant_create(d, g.kv_heads, capacity, bits, 42), nya_turboquant_free);
    CHECK(cpu);
    const auto tables = nya_turboquant_parameters(cpu.get());
    std::unique_ptr<void, decltype(&fyodor_tq_gpu_free)> gpu(
        fyodor_tq_gpu_create(d, g.kv_heads, capacity, bits, tables.rotation, tables.sketch,
                             tables.key_book, tables.value_book), fyodor_tq_gpu_free);
    CHECK(gpu);
    const auto & layout = static_cast<tq_state *>(gpu.get())->layout;
    const auto stride = nya_turboquant_token_bytes(cpu.get());
    const auto prefix = uintptr_t(layout.data) - uintptr_t(layout.rotation);
    CHECK(stride == size_t(layout.head_bytes) * g.kv_heads);
    CHECK(prefix + stride * capacity == nya_turboquant_device_bytes(d, g.kv_heads, capacity, bits));

    std::vector<float> q(g.rows*nq), k(g.rows*nk), v(g.rows*nk);
    std::vector<float> actual(g.rows*nq), expected(g.rows*nq);
    std::vector<int32_t> positions(g.rows);
    std::vector<unsigned char> packed(g.rows*stride);
    uint32_t seed = 3u*d + bits;
    auto fill = [&](std::vector<float> & values) {
        for (float & x : values) {
            seed = 1664525u*seed + 1013904223u;
            x = float(seed >> 8) / 8388608.0f - 1.0f;
        }
    };
    fill(q);
    fill(k);
    fill(v);
    // Include a zero key and value, which exercise a zero residual norm.
    for (int j = 0; j < nk; ++j) { k[j] = v[j] = 0.0f; }

    auto run = [&](int start, int count, bool shared, bool assistant, int window) {
        for (int row = 0; row < count; ++row) {
            positions[row] = start + row;
            if (!shared) {
                CHECK(!nya_turboquant_store(cpu.get(), positions[row], k.data()+row*nk, v.data()+row*nk));
            }
            CHECK(!nya_turboquant_attention(cpu.get(), q.data()+row*nq, g.query_heads,
                   positions[row] - int(assistant), window, scale, expected.data()+row*nq));
        }
        CHECK(!fyodor_tq_gpu_run(gpu.get(), q.data(), shared ? nullptr : k.data(),
               shared ? nullptr : v.data(), positions.data(), actual.data(), g.query_heads,
               count, window, scale, assistant));
        const size_t bytes = (start + count - int(assistant))*stride;
        CHECK(cudaMemcpy(packed.data(), layout.data, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(!std::memcmp(packed.data(), fyodor_test_packed_bytes(cpu.get()), bytes));
        for (int i = 0; i < count*nq; ++i) {
            // Warp reductions may differ from the sequential FP64 reference
            // in their final rounding. Packed codes above must agree exactly.
            if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > 1e-5f) {
                std::fprintf(stderr, "Position %d, element %d: CPU %.9g, CUDA %.9g\n",
                             start + i/nq, i%nq, expected[i], actual[i]);
                return false;
            }
        }
        return true;
    };
    CHECK(run(0, g.rows, false, false, g.window));
    CHECK(run(g.rows-1, 1, true, false, 0));
    CHECK(run(g.rows, 1, true, true, g.window));
    // Reject the last three positions, replace two, query the committed
    // prefix with MTP and then append the correction at the old final slot.
    CHECK(run(g.rows-3, 2, false, false, g.window));
    CHECK(run(g.rows-1, 1, true, true, g.window));
    CHECK(run(g.rows-1, 1, false, false, g.window));

    positions[0] = g.rows + 2;
    CHECK(fyodor_tq_gpu_run(gpu.get(), q.data(), k.data(), v.data(), positions.data(),
                            actual.data(), g.query_heads, 1, g.window, scale, 0));
    positions[0] = 0;
    CHECK(fyodor_tq_gpu_run(gpu.get(), q.data(), nullptr, nullptr, positions.data(),
                            actual.data(), g.query_heads, 1, g.window, scale, 1));
    positions[0] = g.rows;
    q[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(fyodor_tq_gpu_run(gpu.get(), q.data(), nullptr, nullptr, positions.data(),
                            actual.data(), g.query_heads, 1, g.window, scale, 1));
    return true;
}

int main(int argc, char ** argv) {
    const bool quick = argc == 2 && !std::strcmp(argv[1], "--quick");
    if (argc > 1 && !quick) {
        std::fprintf(stderr, "Usage: taffy_tq_cuda [--quick]\n");
        return 2;
    }
    const geometry cases[] = {
        {32, 6, 1, 2, 3},
        {33, 9, 2, 6, 0},      // unaligned code and norm fields
        {64, 151, 2, 4, 128},  // multiple input tiles and causal partitions
        {128, 73, 2, 4, 0},
        {256, 8, 16, 32, 4},
        {512, 6, 4, 32, 0},
    };
    for (unsigned bits = 3; bits <= 4; ++bits) {
        for (const auto & g : cases) {
            if (quick && g.width > 64) { continue; }
            if (!verify(g, bits)) { return 1; }
        }
    }
    std::puts("CUDA TurboQuant packed bytes and attention passed.");
    return 0;
}
#endif
