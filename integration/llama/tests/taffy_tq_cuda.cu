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

static bool verify(const geometry & g, unsigned bits, bool fast) {
    const int d = g.width, capacity = g.rows + 4;
    const int nq = d * g.query_heads, nk = d * g.kv_heads;
    const float scale = 1.0f / std::sqrt(float(d));
    std::printf("%s TQ%u, width %d, rows %d, KV/query heads %d/%d, window %d\n",
                fast ? "Structured" : "Dense", bits, d, g.rows, g.kv_heads, g.query_heads, g.window);
    std::fflush(stdout);
    const auto create_cpu = fast ? nya_turboquant_create_fast : nya_turboquant_create;
    const auto create_gpu = fast ? fyodor_tq_gpu_create_fast : fyodor_tq_gpu_create;
    const auto device_bytes = fast ? nya_turboquant_fast_device_bytes : nya_turboquant_device_bytes;
    std::unique_ptr<nya_turboquant_cache, decltype(&nya_turboquant_free)> cpu(
        create_cpu(d, g.kv_heads, capacity, bits, 42), nya_turboquant_free);
    CHECK(cpu);
    const auto tables = fast ? nya_turboquant_fast_parameters(cpu.get()) : nya_turboquant_parameters(cpu.get());
    const auto other = fast ? nya_turboquant_parameters(cpu.get()) : nya_turboquant_fast_parameters(cpu.get());
    CHECK(tables.rotation && tables.sketch && tables.key_book && tables.value_book);
    CHECK(!other.rotation && !other.sketch && !other.key_book && !other.value_book);
    std::unique_ptr<void, decltype(&fyodor_tq_gpu_free)> gpu(
        create_gpu(d, g.kv_heads, capacity, bits, tables.rotation, tables.sketch,
                   tables.key_book, tables.value_book), fyodor_tq_gpu_free);
    CHECK(gpu);
    const auto & layout = static_cast<tq_state *>(gpu.get())->layout;
    const auto stride = nya_turboquant_token_bytes(cpu.get());
    const auto prefix = uintptr_t(layout.data) - uintptr_t(layout.rotation);
    CHECK(stride == size_t(layout.head_bytes) * g.kv_heads);
    CHECK(prefix + stride * capacity == device_bytes(d, g.kv_heads, capacity, bits));
    if (fast) {
        // Two sign/scale diagonals per transform, then 8 key and 16 value centroids.
        CHECK(prefix == (4*d + 8 + 16)*sizeof(double));
        CHECK(layout.key_bytes == 8 + d/2);
        CHECK(layout.head_bytes == 12 + d);
    }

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
    if (fast) {
        // Isolate zero norms and a uniform softmax within otherwise nonzero GQA rows.
        for (int j = 0; j < d; ++j) {
            k[nk+j] = -0.0f;
            v[3*nk-d+j] = 0.0f;
            q[3*nq+j] = 0.0f;
        }
    }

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
        const auto * reference = fyodor_test_packed_bytes(cpu.get());
        for (size_t i = 0; i < bytes; ++i) {
            if (packed[i] == reference[i]) { continue; }
            std::fprintf(stderr, "Position %zu, packed byte %zu: CPU %02x, CUDA %02x\n",
                         i/stride, i%stride, unsigned(reference[i]), unsigned(packed[i]));
            return false;
        }
        for (int i = 0; i < count*nq; ++i) {
            // Warp reductions may differ from the sequential FP64 reference
            // in their final rounding. Packed codes above must agree exactly.
            if (!std::isfinite(expected[i]) || !std::isfinite(actual[i]) ||
                std::fabs(actual[i] - expected[i]) > 1e-5f) {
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
    positions[0] = g.rows-1;
    CHECK(fyodor_tq_gpu_run(gpu.get(), q.data(), nullptr, nullptr, positions.data(),
                            actual.data(), g.query_heads, 1, g.window, scale, 0));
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
    if (fast) {
        // Append only at the next legal slot. A bad query or position must
        // not be the reason these invalid key and value writes fail.
        q[0] = 0.0f;
        auto invalid_write = [&]() {
            CHECK(nya_turboquant_store(cpu.get(), positions[0], k.data(), v.data()));
            CHECK(fyodor_tq_gpu_run(gpu.get(), q.data(), k.data(), v.data(), positions.data(),
                                    actual.data(), g.query_heads, 1, g.window, scale, 0));
            return true;
        };
        k[nk-1] = std::numeric_limits<float>::infinity();
        CHECK(invalid_write());
        k[nk-1] = 0.0f;
        v[nk-1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(invalid_write());
        v[nk-1] = v[nk-2] = (std::numeric_limits<float>::max)();
        CHECK(invalid_write());
    }
    return true;
}

// Exercise a local/global pair sharing one workspace. A larger call can
// grow the scratch allocation without invalidating an earlier layer's KV.
static bool shared_workspace() {
    auto make = [](int width) {
        auto * cpu = nya_turboquant_create_fast(width, 1, 1, 4, 17);
        const auto tables = nya_turboquant_fast_parameters(cpu);
        void * gpu = fyodor_tq_gpu_create_fast(width, 1, 2, 4, tables.rotation,
                tables.sketch, tables.key_book, tables.value_book);
        nya_turboquant_free(cpu);
        return std::unique_ptr<void, decltype(&fyodor_tq_gpu_free)>(gpu, fyodor_tq_gpu_free);
    };
    auto owner = make(256), other = make(512);
    CHECK(owner && other);
    fyodor_tq_gpu_share_workspace(other.get(), owner.get());
    std::vector<float> q(1024, 0.25f), k(1024, 0.5f), v(1024, 1.0f), out(1024);
    int32_t positions[] = {0, 1};
    CHECK(!fyodor_tq_gpu_run(owner.get(), q.data(), k.data(), v.data(), positions, out.data(),
                             1, 1, 0, 0.1f, 0));
    const auto first = fyodor_tq_gpu_workspace_bytes(owner.get());
    const std::vector<float> saved(out.begin(), out.begin() + 256);
    CHECK(first && !fyodor_tq_gpu_workspace_bytes(other.get()));
    CHECK(!fyodor_tq_gpu_run(other.get(), q.data(), k.data(), k.data(), positions, out.data(),
                             1, 2, 0, 0.1f, 0));
    const auto peak = fyodor_tq_gpu_workspace_bytes(owner.get());
    CHECK(peak > first && !fyodor_tq_gpu_workspace_bytes(other.get()));
    CHECK(!fyodor_tq_gpu_run(owner.get(), q.data(), nullptr, nullptr, positions+1, out.data(),
                             1, 1, 0, 0.1f, 1));
    CHECK(!std::memcmp(saved.data(), out.data(), 256*sizeof(float)));
    CHECK(fyodor_tq_gpu_workspace_bytes(owner.get()) == peak);
    CHECK(fyodor_tq_gpu_run(owner.get(), q.data(), nullptr, nullptr, positions+1, out.data(),
                            1, 1, 0, 0.1f, 0));
    return true;
}

// Capture one two-row verification graph. Replay it past a 64-token
// partition boundary and then at an earlier position after rejection.
static bool direct_replay(int d, int kv, int window, bool quick) {
    constexpr int heads = 16;
    const int n = quick ? 8 : 68;
    const int nq = heads * d, nk = kv * d;
    const float scale = 1.0f / std::sqrt(float(d));
    std::unique_ptr<nya_turboquant_cache, decltype(&nya_turboquant_free)> cpu(
        nya_turboquant_create_fast(d, kv, n, 4, 17), nya_turboquant_free);
    CHECK(cpu);
    const auto tables = nya_turboquant_fast_parameters(cpu.get());
    auto make = [&]() {
        return std::unique_ptr<void, decltype(&fyodor_tq_gpu_free)>(
            fyodor_tq_gpu_create_fast(d, kv, n, 4, tables.rotation, tables.sketch,
                                       tables.key_book, tables.value_book), fyodor_tq_gpu_free);
    };
    auto staged = make(), direct = make();
    CHECK(staged && direct);
    fyodor_tq_gpu_share_workspace(direct.get(), staged.get());
    CHECK(!fyodor_tq_gpu_enable_direct(direct.get()));
    CHECK(!fyodor_tq_gpu_workspace_bytes(direct.get()));
    CHECK(fyodor_tq_gpu_workspace_bytes(staged.get()) == sizeof(tq_direct));
    struct resources {
        float * data = nullptr;
        int32_t * pos = nullptr;
        cudaStream_t stream = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~resources() {
            if (exec) { cudaGraphExecDestroy(exec); }
            if (graph) { cudaGraphDestroy(graph); }
            if (stream) { cudaStreamDestroy(stream); }
            if (pos) { cudaFree(pos); }
            if (data) { cudaFree(data); }
        }
    } r;
    CHECK(cudaMalloc(&r.data, 2*n*(nq+nk)*sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&r.pos, n*sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking) == cudaSuccess);
    float * q = r.data, * k = q+n*nq, * v = k+n*nk, * out = v+n*nk;
    std::vector<float> in(n*(nq+2*nk)), ref(n*nq), got(n*nq);
    std::vector<int32_t> pos(n);
    uint32_t seed = 3*d;
    for (float & x : in) {
        seed = 1664525u*seed + 1013904223u;
        x = float(seed >> 8) / 8388608.0f - 1.0f;
    }
    CHECK(cudaMemcpyAsync(q, in.data(), in.size()*sizeof(float), cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    auto enqueue = [&](int rows, bool assistant) {
        return !fyodor_tq_gpu_run_device(direct.get(), q, assistant ? nullptr : k, assistant ? nullptr : v,
                                          r.pos, out, heads, rows, window, scale, assistant, r.stream);
    };
    auto run = [&](int start, int rows, bool assistant, bool replay) {
        for (int i = 0; i < rows; ++i) { pos[i] = start + i; }
        CHECK(cudaMemcpyAsync(r.pos, pos.data(), rows*sizeof(int32_t), cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
        if (replay) { CHECK(cudaGraphLaunch(r.exec, r.stream) == cudaSuccess); }
        else { CHECK(enqueue(rows, assistant)); }
        CHECK(cudaMemcpyAsync(got.data(), out, rows*nq*sizeof(float), cudaMemcpyDeviceToHost, r.stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(r.stream) == cudaSuccess);
        CHECK(!fyodor_tq_gpu_direct_error(staged.get()));
        CHECK(!fyodor_tq_gpu_run(staged.get(), in.data(), assistant ? nullptr : in.data()+n*nq,
                                 assistant ? nullptr : in.data()+n*(nq+nk), pos.data(), ref.data(),
                                 heads, rows, window, scale, assistant));
        for (int i = 0; i < rows*nq; ++i) {
            CHECK(std::isfinite(got[i]) && std::fabs(got[i]-ref[i]) <= 1e-5f);
        }
        return true;
    };
    CHECK(run(0, n-6, false, false));
    CHECK(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    CHECK(enqueue(2, false));
    CHECK(cudaStreamEndCapture(r.stream, &r.graph) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&r.exec, r.graph, nullptr, nullptr, 0) == cudaSuccess);
    CHECK(run(n-6, 2, false, true));
    CHECK(run(n-4, 2, false, true));
    CHECK(run(n-2, 2, false, true));
    CHECK(run(n, 1, true, false));
    CHECK(run(n-5, 2, false, true));
    CHECK(run(n-3, 1, true, false));
    // The previously written tail is stale. Neither an MTP query nor an
    // overwrite beyond capacity may read or write that rejected storage.
    pos[0] = kv == 8 ? n : n+1;
    pos[1] = pos[0] + 1;
    CHECK(cudaMemcpyAsync(r.pos, pos.data(), 2*sizeof(int32_t), cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    if (kv == 8) { CHECK(enqueue(1, true)); }
    else { CHECK(cudaGraphLaunch(r.exec, r.stream) == cudaSuccess); }
    CHECK(cudaStreamSynchronize(r.stream) == cudaSuccess);
    CHECK(fyodor_tq_gpu_direct_error(staged.get()) == 1);
    return true;
}

static bool invalid_fast_geometry() {
    // Supply non-null buffers so an invalid shape cannot pass via a null-table check.
    const double data[2*1024] = {};
    const struct { int width, bits; } cases[] = {
        {16, 4}, {33, 4}, {96, 4}, {1024, 4}, {64, 2}, {64, 3}, {64, 5},
    };
    for (const auto & g : cases) {
        CHECK(!nya_turboquant_fast_device_bytes(g.width, 1, 1, g.bits));
        CHECK(!nya_turboquant_create_fast(g.width, 1, 1, g.bits, 42));
        CHECK(!fyodor_tq_gpu_create_fast(g.width, 1, 1, g.bits, data, data, data, data));
    }
    CHECK(!nya_turboquant_fast_device_bytes(64, 1, SIZE_MAX, 4));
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
            if (!verify(g, bits, false)) { return 1; }
        }
    }
    if (!invalid_fast_geometry() || !shared_workspace()) { return 1; }
    if (!direct_replay(256, 8, 128, quick) || !direct_replay(512, 2, 0, quick)) { return 1; }
    const geometry structured[] = {
        {32, 6, 1, 2, 3},
        {64, 151, 2, 4, 128},
        {128, 73, 2, 4, 0},
        {256, 184, 8, 16, 128},  // Gemma 4 26B local GQA
        {512, 184, 2, 16, 0},    // Gemma 4 26B global GQA
    };
    for (auto g : structured) {
        if (quick) { g.rows = 6; }
        if (!verify(g, 4, true)) { return 1; }
    }
    std::puts("CUDA TurboQuant packed bytes and attention passed.");
    return 0;
}
#endif
