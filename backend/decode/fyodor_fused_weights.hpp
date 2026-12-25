/* Included by the Taffy companion. A compressed representation belongs to a
 * single model revision. Bindings and optional counters are request-local. */
#ifndef FYODOR_FUSED_WEIGHTS_HPP
#define FYODOR_FUSED_WEIGHTS_HPP

#if defined(__x86_64__) && (defined(__linux__) || defined(__MINGW64__)) && !defined(LLAMA_FYODOR_TQ_CUDA)
#include "ggml-cpu.h"
#define FY_FUSED_HOST_POPCNT
#include "fyodor_fused_binding.h"
#undef FY_FUSED_HOST_POPCNT
#include <climits>
#include <exception>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace {

#ifdef _WIN32
// MinGW's stat has no usable inode and may truncate large GGUF sizes.
// Resolve the same UTF-8 path as GGML and query a single open file.
struct fy_packed_file {
    BY_HANDLE_FILE_INFORMATION info{};
    FILE_BASIC_INFO times{};
};

static bool fy_packed_stat(const char * path, fy_packed_file & file) {
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
    if (!n) return false;
    std::wstring wide(size_t(n), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide.data(), n) != n) return false;
    const HANDLE h = CreateFileW(wide.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ,
                                 nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool valid = GetFileType(h) == FILE_TYPE_DISK && GetFileInformationByHandle(h, &file.info) &&
                       GetFileInformationByHandleEx(h, FileBasicInfo, &file.times, sizeof(file.times)) &&
                       !(file.info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
    CloseHandle(h);
    return valid;
}
#else
using fy_packed_file = struct stat;
static bool fy_packed_stat(const char * path, fy_packed_file & file) {
    return !stat(path, &file) && S_ISREG(file.st_mode);
}
#endif

struct fy_packed_target {
    fy_packed_file identity{};
    std::string path, mode;
    struct entry {
        std::string name;
        int rows, blocks;
        bool five;
        fy_fused_matrix packed{};
        ~entry() { fy_fused_free(&packed); }
    };
    std::vector<std::unique_ptr<entry>> weights;

    bool same_file(const fy_packed_file & s) const {
#ifdef _WIN32
        const auto & a = identity.info;
        const auto & b = s.info;
        return a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
               a.nFileIndexLow == b.nFileIndexLow && a.nFileIndexHigh == b.nFileIndexHigh &&
               a.nFileSizeLow == b.nFileSizeLow && a.nFileSizeHigh == b.nFileSizeHigh &&
               identity.times.LastWriteTime.QuadPart == s.times.LastWriteTime.QuadPart &&
               identity.times.ChangeTime.QuadPart == s.times.ChangeTime.QuadPart;
#else
        return identity.st_dev == s.st_dev && identity.st_ino == s.st_ino &&
               identity.st_size == s.st_size &&
               identity.st_mtim.tv_sec == s.st_mtim.tv_sec && identity.st_mtim.tv_nsec == s.st_mtim.tv_nsec &&
               identity.st_ctim.tv_sec == s.st_ctim.tv_sec && identity.st_ctim.tv_nsec == s.st_ctim.tv_nsec;
#endif
    }
};

static std::mutex fy_packed_mutex;
static std::shared_ptr<fy_packed_target> fy_packed_last;

static void fy_packed_clear() {
    std::lock_guard<std::mutex> guard(fy_packed_mutex);
    fy_packed_last.reset();
}

struct fy_packed_request {
    const char * mode = nullptr;
    fy_packed_file before{};
    std::shared_ptr<fy_packed_target> owner;
    std::vector<ggml_tensor *> tensors;
    std::vector<fy_fused_binding> bindings;
    bool trace = false;

    explicit fy_packed_request(const char * path, bool cpu) {
        const char * setting = std::getenv("FYODOR_FUSED_WEIGHTS");
        if (!cpu || !setting || (std::strcmp(setting, "auto") && std::strcmp(setting, "all") && std::strcmp(setting, "q5") &&
                                 std::strcmp(setting, "q8") && std::strcmp(setting, "dense"))) return;
#if defined(__GNUC__) || defined(__clang__)
        if (!__builtin_cpu_supports("popcnt")) return;
#endif
        if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma() || !ggml_cpu_has_f16c() ||
            !fy_packed_stat(path, before)) return;
        mode = setting;
        const char * value = std::getenv("FYODOR_FUSED_TRACE");
        trace = value && !std::strcmp(value, "1");
    }

    void attach(const llama_model & model, const fy_companion_request & request) {
        if (!mode) return;
        const int64_t start = ggml_time_us();
        // Match only regular host buffers from a single GGUF. Other layouts,
        // including CPU_REPACK, must continue using their native kernels.
        if (model.gguf_kv.count("split.count")) return;
        const size_t limit = size_t(8) << 30;
        size_t total = 0;
        for (const auto & item : model.tensors_by_name) {
            auto * w = item.second;
            if (!w || w->extra || !w->data || !w->buffer || w->view_src ||
                !ggml_backend_buffer_is_host(w->buffer) ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                !ggml_is_contiguous(w) || w->ne[3] != 1 || w->ne[0] <= 0 ||
                w->ne[0] > INT_MAX || w->ne[0] % 32 || w->ne[1] < 1 || w->ne[2] < 1 ||
                w->ne[1] > INT_MAX / w->ne[2] || std::strncmp(w->name, "blk.", 4)) continue;
            if (w->type != GGML_TYPE_Q5_0 && w->type != GGML_TYPE_Q8_0) continue;
            if ((!std::strcmp(mode, "q5") && w->type != GGML_TYPE_Q5_0) ||
                (!std::strcmp(mode, "q8") && w->type != GGML_TYPE_Q8_0) ||
                (!std::strcmp(mode, "dense") && w->ne[2] > 1)) continue;
            const size_t bytes = ggml_nbytes(w);
            if (bytes < 65536 || bytes > UINT32_MAX || bytes > limit - total) continue;
            tensors.push_back(w);
            total += bytes;
        }
        if (tensors.empty()) return;
        bindings.resize(tensors.size());
        std::unique_lock<std::mutex> guard(fy_packed_mutex);
        fy_packed_file now{};
        if (!fy_packed_stat(request.path, now)) return;
        auto next = std::make_shared<fy_packed_target>();
        next->identity = before;
        if (!next->same_file(now)) return;
        bool hit = fy_packed_last && fy_packed_last->path == request.path &&
                   fy_packed_last->mode == mode && fy_packed_last->same_file(now) &&
                   fy_packed_last->weights.size() == tensors.size();
        for (size_t i = 0; hit && i < tensors.size(); ++i) {
            auto * w = tensors[i];
            const auto & e = *fy_packed_last->weights[i];
            hit = e.name == w->name && e.blocks == w->ne[0]/32 &&
                  e.rows == w->ne[1]*w->ne[2] && e.five == (w->type == GGML_TYPE_Q5_0);
        }
        if (!hit) {
            fy_packed_last.reset();
            next->path = request.path;
            next->mode = mode;
            for (auto * w : tensors) {
                auto e = std::make_unique<fy_packed_target::entry>();
                e->name = w->name;
                e->blocks = int(w->ne[0]/32);
                e->rows = int(w->ne[1]*w->ne[2]);
                e->five = w->type == GGML_TYPE_Q5_0;
                next->weights.emplace_back(std::move(e));
            }
            std::atomic<size_t> index{0};
            std::atomic<bool> stop{false};
            const bool adaptive = !std::strcmp(mode, "auto");
            auto pack = [&](bool main) {
                for (;;) {
                    if (main && request.cancelled(request.user)) stop.store(true);
                    const size_t i = index.fetch_add(1);
                    if (i >= tensors.size() || stop.load()) break;
                    auto & e = *next->weights[i];
                    auto * data = static_cast<const uint8_t *>(tensors[i]->data);
                    if (adaptive && e.rows >= 512) {
                        // Avoid packing an entire expert bank if typical segments
                        // are dominated by raw escapes. Sample four 64-row groups.
                        const size_t stride = (e.five ? 22u : 34u)*size_t(e.blocks);
                        size_t sample = 0;
                        for (int j = 0; j < 4; ++j) {
                            const size_t row = ((2*j + 1)*size_t(e.rows/64)/8)*64;
                            fy_fused_matrix part{};
                            if (fy_fused_pack(&part, data + row*stride, 64, e.blocks, e.five)) {
                                sample += part.bytes;
                                fy_fused_free(&part);
                            } else {
                                sample += 64*stride;
                            }
                        }
                        if (sample > 20u*256u*size_t(e.blocks)) continue;
                    }
                    if (fy_fused_pack(&e.packed, data, e.rows, e.blocks, e.five) &&
                        adaptive && e.packed.bytes*10 > size_t(e.rows)*e.blocks*197) {
                        fy_fused_free(&e.packed);
                    }
                }
            };
            std::thread helpers[3];
            try {
                for (auto & t : helpers) t = std::thread(pack, false);
            } catch (const std::exception &) {
                // Thread creation and allocation of its state can both fail.
                // Finish with the workers already running and join them below.
            }
            pack(true);
            for (auto & t : helpers) if (t.joinable()) t.join();
            if (stop.load() || !fy_packed_stat(request.path, now) || !next->same_file(now)) return;
            fy_packed_last = next;
        }
        owner = fy_packed_last;
        guard.unlock();
        size_t raw = 0, stored = 0, count = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto * w = tensors[i];
            const auto & m = owner->weights[i]->packed;
            if (!m.data) continue;
            bindings[i] = {&m, trace, 0, 0, 0, 0};
            w->extra = &bindings[i];
            w->flags |= FY_FUSED_WEIGHT_FLAG;
            raw += ggml_nbytes(w);
            stored += m.bytes + sizeof(uint32_t) * (size_t(m.rows) + 1);
            ++count;
        }
        if (trace) std::fprintf(stderr,
            "fyodor-fused mode=%s hit=%d matrices=%zu raw=%zu stored=%zu setup_us=%lld\n",
            mode, int(hit), count, raw, stored, (long long)(ggml_time_us() - start));
    }

    ~fy_packed_request() {
        // Called after all GGML contexts have joined their workers, while
        // this request's model and tensors still exist.
        if (!owner) return;
        uint64_t single[2] = {}, paired[2] = {}, raw = 0, stored = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto * w = tensors[i];
            if (w->extra != &bindings[i]) continue;
            w->flags &= ~FY_FUSED_WEIGHT_FLAG;
            w->extra = nullptr;
            const unsigned k = w->type == GGML_TYPE_Q8_0;
            single[k] += bindings[i].singles;
            paired[k] += bindings[i].pairs;
            raw += bindings[i].original;
            stored += bindings[i].stored;
        }
        if (trace) std::fprintf(stderr,
            "fyodor-fused q5_single=%llu q5_pair=%llu q8_single=%llu q8_pair=%llu raw_reads=%llu packed_reads=%llu\n",
            (unsigned long long)single[0], (unsigned long long)paired[0],
            (unsigned long long)single[1], (unsigned long long)paired[1],
            (unsigned long long)raw, (unsigned long long)stored);
    }
};
}
#else
static inline void fy_packed_clear() {}
struct fy_packed_request {
    fy_packed_request(const char *, bool) {}
    void attach(const llama_model &, const fy_companion_request &) {}
};
#endif
#endif
