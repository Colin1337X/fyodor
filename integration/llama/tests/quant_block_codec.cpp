// Standalone CPU experiment. Build with g++ -std=c++17 -O3 -march=native
// -fopenmp quant_block_codec.cpp -o codec. Run ./codec --test or
// ./codec MODEL.gguf tensors.txt [MiB=128] [passes=5]. Each line of
// tensors.txt gives the decimal GGML type, absolute file offset and size.
// Input files are read only. Timings exclude file access and encoding.
//
// Requantized QAT blocks often use only a few of the possible byte values.
// Each page learns up to 255 palettes. Each palette is a union of at most
// 16 distinct codes from compatible blocks, enabling byte shuffles at decode.
// A record stores the original two scale bytes, a palette ID and 16 bytes of
// paired indices for 32 codes. ID 255 carries the original payload instead.
// Whole pages fall back to raw bytes if the palettes would cost too much.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif

using Byte = uint8_t;
using Bytes = std::vector<Byte>;
constexpr unsigned q5 = 6, q8 = 8;
constexpr size_t page_size = 128 * 1024;
constexpr Byte escape = 255;

static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Palette {
    Byte codes[16]{}, index[256];
    int used = 0;
    Palette() { std::memset(index, escape, sizeof(index)); }
    bool fits(const Byte *values, int count) const {
        int total = used;
        for (int i = 0; i < count; ++i)
            if (index[values[i]] == escape && ++total > 16) return false;
        return true;
    }
    void add(const Byte *values, int count) {
        for (int i = 0; i < count; ++i) {
            const Byte x = values[i];
            if (index[x] == escape) {
                index[x] = Byte(used);
                codes[used++] = x;
            }
        }
    }
};

struct Page {
    unsigned type;
    size_t offset;
    size_t exceptions = 0;
    Bytes src, encoded, out;
    // Charge two header bytes (format and palette count) and one 64-bit
    // page offset even for raw pages. Tensor shapes supply output sizes.
    size_t stored() const { return encoded.size() + 8; }
};

static void encode(Page &p) {
    const size_t stride = p.type == q5 ? 22 : 34;
    if ((p.type == q8 || p.type == q5) && p.src.size() % stride == 0) {
        std::vector<Palette> tables;
        Bytes records;
        records.reserve(p.src.size());
        for (size_t pos = 0; pos < p.src.size(); pos += stride) {
            const Byte *b = p.src.data() + pos;
            Byte codes[32], unique[32], seen[256]{};
            int count = 0;
            for (int i = 0; i < 32; ++i) {
                // Q5_0 splits the fifth bit into a separate four-byte mask.
                Byte x = p.type == q8 ? b[2 + i] :
                    ((b[6 + (i & 15)] >> (i < 16 ? 0 : 4)) & 15) |
                    (((b[2 + i / 8] >> (i & 7)) & 1) << 4);
                if (!seen[x]) { unique[count++] = x; seen[x] = 1; }
                codes[i] = x;
            }
            records.insert(records.end(), b, b + 2);
            size_t id = 0;
            if (count <= 16) {
                while (id < tables.size() && !tables[id].fits(unique, count)) ++id;
                if (id == tables.size() && id < escape) tables.emplace_back();
            }
            if (count > 16 || id == escape) {
                ++p.exceptions;
                records.push_back(escape);
                records.insert(records.end(), b + 2, b + stride);
                continue;
            }
            auto &table = tables[id];
            table.add(unique, count);
            records.push_back(Byte(id));
            for (int i = 0; i < 16; ++i)
                records.push_back(table.index[codes[i]] | (table.index[codes[i + 16]] << 4));
        }
        if (records.size() + tables.size() * 16 < p.src.size()) {
            p.encoded = {Byte(p.type), Byte(tables.size())};
            for (auto &table : tables)
                p.encoded.insert(p.encoded.end(), table.codes, table.codes + 16);
            p.encoded.insert(p.encoded.end(), records.begin(), records.end());
            return;
        }
    }
    p.encoded = {0, 0};
    p.encoded.insert(p.encoded.end(), p.src.begin(), p.src.end());
}

// This decoder only receives frames produced above in the same process.
template<bool five>
static void unpack(Page &p) {
    constexpr size_t stride = five ? 22 : 34;
    const Byte *tables = p.encoded.data() + 2;
    const Byte *in = tables + 16 * p.encoded[1];
    Byte *out = p.out.data();
    for (size_t pos = 0; pos < p.out.size(); pos += stride, out += stride) {
        std::memcpy(out, in, 2);
        const unsigned id = in[2];
        in += 3;
        if (id == escape) {
            std::memcpy(out + 2, in, stride - 2);
            in += stride - 2;
            continue;
        }
        const Byte *table = tables + 16 * id;
#if defined(__SSSE3__)
        const auto lut = _mm_loadu_si128(reinterpret_cast<const __m128i *>(table));
        const auto pair = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in));
        const auto mask = _mm_set1_epi8(15);
        const auto a = _mm_shuffle_epi8(lut, _mm_and_si128(pair, mask));
        const auto b = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(pair, 4), mask));
        if constexpr (five) {
            const uint32_t hi = uint32_t(_mm_movemask_epi8(_mm_slli_epi16(a, 3)))
                              | (uint32_t(_mm_movemask_epi8(_mm_slli_epi16(b, 3))) << 16);
            std::memcpy(out + 2, &hi, sizeof(hi));
            const auto lo = _mm_or_si128(_mm_and_si128(mask, a), _mm_slli_epi16(_mm_and_si128(mask, b), 4));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 6), lo);
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 2), a);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 18), b);
        }
#else
        if constexpr (five) std::memset(out + 2, 0, 4);
        for (int j = 0; j < 16; ++j) {
            const Byte a = table[in[j] & 15], b = table[in[j] >> 4];
            if constexpr (five) {
                out[2 + j / 8] |= (a >> 4) << (j & 7);
                out[4 + j / 8] |= (b >> 4) << (j & 7);
                out[6 + j] = Byte((a & 15) | (b << 4));
            } else {
                out[2 + j] = a;
                out[18 + j] = b;
            }
        }
#endif
        in += 16;
    }
    if (in != p.encoded.data() + p.encoded.size()) std::abort();
}

static void decode(Page &p) {
    switch (p.encoded[0]) {
        case q5: unpack<true>(p); break;
        case q8: unpack<false>(p); break;
        default: std::memcpy(p.out.data(), p.encoded.data() + 2, p.src.size());
    }
}

static void test() {
    for (unsigned type : {q5, q8}) {
        size_t stride = type == q5 ? 22 : 34;
        for (int mode = 0; mode < 3; ++mode) {
            Page p{type, 0, 0, {}, {}, {}};
            p.src.resize(stride * 512 + (mode == 2));
            for (size_t i = 0; i < p.src.size(); ++i) {
                size_t b = i / stride, j = i % stride;
                if (mode || !b) p.src[i] = Byte(j);
                else if (j < 2) p.src[i] = Byte(b + j);
                else p.src[i] = Byte(type == q8 ? 251 - (j & 7) : (j < 6 ? 0xaf : 0xa1));
            }
            // First block exercises the raw escape even on a packed page.
            if (type == q5 && !mode) {
                std::memset(p.src.data() + 2, 0, 2);
                std::memset(p.src.data() + 4, 255, 2);
                for (int j = 0; j < 16; ++j) p.src[j + 6] = Byte(j * 17);
            }
            p.out.resize(p.src.size());
            encode(p);
            if (!mode) check(p.encoded[0] == type && p.exceptions == 1, "missing escape");
            if (mode == 2) check(!p.encoded[0], "partial block fallback");
            decode(p);
            check(p.src == p.out, "test mismatch");
        }
    }
}

struct Span { unsigned type; uint64_t offset, length; };

// Draw one block-aligned page from the center of each equal-size file
// stratum. Short tensors can produce smaller pages. Skip metadata entirely.
static std::vector<Page> sample(const char *model, const char *index, int mib) {
    std::ifstream gguf(model, std::ios::binary | std::ios::ate), list(index);
    check(gguf && list, "cannot open inputs");
    const auto length = gguf.tellg();
    check(length > 0, "empty model");
    std::vector<Span> spans;
    uint64_t total = 0, last = 0;
    while (list >> std::ws && !list.eof()) {
        Span s;
        check(bool(list >> s.type >> s.offset >> s.length), "bad tensor row");
        check(s.length && s.offset >= last && s.offset < uint64_t(length)
              && s.length <= uint64_t(length) - s.offset, "invalid tensor span");
        spans.push_back(s);
        total += s.length;
        last = s.offset + s.length;
    }
    check(total >= page_size, "need at least one page");
    const size_t pages = std::min<uint64_t>(total / page_size, size_t(mib) * (1 << 20) / page_size);
    std::vector<Page> result;
    uint64_t base = 0;
    size_t j = 0;
    for (size_t i = 0; i < pages; ++i) {
        uint64_t point = (total / pages) * i + (total / pages) / 2;
        while (point >= base + spans[j].length) base += spans[j++].length;
        const Span &s = spans[j];
        const size_t stride = s.type == q5 ? 22 : s.type == q8 ? 34 : 1;
        size_t n = std::min<uint64_t>(page_size, s.length);
        if (n >= stride) n -= n % stride;
        uint64_t start = std::min<uint64_t>(std::max(point - base, uint64_t(n / 2)) - n / 2, s.length - n);
        start -= start % stride;
        Page p{s.type, s.offset + start, 0, Bytes(n), {}, Bytes(n)};
        gguf.seekg(p.offset);
        check(bool(gguf.read(reinterpret_cast<char *>(p.src.data()), n)), "short read");
        result.push_back(std::move(p));
    }
    return result;
}

static void measure(std::vector<Page *> &pages, const char *name, int passes) {
    if (pages.empty()) return;
    size_t n = 0, stored = 0, packed = 0, escaped = 0;
    for (auto p : pages) {
        n += p->src.size();
        stored += p->stored();
        if (p->encoded[0]) { ++packed; escaped += p->exceptions; }
    }
    std::printf("%s pages=%zu packed_pages=%zu escaped_blocks=%zu bytes=%zu stored=%zu ratio=%.3f%%\n",
        name, pages.size(), packed, escaped, n, stored, 100.0 * stored / n);
    for (int nt : {1,2,4}) {
#if !defined(_OPENMP)
        if (nt != 1) continue;
#endif
        for (int mode = 0; mode < 2; ++mode) {
            double start = 0;
            for (int r = -1; r < passes; ++r) {
                if (!r) start = now();
#if defined(_OPENMP)
                #pragma omp parallel for num_threads(nt) schedule(static)
#endif
                for (int i = 0; i < int(pages.size()); ++i) {
                    Page &p = *pages[i];
                    if (mode) decode(p);
                    else std::memcpy(p.out.data(), p.src.data(), p.src.size());
                }
            }
            const double sec = now() - start;
            for (auto p : pages) check(p->src == p->out, "timed round-trip mismatch");
            std::printf("%s threads=%d %s_GBps=%.3f\n", name, nt, mode ? "decode" : "copy",
                        double(n) * passes / sec / 1e9);
        }
    }
}

int main(int argc, char **argv) try {
    test();
    if (argc == 2 && std::string(argv[1]) == "--test") {
        std::puts("quant block codec tests passed");
        return 0;
    }
    check(argc >= 3 && argc <= 5, "usage: codec MODEL.gguf tensors.txt [MiB] [passes]");
    const int mib = argc > 3 ? std::stoi(argv[3]) : 128;
    const int passes = argc > 4 ? std::stoi(argv[4]) : 5;
    check(mib > 0 && mib <= 1024 && passes > 0 && passes <= 100, "invalid sample size or pass count");
#if defined(_OPENMP)
    omp_set_dynamic(0);
#endif
    auto data = sample(argv[1], argv[2], mib);
    std::vector<Page *> all, five, eight, other;
    const double start = now();
    for (auto &p : data) {
        encode(p);
        all.push_back(&p);
        (p.type == q5 ? five : p.type == q8 ? eight : other).push_back(&p);
    }
    std::printf("sample_MiB_limit=%d passes=%d encode_s=%.3f\n", mib, passes, now() - start);
    for (auto &p : data) {
        decode(p);
        check(p.src == p.out, "round-trip mismatch");
    }
    measure(all, "all", passes);
    measure(five, "Q5_0", passes);
    measure(eight, "Q8_0", passes);
    measure(other, "other", passes);
    std::puts("round_trip=ok");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "codec: %s\n", e.what());
    return 1;
}
