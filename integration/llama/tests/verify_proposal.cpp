/* c++ -O3 -std=c++17 -Ibackend/decode integration/llama/tests/verify_proposal.cpp -o verify-proposal
 * ./verify-proposal
 */
#include "fyodor_proposal.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static unsigned cases;
static void check(const float * x, uint32_t n) {
    uint32_t proposal = UINT32_MAX;
    const bool valid = fyodor_proposal(x, n, proposal);
    ++cases;
    const bool ordered = x && n && std::none_of(x, x + n, [](float v) { return std::isnan(v); });
    const auto best = ordered ? std::max_element(x, x + n) : nullptr;
    if (valid != (ordered && std::isfinite(*best)) || (valid && proposal != uint32_t(best - x))) {
        std::fprintf(stderr, "Failed proposal case %u, vocabulary %u\n", cases, n);
        std::exit(1);
    }
}

int main() {
    std::mt19937 gen(7260);
    check(nullptr, 1);
    for (uint32_t n = 0; n <= 512; ++n) {
        // Offset the input and vary tails, ties, block maxima and NaN positions.
        std::vector<float> storage(n + 1);
        float * x = storage.data() + 1;
        check(x, n);
        if (!n) { continue; }
        for (uint32_t i = 0; i < n; ++i) { x[i] = float(i / 3); }
        check(x, n);
        for (int sample = 0; sample < 32; ++sample) {
            for (uint32_t i = 0; i < n; ++i) { x[i] = float(int(gen() % 32) - 16); }
            check(x, n);
            x[gen() % n] = NAN;
            check(x, n);
        }
    }
    std::vector<float> logits(262144, -INFINITY);
    check(logits.data(), logits.size());
    logits[3] = -0.0f;
    logits.back() = 0.0f;
    check(logits.data(), logits.size());
    logits.back() = INFINITY;
    check(logits.data(), logits.size());
    logits.back() = NAN;
    check(logits.data(), logits.size());
    std::printf("%u greedy proposal cases matched scalar selection\n", cases);
}
