// Standalone C++17 test using only the pinned public headers. From the repository root:
// c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$LLAMA/include" -I"$LLAMA/ggml/include" integration/llama/tests/mtp_greedy.cpp -o mtp-test
// ./mtp-test
// Set LLAMA to the llama.cpp source directory. No model, GPU or shared library is needed.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../mtp_greedy.h"
#include <algorithm>
#include <cassert>

constexpr int rows = FY_MTP_MAX_DRAFT + 1;
constexpr int vocab = 8;
struct llama_memory_i { int pos; };
struct llama_context {
    llama_memory_i *memory;
    bool assistant;
    int calls;
    float logits[rows][vocab], hidden[rows];
};
struct llama_batch_ext {
    int count, ids[rows], pos[rows];
    float state;
};

// Both contexts refer to the same cache. Only the target may advance it.
int64_t llama_time_us() { static int64_t t = 0; return ++t; }
uint32_t llama_n_ctx_seq(const llama_context *) { return 66304; }
uint32_t llama_n_ubatch(const llama_context *) { return 512; }
llama_memory_t llama_get_memory(const llama_context *ctx) { return ctx->memory; }
llama_pos llama_memory_seq_pos_max(llama_memory_t mem, llama_seq_id id) {
    assert(id == 0);
    return mem->pos;
}
bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id id, llama_pos start, llama_pos end) {
    assert(id == 0 && end == -1 && start <= mem->pos);
    mem->pos = start - 1;
    return true;
}
void llama_batch_ext_clear(llama_batch_ext *b) { b->count = 0; }
int32_t llama_batch_ext_add_token(llama_batch_ext *b, llama_seq_id seq, llama_token id) {
    assert(seq == 0 && b->count < rows);
    b->ids[b->count] = id;
    return b->count++;
}
bool llama_batch_ext_set_pos(llama_batch_ext *b, int32_t i, const llama_pos *pos) {
    b->pos[i] = *pos;
    return true;
}
bool llama_batch_ext_set_output_logits(llama_batch_ext *, int32_t, bool value) { return value; }
bool llama_batch_ext_set_embd_state(llama_batch_ext *b, int32_t i, llama_embd h) {
    assert(i == 0 && h.n_rows == 1 && h.n_embd == 1);
    b->state = h.data[0];
    return true;
}
float *llama_get_embeddings_nextn_ith(llama_context *ctx, int32_t i) {
    return &ctx->hidden[i < 0 ? 0 : i];
}
float *llama_get_logits_ith(llama_context *ctx, int32_t i) { return ctx->logits[i]; }

// Token IDs cycle modulo vocab. Force a disagreement at one selected draft
// index and encode each row's absolute position in the hidden state.
static int mismatch, seed, step;
int32_t llama_process(llama_context *ctx, llama_process_type proc, llama_batch_ext *b) {
    assert(proc == LLAMA_PROCESS_TYPE_DECODE);
    const int depth = ctx->memory->pos + 1;
    if (ctx->assistant) {
        assert(b->count == 1 && b->pos[0] == depth);
        assert(b->state == float(depth + step - 1));
        assert(b->ids[0] == (seed + step + (step == mismatch + 1)) % vocab);
        std::fill_n(ctx->logits[0], vocab, -9.f);
        ctx->logits[0][(seed + step + 1 + (step == mismatch)) % vocab] = 1.f;
        ctx->hidden[0] = float(depth + step++);
    } else {
        for (int i = 0; i < b->count; ++i) {
            assert(b->pos[i] == depth + i);
            assert(b->ids[i] == (seed + i + (i == mismatch + 1)) % vocab);
            std::fill_n(ctx->logits[i], vocab, -9.f);
            ctx->logits[i][(seed + i + 1) % vocab] = 2.f;
            ctx->hidden[i] = float(depth + i);
        }
        ctx->memory->pos += b->count;
    }
    ++ctx->calls;
    return 0;
}

static void check_cycle(fy_mtp &m, int width, int left) {
    uint32_t out[rows] = {};
    const int depth = m.next_depth;
    const int proposed = std::min(width, left - 1);
    const int accepted = std::min(mismatch, proposed);
    const auto old = m;
    step = 0;
    const int count = fy_mtp_step(&m, seed, depth, left, width, out);
    assert(count == accepted + 1 && count <= left);
    assert(m.next_depth == uint32_t(depth + count));
    assert(m.target->memory->pos == depth + count - 1);
    assert(*m.hidden == float(m.target->memory->pos));
    assert(m.cycles == old.cycles + 1 && m.proposed == old.proposed + proposed);
    assert(m.accepted == old.accepted + accepted);
    assert(m.rollbacks == old.rollbacks + (accepted < proposed));
    assert(m.ctx->calls == int(m.proposed) && m.target->calls == int(m.cycles));
    for (int i = 0; i < count; ++i) assert(int(out[i]) == (seed + i + 1) % vocab);
    seed = int(out[count - 1]);
}

static void check_pair(int width, int left) {
    llama_memory_i memory = {65535};
    llama_batch_ext draft = {}, verify = {};
    llama_context target = {}, assistant = {};
    target.memory = assistant.memory = &memory;
    assistant.assistant = true;
    target.hidden[0] = float(memory.pos);
    float hidden = 0;
    fy_mtp m = {};
    m.target = &target;
    m.ctx = &assistant;
    m.width = 1;
    m.vocab = vocab;
    m.hidden = &hidden;
    m.draft = &draft;
    m.verify = &verify;
    assert(fy_mtp_begin(&m) == 0 && m.next_depth == 65536);
    check_cycle(m, width, left);
    check_cycle(m, width, rows);  // re-use the correction or bonus token and its hidden state
}

int main() {
    int cases = 0;
    for (int n = 0; n < rows; ++n) {
        for (int left = 1; left <= rows + 1; ++left) {
            for (mismatch = 0; mismatch <= n; ++mismatch) {
                seed = cases++ % vocab;
                check_pair(n, left);
            }
        }
    }
    float tied[] = {-INFINITY, 2, 2, 1};
    uint32_t choice = 0;
    assert(!fy_mtp_argmax(tied, 4, &choice) && choice == 1);
    tied[1] = NAN;
    assert(fy_mtp_argmax(tied, 4, &choice) < 0);
    printf("%d two-step cases passed\n", cases);
}
