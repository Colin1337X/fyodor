/* Single-sequence greedy verification for the external Gemma 4 assistant.
 * Uses the public C API of the pinned upstream revision on both builds.
 * The target must reserve at least draft_n+1 output rows per sequence, use
 * FP16 KV and have a microbatch large enough for one whole verification.
 * Open before target prefill. Close before destroying the target context.
 */
#ifndef FY_MTP_GREEDY_H
#define FY_MTP_GREEDY_H

#include "llama.h"
#include "ggml-backend.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FY_MTP_MAX_DRAFT = 32 };

typedef struct fy_mtp {
    struct llama_model *model;
    struct llama_context *ctx, *target;
    struct llama_batch_ext *draft, *verify;
    struct llama_model_tensor_buft_override placements[2];
    float *hidden;
    size_t width, vram_delta_bytes;
    uint32_t vocab, next_depth;
    uint32_t proposed, accepted, cycles, rollbacks;
    double draft_seconds, verify_seconds;
} fy_mtp;

static inline void fy_mtp_close(fy_mtp *m) {
    if (!m) return;
    if (m->draft) llama_batch_ext_free(m->draft);
    if (m->verify) llama_batch_ext_free(m->verify);
    if (m->ctx) llama_free(m->ctx);
    if (m->model) llama_model_free(m->model);
    free(m->hidden);
    memset(m, 0, sizeof(*m));
}

static inline int fy_mtp_error(fy_mtp *m, const char *message) {
    fprintf(stderr, "FY_MTP error=%s\n", message);
    fy_mtp_close(m);
    return -1;
}

static inline int fy_mtp_arch(const struct llama_model *model, const char *expected) {
    char buf[64];
    return model && llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0 &&
           strcmp(buf, expected) == 0;
}

static inline int fy_mtp_open(fy_mtp *m, struct llama_context *target,
                              const char *path, int use_gpu, int threads) {
    if (!m || !target || !path || !*path || threads < 1) return -1;
    memset(m, 0, sizeof(*m));
    const struct llama_model *main_model = llama_get_model(target);
    if (!fy_mtp_arch(main_model, "gemma4") || !llama_get_memory(target) ||
        llama_n_seq_max(target) != 1 || llama_n_ctx(target) > INT32_MAX)
        return fy_mtp_error(m, "target_geometry");
    m->target = target;
    m->width = (size_t) llama_model_n_embd_out(main_model);
    m->vocab = (uint32_t) llama_vocab_n_tokens(llama_model_get_vocab(main_model));
    if (!m->width || m->width > 65536 || !m->vocab || m->vocab > INT32_MAX)
        return fy_mtp_error(m, "target_width");

    struct llama_model_params mp = llama_model_default_params();
    mp.load_mtp = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.no_host = true;
    mp.use_extra_bufts = false;
    mp.n_gpu_layers = use_gpu ? -1 : 0;
    ggml_backend_dev_t device = NULL;
    size_t before = 0, after = 0, total = 0;
    if (use_gpu) {
        device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!device || strncmp(ggml_backend_dev_name(device), "CUDA", 4))
            return fy_mtp_error(m, "cuda_unavailable");
        ggml_backend_dev_memory(device, &before, &total);
        /* The assistant's input is taken from the target embedding. Its
           own token table is the output head. Keep one GPU allocation. */
        m->placements[0].pattern = "^token_embd\\.weight$";
        m->placements[0].buft = ggml_backend_dev_buffer_type(device);
        mp.tensor_buft_overrides = m->placements;
    }
    m->model = llama_model_load_from_file(path, mp);
    if (!fy_mtp_arch(m->model, "gemma4-assistant") ||
        llama_model_n_layer_nextn(m->model) < 1 ||
        llama_model_n_ctx_train(m->model) < (int32_t) llama_n_ctx(target) ||
        llama_model_n_embd_out(m->model) != (int32_t) m->width ||
        llama_model_n_swa(m->model) != llama_model_n_swa(main_model) ||
        llama_vocab_n_tokens(llama_model_get_vocab(m->model)) != (int32_t) m->vocab)
        return fy_mtp_error(m, "incompatible_assistant");

    struct llama_context_params cp = llama_context_default_params();
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = target;
    cp.n_ctx = llama_n_ctx(target);
    cp.n_seq_max = cp.n_batch = cp.n_ubatch = 1;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_rs_seq = 0;
    cp.kv_unified = false;
    cp.swa_full = false;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = cp.op_offload = use_gpu != 0;
    m->ctx = llama_init_from_model(m->model, cp);
    if (!m->ctx || llama_get_ctx_other(m->ctx) != target || !llama_get_memory(m->ctx) ||
        llama_n_ctx_seq(m->ctx) != llama_n_ctx_seq(target))
        return fy_mtp_error(m, "shared_context");
    m->draft = llama_batch_ext_init(m->ctx);
    m->verify = llama_batch_ext_init(target);
    m->hidden = (float *) malloc(m->width * sizeof(float));
    if (!m->draft || !m->verify || !m->hidden)
        return fy_mtp_error(m, "batch_allocation");
    llama_set_embeddings_nextn(target, true, true);
    llama_set_embeddings_nextn(m->ctx, true, true);
    if (device) {
        ggml_backend_dev_memory(device, &after, &total);
        if (before > after) m->vram_delta_bytes = before - after;
    }
    fprintf(stderr, "FY_MTP arch=gemma4-assistant heads=%d width=%zu vocab=%u "
            "ctx_other=target shared_kv=1 ctx=%u ubatch=%u device=%s vram_delta=%zu\n",
            llama_model_n_layer_nextn(m->model), m->width, m->vocab, llama_n_ctx_seq(m->ctx),
            llama_n_ubatch(m->ctx), device ? ggml_backend_dev_name(device) : "CPU", m->vram_delta_bytes);
    return 0;
}

static inline int fy_mtp_has_depth(const fy_mtp *m, uint32_t depth) {
    const llama_pos pos = (llama_pos) depth - 1;
    return llama_memory_seq_pos_max(llama_get_memory(m->target), 0) == pos &&
           llama_memory_seq_pos_max(llama_get_memory(m->ctx), 0) == pos;
}

/* Only the target needs prefill. The assistant views its last sliding and
   global KV layers. A new trial starts from the last output of fresh prefill. */
static inline int fy_mtp_begin(fy_mtp *m) {
    if (!m || !m->ctx) return -1;
    const llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(m->target), 0);
    if (pos < 0 || !fy_mtp_has_depth(m, (uint32_t) pos + 1)) return -1;
    const float *h = llama_get_embeddings_nextn_ith(m->target, -1);
    if (!h) return -1;
    memcpy(m->hidden, h, m->width * sizeof(float));
    m->next_depth = (uint32_t) pos + 1;
    m->proposed = m->accepted = m->cycles = m->rollbacks = 0;
    m->draft_seconds = m->verify_seconds = 0;
    return 0;
}

/* Preserve lowest-ID tie breaking and permit negative infinity masks. */
static inline int fy_mtp_argmax(const float *logits, uint32_t vocab, uint32_t *out) {
    if (!logits || !vocab || !out) return -1;
    uint32_t best = 0;
    for (uint32_t i = 0; i < vocab; ++i) {
        if (isnan(logits[i]) || logits[i] == INFINITY) return -1;
        if (logits[i] > logits[best]) best = i;
    }
    if (!isfinite(logits[best])) return -1;
    *out = best;
    return 0;
}

static inline int fy_mtp_add(struct llama_batch_ext *batch, uint32_t token, llama_pos pos,
                             const float *state, size_t width) {
    const int32_t row = llama_batch_ext_add_token(batch, 0, (llama_token) token);
    if (row < 0 || !llama_batch_ext_set_pos(batch, row, &pos) ||
        !llama_batch_ext_set_output_logits(batch, row, true)) return -1;
    if (state) {
        const struct llama_embd input = { state, 1, width };
        if (!llama_batch_ext_set_embd_state(batch, row, input)) return -1;
    }
    return 0;
}

/* Seed has already been sampled from the target but is not yet in KV.
 * Out needs space for min(remaining, draft_n+1) tokens. Return the number
 * committed or a negative error. On error discard the trial. A zero-width
 * draft is a target-only control with the same resident assistant.
 */
static inline int fy_mtp_step(fy_mtp *m, uint32_t seed, uint32_t depth, uint32_t remaining,
                             uint32_t draft_n, uint32_t *out) {
    if (!m || !m->ctx || !out || !remaining || !depth || depth != m->next_depth ||
        seed >= m->vocab || draft_n > FY_MTP_MAX_DRAFT) return -1;
    const uint32_t capacity = llama_n_ctx_seq(m->target);
    const uint32_t n = draft_n < remaining ? draft_n : remaining - 1;
    if (depth >= capacity || n >= capacity - depth || n >= llama_n_ubatch(m->target)) return -1;

    uint32_t input[FY_MTP_MAX_DRAFT + 1];
    input[0] = seed;
    const int64_t start = llama_time_us();
    const float *state = m->hidden;
    for (uint32_t i = 0; i < n; ++i) {
        /* Gemma 4 extends the hidden state at a single fixed position.
           llama_batch_ext_set_embd_state copies the row into the batch. */
        llama_batch_ext_clear(m->draft);
        if (fy_mtp_add(m->draft, input[i], (llama_pos) depth, state, m->width)) return -2;
        if (llama_process(m->ctx, LLAMA_PROCESS_TYPE_DECODE, m->draft)) return -3;
        if (fy_mtp_argmax(llama_get_logits_ith(m->ctx, 0), m->vocab, &input[i + 1])) return -4;
        if (i + 1 < n) {
            state = llama_get_embeddings_nextn_ith(m->ctx, 0);
            if (!state) return -5;
        }
    }
    const int64_t drafted = llama_time_us();
    if (!fy_mtp_has_depth(m, depth)) return -6;

    llama_batch_ext_clear(m->verify);
    for (uint32_t i = 0; i <= n; ++i) {
        if (fy_mtp_add(m->verify, input[i], (llama_pos) (depth + i), NULL, 0)) return -7;
    }
    if (llama_process(m->target, LLAMA_PROCESS_TYPE_DECODE, m->verify)) return -8;
    uint32_t matches = 0;
    for (;;) {
        const float *logits = llama_get_logits_ith(m->target, (int32_t) matches);
        if (fy_mtp_argmax(logits, m->vocab, &out[matches])) return -9;
        if (matches == n || out[matches] != input[matches + 1]) break;
        ++matches;
    }
    /* Keep the seed and the matched draft prefix. The correction (or
       bonus after full acceptance) becomes the next, unconsumed seed. */
    const uint32_t committed = matches + 1;
    const float *h = llama_get_embeddings_nextn_ith(m->target, (int32_t) matches);
    if (!h) return -10;
    memcpy(m->hidden, h, m->width * sizeof(float));
    if (matches != n) {
        if (!llama_memory_seq_rm(llama_get_memory(m->target), 0, (llama_pos) (depth + committed), -1))
            return -11;
        ++m->rollbacks;
    }
    if (!fy_mtp_has_depth(m, depth + committed)) return -12;
    m->next_depth += committed;
    ++m->cycles;
    m->proposed += n;
    m->accepted += matches;
    m->draft_seconds += (drafted - start) * 1e-6;
    m->verify_seconds += (llama_time_us() - drafted) * 1e-6;
    return (int) committed;
}

#endif
