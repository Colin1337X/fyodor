#ifndef FYODOR_PARITY_AUX_H
#define FYODOR_PARITY_AUX_H

// The caller owns the target model and keeps it alive longer than this object.
// Both auxiliary contexts remain allocated for the whole measured interval.
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

class parity_aux {
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision{nullptr, mtmd_free};
    ggml_backend_dev_t devices[2] = {nullptr, nullptr};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> encoder{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> embedding{nullptr, llama_free};
    int image_dim = 0;
    int text_dim = 0;
    std::vector<float> reference_image;
    std::vector<float> reference_text;
    std::mutex probe_mutex;

    struct probe_result {
        double start, end, cosine;
        size_t tokens;
    };

    static double seconds() {
        return static_cast<double>(llama_time_us())*1e-6;
    }

    static void check(bool ok, const char * message) {
        if (!ok) throw std::runtime_error(message);
    }

    // Check the same fixed signals on each side of the benchmark. This tests
    // liveness and repeatability of the loaded models, not semantic quality.
    static double compare(std::vector<float> & reference, const float * data, size_t count) {
        check(data && count, "Empty auxiliary output");
        if (reference.empty()) reference.assign(data, data + count);
        check(reference.size() == count, "Auxiliary output shape changed");
        double xx = 0, xy = 0, yy = 0;
        for (size_t i = 0; i < count; ++i) {
            const double x = reference[i], y = data[i];
            xx += x*x;
            xy += x*y;
            yy += y*y;
        }
        check(xx > 0 && yy > 0 && std::isfinite(xx) && std::isfinite(yy),
              "Zero or non-finite auxiliary output");
        const double similarity = xy / std::sqrt(xx*yy);
        check(std::isfinite(similarity) && similarity >= 0.99999,
              "Auxiliary output changed on the same input");
        return similarity;
    }

    void run_probes(const char * phase) {
        // Gemma 4 pools 3x3 patches of 16x16 pixels. This 10x7 grid uses
        // the native minimum token count without changing preprocessing.
        constexpr unsigned width = 480, height = 336;
        std::vector<unsigned char> pixels(width * height * 3);
        for (unsigned y = 0; y < height; ++y) {
            for (unsigned x = 0; x < width; ++x) {
                auto * pixel = pixels.data() + 3 * (y * width + x);
                pixel[0] = static_cast<unsigned char>(255 * x / (width - 1));
                pixel[1] = static_cast<unsigned char>(255 * y / (height - 1));
                pixel[2] = ((x / 48 + y / 48) % 2) ? 224 : 32;
            }
        }
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
            mtmd_bitmap_init(width, height, pixels.data()), mtmd_bitmap_free);
        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
            mtmd_input_chunks_init(), mtmd_input_chunks_free);
        check(bitmap && chunks, "Unable to allocate projector input");
        const mtmd_input_part part{nullptr, bitmap.get()};
        const mtmd_input_part * parts[] = {&part};
        check(mtmd_tokenize_from_parts(vision.get(), chunks.get(), parts, 1, false) == 0,
              "Projector preprocessing failed");
        const mtmd_input_chunk * image = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                check(!image, "Expected a single projector input");
                image = chunk;
            }
        }
        check(image != nullptr, "Missing projector image");

        // Only the vision worker touches vision/reference_image. Only the
        // embedding worker touches embedding/encoder/reference_text. Time
        // native encoding only, excluding preprocessing and vector checks.
        std::promise<void> go;
        auto text_job = std::async(std::launch::async, [this, gate = go.get_future()] {
            gate.wait();
            return embed();
        });
        go.set_value();
        const double start = seconds();
        const auto status = mtmd_encode_chunk(vision.get(), image);
        const double end = seconds();
        const auto text = text_job.get();
        check(status == 0, "Projector encoding failed");
        const size_t tokens = mtmd_input_chunk_get_n_tokens(image);
        const double image_cos = compare(reference_image, mtmd_get_output_embd(vision.get()),
                                         tokens * image_dim);
        overlap_start = start > text.start ? start : text.start;
        overlap_end = end < text.end ? end : text.end;
        std::fprintf(stderr,
                     "FY_AUX_PROBE phase=%s image_tokens=%zu image_dim=%d embedding_tokens=%zu "
                     "embedding_dim=%d image_cos=%.9f embedding_cos=%.9f "
                     "overlap_start=%.9f overlap_end=%.9f overlap_ms=%.6f "
                     "image_ms=%.6f embedding_ms=%.6f\n",
                     phase, tokens, image_dim, text.tokens, text_dim, image_cos, text.cosine,
                     overlap_start, overlap_end, 1000 * (overlap_end - overlap_start),
                     1000 * (end - start), 1000 * (text.end - text.start));
        std::fflush(stderr);
        check(overlap_end > overlap_start, "Auxiliary encoders did not overlap");
    }

    probe_result embed() {
        constexpr char query[] = "search_query: how does a snow leopard move on steep slopes?";
        llama_token tokens[64];
        const int n = llama_tokenize(llama_model_get_vocab(encoder.get()), query, sizeof(query)-1,
                                     tokens, 64, true, false);
        check(n > 0 && n <= 64, "Nomic tokenizer failed");
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(embedding.get()), llama_batch_ext_free);
        check(batch != nullptr, "Unable to allocate Nomic batch");
        for (llama_pos pos = 0; pos < n; ++pos) {
            const int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[pos]);
            check(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                  llama_batch_ext_set_output_embd(batch.get(), idx, true), "Invalid Nomic batch");
        }
        // This is a non-causal, encoder-only graph. No target KV is involved.
        const double start = seconds();
        check(llama_process(embedding.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()) == 0,
              "Nomic encoding failed");
        llama_synchronize(embedding.get());
        const double end = seconds();
        return {start, end, compare(reference_text, llama_get_embeddings_seq(embedding.get(), 0), text_dim),
                static_cast<size_t>(n)};
    }

public:
    // Read after probe() returns or its calling future has been joined.
    double overlap_start = 0;
    double overlap_end = 0;

    parity_aux() = default;
    parity_aux(const parity_aux &) = delete;
    parity_aux & operator=(const parity_aux &) = delete;

    void load(const llama_model * target, const char * projector_path, const char * nomic_path,
              int threads = 1, bool projector_gpu = false, bool embedding_gpu = false) {
        check(target && projector_path && nomic_path && threads > 0 && !vision && !encoder,
              "Invalid auxiliary load request");
        std::fprintf(stderr, "FY_AUX_LOAD_BEGIN projector_gpu=%d embedding_gpu=%d threads=%d\n",
                     int(projector_gpu), int(embedding_gpu), threads);
        ggml_backend_dev_t gpu = nullptr;
        if (projector_gpu || embedding_gpu) {
            gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            check(gpu && std::strncmp(ggml_backend_dev_name(gpu), "CUDA", 4) == 0,
                  "Requested auxiliary CUDA device unavailable");
        }
        auto vp = mtmd_context_params_default();
        vp.n_threads = threads;
        vp.use_gpu = projector_gpu;
        vp.device = projector_gpu ? gpu : nullptr;
        vp.warmup = false; // explicit probe below encodes a real bitmap
        vp.print_timings = false;
        vision.reset(mtmd_init_from_file(projector_path, target, vp));
        image_dim = llama_model_n_embd_inp(target);
        check(vision && mtmd_support_vision(vision.get()) && image_dim == 5376,
              "Expected the Gemma 4 31B vision projector");

        auto mp = llama_model_default_params();
        devices[0] = embedding_gpu ? gpu : nullptr;
        mp.devices = devices;
        mp.n_gpu_layers = embedding_gpu ? -1 : 0;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        mp.use_extra_bufts = false;
        mp.no_host = true;
        encoder.reset(llama_model_load_from_file(nomic_path, mp));
        char arch[64] = {};
        check(encoder && llama_model_meta_val_str(encoder.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
              std::strcmp(arch, "nomic-bert-moe") == 0, "Expected a Nomic BERT MoE model");
        text_dim = llama_model_n_embd_out(encoder.get());
        check(text_dim == 768, "Unexpected Nomic embedding dimension");
        auto cp = llama_context_default_params();
        cp.n_threads = cp.n_threads_batch = threads;
        cp.n_ctx = cp.n_batch = cp.n_ubatch = 64;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 64;
        cp.n_seq_max = 1;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
        cp.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
        cp.offload_kqv = cp.op_offload = embedding_gpu;
        embedding.reset(llama_init_from_model(encoder.get(), cp));
        check(embedding && llama_pooling_type(embedding.get()) == LLAMA_POOLING_TYPE_MEAN &&
              !llama_get_causal_attn(embedding.get()), "Invalid Nomic encoding context");
        std::fprintf(stderr, "FY_AUX_LOAD_END embedding_weight_bytes=%llu\n",
                     static_cast<unsigned long long>(llama_model_size(encoder.get())));
    }

    void probe(const char * phase) {
        std::lock_guard<std::mutex> guard(probe_mutex);
        check(phase && vision && embedding, "Auxiliary models unavailable");
        overlap_start = overlap_end = 0;
        run_probes(phase);
    }
};

#endif
