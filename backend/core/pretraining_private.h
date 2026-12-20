#ifndef NYA_PRETRAINING_PRIVATE_H
#define NYA_PRETRAINING_PRIVATE_H

#include "pretraining.h"
#include "llm_internal.h"

/* Internal layout shared by the native decoder and its training runner.
   The public decoder API and ownership of the source mapping stay unchanged. */
typedef struct nya_decoder_weight {
    char name[128];
    size_t rows, columns;
    int vector;
    const nya_llm_tensor *frozen;
    nya_train_parameter *weight, *a, *b;
} nya_decoder_weight;

struct nya_train_decoder {
    nya_train_decoder_config config;
    nya_decoder_weight *weights;
    size_t weight_count, parameter_count, parameter_bytes, rank;
    float lora_scale;
    int packed, recompute, reference;
    nya_train_parameter **parameters;
    const nya_llm_context *source;
    uint64_t random;
    float *frequencies;
    size_t frequency_stride;
};

/* QLoRA uses the explicit run seed and checks whole-matrix placement before
   creating a device session. Public decoder imports keep their default seed. */
nya_train_decoder *nya_train_decoder_from_model_seeded(struct nya_model *model, size_t rank,
    float alpha, size_t memory_limit, uint64_t seed, char *error, size_t capacity);
int nya_train_decoder_qlora_preflight(const nya_train_decoder *model,
    size_t gpu_bytes, size_t cpu_bytes, char *error, size_t capacity);

/* Write a standalone GGUF adapter, leaving the original base mapped and
   unchanged. Requires a positive-rank decoder and detached host parameters. */
int nya_train_decoder_export_lora(nya_train_decoder *model, FILE *file, char *error, size_t capacity);

/* Shared-KV readers do not execute their retained K/V tensors. Freeze those
   unused tensors, and frequency factors, instead of allocating optimizer state
   for values outside the differentiable graph. Pointer identity also keeps
   tied input/output embeddings represented by exactly one parameter. */
static inline int decoder_gemma_used(const nya_llm_context *c, const nya_llm_tensor *t)
{
    if (t == c->token_embedding || t == c->output || t == c->output_norm ||
        t == c->ple_embedding || t == c->ple_projection || t == c->ple_norm) return 1;
    for (size_t i = 0; i < c->block_count; ++i) {
        const nya_llm_layer *w = &c->layers[i];
        if (t == w->attention_norm || t == w->query || t == w->query_norm ||
            t == w->attention_output || t == w->attention_post_norm || t == w->feed_forward_norm ||
            t == w->feed_forward_gate || t == w->feed_forward_up || t == w->feed_forward_down ||
            t == w->ffn_post_norm || t == w->ple_gate || t == w->ple_projection ||
            t == w->ple_norm || t == w->output_scale) return 1;
        if (w->kv_source == i && (t == w->key || t == w->value || t == w->key_norm)) return 1;
    }
    return 0;
}

#endif
