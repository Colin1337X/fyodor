#ifndef NYA_EMBEDDING_INTERNAL_H
#define NYA_EMBEDDING_INTERNAL_H

#include "llm_internal.h"

/* Encoder-only metadata. The precompiled SentencePiece normalizer is borrowed
   from the checked GGUF mapping and released with its owning context. */
typedef struct nya_encoder_metadata {
    const unsigned char *charsmap;
    size_t charsmap_size;
    uint32_t moe_interval, pooling, token_types;
    int causal, collapse_spaces;
} nya_encoder_metadata;

int nya_llm_load_encoder(const char *path, uint64_t size, nya_llm_context **out,
    nya_encoder_metadata *metadata, char *error, size_t cap);

#endif
