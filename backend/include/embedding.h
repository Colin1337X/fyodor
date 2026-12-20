#ifndef NYA_EMBEDDING_H
#define NYA_EMBEDDING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Independent native CPU encoder. Load/infer return 1 on success, 0 on
   failure. Inference may run concurrently on a shared model. The owner must
   wait for all callers to finish before freeing the model or its path. */
typedef struct nya_embedding nya_embedding;
int nya_embedding_load(const char *path, nya_embedding **out, char *error, size_t cap);
void nya_embedding_free(nya_embedding *model);
const char *nya_embedding_path(const nya_embedding *model);
uint32_t nya_embedding_dimension(const nya_embedding *model);
uint32_t nya_embedding_context_length(const nya_embedding *model);

/* UTF-8 input is used as provided, including any task prefix. The output is
   mean pooled and L2 normalized. token_count includes BOS/EOS and is optional.
   Overlength inputs fail without truncation or partial vector writes. */
int nya_embedding_infer(const nya_embedding *model, const char *text, float *vector,
    size_t elements, size_t *token_count, char *error, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
