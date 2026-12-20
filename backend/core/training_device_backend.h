#ifndef NYA_TRAINING_DEVICE_BACKEND_H
#define NYA_TRAINING_DEVICE_BACKEND_H
#include "training_device.h"
#include "training_indices.h"
/* Private, single-threaded CLI batch. OPEN..READY constructs one scratch
   graph (only allocations and metadata uploads). FORWARD and BACKWARD
   enclose compute only, each followed by SUBMIT. CLOSE unwinds errors too.
   A nonzero replay key identifies the very same immutable training example
   and graph parameters for the lifetime of one session. */
typedef enum nya_train_batch_stage {
    NYA_BATCH_OPEN, NYA_BATCH_READY, NYA_BATCH_FORWARD, NYA_BATCH_BACKWARD,
    NYA_BATCH_SUBMIT, NYA_BATCH_CLOSE
} nya_train_batch_stage;
int nya_train_device_batch(nya_train_device *device, nya_train_batch_stage stage, size_t key);
typedef struct nya_train_device_interface {
    void *(*create)(size_t capacity, int flexible);
    void (*destroy)(void *context);
    const char *(*error)(const void *context);
    void (*stats)(const void *context, nya_train_device_stats *stats);
    nya_train_buffer (*allocate)(void *context, size_t bytes);
    int (*transfer)(void *context, nya_train_buffer buffer, size_t offset, void *host, size_t bytes, int upload);
    int (*zero)(void *context, nya_train_buffer buffer);
    int (*finish)(void *context);
    int (*matrix)(void *context, nya_train_buffer destination, nya_train_buffer a, nya_train_buffer b,
        unsigned type, size_t outputs, size_t inputs, size_t tokens, unsigned operation);
    nya_train_scope (*scratch_begin)(void *context);
    int (*scratch_end)(void *context, nya_train_scope scope);
    int (*check_finite)(void *context, nya_train_buffer status, nya_train_buffer data, size_t count, uint32_t tag);
    int (*unary)(void *context, nya_train_buffer dst, nya_train_buffer x, nya_train_buffer dy,
        size_t count, unsigned operation, double scalar, int backward);
    int (*binary)(void *context, nya_train_buffer out_a, nya_train_buffer out_b,
        nya_train_view a, nya_train_view b, nya_train_buffer dy, unsigned operation, int backward);
    int (*rms_norm)(void *context, nya_train_buffer out, nya_train_buffer dweight, nya_train_buffer inverse,
        nya_train_view x, nya_train_buffer weight, nya_train_buffer dy, float epsilon, int backward);
    nya_train_indices (*indices)(void *context, const nya_train_index_pack *pack);
    int (*embedding)(void *context, nya_train_buffer out, nya_train_buffer source,
        unsigned type, size_t columns, nya_train_indices indices, int backward);
    int (*rope)(void *context, nya_train_buffer destination, nya_train_view source,
        size_t heads, size_t dimension, nya_train_buffer frequencies, int split_half, int backward);
    int (*attention)(void *context, nya_train_buffer out_q, nya_train_buffer out_k, nya_train_buffer out_v,
        nya_train_buffer state, nya_train_buffer dy, nya_train_buffer workspace, nya_train_attention_desc descriptor, int backward);
    int (*loss)(void *context, nya_train_buffer out, nya_train_buffer state, nya_train_view logits,
        nya_train_buffer labels, nya_train_buffer mask, nya_train_buffer dy, unsigned operation, int backward, double terminal_cap);
    int (*dpo)(void *context, nya_train_buffer out_a, nya_train_buffer out_b, nya_train_buffer state,
        nya_train_buffer chosen, nya_train_buffer rejected, nya_train_buffer dy,
        double reference_chosen, double reference_rejected, float beta, int backward);
    nya_train_optimizer_plan (*adamw_plan)(void *context, const nya_train_adamw_tensor *tensors, size_t count);
    int (*adamw)(void *context, nya_train_optimizer_plan plan, nya_train_adamw_config config,
        nya_train_buffer step, nya_train_buffer status, nya_train_buffer norm, uint32_t tag);
    int (*slice)(void *context, nya_train_buffer destination, nya_train_buffer source,
        size_t rows, size_t columns, size_t first, size_t count, int backward);
    nya_train_mark (*mark)(void *context);
    int (*elapsed)(void *context, nya_train_mark begin, nya_train_mark end, double *seconds);
    int (*qlora)(void *context, size_t cache_bytes, size_t max_tokens);
    nya_train_buffer (*frozen)(void *context, const void *host, size_t bytes, int require_resident);
    int (*batch)(void *context, nya_train_batch_stage stage, size_t key);
} nya_train_device_interface;
#endif
