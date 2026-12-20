#ifndef NYA_TRAINING_GRAPH_DEVICE_H
#define NYA_TRAINING_GRAPH_DEVICE_H
#include "training_session.h"
#include "pretraining.h"
typedef struct nya_llm_tensor nya_llm_tensor;

/* Private accelerator graph entry point. Existing tensor operations record a
   graph; explicit forward/data/backward executes its nodes on the session's
   ordered stream. Inputs/metadata are copied during construction, before the
   forward/backward region. Data access explicitly downloads a host snapshot.
   Graph memory_limit charges graph metadata and device intermediates together;
   persistent session buffers and driver/context overhead are separate.
   One graph occupies the session scratch scope and retains its lifetime.
   Free the graph before optimizer/reset/checkpoint/detach. Numerical failures
   are sticky in the session status and gate the optimizer. No CPU replay. */
nya_train_graph *nya_train_graph_create_resident(size_t memory_limit,
    nya_train_session *session, int evaluation);
int nya_train_graph_forward_resident(nya_train_graph *graph);
/* Upload immutable frozen model tensors before constructing graphs. Fully
   trainable decoders need no extra model uploads. Repeated calls reuse copies.
   Keep the decoder and its source mapping alive until all graphs and the
   session have been released. Frozen tensor descriptors are borrowed keys. */
int nya_train_decoder_prepare_resident(nya_train_decoder *decoder,
    nya_train_session *session, char *error, size_t error_capacity);
typedef void (*nya_train_frozen_visitor)(void *,const nya_llm_tensor *);
int nya_train_decoder_prepare_qlora(nya_train_decoder *model, nya_train_session *session,
    size_t gpu_bytes, size_t cpu_bytes, size_t max_tokens, int recompute,
    nya_train_frozen_visitor visit, void *user, char *error, size_t capacity);
int nya_train_decoder_reference(nya_train_decoder *model, int enabled);
nya_train_tensor *nya_train_terminal_loss(nya_train_tensor *input,const nya_llm_tensor *weight,
    double cap,const uint32_t *labels,const unsigned char *mask,size_t count,int logprob);
nya_train_tensor *nya_train_decoder_sequence_loss(nya_train_decoder *model,nya_train_graph *graph,
    const uint32_t *tokens,const unsigned char *mask,size_t count,int logprob);
/* Bound intermediate lifetimes to a decoder block. The residual and any
   shared KV tensors escape the block and remain independent until backward. */
void nya_train_block_begin(nya_train_graph *g);
int nya_train_block_end(nya_train_graph *g, nya_train_tensor *residual,
                        nya_train_tensor *key, nya_train_tensor *value, int recompute);
#endif
