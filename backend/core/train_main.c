/* Small native training runner built on the same public eager C API as an
   embedding application. Keep dataset policy here, outside the model kernels.
   A corpus uses next-token windows; SFT/DPO use one tab-separated record per
   line. Files are bounded and validated before any optimizer update. */
#include "pretraining.h"
#include "model.h"
#include "file.h"
#include "train_clock.h"
#include "train_control.h"
#include "training_graph_device.h"
#include "training_device_backend.h"
#include "pretraining_private.h"
#include "placement.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "train_dataset.h"

static void usage(void)
{
    puts("fyodor-train --backends      Report the native training backend as JSON\n"
         "fyodor-train --capabilities  Report currently usable training devices as JSON\n"
         "fyodor-train --mode pretrain|cpt|sft|dpo --data FILE --output MODEL.gguf\n"
         "  --backend native        Optional, retained for compatibility\n"
         "  --base MODEL.gguf       Required for cpt/sft/dpo; dense LLaMA or Gemma 4\n"
         "  --rank N                LoRA rank (default 8); 0 trains all weights\n"
         "  --qlora                 Requires --compute cuda and a quantized --base\n"
         "                          Write a standalone GGUF adapter for the original base\n"
         "  --qlora-gpu-mib N       Frozen VRAM cap (default 75% of device budget, up to 7168)\n"
         "  --qlora-cpu-mib N       Host budget for remaining packed weights (default 12288)\n"
         "  --qlora-recompute on|off  Recompute Gemma blocks to save VRAM (default on for Gemma)\n"
         "  QLoRA defaults          rank 4, context 96, lr 3e-5, device 12288 MiB, graph 4096 MiB\n"
         "  --steps N --lr X        Updates and learning rate (default 100, 0.001)\n"
         "                         On resume, explicit --lr must match the checkpoint\n"
         "  --accumulate N          Sequences/pairs per update, 1..1024 (default 1)\n"
         "  --compute cpu|cuda      Training device (default cpu); CUDA never silently falls back\n"
         "  --device-memory-mib N   CUDA arena budget including persistent state (default 1024)\n"
         "  --threads N             CPU threads, 1..64; 0 selects host cores (default)\n"
         "  --context N             Corpus window; random model context (default 256)\n"
         "  --dimension N --ff N --layers N --heads N --kv-heads N --seed N\n"
         "                          Random-model dimensions and initialization seed\n"
         "  --memory-mib N          Budget for each of parameters and graph (default 256)\n"
         "  --checkpoint FILE --resume FILE   Save/load native weights and AdamW state\n"
         "  --metrics FILE          Write per-update timing/loss CSV to a new path\n"
         "  --eval-data FILE        Held-out data in the same format as training\n"
         "  --eval-every N          Evaluate before training, every N updates, and at end (default 10)\n"
         "  --eval-records N        Fixed first N validation windows/pairs; 0 means all (default)\n"
         "  --control-stdin 1       Pipe control: S or EOF saves and stops between updates\n"
         "  --beta X                DPO beta (default 0.1)\n"
         "Corpora are UTF-8 text. SFT lines: prompt<TAB>completion.\n"
         "DPO lines: prompt<TAB>chosen<TAB>rejected. Tabs/newlines delimit records.\n"
         "Outputs must be new paths. Resume with the SAME model/config/data/objective.\n"
         "CPU/CUDA training supports dense decoders only.");
}

typedef struct train_metrics {
    double loss, forward, backward, optimizer, elapsed, preparation, gradient_norm;
    size_t device_bytes, device_peak;
    size_t tokens, units, graph_bytes;
} train_metrics;

/* (step * accumulation) mod count, without overflowing even at UINT64_MAX.
   Both addends stay below count. The runner caps accumulation at 1024. */
static size_t batch_start(uint64_t step, size_t accumulation, size_t count)
{
    size_t index = 0, add = (size_t)(step % count);
    for (size_t i = 0; i < accumulation; ++i)
        index = add >= count-index ? add-(count-index) : index+add;
    return index;
}

static train_sequence batch_sequence(const train_dataset *data, size_t index)
{
    if (data->records != NULL) return data->records[index].chosen;
    size_t begin = index*data->context, count = data->corpus.count-begin;
    if (count-1 > data->context) count = data->context+1;
    train_sequence sequence = {data->corpus.tokens+begin,NULL,count,count-1};
    return sequence;
}

typedef struct train_evaluation {
    double loss, elapsed;
    size_t tokens, units, records, graph_bytes;
} train_evaluation;

/* Fixed-order held-out pass, with token weighting for CE and pair weighting for
   DPO. No zero_grad, backward, optimizer or random-number calls occur here.
   Return 1 on graceful stop; callers must discard incomplete evaluation. */
static int evaluate(nya_train_decoder *model, const train_dataset *data,
    const train_options *o, train_evaluation *m, char *error, size_t capacity)
{
    memset(m,0,sizeof(*m)); double start = tr_seconds();
    size_t count = data->count;
    if (o->eval_records && o->eval_records < count) count = o->eval_records;
    for (size_t i = 0; i < count; ++i) {
        if (o->control_stdin && train_control_stop()) return 1;
        train_sequence sequence = batch_sequence(data,i);
        size_t units = data->dpo ? 1 : sequence.supervised, tokens = sequence.count-1;
        if (data->dpo) {
            size_t rejected = data->records[i].rejected.count-1;
            if (rejected > SIZE_MAX-tokens) goto overflow;
            tokens += rejected;
        }
        if (!units || units > SIZE_MAX-m->units || tokens > SIZE_MAX-m->tokens) goto overflow;
        nya_train_graph *g = o->session ? nya_train_graph_create_resident(o->memory,o->session,1) :
            nya_train_graph_create_for_evaluation(o->memory,o->executor);
        nya_train_tensor *loss = sequence_loss(model,g,&sequence,data->dpo);
        if (data->dpo) {
            const train_record *record = &data->records[i];
            loss = nya_train_dpo(loss,sequence_loss(model,g,&record->rejected,1),
                record->reference_chosen,record->reference_rejected,o->beta);
        }
        if (!loss) { snprintf(error,capacity,"evaluation failed: %s",nya_train_error(g)); nya_train_graph_free(g); return -1; }
        const float *value=nya_train_data(loss);
        if(!value){snprintf(error,capacity,"evaluation failed: %s",nya_train_error(g));nya_train_graph_free(g);return -1;}
        double weighted = (double)value[0]*(double)units;
        size_t memory = nya_train_memory_used(g);
        nya_train_graph_free(g);
        if (!isfinite(weighted) || !isfinite(m->loss+weighted)) goto overflow;
        m->loss += weighted; m->units += units; m->tokens += tokens; ++m->records;
        if (memory > m->graph_bytes) m->graph_bytes = memory;
    }
    if (!m->units) { snprintf(error,capacity,"evaluation dataset has no supervised labels"); return -1; }
    m->loss /= (double)m->units; m->elapsed = tr_seconds()-start;
    return 0;
overflow:
    snprintf(error,capacity,"evaluation count or loss overflow"); return -1;
}

static int report_evaluation(uint64_t step, const train_evaluation *m, int control)
{
    int written = printf("eval_step=%" PRIu64 " validation_loss=%.9g eval_tokens=%zu eval_units=%zu eval_records=%zu eval_ms=%.6f eval_graph_bytes=%zu\n",
        step,m->loss,m->tokens,m->units,m->records,m->elapsed*1000,m->graph_bytes);
    int flushed = fflush(stdout);
    return control || (written >= 0 && flushed == 0) ? 0 : -1;
}

static int run_evaluation(nya_train_decoder *model, const train_dataset *data,
    const train_options *o, uint64_t step, train_evaluation *m, char *error, size_t capacity)
{
    int written = printf("evaluation_start step=%" PRIu64 "\n",step), flushed = fflush(stdout);
    if ((written < 0 || flushed != 0) && !o->control_stdin) goto output_failed;
    int status = evaluate(model,data,o,m,error,capacity);
    if (status || !report_evaluation(step,m,o->control_stdin != 0)) return status;
output_failed:
    snprintf(error,capacity,"evaluation progress output failed"); return -1;
}

/* One optimizer update retains only one sequence graph (one pair for DPO).
   CE is a mean over all supervised tokens, not a mean of sequence means;
   DPO is a mean over pairs. Clip/decay/moments/step run once after all backward
   passes. A failed microbatch never triggers a partial optimizer update. */
static int train_update(nya_train_decoder *model, const train_dataset *data,
    const train_options *o, nya_train_adamw *optimizer, train_metrics *m,
    char *error, size_t capacity)
{
    memset(m,0,sizeof(*m));
    double start = tr_seconds();
    size_t first = batch_start(optimizer->step,o->accumulate,data->count), index = first;
    for (size_t micro = 0; micro < o->accumulate; ++micro) {
        train_sequence sequence = batch_sequence(data,index);
        size_t units = data->dpo ? 1 : sequence.supervised, tokens = sequence.count-1;
        if (data->dpo) {
            size_t rejected = data->records[index].rejected.count-1;
            if (rejected > SIZE_MAX-tokens) goto overflow;
            tokens += rejected;
        }
        if (!units || units > SIZE_MAX-m->units || tokens > SIZE_MAX-m->tokens) goto overflow;
        m->units += units; m->tokens += tokens;
        index = index+1 == data->count ? 0 : index+1;
    }
    size_t parameter_count;
    nya_train_parameter *const *parameters = nya_train_decoder_parameters(model,&parameter_count);
    if(o->session) {
        if(nya_train_session_zero_grad(o->session)){snprintf(error,capacity,"%s",nya_train_session_error(o->session));return -1;}
    } else for (size_t i = 0; i < parameter_count; ++i) nya_train_zero_grad(parameters[i]);
    index = first;
    for (size_t micro = 0; micro < o->accumulate; ++micro) {
        train_sequence sequence = batch_sequence(data,index);
        double weight = (double)(data->dpo ? 1 : sequence.supervised)/(double)m->units;
        double preparation_start=tr_seconds();
        nya_train_device *device=o->session?nya_train_session_device(o->session):NULL;
        nya_train_device *batch=o->qlora?NULL:device;
        /* Records, references, decoder and loss settings stay fixed throughout
           this session. Weighted accumulation can change the scale per visit,
           so only single-example updates may reuse a recorded compute graph. */
        size_t key=o->accumulate==1 && o->steps>data->count ? index+1 : 0;
        if (nya_train_device_batch(batch,NYA_BATCH_OPEN,key)) {
            snprintf(error,capacity,"cannot open training batch: %s",nya_train_device_error(device));
            return -1;
        }
        nya_train_graph *g = o->session ? nya_train_graph_create_resident(o->memory,o->session,0) :
            nya_train_graph_create_with_executor(o->memory,o->executor);
        double forward_start = tr_seconds();
        nya_train_tensor *loss = sequence_loss(model,g,&sequence,data->dpo);
        if (data->dpo) {
            train_record *record = &data->records[index];
            loss = nya_train_dpo(loss,sequence_loss(model,g,&record->rejected,1),
                record->reference_chosen,record->reference_rejected,o->beta);
        }
        nya_train_tensor *unscaled=loss;
        if (!o->session && loss != NULL) m->loss += (double)nya_train_data(loss)[0]*weight;
        /* Avoid an extra operation/rounding in the existing default path. */
        if (o->accumulate != 1) loss = nya_train_scale(loss,(float)weight);
        nya_train_mark begin=0,forward_end=0,backward_end=0;
        int timed=nya_train_device_batch(batch,NYA_BATCH_READY,0);
        if(device && loss && !timed) {
            m->preparation+=tr_seconds()-preparation_start;
            begin=nya_train_device_mark(device);
            timed=!begin || nya_train_device_batch(batch,NYA_BATCH_FORWARD,0) ||
                nya_train_graph_forward_resident(g) || nya_train_device_batch(batch,NYA_BATCH_SUBMIT,0);
            if(!timed){forward_end=nya_train_device_mark(device);timed=!forward_end;}
        }
        double backward_start = tr_seconds();
        int failed=loss==NULL || timed || nya_train_device_batch(batch,NYA_BATCH_BACKWARD,0) ||
            nya_train_backward(loss) || nya_train_device_batch(batch,NYA_BATCH_SUBMIT,0);
        if (nya_train_device_batch(batch,NYA_BATCH_CLOSE,0) || failed) {
            if (device && *nya_train_device_error(device)) timed=1;
            snprintf(error,capacity,"microbatch %zu: %s",micro+1,timed?nya_train_device_error(device):nya_train_error(g));
            nya_train_graph_free(g);
            if(o->session)nya_train_session_zero_grad(o->session);
            else for (size_t i = 0; i < parameter_count; ++i) nya_train_zero_grad(parameters[i]);
            return -1;
        }
        if(device) {
            backward_end=nya_train_device_mark(device);
            const float *value=backward_end?nya_train_data(unscaled):NULL;
            double forward_seconds=0,backward_seconds=0;
            if(!value || nya_train_device_elapsed(device,begin,forward_end,&forward_seconds) ||
                nya_train_device_elapsed(device,forward_end,backward_end,&backward_seconds)) {
                snprintf(error,capacity,"resident microbatch failed: %s; %s",nya_train_error(g),nya_train_device_error(device));
                nya_train_graph_free(g);nya_train_session_zero_grad(o->session);return -1;
            }
            m->loss+=(double)*value*weight;m->forward+=forward_seconds;m->backward+=backward_seconds;
        } else {
            m->forward += backward_start-forward_start;
            m->backward += tr_seconds()-backward_start;
        }
        size_t bytes = nya_train_memory_used(g);
        if (bytes > m->graph_bytes) m->graph_bytes = bytes;
        nya_train_graph_free(g);
        index = index+1 == data->count ? 0 : index+1;
    }
    double optimizer_start = tr_seconds();
    if(o->session) {
        nya_train_device *device=nya_train_session_device(o->session);
        nya_train_mark begin=nya_train_device_mark(device),end=0;
        nya_train_adamw_config config={optimizer->learning_rate,optimizer->beta1,optimizer->beta2,
            optimizer->epsilon,optimizer->weight_decay,optimizer->max_grad_norm};
        nya_train_session_metrics metrics;
        if(!begin || nya_train_session_step(o->session,config) || !(end=nya_train_device_mark(device)) ||
            nya_train_session_observe(o->session,&metrics) || nya_train_device_elapsed(device,begin,end,&m->optimizer)) {
            snprintf(error,capacity,"resident update failed: %s; %s",nya_train_session_error(o->session),nya_train_device_error(device));return -1;
        }
        optimizer->step=metrics.step;m->gradient_norm=metrics.gradient_norm;
        nya_train_device_stats stats;nya_train_device_get_stats(device,&stats);
        m->device_bytes=stats.used_bytes;m->device_peak=stats.peak_bytes;
    } else {
        if (nya_train_adamw_step(optimizer,parameters,parameter_count,error,capacity) != 0) return -1;
        m->optimizer=tr_seconds()-optimizer_start;
    }
    m->elapsed = tr_seconds()-start;
    return 0;
overflow:
    snprintf(error,capacity,"accumulation group has no supervised targets or its token count overflows");
    return -1;
}

/* CLI checkpoints bind the low-level optimizer snapshot to this runner's data
   order and objective. Canonical bytes avoid struct padding/host endianness.
   FNV-1a detects accidental mismatches; it is not an authentication mechanism. */
static uint64_t run_hash_bytes(uint64_t hash, const void *data, size_t count)
{
    const unsigned char *bytes = (const unsigned char *)data;
    for (size_t i = 0; i < count; ++i) { hash ^= bytes[i]; hash *= UINT64_C(1099511628211); }
    return hash;
}

static uint64_t run_hash_u64(uint64_t hash, uint64_t value)
{
    unsigned char bytes[8];
    for (size_t i = 0; i < 8; ++i) bytes[i] = (unsigned char)(value >> (8*i));
    return run_hash_bytes(hash,bytes,sizeof(bytes));
}

static uint64_t run_identity_finish(const train_options *o,uint64_t hash);

/* For a fresh packed run, fingerprint the entire GGUF in file order while
   loading tensors. This avoids reading the base twice on memory-limited PCs.
   Resuming still verifies the complete file before reading optimizer state. */
typedef struct run_base_digest {
    const nya_llm_mapping *mapping;
    size_t position;
    uint64_t hash;
} run_base_digest;

static void run_digest_through(void *user,const nya_llm_tensor *weight)
{
    run_base_digest *digest=user;
    const nya_llm_mapping *mapping=digest->mapping;
    size_t limit=mapping->size;
    if (weight) {
        uintptr_t offset=(uintptr_t)weight->data-(uintptr_t)mapping->data;
        if (offset>limit || weight->data_size>limit-offset) return;
        limit=offset+weight->data_size;
    }
    if (limit<=digest->position) return;
    digest->hash=run_hash_bytes(digest->hash,mapping->data+digest->position,limit-digest->position);
    digest->position=limit;
}

static int run_identity(const train_options *o, nya_train_decoder *model,
    size_t context, const char *data, size_t bytes, uint64_t *identity)
{
    const nya_train_decoder_config *c = nya_train_decoder_configuration(model);
    uint64_t hash = run_hash_u64(UINT64_C(14695981039346656037),bytes);
    hash = run_hash_bytes(hash,data,bytes);
    hash = run_hash_bytes(hash,o->mode,strlen(o->mode)+1);
    uint64_t fields[] = {context,o->base == NULL ? 0 : o->rank,c->vocabulary_size,
        c->embedding_length,c->feed_forward_length,c->block_count,c->head_count,
        c->kv_head_count,c->context_length,o->base == NULL ? c->seed : 0};
    for (size_t i = 0; i < sizeof(fields)/sizeof(fields[0]); ++i) hash = run_hash_u64(hash,fields[i]);
    float settings[] = {c->norm_epsilon,c->rope_base,c->initializer_std,
        strcmp(o->mode,"dpo") == 0 ? o->beta : 0};
    for (size_t i = 0; i < sizeof(settings)/sizeof(settings[0]); ++i) {
        uint32_t bits; memcpy(&bits,&settings[i],sizeof(bits)); hash = run_hash_u64(hash,bits);
    }
    /* Frozen LoRA weights, tokenizer and architecture metadata are not in the
       optimizer payload. Hash the entire base container, including those parts. */
    if (o->qlora && !o->resume) { *identity=hash; return 0; }
    if (o->base != NULL) {
        FILE *file = nya_file_open_read(o->base);
        if (file == NULL) return -1;
        unsigned char buffer[65536]; size_t count;
        while ((count = fread(buffer,1,sizeof(buffer),file)) != 0) hash = run_hash_bytes(hash,buffer,count);
        int failed = ferror(file); if (fclose(file) != 0) failed = 1;
        if (failed) return -1;
    }
    *identity=run_identity_finish(o,hash);
    return 0;
}

static uint64_t run_identity_finish(const train_options *o,uint64_t hash)
{
    /* Keep existing single-sequence NYARUN v1 checkpoints compatible. Groups
       greater than one extend the identity with their objective/data order. */
    if (o->accumulate != 1) {
        hash = run_hash_bytes(hash,"accumulate",sizeof("accumulate"));
        hash = run_hash_u64(hash,o->accumulate);
    }
    if (o->qlora) {
        /* Do not resume a packed run as an ordinary, merged LoRA run. Cache
           budgets and recomputation are placement choices, not model state. */
        hash = run_hash_bytes(hash,"qlora",sizeof("qlora"));
        hash = run_hash_u64(hash,o->config.seed);
    }
    return hash;
}

static int run_checkpoint_header(FILE *file, int writing, uint64_t identity)
{
    unsigned char expected[16] = {'N','Y','A','R','U','N',1,0}, actual[16];
    for (size_t i = 0; i < 8; ++i) expected[8+i] = (unsigned char)(identity >> (8*i));
    if (writing) return fwrite(expected,1,sizeof(expected),file) == sizeof(expected) ? 0 : -1;
    return fread(actual,1,sizeof(actual),file) == sizeof(actual) && memcmp(actual,expected,sizeof(actual)) == 0 ? 0 : -1;
}

/* Bind the validated GGUF mapping without attaching an inference backend.
   The source and its tokenizer remain borrowed until the decoder is freed. */
static int qlora_base(train_options *o, nya_model *base, nya_llm_context **source,
    char *error, size_t capacity)
{
    /* Catch stale destinations before a long model load or training run.
       Final writers still require exclusive creation to guard against races. */
    const char *outputs[] = {o->output,o->checkpoint,o->metrics};
    for (size_t i = 0; i < sizeof(outputs)/sizeof(outputs[0]); ++i) {
        if (!outputs[i]) continue;
        for (size_t j = 0; j < i; ++j) if (outputs[j] && !strcmp(outputs[i],outputs[j])) {
            snprintf(error,capacity,"QLoRA outputs must use distinct paths"); return -1;
        }
        FILE *existing = nya_file_open_read(outputs[i]);
        if (existing) {
            fclose(existing);
            snprintf(error,capacity,"QLoRA outputs must use new paths"); return -1;
        }
    }
    const size_t mib = 1024U*1024U;
    char rate[32] = "null";
    if (!o->resume || o->rate_explicit) snprintf(rate,sizeof(rate),"%.9g",(double)o->rate);
    printf("qlora_config={\"rank\":%zu,\"context\":%u,\"learning_rate\":%s,"
           "\"memory_mib\":%zu,\"device_memory_mib\":%zu,\"gpu_mib\":%zu,\"cpu_mib\":%zu,"
           "\"recompute\":\"%s\"}\n",o->rank,o->config.context_length,rate,
           o->memory/mib,o->device_memory/mib,o->qlora_gpu_memory/mib,o->qlora_cpu_memory/mib,
           o->qlora_recompute < 0 ? "auto" : (o->qlora_recompute ? "on" : "off"));
    fflush(stdout);
    FILE *file = nya_file_open_read(o->base);
    int failed = !file || nya_file_regular_size(file,&base->file_size);
    if (file) fclose(file);
    if (failed) {
        snprintf(error,capacity,"cannot read QLoRA base GGUF"); return -1;
    }
    if (nya_llm_inspect(o->base,base->file_size,source,error,capacity)) return -1;
    const nya_llm_context *c = *source;
    int quantized = 0;
    for (size_t i = 0; i < c->tensor_count; ++i) {
        const nya_llm_tensor *t = &c->tensors[i];
        if (t->dimension_count == 2 && t->bound &&
            (t->type == NYA_LLM_TENSOR_Q4_0 || t->type == NYA_LLM_TENSOR_Q8_0 ||
             t->type == NYA_LLM_TENSOR_Q4_K || t->type == NYA_LLM_TENSOR_Q6_K)) {
            quantized = 1; break;
        }
    }
    if (!quantized) {
        snprintf(error,capacity,"--qlora requires a quantized GGUF base"); return -1;
    }
    if (o->qlora_recompute < 0) o->qlora_recompute = c->is_gemma;
    if (o->qlora_recompute && !c->is_gemma) {
        snprintf(error,capacity,"--qlora-recompute on requires a Gemma 4 model"); return -1;
    }
    base->generation_context = *source;
    base->generation_supported = !c->is_assistant;
    return 0;
}

/* Bound projection scratch by the longest input we actually submit. Chosen
   and rejected sequences are independent projections even in a DPO graph. */
static size_t dataset_max_tokens(const train_dataset *data, size_t limit)
{
    if (!data->count) return 0;
    if (!data->records) return batch_sequence(data,0).count-1;
    size_t count = limit && limit < data->count ? limit : data->count;
    size_t maximum = 0;
    for (size_t i = 0; i < count; ++i) {
        const train_record *r = &data->records[i];
        if (r->chosen.count > maximum) maximum = r->chosen.count;
        if (r->rejected.count > maximum) maximum = r->rejected.count;
    }
    return maximum-1;
}

/* Reference work uses the same CUDA kernels and precision as the policy,
   with all adapters bypassed, even if checkpoint weights were just loaded.
   Each sequence gets its own evaluation graph to bound transient memory. */
static int qlora_references(nya_train_decoder *model, const train_options *o,
    train_dataset *data, size_t limit, char *error, size_t capacity)
{
    size_t count = limit && limit < data->count ? limit : data->count;
    for (size_t i = 0; i < count; ++i) {
        train_record *record = &data->records[i];
        for (int rejected = 0; rejected <= 1; ++rejected) {
            if (o->control_stdin && train_control_stop()) return 1;
            const train_sequence *s = rejected ? &record->rejected : &record->chosen;
            nya_train_graph *g = nya_train_graph_create_resident(o->memory,o->session,1);
            nya_train_tensor *score = g ? sequence_loss(model,g,s,1) : NULL;
            const float *value = score ? nya_train_data(score) : NULL;
            if (!value || !isfinite(*value)) {
                snprintf(error,capacity,"DPO reference %zu (%s): %s",i+1,
                    rejected ? "rejected" : "chosen",g ? nya_train_error(g) : "cannot create evaluation graph");
                nya_train_graph_free(g); return -1;
            }
            if (rejected) record->reference_rejected = *value;
            else record->reference_chosen = *value;
            nya_train_graph_free(g);
        }
    }
    return 0;
}

static void qlora_report(const char *stage, const train_options *o,
    size_t elements, size_t tensors, size_t max_tokens)
{
    nya_train_device_stats stats = {0};
    nya_train_device_get_stats(nya_train_session_device(o->session),&stats);
    printf("qlora_%s={\"frozen_device_bytes\":%" PRIu64 ",\"frozen_host_bytes\":%" PRIu64
           ",\"frozen_streamed_bytes\":%" PRIu64 ",\"frozen_gemms\":%" PRIu64
           ",\"adapter_parameters\":%zu,\"adapter_tensors\":%zu,\"max_tokens\":%zu,"
           "\"recompute\":%s}\n",stage,stats.frozen_device_bytes,stats.frozen_host_bytes,
           stats.frozen_streamed_bytes,stats.frozen_gemms,elements,tensors,max_tokens,
           o->qlora_recompute ? "true" : "false");
    fflush(stdout);
}

static int train_main(int argc, char **argv)
{
    train_options o;
    const char *probe = argc == 2 ? argv[1] : NULL;
    if (argc == 4) {
        if (!strcmp(argv[1],"--backend") && !strcmp(argv[2],"native")) probe = argv[3];
        else if (!strcmp(argv[2],"--backend") && !strcmp(argv[3],"native")) probe = argv[1];
    }
    if(probe && !strcmp(probe,"--backends")) return puts("{\"native\":true}") == EOF;
    if(probe && !strcmp(probe,"--capabilities")) {
        /* Probe the actual BF16 kernels and BLAS workspace independently
           from CUDA availability. No model is loaded for this check. */
        nya_train_device *device=nya_train_device_create("cuda",16*1024*1024);
        int packed=device && !nya_train_device_qlora(device,65536,1);
        int result=printf("{\"cpu\":true,\"cuda\":%s,\"qlora\":%s}\n",
            device?"true":"false",packed?"true":"false")<0;
        nya_train_device_free(device);return result;
    }
    if (probe && !strcmp(probe,"--help")) { usage(); return 0; }
    if (options(argc,argv,&o) != 0) { usage(); return 2; }
    char error[256] = {0}; int result = 1;
    if (o.control_stdin && !train_control_init()) {
        fputs("training failed: --control-stdin requires a pipe on stdin\n",stderr);
        return 2;
    }
    FILE *metrics = NULL;
    uint64_t identity = 0;
    nya_model_registry registry; nya_model_registry_init(&registry); const nya_model *base = NULL;
    nya_model packed_model = {0}; nya_llm_context *source = NULL;
    size_t max_tokens = 0, adapter_elements = 0;
    nya_train_decoder *model = NULL; char *data = NULL, *eval_text = NULL; size_t bytes = 0;
    train_dataset dataset = {0}, validation = {0};
    int stopping = 0, evaluation_failed = 0;
    o.executor = nya_train_executor_create(o.threads);
    if (o.executor == NULL) { snprintf(error,sizeof(error),"cannot create requested CPU training workers"); goto cleanup; }
    if (o.qlora) {
        if (qlora_base(&o,&packed_model,&source,error,sizeof(error))) goto cleanup;
        base = &packed_model;
    } else if (o.base != NULL && nya_model_load(&registry,o.base,&base) != NYA_MODEL_OK) {
        snprintf(error,sizeof(error),"cannot load base model"); goto cleanup;
    }
    size_t context;
    model = train_decoder(&o,base,&context,error,sizeof(error));
    if (model == NULL) goto cleanup;
    data = read_data(o.data,&bytes);
    if (data == NULL) { snprintf(error,sizeof(error),"dataset must be a readable, nonempty text file without NUL bytes, at most 64 MiB"); goto cleanup; }
    if ((o.resume != NULL || o.checkpoint != NULL) && run_identity(&o,model,context,data,bytes,&identity) != 0) {
        snprintf(error,sizeof(error),"cannot fingerprint training inputs"); goto cleanup;
    }
    if (dataset_parse(model,data,bytes,context,&o,&dataset,!o.qlora,error,sizeof(error))) goto cleanup;
    if (o.eval_data != NULL) {
        size_t eval_bytes = 0;
        eval_text = read_data(o.eval_data,&eval_bytes);
        if (!eval_text) { snprintf(error,sizeof(error),"evaluation data must be readable, nonempty text without NUL bytes, at most 64 MiB"); goto cleanup; }
        if (dataset_parse(model,eval_text,eval_bytes,context,&o,&validation,!o.qlora,error,sizeof(error))) goto cleanup;
    }
    size_t parameter_count;
    nya_train_parameter *const *parameters = nya_train_decoder_parameters(model,&parameter_count);
    nya_train_adamw optimizer; nya_train_adamw_defaults(&optimizer); optimizer.learning_rate = o.rate;
    if (o.resume != NULL) {
        FILE *f = nya_file_open_read(o.resume);
        int loaded = f != NULL && run_checkpoint_header(f,0,identity) == 0 &&
            nya_train_checkpoint_read(f,&optimizer,parameters,parameter_count) == 0;
        if (f != NULL) fclose(f);
        if (!loaded) { snprintf(error,sizeof(error),"checkpoint is unreadable, corrupt, legacy, or mismatches model/data/objective/context; CLI resume requires a matching NYARUN v1 checkpoint"); goto cleanup; }
        if (o.rate_explicit && o.rate != optimizer.learning_rate) {
            snprintf(error,sizeof(error),"explicit --lr mismatches checkpoint learning rate %.9g; omit --lr for exact optimizer resume",(double)optimizer.learning_rate);
            goto cleanup;
        }
    }
    if(!strcmp(o.compute,"cuda")) {
        o.session=nya_train_session_create(o.qlora ? "cuda-qlora" : o.compute,o.device_memory,
                                           &optimizer,parameters,parameter_count,error,sizeof(error));
        if (!o.session) goto cleanup;
        if (o.qlora) {
            nya_train_device_stats stats;
            nya_train_device_get_stats(nya_train_session_device(o.session),&stats);
            if (stats.capacity_bytes < o.device_memory) {
                printf("qlora_device_clamped=1 requested_bytes=%zu device_capacity_bytes=%zu\n",
                       o.device_memory,stats.capacity_bytes);
                fflush(stdout);
            }
            o.device_memory = stats.capacity_bytes;
            max_tokens = dataset_max_tokens(&dataset,0);
            size_t eval_max = dataset_max_tokens(&validation,o.eval_records);
            if (eval_max > max_tokens) max_tokens = eval_max;
            int fingerprint=o.checkpoint && !o.resume;
            run_base_digest digest={&model->source->mapping,0,identity};
            if (nya_train_decoder_prepare_qlora(model,o.session,o.qlora_gpu_memory,o.qlora_cpu_memory,
                    max_tokens,o.qlora_recompute,fingerprint?run_digest_through:NULL,&digest,error,sizeof(error))) goto cleanup;
            if (fingerprint) {
                run_digest_through(&digest,NULL);
                identity=run_identity_finish(&o,digest.hash);
            }
            for (size_t i = 0; i < parameter_count; ++i) {
                nya_train_adamw_tensor tensor;
                if (nya_train_session_tensor(o.session,i,&tensor) || tensor.count > SIZE_MAX-adapter_elements) {
                    snprintf(error,sizeof(error),"invalid QLoRA parameter descriptors"); goto cleanup;
                }
                adapter_elements += tensor.count;
            }
            qlora_report("loaded",&o,adapter_elements,parameter_count,max_tokens);
            if (dataset.dpo) {
                if (nya_train_decoder_reference(model,1)) {
                    snprintf(error,sizeof(error),"cannot bypass adapters for DPO"); goto cleanup;
                }
                int status = qlora_references(model,&o,&dataset,0,error,sizeof(error));
                if (!status && validation.count)
                    status = qlora_references(model,&o,&validation,o.eval_records,error,sizeof(error));
                if (nya_train_decoder_reference(model,0)) {
                    snprintf(error,sizeof(error),"cannot restore DPO policy"); goto cleanup;
                }
                if (status < 0) goto cleanup;
                if (status > 0) stopping = 1;
            }
        } else if (nya_train_decoder_prepare_resident(model,o.session,error,sizeof(error))) goto cleanup;
    }
    if (o.metrics != NULL) {
        metrics = nya_file_create_exclusive(o.metrics);
        if (metrics == NULL) { snprintf(error,sizeof(error),"metrics output must be a new writable path"); goto cleanup; }
        fputs("step,loss,tokens,forward_ms,backward_ms,optimizer_ms,step_ms,tokens_per_second,graph_bytes,microbatches,loss_units,cpu_threads,validation_loss,eval_ms,eval_tokens,eval_units,compute,timing_source,preparation_ms,gradient_norm,device_used_bytes,device_peak_bytes,device_capacity_bytes,learning_rate\n",metrics);
    }
    if (o.eval_data != NULL && !stopping) {
        train_evaluation evaluation;
        int status = run_evaluation(model,&validation,&o,optimizer.step,&evaluation,error,sizeof(error));
        if (status < 0) goto cleanup;
        if (status > 0) stopping = 1;
    }
    for (size_t step = 0; step < o.steps && !stopping; ++step) {
        if (o.control_stdin && train_control_stop()) {
            stopping = 1; break;
        }
        train_metrics m;
        if (train_update(model,&dataset,&o,&optimizer,&m,error,sizeof(error)) != 0) goto cleanup;
        double throughput = m.elapsed > 0 ? (double)m.tokens/m.elapsed : 0;
        train_evaluation evaluation = {0}; int evaluated = 0;
        if (o.eval_data != NULL && (optimizer.step%o.eval_every == 0 || step+1 == o.steps)) {
            int status = run_evaluation(model,&validation,&o,optimizer.step,&evaluation,error,sizeof(error));
            if (status != 0) { stopping = 1; evaluation_failed = status < 0; }
            else evaluated = 1;
        }
        if (metrics != NULL) {
            int failed = fprintf(metrics,"%" PRIu64 ",%.9g,%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%zu,%zu,%zu,%zu",
                optimizer.step,m.loss,m.tokens,m.forward*1000,m.backward*1000,m.optimizer*1000,m.elapsed*1000,
                throughput,m.graph_bytes,o.accumulate,m.units,nya_train_executor_threads(o.executor)) < 0;
            if (evaluated) failed |= fprintf(metrics,",%.9g,%.6f,%zu,%zu",evaluation.loss,evaluation.elapsed*1000,evaluation.tokens,evaluation.units) < 0;
            else failed |= fputs(",,,,",metrics) == EOF;
            failed |= fprintf(metrics,",%s,%s",o.compute,o.session?"cuda_events":"cpu_wall")<0;
            if(o.session)failed |= fprintf(metrics,",%.6f,%.9g,%zu,%zu,%zu",m.preparation*1000,m.gradient_norm,m.device_bytes,m.device_peak,o.device_memory)<0;
            else failed |= fputs(",,,,,",metrics)==EOF;
            failed |= fprintf(metrics,",%.9g\n",(double)optimizer.learning_rate)<0;
            if (failed || fflush(metrics)) { snprintf(error,sizeof(error),"metrics write failed"); goto cleanup; }
        }
        if (o.session || step == 0 || (step+1)%10 == 0 || step+1 == o.steps) {
            int failed=printf("step=%" PRIu64 " loss=%.7f graph_bytes=%zu tokens_per_second=%.3f microbatches=%zu cpu_threads=%zu compute=%s",
                optimizer.step,m.loss,m.graph_bytes,throughput,o.accumulate,nya_train_executor_threads(o.executor),o.compute)<0;
            if(o.session)failed |= printf(" timing_source=cuda_events forward_ms=%.6f backward_ms=%.6f optimizer_ms=%.6f preparation_ms=%.6f gradient_norm=%.9g device_used_bytes=%zu device_peak_bytes=%zu device_capacity_bytes=%zu",
                m.forward*1000,m.backward*1000,m.optimizer*1000,m.preparation*1000,m.gradient_norm,m.device_bytes,m.device_peak,o.device_memory)<0;
            failed |= putchar('\n')==EOF;
            if ((failed || fflush(stdout) != 0) && !o.control_stdin) {
                snprintf(error,sizeof(error),"progress output failed"); goto cleanup;
            }
        }
    }
    /* Failed held-out forward work must not prevent saving the last completed
       update. This only clears evaluation diagnostics; snapshots still validate
       every persistent array and poisoned devices remain unrecoverable. */
    if(evaluation_failed && o.session)nya_train_session_discard_evaluation(o.session);
    if (o.qlora) qlora_report("final",&o,adapter_elements,parameter_count,max_tokens);
    if (stopping) { printf("stopping step=%" PRIu64 " saving_outputs=1\n",optimizer.step); fflush(stdout); }
    /* Exclusive creation prevents an accidental overwrite of the user's base
       model or checkpoint. Failed writes remove only the file created here.
       A process killed during I/O may leave a partial file; do not reuse it. */
    if (o.checkpoint != NULL) {
        FILE *f = nya_file_create_exclusive(o.checkpoint);
        if (f == NULL) { snprintf(error,sizeof(error),"checkpoint output must be a new writable path"); goto cleanup; }
        int written = run_checkpoint_header(f,1,identity);
        if (written == 0) written = o.session ? nya_train_session_checkpoint_write(o.session,f) : nya_train_checkpoint_write(f,&optimizer,parameters,parameter_count);
        if (fclose(f) != 0) written = -1;
        if (written != 0) { nya_file_remove(o.checkpoint); snprintf(error,sizeof(error),"checkpoint write failed"); goto cleanup; }
    }
    if(o.session && nya_train_session_detach(o.session,&optimizer)) {
        snprintf(error,sizeof(error),"cannot export resident state: %s",nya_train_session_error(o.session));goto cleanup;
    }
    FILE *output = nya_file_create_exclusive(o.output);
    if (output == NULL) { snprintf(error,sizeof(error),"GGUF output must be a new writable path"); goto cleanup; }
    int written = o.qlora ? nya_train_decoder_export_lora(model,output,error,sizeof(error)) :
                            nya_train_decoder_export(model,output,error,sizeof(error));
    if (fclose(output) != 0) { written = -1; snprintf(error,sizeof(error),"GGUF close failed"); }
    if (written != 0) { nya_file_remove(o.output); goto cleanup; }
    if (o.qlora) puts("artifact=gguf-lora-adapter requires_original_base=1");
    printf("exported=%s\n",o.output); result = evaluation_failed ? 1 : 0;
cleanup:
    if (metrics != NULL && fclose(metrics) != 0) {
        snprintf(error,sizeof(error),"metrics close failed"); result = 1;
    }
    if (result != 0) fprintf(stderr,"training failed: %s\n",error[0] == '\0' ? "allocation or dataset error" : error);
    dataset_free(&dataset); dataset_free(&validation); free(data); free(eval_text);
    nya_train_session_free(o.session);
    nya_train_decoder_free(model); nya_llm_free(source); nya_model_registry_shutdown(&registry);
    nya_train_executor_free(o.executor);
    return result;
}

#include "train_entry.h"
