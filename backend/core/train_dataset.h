#ifndef NYA_TRAIN_DATASET_H
#define NYA_TRAIN_DATASET_H

/* Both native and Python training go through these options, tokenizer, masks
   and record validation. Python scores its own DPO reference before resume. */
#include "pretraining.h"
#include "model.h"
#include "training_session.h"
#include "file.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct train_sequence {
    uint32_t *tokens;
    unsigned char *mask;
    size_t count, supervised;
} train_sequence;

typedef struct train_record {
    train_sequence chosen, rejected;
    double reference_chosen, reference_rejected;
} train_record;

typedef struct train_options {
    const char *mode, *data, *output, *base, *checkpoint, *resume, *metrics, *eval_data, *compute;
    size_t steps, rank, memory, accumulate, control_stdin, threads, eval_every, eval_records;
    nya_train_executor *executor;
    nya_train_session *session;
    size_t device_memory;
    float rate, beta;
    int rate_explicit;
    nya_train_decoder_config config;
} train_options;

static int integer(const char *text, size_t *value)
{
    if (*text == '\0') return -1;
    size_t v = 0;
    for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
        if (*p < '0' || *p > '9' || v > (SIZE_MAX-(size_t)(*p-'0'))/10) return -1;
        v = v*10+(size_t)(*p-'0');
    }
    *value = v; return 0;
}

static int real(const char *text, float *value)
{
    char *end; errno = 0; float v = strtof(text,&end);
    if (errno != 0 || end == text || *end != '\0' || !isfinite(v) || v <= 0) return -1;
    *value = v; return 0;
}

static int options(int argc, char **argv, train_options *o)
{
    memset(o,0,sizeof(*o)); nya_train_decoder_defaults(&o->config);
    o->compute = "cpu"; o->device_memory = 1024U*1024U*1024U;
    o->mode = "pretrain"; o->steps = 100; o->rank = 8; o->rate = 0.001f;
    o->beta = 0.1f; o->memory = 256U*1024U*1024U; o->accumulate = 1; o->eval_every = 10;
    int evaluation_options = 0;
    for (int i = 1; i < argc; i += 2) {
        const char *key = argv[i];
        if (i+1 >= argc) return -1;
        const char *value = argv[i+1]; size_t n;
        if (strcmp(key,"--mode") == 0) o->mode = value;
        else if (strcmp(key,"--compute") == 0) o->compute = value;
        else if (strcmp(key,"--data") == 0) o->data = value;
        else if (strcmp(key,"--output") == 0) o->output = value;
        else if (strcmp(key,"--base") == 0) o->base = value;
        else if (strcmp(key,"--checkpoint") == 0) o->checkpoint = value;
        else if (strcmp(key,"--resume") == 0) o->resume = value;
        else if (strcmp(key,"--metrics") == 0) o->metrics = value;
        else if (strcmp(key,"--eval-data") == 0) o->eval_data = value;
        else if (strcmp(key,"--lr") == 0) { if (real(value,&o->rate) != 0) return -1; o->rate_explicit = 1; }
        else if (strcmp(key,"--beta") == 0) { if (real(value,&o->beta) != 0) return -1; }
        else {
            if (integer(value,&n) != 0) return -1;
            if (strcmp(key,"--steps") == 0) o->steps = n;
            else if (strcmp(key,"--accumulate") == 0) o->accumulate = n;
            else if (strcmp(key,"--control-stdin") == 0) o->control_stdin = n;
            else if (strcmp(key,"--threads") == 0) o->threads = n;
            else if (strcmp(key,"--eval-every") == 0) { if (!n) return -1; o->eval_every = n; evaluation_options = 1; }
            else if (strcmp(key,"--eval-records") == 0) { o->eval_records = n; evaluation_options = 1; }
            else if (strcmp(key,"--rank") == 0) o->rank = n;
            else if (strcmp(key,"--seed") == 0) o->config.seed = n;
            else if (strcmp(key,"--device-memory-mib") == 0) {
                if (!n || n > SIZE_MAX/(1024U*1024U)) return -1;
                o->device_memory = n*1024U*1024U;
            }
            else if (strcmp(key,"--memory-mib") == 0) {
                if (n == 0 || n > SIZE_MAX/(1024U*1024U)) return -1;
                o->memory = n*1024U*1024U;
            } else {
                if (n == 0 || n > UINT32_MAX) return -1;
                if (strcmp(key,"--context") == 0) o->config.context_length = (uint32_t)n;
                else if (strcmp(key,"--dimension") == 0) o->config.embedding_length = (uint32_t)n;
                else if (strcmp(key,"--ff") == 0) o->config.feed_forward_length = (uint32_t)n;
                else if (strcmp(key,"--layers") == 0) o->config.block_count = (uint32_t)n;
                else if (strcmp(key,"--heads") == 0) o->config.head_count = (uint32_t)n;
                else if (strcmp(key,"--kv-heads") == 0) o->config.kv_head_count = (uint32_t)n;
                else return -1;
            }
        }
    }
    if (strcmp(o->compute,"cpu") && strcmp(o->compute,"cuda")) return -1;
    int pretrain = strcmp(o->mode,"pretrain") == 0;
    if (!pretrain && strcmp(o->mode,"cpt") != 0 && strcmp(o->mode,"sft") != 0 && strcmp(o->mode,"dpo") != 0) return -1;
    if (o->data == NULL || o->output == NULL || o->steps == 0 || o->rank > 256 ||
        o->accumulate == 0 || o->accumulate > 1024 || o->control_stdin > 1 || o->threads > 64 ||
        (evaluation_options && o->eval_data == NULL) ||
        (pretrain ? o->base != NULL : o->base == NULL)) return -1;
    o->config.parameter_memory_limit = o->memory; return 0;
}

static char *read_data(const char *path, size_t *size)
{
    /* The demo runner deliberately caps datasets; applications can stream their
       own batches through pretraining.h without this whole-file allocation. */
    FILE *f = nya_file_open_read(path); if (f == NULL) return NULL;
    if (fseek(f,0,SEEK_END) != 0) { fclose(f); return NULL; }
    long length = ftell(f);
    if (length <= 0 || length > 64L*1024L*1024L || fseek(f,0,SEEK_SET) != 0) { fclose(f); return NULL; }
    char *data = (char *)malloc((size_t)length+1);
    if (data == NULL) { fclose(f); return NULL; }
    int valid = fread(data,1,(size_t)length,f) == (size_t)length && !ferror(f);
    fclose(f);
    if (!valid || memchr(data,0,(size_t)length) != NULL) { free(data); return NULL; }
    data[length] = '\0'; *size = (size_t)length; return data;
}

static void sequence_free(train_sequence *s) { free(s->tokens); free(s->mask); }

static int encode_record(nya_train_decoder *model, const char *prompt, const char *completion,
    train_sequence *s, size_t context, char *error, size_t capacity)
{
    size_t a = strlen(prompt), b = strlen(completion), prefix_count = 0;
    if (b == 0 || a > SIZE_MAX-b-1) return -1;
    char *joined = (char *)malloc(a+b+1); uint32_t *prefix = NULL;
    if (joined == NULL) return -1;
    memcpy(joined,prompt,a); memcpy(joined+a,completion,b+1);
    int result = nya_train_decoder_tokenize(model,prompt,&prefix,&prefix_count,error,capacity);
    if (result == 0) result = nya_train_decoder_tokenize(model,joined,&s->tokens,&s->count,error,capacity);
    free(joined);
    if (result != 0 || s->count < 2 || s->count-1 > context) { free(prefix); return -1; }
    /* Tokenize the concatenation once. A subword crossing the text boundary is
       supervised; preceding prompt-only tokens are masked. This avoids adding
       a second BOS or changing whitespace by tokenizing completions separately. */
    size_t common = 0;
    while (common < prefix_count && common < s->count && prefix[common] == s->tokens[common]) ++common;
    free(prefix);
    if (common == s->count) return -1;
    s->mask = (unsigned char *)calloc(s->count-1,1); if (s->mask == NULL) return -1;
    for (size_t i = 0; i < s->count-1; ++i) {
        s->mask[i] = (unsigned char)(i+1 >= common);
        s->supervised += s->mask[i] != 0;
    }
    return 0;
}

static nya_train_tensor *sequence_loss(nya_train_decoder *model, nya_train_graph *graph,
    const train_sequence *s, int logprob)
{
    nya_train_tensor *logits = nya_train_decoder_forward(model,graph,s->tokens,s->count-1);
    return logprob ? nya_train_logprob(logits,s->tokens+1,s->mask,s->count-1) :
        nya_train_cross_entropy(logits,s->tokens+1,s->mask,s->count-1);
}

typedef struct train_dataset {
    train_record *records;
    train_sequence corpus;
    size_t context, count;
    int dpo;
} train_dataset;

static void dataset_free(train_dataset *dataset)
{
    if (dataset->records != NULL) for (size_t i = 0; i < dataset->count; ++i) {
        sequence_free(&dataset->records[i].chosen); sequence_free(&dataset->records[i].rejected);
    }
    free(dataset->records); sequence_free(&dataset->corpus); memset(dataset,0,sizeof(*dataset));
}

/* Parse both datasets identically. DPO reference scores are cached before a
   resumed policy is loaded; evaluation cannot redefine the reference policy. */
static int dataset_parse(nya_train_decoder *model, char *text, size_t bytes,
    size_t context, const train_options *o, train_dataset *dataset, int score_reference,
    char *error, size_t capacity)
{
    dataset->context = context; dataset->dpo = !strcmp(o->mode,"dpo");
    if (!dataset->dpo && strcmp(o->mode,"sft")) {
        if (nya_train_decoder_tokenize(model,text,&dataset->corpus.tokens,&dataset->corpus.count,error,capacity) ||
            dataset->corpus.count < 2) return -1;
        dataset->count = (dataset->corpus.count-2)/context+1; return 0;
    }
    size_t lines = 1;
    for (size_t i = 0; i < bytes; ++i) if (text[i] == '\n') ++lines;
    if (lines > 100000) { snprintf(error,capacity,"at most 100000 structured records are supported"); return -1; }
    dataset->records = calloc(lines,sizeof(*dataset->records)); if (!dataset->records) return -1;
    char *line = text;
    while (*line) {
        char *next = strchr(line,'\n'); if (next) *next++ = '\0';
        size_t length = strlen(line); if (length && line[length-1] == '\r') line[--length] = '\0';
        if (length) {
            /* Count partially initialized records too, so every failure frees
               any token or mask allocation already made for this record. */
            train_record *record = &dataset->records[dataset->count++];
            char *chosen = strchr(line,'\t'), *rejected = NULL;
            if (!chosen) goto bad_record;
            *chosen++ = '\0';
            if (dataset->dpo) { rejected = strchr(chosen,'\t'); if (!rejected) goto bad_record; *rejected++ = '\0'; }
            if (strchr(rejected ? rejected : chosen,'\t')) goto bad_record;
            if (encode_record(model,line,chosen,&record->chosen,context,error,capacity) ||
                (dataset->dpo && encode_record(model,line,rejected,&record->rejected,context,error,capacity))) goto bad_record;
            if (dataset->dpo && score_reference) {
                nya_train_graph *g = nya_train_graph_create_for_evaluation(o->memory,o->executor);
                nya_train_tensor *c = sequence_loss(model,g,&record->chosen,1);
                nya_train_tensor *r = sequence_loss(model,g,&record->rejected,1);
                if (!c || !r) { snprintf(error,capacity,"%s",nya_train_error(g)); nya_train_graph_free(g); return -1; }
                record->reference_chosen = nya_train_data(c)[0]; record->reference_rejected = nya_train_data(r)[0];
                nya_train_graph_free(g);
            }
        }
        if (!next) break;
        line = next;
    }
    if (dataset->count) return 0;
bad_record:
    snprintf(error,capacity,"invalid SFT/DPO record %zu: check tabs, nonempty completions, and context length",dataset->count ? dataset->count : 1);
    return -1;
}

static nya_train_decoder *train_decoder(const train_options *o, const nya_model *base,
    size_t *context, char *error, size_t capacity)
{
    nya_train_decoder *m = base == NULL ? nya_train_decoder_create(&o->config,error,capacity) :
        nya_train_decoder_from_model((nya_model *)base,o->rank,(float)(o->rank == 0 ? 1 : o->rank*2),o->memory,error,capacity);
    if (m != NULL) {
        *context = o->config.context_length;
        size_t limit = nya_train_decoder_configuration(m)->context_length;
        if (*context > limit) *context = limit;
    }
    return m;
}

#endif
