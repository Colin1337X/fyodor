/* Private interchange with training/runner.py. Native code owns GGUF parsing,
   initialization, tokenization, and the final LoRA merge. No framework needs
   to approximate the tokenizer, dequantizer, or the GGUF metadata writer.

   prepare DIR + native options writes a JSON descriptor and little-endian
   float32 buffers. Offsets are bytes within params.bin or frozen.bin. Python
   replaces only params.bin, in the same order as the native optimizer.
   export DIR + the same options reads exactly that buffer into a fresh native
   decoder. In prepare-qlora the frozen buffer is the original GGUF, so the
   descriptor carries absolute byte offsets, packed sizes and GGML types.
   export-qlora writes a separate adapter. The caller owns the private
   temporary directory and its cleanup. */
#include "train_dataset.h"
#include "pretraining_private.h"
#include "training_parameter.h"
#include "placement.h"

#include <inttypes.h>

static FILE *bridge_file(const char *dir, const char *name, int create)
{
    size_t n = strlen(dir), m = strlen(name);
    if (!n || n > SIZE_MAX-m-2) return NULL;
    char *path = malloc(n+m+2);
    if (!path) return NULL;
    snprintf(path,n+m+2,"%s/%s",dir,name);
    FILE *f = create ? nya_file_create_exclusive(path) : nya_file_open_read(path);
    free(path);
    return f;
}

/* Each record holds its length, the number of preceding masked labels, and
   the complete token sequence. Corpus mode emits one record for windowing.
   DPO emits chosen and rejected consecutively, with independent boundaries. */
static int write_sequence(FILE *f, const train_sequence *s)
{
    size_t masked = s->mask ? s->count-1-s->supervised : 0;
    if (s->count > UINT32_MAX || masked > UINT32_MAX) return -1;
    uint32_t h[] = {(uint32_t)s->count,(uint32_t)masked};
    return fwrite(h,sizeof(*h),2,f) == 2 &&
           fwrite(s->tokens,sizeof(*s->tokens),s->count,f) == s->count ? 0 : -1;
}

static int prepare_dataset(const char *dir, const char *name, const char *input,
    nya_train_decoder *m, const train_options *o, size_t context, char *error, size_t capacity)
{
    size_t bytes;
    char *text = read_data(input,&bytes);
    if (!text) {
        snprintf(error,capacity,"dataset must be a readable, nonempty text file without NUL bytes, at most 64 MiB");
        return -1;
    }
    train_dataset data = {0};
    int failed = dataset_parse(m,text,bytes,context,o,&data,0,error,capacity);
    free(text);
    if (!failed) {
        FILE *f = bridge_file(dir,name,1);
        if (!f) failed = 1;
        else {
            if (!data.records) failed = write_sequence(f,&data.corpus);
            else for (size_t i = 0; i < data.count && !failed; ++i) {
                failed = write_sequence(f,&data.records[i].chosen) ||
                         (data.dpo && write_sequence(f,&data.records[i].rejected));
            }
            if (fclose(f)) failed = 1;
        }
        if (failed) snprintf(error,capacity,"cannot write tokenized %s",name);
    }
    dataset_free(&data);
    return failed;
}

/* Only native graph bindings appear here. The GGUF reader matches each to
   a fixed ASCII identifier, so no raw user-supplied metadata enters JSON. */
static const char *tensor_name(const nya_llm_tensor *t)
{
    return t ? t->name : NULL;
}

static void binding(FILE *f, const char *key, const char *name)
{
    if (name) fprintf(f,",\"%s\":\"%s\"",key,name);
    else fprintf(f,",\"%s\":null",key);
}

static void write_geometry(FILE *f, const nya_train_decoder *m, size_t context)
{
    const nya_train_decoder_config *c = &m->config;
    const nya_llm_context *g = m->source && m->source->is_gemma ? m->source : NULL;
    /* GGUF array-valued geometry has no scalar in the decoder config.
       Use the maximum for planning. Each block retains its actual geometry. */
    uint32_t ff = c->feed_forward_length, heads = c->head_count, kv_heads = c->kv_head_count;
    if (g) for (size_t i = 0; i < c->block_count; ++i) {
        const nya_llm_layer *layer = &g->layers[i];
        if (layer->hidden_length > ff) ff = layer->hidden_length;
        if (layer->head_count > heads) heads = layer->head_count;
        if (layer->kv_head_count > kv_heads) kv_heads = layer->kv_head_count;
    }
    fprintf(f,"{\"version\":1,\"arch\":\"%s\",\"vocab\":%u,\"dimension\":%u,\"ff\":%u,"
        "\"layers\":%u,\"heads\":%u,\"kv_heads\":%u,\"context\":%zu,\"model_context\":%u,"
        "\"epsilon\":%.9g,\"rope_base\":%.9g,\"rank\":%zu,\"lora_scale\":%.9g,"
        "\"ple\":%u,\"softcap\":%.9g",g ? "gemma4" : "llama",c->vocabulary_size,
        c->embedding_length,ff,c->block_count,heads,
        kv_heads,context,c->context_length,c->norm_epsilon,c->rope_base,m->rank,m->lora_scale,
        g ? g->per_layer_embedding_length : 0,g ? g->final_logit_softcap : 0);
    binding(f,"token_embedding",g ? tensor_name(g->token_embedding) : m->weights[0].name);
    binding(f,"output_norm",g ? tensor_name(g->output_norm) : m->weights[1].name);
    binding(f,"output",g ? tensor_name(g->output) : m->weights[2].name);
    binding(f,"ple_embedding",g ? tensor_name(g->ple_embedding) : NULL);
    binding(f,"ple_projection",g ? tensor_name(g->ple_projection) : NULL);
    binding(f,"ple_norm",g ? tensor_name(g->ple_norm) : NULL);
    fputs(",\"blocks\":[",f);
    for (size_t i = 0; i < c->block_count; ++i) {
        const nya_llm_layer *layer = g ? &g->layers[i] : NULL;
        const nya_decoder_weight *llama = g ? NULL : &m->weights[3+i*9];
        const float *freq = m->frequencies + i*m->frequency_stride;
        uint32_t hd = g ? layer->head_dimension : c->embedding_length/c->head_count;
        size_t source = g ? layer->kv_source : i;
        fprintf(f,"%s{\"head_dimension\":%u,\"heads\":%u,\"kv_heads\":%u,"
            "\"sliding_window\":%u,\"kv_source\":%zu,\"frequencies\":[",i ? "," : "",hd,
            g ? layer->head_count : c->head_count,g ? layer->kv_head_count : c->kv_head_count,
            g ? layer->sliding_window : 0,source);
        for (size_t j = 0; j < hd/2; ++j) fprintf(f,"%s%.9g",j ? "," : "",freq[j]);
        fputc(']',f);
        binding(f,"attention_norm",g ? tensor_name(layer->attention_norm) : llama[0].name);
        binding(f,"query",g ? tensor_name(layer->query) : llama[1].name);
        binding(f,"key",g ? tensor_name(source == i ? layer->key : NULL) : llama[2].name);
        binding(f,"value",g ? tensor_name(source == i ? layer->value : NULL) : llama[3].name);
        binding(f,"attention_output",g ? tensor_name(layer->attention_output) : llama[4].name);
        binding(f,"feed_forward_norm",g ? tensor_name(layer->feed_forward_norm) : llama[5].name);
        binding(f,"feed_forward_gate",g ? tensor_name(layer->feed_forward_gate) : llama[6].name);
        binding(f,"feed_forward_down",g ? tensor_name(layer->feed_forward_down) : llama[7].name);
        binding(f,"feed_forward_up",g ? tensor_name(layer->feed_forward_up) : llama[8].name);
        binding(f,"query_norm",g ? tensor_name(layer->query_norm) : NULL);
        binding(f,"key_norm",g && source == i ? tensor_name(layer->key_norm) : NULL);
        binding(f,"attention_post_norm",g ? tensor_name(layer->attention_post_norm) : NULL);
        binding(f,"ffn_post_norm",g ? tensor_name(layer->ffn_post_norm) : NULL);
        binding(f,"ple_gate",g ? tensor_name(layer->ple_gate) : NULL);
        binding(f,"ple_projection",g ? tensor_name(layer->ple_projection) : NULL);
        binding(f,"ple_norm",g ? tensor_name(layer->ple_norm) : NULL);
        binding(f,"output_scale",g ? tensor_name(layer->output_scale) : NULL);
        fputc('}',f);
    }
    fputs("],\"weights\":{",f);
}

/* Dequantize a bounded chunk at a time so preparation does not require a
   second full-size host copy. Inactive shared KV and RoPE factor tensors
   remain in the source mapping for the native exporter. */
static int write_frozen(FILE *f, const nya_llm_tensor *t, size_t count)
{
    float buf[4096];
    for (size_t i = 0; i < count;) {
        size_t n = count-i;
        if (n > 4096) n = 4096;
        for (size_t j = 0; j < n; ++j) {
            buf[j] = nya_llm_tensor_value(t,i+j);
            if (!isfinite(buf[j])) return -1;
        }
        if (fwrite(buf,sizeof(*buf),n,f) != n) return -1;
        i += n;
    }
    return 0;
}

static int active_weight(const nya_train_decoder *m, const nya_decoder_weight *w)
{
    return !m->source || !m->source->is_gemma || decoder_gemma_used(m->source,w->frozen);
}

static int write_weights(FILE *json, FILE *params, FILE *frozen, const nya_train_decoder *m)
{
    uint64_t offsets[2] = {0};
    size_t parameter = 0;
    for (size_t i = 0; i < m->weight_count; ++i) {
        const nya_decoder_weight *w = &m->weights[i];
        if (!active_weight(m,w)) continue;
        const nya_train_parameter *parts[] = {w->weight,w->a,w->b};
        const char *suffixes[] = {"",".lora_a",".lora_b"};
        for (size_t j = 0; j < 3; ++j) {
            const nya_train_parameter *p = parts[j];
            if (j && !p) continue;
            size_t rows = p ? p->rows : w->rows, cols = p ? p->columns : w->columns;
            uint64_t *offset = &offsets[p != NULL];
            if (!rows || !cols || rows > SIZE_MAX/cols || rows*cols > (UINT64_MAX-*offset)/sizeof(float))
                return -1;
            if (offsets[0] || offsets[1]) fputc(',',json);
            fprintf(json,"\"%s%s\":{\"shape\":[",w->name,suffixes[j]);
            if (!w->vector) fprintf(json,"%zu,",rows);
            fprintf(json,"%zu],\"trainable\":%s",cols,p ? "true" : "false");
            if (!p && !frozen) {
                const nya_llm_tensor *t = w->frozen;
                const nya_llm_mapping *mapping = &m->source->mapping;
                size_t start = (size_t)(t->data - mapping->data);
                if (start > mapping->size || t->data_size > mapping->size-start) return -1;
                fprintf(json,",\"offset\":%zu,\"bytes\":%zu,\"type\":%u}",start,t->data_size,t->type);
            } else {
                fprintf(json,",\"offset\":%" PRIu64 "}",*offset);
            }
            if (p) {
                if (parameter >= m->parameter_count || m->parameters[parameter++] != p ||
                    fwrite(p->data,sizeof(float),p->count,params) != p->count) return -1;
            } else if (frozen && write_frozen(frozen,w->frozen,rows*cols)) return -1;
            *offset += rows*cols*sizeof(float);
        }
    }
    fputs("}}\n",json);
    return ferror(json) || parameter != m->parameter_count ? -1 : 0;
}

/* Frameworks expand quantized bases into float32. Catch impossibly large
   device requests before materializing those matrices on disk. */
static int fits_device(const nya_train_decoder *m, size_t budget)
{
    size_t remaining = budget/sizeof(float);
    for (size_t i = 0; i < m->weight_count; ++i) {
        const nya_decoder_weight *w = &m->weights[i];
        if (!active_weight(m,w)) continue;
        if (!w->columns || w->rows > remaining/w->columns) return 0;
        remaining -= w->rows*w->columns;
        if (w->a && w->b) {
            if (w->a->count > remaining) return 0;
            remaining -= w->a->count;
            if (w->b->count > remaining) return 0;
            remaining -= w->b->count;
        }
    }
    return 1;
}

static int prepare_model(const char *dir, nya_train_decoder *m, const train_options *o,
    size_t context, int qlora, char *error, size_t capacity)
{
    if (!qlora && !strcmp(o->compute,"cuda") && !fits_device(m,o->device_memory)) {
        snprintf(error,capacity,"float32 model exceeds --device-memory-mib before optimizer or activations");
        return -1;
    }
    if (prepare_dataset(dir,"data.bin",o->data,m,o,context,error,capacity) ||
        (o->eval_data && prepare_dataset(dir,"eval.bin",o->eval_data,m,o,context,error,capacity))) return -1;
    FILE *params = bridge_file(dir,"params.bin",1);
    FILE *frozen = qlora ? NULL : bridge_file(dir,"frozen.bin",1);
    FILE *json = bridge_file(dir,"model.json",1);
    int failed = !params || (!qlora && !frozen) || !json;
    if (!failed) {
        write_geometry(json,m,context);
        failed = write_weights(json,params,frozen,m);
    }
    if (params && fclose(params)) failed = 1;
    if (frozen && fclose(frozen)) failed = 1;
    if (json && fclose(json)) failed = 1;
    if (failed) snprintf(error,capacity,"cannot write model buffers (nonfinite weights or temporary storage error)");
    return failed;
}

static int export_model(const char *dir, nya_train_decoder *m, const char *output, int qlora,
    char *error, size_t capacity)
{
    FILE *params = bridge_file(dir,"params.bin",0);
    int failed = !params;
    for (size_t i = 0; !failed && i < m->parameter_count; ++i) {
        nya_train_parameter *p = m->parameters[i];
        if (fread(p->data,sizeof(float),p->count,params) != p->count) failed = 1;
        for (size_t j = 0; !failed && j < p->count; ++j)
            if (!isfinite(p->data[j])) failed = 1;
    }
    if (params) {
        if (fgetc(params) != EOF || ferror(params)) failed = 1;
        if (fclose(params)) failed = 1;
    }
    if (failed) {
        snprintf(error,capacity,"missing, wrong-sized or nonfinite params.bin");
        return -1;
    }
    FILE *f = nya_file_create_exclusive(output);
    if (!f) {
        snprintf(error,capacity,"GGUF output must be a new writable path");
        return -1;
    }
    failed = qlora ? nya_train_decoder_export_lora(m,f,error,capacity) :
                     nya_train_decoder_export(m,f,error,capacity);
    if (fclose(f)) {
        snprintf(error,capacity,"GGUF close failed");
        failed = 1;
    }
    if (failed) nya_file_remove(output);
    return failed;
}

static int train_main(int argc, char **argv)
{
    train_options o;
    int qlora = argc >= 3 && (!strcmp(argv[1],"prepare-qlora") || !strcmp(argv[1],"export-qlora"));
    if (argc < 3 || (!qlora && strcmp(argv[1],"prepare") && strcmp(argv[1],"export")) ||
        options(argc-2,argv+2,&o)) {
        fputs("usage: fyodor-train-bridge prepare|export|prepare-qlora|export-qlora DIR --data FILE --output MODEL.gguf [native options]\n",stderr);
        return 2;
    }
    if (qlora && (!o.base || !o.rank)) {
        fputs("QLoRA requires an imported --base and positive --rank\n",stderr);
        return 2;
    }
    const uint32_t one = 1;
    if (*(const unsigned char *)&one != 1 || sizeof(float) != 4) {
        fputs("training bridge requires little-endian float32\n",stderr);
        return 1;
    }
    char error[512] = {0};
    nya_model base = {0};
    nya_llm_context *source = NULL;
    /* Inspection binds the same tokenizer and tensors without initializing
       a second CUDA runtime in a process that only performs host I/O. */
    if (o.base) {
        uint64_t bytes;
        FILE *f = nya_file_open_read(o.base);
        int failed = !f || nya_file_regular_size(f,&bytes);
        if (f) fclose(f);
        if (failed || nya_llm_inspect(o.base,bytes,&source,error,sizeof(error))) {
            fprintf(stderr,"cannot load base model: %s\n",error[0] ? error : "unreadable file");
            return 1;
        }
        base.generation_supported = !source->is_assistant;
        base.generation_context = source;
    }
    size_t context;
    nya_train_decoder *m = train_decoder(&o,o.base ? &base : NULL,&context,error,sizeof(error));
    int failed = !m;
    if (m) failed = !strcmp(argv[1],qlora ? "prepare-qlora" : "prepare") ?
        prepare_model(argv[2],m,&o,context,qlora,error,sizeof(error)) :
        export_model(argv[2],m,o.output,qlora,error,sizeof(error));
    nya_train_decoder_free(m);
    nya_llm_free(source);
    if (failed) fprintf(stderr,"training bridge: %s\n",error[0] ? error : "invalid data or allocation failure");
    return failed ? 1 : 0;
}

#include "train_entry.h"
