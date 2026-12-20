#include "embedding.h"
#include "embedding_unigram.h"
#include "cpu_kernels.h"
#include "file.h"

typedef const nya_llm_tensor *weight;

typedef struct encoder_layer {
    weight qkv, qkv_bias, projection, projection_bias, attention_scale, attention_bias;
    weight up, up_bias, down, down_bias, router, output_scale, output_bias;
} encoder_layer;

struct nya_embedding {
    nya_llm_context *context;
    nya_encoder_metadata metadata;
    char *path;
    float unknown_score;
    weight embedding, types, scale, bias;
    encoder_layer *layers;
};

static int fail(char *error, size_t cap, const char *message)
{
    if (error && cap) snprintf(error, cap, "%s", message);
    return 0;
}

static weight bind_tensor(nya_llm_context *c, const char *name, size_t cols, size_t rows, size_t planes)
{
    for (size_t j = 0; j < c->tensor_count; ++j) {
        nya_llm_tensor *t = c->tensors + j;
        if (strcmp(t->name, name)) continue;
        if (t->bound || !t->data || t->dimension_count != (planes ? 3U : rows ? 2U : 1U) ||
            t->dimensions[0] != cols || t->dimensions[1] != rows || t->dimensions[2] != planes ||
            (t->type != NYA_LLM_TENSOR_F32 && t->type != NYA_LLM_TENSOR_F16 &&
             (t->type != NYA_LLM_TENSOR_Q8_0 || !rows || cols % 32))) return NULL;
        t->bound = 1;
        return t;
    }
    return NULL;
}

static int bind_encoder(nya_embedding *model)
{
    nya_llm_context *c = model->context;
    const nya_encoder_metadata *m = &model->metadata;
    const nya_llm_tokenizer *v = &c->tokenizer;
    size_t d = c->embedding_length, f = c->feed_forward_length, experts = c->expert_count;
    if (m->causal || m->pooling != 1 || m->token_types != 1 || m->moe_interval < 2 ||
        c->block_count < 2 || !d || !f || !experts || !c->experts_used || c->experts_used > experts ||
        c->context_length < 2 || !c->head_count || d % (2 * c->head_count) ||
        c->norm_epsilon <= 0 || c->rope_frequency_base <= 0 || !m->collapse_spaces ||
        m->charsmap_size < 9 || !encoder_u32(m->charsmap) || encoder_u32(m->charsmap) % 4 ||
        encoder_u32(m->charsmap) >= m->charsmap_size - 4 || v->maximum_piece_length > 1024 ||
        v->types[v->unknown_token] != 2 || v->types[v->beginning_token] != 3 ||
        v->types[v->end_token] != 3) return 0;
    float minimum = 0;
    for (size_t i = 0; i < v->vocabulary_size; ++i) {
        if (v->types[i] != 1) continue;
        if (!v->piece_lengths[i] || !nya_llm_text_is_utf8(v->pieces[i], v->piece_lengths[i])) return 0;
        if (v->scores[i] < minimum) minimum = v->scores[i];
    }
    model->unknown_score = minimum - 10.0f;
    model->embedding = bind_tensor(c, "token_embd.weight", d, v->vocabulary_size, 0);
    model->types = bind_tensor(c, "token_types.weight", d, 0, 0);
    model->scale = bind_tensor(c, "token_embd_norm.weight", d, 0, 0);
    model->bias = bind_tensor(c, "token_embd_norm.bias", d, 0, 0);
    if (!model->embedding || !model->types || !model->scale || !model->bias) return 0;
    model->layers = calloc(c->block_count, sizeof(*model->layers));
    if (!model->layers) return 0;
    for (uint32_t i = 0; i < c->block_count; ++i) {
        encoder_layer *layer = model->layers + i;
        char name[96];
#define BIND(field, suffix, cols, rows, planes) do { \
        snprintf(name, sizeof(name), "blk.%u.%s", (unsigned)i, suffix); \
        layer->field = bind_tensor(c, name, cols, rows, planes); \
        if (!layer->field) return 0; \
    } while (0)
        BIND(qkv, "attn_qkv.weight", d, 3*d, 0);
        BIND(qkv_bias, "attn_qkv.bias", 3*d, 0, 0);
        BIND(projection, "attn_output.weight", d, d, 0);
        BIND(projection_bias, "attn_output.bias", d, 0, 0);
        BIND(attention_scale, "attn_output_norm.weight", d, 0, 0);
        BIND(attention_bias, "attn_output_norm.bias", d, 0, 0);
        BIND(output_scale, "layer_output_norm.weight", d, 0, 0);
        BIND(output_bias, "layer_output_norm.bias", d, 0, 0);
        if (i % m->moe_interval == 1) {
            BIND(router, "ffn_gate_inp.weight", d, experts, 0);
            BIND(up, "ffn_up_exps.weight", d, f, experts);
            BIND(down, "ffn_down_exps.weight", f, d, experts);
        } else {
            BIND(up, "ffn_up.weight", d, f, 0);
            BIND(up_bias, "ffn_up.bias", f, 0, 0);
            BIND(down, "ffn_down.weight", f, d, 0);
            BIND(down_bias, "ffn_down.bias", d, 0, 0);
        }
#undef BIND
    }
    for (size_t i = 0; i < c->tensor_count; ++i) {
        weight a = c->tensors + i;
        if (!a->bound) return 0;
        for (size_t j = 0; j < i; ++j) {
            weight b = c->tensors + j;
            if (a->data < b->data + b->data_size && b->data < a->data + a->data_size) return 0;
        }
    }
    return 1;
}

void nya_embedding_free(nya_embedding *model)
{
    if (!model) return;
    nya_llm_free(model->context);
    free(model->layers);
    free(model->path);
    free(model);
}

int nya_embedding_load(const char *path, nya_embedding **out, char *error, size_t cap)
{
    if (out) *out = NULL;
    if (!out || !path || !*path) return fail(error, cap, "missing embedding model path or destination");
    FILE *file = nya_file_open_read(path);
    uint64_t length;
    if (!file) return fail(error, cap, "cannot open embedding GGUF");
    int status = nya_file_regular_size(file, &length);
    fclose(file);
    if (status || !length) return fail(error, cap, "invalid embedding GGUF file");
    nya_embedding *model = calloc(1, sizeof(*model));
    if (!model) return fail(error, cap, "cannot allocate embedding model");
    if (nya_llm_load_encoder(path, length, &model->context, &model->metadata, error, cap)) {
        nya_embedding_free(model);
        return 0;
    }
    if (!bind_encoder(model)) {
        nya_embedding_free(model);
        return fail(error, cap, "invalid or unsupported nomic-bert-moe metadata or tensor layout");
    }
    model->path = malloc(strlen(path) + 1);
    if (!model->path) {
        nya_embedding_free(model);
        return fail(error, cap, "cannot allocate embedding path");
    }
    memcpy(model->path, path, strlen(path) + 1);
    *out = model;
    return 1;
}

const char *nya_embedding_path(const nya_embedding *model) { return model ? model->path : NULL; }
uint32_t nya_embedding_dimension(const nya_embedding *model) { return model ? model->context->embedding_length : 0; }
uint32_t nya_embedding_context_length(const nya_embedding *model) { return model ? model->context->context_length : 0; }

static int project(nya_compute_context *cpu, weight w, size_t plane, const float *x,
    float *out, size_t n, weight bias)
{
    size_t d = (size_t)w->dimensions[1];
    const unsigned char *data = w->data;
    if (plane) data += plane * (w->data_size / (size_t)w->dimensions[2]);
    if (nya_compute_matmul_typed(cpu, data, d, (size_t)w->dimensions[0], w->type, x, out, n)) return 0;
    if (bias) {
        for (size_t t = 0; t < n; ++t)
            for (size_t j = 0; j < d; ++j) out[t*d+j] += nya_llm_tensor_value(bias, j);
    }
    return 1;
}

static void layer_norm(float *x, const float *update, size_t n, size_t d, weight scale, weight bias, float epsilon)
{
    for (size_t i = 0; i < n; ++i, x += d) {
        double sum = 0, variance = 0;
        for (size_t j = 0; j < d; ++j) {
            if (update) x[j] += update[i*d+j];
            sum += x[j];
        }
        float mean = (float)(sum / (double)d);
        for (size_t j = 0; j < d; ++j) {
            x[j] -= mean;
            variance += x[j] * x[j];
        }
        float inv = 1.0f / sqrtf((float)(variance / (double)d) + epsilon);
        for (size_t j = 0; j < d; ++j)
            x[j] = x[j] * inv * nya_llm_tensor_value(scale, j) + nya_llm_tensor_value(bias, j);
    }
}

static int softmax(float *x, size_t n)
{
    float max = x[0], sum = 0;
    for (size_t j = 1; j < n; ++j) if (x[j] > max) max = x[j];
    for (size_t j = 0; j < n; ++j) sum += (x[j] = expf(x[j] - max));
    if (!(sum > 0) || !isfinite(sum)) return 0;
    for (size_t j = 0; j < n; ++j) x[j] /= sum;
    return 1;
}

static int full_attention(const nya_llm_context *c, float *qkv, size_t n, float *out, float *scores)
{
    size_t d = c->embedding_length, width = d / c->head_count, stride = d * 3;
    float scale = 1.0f / sqrtf((float)width);
    nya_cpu_attention_function attention = nya_cpu_select_attention();
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < width / 2; ++j) {
            float theta = (float)i * powf(c->rope_frequency_base, -2.0f * (float)j / (float)width);
            float co = cosf(theta), si = sinf(theta);
            for (size_t start = 0; start < 2*d; start += width) {
                float *p = qkv + i*stride + start;
                float a = p[j], b = p[j + width/2];
                p[j] = a*co - b*si;
                p[j + width/2] = b*co + a*si;
            }
        }
    }
    /* All keys, including future tokens, participate in every query. */
    for (size_t i = 0; i < n; ++i) {
        for (size_t h = 0; h < d; h += width) {
            const float *q = qkv + i*stride + h, *keys = qkv + d + h, *values = keys + d;
            float *head = out + i*d + h;
            if (attention) {
                if (attention(q, keys, values, head, scores, width, stride, n, scale)) return 0;
                continue;
            }
            for (size_t t = 0; t < n; ++t) {
                float dot = 0;
                for (size_t j = 0; j < width; ++j) dot += q[j] * keys[t*stride+j];
                scores[t] = dot * scale;
            }
            if (!softmax(scores, n)) return 0;
            memset(head, 0, width * sizeof(float));
            for (size_t t = 0; t < n; ++t)
                for (size_t j = 0; j < width; ++j) head[j] += scores[t] * values[t*stride+j];
        }
    }
    return 1;
}

static int feed_forward(nya_compute_context *cpu, const encoder_layer *l, size_t expert,
    const float *x, float *hidden, float *out, size_t n)
{
    if (!project(cpu, l->up, expert, x, hidden, n, l->up_bias)) return 0;
    for (size_t i = 0; i < n * l->up->dimensions[1]; ++i) {
        float a = hidden[i];
        hidden[i] = 0.5f * a * (1.0f + tanhf(0.7978845608f * a * (1.0f + 0.044715f * a * a)));
    }
    return project(cpu, l->down, expert, hidden, out, n, l->down_bias);
}

/* Compute probabilities over every expert, then retain top k without a
   second normalization. Group tokens so each expert runs one batched GEMM. */
static int mixture(nya_compute_context *cpu, const nya_llm_context *c, const encoder_layer *l,
    const float *x, size_t n, float *routes, float *packed, float *hidden, float *results, float *out)
{
    size_t e = c->expert_count, d = c->embedding_length;
    if (!project(cpu, l->router, 0, x, routes, n, NULL)) return 0;
    memset(out, 0, n*d*sizeof(float));
    for (size_t t = 0; t < n; ++t) {
        float *p = routes + t*e;
        if (!softmax(p, e)) return 0;
        for (size_t k = 0; k < c->experts_used; ++k) {
            size_t best = 0;
            for (size_t j = 1; j < e; ++j) if (p[j] > p[best]) best = j;
            p[best] = -p[best];
        }
    }
    for (size_t j = 0; j < e; ++j) {
        size_t batch = 0;
        for (size_t t = 0; t < n; ++t) if (routes[t*e+j] < 0)
            memcpy(packed + (batch++)*d, x + t*d, d*sizeof(float));
        if (!batch) continue;
        if (!feed_forward(cpu, l, j, packed, hidden, results, batch)) return 0;
        size_t row = 0;
        for (size_t t = 0; t < n; ++t) {
            float probability = -routes[t*e+j];
            if (probability <= 0) continue;
            for (size_t a = 0; a < d; ++a) out[t*d+a] += probability * results[row*d+a];
            ++row;
        }
    }
    return 1;
}

static int encode(const nya_embedding *model, nya_compute_context *cpu, const uint32_t *tokens,
    size_t n, float *workspace, float *vector)
{
    const nya_llm_context *c = model->context;
    size_t d = c->embedding_length;
    float *x = workspace, *qkv = x+n*d, *attention = qkv+3*n*d, *update = attention+n*d;
    float *hidden = update+n*d, *scratch = hidden+n*c->feed_forward_length;
    for (size_t t = 0; t < n; ++t)
        for (size_t j = 0; j < d; ++j)
            x[t*d+j] = nya_llm_tensor_value(model->embedding, tokens[t]*d+j) +
                       nya_llm_tensor_value(model->types, j);
    layer_norm(x, NULL, n, d, model->scale, model->bias, c->norm_epsilon);
    for (size_t i = 0; i < c->block_count; ++i) {
        const encoder_layer *l = model->layers + i;
        if (!project(cpu, l->qkv, 0, x, qkv, n, l->qkv_bias) ||
            !full_attention(c, qkv, n, attention, scratch) ||
            !project(cpu, l->projection, 0, attention, update, n, l->projection_bias)) return 0;
        layer_norm(x, update, n, d, l->attention_scale, l->attention_bias, c->norm_epsilon);
        if (l->router) {
            if (!mixture(cpu, c, l, x, n, scratch, qkv, hidden, attention, update)) return 0;
        } else if (!feed_forward(cpu, l, 0, x, hidden, update, n)) return 0;
        layer_norm(x, update, n, d, l->output_scale, l->output_bias, c->norm_epsilon);
    }
    double squared = 0;
    for (size_t j = 0; j < d; ++j) {
        double sum = 0;
        for (size_t t = 0; t < n; ++t) sum += x[t*d+j];
        update[j] = (float)(sum / (double)n);
        squared += (double)update[j] * update[j];
    }
    if (!isfinite(squared) || squared <= 0) return 0;
    double norm = sqrt(squared);
    for (size_t j = 0; j < d; ++j) vector[j] = (float)(update[j] / norm);
    return 1;
}

int nya_embedding_infer(const nya_embedding *model, const char *text, float *vector,
    size_t elements, size_t *token_count, char *error, size_t cap)
{
    if (error && cap) error[0] = 0;
    if (token_count) *token_count = 0;
    if (!model || !text || !vector || elements < nya_embedding_dimension(model))
        return fail(error, cap, "invalid embedding input or insufficient vector capacity");
    size_t length = strlen(text), bytes = 0;
    if (length > ENCODER_BYTE_LIMIT || !nya_llm_text_is_utf8(text, length))
        return fail(error, cap, "embedding input must be UTF-8 and at most 256 KiB");
    const nya_llm_context *c = model->context;
    char *normalized = malloc(ENCODER_BYTE_LIMIT + 1);
    uint32_t *tokens = malloc(c->context_length * sizeof(*tokens));
    if (!tokens || !normalized || !encoder_normalize(&model->metadata, text, length,
            c->tokenizer.add_space_prefix, normalized, &bytes)) {
        free(normalized);
        free(tokens);
        return fail(error, cap, "embedding text normalization failed");
    }
    size_t n = encoder_unigram(&c->tokenizer, normalized, bytes, model->unknown_score, tokens, c->context_length);
    free(normalized);
    if (!n) {
        free(tokens);
        return fail(error, cap, "embedding input exceeds the token context or could not be tokenized");
    }
    /* Each request owns its CPU worker pool and scratch space. No mutable
       state or accelerator allocations are shared with the generation model. */
    size_t stride = 6 * c->embedding_length + c->feed_forward_length + c->expert_count;
    float *workspace = calloc(n * stride, sizeof(float));
    nya_compute_context *cpu = workspace ? nya_compute_create_for("cpu") : NULL;
    int ok = cpu && encode(model, cpu, tokens, n, workspace, vector);
    nya_compute_free(cpu);
    free(workspace);
    free(tokens);
    if (!ok) return fail(error, cap, "embedding execution failed or produced a non-finite or zero vector");
    if (token_count) *token_count = n;
    return 1;
}
