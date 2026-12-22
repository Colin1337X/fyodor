#include "llm_internal.h"
#include "fyodor_decode.h"
#include "placement.h"
#include "runtime.h"
#include "turboquant.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct nya_kv_format {
    const char *name;
    uint32_t type;
    unsigned turbo_bits;
} nya_kv_format;

static const nya_kv_format *nya_kv_parse(const char *name)
{
    static const nya_kv_format formats[] = {
        {"f32", NYA_LLM_TENSOR_F32, 0}, {"f16", NYA_LLM_TENSOR_F16, 0},
        {"q8_0", NYA_LLM_TENSOR_Q8_0, 0}, {"q4_0", NYA_LLM_TENSOR_Q4_0, 0},
        {"turboquant3", 0, 3}, {"turboquant4", 0, 4}
    };
    if (name) for (size_t i = 0; i < sizeof(formats)/sizeof(formats[0]); ++i)
        if (!strcmp(name, formats[i].name)) return &formats[i];
    return NULL;
}

int nya_generation_kv_type_valid(const char *kv_type)
{
    return nya_kv_parse(kv_type) != NULL;
}

typedef union nya_kv_layer {
    unsigned char *rows;
    nya_turboquant_cache *turbo;
} nya_kv_layer;

size_t nya_llm_kv_bytes(uint32_t head_dim, uint32_t kv_heads, size_t capacity, const char *kv_type)
{
    const nya_kv_format *format = nya_kv_parse(kv_type);
    if (!format || !head_dim || !kv_heads || !capacity ||
        head_dim > SIZE_MAX / (2 * sizeof(float)) / kv_heads) return 0;
    size_t scratch = (size_t)head_dim * kv_heads * 2 * sizeof(float);
    size_t bytes;
    if (format->turbo_bits) {
        bytes = nya_turboquant_required_bytes(head_dim, kv_heads, capacity, format->turbo_bits);
        if (!bytes) return 0;
    } else if (format->type == NYA_LLM_TENSOR_F32) {
        return capacity <= SIZE_MAX / scratch ? capacity * scratch : 0;
    } else {
        size_t row = nya_llm_kv_row_bytes(format->type, head_dim);
        if (!row || capacity > SIZE_MAX / 2 / kv_heads / row) return 0;
        bytes = capacity * 2 * kv_heads * row;
    }
    return bytes > SIZE_MAX - scratch ? 0 : bytes + scratch;
}

/* One request owns all mutable transformer buffers and its complete KV cache. */
typedef struct nya_llm_run_state {
    float *activation;
    float *normalized;
    float *residual;
    float *feed_forward_gate;
    float *feed_forward_up;
    float *query;
    float *attention;
    float *logits;
    fy_pages **pages;
    uint32_t page_size, page_layers;
    int paged_verify;
    size_t paged_kv_bytes;
    unsigned long long paged_calls, paged_256, paged_512;
    const nya_kv_format *kv;
    nya_kv_layer *compressed;
    size_t compressed_layers, compressed_bytes;
    float *key_cache;
    float *value_cache;
    float *rope_frequencies;
    float *rope_cosines;
    float *rope_sines;
    float *ple_inputs, *ple_gate, *expert_input, *expert_output, *router_probabilities;
    uint32_t *expert_indices;
    size_t rope_stride;
    float *mtp_input, *mtp_hidden;
    uint32_t mtp_sources[256];
    size_t sequence_capacity;
    /* Layer-at-a-time prefill prepares all keys before evaluating vision
       attention. These borrowed overrides exist only during that operation. */
    const float *embedded_input, *layer_input;
    size_t layer_begin, layer_end, attention_extent;
    int prepare_kv_only;
    nya_compute_plan *device_plan;
    nya_compute_context *decode_ffn;
    uint32_t ffn_layers;
    uint64_t ffn_bytes, ffn_calls;
    int decoding;
    uint32_t *device_tokens;
    int reference_only;
    float *prefill_buffers[6];
    size_t prefill_batch;
    const nya_generation_stream *stream;
} nya_llm_run_state;

static int nya_llm_cancelled(const nya_generation_stream *stream)
{
    return stream && stream->cancelled && stream->cancelled(stream->user);
}

/* Sampling candidates are sorted from greatest to least probability. */
typedef struct nya_llm_probability {
    float probability;
    uint32_t token;
} nya_llm_probability;

/* Store one bounded CPU provider error. */
static void nya_llm_cpu_error(char *error, size_t capacity, const char *format, ...)
{
    va_list arguments;

    if (error == NULL || capacity == 0) return;
    va_start(arguments, format);
    vsnprintf(error, capacity, format, arguments);
    va_end(arguments);
    error[capacity - 1] = '\0';
}

/* Checked size multiplication protects every scratch and cache allocation. */
static int nya_llm_cpu_product(size_t left, size_t right, size_t *result)
{
    if (left != 0 && right > SIZE_MAX / left) return -1;
    *result = left * right;
    return 0;
}

/* Copy one matrix row, such as a token embedding, into float scratch memory. */
static void nya_llm_copy_row(float *output, const nya_llm_tensor *tensor, size_t row, size_t columns)
{
    size_t column;
    size_t base;

    base = row * columns;
    for (column = 0; column < columns; ++column) {
        output[column] = nya_llm_tensor_value(tensor, base + column);
    }
}

/* Apply RMS normalization and its learned scale. */
static void nya_llm_rms_norm(
    float *output,
    const float *input,
    const nya_llm_tensor *weight,
    size_t length,
    float epsilon
)
{
    size_t index;
    double sum;
    float scale;

    sum = 0.0f;
    /* Match the training reduction and avoid both long-vector rounding drift
       and overflow of F32 squares for otherwise finite activations. */
    for (index = 0; index < length; ++index) sum += (double)input[index] * input[index];
    scale = (float)(1.0 / sqrt(sum / (double)length + epsilon));
    for (index = 0; index < length; ++index) {
        output[index] = input[index] * scale * (weight == NULL ? 1.0f : nya_llm_tensor_value(weight, index));
    }
}

/* Normalize one non-empty score vector in place with a stable softmax. */
static int nya_llm_softmax(float *values, size_t length)
{
    size_t index;
    float maximum;
    float sum;

    if (length == 0) return -1;
    maximum = values[0];
    for (index = 1; index < length; ++index) {
        if (values[index] > maximum) maximum = values[index];
    }
    sum = 0.0f;
    for (index = 0; index < length; ++index) {
        values[index] = expf(values[index] - maximum);
        sum += values[index];
    }
    if (!(sum > 0.0f) || !isfinite(sum)) return -1;
    for (index = 0; index < length; ++index) values[index] /= sum;
    return 0;
}

uint32_t nya_llm_page_size(void)
{
    const char *setting = getenv("NYA_PAGE_SIZE");
    if (!setting || !*setting || !strcmp(setting, "0")) return 0;
    if (!strcmp(setting, "16")) return 16;
    if (!strcmp(setting, "32")) return 32;
    if (!strcmp(setting, "64")) return 64;
    return UINT32_MAX;
}

uint32_t nya_llm_prefill_batch(size_t capacity)
{
    size_t batch = 32;
    const char *setting = getenv("NYA_CPU_BATCH");
    if (setting) {
        char *end;
        unsigned long n = strtoul(setting, &end, 10);
        batch = setting[0] >= '1' && setting[0] <= '9' && !*end && n <= 512 ? (size_t)n : 0;
    }
    return (uint32_t)(batch < capacity ? batch : capacity);
}

static int nya_llm_allocate_pages(const nya_llm_context *c, uint32_t capacity, nya_llm_run_state *s)
{
    s->page_layers = c->block_count;
    s->pages = calloc(s->page_layers, sizeof(*s->pages));
    if (!s->pages) return -1;
    for (uint32_t i = 0; i < s->page_layers; ++i) {
        const nya_llm_layer *w = &c->layers[i];
        if (w->kv_source != i) continue;
        fy_page_spec spec = {sizeof(spec), FY_DECODE_ABI, capacity, w->sliding_window,
            s->page_size, nya_llm_prefill_batch(capacity), w->head_dimension, w->kv_head_count, 0};
        if (fy_pages_create(&spec, &s->pages[i])) return -1;
        uint64_t bytes = fy_pages_bytes(s->pages[i]);
        if (bytes > SIZE_MAX - s->paged_kv_bytes) return -1;
        s->paged_kv_bytes += (size_t)bytes;
    }
    return 0;
}

/* Allocate every mutable buffer from model dimensions and this request's sequence. */
static int nya_llm_state_create(
    const nya_llm_context *context,
    const nya_generation_request *request,
    size_t sequence_capacity,
    nya_llm_run_state *state,
    char *error,
    size_t error_capacity
)
{
    size_t dimension;
    size_t hidden;
    size_t vocabulary;
    size_t cache_count;
    size_t cache_bytes;
    size_t attention_bytes;
    size_t rope_pairs;
    size_t index;

    memset(state, 0, sizeof(*state));
    const char *kv = request ? request->kv_type : NULL;
    if (!kv) {
        kv = getenv("NYA_KV_TYPE");
        if (!kv || !*kv) kv = "f32";
    }
    state->kv = nya_kv_parse(kv);
    if (!state->kv) {
        nya_llm_cpu_error(error, error_capacity, "unsupported kv_type or NYA_KV_TYPE");
        return -1;
    }
    int compressed = state->kv->turbo_bits || state->kv->type != NYA_LLM_TENSOR_F32;
    state->page_size = context->is_assistant ? 0 : nya_llm_page_size();
    if (state->page_size == UINT32_MAX || (state->page_size &&
        (strcmp(nya_compute_name(context->compute), "cpu") || compressed))) {
        nya_llm_cpu_error(error, error_capacity, "NYA_PAGE_SIZE requires 16, 32 or 64 and CPU F32 KV, or 0 to disable paging");
        return -1;
    }
    if (compressed && !context->is_assistant && strcmp(nya_compute_name(context->compute), "cpu")) {
        nya_llm_cpu_error(error, error_capacity, "Compressed KV requires CPU computation, optionally with GPU FFN offload");
        return -1;
    }
    if (!context->is_assistant &&
        nya_plan_admit_request(context, sequence_capacity, request, error, error_capacity) != 0) return -1;
    if (compressed && !context->is_assistant) {
        state->compressed_layers = context->block_count;
        state->compressed = calloc(context->block_count, sizeof(*state->compressed));
        if (!state->compressed) return -1;
        for (size_t layer = 0; layer < context->block_count; ++layer) {
            const nya_llm_layer *w = &context->layers[layer];
            if (w->kv_source != layer) continue;
            size_t bytes = nya_llm_kv_bytes(w->head_dimension, w->kv_head_count, sequence_capacity, state->kv->name);
            if (!bytes || bytes > SIZE_MAX - state->compressed_bytes) {
                nya_llm_cpu_error(error, error_capacity, "Unsupported or overflowing KV cache shape");
                return -1;
            }
            state->compressed_bytes += bytes;
            if (state->kv->turbo_bits) {
                state->compressed[layer].turbo = nya_turboquant_create(w->head_dimension, w->kv_head_count,
                    sequence_capacity, state->kv->turbo_bits, UINT64_C(0x66796f646f72) + layer);
                if (state->compressed[layer].turbo) continue;
            } else {
                size_t scratch = (size_t)w->head_dimension * w->kv_head_count * 2 * sizeof(float);
                state->compressed[layer].rows = malloc(bytes - scratch);
                if (state->compressed[layer].rows) continue;
            }
            nya_llm_cpu_error(error, error_capacity, "Compressed KV cache allocation failed");
            return -1;
        }
    }
    if (state->page_size && nya_llm_allocate_pages(context, (uint32_t)sequence_capacity, state)) {
        nya_llm_cpu_error(error, error_capacity, "Paged CPU KV allocation failed or head width exceeds 512");
        return -1;
    }
    dimension = context->embedding_length;
    hidden = context->maximum_hidden_length;
    vocabulary = context->tokenizer.vocabulary_size;
    rope_pairs = 0;
    for (index = 0; index < context->block_count; ++index)
        if (context->layers[index].head_dimension / 2 > rope_pairs)
            rope_pairs = context->layers[index].head_dimension / 2;
    if (sequence_capacity == 0 ||
        nya_llm_cpu_product(sequence_capacity, sizeof(float), &attention_bytes) != 0 ||
        nya_llm_cpu_product(state->pages ? 0 : context->cache_width, state->compressed ? 1 : sequence_capacity, &cache_count) != 0 ||
        nya_llm_cpu_product(cache_count, sizeof(float), &cache_bytes) != 0 ||
        dimension > SIZE_MAX / sizeof(float) || hidden > SIZE_MAX / sizeof(float) ||
        vocabulary > SIZE_MAX / sizeof(float)) {
        nya_llm_cpu_error(error, error_capacity, "generation dimensions overflow addressable memory");
        return -1;
    }

    state->activation = (float *)malloc(dimension * sizeof(float));
    state->normalized = (float *)malloc((dimension > context->maximum_query_length ? dimension : context->maximum_query_length) * sizeof(float));
    state->residual = (float *)malloc(dimension * sizeof(float));
    state->feed_forward_gate = (float *)malloc(hidden * sizeof(float));
    state->feed_forward_up = (float *)malloc(hidden * sizeof(float));
    state->query = (float *)malloc(context->maximum_query_length * sizeof(float));
    /* Attention heads execute serially, so their scores can share one sequence
       buffer. KV entries need no zero fill: forward writes each position before
       any head attends to it, and never reads a future position. */
    state->attention = (float *)malloc(attention_bytes);
    state->logits = (float *)malloc(vocabulary * sizeof(float));
    state->key_cache = (float *)malloc(cache_bytes == 0 ? 1 : cache_bytes);
    state->value_cache = (float *)malloc(cache_bytes == 0 ? 1 : cache_bytes);
    state->rope_frequencies = (float *)calloc(rope_pairs * 2, sizeof(float));
    state->rope_cosines = (float *)malloc(rope_pairs * 2 * sizeof(float));
    state->rope_sines = (float *)malloc(rope_pairs * 2 * sizeof(float));
    state->rope_stride = rope_pairs;
    state->sequence_capacity = sequence_capacity;
    if (context->is_assistant) {
        state->mtp_input = (float *)malloc((size_t)context->backbone_length * 2 * sizeof(float));
        state->mtp_hidden = (float *)malloc((size_t)context->backbone_length * sizeof(float));
        if (state->mtp_input == NULL || state->mtp_hidden == NULL) {
            nya_llm_cpu_error(error, error_capacity, "MTP scratch allocation failed");
            return -1;
        }
    }
    if (context->per_layer_embedding_length != 0) {
        state->ple_inputs = (float *)malloc((size_t)context->per_layer_embedding_length * context->block_count * sizeof(float));
        state->ple_gate = (float *)malloc((size_t)context->per_layer_embedding_length * sizeof(float));
        if (state->ple_inputs == NULL || state->ple_gate == NULL) {
            nya_llm_cpu_error(error, error_capacity, "PLE scratch allocation failed"); return -1;
        }
    }
    if (context->expert_count != 0) {
        state->expert_input = (float *)malloc(dimension * sizeof(float));
        state->expert_output = (float *)malloc(dimension * sizeof(float));
        state->router_probabilities = (float *)malloc(context->expert_count * sizeof(float));
        state->expert_indices = (uint32_t *)malloc(context->experts_used * sizeof(uint32_t));
        if (state->expert_input == NULL || state->expert_output == NULL ||
            state->router_probabilities == NULL || state->expert_indices == NULL) {
            nya_llm_cpu_error(error, error_capacity, "MoE scratch allocation failed"); return -1;
        }
    }

    if (state->activation == NULL || state->normalized == NULL || state->residual == NULL ||
        state->feed_forward_gate == NULL || state->feed_forward_up == NULL ||
        state->query == NULL || state->attention == NULL || state->logits == NULL ||
        state->key_cache == NULL || state->value_cache == NULL || state->rope_frequencies == NULL ||
        state->rope_cosines == NULL || state->rope_sines == NULL) {
        nya_llm_cpu_error(error, error_capacity, "generation scratch or KV-cache allocation failed");
        return -1;
    }
    /* Frequencies depend only on the model. Compute them once per request;
       trigonometric values will be shared by every head/layer at each position. */
    for (index = 0; index < context->block_count; ++index) {
        const nya_llm_layer *w = &context->layers[index];
        size_t offset = w->sliding_window != 0 ? rope_pairs : 0;
        size_t pairs = w->head_dimension / 2;
        float base = w->sliding_window != 0 ? context->sliding_rope_base : context->rope_frequency_base;
        for (size_t j = 0; j < pairs; ++j) {
            float factor = w->rope_factors == NULL ? 1.0f : nya_llm_tensor_value(w->rope_factors, j);
            if (!(factor > 0.0f) || !isfinite(factor)) {
                nya_llm_cpu_error(error, error_capacity, "invalid proportional RoPE factor");
                return -1;
            }
            state->rope_frequencies[offset + j] = powf(base, -(float)j / (float)pairs) / factor;
        }
    }
    /* The scalar buffers remain available for transactional replay if a device
       fails after accepting a prefix. Unsupported CUDA graphs deliberately use
       the complete reference path rather than falling back matrix by matrix. */
    const char *reference = getenv("NYA_INFERENCE_REFERENCE");
    state->reference_only = reference != NULL && strcmp(reference, "1") == 0;
    if (!compressed && !state->reference_only && (nya_compute_capabilities(context->compute) & NYA_COMPUTE_RESIDENT)) {
        state->device_tokens = malloc(sequence_capacity * sizeof(uint32_t));
        if (state->device_tokens != NULL)
            state->device_plan = nya_compute_plan_create(context->compute, context, sequence_capacity);
        if (state->device_plan == NULL) state->reference_only = 1;
    }
    /* The GPU admission included host replay buffers, but excluded file-backed
       weights. Before changing placement check the CPU working set as well. */
    if (state->reference_only && !context->is_assistant && strcmp(nya_compute_name(context->compute),"cpu")) {
        nya_llm_context cpu = *context;
        cpu.compute = NULL;
        if (nya_plan_admit_request(&cpu, sequence_capacity, request, error, error_capacity)) return -1;
    }
    if (!compressed && !state->reference_only && !state->device_plan &&
        (nya_compute_capabilities(context->compute) & NYA_COMPUTE_MATMUL) &&
        !context->is_assistant && !context->expert_count && !context->per_layer_embedding_length) {
        size_t batch = nya_llm_prefill_batch(sequence_capacity);
        size_t q = context->maximum_query_length;
        size_t widths[] = {dimension, dimension > q ? dimension : q, dimension, q, hidden, hidden};
        state->prefill_batch = batch;
        for (size_t i = 0; i < 6 && batch; ++i) {
            size_t elements, bytes;
            if (nya_llm_cpu_product(widths[i], batch, &elements) || nya_llm_cpu_product(elements, sizeof(float), &bytes) ||
                (state->prefill_buffers[i] = malloc(bytes)) == NULL) {
                state->prefill_batch = 0; break;
            }
        }
        /* Allocation failure selects token steps. Any partial allocations remain
           owned by the state and are released by the common destructor. */
    }
    const char *batch_verify = getenv("NYA_SPECULATIVE_BATCH");
    state->paged_verify = state->pages && state->prefill_batch > 1 &&
        batch_verify && !strcmp(batch_verify, "1");
    if (!context->is_assistant && nya_plan_ffn_layers(context,request,&state->ffn_layers,&state->ffn_bytes)) {
        nya_llm_cpu_error(error,error_capacity,"GPU FFN layer count must fit the dense target's depth");
        return -1;
    }
    if (state->ffn_layers) {
        const char *enabled = getenv("NYA_CUDA_ASSISTED_FFN");
        if ((!(request && request->gpu_ffn_layers_set) && (!enabled || strcmp(enabled,"1"))) ||
            strcmp(nya_compute_name(context->compute),"cpu") ||
            !(state->decode_ffn = nya_compute_create_for("cuda"))) {
            nya_llm_cpu_error(error,error_capacity,"FFN offloading needs a CPU target and CUDA. Environment splits also require NYA_CUDA_ASSISTED_FFN=1.");
            return -1;
        }
    }
    return 0;
}

/* Release request-local transformer memory. */
static void nya_llm_state_free(nya_llm_run_state *state)
{
    nya_compute_plan_free(state->device_plan);
    nya_compute_free(state->decode_ffn);
    free(state->device_tokens);
    for (size_t i = 0; i < 6; ++i) free(state->prefill_buffers[i]);
    free(state->activation);
    free(state->normalized);
    free(state->residual);
    free(state->feed_forward_gate);
    free(state->feed_forward_up);
    free(state->query);
    free(state->attention);
    free(state->logits);
    for (uint32_t i = 0; state->pages && i < state->page_layers; ++i) fy_pages_free(state->pages[i]);
    free(state->pages);
    for (size_t i = 0; state->compressed && i < state->compressed_layers; ++i) {
        if (state->kv->turbo_bits) nya_turboquant_free(state->compressed[i].turbo);
        else free(state->compressed[i].rows);
    }
    free(state->compressed);
    free(state->key_cache);
    free(state->value_cache);
    free(state->rope_frequencies);
    free(state->rope_cosines);
    free(state->rope_sines);
    free(state->ple_inputs);
    free(state->ple_gate);
    free(state->expert_input);
    free(state->expert_output);
    free(state->router_probabilities);
    free(state->expert_indices);
    free(state->mtp_input);
    free(state->mtp_hidden);
    memset(state, 0, sizeof(*state));
}

/* Rotate adjacent query or key components with standard unscaled LLaMA RoPE. */
static void nya_llm_rope(
    float *vector,
    size_t head_count,
    size_t head_dimension,
    const float *cosines,
    const float *sines
)
{
    size_t head;

    for (head = 0; head < head_count; ++head) {
        size_t component;
        float *head_vector;

        head_vector = vector + head * head_dimension;
        for (component = 0; component < head_dimension; component += 2) {
            float cosine;
            float sine;
            float first;
            float second;

            cosine = cosines[component / 2];
            sine = sines[component / 2];
            first = head_vector[component];
            second = head_vector[component + 1];
            head_vector[component] = first * cosine - second * sine;
            head_vector[component + 1] = first * sine + second * cosine;
        }
    }
}

/* Gemma uses GELU(tanh), including in its PLE branch; LLaMA uses SiLU.
   Keep this choice explicit rather than inferring it from a tensor name. */
static float nya_llm_gelu(float x)
{
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static void nya_llm_gated_activation(float *gate, const float *up, size_t n, int gemma)
{
    for (size_t j = 0; j < n; ++j) {
        float x = gate[j];
        gate[j] = (gemma ? nya_llm_gelu(x) : x / (1.0f + expf(-x))) * up[j];
    }
}

/* Unlike LLaMA's interleaved pairs, Gemma rotates corresponding components in
   the two halves of a head. Large stored frequency factors leave the prescribed
   components effectively unrotated without permuting the shared K/V values. */
static void nya_llm_gemma_rope(float *v, size_t heads, size_t width, const float *co, const float *si)
{
    size_t half = width / 2;
    for (size_t h = 0; h < heads; ++h) {
        float *p = v + h * width;
        for (size_t j = 0; j < half; ++j) {
            float a = p[j], b = p[j + half];
            p[j] = a * co[j] - b * si[j];
            p[j + half] = b * co[j] + a * si[j];
        }
    }
}

static void nya_llm_head_norm(float *v, size_t heads, size_t width, const nya_llm_tensor *w, float eps)
{
    for (size_t h = 0; h < heads; ++h) nya_llm_rms_norm(v + h * width, v + h * width, w, width, eps);
}

/* Slice an expert in the outer dimension. All extents and byte sizes were
   validated at load time. Views borrow storage and never free mapped weights. */
static nya_llm_tensor nya_llm_expert_slice(const nya_llm_tensor *bank, uint32_t expert, uint32_t count)
{
    nya_llm_tensor view = *bank;
    view.data_size = bank->data_size / count;
    view.data = bank->data + (size_t)expert * view.data_size;
    return view;
}

static int nya_llm_experts(const nya_llm_context *c, const nya_llm_layer *w, nya_llm_run_state *s)
{
    size_t d = c->embedding_length, n = c->expert_count, k = c->experts_used, h = w->expert_hidden_length;
    double mass = 0.0;
    /* The router sees the post-attention residual, not the MLP-normalized
       vector. Learned input scale precedes routing; expert scales follow the
       top-k renormalization and must not affect which experts are selected. */
    nya_llm_rms_norm(s->normalized, s->activation, w->router_scale, d, c->norm_epsilon);
    for (size_t j = 0; j < d; ++j) s->normalized[j] /= sqrtf((float)d);
    nya_llm_matvec(c->compute, s->router_probabilities, w->router, s->normalized, d, n);
    if (nya_llm_softmax(s->router_probabilities, n) != 0) return -1;
    for (size_t j = 0, used = 0; j < n; ++j) {
        size_t slot = used;
        if (slot < k) ++used;
        while (slot > 0 && s->router_probabilities[j] > s->router_probabilities[s->expert_indices[slot - 1]]) {
            if (slot < k) s->expert_indices[slot] = s->expert_indices[slot - 1];
            --slot;
        }
        if (slot < k) s->expert_indices[slot] = (uint32_t)j;
    }
    for (size_t j = 0; j < k; ++j) mass += s->router_probabilities[s->expert_indices[j]];
    if (!(mass > 0.0)) return -1;
    nya_llm_rms_norm(s->expert_input, s->activation, w->expert_pre_norm, d, c->norm_epsilon);
    memset(s->expert_output, 0, d * sizeof(float));
    for (size_t j = 0; j < k; ++j) {
        uint32_t id = s->expert_indices[j];
        nya_llm_tensor gate, up, down = nya_llm_expert_slice(w->expert_down, id, c->expert_count);
        float scale = (float)((double)s->router_probabilities[id] / mass) * nya_llm_tensor_value(w->expert_scale, id);
        if (w->expert_gate_up != NULL) {
            gate = nya_llm_expert_slice(w->expert_gate_up, id, c->expert_count);
            up = gate;
            up.data += gate.data_size / 2;
        } else {
            gate = nya_llm_expert_slice(w->expert_gate, id, c->expert_count);
            up = nya_llm_expert_slice(w->expert_up, id, c->expert_count);
        }
        nya_llm_matvec(c->compute, s->feed_forward_gate, &gate, s->expert_input, d, h);
        nya_llm_matvec(c->compute, s->feed_forward_up, &up, s->expert_input, d, h);
        nya_llm_gated_activation(s->feed_forward_gate, s->feed_forward_up, h, 1);
        nya_llm_matvec(c->compute, s->normalized, &down, s->feed_forward_gate, h, d);
        for (size_t v = 0; v < d; ++v) s->expert_output[v] += scale * s->normalized[v];
    }
    nya_llm_rms_norm(s->expert_output, s->expert_output, w->expert_post_norm, d, c->norm_epsilon);
    return 0;
}

/* One causal token step. Gemma's layer-local dimensions are independent of the
   residual width. Shared layers read an earlier layer's cache slice, and local
   attention excludes old positions before the softmax (never after it). */
static int nya_llm_forward_impl(const nya_llm_context *c, nya_llm_run_state *s,
    uint32_t token, size_t position, int compute_logits,
    const nya_llm_context *target, const nya_llm_run_state *target_state, size_t cache_length)
{
    size_t d = c->embedding_length, ple = c->per_layer_embedding_length;
    if (token >= c->tokenizer.vocabulary_size || position >= s->sequence_capacity) return -1;
    for (size_t j = 0; j < s->rope_stride * 2; ++j) {
        float angle = (float)position * s->rope_frequencies[j];
        s->rope_cosines[j] = cosf(angle);
        s->rope_sines[j] = sinf(angle);
    }
    if (c->is_assistant) {
        if (target == NULL || target_state == NULL || cache_length == 0 || cache_length > target_state->sequence_capacity) return -1;
        /* MTP input concatenates the TARGET's scaled token embedding and the
           previous target/recurrent hidden state, then projects to draft width.
           The assistant's own embedding matrix is used as its vocabulary head. */
        size_t backbone = c->backbone_length;
        nya_llm_copy_row(s->mtp_input, target->token_embedding, token, backbone);
        for (size_t j = 0; j < backbone; ++j) s->mtp_input[j] *= sqrtf((float)backbone);
        memcpy(s->mtp_input + backbone, s->mtp_hidden, backbone * sizeof(float));
        nya_llm_matvec(c->compute, s->activation, c->nextn_pre, s->mtp_input, backbone * 2, d);
    } else if (s->embedded_input != NULL) {
        memcpy(s->activation, s->embedded_input, d * sizeof(float));
    } else {
        nya_llm_copy_row(s->activation, c->token_embedding, token, d);
        if (c->is_gemma) for (size_t j = 0; j < d; ++j) s->activation[j] *= sqrtf((float)d);
    }
    if (ple != 0) {
        size_t packed = ple * c->block_count;
        nya_llm_matvec(c->compute, s->ple_inputs, c->ple_projection, s->activation, d, packed);
        for (size_t j = 0; j < packed; ++j) s->ple_inputs[j] /= sqrtf((float)d);
        for (size_t layer = 0; layer < c->block_count; ++layer) {
            float *v = s->ple_inputs + layer * ple;
            nya_llm_rms_norm(v, v, c->ple_norm, ple, c->norm_epsilon);
            for (size_t j = 0; j < ple; ++j) {
                float identity = nya_llm_tensor_value(c->ple_embedding, (size_t)token * packed + layer * ple + j);
                v[j] = (v[j] + identity * sqrtf((float)ple)) * 0.7071067811865475f;
            }
        }
    }
    if (s->layer_input != NULL) memcpy(s->activation, s->layer_input, d * sizeof(float));
    size_t layer_end = s->layer_end == 0 ? c->block_count : s->layer_end;
    for (size_t layer = s->layer_begin; layer < layer_end; ++layer) {
        if (nya_llm_cancelled(s->stream)) return -1;
        const nya_llm_layer *w = &c->layers[layer];
        size_t hd = w->head_dimension, heads = w->head_count, kv_heads = w->kv_head_count;
        size_t qdim = heads * hd, kvdim = kv_heads * hd, h = w->hidden_length;
        /* An MTP query always borrows its target's storage, including the
           effective codec and the frozen upper bound of the target prefix. */
        const nya_llm_run_state *owner = c->is_assistant ? target_state : s;
        size_t source = c->is_assistant ? s->mtp_sources[layer] : w->kv_source;
        const nya_llm_layer *source_layer = c->is_assistant ? &target->layers[source] : w;
        fy_pages *pages = owner->pages ? owner->pages[source] : NULL;
        nya_kv_layer *cache = owner->compressed ? &owner->compressed[source] : NULL;
        size_t row = cache && !owner->kv->turbo_bits ? nya_llm_kv_row_bytes(owner->kv->type, hd) : 0;
        size_t offset = pages ? 0 : source_layer->cache_offset * (cache ? 1 : owner->sequence_capacity);
        float *read_keys = owner->key_cache + offset, *read_values = owner->value_cache + offset;
        size_t attention_end = position;
        if (w->sliding_window != 0 && s->attention_extent > position) attention_end = s->attention_extent;
        if (c->is_assistant) attention_end = cache_length - 1;
        size_t rope_offset = w->sliding_window != 0 ? s->rope_stride : 0;
        const float *co = s->rope_cosines + rope_offset, *si = s->rope_sines + rope_offset;
        /* Do not even form out-of-bounds pointers into the assistant's empty
           KV allocation: pointer arithmetic beyond an object is itself UB. */
        float *key = c->is_assistant || pages ? NULL : read_keys + (cache ? 0 : position * kvdim);
        float *value = c->is_assistant || pages ? NULL : read_values + (cache ? 0 : position * kvdim);
        /* Gemma's vision overlay extends the causal upper boundary to the end
           of this image; the local window supplies only the lower boundary.
           MTP instead reads the final window of its fixed borrowed prefix. */
        size_t window_anchor = c->is_assistant ? attention_end : position;
        size_t first = w->sliding_window != 0 && window_anchor >= w->sliding_window ? window_anchor - w->sliding_window + 1 : 0;
        if (first > attention_end) return -1;
        size_t length = attention_end - first + 1;
        nya_llm_rms_norm(s->normalized, s->activation, w->attention_norm, d, c->norm_epsilon);
        nya_llm_matvec(c->compute, s->query, w->query, s->normalized, d, qdim);
        if (c->is_gemma) nya_llm_head_norm(s->query, heads, hd, w->query_norm, c->norm_epsilon);
        if (w->kv_source == layer) {
            /* A rejected speculative suffix is unreachable before its first
               replacement projection. Sharing layers borrow the owner's rows. */
            if (pages && ((fy_pages_length(pages) != position &&
                fy_pages_rewind(pages, (uint32_t)position)) || fy_pages_append(pages, &key, &value))) return -1;
            nya_llm_matvec(c->compute, key, w->key, s->normalized, d, kvdim);
            if (w->value != NULL) nya_llm_matvec(c->compute, value, w->value, s->normalized, d, kvdim);
            else memcpy(value, key, kvdim * sizeof(float));
            if (c->is_gemma) {
                nya_llm_head_norm(key, kv_heads, hd, w->key_norm, c->norm_epsilon);
                nya_llm_head_norm(value, kv_heads, hd, NULL, c->norm_epsilon);
                nya_llm_gemma_rope(key, kv_heads, hd, co, si);
            } else nya_llm_rope(key, kv_heads, hd, co, si);
        }
        if (cache && w->kv_source == layer) {
            if (owner->kv->turbo_bits) {
                if (nya_turboquant_store(cache->turbo, position, key, value)) return -1;
            } else {
                for (size_t head = 0; head < kv_heads; ++head) {
                    unsigned char *p = cache->rows + (position * kv_heads + head) * 2 * row;
                    if (nya_llm_kv_pack(owner->kv->type, hd, key + head * hd, p) ||
                        nya_llm_kv_pack(owner->kv->type, hd, value + head * hd, p + row)) return -1;
                }
            }
        }
        if (s->prepare_kv_only) continue;
        if (c->is_gemma) nya_llm_gemma_rope(s->query, heads, hd, co, si);
        else nya_llm_rope(s->query, heads, hd, co, si);
        nya_compute_attention attention = {s->query,read_keys,read_values,s->normalized,1,heads,kv_heads,hd,
            s->sequence_capacity,attention_end,w->sliding_window,c->is_gemma ? 1 : 1/sqrtf((float)hd)};
        /* Multimodal bidirectional spans and borrowed MTP prefixes have
           different window anchors from the causal backend descriptor. */
        int attention_ready = !pages && !cache && !s->reference_only && !c->is_assistant && attention_end == position &&
            !nya_compute_attention_f32(c->compute,&attention);
        if (pages) {
            if (fy_pages_attention(pages, (uint32_t)first, (uint32_t)(attention_end + 1),
                s->query, s->normalized, w->head_count, attention.scale)) return -1;
            s->paged_calls += heads;
            if (hd == 256) s->paged_256 += heads;
            if (hd == 512) s->paged_512 += heads;
            attention_ready = 1;
        }
        if(c->is_assistant && target_state->device_plan) {
            if(nya_compute_plan_borrow_attention(target_state->device_plan,s->mtp_sources[layer],cache_length,
                s->query,heads,w->sliding_window,s->normalized,qdim)) return -1;
            attention_ready=1;
        }
        if (cache && owner->kv->turbo_bits) {
            if (nya_turboquant_attention(cache->turbo, s->query, heads, attention_end,
                    length, attention.scale, s->normalized)) return -1;
            attention_ready=1;
        }
        if (!attention_ready)
        for (size_t head = 0; head < heads; ++head) {
            const float *query = s->query + head * hd;
            size_t kv_head = head / (heads / kv_heads);
            float *out = s->normalized + head * hd;
            float attention_scale = c->is_gemma ? 1.0f : 1.0f / sqrtf((float)hd);
            for (size_t t = first; t <= attention_end; ++t) {
                /* Decode just one head into the now reusable projection
                   scratch. No historical F32 mirror is allocated. */
                const float *k = read_keys;
                if (cache) nya_llm_kv_unpack(owner->kv->type, hd,
                    cache->rows + (t * kv_heads + kv_head) * 2 * row, read_keys);
                else k += t * kvdim + kv_head * hd;
                float score = 0.0f;
                for (size_t j = 0; j < hd; ++j) score += query[j] * k[j];
                s->attention[t - first] = score * attention_scale;
            }
            if (nya_llm_softmax(s->attention, length) != 0) return -1;
            memset(out, 0, hd * sizeof(float));
            for (size_t t = first; t <= attention_end; ++t) {
                const float *v = read_values;
                if (cache) nya_llm_kv_unpack(owner->kv->type, hd,
                    cache->rows + (t * kv_heads + kv_head) * 2 * row + row, read_values);
                else v += t * kvdim + kv_head * hd;
                float score = s->attention[t - first];
                for (size_t j = 0; j < hd; ++j) out[j] += score * v[j];
            }
        }
        nya_llm_matvec(c->compute, s->residual, w->attention_output, s->normalized, qdim, d);
        if (c->is_gemma) nya_llm_rms_norm(s->residual, s->residual, w->attention_post_norm, d, c->norm_epsilon);
        for (size_t j = 0; j < d; ++j) s->activation[j] += s->residual[j];
        nya_llm_rms_norm(s->normalized, s->activation, w->feed_forward_norm, d, c->norm_epsilon);
        nya_compute_ffn ffn={w->feed_forward_gate->data,w->feed_forward_up->data,w->feed_forward_down->data,
            w->feed_forward_gate->data_size,w->feed_forward_up->data_size,w->feed_forward_down->data_size,
            d,h,w->feed_forward_gate->type,w->feed_forward_up->type,w->feed_forward_down->type,
            (unsigned)(c->is_gemma!=0),s->normalized,s->residual,0};
        if (s->decoding && s->decode_ffn && layer >= c->block_count - s->ffn_layers) {
            ffn.offload=1;
            if (nya_compute_ffn_f32(s->decode_ffn,&ffn)) return -1;
            ++s->ffn_calls;
        } else if(!c->is_assistant || nya_compute_ffn_f32(c->compute,&ffn)) {
            nya_llm_matvec(c->compute, s->feed_forward_gate, w->feed_forward_gate, s->normalized, d, h);
            nya_llm_matvec(c->compute, s->feed_forward_up, w->feed_forward_up, s->normalized, d, h);
            nya_llm_gated_activation(s->feed_forward_gate, s->feed_forward_up, h, c->is_gemma);
            nya_llm_matvec(c->compute, s->residual, w->feed_forward_down, s->feed_forward_gate, h, d);
        }
        if (c->expert_count != 0) {
            nya_llm_rms_norm(s->residual, s->residual, w->shared_post_norm, d, c->norm_epsilon);
            if (nya_llm_experts(c, w, s) != 0) return -1;
            for (size_t j = 0; j < d; ++j) s->residual[j] += s->expert_output[j];
        }
        if (c->is_gemma) nya_llm_rms_norm(s->residual, s->residual, w->ffn_post_norm, d, c->norm_epsilon);
        for (size_t j = 0; j < d; ++j) s->activation[j] += s->residual[j];
        if (ple != 0) {
            nya_llm_matvec(c->compute, s->ple_gate, w->ple_gate, s->activation, d, ple);
            for (size_t j = 0; j < ple; ++j) s->ple_gate[j] = nya_llm_gelu(s->ple_gate[j]) * s->ple_inputs[layer * ple + j];
            nya_llm_matvec(c->compute, s->residual, w->ple_projection, s->ple_gate, ple, d);
            nya_llm_rms_norm(s->residual, s->residual, w->ple_norm, d, c->norm_epsilon);
            for (size_t j = 0; j < d; ++j) s->activation[j] += s->residual[j];
        }
        if (w->output_scale != NULL) {
            float scale = nya_llm_tensor_value(w->output_scale, 0);
            for (size_t j = 0; j < d; ++j) s->activation[j] *= scale;
        }
    }
    /* Prompt positions only need caches. Keep the full vocabulary projection
       out of prefill until a sampling/verification position requests it. */
    if (!compute_logits) return 0;
    nya_llm_rms_norm(s->normalized, s->activation, c->output_norm, d, c->norm_epsilon);
    nya_llm_matvec(c->compute, s->logits, c->output, s->normalized, d, c->tokenizer.vocabulary_size);
    if (c->is_assistant) nya_llm_matvec(c->compute, s->mtp_hidden, c->nextn_post, s->normalized, d, c->backbone_length);
    if (c->final_logit_softcap > 0.0f) {
        float cap = c->final_logit_softcap;
        for (size_t j = 0; j < c->tokenizer.vocabulary_size; ++j) s->logits[j] = cap * tanhf(s->logits[j] / cap);
    }
    /* Reject non-finite model results before the checked suppression list is
       allowed to introduce negative infinity for intentionally masked tokens. */
    for (size_t j = 0; j < c->tokenizer.vocabulary_size; ++j) if (!isfinite(s->logits[j])) return -1;
    for (size_t j = 0; j < c->tokenizer.suppressed_count; ++j) s->logits[c->tokenizer.suppressed_tokens[j]] = -INFINITY;
    return 0;
}

static int nya_llm_device_prefill(const nya_llm_context *c, nya_llm_run_state *s,
    const uint32_t *tokens, size_t count, size_t position)
{
    if (position > s->sequence_capacity || count > s->sequence_capacity - position) return -1;
    memcpy(s->device_tokens + position, tokens, count * sizeof(*tokens));
    if (nya_compute_plan_prefill(s->device_plan, tokens, count, position, s->logits) == 0) return 0;
    nya_compute_plan_free(s->device_plan); s->device_plan = NULL; s->reference_only = 1;
    nya_llm_context cpu = *c; cpu.compute = NULL;
    if (nya_plan_admit(&cpu,s->sequence_capacity,NULL,0)) return -1;
    for (size_t i = 0; i < position + count; ++i)
        if (nya_llm_forward_impl(&cpu, s, s->device_tokens[i], i, i + 1 == position + count, NULL, NULL, 0)) return -1;
    return 0;
}

static int nya_llm_forward(const nya_llm_context *c, nya_llm_run_state *s,
    uint32_t token, size_t position, int compute_logits)
{
    if (nya_llm_cancelled(s->stream)) return -1;
    if (s->device_plan != NULL) {
        if (position >= s->sequence_capacity) return -1;
        s->device_tokens[position] = token;
        if (nya_compute_plan_token(s->device_plan, token, position, compute_logits, s->logits) == 0) return 0;
        /* No partial device output becomes a CPU cache entry. Recompute every
           accepted token so the reference cache is complete before continuing. */
        nya_compute_plan_free(s->device_plan); s->device_plan = NULL; s->reference_only = 1;
        nya_llm_context cpu = *c; cpu.compute = NULL;
        if (nya_plan_admit(&cpu,s->sequence_capacity,NULL,0)) return -1;
        for (size_t i = 0; i <= position; ++i)
            if (nya_llm_forward_impl(&cpu, s, s->device_tokens[i], i, i == position && compute_logits, NULL, NULL, 0) != 0) return -1;
        return 0;
    }
    if (s->reference_only) { nya_llm_context cpu = *c; cpu.compute = NULL;
        return nya_llm_forward_impl(&cpu, s, token, position, compute_logits, NULL, NULL, 0); }
    return nya_llm_forward_impl(c, s, token, position, compute_logits, NULL, NULL, 0);
}

/* Multimodal prefill traverses layers before positions. Every source layer
   first prepares the complete prompt KV slice, allowing an image token to read
   later tokens of that SAME image in local attention. Full attention remains
   causal. Two activation matrices suffice: immutable input embeddings for PLE,
   and the current residual for each position. Cache slices retain their normal
   decode layout, so subsequent generation uses the ordinary one-token kernel. */
#include "llm_cpu_prefill.inc"

static int nya_llm_prefill(const nya_llm_context *c, nya_llm_run_state *s,
    const uint32_t *tokens, size_t count, const nya_generation_request *r,
    char *error, size_t capacity)
{
    float *initial = NULL, *hidden = NULL;
    size_t *image_end = NULL;
    unsigned char *soft = NULL;
    size_t elements, bytes, previous_end = 0, d = c->embedding_length;
    int result = -1;
    const char *failure = "invalid multimodal prompt spans";
    if (nya_llm_cancelled(s->stream)) return -1;
    if (r->soft_token_spans == 0) {
        if (s->device_plan != NULL) return nya_llm_device_prefill(c, s, tokens, count, 0);
        int batched = nya_llm_cpu_prefill(c, s, tokens, count, 0, NULL);
        if (batched != 1) return batched;
        for (size_t i = 0; i < count; ++i) if (nya_llm_forward(c, s, tokens[i], i, i + 1 == count) != 0) return -1;
        return 0;
    }
    if (s->pages) {
        nya_llm_cpu_error(error, capacity, "Multimodal prompts require non-paged KV"); return -1;
    }
    /* Vision overlays need future image KV entries and remain on the validated
       layer-first path until the device planner supports that attention mask. */
    nya_compute_plan_free(s->device_plan); s->device_plan = NULL;
    if (!c->is_gemma || c->is_assistant || r->soft_tokens == NULL || r->soft_token_spans > count) goto cleanup;
    for (size_t i = 0; i < r->soft_token_spans; ++i) {
        const nya_generation_soft_tokens *span = &r->soft_tokens[i];
        if (span->count == 0 || span->position < previous_end || span->position >= count ||
            span->count > count - span->position || span->embedding_length != d || span->embeddings == NULL ||
            span->count > SIZE_MAX / d || span->embedding_count != span->count * d ||
            (span->vision != 0 && span->vision != 1)) goto cleanup;
        for (size_t j = 0; j < span->embedding_count; ++j) if (!isfinite(span->embeddings[j])) goto cleanup;
        previous_end = span->position + span->count;
    }
    failure = "multimodal prefill allocation failed";
    if (nya_llm_cpu_product(count, d, &elements) != 0 || nya_llm_cpu_product(elements, sizeof(float), &bytes) != 0 ||
        count > SIZE_MAX / sizeof(size_t)) goto cleanup;
    initial = (float *)malloc(bytes); hidden = (float *)malloc(bytes);
    image_end = (size_t *)calloc(count, sizeof(size_t)); soft = (unsigned char *)calloc(count, 1);
    if (initial == NULL || hidden == NULL || image_end == NULL || soft == NULL) goto cleanup;
    for (size_t i = 0; i < count; ++i) {
        nya_llm_copy_row(initial + i * d, c->token_embedding, tokens[i], d);
        for (size_t j = 0; j < d; ++j) initial[i * d + j] *= sqrtf((float)d);
    }
    for (size_t i = 0; i < r->soft_token_spans; ++i) {
        const nya_generation_soft_tokens *span = &r->soft_tokens[i];
        memcpy(initial + span->position * d, span->embeddings, span->embedding_count * sizeof(float));
        for (size_t j = span->position; j < span->position + span->count; ++j) {
            soft[j] = 1;
            if (span->vision) image_end[j] = span->position + span->count - 1;
        }
    }
    memcpy(hidden, initial, bytes);
    failure = "multimodal transformer produced an invalid value";
    for (size_t layer = 0; layer < c->block_count; ++layer) {
        s->layer_begin = layer; s->layer_end = layer + 1;
        for (int phase = 0; phase < 2; ++phase) {
            if (phase == 0 && c->layers[layer].kv_source != layer) continue;
            s->prepare_kv_only = phase == 0;
            for (size_t i = 0; i < count; ++i) {
                s->embedded_input = initial + i * d; s->layer_input = hidden + i * d;
                s->attention_extent = image_end[i];
                /* Published Gemma PLE looks up PAD (ID 0) at soft positions. */
                if (nya_llm_forward(c, s, soft[i] ? 0 : tokens[i], i,
                    phase == 1 && layer + 1 == c->block_count && i + 1 == count) != 0) goto cleanup;
                if (phase == 1) memcpy(hidden + i * d, s->activation, d * sizeof(float));
            }
        }
    }
    result = 0;
cleanup:
    s->embedded_input = NULL; s->layer_input = NULL; s->layer_begin = 0; s->layer_end = 0;
    s->attention_extent = 0; s->prepare_kv_only = 0;
    free(initial); free(hidden); free(image_end); free(soft);
    if (result != 0) nya_llm_cpu_error(error, capacity, "%s", failure);
    return result;
}

/* Produce one deterministic xorshift64* word. */
/* Sessions reuse allocations. Reset changes only the valid prefix: every cache
   position is overwritten before use, so clearing potentially gigabytes of KV
   storage would add bandwidth cost without improving correctness. */
struct nya_llm_session {
    const nya_llm_context *context;
    nya_llm_run_state state;
    size_t position;
    int failed, has_logits;
};

nya_llm_session *nya_llm_session_create(const nya_llm_context *c, size_t capacity,
    char *error, size_t error_capacity)
{
    return nya_llm_session_create_with_kv(c, capacity, NULL, error, error_capacity);
}

nya_llm_session *nya_llm_session_create_with_kv(const nya_llm_context *c, size_t capacity,
    const char *kv_type, char *error, size_t error_capacity)
{
    if (c == NULL || c->is_assistant || capacity == 0 || capacity > c->context_length) return NULL;
    nya_llm_session *s = (nya_llm_session *)calloc(1, sizeof(*s));
    if (s == NULL) return NULL;
    s->context = c;
    nya_generation_request request = {0};
    request.kv_type = kv_type;
    if (nya_llm_state_create(c, kv_type ? &request : NULL, capacity, &s->state, error, error_capacity) != 0) {
        nya_llm_session_free(s); return NULL;
    }
    return s;
}

void nya_llm_session_free(nya_llm_session *s)
{
    if (s != NULL) { nya_llm_state_free(&s->state); free(s); }
}

static int nya_llm_pages_rewind(nya_llm_run_state *s, uint32_t position)
{
    /* Check all windows before mutating any layer. */
    for (uint32_t i = 0; i < s->page_layers; ++i)
        if (s->pages[i] && !fy_pages_can_rewind(s->pages[i], position)) return -1;
    for (uint32_t i = 0; i < s->page_layers; ++i)
        if (s->pages[i]) fy_pages_rewind(s->pages[i], position);
    return 0;
}

int nya_llm_session_rewind(nya_llm_session *s,size_t position)
{
    if(!s || s->failed || position>s->position) return -1;
    if(position==s->position) return 0;
    if(s->state.device_plan && nya_compute_plan_rewind(s->state.device_plan,position)) return -1;
    if (nya_llm_pages_rewind(&s->state, (uint32_t)position)) return -1;
    s->position=position;s->has_logits=0;return 0;
}

void nya_llm_session_reset(nya_llm_session *s)
{
    if (s != NULL) {
        for (uint32_t i = 0; i < s->state.page_layers; ++i)
            if (s->state.pages[i]) fy_pages_rewind(s->state.pages[i], 0);
        s->position = 0; s->failed = 0; s->has_logits = 0;
    }
}

int nya_llm_session_run(nya_llm_session *s, const uint32_t *tokens, size_t count, int each)
{
    if (s == NULL || s->failed || tokens == NULL || count == 0 ||
        count > s->state.sequence_capacity - s->position) return -1;
    /* Validate the complete input before mutating any prefix. */
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] >= s->context->tokenizer.vocabulary_size) return -1;
    s->state.decoding = each;
    if (!each && s->state.device_plan != NULL) {
        if (nya_llm_device_prefill(s->context, &s->state, tokens, count, s->position)) {
            s->failed = 1; s->has_logits = 0; return -1;
        }
        s->position += count; s->has_logits = 1; return 0;
    }
    if (!each) {
        int batched = nya_llm_cpu_prefill(s->context, &s->state, tokens, count, s->position, NULL);
        if (batched != 1) {
            if (batched) { s->failed = 1; s->has_logits = 0; return -1; }
            s->position += count; s->has_logits = 1; return 0;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (nya_llm_forward(s->context, &s->state, tokens[i], s->position, each || i + 1 == count) != 0) {
            s->failed = 1; s->has_logits = 0; return -1;
        }
        ++s->position;
    }
    s->has_logits = 1;
    return 0;
}

int nya_llm_session_verify(nya_llm_session *s,const uint32_t *tokens,
    size_t count,float *output,size_t elements)
{
    if(!s || s->failed || !tokens || !output || !count ||
       count>s->state.sequence_capacity-s->position) return -1;
    size_t vocabulary=s->context->tokenizer.vocabulary_size;
    if(!vocabulary || count>SIZE_MAX/vocabulary || count*vocabulary>SIZE_MAX/sizeof(float) ||
       elements<count*vocabulary) return -1;
    for(size_t i=0;i<count;++i) if(tokens[i]>=vocabulary) return -1;
    if (s->state.paged_verify && count > 1 && count <= 32) {
        if (nya_llm_cpu_prefill(s->context, &s->state, tokens, count, s->position, output)) {
            s->failed = 1; s->has_logits = 0; return -1;
        }
        memcpy(s->state.logits, output+(count-1)*vocabulary, vocabulary*sizeof(float));
        s->position += count; s->has_logits = 1; return 0;
    }
    if(nya_compute_plan_can_verify(s->state.device_plan)) {
        memcpy(s->state.device_tokens+s->position,tokens,count*sizeof(*tokens));
        if(nya_compute_plan_verify(s->state.device_plan,tokens,count,s->position,output,elements)) {
            nya_compute_plan_free(s->state.device_plan);s->state.device_plan=NULL;
            s->state.reference_only=1;s->failed=1;s->has_logits=0;return -1;
        }
        memcpy(s->state.logits,output+(count-1)*vocabulary,vocabulary*sizeof(float));
        s->position+=count;s->has_logits=1;return 0;
    }
    for(size_t i=0;i<count;++i) {
        if(nya_llm_session_run(s,tokens+i,1,1)) return -1;
        memcpy(output+i*vocabulary,s->state.logits,vocabulary*sizeof(float));
    }
    return 0;
}

int nya_llm_session_hidden(nya_llm_session *s,float *out,size_t elements)
{
    if(!s || s->failed || !s->has_logits || !out || elements!=s->context->embedding_length)return -1;
    if(s->state.device_plan) {
        int result=nya_compute_plan_hidden(s->state.device_plan,out,elements);
        if(result) {s->failed=1;s->has_logits=0;}
        return result;
    }
    memcpy(out,s->state.normalized,elements*sizeof(float));return 0;
}

size_t nya_llm_session_depth(const nya_llm_session *s)
{
    return s && !s->failed ? s->position : 0;
}

const float *nya_llm_session_logits(const nya_llm_session *s)
{
    return s != NULL && s->has_logits && !s->failed ? s->state.logits : NULL;
}

static const char *nya_llm_kv_type(const nya_llm_run_state *s)
{
    return s->kv->name;
}
const char *nya_llm_session_kv_type(const nya_llm_session *s)
{
    return s ? nya_llm_kv_type(&s->state) : "unavailable";
}
static const char *nya_llm_execution(const nya_llm_context *c, const nya_llm_run_state *s)
{
    if (s->ffn_calls) return s->pages ? "cpu-paged-cuda-ffn" : "cpu-cuda-ffn";
    if (s->pages) return "cpu-paged";
    if (s->compressed) return s->kv->turbo_bits ? "cpu-turboquant-reference" : "cpu-packed-kv";
    if (s->device_plan) return "resident";
    if (s->reference_only || !nya_compute_capabilities(c->compute)) return "cpu-reference";
    if (!strcmp(nya_compute_name(c->compute), "cpu")) return "cpu-optimized";
    return nya_compute_capabilities(c->compute) & NYA_COMPUTE_MATMUL ? "gpu-assisted" : "gpu-matvec";
}
const char *nya_llm_session_execution(const nya_llm_session *s)
{
    /* Benchmark labels describe the configured decode path even before
       the first token. Per-request telemetry reports actual calls. */
    if (s && s->state.decode_ffn) return s->state.pages ? "cpu-paged-cuda-ffn" : "cpu-cuda-ffn";
    return s ? nya_llm_execution(s->context, &s->state) : "unavailable";
}
void nya_llm_session_stats(const nya_llm_session *s, nya_compute_stats *stats)
{
    nya_compute_plan_stats(s == NULL ? NULL : s->state.device_plan, stats);
    if (s != NULL && stats != NULL && s->state.device_plan == NULL) {
        nya_compute_context_stats(s->context->compute,stats);
        stats->prefill_batch = s->state.prefill_batch;
        stats->page_size = s->state.page_size;
        stats->paged_kv_bytes = s->state.paged_kv_bytes;
        stats->paged_attention_calls = s->state.paged_calls;
        stats->paged_attention_256 = s->state.paged_256;
        stats->paged_attention_512 = s->state.paged_512;
        if (s->state.ffn_calls) stats->weights_bytes = (size_t)s->state.ffn_bytes;
        stats->decode_ffn_calls = s->state.ffn_calls;
        if (s->state.compressed) stats->kv_bytes = s->state.compressed_bytes;
    }
}

int nya_llm_session_read_kv(nya_llm_session *s, size_t layer, size_t position,
    size_t count, float *keys, float *values, size_t elements)
{
    if (!s || s->failed || !keys || !values || !count || layer >= s->context->block_count ||
        position > s->position || count > s->position-position) return -1;
    const nya_llm_layer *w = &s->context->layers[layer];
    size_t width = w->head_dimension * w->kv_head_count;
    if (!width || count > SIZE_MAX/width || elements != count*width || elements > SIZE_MAX/sizeof(float)) return -1;
    if (s->state.device_plan) return nya_compute_plan_read_kv(s->state.device_plan,layer,position,count,keys,values,elements);
    if (s->state.pages) return fy_pages_read(s->state.pages[w->kv_source],
        (uint32_t)position, (uint32_t)count, keys, values, elements);
    if (s->state.compressed) {
        nya_kv_layer *cache = &s->state.compressed[w->kv_source];
        if (s->state.kv->turbo_bits) {
            for (size_t i = 0; i < count; ++i)
                if (nya_turboquant_read(cache->turbo, position+i, keys+i*width, values+i*width)) return -1;
        } else {
            size_t hd = w->head_dimension, row = nya_llm_kv_row_bytes(s->state.kv->type, hd);
            for (size_t i = 0; i < count * w->kv_head_count; ++i) {
                const unsigned char *p = cache->rows + (position * w->kv_head_count + i) * 2 * row;
                nya_llm_kv_unpack(s->state.kv->type, hd, p, keys + i*hd);
                nya_llm_kv_unpack(s->state.kv->type, hd, p + row, values + i*hd);
            }
        }
        return 0;
    }
    size_t offset = w->cache_offset*s->state.sequence_capacity+position*width;
    memcpy(keys,s->state.key_cache+offset,elements*sizeof(float));
    memcpy(values,s->state.value_cache+offset,elements*sizeof(float));
    return 0;
}

static uint32_t nya_llm_random_u32(uint64_t *state)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (uint32_t)((*state * UINT64_C(0x2545F4914F6CDD1D)) >> 32);
}

/* Convert one random word into a float in the half-open unit interval. */
static float nya_llm_random_float(uint64_t *state)
{
    return (float)(nya_llm_random_u32(state) >> 8) / 16777216.0f;
}

/* Sort candidates in descending probability with token ID as a stable tie break. */
static int nya_llm_probability_compare(const void *left, const void *right)
{
    const nya_llm_probability *left_probability;
    const nya_llm_probability *right_probability;

    left_probability = (const nya_llm_probability *)left;
    right_probability = (const nya_llm_probability *)right;
    if (left_probability->probability > right_probability->probability) return -1;
    if (left_probability->probability < right_probability->probability) return 1;
    if (left_probability->token < right_probability->token) return -1;
    if (left_probability->token > right_probability->token) return 1;
    return 0;
}

/* Keep the least desirable retained candidate at the heap root. The same
   probability/token ordering is used by the heap and the final sort, making
   equal-probability top-k selection deterministic across C library versions. */
static void nya_llm_candidate_sift(nya_llm_probability *items, size_t count, size_t parent)
{
    for (;;) {
        size_t child = parent * 2 + 1;
        nya_llm_probability temporary;
        if (child >= count) return;
        if (child + 1 < count && nya_llm_probability_compare(&items[child + 1], &items[child]) > 0) child += 1;
        if (nya_llm_probability_compare(&items[parent], &items[child]) >= 0) return;
        temporary = items[parent];
        items[parent] = items[child];
        items[child] = temporary;
        parent = child;
    }
}

/* Build the actual sampling distribution after temperature, top-k and top-p.
   Selection on raw logits is equivalent to selection after softmax. It avoids
   evaluating exp for every vocabulary entry when only a small top-k is kept.
   Dense probabilities are needed by speculative rejection/residual sampling. */
static int nya_llm_distribution(float *logits, size_t vocabulary, float temperature,
    float top_p, size_t top_k, nya_llm_probability *candidates, size_t *count)
{
    size_t kept = top_k == 0 || top_k > vocabulary ? vocabulary : top_k;
    double mass = 0.0, cumulative = 0.0;
    float maximum;
    if (vocabulary == 0 || candidates == NULL || !(temperature > 0.0f)) return -1;
    for (size_t j = 0; j < vocabulary; ++j) if (isnan(logits[j]) || logits[j] == INFINITY) return -1;
    for (size_t j = 0; j < kept; ++j) {
        candidates[j].probability = logits[j];
        candidates[j].token = (uint32_t)j;
    }
    if (kept < vocabulary) {
        for (size_t j = kept / 2; j > 0; --j) nya_llm_candidate_sift(candidates, kept, j - 1);
        for (size_t j = kept; j < vocabulary; ++j) {
            nya_llm_probability candidate = {logits[j], (uint32_t)j};
            if (nya_llm_probability_compare(&candidate, &candidates[0]) < 0) {
                candidates[0] = candidate;
                nya_llm_candidate_sift(candidates, kept, 0);
            }
        }
    }
    qsort(candidates, kept, sizeof(*candidates), nya_llm_probability_compare);
    maximum = candidates[0].probability;
    if (!isfinite(maximum)) return -1;
    for (size_t j = 0; j < kept; ++j) {
        candidates[j].probability = expf((candidates[j].probability - maximum) / temperature);
        mass += candidates[j].probability;
    }
    for (size_t j = 0; j < kept; ++j) {
        cumulative += candidates[j].probability;
        if (cumulative >= (double)top_p * mass) { kept = j + 1; break; }
    }
    if (!(cumulative > 0.0) || !isfinite(cumulative)) return -1;
    memset(logits, 0, vocabulary * sizeof(float));
    for (size_t j = 0; j < kept; ++j) {
        candidates[j].probability = (float)((double)candidates[j].probability / cumulative);
        logits[candidates[j].token] = candidates[j].probability;
    }
    *count = kept;
    return 0;
}

static int nya_llm_sample(float *logits, size_t vocabulary, float temperature, float top_p,
    size_t top_k, uint64_t *rng, nya_llm_probability *candidates, uint32_t *token)
{
    size_t count;
    double cumulative = 0.0, target;
    if (vocabulary == 0) return -1;
    if (temperature == 0.0f) {
        size_t best = 0;
        for (size_t j = 0; j < vocabulary; ++j) {
            if (isnan(logits[j]) || logits[j] == INFINITY) return -1;
            if (logits[j] > logits[best]) best = j;
        }
        if (!isfinite(logits[best])) return -1;
        *token = (uint32_t)best;
        return 0;
    }
    if (nya_llm_distribution(logits, vocabulary, temperature, top_p, top_k, candidates, &count) != 0) return -1;
    target = nya_llm_random_float(rng);
    for (size_t j = 0; j < count; ++j) {
        cumulative += candidates[j].probability;
        if (target < cumulative) { *token = candidates[j].token; return 0; }
    }
    *token = candidates[count - 1].token;
    return 0;
}

/* Draw from a dense nonnegative vector. Accumulate in double and fall back to
   the last positive entry, never a zero-mass tail, after rounding at the CDF. */
static int nya_llm_draw(const float *probabilities, size_t n, uint64_t *rng, uint32_t *token)
{
    double mass = 0.0, cdf = 0.0, target;
    size_t last = 0;
    for (size_t j = 0; j < n; ++j) {
        if (probabilities[j] < 0.0f || !isfinite(probabilities[j])) return -1;
        mass += probabilities[j];
        if (probabilities[j] > 0.0f) last = j;
    }
    if (!(mass > 0.0)) return -1;
    target = (double)nya_llm_random_float(rng) * mass;
    for (size_t j = 0; j < n; ++j) {
        cdf += probabilities[j];
        if (target < cdf) { *token = (uint32_t)j; return 0; }
    }
    *token = (uint32_t)last;
    return 0;
}

/* Opt-in wall time for the complete decode loop, including sampling, host
   assistant work and transfers. Prefill and teardown are excluded. The first
   output uses prefill logits, so this is not the fixed-token bench contract. */
static void nya_llm_decode_profile(const char *mode, double start, size_t prompt, size_t generated)
{
    double end = nya_runtime_monotonic_seconds();
    fprintf(stderr, "Generation profile: mode=%s prompt=%zu generated=%zu decode_loop_ms=%.6f\n",
        mode, prompt, generated, end >= start ? (end - start) * 1000.0 : 0.0);
    /* Preserve the historical duration line. These endpoints use the same
       clock reads, allowing external activity evidence to bracket decode only. */
#ifdef _WIN32
    const char *clock = "qpc";
#else
    const char *clock = "monotonic";
#endif
    int valid = isfinite(start) && isfinite(end) && start > 0 && end > start;
    fprintf(stderr, "Generation interval: mode=%s prompt=%zu generated=%zu clock=%s start_seconds=%.9f end_seconds=%.9f valid=%d\n",
        mode, prompt, generated, clock, start, end, valid);
}

static double nya_llm_elapsed_ms(double start, double end)
{
    return start > 0 && end > start ? (end - start) * 1000.0 : 0;
}

/* Start decode timing after the first commit. HTTP streaming includes the
   synchronous writes that follow. This is a diagnostic, not a fixed-ID trial. */
static void nya_llm_measure(const nya_llm_context *c, const nya_llm_run_state *s,
    nya_generation_response *out, double started, double first)
{
    double end = nya_runtime_monotonic_seconds();
    nya_generation_metrics *m = &out->metrics;
    m->ttft_ms = nya_llm_elapsed_ms(started, first);
    m->decode_ms = nya_llm_elapsed_ms(first, end);
    size_t skip = out->stop_reason == NYA_GENERATION_STOP_EOS ? 2 : 1;
    if (out->generated_tokens > skip) m->decode_tokens = out->generated_tokens - skip;
    m->engine = "nya";
    m->execution = nya_llm_execution(c, s);
    m->compute = s->reference_only ? "cpu" : nya_compute_name(c->compute);
    m->kv_type = nya_llm_kv_type(s);
    m->page_size = s->page_size;
    m->paged_attention_calls = s->paged_calls;
    if (s->pages) m->host_kv_bytes = s->paged_kv_bytes;
    else if (s->compressed) m->host_kv_bytes = s->compressed_bytes;
    else m->host_kv_bytes = (uint64_t)c->cache_width * s->sequence_capacity * sizeof(float) * 2;
    nya_compute_stats stats;
    if (s->device_plan) nya_compute_plan_stats(s->device_plan, &stats);
    else nya_compute_context_stats(c->compute, &stats);
    m->device_weights_bytes = stats.weights_bytes;
    if (s->ffn_calls) m->device_weights_bytes = s->ffn_bytes;
    m->gpu_ffn_layers = s->ffn_layers;
    m->gpu_ffn_calls = s->ffn_calls;
    m->device_kv_bytes = stats.kv_bytes;
    m->device_scratch_bytes = stats.scratch_bytes;
}

/* Only the target's committed token reaches this boundary. A rejected draft
   stop token or a stop string inside a proposal must not end generation. */
static int nya_llm_emit(const nya_llm_context *c, const nya_generation_request *r,
    nya_generation_response *out, nya_llm_output *output, uint32_t previous, uint32_t token)
{
    if (nya_llm_cancelled(r->stream)) return -1;
    ++out->generated_tokens;
    if (c->tokenizer.stop_tokens[token]) { out->stop_reason = NYA_GENERATION_STOP_EOS; return 1; }
    if (nya_llm_decode_token(c, previous, token, out->text, r->max_output_bytes + 1, &out->text_length)) return -1;
    int stopped = nya_llm_output_flush(output, out, 0);
    if (out->generated_tokens == 1) output->first_commit = nya_runtime_monotonic_seconds();
    return stopped;
}

/* CPU and Taffy use the same request-local RNG, history and output path. */
void nya_llm_sampler_free(nya_llm_sampler *s)
{
    free(s->counts);
    free(s->candidates);
    memset(s,0,sizeof(*s));
}

int nya_llm_sampler_init(nya_llm_sampler *s, const nya_llm_context *c,
    const nya_generation_request *r, char *error, size_t capacity)
{
    memset(s,0,sizeof(*s));
    if (!isfinite(r->temperature) || r->temperature<0 || r->temperature>5 ||
        !isfinite(r->top_p) || r->top_p<=0 || r->top_p>1 ||
        !isfinite(r->presence_penalty) || fabsf(r->presence_penalty)>2 ||
        !isfinite(r->frequency_penalty) || fabsf(r->frequency_penalty)>2) {
        nya_llm_cpu_error(error,capacity,"invalid sampling options");
        return -1;
    }
    s->rng = r->seed ? r->seed : UINT64_C(0x9E3779B97F4A7C15);
    size_t n = c->tokenizer.vocabulary_size;
    if (r->presence_penalty || r->frequency_penalty) {
        s->counts = calloc(n,sizeof(*s->counts));
        if (!s->counts) goto failed;
    }
    if (r->temperature>0) {
        if (r->top_k && r->top_k<n) n=r->top_k;
        if (n>SIZE_MAX/sizeof(*s->candidates)) goto failed;
        s->candidates = malloc(n*sizeof(*s->candidates));
        if (!s->candidates) goto failed;
    }
    return 0;
failed:
    nya_llm_sampler_free(s);
    nya_llm_cpu_error(error,capacity,"sampling allocation failed");
    return -1;
}

int nya_llm_sampler_commit(nya_llm_sampler *s, const nya_llm_context *c, const nya_generation_request *r,
    nya_generation_response *out, nya_llm_output *output, uint32_t previous, float *logits, uint32_t *next)
{
    size_t n=c->tokenizer.vocabulary_size;
    for (size_t i=0; i<c->tokenizer.suppressed_count; ++i)
        logits[c->tokenizer.suppressed_tokens[i]] = -INFINITY;
    /* Count generated tokens only. Never penalize prompt or template tokens. */
    if (s->counts) for (size_t i=0; i<n; ++i)
        if (s->counts[i]) logits[i] -= r->presence_penalty + r->frequency_penalty * (float)s->counts[i];
    if (nya_llm_sample(logits,n,r->temperature,r->top_p,r->top_k,&s->rng,s->candidates,next)) return -2;
    if (s->counts) ++s->counts[*next];
    return nya_llm_emit(c,r,out,output,previous,*next);
}

/* Run prompt ingestion followed by bounded autoregressive generation. */
int nya_llm_generate(
    const nya_llm_context *context,
    const nya_generation_request *request,
    nya_generation_response *response,
    char *error,
    size_t error_capacity
)
{
    uint32_t *prompt_tokens;
    size_t prompt_count;
    size_t available_tokens;
    size_t generation_limit;
    size_t sequence_capacity;
    nya_llm_run_state state;
    nya_llm_sampler sampler = {0};
    uint32_t token;
    size_t position;
    nya_llm_output output;
    int result;
    int prefilled = 0;
    const char *profile_setting = getenv("NYA_GENERATION_PROFILE");
    int profile = profile_setting && !strcmp(profile_setting, "1");
    double decode_start = 0;

    if (response != NULL) memset(response, 0, sizeof(*response));
    if (context == NULL || request == NULL || response == NULL || request->prompt == NULL || context->is_assistant ||
        request->max_tokens == 0 || request->max_output_bytes == 0 ||
        !isfinite(request->temperature) || !isfinite(request->top_p) ||
        !isfinite(request->presence_penalty) || fabsf(request->presence_penalty) > 2 ||
        !isfinite(request->frequency_penalty) || fabsf(request->frequency_penalty) > 2 ||
        request->temperature < 0.0f || request->temperature > 5.0f ||
        request->top_p <= 0.0f || request->top_p > 1.0f ||
        nya_llm_output_init(&output, request->stream)) {
        nya_llm_cpu_error(error, error_capacity, "invalid generation request");
        return -1;
    }
    memset(response, 0, sizeof(*response));
    prompt_tokens = NULL;
    prompt_count = 0;
    memset(&state, 0, sizeof(state));
    result = -1;

    double started = nya_runtime_monotonic_seconds();
    if (nya_llm_cancelled(request->stream)) goto cleanup;
    if (nya_llm_tokenize(
            context,
            request->prompt,
            &prompt_tokens,
            &prompt_count,
            error,
            error_capacity
        ) != 0) goto cleanup;
    if (prompt_count >= context->context_length) {
        nya_llm_cpu_error(error, error_capacity, "the tokenized prompt fills or exceeds the model context");
        goto cleanup;
    }

    available_tokens = context->context_length - prompt_count;
    generation_limit = request->max_tokens < available_tokens ? request->max_tokens : available_tokens;
    if (generation_limit > SIZE_MAX - prompt_count) {
        nya_llm_cpu_error(error, error_capacity, "generation sequence length overflowed");
        goto cleanup;
    }
    sequence_capacity = prompt_count + generation_limit;
    if (nya_llm_cancelled(request->stream) ||
        nya_llm_state_create(context, request, sequence_capacity, &state, error, error_capacity) != 0) goto cleanup;
    state.stream = request->stream;

    if (nya_llm_sampler_init(&sampler,context,request,error,error_capacity)) goto cleanup;
    if (request->max_output_bytes == SIZE_MAX) {
        nya_llm_cpu_error(error, error_capacity, "generation output size overflowed");
        goto cleanup;
    }
    response->text = (char *)malloc(request->max_output_bytes + 1);
    if (response->text == NULL) {
        nya_llm_cpu_error(error, error_capacity, "generation output allocation failed");
        goto cleanup;
    }
    response->text[0] = '\0';
    response->prompt_tokens = prompt_count;
    response->seed = request->seed;
    response->stop_reason = generation_limit < request->max_tokens ?
        NYA_GENERATION_STOP_CONTEXT : NYA_GENERATION_STOP_LENGTH;

    token = prompt_tokens[0];
    position = 0;

    double prompt_start = nya_runtime_monotonic_seconds();
    if (request->soft_token_spans != 0 || state.pages) {
        if (nya_llm_prefill(context, &state, prompt_tokens, prompt_count, request, error, error_capacity) != 0) goto cleanup;
        position = prompt_count - 1; token = prompt_tokens[position];
        response->target_steps = prompt_count; prefilled = 1;
    }

    while (response->generated_tokens < generation_limit) {
        uint32_t next;

        state.decoding = position >= prompt_count;
        if (!prefilled && nya_llm_forward(context, &state, token, position, position + 1 >= prompt_count) != 0) {
            nya_llm_cpu_error(error, error_capacity, "transformer forward pass produced an invalid value");
            goto cleanup;
        }
        if (!prefilled) response->target_steps += 1;
        prefilled = 0;
        if (position + 1 == prompt_count) {
            decode_start = nya_runtime_monotonic_seconds();
            response->metrics.prompt_ms = nya_llm_elapsed_ms(prompt_start, decode_start);
        }

        if (position + 1 < prompt_count) {
            next = prompt_tokens[position + 1];
        } else {
            int stopped = nya_llm_sampler_commit(&sampler,context,request,response,&output,token,state.logits,&next);
            if (stopped == -2) {
                nya_llm_cpu_error(error, error_capacity, "next-token sampling failed");
                goto cleanup;
            }
            if (stopped < 0) {
                nya_llm_cpu_error(error, error_capacity, "generated text exceeded max_output_bytes or UTF-8 delivery failed");
                goto cleanup;
            }
            if (stopped) break;
        }

        token = next;
        position += 1;
    }

    if (nya_llm_output_flush(&output, response, 1) < 0) {
        nya_llm_cpu_error(error, error_capacity, "generated UTF-8 output is incomplete or delivery failed");
        goto cleanup;
    }
    nya_llm_measure(context, &state, response, started, output.first_commit);
    if (profile) nya_llm_decode_profile("ordinary", decode_start, prompt_count, response->generated_tokens);
    result = 0;

cleanup:
    if (result != 0) {
        if (nya_llm_cancelled(request->stream)) nya_llm_cpu_error(error, error_capacity, "generation cancelled");
        free(response->text);
        memset(response, 0, sizeof(*response));
    }
    nya_llm_sampler_free(&sampler);
    nya_llm_state_free(&state);
    free(prompt_tokens);
    return result;
}

/* Matching token text alone is insufficient: the same text can have different
   IDs, pair ranks, normalization, or stop semantics in two model packages. */
static int nya_llm_tokenizers_match(const nya_llm_tokenizer *a, const nya_llm_tokenizer *b, int assistant)
{
    size_t n = a->vocabulary_size;
    if (n != b->vocabulary_size || a->unknown_token != b->unknown_token ||
        a->beginning_token != b->beginning_token || a->end_token != b->end_token ||
        a->add_beginning_token != b->add_beginning_token || a->add_end_token != b->add_end_token ||
        a->add_space_prefix != b->add_space_prefix || a->uses_sentencepiece_space != b->uses_sentencepiece_space ||
        a->uses_merge_ranks != b->uses_merge_ranks || a->merge_count != b->merge_count) return 0;
    for (size_t j = 0; j < n; ++j) {
        /* Some official assistant exports label added pieces (e.g. <|video|>)
           NORMAL while the target labels the identical ID/spelling CONTROL.
           MTP never tokenizes or decodes independently: it consumes the target's
           IDs and hidden states. This classification-only discrepancy is safe;
           byte/unknown/user-defined changes, ID text, ranks and stops stay exact. */
        int same_type = a->types[j] == b->types[j] || (assistant && a->uses_merge_ranks &&
            ((a->types[j] == 1 && b->types[j] == 3) || (a->types[j] == 3 && b->types[j] == 1)));
        if (!same_type || (!a->uses_merge_ranks && a->scores[j] != b->scores[j]) ||
            a->stop_tokens[j] != b->stop_tokens[j] || strcmp(a->pieces[j], b->pieces[j]) != 0) return 0;
    }
    for (size_t j = 0; j < a->merge_count; ++j) {
        if (a->merges[j].rank != b->merges[j].rank || a->merges[j].left_length != b->merges[j].left_length ||
            strcmp(a->merges[j].text, b->merges[j].text) != 0) return 0;
    }
    return 1;
}

int nya_llm_validate_draft(const nya_llm_context *c, const nya_llm_context *draft,
    uint32_t *sources, char *error, size_t error_capacity)
{
    if (!c || !draft || (draft->is_assistant && draft->block_count>256)) {
        nya_llm_cpu_error(error,error_capacity,"invalid draft model"); return -1;
    }
    if (!nya_llm_tokenizers_match(&c->tokenizer, &draft->tokenizer, draft->is_assistant)) {
        nya_llm_cpu_error(error, error_capacity, "target and draft tokenizers are incompatible"); return -1;
    }
    if (c->is_assistant || (draft->is_assistant && (!c->is_gemma || draft->backbone_length != c->embedding_length))) {
        nya_llm_cpu_error(error, error_capacity, "MTP assistant requires a Gemma 4 target with the matching hidden width"); return -1;
    }
    if (draft->is_assistant) {
        /* Bind the last non-sharing target layer of each attention kind. This
           matches the full/local cache dictionaries in the published assistant.
           Shape agreement is necessary even when vocabulary IDs agree. */
        for (size_t layer = 0; layer < draft->block_count; ++layer) {
            const nya_llm_layer *w = &draft->layers[layer];
            uint32_t source = UINT32_MAX;
            for (uint32_t j = 0; j < c->block_count; ++j)
                if (c->layers[j].kv_source == j && (c->layers[j].sliding_window != 0) == (w->sliding_window != 0)) source = j;
            if (source == UINT32_MAX || c->layers[source].head_dimension != w->head_dimension ||
                c->layers[source].kv_head_count != w->kv_head_count) {
                nya_llm_cpu_error(error, error_capacity, "MTP assistant KV layout is incompatible with target"); return -1;
            }
            if (sources) sources[layer] = source;
        }
    }
    return 0;
}

/* Exact speculative sampling (p = target, q = draft): accept x~q with
   min(1,p(x)/q(x)); after rejection draw from normalized max(p-q,0). Applying
   top-k/top-p BEFORE this rule preserves the requested target distribution.
   A rejected suffix is rolled back by the logical position; old KV bytes above
   it are never read and get overwritten by the corrected continuation.

   Optional verification batches target transformer work, including MTP when
   its resident-target bridge supplies retained KV and normalized hidden state.
   Acceptance counts alone do not establish end-to-end throughput gains. */
int nya_llm_generate_draft(const nya_llm_context *c, const nya_llm_context *draft,
    const nya_generation_request *r, nya_generation_response *out, char *error, size_t error_capacity)
{
    uint32_t mtp_sources[256];
    nya_llm_run_state target_state = {0}, draft_state = {0};
    nya_llm_output output;
    nya_llm_probability *candidates = NULL;
    uint32_t *prompt = NULL, proposals[32], previous;
    size_t prompt_count = 0, position, limit, window, vocabulary, count, bytes;
    float *q_bank = NULL, *p_bank = NULL;
    uint64_t rng, draft_rng;
    int result = -1, stopped = 0;
    double assistant_seconds = 0, assistant_start = 0;
    size_t assistant_calls = 0;
    const char *profile_setting = getenv("NYA_GENERATION_PROFILE");
    int profile = profile_setting && !strcmp(profile_setting, "1");
    double decode_start = 0;
    if (draft == NULL) {
        if (r != NULL && r->speculative_tokens != 0) {
            if (out != NULL) memset(out, 0, sizeof(*out));
            nya_llm_cpu_error(error, error_capacity, "speculative_tokens requires a draft model");
            return -1;
        }
        return nya_llm_generate(c, r, out, error, error_capacity);
    }
    if (out != NULL) memset(out, 0, sizeof(*out));
    if (r && (r->presence_penalty != 0 || r->frequency_penalty != 0)) {
        nya_llm_cpu_error(error, error_capacity, "token penalties require ordinary decoding");
        return -1;
    }
    if (c == NULL || r == NULL || out == NULL || r->prompt == NULL || r->max_tokens == 0 ||
        r->max_output_bytes == 0 || r->max_output_bytes == SIZE_MAX || r->speculative_tokens > 32 ||
        !isfinite(r->temperature) || r->temperature < 0.0f || r->temperature > 5.0f ||
        !isfinite(r->top_p) || r->top_p <= 0.0f || r->top_p > 1.0f ||
        nya_llm_output_init(&output, r->stream)) {
        nya_llm_cpu_error(error, error_capacity, "invalid speculative generation request"); return -1;
    }
    if (nya_llm_validate_draft(c,draft,mtp_sources,error,error_capacity)) return -1;
    double started = nya_runtime_monotonic_seconds();
    if (nya_llm_cancelled(r->stream) ||
        nya_llm_tokenize(c, r->prompt, &prompt, &prompt_count, error, error_capacity) != 0) goto cleanup;
    count = c->context_length < draft->context_length ? c->context_length : draft->context_length;
    if (prompt_count >= count) { nya_llm_cpu_error(error, error_capacity, "prompt fills target or draft context"); goto cleanup; }
    limit = r->max_tokens < count - prompt_count ? r->max_tokens : count - prompt_count;
    if (nya_llm_cancelled(r->stream) ||
        nya_llm_state_create(c, r, prompt_count + limit, &target_state, error, error_capacity) != 0 ||
        nya_llm_cancelled(r->stream)) goto cleanup;
    nya_generation_request draft_request = {0};
    draft_request.kv_type = target_state.kv->name;
    draft_request.gpu_ffn_layers_set = 1;
    if (nya_llm_state_create(draft, &draft_request, prompt_count + limit, &draft_state, error, error_capacity) != 0) goto cleanup;
    target_state.stream = draft_state.stream = r->stream;
    /* Default MTP reads coherent host storage. The opt-in bridge keeps target
       KV resident and transfers hidden/query/result vectors for the assistant.
       At least two slots per window avoid evicting its frozen prefix when the
       base token advances the target before recurrent assistant proposals. */
    if (draft->is_assistant) {
        const char *bridge=getenv("NYA_MTP_RESIDENT_TARGET");
        nya_compute_stats stats;nya_compute_plan_stats(target_state.device_plan,&stats);
        int resident=bridge && !strcmp(bridge,"1") && stats.prefill_batch>1 &&
            nya_compute_plan_can_borrow(target_state.device_plan);
        if(!resident && !target_state.pages) {nya_compute_plan_free(target_state.device_plan);target_state.device_plan=NULL;target_state.reference_only=1;}
        nya_compute_plan_free(draft_state.device_plan); draft_state.device_plan = NULL;
        draft_state.reference_only = 1;
    }
    if (draft->is_assistant) memcpy(draft_state.mtp_sources,mtp_sources,draft->block_count*sizeof(*mtp_sources));
    window = r->speculative_tokens == 0 ? 4 : r->speculative_tokens;
    vocabulary = c->tokenizer.vocabulary_size;
    const char *batch_setting=getenv("NYA_SPECULATIVE_BATCH");
    if(target_state.paged_verify || (batch_setting && !strcmp(batch_setting,"1") &&
       nya_compute_plan_can_verify(target_state.device_plan) &&
       nya_compute_plan_can_rewind(target_state.device_plan))) {
        nya_compute_stats stats;nya_compute_plan_stats(target_state.device_plan,&stats);
        if (target_state.paged_verify) stats.prefill_batch = target_state.prefill_batch;
        /* One provider batch bounds rejected suffix writes to retained KV.
           The draft may have a smaller ring, so honor its batch bound too. */
        if(!stats.prefill_batch) window=1;
        else if(window>stats.prefill_batch) window=stats.prefill_batch;
        if(draft_state.device_plan) {
            nya_compute_plan_stats(draft_state.device_plan,&stats);
            if(!stats.prefill_batch) window=1;
            else if(window>stats.prefill_batch) window=stats.prefill_batch;
        }
        if(nya_llm_cpu_product(window,vocabulary,&count) ||
           nya_llm_cpu_product(count,sizeof(float),&bytes)) goto cleanup;
        p_bank=malloc(bytes);if(!p_bank) goto cleanup;
    }
    if (r->temperature > 0.0f) {
        count = r->top_k == 0 || r->top_k > vocabulary ? vocabulary : r->top_k;
        if (nya_llm_cpu_product(count, sizeof(*candidates), &bytes) != 0) goto cleanup;
        candidates = (nya_llm_probability *)malloc(bytes);
        if (nya_llm_cpu_product(window, vocabulary, &count) != 0 ||
            nya_llm_cpu_product(count, sizeof(float), &bytes) != 0) goto cleanup;
        q_bank = (float *)malloc(bytes);
        if (candidates == NULL || q_bank == NULL) goto cleanup;
    }
    out->text = (char *)malloc(r->max_output_bytes + 1);
    if (out->text == NULL) goto cleanup;
    out->text[0] = '\0'; out->prompt_tokens = prompt_count; out->seed = r->seed;
    out->stop_reason = limit < r->max_tokens ? NYA_GENERATION_STOP_CONTEXT : NYA_GENERATION_STOP_LENGTH;
    rng = r->seed == 0 ? UINT64_C(0x9E3779B97F4A7C15) : r->seed;
    draft_rng = rng ^ UINT64_C(0xD1B54A32D192ED03);
    if (draft_rng == 0) draft_rng = 1;
    double prompt_start = nya_runtime_monotonic_seconds();
    if (nya_llm_prefill(c, &target_state, prompt, prompt_count, r, error, error_capacity) != 0 ||
        (!draft->is_assistant && nya_llm_prefill(draft, &draft_state, prompt, prompt_count, r, error, error_capacity) != 0)) goto cleanup;
    out->metrics.prompt_ms = nya_llm_elapsed_ms(prompt_start, nya_runtime_monotonic_seconds());
    target_state.decoding = 1;
    position = prompt_count; out->target_steps = prompt_count;
    const char *trace=getenv("NYA_MTP_TRACE");
    if(draft->is_assistant && trace && !strcmp(trace,"1")) {
        fprintf(stderr,"MTP target: %s; assistant: host/assisted\n",target_state.device_plan?"resident borrowed KV":
            target_state.pages ? "host paged" : "host reference");
        fprintf(stderr,"MTP verification: %s; proposal window=%zu\n",target_state.paged_verify ? "CPU batched" :
            p_bank && nya_compute_plan_can_verify(target_state.device_plan)?"batched":"serial",window);
    }
    previous = prompt[prompt_count - 1];
    /* Greedy first-proposal rejection is already known from these target
       logits. Keep an explicit opt-out for matched diagnostics. */
    const char *early_setting=getenv("NYA_SPECULATIVE_EARLY_REJECT");
    int early_enabled=!early_setting || strcmp(early_setting,"0")!=0;
    if (profile) decode_start = nya_runtime_monotonic_seconds();
    while (!stopped && out->generated_tokens < limit) {
        size_t proposed = 0, round_start, maximum, mtp_cache_length = position;
        int rejected = 0, known_rejection = 0;
        double phase_start;
        if (draft->is_assistant) {
            uint32_t base_token;
            /* MTP predicts after a token already sampled by the target. Freeze
               the preceding hidden state/KV prefix before advancing that token;
               later draft steps use recurrent projected states and this same
               cache prefix. This differs from an ordinary standalone draft. */
            if (nya_llm_sample(target_state.logits, vocabulary, r->temperature, r->top_p,
                r->top_k, &rng, candidates, &base_token) != 0) goto invalid;
            stopped = nya_llm_emit(c, r, out, &output, previous, base_token);
            if (stopped < 0) goto invalid;
            if (stopped || out->generated_tokens == limit) break;
            phase_start = nya_runtime_monotonic_seconds();
            if(target_state.device_plan) {
                if(nya_compute_plan_hidden(target_state.device_plan,draft_state.mtp_hidden,c->embedding_length))goto invalid;
            } else memcpy(draft_state.mtp_hidden, target_state.normalized, c->embedding_length * sizeof(float));
            if (profile) assistant_start = nya_runtime_monotonic_seconds();
            if (nya_llm_forward_impl(draft, &draft_state, base_token, position, 1, c, &target_state, mtp_cache_length) != 0) goto invalid;
            out->metrics.draft_ms += nya_llm_elapsed_ms(phase_start, nya_runtime_monotonic_seconds());
            if (profile) {
                assistant_seconds += nya_runtime_monotonic_seconds() - assistant_start;
                ++assistant_calls;
            }
            if (nya_llm_forward(c, &target_state, base_token, position, 1) != 0) goto invalid;
            ++out->target_steps;
            previous = base_token; ++position;
        }
        round_start = position;
        maximum = window < limit - out->generated_tokens ? window : limit - out->generated_tokens;
        /* q for each speculative position belongs to that exact draft prefix.
           Preserve it before the draft's next forward overwrites its logits. */
        phase_start = nya_runtime_monotonic_seconds();
        for (; proposed < maximum; ++proposed) {
            uint32_t token;
            if (nya_llm_cancelled(r->stream)) goto cleanup;
            if (nya_llm_sample(draft_state.logits, vocabulary, r->temperature, r->top_p, r->top_k,
                &draft_rng, candidates, &token) != 0) goto invalid;
            proposals[proposed] = token;
            ++out->draft_tokens;
            if(early_enabled && proposed==0 && r->temperature==0.0f) {
                uint32_t best;
                /* This sampler validates logits and preserves tie breaking;
                   greedy sampling neither mutates logits nor consumes RNG. */
                if(nya_llm_sample(target_state.logits,vocabulary,0.0f,r->top_p,
                    r->top_k,&rng,NULL,&best)!=0)goto invalid;
                if(token!=best) {
                    known_rejection=1;
                    ++proposed;
                    break;
                }
            }
            if (q_bank != NULL) memcpy(q_bank + proposed * vocabulary, draft_state.logits, vocabulary * sizeof(float));
            if (draft->tokenizer.stop_tokens[token]) { ++proposed; break; }
            if (draft->is_assistant) {
                /* Only another proposal in this round consumes these logits
                   and recurrent hidden state. The next round replaces both
                   from its target-derived base, even after a rejection. */
                if (proposed + 1 < maximum) {
                    if (profile) assistant_start = nya_runtime_monotonic_seconds();
                    if (nya_llm_forward_impl(draft, &draft_state, token, round_start + proposed, 1,
                            c, &target_state, mtp_cache_length) != 0) goto invalid;
                    if (profile) {
                        assistant_seconds += nya_runtime_monotonic_seconds() - assistant_start;
                        ++assistant_calls;
                    }
                }
            } else if (nya_llm_forward(draft, &draft_state, token, round_start + proposed, 1) != 0) goto invalid;
        }
        out->metrics.draft_ms += nya_llm_elapsed_ms(phase_start, nya_runtime_monotonic_seconds());
        int cpu_batch = target_state.paged_verify && proposed > 1;
        int batched=!known_rejection && p_bank && (cpu_batch || nya_compute_plan_can_verify(target_state.device_plan));
        if(batched) {
            if (nya_llm_cancelled(r->stream)) goto cleanup;
            phase_start = nya_runtime_monotonic_seconds();
            if (cpu_batch) {
                if (nya_llm_cpu_prefill(c, &target_state, proposals, proposed, position, p_bank)) goto invalid;
            } else {
                memcpy(target_state.device_tokens+position,proposals,proposed*sizeof(*proposals));
                if(nya_compute_plan_verify(target_state.device_plan,proposals,proposed,position,
                    p_bank,window*vocabulary)) goto invalid;
            }
            out->metrics.verification_ms += nya_llm_elapsed_ms(phase_start, nya_runtime_monotonic_seconds());
            ++out->metrics.verification_batches;
            /* Count every computed target position, including discarded work. */
            out->target_steps+=proposed;
        }
        for (size_t j = 0; j < proposed && !stopped; ++j) {
            if (nya_llm_cancelled(r->stream)) goto cleanup;
            uint32_t token = proposals[j];
            int accepted;
            if (r->temperature == 0.0f) {
                uint32_t best;
                if (nya_llm_sample(target_state.logits, vocabulary, 0.0f, r->top_p, r->top_k,
                    &rng, NULL, &best) != 0) goto invalid;
                accepted = token == best;
                token = best;
            } else {
                float *q = q_bank + j * vocabulary;
                if (nya_llm_distribution(target_state.logits, vocabulary, r->temperature,
                    r->top_p, r->top_k, candidates, &count) != 0) goto invalid;
                if (!(q[token] > 0.0f)) goto invalid;
                accepted = (double)nya_llm_random_float(&rng) * q[token] < target_state.logits[token];
                if (!accepted) {
                    for (size_t v = 0; v < vocabulary; ++v)
                        target_state.logits[v] = fmaxf(target_state.logits[v] - q[v], 0.0f);
                    if (nya_llm_draw(target_state.logits, vocabulary, &rng, &token) != 0) goto invalid;
                }
            }
            if (accepted) ++out->accepted_draft_tokens;
            stopped = nya_llm_emit(c, r, out, &output, previous, token);
            if (stopped < 0) goto invalid;
            if (!stopped && out->generated_tokens < limit) {
                if(batched && accepted) {
                    memcpy(target_state.logits,p_bank+j*vocabulary,vocabulary*sizeof(float));
                } else {
                    if (batched) {
                        phase_start = nya_runtime_monotonic_seconds();
                        if (cpu_batch) {
                            if (nya_llm_pages_rewind(&target_state, (uint32_t)position) ||
                                nya_llm_pages_rewind(&draft_state, (uint32_t)position)) goto invalid;
                        } else if (nya_compute_plan_rewind(target_state.device_plan, position)) goto invalid;
                        out->metrics.rollback_ms += nya_llm_elapsed_ms(phase_start, nya_runtime_monotonic_seconds());
                    }
                    if (nya_llm_forward(c, &target_state, token, position, 1) != 0) goto invalid;
                    ++out->target_steps;
                }
                if (!accepted && !draft->is_assistant && nya_llm_forward(draft, &draft_state, token, position, 1) != 0) goto invalid;
            }
            previous = token; ++position;
            if (!accepted) { rejected = 1; break; }
        }
        /* If every proposal was accepted, p at the next position is already
           available. One bonus token guarantees progress beyond the draft. */
        if (!draft->is_assistant && !rejected && !stopped && out->generated_tokens < limit) {
            uint32_t token;
            if (nya_llm_sample(target_state.logits, vocabulary, r->temperature, r->top_p,
                r->top_k, &rng, candidates, &token) != 0) goto invalid;
            stopped = nya_llm_emit(c, r, out, &output, previous, token);
            if (stopped < 0) goto invalid;
            if (!stopped && out->generated_tokens < limit) {
                if (nya_llm_forward(c, &target_state, token, position, 1) != 0 ||
                    nya_llm_forward(draft, &draft_state, token, position, 1) != 0) goto invalid;
                ++out->target_steps;
            }
            previous = token; ++position;
        }
    }
    if (nya_llm_output_flush(&output, out, 1) < 0) goto invalid;
    nya_llm_measure(c, &target_state, out, started, output.first_commit);
    if (profile) {
        nya_llm_decode_profile(draft->is_assistant ? "mtp" : "speculative", decode_start, prompt_count, out->generated_tokens);
        if (draft->is_assistant) fprintf(stderr, "Generation assistant profile: calls=%zu forward_ms=%.6f\n",
            assistant_calls, assistant_seconds * 1000.0);
    }
    result = 0;
    goto cleanup;
invalid:
    nya_llm_cpu_error(error, error_capacity, "speculative forward, sampling, or bounded UTF-8 output failed");
cleanup:
    free(prompt); free(candidates); free(q_bank); free(p_bank);
    nya_llm_state_free(&target_state); nya_llm_state_free(&draft_state);
    if (result != 0) {
        if (nya_llm_cancelled(r->stream)) nya_llm_cpu_error(error, error_capacity, "generation cancelled");
        free(out->text); memset(out, 0, sizeof(*out));
        if (error != NULL && error_capacity > 0 && error[0] == '\0')
            nya_llm_cpu_error(error, error_capacity, "speculative allocation failed");
    }
    return result;
}
