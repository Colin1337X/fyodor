#include "llm_internal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Arithmetic oracle, independent of the production bit-shift conversion. All
   finite binary16 numbers are exactly representable as binary32. Exercise every
   encoding and every adjacent positive pair's tie and neighboring float values. */
static float half_value(unsigned h)
{
    unsigned exponent = (h >> 10) & 31U, fraction = h & 1023U;
    float value = exponent ? ldexpf((float)(1024U+fraction), (int)exponent-25) : ldexpf((float)fraction,-24);
    return h & 32768U ? -value : value;
}

static int same(float a, float b)
{
    uint32_t aa, bb;
    memcpy(&aa,&a,sizeof(aa)); memcpy(&bb,&b,sizeof(bb));
    return aa == bb;
}

static int packed_rows(void)
{
    static const uint32_t types[] = {NYA_LLM_TENSOR_F16, NYA_LLM_TENSOR_Q8_0, NYA_LLM_TENSOR_Q4_0};
    static const size_t block[] = {64, 34, 18};
    static const float error[] = {.0005f, .0045f, .126f};
    float input[65], output[65];
    unsigned char data[131];
    for (size_t i = 0; i < 65; ++i) input[i] = i >= 32 && i < 64 ? 0 : sinf((float)i);
    for (size_t mode = 0; mode < 3; ++mode) {
        uint32_t type = types[mode];
        if (nya_llm_kv_row_bytes(type, 32) != block[mode]) return 1;
        for (size_t width = 1; width <= 65; ++width) {
            size_t bytes = nya_llm_kv_row_bytes(type, width);
            memset(data, 0xcc, sizeof(data));
            if (bytes >= sizeof(data) || nya_llm_kv_pack(type, width, input, data) || data[bytes] != 0xcc) return 1;
            nya_llm_kv_unpack(type, width, data, output);
            for (size_t i = 0; i < width; ++i)
                if (!isfinite(output[i]) || fabsf(input[i]-output[i]) > error[mode]) return 1;
            if (width == 64) {
                /* An independent reader of the GGML scalar layout must agree
                   for complete blocks, including the all-zero block. */
                nya_llm_tensor t = {0};
                t.type = type; t.data = data; t.data_size = bytes;
                for (size_t i = 0; i < width; ++i)
                    if (nya_llm_tensor_value(&t, i) != output[i]) return 1;
            }
        }
        float invalid = INFINITY;
        if (!nya_llm_kv_pack(type, 1, &invalid, data)) return 1;
    }
    return 0;
}

int main(void)
{
    if (packed_rows()) { fprintf(stderr,"packed KV row mismatch\n"); return 1; }
    if (nya_generation_kv_type_valid(NULL) || nya_generation_kv_type_valid("") ||
        nya_generation_kv_type_valid("q8") || nya_generation_kv_type_valid("F16") ||
        nya_llm_kv_bytes(32, 1, SIZE_MAX, "q4_0") || nya_llm_kv_bytes(16, 1, 4, "turboquant3")) return 1;
    for (unsigned h = 0; h < 65536; ++h) {
        if (((h >> 10) & 31U) == 31U) continue;
        float value = half_value(h);
        if (!same(nya_llm_round_f16(value),value)) { fprintf(stderr,"half encoding %u\n",h); return 1; }
    }
    for (unsigned h = 0; h < 0x7bffU; ++h) {
        float a = half_value(h), b = half_value(h+1), midpoint = (a+b)*0.5f;
        float expected = h & 1U ? b : a;
        for (unsigned negative = 0; negative < 2; ++negative) {
            float sign = negative ? -1.0f : 1.0f;
            if (!same(nya_llm_round_f16(sign*midpoint),sign*expected) ||
                !same(nya_llm_round_f16(sign*nextafterf(midpoint,0)),sign*a) ||
                !same(nya_llm_round_f16(sign*nextafterf(midpoint,INFINITY)),sign*b)) {
                fprintf(stderr,"half rounding boundary %u sign %u\n",h,negative); return 1;
            }
        }
    }
    if (!isinf(nya_llm_round_f16(65520.0f)) || nya_llm_round_f16(nextafterf(65520.0f,0)) != 65504.0f ||
        !same(nya_llm_round_f16(-0.0f),-0.0f) || !isnan(nya_llm_round_f16(NAN)) ||
        nya_llm_round_f16(INFINITY) != INFINITY || nya_llm_round_f16(-INFINITY) != -INFINITY) return 1;
    return 0;
}
