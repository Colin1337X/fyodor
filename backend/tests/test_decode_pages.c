#include "fyodor_decode.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "paged decode line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

static int mapped_half(void)
{
    /* Non-identity physical pages, a transposed value tensor and masked NaNs.
       Absolute rows 15 and 16 map to physical rows 31 and 0. */
    uint16_t keys[32][3] = {{0}}, values[2][32] = {{0}}, mask[32] = {0};
    uint32_t ids[] = {1, 0};
    float q[] = {1, 0}, out[2];
    keys[31][0] = 0x3c00; keys[0][0] = 0x4000;
    values[0][31] = 0x4000; values[0][0] = 0x4400;
    values[1][31] = 0xbc00; values[1][0] = 0x3800;
    keys[1][1] = 0x7e00; values[1][1] = 0x7e00;
    mask[16] = 0xbc00; mask[17] = 0xfc00;
    fy_attention a = {sizeof(a), FY_DECODE_ABI, 2, 16, FY_F16, FY_F16,
        15, 18, 2, 32, ids, q, keys, values, mask,
        sizeof(keys[0]), 2, 2, sizeof(values[0]), 1.0f, out};
    CHECK(!fy_decode_attention(&a) && out[0] == 3.0f && out[1] == -0.25f);
    mask[15] = mask[16] = 0xfc00;
    CHECK(fy_decode_attention(&a) == FY_NUMERIC);
    mask[15] = mask[16] = mask[17] = 0;
    CHECK(fy_decode_attention(&a) == FY_NUMERIC);
    ids[0] = UINT32_MAX;
    CHECK(fy_decode_attention(&a) == FY_INVALID);
    ids[0] = 1; a.key_stride = UINT64_MAX;
    CHECK(fy_decode_attention(&a) == FY_INVALID);
    a.key_stride = sizeof(keys[0]); a.abi = 0;
    CHECK(fy_decode_attention(&a) == FY_INVALID);
    return 0;
}

static int branches(void)
{
    fy_page_spec spec = {sizeof(spec), FY_DECODE_ABI, 32, 0, 16, 16, 1, 1, 1};
    fy_pages *a = NULL, *b = NULL, *pinned = NULL;
    float *k, *v, x[2], y[2];
    CHECK(!fy_pages_create(&spec, &a));
    for (uint32_t i = 0; i < 15; ++i) {
        CHECK(!fy_pages_append(a, &k, &v));
        *k = (float)i; *v = -(float)i;
    }
    CHECK(!fy_pages_fork(a, &b));
    CHECK(!fy_pages_append(b, &k, &v));
    *k = 100; *v = 101;
    CHECK(!fy_pages_append(a, &k, &v));
    *k = 200; *v = 201;
    CHECK(!fy_pages_read(b, 14, 2, x, y, 2) && x[0] == 14 && y[0] == -14 && x[1] == 100 && y[1] == 101);
    CHECK(!fy_pages_read(a, 15, 1, x, y, 1) && x[0] == 200 && y[0] == 201);
    CHECK(!fy_pages_fork(a, &pinned));
    CHECK(!fy_pages_commit(a, b));
    CHECK(!fy_pages_append(a, &k, &v));
    *k = 300; *v = 301;
    CHECK(!fy_pages_read(a, 15, 2, x, y, 2) && x[0] == 100 && x[1] == 300);
    CHECK(!fy_pages_fork(a, &b));
    CHECK(fy_pages_append(b, &k, &v) == FY_EXHAUSTED && fy_pages_length(b) == 17);
    CHECK(!fy_pages_read(pinned, 15, 1, x, y, 1) && x[0] == 200);
    fy_pages_free(pinned);
    CHECK(!fy_pages_append(b, &k, &v));
    *k = 400; *v = 401;
    fy_pages_free(b);
    CHECK(fy_pages_read(a, 17, 1, x, y, 1) == FY_INVALID);
    CHECK(!fy_pages_rewind(a, 16) && !fy_pages_append(a, &k, &v));
    *k = 500; *v = 501;
    CHECK(!fy_pages_read(a, 15, 2, x, y, 2) && x[0] == 100 && x[1] == 500);
    CHECK(!fy_pages_rewind(a, 0) && fy_pages_read(a, 0, 1, x, y, 1) == FY_INVALID);
    fy_pages_free(a);
    spec.capacity = UINT32_MAX;
    CHECK(fy_pages_create(&spec, &a) == FY_INVALID);
    spec.capacity = 2048; spec.width = 512; spec.kv_heads = UINT32_MAX; spec.extra_pages = 100000000;
    CHECK(fy_pages_create(&spec, &a) == FY_INVALID);
    return 0;
}

static int windows(uint32_t page)
{
    fy_page_spec spec = {sizeof(spec), FY_DECODE_ABI, 2048, 37, page, 17, 1, 1, 0};
    fy_pages *p;
    CHECK(!fy_pages_create(&spec, &p));
    CHECK(fy_pages_bytes(p) == (uint64_t)fy_pages_rows(2048, 37, page, 17) * 8);
    for (uint32_t i = 0; i < 2048; ) {
        uint32_t n = i % 512 >= 256 && i <= 2048 - 17 ? 17 : 1;
        if (n == 1) {
            float *k, *v;
            CHECK(!fy_pages_append(p, &k, &v));
            *k = 1; *v = (float)i;
        } else {
            fy_prefill_view view = {0};
            view.struct_size = sizeof(view); view.abi = FY_DECODE_ABI;
            CHECK(!fy_pages_prefill(p, i, n, 1, &view) && i >= view.origin + 36);
            CHECK(i + n <= view.origin + view.capacity);
            for (uint32_t j = i; j < i+n; ++j) {
                view.keys[j-view.origin] = 1;
                view.values[j-view.origin] = (float)j;
            }
            CHECK(!fy_pages_prefill(p, i, n, 0, &view));
        }
        i += n;
        float q = 1, out = 0;
        uint32_t first = i > 37 ? i-37 : 0;
        CHECK(!fy_pages_attention(p, first, i, &q, &out, 1, 1) && out == (float)(first+i-1)/2);
    }
    float k[69], v[69], *next, *next_v;
    CHECK(fy_pages_append(p, &next, &next_v) == FY_INVALID);
    CHECK(!fy_pages_read(p, 2048-69, 69, k, v, 69));
    for (uint32_t i = 0; i < 69; ++i) CHECK(k[i] == 1 && v[i] == (float)(2048-69+i));
    CHECK(fy_pages_read(p, 0, 1, k, v, 1) == FY_INVALID);
    CHECK(fy_pages_rewind(p, 1) == FY_INVALID && fy_pages_length(p) == 2048);
    CHECK(!fy_pages_rewind(p, 2016));
    CHECK(!fy_pages_rewind(p, 0));
    fy_pages_free(p);
    return 0;
}

/* No prefill tile or extra pages. Appending exactly at 64K moves the oldest
   retained row onto a page boundary. A pinned branch must delay that reuse. */
static int sliding_tail(uint32_t page)
{
    const uint32_t n = 65536, window = page == 16 ? 17u : 33u;
    fy_page_spec spec = {sizeof(spec), FY_DECODE_ABI, n + 512, window, page, 0, 1, 1, 0};
    fy_pages *p = NULL, *reader = NULL;
    float *k, *v, key, value, q = 1;
    CHECK(!fy_pages_create(&spec, &p));
    CHECK(fy_pages_append(p, &k, &k) == FY_INVALID && !fy_pages_length(p));
    for (uint32_t i = 0; i < n; ++i) {
        CHECK(!fy_pages_append(p, &k, &v));
        *k = 1; *v = (float)i;
    }
    uint32_t first = n + 1 - window - 32;
    CHECK(first % page == 0 && !fy_pages_fork(p, &reader));
    CHECK(fy_pages_append(p, &k, &v) == FY_EXHAUSTED && fy_pages_length(p) == n);
    CHECK(!fy_pages_read(reader, first-1, 1, &key, &value, 1) && value == (float)(first-1));
    fy_pages_free(reader);
    CHECK(!fy_pages_append(p, &k, &v));
    *k = 1; *v = -1000;
    CHECK(fy_pages_read(p, first-1, 1, &key, &value, 1) == FY_INVALID);
    CHECK(!fy_pages_read(p, first, 1, &key, &value, 1) && value == (float)first);
    CHECK(!fy_pages_rewind(p, n));
    CHECK(fy_pages_attention(p, n-1, n+1, &q, &value, 1, 1) == FY_INVALID);
    CHECK(!fy_pages_append(p, &k, &v));
    *k = 1; *v = (float)n;
    CHECK(!fy_pages_attention(p, n+1-window, n+1, &q, &value, 1, 1));
    CHECK(value == (float)(n - window/2));
    CHECK(fy_pages_rewind(p, n-32) == FY_INVALID && !fy_pages_rewind(p, n+1-32));
    CHECK(!fy_pages_attention(p, first, n+1-32, &q, &value, 1, 1));
    CHECK(value == (float)(first + window/2));
    fy_pages_free(p);
    return 0;
}

static int wide(uint32_t page, uint32_t width)
{
    fy_page_spec spec = {sizeof(spec), FY_DECODE_ABI, 131, 0, page, 0, width, 1, 0};
    fy_pages *p;
    CHECK(!fy_pages_create(&spec, &p));
    float q[1024], out[1024];
    for (uint32_t j = 0; j < width * 2; ++j) q[j] = (float)((int)(j % 7) - 3) * 0.125f;
    for (uint32_t i = 0; i < 131; ++i) {
        float *k, *v;
        CHECK(!fy_pages_append(p, &k, &v));
        for (uint32_t j = 0; j < width; ++j) {
            k[j] = (float)((int)((i*7+j) % 17) - 8) * 0.125f;
            v[j] = (float)((int)((i+j) % 11) - 5) * 0.25f;
        }
    }
    CHECK(!fy_pages_attention(p, 3, 131, q, out, 2, 0.5f));
    for (uint32_t h = 0; h < 2; ++h) {
        double weights[131], sum = 0;
        for (uint32_t i = 3; i < 131; ++i) {
            double dot = 0;
            for (uint32_t j = 0; j < width; ++j)
                dot += (double)q[h*width+j] * ((int)((i*7+j) % 17) - 8) * 0.125;
            weights[i] = exp(0.5 * dot);
            sum += weights[i];
        }
        for (uint32_t j = 0; j < width; ++j) {
            double result = 0;
            for (uint32_t i = 3; i < 131; ++i) result += weights[i] * ((int)((i+j) % 11) - 5) * 0.25;
            CHECK(fabs(result/sum - out[h*width+j]) < 2e-6);
        }
    }
    fy_pages_free(p);
    return 0;
}

int main(void)
{
    CHECK(fy_decode_abi() == FY_DECODE_ABI && !fy_decode_supports(513, 16, FY_F32));
    CHECK(!mapped_half() && !branches());
    for (uint32_t page = 16; page <= 64; page *= 2) {
        CHECK(!windows(page) && !sliding_tail(page));
        CHECK(!wide(page, 256) && !wide(page, 512));
    }
    return 0;
}
