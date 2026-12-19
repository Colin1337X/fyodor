/* Q4_K paired rows with one aligned load for the native 16-byte header.
   Four interleaved F32 inputs; per-output accumulation and reduction order
   match nya_q4_pair_rows. Experimental; no runtime dispatch. */
__device__ __forceinline__ float nya_q4_header_half(unsigned half_bits)
{
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"((unsigned short)half_bits));
    return value;
}

extern "C" __global__ __launch_bounds__(256, 3)
void nya_q4_pair_header(const unsigned char *weights,
    const float *input, float *output, unsigned long long columns,
    unsigned long long stride, unsigned rows, unsigned batch)
{
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        batch != 4 || !columns || columns % 256 || stride % 16 ||
        (unsigned long long)weights % 16) return;
    unsigned lane = threadIdx.x & 31;
    unsigned long long row = (unsigned long long)blockIdx.x * 16 + (threadIdx.x >> 5) * 2;
    if (row >= rows) return;
    float sums[2][4] = {{0},{0}};
    for (unsigned long long base = 0; base < columns; base += 256) {
        const unsigned char *blocks[2];
        float d[2], minimum[2];
        unsigned scales[2][2], minima[2][2];
        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            bool valid = row + r < rows;
            blocks[r] = weights + (valid ? row + r : row) * stride + base / 256 * 144;
            uint4 header = *(const uint4 *)blocks[r];
#ifndef NYA_CUDA_REFERENCE_MATH
            d[r] = valid ? nya_q4_header_half(header.x) : 0.0f;
            minimum[r] = valid ? nya_q4_header_half(header.x >> 16) : 0.0f;
#else
            d[r] = valid ? nya_half_aligned(blocks[r]) : 0.0f;
            minimum[r] = valid ? nya_half_aligned(blocks[r] + 2) : 0.0f;
#endif
            unsigned a = header.y, c = header.z, e = header.w;
            scales[r][0] = a & 0x3f3f3f3fU;
            scales[r][1] = (e & 0x0f0f0f0fU) | ((a & 0xc0c0c0c0U) >> 2);
            minima[r][0] = c & 0x3f3f3f3fU;
            minima[r][1] = ((e >> 4) & 0x0f0f0f0fU) | ((c & 0xc0c0c0c0U) >> 2);
        }
        #pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            float4 x = ((const float4 *)input)[base + g * 32 + lane];
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                unsigned shift = (g % 4) * 8;
                unsigned sc = (scales[r][g / 4] >> shift) & 255U;
                unsigned mn = (minima[r][g / 4] >> shift) & 255U;
                unsigned q = (blocks[r][16 + g / 2 * 32 + lane] >> (g % 2 * 4)) & 15U;
                float weight = d[r] * (float)(sc * q) - minimum[r] * (float)mn;
                sums[r][0] += weight * x.x;
                sums[r][1] += weight * x.y;
                sums[r][2] += weight * x.z;
                sums[r][3] += weight * x.w;
            }
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            float sum = sums[r][i];
            for (int step = 16; step; step >>= 1)
                sum += __shfl_down_sync(0xffffffffU, sum, step);
            if (!lane && row + r < rows)
                output[(unsigned long long)i * rows + row + r] = sum;
        }
    }
}
