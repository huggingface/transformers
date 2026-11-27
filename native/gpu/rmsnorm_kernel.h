#ifndef LF_RMSNORM_KERNEL_H
#define LF_RMSNORM_KERNEL_H

#include "rmsnorm_internal.h"

constexpr unsigned rms_threads = 256;

// Shared-memory reduction works with both NVIDIA warps and AMD wavefronts.
static __global__ void rmsnorm_rows(float *out, const float *in, const float *weight,
                                   size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale) {
    __shared__ float sums[rms_threads];
    unsigned lane = threadIdx.x;
    for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        size_t start = row * width;
        float sum = 0.0f;
        for (size_t col = lane; col < width; col += rms_threads) {
            float x = in[start + col];
            sum += x * x;
        }
        sums[lane] = sum;
        __syncthreads();
        for (unsigned step = rms_threads / 2; step; step /= 2) {
            if (lane < step)
                sums[lane] += sums[lane + step];
            __syncthreads();
        }
        float inv_rms = rsqrtf(sums[0] / (float)width + epsilon);
        for (size_t col = lane; col < width; col += rms_threads) {
            float normalized = in[start + col] * inv_rms;
            if (scale != LF_RMSNORM_UNIT) {
                float gain = weight[col];
                if (scale == LF_RMSNORM_WEIGHT_DELTA)
                    gain += 1.0f;
                normalized *= gain;
            }
            out[start + col] = normalized;
        }
        __syncthreads();
    }
}

#endif
