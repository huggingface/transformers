#include <math.h>
#include "rmsnorm_internal.h"

int lf_rmsnorm_cpu(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale) {
    if (!lf_valid_rmsnorm(out, in, weight, rows, width, epsilon, scale))
        return -1;
    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * width;
        float sum = 0.0f;
        for (size_t col = 0; col < width; ++col)
            sum += in[start + col] * in[start + col];
        float inv_rms = 1.0f / sqrtf(sum / (float)width + epsilon);
        for (size_t col = 0; col < width; ++col) {
            float normalized = in[start + col] * inv_rms;
            if (scale != LF_RMSNORM_UNIT) {
                float gain = weight[col];
                if (scale == LF_RMSNORM_WEIGHT_DELTA)
                    gain += 1.0f;
                normalized *= gain;
            }
            out[start + col] = normalized;
        }
    }
    return 0;
}

int lf_qwen35_rmsnorm_cpu(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon) {
    return lf_rmsnorm_cpu(out, in, weight, rows, width, epsilon, LF_RMSNORM_WEIGHT_DELTA);
}
