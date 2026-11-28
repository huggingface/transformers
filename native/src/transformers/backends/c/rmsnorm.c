#include <math.h>
#include "ops/rmsnorm_internal.h"
#include "ops/rmsnorm_values.h"

int lf_rmsnorm_forward_cpu(void *out, const void *in, const void *weight,
                           size_t rows, size_t width, float epsilon,
                           lf_rmsnorm_format fmt, void *stream) {
    if (stream || !lf_valid_rmsnorm(out, in, weight, rows, width, epsilon, fmt))
        return -1;
    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * width;
        float sum = 0.0f;
        for (size_t col = 0; col < width; ++col) {
            float x = lf_load(in, start + col, fmt.input);
            sum += x * x;
        }
        float inv_rms = 1.0f / sqrtf(sum / (float)width + epsilon);
        for (size_t col = 0; col < width; ++col) {
            float normalized = lf_load(in, start + col, fmt.input) * inv_rms;
            lf_finish(out, weight, start + col, col, normalized, fmt);
        }
    }
    return 0;
}

int lf_rmsnorm_cpu(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale) {
    lf_rmsnorm_format fmt = { LF_FP32, LF_FP32, LF_FP32, scale, 0 };
    return lf_rmsnorm_forward_cpu(out, in, weight, rows, width, epsilon, fmt, NULL);
}

int lf_qwen35_rmsnorm_cpu(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon) {
    return lf_rmsnorm_cpu(out, in, weight, rows, width, epsilon, LF_RMSNORM_WEIGHT_DELTA);
}
