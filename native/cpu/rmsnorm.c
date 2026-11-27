#include <math.h>
#include "rmsnorm_internal.h"

int lf_qwen35_rmsnorm_cpu(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon) {
    if (!lf_valid_rmsnorm(out, in, weight, rows, width, epsilon))
        return -1;
    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * width;
        float sum = 0.0f;
        for (size_t col = 0; col < width; ++col)
            sum += in[start + col] * in[start + col];
        float inv_rms = 1.0f / sqrtf(sum / (float)width + epsilon);
        for (size_t col = 0; col < width; ++col)
            out[start + col] = in[start + col] * inv_rms * (1.0f + weight[col]);
    }
    return 0;
}
