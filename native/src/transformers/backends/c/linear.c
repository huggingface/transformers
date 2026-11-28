#include "ops/tensor_values.h"

int lf_linear_cpu(void *out, const void *in, const void *weight, const void *bias,
                  size_t rows, size_t input_width, size_t output_width, lf_dtype dtype) {
    size_t limit = SIZE_MAX / (dtype == LF_FP32 ? sizeof(float) : sizeof(uint16_t));
    if (!out || !in || !weight || (unsigned)dtype > LF_BF16 || !rows || !input_width || !output_width
        || rows > limit / input_width || rows > limit / output_width || output_width > limit / input_width)
        return -1;
    if (dtype == LF_FP32) {
        const float *x = in, *w = weight, *b = bias;
        float *y = out;
        for (size_t r = 0; r < rows; ++r)
            for (size_t o = 0; o < output_width; ++o) {
                float sum = 0;
                for (size_t i = 0; i < input_width; ++i)
                    sum += x[r * input_width + i] * w[o * input_width + i];
                y[r * output_width + o] = b ? sum + b[o] : sum;
            }
        return 0;
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t o = 0; o < output_width; ++o) {
            float sum = 0;
            for (size_t i = 0; i < input_width; ++i)
                sum += lf_load(in, r * input_width + i, dtype) * lf_load(weight, o * input_width + i, dtype);
            if (bias) sum += lf_load(bias, o, dtype);
            lf_store(out, r * output_width + o, sum, dtype);
        }
    }
    return 0;
}
