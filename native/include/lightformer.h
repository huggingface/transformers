#ifndef LIGHTFORMER_H
#define LIGHTFORMER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LF_RMSNORM_UNIT,          /* scale = 1, pass NULL for weight */
    LF_RMSNORM_WEIGHT,        /* scale = weight[col] */
    LF_RMSNORM_WEIGHT_DELTA   /* scale = 1 + weight[col] */
} lf_rmsnorm_scale;

typedef enum { LF_FP32, LF_FP16, LF_BF16 } lf_dtype;

/* Y = X W^T + bias, contiguous rows, W[output_width, input_width].
 * All buffers share dtype, output is disjoint, bias may be NULL.
 * Accumulate in float32 and round once to the output dtype. */
int lf_linear_cpu(void *out, const void *in, const void *weight, const void *bias,
                  size_t rows, size_t input_width, size_t output_width, lf_dtype dtype);

typedef struct {
    lf_dtype input, weight, output;
    lf_rmsnorm_scale scale;
    int round_before_scale;
} lf_rmsnorm_format;

typedef enum { LF_LLAMA_RMSNORM, LF_GEMMA_RMSNORM } lf_rmsnorm_layer;

/* Select the model's cast order, checkpoint convention and result dtype. */
int lf_model_rmsnorm_format(lf_rmsnorm_layer layer, lf_dtype input, lf_dtype weight,
                            lf_rmsnorm_format *format);

/* Typed forward for contiguous buffers. Sixteen-bit elements are encoded
 * as IEEE binary16 or bfloat16. Each buffer uses its declared format.
 * In-place operation requires matching input and output formats.
 * stream is a native CUDA/HIP stream handle or NULL for the default stream.
 * CPU calls require NULL. Return zero on success. */
int lf_rmsnorm_forward_cpu(void *out, const void *in, const void *weight,
                           size_t rows, size_t width, float epsilon,
                           lf_rmsnorm_format format, void *stream);
int lf_rmsnorm_forward_cuda(void *out, const void *in, const void *weight,
                           size_t rows, size_t width, float epsilon,
                           lf_rmsnorm_format format, void *stream);
int lf_rmsnorm_forward_hip(void *out, const void *in, const void *weight,
                           size_t rows, size_t width, float epsilon,
                           lf_rmsnorm_format format, void *stream);

/* Normalize contiguous float32 rows over their last dimension, then apply
 * the selected scale. Pass the layer's epsilon (finite and positive).
 * rows and width must be positive. Input and output may be identical.
 * A weight vector has width elements and must not overlap the output.
 * Return zero on success. GPU calls enqueue on the default stream using
 * caller-owned device pointers; the caller manages synchronization. */
int lf_rmsnorm_cpu(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale);
int lf_rmsnorm_cuda(float *out, const float *in, const float *weight,
                          size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale);
int lf_rmsnorm_hip(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale);

/* Compatibility entry points for callers using the original delta scale. */
int lf_qwen35_rmsnorm_cpu(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon);
int lf_qwen35_rmsnorm_cuda(float *out, const float *in, const float *weight,
                          size_t rows, size_t width, float epsilon);
int lf_qwen35_rmsnorm_hip(float *out, const float *in, const float *weight,
                         size_t rows, size_t width, float epsilon);

#ifdef __cplusplus
}
#endif
#endif
