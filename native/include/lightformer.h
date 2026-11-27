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
