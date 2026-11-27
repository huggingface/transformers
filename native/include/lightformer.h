#ifndef LIGHTFORMER_H
#define LIGHTFORMER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Qwen3.5 RMSNorm on contiguous float32 rows. The checkpoint stores a
 * scale delta, so each output column is multiplied by (1 + weight[i]).
 * Input and output may be identical. Weight must not overlap output.
 * rows and width must be positive, epsilon finite and positive.
 * Each function returns zero on success. GPU functions expect device
 * pointers and enqueue on the device's default stream. Synchronization
 * and allocation belong to the caller so data can stay on the device. */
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
