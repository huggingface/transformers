#include <cuda_runtime.h>
#include "backends/shared/rmsnorm_kernel.h"

int lf_rmsnorm_forward_cuda(void *out, const void *in, const void *weight,
                           size_t rows, size_t width, float epsilon,
                           lf_rmsnorm_format fmt, void *stream) {
    if (!lf_valid_rmsnorm(out, in, weight, rows, width, epsilon, fmt))
        return -1;
    unsigned blocks = rows > 65535 ? 65535 : (unsigned)rows;
    rmsnorm_rows<<<blocks, rms_threads, 0, (cudaStream_t)stream>>>(out, in, weight, rows, width, epsilon, fmt);
    return (int)cudaGetLastError();
}

int lf_rmsnorm_cuda(float *out, const float *in, const float *weight,
                          size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale) {
    lf_rmsnorm_format fmt = { LF_FP32, LF_FP32, LF_FP32, scale, 0 };
    return lf_rmsnorm_forward_cuda(out, in, weight, rows, width, epsilon, fmt, NULL);
}

int lf_qwen35_rmsnorm_cuda(float *out, const float *in, const float *weight,
                          size_t rows, size_t width, float epsilon) {
    return lf_rmsnorm_cuda(out, in, weight, rows, width, epsilon, LF_RMSNORM_WEIGHT_DELTA);
}
