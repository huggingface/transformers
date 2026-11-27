#include <hip/hip_runtime.h>
#include "../gpu/rmsnorm_kernel.h"

int lf_qwen35_rmsnorm_hip(float *out, const float *in, const float *weight,
                          size_t rows, size_t width, float epsilon) {
    if (!lf_valid_rmsnorm(out, in, weight, rows, width, epsilon))
        return -1;
    unsigned blocks = rows > 65535 ? 65535 : (unsigned)rows;
    rmsnorm_rows<<<blocks, rms_threads>>>(out, in, weight, rows, width, epsilon);
    return (int)hipGetLastError();
}
