#include "ops.h"
#include "utils/json.h"
#include <math.h>

void linear(float *out, const float *x, const float *w, const float *bias, size_t in, size_t n) {
    if (lf_linear_cpu(out, x, w, bias, 1, in, n, LF_FP32))
        fail("invalid linear projection");
}

void normalize(float *out, const float *x, const float *w, size_t n, float eps, lf_rmsnorm_scale scale) {
    if (lf_rmsnorm_cpu(out, x, w, 1, n, eps, scale))
        fail("invalid normalization");
}
float sigmoid32(float x) { return 1.0f / (1.0f + expf(-x)); }
