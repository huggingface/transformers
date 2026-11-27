#ifndef LF_RMSNORM_INTERNAL_H
#define LF_RMSNORM_INTERNAL_H

#include <float.h>
#include <stdint.h>
#include "lightformer.h"

static inline int lf_valid_rmsnorm(float *out, const float *in, const float *weight,
                                  size_t rows, size_t width, float epsilon) {
    return out && in && weight && width && rows && rows <= SIZE_MAX / sizeof(float) / width
           && epsilon > 0.0f && epsilon <= FLT_MAX;
}

#endif
