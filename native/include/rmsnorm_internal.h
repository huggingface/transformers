#ifndef LF_RMSNORM_INTERNAL_H
#define LF_RMSNORM_INTERNAL_H

#include <float.h>
#include <stdint.h>
#include "lightformer.h"

static inline int lf_valid_rmsnorm(float *out, const float *in, const float *weight,
                                  size_t rows, size_t width, float epsilon, lf_rmsnorm_scale scale) {
    int valid_scale = (scale == LF_RMSNORM_UNIT && !weight)
                      || ((scale == LF_RMSNORM_WEIGHT || scale == LF_RMSNORM_WEIGHT_DELTA) && weight);
    return out && in && valid_scale && width && rows && rows <= SIZE_MAX / sizeof(float) / width
           && epsilon > 0.0f && epsilon <= FLT_MAX;
}

#endif
