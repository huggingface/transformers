#ifndef LF_RMSNORM_INTERNAL_H
#define LF_RMSNORM_INTERNAL_H

#include <float.h>
#include <stdint.h>
#include "lightformer.h"

static inline int lf_valid_rmsnorm(void *out, const void *in, const void *weight,
                                  size_t rows, size_t width, float epsilon, lf_rmsnorm_format fmt) {
    lf_rmsnorm_scale scale = fmt.scale;
    int valid_scale = (scale == LF_RMSNORM_UNIT && !weight)
                      || ((scale == LF_RMSNORM_WEIGHT || scale == LF_RMSNORM_WEIGHT_DELTA) && weight);
    return (unsigned)fmt.input <= LF_BF16 && (unsigned)fmt.weight <= LF_BF16
           && (unsigned)fmt.output <= LF_BF16 && (out != in || fmt.input == fmt.output)
           && out && in && valid_scale && width && rows && rows <= SIZE_MAX / sizeof(float) / width
           && epsilon > 0.0f && epsilon <= FLT_MAX;
}

#endif
