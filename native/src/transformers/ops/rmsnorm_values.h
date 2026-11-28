#ifndef LF_RMSNORM_VALUES_H
#define LF_RMSNORM_VALUES_H
#include "tensor_values.h"

LF_INLINE void lf_finish(void *out, const void *weight, size_t index, size_t col,
                         float normalized, lf_rmsnorm_format fmt) {
    if (fmt.round_before_scale && fmt.input != LF_FP32)
        normalized = lf_decode16(lf_encode16(normalized, fmt.input), fmt.input);
    if (fmt.scale != LF_RMSNORM_UNIT) {
        float gain = lf_load(weight, col, fmt.weight);
        if (fmt.scale == LF_RMSNORM_WEIGHT_DELTA)
            gain += 1.0f;
        normalized *= gain;
    }
    lf_store(out, index, normalized, fmt.output);
}

#endif
