#ifndef LF_RMSNORM_VALUES_H
#define LF_RMSNORM_VALUES_H

#include "lightformer.h"
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif
#define LF_INLINE static __device__ __forceinline__
#else
#include <string.h>
#define LF_INLINE static inline
#endif

LF_INLINE float lf_decode16(uint16_t bits, lf_dtype dtype) {
#if defined(__CUDACC__) || defined(__HIPCC__)
    if (dtype == LF_FP16)
        return __half2float(__ushort_as_half(bits));
    return __uint_as_float((uint32_t)bits << 16);
#else
    if (dtype == LF_FP16) {
        _Float16 half;
        memcpy(&half, &bits, sizeof(bits));
        return (float)half;
    }
    uint32_t word = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
#endif
}

LF_INLINE uint16_t lf_encode16(float value, lf_dtype dtype) {
    uint32_t bits;
#if defined(__CUDACC__) || defined(__HIPCC__)
    if (dtype == LF_FP16)
        return __half_as_ushort(__float2half_rn(value));
    bits = __float_as_uint(value);
#else
    if (dtype == LF_FP16) {
        _Float16 half = (_Float16)value;
        uint16_t raw;
        memcpy(&raw, &half, sizeof(raw));
        return raw;
    }
    memcpy(&bits, &value, sizeof(bits));
#endif
    // Preserve NaNs and round finite values to BF16, ties to even.
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return (uint16_t)(bits >> 16) | 0x40;
    return (uint16_t)((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

LF_INLINE float lf_load(const void *ptr, size_t index, lf_dtype dtype) {
    if (dtype == LF_FP32)
        return ((const float *)ptr)[index];
    return lf_decode16(((const uint16_t *)ptr)[index], dtype);
}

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
    if (fmt.output == LF_FP32)
        ((float *)out)[index] = normalized;
    else
        ((uint16_t *)out)[index] = lf_encode16(normalized, fmt.output);
}

#undef LF_INLINE
#endif
