#include "ops/ops.h"
#include <math.h>

void rotary_embedding(float *head, size_t rotary, float theta, size_t pos) {
    size_t half = rotary / 2;
    for (size_t i = 0; i < half; ++i) {
        float angle = pos / powf(theta, (float)i / half);
        float cosine = cosf(angle), sine = sinf(angle);
        float left = head[i], right = head[half + i];
        head[i] = left * cosine - right * sine;
        head[half + i] = left * sine + right * cosine;
    }
}

void attention_head(float *out, const float *head, const float *keys, const float *values,
                    size_t h, size_t stride, size_t tokens, float *scores) {
    float maximum = -INFINITY;
    for (size_t t = 0; t < tokens; ++t) {
        float dot = 0;
        for (size_t j = 0; j < h; ++j)
            dot += head[j] * keys[t * stride + j];
        scores[t] = dot / sqrtf(h);
        maximum = fmaxf(maximum, scores[t]);
    }
    float sum = 0;
    for (size_t t = 0; t < tokens; ++t)
        sum += (scores[t] = expf(scores[t] - maximum));
    for (size_t t = 0; t < tokens; ++t) {
        float probability = scores[t] / sum;
        for (size_t j = 0; j < h; ++j)
            out[j] += probability * values[t * stride + j];
    }
}
