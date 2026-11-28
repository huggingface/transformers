#include "ops/ops.h"
#include "core_model_loading.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

float *adopt(float *host, size_t count) {
    (void)count;
    return host;
}
float *tensor_zeros(size_t count) { return floats(count); }
void tensor_free(float *ptr) { free(ptr); }
void tensor_copy(float *dst, const float *src, size_t count) { memcpy(dst, src, count * sizeof(float)); }

void mark_seen(float *seen, size_t token) { seen[token] = 1.0f; }

void apply_repetition_penalty(float *logits, const float *seen, size_t count, float penalty) {
    for (size_t i = 0; i < count; ++i) {
        if (seen[i])
            logits[i] = logits[i] < 0 ? logits[i] * penalty : logits[i] / penalty;
    }
}

size_t top_token(const float *logits, size_t count) {
    size_t best = 0;
    for (size_t j = 1; j < count; ++j)
        if (logits[j] > logits[best])
            best = j;
    return best;
}
void residual(float *x, const float *y, size_t count) {
    for (size_t j = 0; j < count; ++j)
        x[j] += y[j];
}
void silu_product(float *out, const float *gate, const float *value, size_t count) {
    for (size_t j = 0; j < count; ++j)
        out[j] = gate[j] * sigmoid32(gate[j]) * value[j];
}
void sigmoid_product(float *out, const float *gate, size_t count) {
    for (size_t j = 0; j < count; ++j)
        out[j] *= sigmoid32(gate[j]);
}
void conv_step(float *qkv, float *past, const float *weight, size_t ch, size_t kernel) {
    for (size_t i = 0; i < ch; ++i) {
        float *history = past + i * kernel;
        memmove(history, history + 1, (kernel - 1) * sizeof(float));
        history[kernel - 1] = qkv[i];
        float sum = 0;
        for (size_t j = 0; j < kernel; ++j)
            sum += history[j] * weight[i * kernel + j];
        qkv[i] = sum * sigmoid32(sum);
    }
}
void unit_vector(float *x, size_t n, float scale) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += x[i] * x[i];
    scale /= sqrtf(sum + 1e-6f);
    for (size_t i = 0; i < n; ++i)
        x[i] *= scale;
}

void delta_head(float *y, float *state, const float *q, const float *k, const float *v, size_t kh, size_t vh,
                const float *a, const float *dt_bias, const float *log_a, const float *b) {
    float dt = *a + *dt_bias;
    float softplus = fmaxf(dt, 0) + log1pf(expf(-fabsf(dt)));
    float decay = expf(-expf(*log_a) * softplus);
    float *delta = floats(vh);
    gated_delta_update(y, state, q, k, v, kh, vh, decay, sigmoid32(*b), delta);
    free(delta);
}
