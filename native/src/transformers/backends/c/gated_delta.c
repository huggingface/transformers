#include "ops/ops.h"
#include <string.h>

void gated_delta_update(float *y, float *state, const float *q, const float *k, const float *v,
                        size_t kh, size_t vh, float decay, float beta, float *delta) {
    // S is [key_dim, value_dim]. Decay the previous memory, then find
    // the part of v that the current key cannot retrieve from it.
    memcpy(delta, v, vh * sizeof(float));
    for (size_t i = 0; i < kh; ++i)
        for (size_t j = 0; j < vh; ++j) {
            state[i * vh + j] *= decay;
            delta[j] -= k[i] * state[i * vh + j];
        }
    for (size_t i = 0; i < kh; ++i)
        for (size_t j = 0; j < vh; ++j) {
            // Rank-one update followed by the query readout.
            state[i * vh + j] += k[i] * (beta * delta[j]);
            y[j] += q[i] * state[i * vh + j];
        }
}
