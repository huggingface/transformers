#include "../common/decoder.h"
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void configure_qwen(DecoderConfig *c, Json j) {
    c->key_heads = config_size(j, "linear_num_key_heads");
    c->value_heads = config_size(j, "linear_num_value_heads");
    c->key_dim = config_size(j, "linear_key_head_dim");
    c->value_dim = config_size(j, "linear_value_head_dim");
    c->conv = config_size(j, "linear_conv_kernel_dim");
    if (c->value_heads % c->key_heads)
        fail("invalid recurrent head grouping");
}

static size_t channels(const DecoderConfig *c) {
    size_t k = product(c->key_heads, c->key_dim), v = product(c->value_heads, c->value_dim);
    if (k > (SIZE_MAX - v) / 2)
        fail("linear attention channel overflow");
    return 2 * k + v;
}

void load_delta(DeltaNet *d, const DecoderConfig *c, const char *dir, const char *p) {
    size_t ch = channels(c), v = product(c->value_dim, c->value_heads);
    d->qkv = load_parameter(dir, p, "linear_attn.in_proj_qkv.weight", ch, c->hidden);
    d->z = load_parameter(dir, p, "linear_attn.in_proj_z.weight", v, c->hidden);
    d->a = load_parameter(dir, p, "linear_attn.in_proj_a.weight", c->value_heads, c->hidden);
    d->b = load_parameter(dir, p, "linear_attn.in_proj_b.weight", c->value_heads, c->hidden);
    d->log_a = load_parameter(dir, p, "linear_attn.A_log", c->value_heads, 0);
    d->dt = load_parameter(dir, p, "linear_attn.dt_bias", c->value_heads, 0);
    d->conv = load_conv(dir, p, ch, c->conv);
    d->norm = load_parameter(dir, p, "linear_attn.norm.weight", c->value_dim, 0);
    d->out = load_parameter(dir, p, "linear_attn.out_proj.weight", c->hidden, v);
    d->history = floats(product(ch, c->conv));
    d->state = floats(product(v, c->key_dim));
}

static void unit_vector(float *x, size_t n, float scale) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += x[i] * x[i];
    scale /= sqrtf(sum + 1e-6f);
    for (size_t i = 0; i < n; ++i)
        x[i] *= scale;
}

void delta_step(DeltaNet *d, const DecoderConfig *c, const float *x, float *out) {
    size_t ch = channels(c), kh = c->key_dim, vh = c->value_dim;
    size_t kw = c->key_heads * kh, vw = c->value_heads * vh;
    float *qkv = floats(ch), *z = floats(vw), *result = floats(vw);
    float *a = floats(c->value_heads), *b = floats(c->value_heads), *delta = floats(vh);
    linear(qkv, x, d->qkv, NULL, c->hidden, ch);
    linear(z, x, d->z, NULL, c->hidden, vw);
    linear(a, x, d->a, NULL, c->hidden, c->value_heads);
    linear(b, x, d->b, NULL, c->hidden, c->value_heads);
    for (size_t i = 0; i < ch; ++i) {
        float *history = d->history + i * c->conv;
        memmove(history, history + 1, (c->conv - 1) * sizeof(float));
        history[c->conv - 1] = qkv[i];
        float sum = 0;
        for (size_t j = 0; j < c->conv; ++j)
            sum += history[j] * d->conv[i * c->conv + j];
        qkv[i] = sum * sigmoid32(sum);
    }
    for (size_t i = 0; i < c->key_heads; ++i) {
        unit_vector(qkv + i * kh, kh, 1 / sqrtf(kh));
        unit_vector(qkv + kw + i * kh, kh, 1);
    }
    for (size_t h = 0; h < c->value_heads; ++h) {
        size_t group = h / (c->value_heads / c->key_heads);
        float *q = qkv + group * kh, *k = q + kw, *v = qkv + 2 * kw + h * vh;
        float *state = d->state + h * vh * kh, *y = result + h * vh;
        float dt = a[h] + d->dt[h];
        float softplus = fmaxf(dt, 0) + log1pf(expf(-fabsf(dt)));
        float decay = expf(-expf(d->log_a[h]) * softplus), beta = sigmoid32(b[h]);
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
        normalize(y, y, d->norm, vh, c->eps, LF_RMSNORM_WEIGHT);
        for (size_t j = 0; j < vh; ++j) {
            float gate = z[h * vh + j];
            y[j] *= gate * sigmoid32(gate);
        }
    }
    linear(out, result, d->out, NULL, vw, c->hidden);
    free(qkv);
    free(z);
    free(result);
    free(a);
    free(b);
    free(delta);
}
