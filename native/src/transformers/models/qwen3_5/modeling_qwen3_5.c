#include "modeling_utils.h"
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float *load_conv(const char *dir, const char *prefix, size_t channels, size_t kernel) {
    char key[240];
    snprintf(key, sizeof(key), "%slinear_attn.conv1d.weight", prefix);
    Tensor t = open_tensor(dir, key);
    if (t.rank != 3 || t.shape[0] != channels || t.shape[1] != 1 || t.shape[2] != kernel)
        fail("unexpected convolution shape");
    return unpack_decoder_parameter(&t, product(channels, kernel));
}

void configure_qwen(DecoderConfig *c, Json j) {
    c->hybrid = 1;
    c->output_gate = 1;
    c->qk_norm = 1;
    c->norm_scale = LF_RMSNORM_WEIGHT_DELTA;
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
    d->qkv = load_decoder_parameter(dir, p, "linear_attn.in_proj_qkv.weight", ch, c->hidden);
    d->z = load_decoder_parameter(dir, p, "linear_attn.in_proj_z.weight", v, c->hidden);
    d->a = load_decoder_parameter(dir, p, "linear_attn.in_proj_a.weight", c->value_heads, c->hidden);
    d->b = load_decoder_parameter(dir, p, "linear_attn.in_proj_b.weight", c->value_heads, c->hidden);
    d->log_a = load_decoder_parameter(dir, p, "linear_attn.A_log", c->value_heads, 0);
    d->dt = load_decoder_parameter(dir, p, "linear_attn.dt_bias", c->value_heads, 0);
    d->conv = load_conv(dir, p, ch, c->conv);
    d->norm = load_decoder_parameter(dir, p, "linear_attn.norm.weight", c->value_dim, 0);
    d->out = load_decoder_parameter(dir, p, "linear_attn.out_proj.weight", c->hidden, v);
    d->history = tensor_zeros(product(ch, c->conv));
    d->state = tensor_zeros(product(v, c->key_dim));
}

void delta_step(DeltaNet *d, const DecoderConfig *c, const float *x, float *out) {
    size_t ch = channels(c), kh = c->key_dim, vh = c->value_dim;
    size_t kw = c->key_heads * kh, vw = c->value_heads * vh;
    float *qkv = tensor_zeros(ch), *z = tensor_zeros(vw), *result = tensor_zeros(vw);
    float *a = tensor_zeros(c->value_heads), *b = tensor_zeros(c->value_heads);
    linear(qkv, x, d->qkv, NULL, c->hidden, ch);
    linear(z, x, d->z, NULL, c->hidden, vw);
    linear(a, x, d->a, NULL, c->hidden, c->value_heads);
    linear(b, x, d->b, NULL, c->hidden, c->value_heads);
    conv_step(qkv, d->history, d->conv, ch, c->conv);
    for (size_t i = 0; i < c->key_heads; ++i) {
        unit_vector(qkv + i * kh, kh, 1 / sqrtf(kh));
        unit_vector(qkv + kw + i * kh, kh, 1);
    }
    for (size_t h = 0; h < c->value_heads; ++h) {
        size_t group = h / (c->value_heads / c->key_heads);
        float *q = qkv + group * kh, *k = q + kw, *v = qkv + 2 * kw + h * vh;
        float *state = d->state + h * vh * kh, *y = result + h * vh;
        delta_head(y, state, q, k, v, kh, vh, a + h, d->dt + h, d->log_a + h, b + h);
        normalize(y, y, d->norm, vh, c->eps, LF_RMSNORM_WEIGHT);
        silu_product(y, z + h * vh, y, vh);
    }
    linear(out, result, d->out, NULL, vw, c->hidden);
    tensor_free(qkv);
    tensor_free(z);
    tensor_free(result);
    tensor_free(a);
    tensor_free(b);
}
