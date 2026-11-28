#include "modeling_utils.h"
#include <stdlib.h>

void load_attention(Attention *a, const DecoderConfig *c, const char *dir, const char *p) {
    size_t q = product(c->heads, c->dim), kv = product(c->kv_heads, c->dim);
    size_t packed = product(q, c->output_gate ? 2 : 1);
    a->q = load_decoder_parameter(dir, p, "self_attn.q_proj.weight", packed, c->hidden);
    a->k = load_decoder_parameter(dir, p, "self_attn.k_proj.weight", kv, c->hidden);
    a->v = load_decoder_parameter(dir, p, "self_attn.v_proj.weight", kv, c->hidden);
    a->o = load_decoder_parameter(dir, p, "self_attn.o_proj.weight", c->hidden, q);
    if (c->qkv_bias) {
        a->qb = load_decoder_parameter(dir, p, "self_attn.q_proj.bias", packed, 0);
        a->kb = load_decoder_parameter(dir, p, "self_attn.k_proj.bias", kv, 0);
        a->vb = load_decoder_parameter(dir, p, "self_attn.v_proj.bias", kv, 0);
    }
    if (c->output_bias) {
        a->ob = load_decoder_parameter(dir, p, "self_attn.o_proj.bias", c->hidden, 0);
    }
    if (c->qk_norm) {
        a->qn = load_decoder_parameter(dir, p, "self_attn.q_norm.weight", c->dim, 0);
        a->kn = load_decoder_parameter(dir, p, "self_attn.k_norm.weight", c->dim, 0);
    }
    a->keys = tensor_zeros(product(c->capacity, kv));
    a->values = tensor_zeros(product(c->capacity, kv));
}

void attention_step(Attention *a, const DecoderConfig *c, const float *x, size_t pos, float *out) {
    size_t h = c->dim, qwidth = c->heads * h, kv = c->kv_heads * h;
    size_t stride = c->output_gate ? 2 * h : h;
    float *q = tensor_zeros(c->heads * stride), *mixed = tensor_zeros(qwidth), *scores = tensor_zeros(pos + 1);
    float *k = a->keys + pos * kv, *v = a->values + pos * kv;
    linear(q, x, a->q, a->qb, c->hidden, c->heads * stride);
    linear(k, x, a->k, a->kb, c->hidden, kv);
    linear(v, x, a->v, a->vb, c->hidden, kv);
    for (size_t i = 0; i < c->kv_heads; ++i) {
        float *head = k + i * h;
        if (a->kn)
            normalize(head, head, a->kn, h, c->eps, c->norm_scale);
        rotary_embedding(head, c->rotary, c->theta, pos);
    }
    for (size_t i = 0; i < c->heads; ++i) {
        float *head = q + i * stride;
        if (a->qn)
            normalize(head, head, a->qn, h, c->eps, c->norm_scale);
        rotary_embedding(head, c->rotary, c->theta, pos);
        size_t offset = i / (c->heads / c->kv_heads) * h;
        attention_head(mixed + i*h, head, a->keys + offset, a->values + offset, h, kv, pos+1, scores);
        if (c->output_gate)
            sigmoid_product(mixed + i * h, head + h, h);
    }
    linear(out, mixed, a->o, a->ob, qwidth, c->hidden);
    tensor_free(scores);
    tensor_free(mixed);
    tensor_free(q);
}
