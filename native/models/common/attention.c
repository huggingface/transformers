#include "decoder.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void load_attention(Attention *a, const DecoderConfig *c, const char *dir, const char *p) {
    size_t q = product(c->heads, c->dim), kv = product(c->kv_heads, c->dim);
    size_t packed = product(q, c->qwen ? 2 : 1);
    a->q = load_parameter(dir, p, "self_attn.q_proj.weight", packed, c->hidden);
    a->k = load_parameter(dir, p, "self_attn.k_proj.weight", kv, c->hidden);
    a->v = load_parameter(dir, p, "self_attn.v_proj.weight", kv, c->hidden);
    a->o = load_parameter(dir, p, "self_attn.o_proj.weight", c->hidden, q);
    if (c->bias) {
        a->qb = load_parameter(dir, p, "self_attn.q_proj.bias", packed, 0);
        a->kb = load_parameter(dir, p, "self_attn.k_proj.bias", kv, 0);
        a->vb = load_parameter(dir, p, "self_attn.v_proj.bias", kv, 0);
        a->ob = load_parameter(dir, p, "self_attn.o_proj.bias", c->hidden, 0);
    }
    if (c->qwen) {
        a->qn = load_parameter(dir, p, "self_attn.q_norm.weight", c->dim, 0);
        a->kn = load_parameter(dir, p, "self_attn.k_norm.weight", c->dim, 0);
    }
    a->keys = floats(product(c->capacity, kv));
    a->values = floats(product(c->capacity, kv));
}

static void rotate(float *head, const DecoderConfig *c, size_t pos) {
    size_t half = c->rotary / 2;
    for (size_t i = 0; i < half; ++i) {
        float angle = pos / powf(c->theta, (float)i / half);
        float cosine = cosf(angle), sine = sinf(angle);
        float left = head[i], right = head[half + i];
        head[i] = left * cosine - right * sine;
        head[half + i] = left * sine + right * cosine;
    }
}

void attention_step(Attention *a, const DecoderConfig *c, const float *x, size_t pos, float *out) {
    size_t h = c->dim, qwidth = c->heads * h, kv = c->kv_heads * h;
    size_t stride = c->qwen ? 2 * h : h;
    float *q = floats(c->heads * stride), *mixed = floats(qwidth), *scores = floats(pos + 1);
    float *k = a->keys + pos * kv, *v = a->values + pos * kv;
    linear(q, x, a->q, a->qb, c->hidden, c->heads * stride);
    linear(k, x, a->k, a->kb, c->hidden, kv);
    linear(v, x, a->v, a->vb, c->hidden, kv);
    for (size_t i = 0; i < c->kv_heads; ++i) {
        float *head = k + i * h;
        if (a->kn)
            normalize(head, head, a->kn, h, c->eps, LF_RMSNORM_WEIGHT_DELTA);
        rotate(head, c, pos);
    }
    for (size_t i = 0; i < c->heads; ++i) {
        float *head = q + i * stride;
        if (a->qn)
            normalize(head, head, a->qn, h, c->eps, LF_RMSNORM_WEIGHT_DELTA);
        rotate(head, c, pos);
        size_t offset = i / (c->heads / c->kv_heads) * h;
        float maximum = -INFINITY;
        for (size_t t = 0; t <= pos; ++t) {
            float dot = 0;
            for (size_t j = 0; j < h; ++j)
                dot += head[j] * a->keys[t * kv + offset + j];
            scores[t] = dot / sqrtf(h);
            maximum = fmaxf(maximum, scores[t]);
        }
        float sum = 0;
        for (size_t t = 0; t <= pos; ++t)
            sum += (scores[t] = expf(scores[t] - maximum));
        for (size_t t = 0; t <= pos; ++t) {
            float probability = scores[t] / sum;
            for (size_t j = 0; j < h; ++j)
                mixed[i * h + j] += probability * a->values[t * kv + offset + j];
        }
        if (c->qwen)
            for (size_t j = 0; j < h; ++j)
                mixed[i * h + j] *= sigmoid32(head[h + j]);
    }
    linear(out, mixed, a->o, a->ob, qwidth, c->hidden);
    free(scores);
    free(mixed);
    free(q);
}
