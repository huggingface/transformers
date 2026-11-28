#ifndef LF_OPS_H
#define LF_OPS_H
#include "lightformer.h"

void linear(float *out, const float *x, const float *w, const float *bias, size_t in, size_t n);
void normalize(float *out, const float *x, const float *w, size_t n, float eps, lf_rmsnorm_scale scale);
float sigmoid32(float x);
void rotary_embedding(float *head, size_t rotary, float theta, size_t pos);
/* Accumulates into one zeroed head, using token-major cached keys and values. */
void attention_head(float *out, const float *head, const float *keys, const float *values,
                    size_t h, size_t stride, size_t tokens, float *scores);
void gated_delta_update(float *y, float *state, const float *q, const float *k, const float *v,
                        size_t kh, size_t vh, float decay, float beta, float *delta);

/* Decoder tensors belong to the linked backend. adopt transfers ownership
 * of a malloc-backed, host-side FP32 checkpoint buffer. */
float *adopt(float *host, size_t count);
float *tensor_zeros(size_t count);
void tensor_free(float *ptr);
void tensor_copy(float *dst, const float *src, size_t count);
void mark_seen(float *seen, size_t token);
void apply_repetition_penalty(float *logits, const float *seen, size_t count, float penalty);
size_t top_token(const float *logits, size_t count);
void residual(float *x, const float *y, size_t count);
void silu_product(float *out, const float *gate, const float *value, size_t count);
void sigmoid_product(float *out, const float *gate, size_t count);
void conv_step(float *qkv, float *history, const float *weight, size_t channels, size_t kernel);
void unit_vector(float *x, size_t n, float scale);
void delta_head(float *y, float *state, const float *q, const float *k, const float *v,
                size_t kh, size_t vh, const float *a, const float *dt_bias,
                const float *log_a, const float *b);
#endif
