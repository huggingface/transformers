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
#endif
