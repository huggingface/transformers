#ifndef LF_DECODER_H
#define LF_DECODER_H
#include "core_model_loading.h"
#include "configuration_utils.h"
#include "ops/ops.h"

typedef struct {
    size_t hidden, intermediate, layers, heads, kv_heads, dim, rotary, vocab, capacity;
    size_t key_heads, value_heads, key_dim, value_dim, conv;
    float eps, theta;
    int hybrid, output_gate, qk_norm, qkv_bias, output_bias;
    lf_rmsnorm_scale norm_scale;
} DecoderConfig;

typedef struct {
    float *q, *k, *v, *o, *qn, *kn, *qb, *kb, *vb, *ob, *keys, *values;
} Attention;
typedef struct {
    float *qkv, *z, *a, *b, *conv, *log_a, *dt, *norm, *out, *history, *state;
} DeltaNet;
typedef struct {
    float *pre, *post, *gate, *up, *down;
    Attention attention;
    DeltaNet delta;
    int recurrent;
} DecoderLayer;

typedef struct {
    DecoderConfig cfg;
    DecoderLayer *layer;
    float *embeddings, *norm, *head;
    float *seen_tokens, repetition_penalty;
} Decoder;

float *load_decoder_parameter(const char *dir, const char *prefix, const char *name, size_t rows, size_t cols);
float *unpack_decoder_parameter(Tensor *tensor, size_t count);
void load_attention(Attention *a, const DecoderConfig *c, const char *dir, const char *prefix);
void attention_step(Attention *a, const DecoderConfig *c, const float *x, size_t pos, float *out);
void load_delta(DeltaNet *d, const DecoderConfig *c, const char *dir, const char *prefix);
void delta_step(DeltaNet *d, const DecoderConfig *c, const float *x, float *out);
void configure_qwen2(DecoderConfig *c);
void configure_qwen3(DecoderConfig *c);
void configure_qwen(DecoderConfig *c, Json config);
Decoder load_decoder(const char *dir, Json config, size_t capacity);
void free_decoder(Decoder *model);
size_t decoder_step(Decoder *model, size_t token, size_t position, int predict);
#endif
