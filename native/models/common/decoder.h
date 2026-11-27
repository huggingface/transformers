#ifndef LF_DECODER_H
#define LF_DECODER_H
#include "../../checkpoint/reader.h"
#include "lightformer.h"

typedef struct {
    size_t hidden, intermediate, layers, heads, kv_heads, dim, rotary, vocab, capacity;
    size_t key_heads, value_heads, key_dim, value_dim, conv;
    float eps, theta;
    int qwen, bias;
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
} Decoder;

size_t config_size(Json obj, const char *key);
float config_float(Json obj, const char *key, float fallback);
float *load_parameter(const char *dir, const char *prefix, const char *name, size_t rows, size_t cols);
float *load_conv(const char *dir, const char *prefix, size_t channels, size_t kernel);
float *floats(size_t count);
void linear(float *out, const float *x, const float *w, const float *bias, size_t in, size_t n);
void normalize(float *out, const float *x, const float *w, size_t n, float eps, lf_rmsnorm_scale scale);
float sigmoid32(float x);
void load_attention(Attention *a, const DecoderConfig *c, const char *dir, const char *prefix);
void attention_step(Attention *a, const DecoderConfig *c, const float *x, size_t pos, float *out);
void load_delta(DeltaNet *d, const DecoderConfig *c, const char *dir, const char *prefix);
void delta_step(DeltaNet *d, const DecoderConfig *c, const float *x, float *out);
void configure_qwen(DecoderConfig *c, Json config);
Decoder load_decoder(const char *dir, Json config, size_t capacity);
void free_decoder(Decoder *model);
size_t decoder_step(Decoder *model, size_t token, size_t position, int predict);
#endif
