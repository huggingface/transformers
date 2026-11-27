#include "decoder.h"
#include "tensor_values.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

size_t config_size(Json obj, const char *key) {
    size_t n = unsigned_value(member(obj, key));
    if (!n)
        fail("invalid zero dimension: %s", key);
    return n;
}

float config_float(Json obj, const char *key, float fallback) {
    Json j = member(obj, key);
    if (!j.p)
        return fallback;
    char *end;
    float n = strtof(j.p, &end);
    if (end != j.end || !isfinite(n) || n <= 0)
        fail("invalid %s", key);
    return n;
}

float *floats(size_t count) { return allocate(count, sizeof(float)); }

static float *unpack(Tensor *t, size_t count) {
    lf_dtype dtype;
    if (!strcmp(t->dtype, "F32"))
        dtype = LF_FP32;
    else if (!strcmp(t->dtype, "BF16"))
        dtype = LF_BF16;
    else if (!strcmp(t->dtype, "F16"))
        dtype = LF_FP16;
    else
        fail("unsupported parameter dtype: %s", t->dtype);
    size_t bytes = product(count, dtype == LF_FP32 ? 4 : 2);
    if (bytes != t->bytes)
        fail("inconsistent parameter byte count");
    float *result = floats(count);
    void *raw = dtype == LF_FP32 ? result : allocate(bytes, 1);
    if (fseek(t->file, t->offset, SEEK_SET) || fread(raw, 1, bytes, t->file) != bytes)
        fail("could not read parameter");
    if (raw != result) {
        for (size_t i = 0; i < count; ++i)
            result[i] = lf_load(raw, i, dtype);
        free(raw);
    }
    close_tensor(t);
    return result;
}

float *load_parameter(const char *dir, const char *prefix, const char *name, size_t rows, size_t cols) {
    char key[240];
    snprintf(key, sizeof(key), "%s%s", prefix, name);
    Tensor t = open_tensor(dir, key);
    if (t.rank != (cols ? 2u : 1u) || t.shape[0] != rows || (cols && t.shape[1] != cols))
        fail("unexpected parameter shape: %s", key);
    return unpack(&t, product(rows, cols ? cols : 1));
}

float *load_conv(const char *dir, const char *prefix, size_t channels, size_t kernel) {
    char key[240];
    snprintf(key, sizeof(key), "%slinear_attn.conv1d.weight", prefix);
    Tensor t = open_tensor(dir, key);
    if (t.rank != 3 || t.shape[0] != channels || t.shape[1] != 1 || t.shape[2] != kernel)
        fail("unexpected convolution shape");
    return unpack(&t, product(channels, kernel));
}

void linear(float *out, const float *x, const float *w, const float *bias, size_t in, size_t n) {
    if (lf_linear_cpu(out, x, w, bias, 1, in, n, LF_FP32))
        fail("invalid linear projection");
}

void normalize(float *out, const float *x, const float *w, size_t n, float eps, lf_rmsnorm_scale scale) {
    if (lf_rmsnorm_cpu(out, x, w, 1, n, eps, scale))
        fail("invalid normalization");
}
float sigmoid32(float x) { return 1.0f / (1.0f + expf(-x)); }

Decoder load_decoder(const char *dir, Json root, size_t capacity) {
    Decoder m = {0};
    DecoderConfig *c = &m.cfg;
    char *type = string_value(member(root, "model_type"));
    c->qwen = !strcmp(type, "qwen3_5") || !strcmp(type, "qwen3_5_text");
    if (!c->qwen && strcmp(type, "llama"))
        fail("unsupported model_type: %s", type);
    Json j = member(root, "text_config");
    if (!j.p)
        j = root;
    Json activation = member(j, "hidden_act");
    if (activation.p && strncmp(activation.p, "\"silu\"", 6))
        fail("generation requires SiLU MLP");
    Json mlp_bias = member(j, "mlp_bias"), interleaved = member(j, "rope_interleaved");
    if ((mlp_bias.p && *mlp_bias.p == 't') || (interleaved.p && *interleaved.p == 't'))
        fail("unsupported MLP bias or interleaved RoPE");
    c->hidden = config_size(j, "hidden_size");
    c->layers = config_size(j, "num_hidden_layers");
    c->intermediate = config_size(j, "intermediate_size");
    c->heads = config_size(j, "num_attention_heads");
    Json kv = member(j, "num_key_value_heads"), dim = member(j, "head_dim");
    c->kv_heads = kv.p && *kv.p != 'n' ? unsigned_value(kv) : c->heads;
    c->dim = dim.p && *dim.p != 'n' ? unsigned_value(dim) : c->hidden / c->heads;
    if (!c->dim || !c->kv_heads || c->heads % c->kv_heads)
        fail("invalid attention dimensions");
    c->vocab = config_size(j, "vocab_size");
    c->capacity = capacity;
    if (capacity > config_size(j, "max_position_embeddings"))
        fail("requested context too long");
    c->eps = config_float(j, "rms_norm_eps", 1e-6f);
    Json rope = member(j, "rope_parameters");
    if (!rope.p)
        rope = j;
    Json scaling = member(j, "rope_scaling");
    Json rt = member(rope, "rope_type");
    if ((rt.p && strncmp(rt.p, "\"default\"", 9)) || (scaling.p && *scaling.p != 'n'))
        fail("generation supports default RoPE");
    c->theta = config_float(rope, "rope_theta", 10000);
    float fraction = config_float(rope, "partial_rotary_factor", 1);
    if (fraction > 1)
        fail("invalid rotary fraction");
    c->rotary = c->dim * fraction;
    if (!c->rotary || c->rotary % 2)
        fail("invalid rotary dimension");
    Json bias = member(j, "attention_bias");
    c->bias = bias.p && *bias.p == 't';
    Json types = member(j, "layer_types");
    if (c->qwen)
        configure_qwen(c, j);
    const char *prefix = !strcmp(type, "qwen3_5") ? "model.language_model." : "model.";
    free(type);
    char embedding_name[100];
    snprintf(embedding_name, sizeof(embedding_name), "%sembed_tokens.weight", prefix);
    Json tied = member(j, "tie_word_embeddings");
    if (!tied.p)
        tied = member(root, "tie_word_embeddings");
    int share = tied.p && *tied.p == 't';
    Tensor embed = open_optional_tensor(dir, embedding_name);
    if (embed.file) {
        if (embed.rank != 2 || embed.shape[0] != c->vocab || embed.shape[1] != c->hidden)
            fail("invalid embeddings shape");
        m.embeddings = unpack(&embed, product(c->vocab, c->hidden));
    } else if (!share)
        fail("missing untied embeddings");
    Tensor head = open_optional_tensor(dir, "lm_head.weight");
    if (head.file) {
        if (head.rank != 2 || head.shape[0] != c->vocab || head.shape[1] != c->hidden)
            fail("invalid lm_head");
        m.head = unpack(&head, product(c->vocab, c->hidden));
        if (!m.embeddings)
            m.embeddings = m.head;
    } else {
        if (!share || !m.embeddings)
            fail("missing lm_head");
        m.head = m.embeddings;
    }
    m.norm = load_parameter(dir, prefix, "norm.weight", c->hidden, 0);
    m.layer = allocate(c->layers, sizeof(*m.layer));
    for (size_t i = 0; i < c->layers; ++i) {
        char path[100];
        snprintf(path, sizeof(path), "%slayers.%zu.", prefix, i);
        DecoderLayer *l = m.layer + i;
        l->pre = load_parameter(dir, path, "input_layernorm.weight", c->hidden, 0);
        l->post = load_parameter(dir, path, "post_attention_layernorm.weight", c->hidden, 0);
        l->gate = load_parameter(dir, path, "mlp.gate_proj.weight", c->intermediate, c->hidden);
        l->up = load_parameter(dir, path, "mlp.up_proj.weight", c->intermediate, c->hidden);
        l->down = load_parameter(dir, path, "mlp.down_proj.weight", c->hidden, c->intermediate);
        if (c->qwen) {
            Json entry = json_next(&types, '[');
            char *kind = string_value(entry);
            l->recurrent = !strcmp(kind, "linear_attention");
            if (!l->recurrent && strcmp(kind, "full_attention"))
                fail("unknown layer type: %s", kind);
            free(kind);
        }
        if (l->recurrent)
            load_delta(&l->delta, c, dir, path);
        else
            load_attention(&l->attention, c, dir, path);
    }
    if (c->qwen && json_next(&types, '[').p)
        fail("too many layer_types");
    return m;
}

size_t decoder_step(Decoder *m, size_t id, size_t pos, int predict) {
    DecoderConfig *c = &m->cfg;
    if (id >= c->vocab || pos >= c->capacity)
        fail("token or position out of range");
    float *x = floats(c->hidden), *n = floats(c->hidden), *y = floats(c->hidden);
    float *gate = floats(c->intermediate), *up = floats(c->intermediate);
    memcpy(x, m->embeddings + id * c->hidden, c->hidden * sizeof(float));
    lf_rmsnorm_scale scale = c->qwen ? LF_RMSNORM_WEIGHT_DELTA : LF_RMSNORM_WEIGHT;
    for (size_t i = 0; i < c->layers; ++i) {
        DecoderLayer *l = m->layer + i;
        normalize(n, x, l->pre, c->hidden, c->eps, scale);
        if (l->recurrent)
            delta_step(&l->delta, c, n, y);
        else
            attention_step(&l->attention, c, n, pos, y);
        for (size_t j = 0; j < c->hidden; ++j)
            x[j] += y[j];
        normalize(n, x, l->post, c->hidden, c->eps, scale);
        linear(gate, n, l->gate, NULL, c->hidden, c->intermediate);
        linear(up, n, l->up, NULL, c->hidden, c->intermediate);
        for (size_t j = 0; j < c->intermediate; ++j)
            gate[j] *= sigmoid32(gate[j]) * up[j];
        linear(y, gate, l->down, NULL, c->intermediate, c->hidden);
        for (size_t j = 0; j < c->hidden; ++j)
            x[j] += y[j];
    }
    size_t best = 0;
    if (predict) {
        normalize(n, x, m->norm, c->hidden, c->eps, scale);
        float *logits = floats(c->vocab);
        linear(logits, n, m->head, NULL, c->hidden, c->vocab);
        for (size_t j = 1; j < c->vocab; ++j)
            if (logits[j] > logits[best])
                best = j;
        free(logits);
    }
    free(x);
    free(n);
    free(y);
    free(gate);
    free(up);
    return best;
}

void free_decoder(Decoder *m) {
    for (size_t i = 0; i < m->cfg.layers; ++i) {
        DecoderLayer *l = m->layer + i;
        Attention *a = &l->attention;
        DeltaNet *d = &l->delta;
        free(l->pre);
        free(l->post);
        free(l->gate);
        free(l->up);
        free(l->down);
        free(a->q);
        free(a->k);
        free(a->v);
        free(a->o);
        free(a->qn);
        free(a->kn);
        free(a->qb);
        free(a->kb);
        free(a->vb);
        free(a->ob);
        free(a->keys);
        free(a->values);
        free(d->qkv);
        free(d->z);
        free(d->a);
        free(d->b);
        free(d->conv);
        free(d->log_a);
        free(d->dt);
        free(d->norm);
        free(d->out);
        free(d->history);
        free(d->state);
    }
    if (m->head != m->embeddings)
        free(m->head);
    free(m->embeddings);
    free(m->norm);
    free(m->layer);
}
