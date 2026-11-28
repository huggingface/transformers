#include "modeling_utils.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

float *load_decoder_parameter(const char *dir, const char *prefix, const char *name, size_t rows, size_t cols) {
    size_t count = product(rows, cols ? cols : 1);
    return adopt(load_parameter(dir, prefix, name, rows, cols), count);
}

float *unpack_decoder_parameter(Tensor *tensor, size_t count) {
    return adopt(unpack_parameter(tensor, count), count);
}

Decoder load_decoder(const char *dir, Json root, size_t capacity) {
    Decoder m = {0};
    DecoderConfig *c = &m.cfg;
    char *type = string_value(member(root, "model_type"));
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
    c->qkv_bias = c->output_bias = bias.p && *bias.p == 't';
    Json types = member(j, "layer_types");
    c->norm_scale = LF_RMSNORM_WEIGHT;
    if (!strcmp(type, "qwen2") || !strcmp(type, "qwen3")) {
        Json sliding = member(j, "use_sliding_window");
        if (sliding.p && *sliding.p == 't')
            fail("sliding-window attention is unsupported");
        if (types.p && *types.p != 'n') {
            Json layers = types;
            for (size_t i = 0; i < c->layers; ++i) {
                Json entry = json_next(&layers, '[');
                if (!entry.p)
                    fail("too few layer_types");
                char *kind = string_value(entry);
                if (strcmp(kind, "full_attention"))
                    fail("unsupported attention layer: %s", kind);
                free(kind);
            }
            if (json_next(&layers, '[').p)
                fail("too many layer_types");
        }
        if (!strcmp(type, "qwen2"))
            configure_qwen2(c);
        else
            configure_qwen3(c);
    } else if (!strcmp(type, "qwen3_5") || !strcmp(type, "qwen3_5_text")) {
        configure_qwen(c, j);
    } else if (strcmp(type, "llama")) {
        fail("unsupported model_type: %s", type);
    }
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
        m.embeddings = unpack_decoder_parameter(&embed, product(c->vocab, c->hidden));
    } else if (!share)
        fail("missing untied embeddings");
    Tensor head = open_optional_tensor(dir, "lm_head.weight");
    if (head.file) {
        if (head.rank != 2 || head.shape[0] != c->vocab || head.shape[1] != c->hidden)
            fail("invalid lm_head");
        m.head = unpack_decoder_parameter(&head, product(c->vocab, c->hidden));
        if (!m.embeddings)
            m.embeddings = m.head;
    } else {
        if (!share || !m.embeddings)
            fail("missing lm_head");
        m.head = m.embeddings;
    }
    m.norm = load_decoder_parameter(dir, prefix, "norm.weight", c->hidden, 0);
    m.layer = allocate(c->layers, sizeof(*m.layer));
    for (size_t i = 0; i < c->layers; ++i) {
        char path[100];
        snprintf(path, sizeof(path), "%slayers.%zu.", prefix, i);
        DecoderLayer *l = m.layer + i;
        l->pre = load_decoder_parameter(dir, path, "input_layernorm.weight", c->hidden, 0);
        l->post = load_decoder_parameter(dir, path, "post_attention_layernorm.weight", c->hidden, 0);
        l->gate = load_decoder_parameter(dir, path, "mlp.gate_proj.weight", c->intermediate, c->hidden);
        l->up = load_decoder_parameter(dir, path, "mlp.up_proj.weight", c->intermediate, c->hidden);
        l->down = load_decoder_parameter(dir, path, "mlp.down_proj.weight", c->hidden, c->intermediate);
        if (c->hybrid) {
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
    if (c->hybrid && json_next(&types, '[').p)
        fail("too many layer_types");
    return m;
}

size_t decoder_step(Decoder *m, size_t id, size_t pos, int predict) {
    DecoderConfig *c = &m->cfg;
    if (id >= c->vocab || pos >= c->capacity)
        fail("token or position out of range");
    if (m->seen_tokens)
        mark_seen(m->seen_tokens, id);
    float *x = tensor_zeros(c->hidden), *n = tensor_zeros(c->hidden), *y = tensor_zeros(c->hidden);
    float *gate = tensor_zeros(c->intermediate), *up = tensor_zeros(c->intermediate);
    tensor_copy(x, m->embeddings + id * c->hidden, c->hidden);
    lf_rmsnorm_scale scale = c->norm_scale;
    for (size_t i = 0; i < c->layers; ++i) {
        DecoderLayer *l = m->layer + i;
        normalize(n, x, l->pre, c->hidden, c->eps, scale);
        if (l->recurrent)
            delta_step(&l->delta, c, n, y);
        else
            attention_step(&l->attention, c, n, pos, y);
        residual(x, y, c->hidden);
        normalize(n, x, l->post, c->hidden, c->eps, scale);
        linear(gate, n, l->gate, NULL, c->hidden, c->intermediate);
        linear(up, n, l->up, NULL, c->hidden, c->intermediate);
        silu_product(gate, gate, up, c->intermediate);
        linear(y, gate, l->down, NULL, c->intermediate, c->hidden);
        residual(x, y, c->hidden);
    }
    size_t best = 0;
    if (predict) {
        normalize(n, x, m->norm, c->hidden, c->eps, scale);
        float *logits = tensor_zeros(c->vocab);
        linear(logits, n, m->head, NULL, c->hidden, c->vocab);
        if (m->seen_tokens)
            apply_repetition_penalty(logits, m->seen_tokens, c->vocab, m->repetition_penalty);
        best = top_token(logits, c->vocab);
        tensor_free(logits);
    }
    tensor_free(x);
    tensor_free(n);
    tensor_free(y);
    tensor_free(gate);
    tensor_free(up);
    return best;
}

void free_decoder(Decoder *m) {
    tensor_free(m->seen_tokens);
    for (size_t i = 0; i < m->cfg.layers; ++i) {
        DecoderLayer *l = m->layer + i;
        Attention *a = &l->attention;
        DeltaNet *d = &l->delta;
        tensor_free(l->pre);
        tensor_free(l->post);
        tensor_free(l->gate);
        tensor_free(l->up);
        tensor_free(l->down);
        tensor_free(a->q);
        tensor_free(a->k);
        tensor_free(a->v);
        tensor_free(a->o);
        tensor_free(a->qn);
        tensor_free(a->kn);
        tensor_free(a->qb);
        tensor_free(a->kb);
        tensor_free(a->vb);
        tensor_free(a->ob);
        tensor_free(a->keys);
        tensor_free(a->values);
        tensor_free(d->qkv);
        tensor_free(d->z);
        tensor_free(d->a);
        tensor_free(d->b);
        tensor_free(d->conv);
        tensor_free(d->log_a);
        tensor_free(d->dt);
        tensor_free(d->norm);
        tensor_free(d->out);
        tensor_free(d->history);
        tensor_free(d->state);
    }
    if (m->head != m->embeddings)
        tensor_free(m->head);
    tensor_free(m->embeddings);
    tensor_free(m->norm);
    free(m->layer);
}
