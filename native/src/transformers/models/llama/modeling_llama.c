#include "core_model_loading.h"
#include "modeling_llama.h"
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static lf_dtype float_type(const char *name) {
    if (!strcmp(name, "F32")) return LF_FP32;
    if (!strcmp(name, "F16")) return LF_FP16;
    if (!strcmp(name, "BF16")) return LF_BF16;
    fail("unsupported Llama dtype: %s", name);
}

static void *read_weights(Tensor *tensor, size_t elements, lf_dtype dtype) {
    size_t bytes = product(elements, dtype == LF_FP32 ? 4 : 2);
    if (tensor->bytes != bytes) fail("weight tensor size mismatch");
    void *data = allocate(bytes, 1);
    if (fseek(tensor->file, tensor->offset, SEEK_SET) || fread(data, 1, bytes, tensor->file) != bytes)
        fail("cannot read weights");
    close_tensor(tensor);
    return data;
}

static LlamaActivation first_norm(Tensor *embed, Tensor *norm, const size_t *ids, size_t rows,
                                  size_t width, size_t vocab, float epsilon) {
    if (!width || embed->rank != 2 || embed->shape[0] != vocab || embed->shape[1] != width
        || norm->rank != 1 || norm->shape[0] != width) fail("incompatible Llama tensor shapes");
    lf_rmsnorm_format fmt;
    if (lf_model_rmsnorm_format(LF_LLAMA_RMSNORM, float_type(embed->dtype), float_type(norm->dtype), &fmt))
        fail("unsupported Llama RMSNorm format");
    size_t stride = product(width, fmt.input == LF_FP32 ? 4 : 2);
    void *input = allocate(rows, stride);
    void *weight = read_weights(norm, width, fmt.weight);
    size_t out_bytes = product(product(rows, width), fmt.output == LF_FP32 ? 4 : 2);
    unsigned char *out = allocate(out_bytes, 1);
    read_rows(embed, ids, rows, stride, input);
    close_tensor(embed);
    if (lf_rmsnorm_forward_cpu(out, input, weight, rows, width, epsilon, fmt, NULL))
        fail("native RMSNorm rejected inputs or epsilon");

    free(input);
    free(weight);
    return (LlamaActivation){out, rows, width, fmt.output};
}

static Tensor projection_tensor(const char *dir, int causal_lm, const char *name, const char *parameter) {
    char key[80];
    snprintf(key, sizeof(key), "%slayers.0.self_attn.%s.%s", causal_lm ? "model." : "", name, parameter);
    return open_tensor(dir, key);
}

static LlamaActivation attention_projection(const char *dir, int causal_lm, LlamaActivation x,
                              const char *name, size_t outputs, int has_bias) {
    Tensor w = projection_tensor(dir, causal_lm, name, "weight");
    if (w.rank != 2 || w.shape[1] != x.width || w.shape[0] != outputs || float_type(w.dtype) != x.dtype)
        fail("incompatible %s weight shape or dtype", name);
    void *weight = read_weights(&w, product(outputs, x.width), x.dtype);
    void *bias = NULL;
    if (has_bias) {
        Tensor b = projection_tensor(dir, causal_lm, name, "bias");
        if (b.rank != 1 || b.shape[0] != outputs || float_type(b.dtype) != x.dtype)
            fail("incompatible %s bias shape or dtype", name);
        bias = read_weights(&b, outputs, x.dtype);
    }
    void *out = allocate(product(x.rows, outputs), x.dtype == LF_FP32 ? 4 : 2);
    if (lf_linear_cpu(out, x.data, weight, bias, x.rows, x.width, outputs, x.dtype))
        fail("invalid linear projection");
    free(bias);
    free(weight);
    return (LlamaActivation){out, x.rows, outputs, x.dtype};
}

LlamaActivation llama_forward(const char *dir, const size_t *ids, size_t rows, LlamaStage stage) {
    Json config = read_config(dir);
    char *model = string_value(member(config, "model_type"));
    if (strcmp(model, "llama")) fail("expected llama model_type");
    free(model);
    size_t width = unsigned_value(member(config, "hidden_size"));
    size_t vocab = unsigned_value(member(config, "vocab_size"));
    Json eps = member(config, "rms_norm_eps");
    if (!eps.p) fail("missing rms_norm_eps");
    char *end;
    float epsilon = strtof(eps.p, &end);
    if (end != eps.end) fail("invalid rms_norm_eps");

    Tensor embed = open_optional_tensor(dir, "model.embed_tokens.weight");
    int causal_lm = embed.file != NULL;
    if (!causal_lm) embed = open_tensor(dir, "embed_tokens.weight");
    Tensor norm = open_tensor(dir, causal_lm ? "model.layers.0.input_layernorm.weight"
                                             : "layers.0.input_layernorm.weight");
    LlamaActivation x = first_norm(&embed, &norm, ids, rows, width, vocab, epsilon);
    if (stage != LLAMA_FIRST_NORM) {
        size_t heads = unsigned_value(member(config, "num_attention_heads"));
        if (!heads) fail("invalid num_attention_heads");
        Json dim = member(config, "head_dim");
        size_t head_dim = dim.p && *dim.p != 'n' ? unsigned_value(dim) : width / heads;
        if (!head_dim) fail("invalid head_dim");
        Json bias = member(config, "attention_bias");
        if (bias.p && *bias.p != 't' && *bias.p != 'f') fail("invalid attention_bias");
        const char *name = "q_proj";
        size_t projection_heads = heads;
        if (stage != LLAMA_FIRST_Q_PROJ) {
            name = stage == LLAMA_FIRST_K_PROJ ? "k_proj" : "v_proj";
            Json kv = member(config, "num_key_value_heads");
            if (kv.p && *kv.p != 'n') projection_heads = unsigned_value(kv);
            if (!projection_heads || heads % projection_heads) fail("invalid num_key_value_heads");
        }
        LlamaActivation projected = attention_projection(dir, causal_lm, x, name, product(projection_heads, head_dim),
                                                        bias.p && *bias.p == 't');
        free(x.data);
        x = projected;
    }
    free((void *)config.p);
    return x;
}
