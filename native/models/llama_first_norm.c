#include "../checkpoint/reader.h"
#include "lightformer.h"
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static lf_dtype float_type(const char *name) {
    if (!strcmp(name, "F32")) return LF_FP32;
    if (!strcmp(name, "F16")) return LF_FP16;
    if (!strcmp(name, "BF16")) return LF_BF16;
    fail("unsupported Llama dtype: %s", name);
}

void llama_first_norm(const char *dir, const size_t *ids, size_t rows) {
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
    free((void *)config.p);

    Tensor embed = open_optional_tensor(dir, "model.embed_tokens.weight");
    int causal_lm = embed.file != NULL;
    if (!causal_lm) embed = open_tensor(dir, "embed_tokens.weight");
    Tensor norm = open_tensor(dir, causal_lm ? "model.layers.0.input_layernorm.weight"
                                             : "layers.0.input_layernorm.weight");
    if (!width || embed.rank != 2 || embed.shape[0] != vocab || embed.shape[1] != width
        || norm.rank != 1 || norm.shape[0] != width) fail("incompatible Llama tensor shapes");
    lf_rmsnorm_format fmt;
    if (lf_model_rmsnorm_format(LF_LLAMA_RMSNORM, float_type(embed.dtype), float_type(norm.dtype), &fmt))
        fail("unsupported Llama RMSNorm format");
    size_t stride = product(width, fmt.input == LF_FP32 ? 4 : 2);
    size_t weight_bytes = product(width, fmt.weight == LF_FP32 ? 4 : 2);
    if (weight_bytes != norm.bytes) fail("norm tensor size mismatch");
    void *input = allocate(rows, stride);
    void *weight = allocate(weight_bytes, 1);
    size_t out_bytes = product(product(rows, width), fmt.output == LF_FP32 ? 4 : 2);
    unsigned char *out = allocate(out_bytes, 1);
    read_rows(&embed, ids, rows, stride, input);
    if (fseek(norm.file, norm.offset, SEEK_SET) || fread(weight, 1, weight_bytes, norm.file) != weight_bytes)
        fail("cannot read norm weights");
    close_tensor(&embed);
    close_tensor(&norm);
    if (lf_rmsnorm_forward_cpu(out, input, weight, rows, width, epsilon, fmt, NULL))
        fail("native RMSNorm rejected inputs or epsilon");

    const char *types[] = {"F32", "F16", "BF16"};
    printf("{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"little_endian_hex\":\"", types[fmt.output], rows, width);
    for (size_t i = 0; i < out_bytes; ++i) printf("%02x", out[i]);
    puts("\"}");
    free(input); free(weight); free(out);
}
