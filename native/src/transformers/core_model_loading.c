#include "core_model_loading.h"
#include "ops/tensor_values.h"
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

size_t product(size_t a, size_t b) {
    if (a && b > SIZE_MAX/a) fail("size overflow");
    return a*b;
}

static FILE *open_file(const char *dir, const char *name, int optional) {
    size_t n = strlen(dir) + strlen(name) + 2;
    char *path = allocate(n, 1);
    snprintf(path, n, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f && !(optional && errno == ENOENT)) fail("%s: %s", path, strerror(errno));
    if (f) setvbuf(f, NULL, _IONBF, 0);
    free(path);
    return f;
}

static size_t file_size(FILE *f) {
    if (fseek(f, 0, SEEK_END)) fail("cannot seek in checkpoint");
    long size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET)) fail("cannot measure checkpoint file");
    return (size_t)size;
}

static Json load_json(const char *dir, const char *name, int optional) {
    FILE *f = open_file(dir, name, optional);
    if (!f) return (Json){0};
    Json doc = json_read(f, file_size(f));
    fclose(f);
    return doc;
}

Json read_optional_json_file(const char *dir, const char *name) { return load_json(dir,name,1); }
Json read_json_file(const char *dir, const char *name) { return load_json(dir,name,0); }

Json read_config(const char *dir) { return read_json_file(dir, "config.json"); }

static Tensor find_tensor(const char *dir, const char *name, int optional) {
    Tensor t = {0};
    FILE *index = open_file(dir, "model.safetensors.index.json", 1);
    int indexed = index != NULL;
    if (indexed) {
        Json doc = json_read(index, file_size(index));
        fclose(index);
        Json entry = member(member(doc, "weight_map"), name);
        if (!entry.p) {
            if (!optional) fail("missing tensor in index: %s", name);
            free((void *)doc.p);
            return t;
        }
        char *shard = string_value(entry);
        if (!*shard || strchr(shard, '/') || strchr(shard, '\\') || !strcmp(shard, ".."))
            fail("expected a shard filename");
        t.file = open_file(dir, shard, 0);
        free(shard);
        free((void *)doc.p);
    } else t.file = open_file(dir, "model.safetensors", 0);

    size_t size = file_size(t.file);
    unsigned char prefix[8];
    if (fread(prefix, 1, 8, t.file) != 8) fail("truncated safetensors prefix");
    uint64_t header_len = 0;
    for (unsigned i = 0; i < 8; ++i) header_len |= (uint64_t)prefix[i] << (8*i);
    if (header_len > size - 8) fail("truncated safetensors header");
    Json header = json_read(t.file, header_len);
    Json entry = member(header, name);
    if (!entry.p) {
        if (!optional || indexed) fail("missing tensor: %s", name);
        free((void *)header.p);
        fclose(t.file);
        return (Tensor){0};
    }
    t.dtype = string_value(member(entry, "dtype"));
    t.rank = dimensions(member(entry, "shape"), t.shape, 32);
    size_t range[2];
    if (dimensions(member(entry, "data_offsets"), range, 2) != 2 || range[1] < range[0])
        fail("invalid tensor offsets: %s", name);
    if (range[1] > size - 8 - header_len) fail("truncated tensor: %s", name);
    t.offset = 8 + header_len + range[0];
    t.bytes = range[1] - range[0];
    free((void *)header.p);
    return t;
}

Tensor open_tensor(const char *dir, const char *name) {
    return find_tensor(dir, name, 0);
}

Tensor open_optional_tensor(const char *dir, const char *name) {
    return find_tensor(dir, name, 1);
}

void close_tensor(Tensor *t) {
    free(t->dtype);
    fclose(t->file);
}

void read_rows(const Tensor *t, const size_t *ids, size_t count, size_t row_bytes, void *out) {
    if (!t->rank || product(t->shape[0], row_bytes) != t->bytes) fail("row size mismatch");
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= t->shape[0]) fail("token ID out of range: %zu", ids[i]);
        if (fseek(t->file, t->offset + ids[i]*row_bytes, SEEK_SET)
            || fread((char *)out + product(i,row_bytes), 1, row_bytes, t->file) != row_bytes)
            fail("could not read tensor row");
    }
}

float *floats(size_t count) { return allocate(count, sizeof(float)); }

float *unpack_parameter(Tensor *t, size_t count) {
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
    return unpack_parameter(&t, product(rows, cols ? cols : 1));
}
