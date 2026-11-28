#ifndef LF_CHECKPOINT_READER_H
#define LF_CHECKPOINT_READER_H
#include "utils/json.h"

typedef struct {
    FILE *file;
    size_t offset, bytes, rank, shape[32];
    char *dtype;
} Tensor;

Json read_optional_json_file(const char *dir, const char *name);
Json read_json_file(const char *dir, const char *name);
Json read_config(const char *dir);
Tensor open_tensor(const char *dir, const char *name);
Tensor open_optional_tensor(const char *dir, const char *name);
void close_tensor(Tensor *tensor);
void read_rows(const Tensor *tensor, const size_t *ids, size_t count, size_t row_bytes, void *out);
size_t product(size_t a, size_t b);
float *load_parameter(const char *dir, const char *prefix, const char *name, size_t rows, size_t cols);
float *unpack_parameter(Tensor *tensor, size_t elements);
float *floats(size_t count);
#endif
