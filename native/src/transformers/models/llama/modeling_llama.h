#ifndef LF_LLAMA_FORWARD_H
#define LF_LLAMA_FORWARD_H
#include "lightformer.h"

typedef struct {
    void *data; /* owned by caller */
    size_t rows, width;
    lf_dtype dtype;
} LlamaActivation;

typedef enum { LLAMA_FIRST_NORM, LLAMA_FIRST_Q_PROJ, LLAMA_FIRST_K_PROJ, LLAMA_FIRST_V_PROJ } LlamaStage;
LlamaActivation llama_forward(const char *dir, const size_t *ids, size_t rows, LlamaStage stage);
#endif
