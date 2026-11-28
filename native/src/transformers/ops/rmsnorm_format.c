#include "lightformer.h"

int lf_model_rmsnorm_format(lf_rmsnorm_layer layer, lf_dtype input, lf_dtype weight,
                            lf_rmsnorm_format *format) {
    if (!format || (unsigned)input > LF_BF16 || (unsigned)weight > LF_BF16)
        return -1;
    format->input = input;
    format->weight = weight;
    switch (layer) {
    case LF_LLAMA_RMSNORM:
        format->scale = LF_RMSNORM_WEIGHT;
        format->round_before_scale = 1;
        // Multiplying two different supported float types promotes to float32.
        format->output = input == weight ? input : LF_FP32;
        return 0;
    case LF_GEMMA_RMSNORM:
        format->scale = LF_RMSNORM_WEIGHT_DELTA;
        format->round_before_scale = 0;
        format->output = input;
        return 0;
    default:
        return -1;
    }
}
