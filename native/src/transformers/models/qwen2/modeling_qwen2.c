#include "modeling_utils.h"

void configure_qwen2(DecoderConfig *c) {
    c->qkv_bias = 1;
    c->output_bias = 0;
}
