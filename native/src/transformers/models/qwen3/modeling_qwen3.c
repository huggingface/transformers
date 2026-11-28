#include "modeling_utils.h"

void configure_qwen3(DecoderConfig *c) {
    c->qk_norm = 1;
}
