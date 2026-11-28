#include "core_model_loading.h"
#include "generation/utils.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "models/llama/modeling_llama.h"

static void print_activation(LlamaActivation x) {
    const char *types[] = {"F32", "F16", "BF16"};
    size_t bytes = product(product(x.rows, x.width), x.dtype == LF_FP32 ? 4 : 2);
    printf("{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"little_endian_hex\":\"", types[x.dtype], x.rows, x.width);
    for (size_t i = 0; i < bytes; ++i) printf("%02x", ((unsigned char *)x.data)[i]);
    puts("\"}");
}

static LlamaStage parse_stage(const char *command) {
    if (!strcmp(command, "first-norm")) return LLAMA_FIRST_NORM;
    if (!strcmp(command, "q-proj")) return LLAMA_FIRST_Q_PROJ;
    if (!strcmp(command, "k-proj")) return LLAMA_FIRST_K_PROJ;
    if (!strcmp(command, "v-proj")) return LLAMA_FIRST_V_PROJ;
    fail("unknown forward stage: %s", command);
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "generate")) {
        if (*(const unsigned char *)&(uint16_t){1} != 1) fail("generation requires little endian CPU");
        size_t count = 16;
        int trace = 0;
        for (int i = 4; i < argc; ++i) {
            if (!strcmp(argv[i], "--json")) trace = 1;
            else if (!strcmp(argv[i], "--max-new-tokens") && ++i < argc)
                count = unsigned_value((Json){argv[i], argv[i]+strlen(argv[i])});
            else fail("usage: lightformer generate DIR PROMPT [--max-new-tokens N] [--json]");
        }
        generate_text(argv[2], argv[3], count, trace);
    } else if (argc == 5 && !strcmp(argv[1], "inspect") && !strcmp(argv[3], "--tensor")) {
        Tensor t = open_tensor(argv[2], argv[4]);
        printf("{\"name\":"); print_string(argv[4]);
        printf(",\"dtype\":"); print_string(t.dtype);
        printf(",\"shape\":[");
        for (size_t i = 0; i < t.rank; ++i) printf("%s%zu", i ? "," : "", t.shape[i]);
        printf("],\"bytes\":%zu}\n", t.bytes);
        close_tensor(&t);
    } else if (argc == 5 && !strcmp(argv[3], "--ids")) {
        if (*(const unsigned char *)&(uint16_t){1} != 1) fail("Llama forward requires little endian CPU");
        const char *start = argv[4];
        size_t count = 1;
        for (const char *c = start; *c; ++c) count += *c == ',';
        size_t *ids = allocate(count, sizeof(*ids));
        for (size_t i = 0; i < count; ++i) {
            const char *end = strchr(start, ',');
            if (!end) end = start + strlen(start);
            ids[i] = unsigned_value((Json){start, end});
            if (*end) start = end + 1;
        }
        LlamaStage stage = parse_stage(argv[1]);
        LlamaActivation output = llama_forward(argv[2], ids, count, stage);
        print_activation(output);
        free(output.data);
        free(ids);
    } else fail("usage: lightformer generate DIR PROMPT [--max-new-tokens N] [--json] | inspect DIR --tensor NAME | {first-norm,q-proj,k-proj,v-proj} DIR --ids N,N,...");
    return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}
