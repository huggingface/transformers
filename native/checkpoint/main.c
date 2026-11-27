#include "reader.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../models/llama/forward.h"

static void print_activation(LlamaActivation x) {
    const char *types[] = {"F32", "F16", "BF16"};
    size_t bytes = product(product(x.rows, x.width), x.dtype == LF_FP32 ? 4 : 2);
    printf("{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"little_endian_hex\":\"", types[x.dtype], x.rows, x.width);
    for (size_t i = 0; i < bytes; ++i) printf("%02x", ((unsigned char *)x.data)[i]);
    puts("\"}");
}

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "inspect") && !strcmp(argv[3], "--tensor")) {
        Tensor t = open_tensor(argv[2], argv[4]);
        printf("{\"name\":"); print_string(argv[4]);
        printf(",\"dtype\":"); print_string(t.dtype);
        printf(",\"shape\":[");
        for (size_t i = 0; i < t.rank; ++i) printf("%s%zu", i ? "," : "", t.shape[i]);
        printf("],\"bytes\":%zu}\n", t.bytes);
        close_tensor(&t);
    } else if (argc == 5 && (!strcmp(argv[1], "first-norm") || !strcmp(argv[1], "q-proj")) && !strcmp(argv[3], "--ids")) {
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
        LlamaStage stage = !strcmp(argv[1], "q-proj") ? LLAMA_FIRST_Q_PROJ : LLAMA_FIRST_NORM;
        LlamaActivation output = llama_forward(argv[2], ids, count, stage);
        print_activation(output);
        free(output.data);
        free(ids);
    } else fail("usage: lightformer inspect DIR --tensor NAME | {first-norm,q-proj} DIR --ids N,N,...");
    return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}
