#include "reader.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void llama_first_norm(const char *dir, const size_t *ids, size_t rows);

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "inspect") && !strcmp(argv[3], "--tensor")) {
        Tensor t = open_tensor(argv[2], argv[4]);
        printf("{\"name\":"); print_string(argv[4]);
        printf(",\"dtype\":"); print_string(t.dtype);
        printf(",\"shape\":[");
        for (size_t i = 0; i < t.rank; ++i) printf("%s%zu", i ? "," : "", t.shape[i]);
        printf("],\"bytes\":%zu}\n", t.bytes);
        close_tensor(&t);
    } else if (argc == 5 && !strcmp(argv[1], "first-norm") && !strcmp(argv[3], "--ids")) {
        if (*(const unsigned char *)&(uint16_t){1} != 1) fail("first-norm requires little endian CPU");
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
        llama_first_norm(argv[2], ids, count);
        free(ids);
    } else fail("usage: lightformer inspect DIR --tensor NAME | first-norm DIR --ids N,N,...");
    return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}
