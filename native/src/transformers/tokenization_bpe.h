#ifndef LF_BPE_H
#define LF_BPE_H
#include <stddef.h>
typedef struct Tokenizer Tokenizer;
Tokenizer *load_tokenizer(const char *dir, size_t vocab);
size_t *encode_prompt(Tokenizer *t, const char *text, size_t *count);
char *decode_tokens(Tokenizer *t, const size_t *ids, size_t count, size_t *length);
void free_tokenizer(Tokenizer *t);
#endif
