#include "utils.h"
#include "modeling_utils.h"
#include "tokenization_bpe.h"
#include <stdlib.h>
#include <string.h>

static int is_eos(Json config, size_t id) {
    if (!config.p || *config.p == 'n')
        return 0;
    if (*config.p != '[')
        return id == unsigned_value(config);
    Json item;
    while ((item = json_next(&config, '[')).p) {
        if (id == unsigned_value(item))
            return 1;
    }
    return 0;
}

static void print_ids(const size_t *ids, size_t n) {
    putchar('[');
    for (size_t i = 0; i < n; ++i)
        printf("%s%zu", i ? "," : "", ids[i]);
    putchar(']');
}

void generate_text(const char *dir, const char *prompt, size_t count, int trace) {
    Json root = read_config(dir), config = member(root, "text_config");
    if (!config.p)
        config = root;
    size_t vocab = config_size(config, "vocab_size");
    Json eos = member(config, "eos_token_id");
    Json generation = read_optional_json_file(dir, "generation_config.json");
    Json override = member(generation, "eos_token_id");
    if (override.p)
        eos = override;
    Tokenizer *tokenizer = load_tokenizer(dir, vocab);
    size_t n;
    size_t *ids = encode_prompt(tokenizer, prompt, &n);
    size_t limit = config_size(config, "max_position_embeddings");
    if (!n || !count || count - 1 > limit || n > limit - (count - 1))
        fail("empty prompt or requested length outside model context");
    Decoder model = load_decoder(dir, root, n + (count - 1));
    model.repetition_penalty = config_float(generation.p ? generation : root, "repetition_penalty", 1.0f);
    if (model.repetition_penalty != 1.0f)
        model.seen_tokens = tensor_zeros(vocab);
    size_t next = 0;
    for (size_t i = 0; i < n; ++i)
        next = decoder_step(&model, ids[i], i, i + 1 == n);
    size_t *generated = allocate(count, sizeof(size_t)), used = 0;
    while (used < count) {
        generated[used++] = next;
        if (is_eos(eos, next) || used == count)
            break;
        next = decoder_step(&model, next, n + used - 1, 1);
    }
    size_t length;
    char *text = decode_tokens(tokenizer, generated, used - (is_eos(eos, generated[used - 1])), &length);
    if (trace) {
        printf("{\"prompt_ids\":");
        print_ids(ids, n);
        printf(",\"generated_ids\":");
        print_ids(generated, used);
        printf(",\"text\":");
        print_bytes(text, length);
        puts("}");
    } else {
        fwrite(text, 1, length, stdout);
        putchar('\n');
    }
    free(text);
    free(generated);
    free(ids);
    free((void *)root.p);
    free((void *)generation.p);
    free_tokenizer(tokenizer);
    free_decoder(&model);
}
