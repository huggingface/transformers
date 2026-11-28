#define _GNU_SOURCE
#include "tokenization_bpe.h"
#include "utils/unicode/unicode.h"
#include "core_model_loading.h"
#include <ctype.h>
#include <locale.h>
#include <stdint.h>
#include <search.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <wctype.h>

struct Tokenizer {
    struct hsearch_data vocab, pairs;
    char **names;
    char (*pair_keys)[64];
    unsigned char *special;
    size_t *merged, *added;
    size_t size, nadded;
    int bytelevel, qwen, include_marks;
    enum { PREFIX_FIRST, PREFIX_ALWAYS, PREFIX_NEVER } prefix;
    char alphabet[256][5];
};

static size_t lookup(struct hsearch_data *map, const char *key) {
    ENTRY *entry;
    if (!hsearch_r((ENTRY){(char *)key, NULL}, FIND, &entry, map))
        return SIZE_MAX;
    return (uintptr_t)entry->data;
}
static void insert(struct hsearch_data *map, char *key, size_t id) {
    ENTRY *entry;
    if (!hsearch_r((ENTRY){key, (void *)(uintptr_t)id}, ENTER, &entry, map))
        fail("BPE table overflow");
}
static void pair_key(char key[64], size_t a, size_t b) { snprintf(key, 64, "%zu:%zu", a, b); }

static void register_token(Tokenizer *t, char *name, size_t id) {
    if (id >= t->size)
        fail("token ID outside model vocabulary");
    if (t->names[id]) {
        free(name);
        return;
    }
    t->names[id] = name;
    insert(&t->vocab, name, id);
}

Tokenizer *load_tokenizer(const char *dir, size_t size) {
    Tokenizer *t = allocate(1, sizeof(*t));
    t->size = size;
    t->special = allocate(size, 1);
    if (!hcreate_r(size * 2, &t->vocab))
        fail("cannot allocate BPE tables");
    t->names = allocate(size, sizeof(char *));
    t->added = allocate(size, sizeof(size_t));
    Json doc = read_json_file(dir, "tokenizer.json"), model = member(doc, "model");
    char *kind = string_value(member(model, "type"));
    if (strcmp(kind, "BPE"))
        fail("generation requires a BPE tokenizer");
    free(kind);
    Json pre = member(doc, "pre_tokenizer");
    t->bytelevel = pre.p && *pre.p != 'n';
    Json normalizer = member(doc, "normalizer");
    t->qwen = normalizer.p && *normalizer.p == '{' && t->bytelevel;
    if (t->bytelevel) {
        Json steps = member(pre, "pretokenizers");
        Json first = json_next(&steps, '['), second = json_next(&steps, '[');
        char *type = string_value(member(first, "type"));
        char *bytes = string_value(member(second, "type"));
        if (strcmp(type, t->qwen ? "Split" : "Digits") || strcmp(bytes, "ByteLevel"))
            fail("unsupported byte-level tokenizer pipeline");
        if (t->qwen) {
            char *pattern = string_value(member(member(first, "pattern"), "Regex"));
            t->include_marks = strstr(pattern, "\\p{M}") != NULL;
            free(pattern);
        }
        free(type);
        free(bytes);
    } else {
        Json config = read_optional_json_file(dir, "tokenizer_config.json");
        Json prefix = member(config, "add_prefix_space"), legacy = member(config, "legacy");
        if (prefix.p && *prefix.p == 'f')
            t->prefix = PREFIX_NEVER;
        else if (legacy.p && *legacy.p == 't')
            t->prefix = PREFIX_ALWAYS;
        else
            t->prefix = PREFIX_FIRST;
        free((void *)config.p);
        Json fallback = member(model, "byte_fallback");
        if (!fallback.p || *fallback.p != 't')
            fail("expected Llama byte-fallback tokenizer");
    }
    Json vocab = member(model, "vocab"), key;
    while ((key = json_next(&vocab, '{')).p) {
        char *name = string_value(key);
        register_token(t, name, unsigned_value(json_next(&vocab, '{')));
    }
    Json list = member(doc, "added_tokens"), item;
    while ((item = json_next(&list, '[')).p) {
        size_t id = unsigned_value(member(item, "id"));
        register_token(t, string_value(member(item, "content")), id);
        if (t->nadded == size)
            fail("too many added tokens");
        if (!*t->names[id])
            fail("empty added token");
        Json special = member(item, "special");
        t->special[id] = special.p && *special.p == 't';
        t->added[t->nadded++] = id;
    }
    size_t rank = 0;
    list = member(model, "merges");
    size_t merge_count = 0;
    Json cursor = list;
    while (json_next(&cursor, '[').p)
        ++merge_count;
    t->merged = allocate(merge_count, sizeof(size_t));
    t->pair_keys = allocate(merge_count, sizeof(*t->pair_keys));
    if (!hcreate_r(merge_count + 1, &t->pairs))
        fail("cannot allocate merge table");
    while ((item = json_next(&list, '[')).p) {
        char *a, *b;
        if (*item.p == '"') {
            a = string_value(item);
            char *space = strchr(a, ' ');
            if (!space)
                fail("invalid BPE merge");
            *space = 0;
            b = strdup(space + 1);
        } else {
            a = string_value(json_next(&item, '['));
            b = string_value(json_next(&item, '['));
        }
        char *joined = allocate(strlen(a) + strlen(b) + 1, 1);
        strcpy(joined, a);
        strcat(joined, b);
        size_t left = lookup(&t->vocab, a), right = lookup(&t->vocab, b);
        size_t result = lookup(&t->vocab, joined);
        if (result == SIZE_MAX || left == SIZE_MAX || right == SIZE_MAX)
            fail("invalid BPE vocabulary");
        pair_key(t->pair_keys[rank], left, right);
        insert(&t->pairs, t->pair_keys[rank], rank);
        t->merged[rank++] = result;
        free(joined);
        free(a);
        free(b);
    }
    int extra = 256;
    for (int i = 0; i < 256; ++i) {
        int cp = ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174) ? i : extra++;
        if (cp < 128)
            t->alphabet[i][0] = cp;
        else {
            t->alphabet[i][0] = 0xc0 | (cp >> 6);
            t->alphabet[i][1] = 0x80 | (cp & 63);
        }
    }
    free((void *)doc.p);
    if (!setlocale(LC_CTYPE, "C.UTF-8"))
        fail("UTF-8 locale unavailable");
    return t;
}

static size_t rune(const char *s, wchar_t *wc) {
    size_t n = mbrtowc(wc, s, MB_CUR_MAX, NULL);
    if (n == (size_t)-1 || n == (size_t)-2)
        fail("invalid UTF-8 prompt");
    return n;
}

static void merge_piece(Tokenizer *t, size_t *ids, size_t *used, size_t start) {
    while (*used > start + 1) {
        size_t best = SIZE_MAX, at = 0;
        for (size_t i = start; i + 1 < *used; ++i) {
            char pair[64];
            pair_key(pair, ids[i], ids[i + 1]);
            size_t rank = lookup(&t->pairs, pair);
            if (rank < best) {
                best = rank;
                at = i;
            }
        }
        if (best == SIZE_MAX)
            break;
        ids[at] = t->merged[best];
        memmove(ids + at + 1, ids + at + 2, (*used - at - 2) * sizeof(*ids));
        --*used;
    }
}

static int letter(wchar_t c, int include_marks) {
    unsigned group = unicode_group(c);
    return group == UNICODE_LETTER || (include_marks && group == UNICODE_MARK);
}
static int number(wchar_t c) { return unicode_group(c) == UNICODE_NUMBER; }
static int whitespace(wchar_t c) { return iswspace(c) || c == 0x85 || c == 0xa0 || c == 0x2007 || c == 0x202f; }

// ByteLevel regex boundaries for words, contractions, individual numbers,
// punctuation and whitespace runs in the two supported tokenizer pipelines.
static size_t byte_piece(const char *s, int qwen, int include_marks) {
    static const char *suffix[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    for (size_t i = 0; i < sizeof(suffix) / sizeof(*suffix); ++i) {
        size_t n = strlen(suffix[i]);
        if (!(qwen ? strncasecmp(s, suffix[i], n) : strncmp(s, suffix[i], n)))
            return n;
    }
    wchar_t first, next;
    size_t n = rune(s, &first);
    rune(s + n, &next);
    if ((first == ' ' || (qwen && first != '\n' && first != '\r' && !number(first) &&
                          unicode_group(first) != UNICODE_LETTER)) &&
        letter(next, include_marks)) {
        n += rune(s + n, &first);
    } else if (first == ' ' && next && !whitespace(next) && !letter(next, include_marks) && !number(next))
        n += rune(s + n, &first);
    // Transformers loads the SmolLM2 checkpoint with GPT2Tokenizer's ByteLevel
    // pre-tokenizer. Qwen's regex isolates each numeric character.
    if (!qwen && first == ' ' && number(next)) n += rune(s+n, &first);
    if (number(first)) {
        while (!qwen && s[n]) {
            size_t k = rune(s+n, &next);
            if (!number(next)) break;
            n += k;
        }
        return n;
    }
    if (letter(first, include_marks)) {
        while (s[n]) {
            size_t k = rune(s + n, &next);
            if (!letter(next, include_marks))
                break;
            n += k;
        }
    } else if (whitespace(first)) {
        size_t last = 0, newline = (first == '\n' || first == '\r') ? n : 0;
        while (s[n]) {
            size_t k = rune(s + n, &next);
            if (!whitespace(next))
                break;
            last = n;
            n += k;
            if (next == '\n' || next == '\r')
                newline = n;
        }
        if (qwen && newline)
            return newline;
        if (s[n] && last)
            return last;
    } else {
        while (s[n]) {
            size_t k = rune(s + n, &next);
            if (letter(next, include_marks) || number(next) || whitespace(next))
                break;
            n += k;
        }
        if (qwen)
            while (s[n] == '\r' || s[n] == '\n')
                ++n;
    }
    return n;
}

static void encode_plain(Tokenizer *t, char *s, size_t *ids, size_t *used, int first_piece) {
    if (!*s)
        return;
    if (!t->bytelevel) {
        size_t start = *used;
        if ((t->prefix == PREFIX_ALWAYS || (first_piece && t->prefix == PREFIX_FIRST)) &&
            *s != ' ' && strncmp(s, "▁", strlen("▁")) != 0)
            ids[(*used)++] = lookup(&t->vocab, "▁");
        while (*s) {
            wchar_t wc;
            size_t n = rune(s, &wc);
            char name[8] = {0};
            if (wc == ' ')
                strcpy(name, "▁");
            else
                memcpy(name, s, n);
            size_t id = lookup(&t->vocab, name);
            if (id != SIZE_MAX)
                ids[(*used)++] = id;
            else
                for (size_t i = 0; i < n; ++i) {
                    char byte[8];
                    snprintf(byte, sizeof(byte), "<0x%02X>", (unsigned char)s[i]);
                    ids[(*used)++] = lookup(&t->vocab, byte);
                }
            s += n;
        }
        merge_piece(t, ids, used, start);
    } else
        while (*s) {
            size_t start = *used, n = byte_piece(s, t->qwen, t->include_marks);
            for (size_t i = 0; i < n; ++i)
                ids[(*used)++] = lookup(&t->vocab, t->alphabet[(unsigned char)s[i]]);
            merge_piece(t, ids, used, start);
            s += n;
        }
}

size_t *encode_prompt(Tokenizer *t, const char *text, size_t *count) {
    char *copy = t->qwen ? normalize_nfc(text) : strdup(text);
    if (!copy)
        fail("cannot allocate prompt");
    char *s = copy;
    size_t *ids = allocate(2 * strlen(copy) + 4, sizeof(*ids));
    *count = 0;
    if (!t->bytelevel)
        ids[(*count)++] = lookup(&t->vocab, "<s>");
    while (*s) {
        char *at = NULL;
        size_t id = 0;
        for (size_t i = 0; i < t->nadded; ++i) {
            size_t candidate = t->added[i];
            char *p = strstr(s, t->names[candidate]);
            if (p && (!at || p < at || (p == at && strlen(t->names[candidate]) > strlen(t->names[id])))) {
                at = p;
                id = candidate;
            }
        }
        if (!at) {
            encode_plain(t, s, ids, count, s == copy);
            break;
        }
        char first = *at;
        *at = 0;
        encode_plain(t, s, ids, count, s == copy);
        *at = first;
        ids[(*count)++] = id;
        s = at + strlen(t->names[id]);
    }
    for (size_t i = 0; i < *count; ++i)
        if (ids[i] >= t->size)
            fail("unknown tokenizer symbol");
    free(copy);
    return ids;
}

char *decode_tokens(Tokenizer *t, const size_t *ids, size_t count, size_t *length) {
    size_t capacity = 1;
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= t->size || !t->names[ids[i]])
            fail("unknown generated token");
        capacity += strlen(t->names[ids[i]]);
    }
    char *out = allocate(capacity, 1);
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        if (t->special[ids[i]])
            continue;
        const char *s = t->names[ids[i]];
        if (!t->bytelevel && strlen(s) == 6 && !strncmp(s, "<0x", 3)) {
            out[used++] = (char)strtoul(s + 3, NULL, 16);
            continue;
        }
        while (*s) {
            wchar_t wc;
            size_t n = rune(s, &wc);
            if (!t->bytelevel && wc == 0x2581) {
                out[used++] = ' ';
            } else if (t->bytelevel) {
                unsigned b = 0;
                while (b < 256 && (strlen(t->alphabet[b]) != n || memcmp(t->alphabet[b], s, n)))
                    ++b;
                if (b == 256)
                    fail("invalid ByteLevel output");
                out[used++] = (char)b;
            } else {
                memcpy(out + used, s, n);
                used += n;
            }
            s += n;
        }
    }
    // A length-limited continuation can end partway through a UTF-8 scalar.
    // Match the byte decoders' replacement behavior and preserve embedded NULs.
    char *valid = allocate(used + 1, 3);
    *length = 0;
    for (size_t at = 0; at < used;) {
        mbstate_t state = {0};
        size_t n = mbrtowc(NULL, out + at, used - at, &state);
        if (n == (size_t)-1 || n == (size_t)-2) {
            memcpy(valid + *length, "�", 3);
            *length += 3;
            at += n == (size_t)-2 ? used - at : 1;
        } else {
            if (!n)
                n = 1;
            memcpy(valid + *length, out + at, n);
            *length += n;
            at += n;
        }
    }
    free(out);
    return valid;
}

void free_tokenizer(Tokenizer *t) {
    hdestroy_r(&t->vocab);
    hdestroy_r(&t->pairs);
    for (size_t i = 0; i < t->size; ++i)
        free(t->names[i]);
    free(t->names);
    free(t->pair_keys);
    free(t->special);
    free(t->added);
    free(t->merged);
    free(t);
}
