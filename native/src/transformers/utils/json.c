#include "json.h"
#include <errno.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

_Noreturn void fail(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
    fputc('\n', stderr);
    exit(EXIT_FAILURE);
}

void *allocate(size_t count, size_t unit) {
    void *p = calloc(count ? count : 1, unit);
    if (!p) fail("allocation failed");
    return p;
}

static void space(Json *j) {
    while (j->p < j->end && strchr(" \n\r\t", *j->p)) ++j->p;
}

static int take(Json *j, char c) {
    if (j->p == j->end || *j->p != c) return 0;
    ++j->p;
    return 1;
}

static void need(Json *j, char c) {
    if (!take(j, c)) fail("invalid JSON: expected '%c'", c);
}

static unsigned hex4(Json *j) {
    unsigned code = 0;
    for (int i = 0; i < 4; ++i) {
        if (j->p == j->end) fail("truncated Unicode escape");
        char c = *j->p++;
        const char *digits = "0123456789abcdefABCDEF";
        const char *digit = strchr(digits, c);
        if (!digit) fail("invalid Unicode escape");
        unsigned n = digit - digits;
        code = 16 * code + (n >= 16 ? n - 6 : n);
    }
    return code;
}

static void scan_string(Json *j, char *output) {
    need(j, '"');
    while (!take(j, '"')) {
        if (j->p == j->end) fail("truncated JSON string");
        unsigned char c = *j->p++;
        if (c < 32) fail("control character in JSON string");
        if (c == '\\') {
            if (j->p == j->end) fail("truncated JSON escape");
            c = *j->p++;
            if (c == 'u') {
                unsigned cp = hex4(j);
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    need(j, '\\'); need(j, 'u');
                    unsigned low = hex4(j);
                    if (low < 0xdc00 || low > 0xdfff) fail("invalid Unicode pair");
                    cp = 0x10000 + (cp - 0xd800) * 1024 + low - 0xdc00;
                } else if (cp >= 0xdc00 && cp <= 0xdfff) fail("invalid Unicode surrogate");
                if (output) {
                    if (!cp) fail("NUL in JSON key or filename");
                    unsigned bytes = cp < 128 ? 1 : cp < 2048 ? 2 : cp < 65536 ? 3 : 4;
                    if (bytes == 1) *output++ = cp;
                    else {
                        *output++ = (0xff << (8 - bytes)) | (cp >> (6 * (bytes - 1)));
                        for (unsigned n = bytes - 1; n; --n)
                            *output++ = 0x80 | ((cp >> (6 * (n - 1))) & 63);
                    }
                }
                continue;
            }
            const char *esc = "\"\\/bfnrt";
            const char *pos = strchr(esc, c);
            if (!pos) fail("invalid JSON escape");
            c = "\"\\/\b\f\n\r\t"[pos - esc];
        }
        if (output) *output++ = c;
    }
    if (output) *output = 0;
}

static int digit(Json *j) {
    return j->p < j->end && *j->p >= '0' && *j->p <= '9';
}

static void digits(Json *j) {
    if (!digit(j)) fail("invalid JSON number");
    do { ++j->p; } while (digit(j));
}

static void skip(Json *j, unsigned depth) {
    if (depth > 128 || j->p == j->end) fail("invalid JSON nesting or truncated value");
    char c = *j->p;
    if (c == '"') scan_string(j, NULL);
    else if (c == '{' || c == '[') {
        ++j->p; space(j);
        char end = c == '{' ? '}' : ']';
        if (take(j, end)) return;
        do {
            space(j);
            if (c == '{') { scan_string(j, NULL); space(j); need(j, ':'); space(j); }
            skip(j, depth + 1);
            space(j);
        } while (take(j, ','));
        need(j, end);
    } else if (c == '-' || digit(j)) {
        take(j, '-');
        if (!take(j, '0')) digits(j);
        if (take(j, '.')) digits(j);
        if (take(j, 'e') || take(j, 'E')) {
            if (!take(j, '-')) take(j, '+');
            digits(j);
        }
    } else {
        const char *literal = c == 't' ? "true" : c == 'f' ? "false" : "null";
        size_t n = strlen(literal);
        if ((size_t)(j->end - j->p) < n || memcmp(j->p, literal, n)) fail("invalid JSON value");
        j->p += n;
    }
}

Json json_read(FILE *file, size_t size) {
    if (!size || size > 100000000) fail("invalid metadata length");
    char *data = allocate(size + 1, 1);
    if (fread(data, 1, size, file) != size) fail("truncated metadata");
    if (memchr(data, 0, size)) fail("NUL in JSON document");
    Json doc = {data, data + size}, cursor = doc;
    space(&cursor);
    skip(&cursor, 0);
    space(&cursor);
    if (cursor.p != cursor.end) fail("trailing JSON data");
    return doc;
}

char *string_value(Json value) {
    if (!value.p) fail("missing JSON string");
    char *text = allocate(value.end - value.p + 1, 1);
    scan_string(&value, text);
    return text;
}

Json member(Json j, const char *key) {
    Json result = {0};
    if (!j.p) return result;
    space(&j); need(&j, '{'); space(&j);
    if (take(&j, '}')) return result;
    do {
        space(&j);
        const char *start = j.p;
        scan_string(&j, NULL);
        char *name = string_value((Json){start, j.p});
        int match = strcmp(name, key) == 0;
        free(name);
        space(&j); need(&j, ':'); space(&j);
        start = j.p;
        skip(&j, 0);
        if (match) {
            if (result.p) fail("duplicate JSON member: %s", key);
            result = (Json){start, j.p};
        }
        space(&j);
    } while (take(&j, ','));
    return result;
}

size_t unsigned_value(Json j) {
    if (!j.p || j.p == j.end) fail("expected unsigned integer");
    size_t n = 0;
    while (j.p < j.end) {
        if (!digit(&j)) fail("expected unsigned integer");
        unsigned d = *j.p++ - '0';
        if (n > (SIZE_MAX - d) / 10) fail("integer overflow");
        n = 10*n + d;
    }
    return n;
}

size_t dimensions(Json j, size_t *out, size_t capacity) {
    if (!j.p) fail("missing tensor dimensions or offsets");
    need(&j, '['); space(&j);
    size_t count = 0;
    if (take(&j, ']')) return 0;
    do {
        space(&j);
        const char *start = j.p;
        digits(&j);
        if (count == capacity) fail("too many tensor dimensions or offsets");
        out[count++] = unsigned_value((Json){start, j.p});
        space(&j);
    } while (take(&j, ','));
    need(&j, ']');
    return count;
}

void print_bytes(const char *s, size_t length) {
    putchar('"');
    for (; length; --length, ++s) {
        unsigned char c = *s;
        if (c < 32) printf("\\u%04x", c);
        else {
            if (c == '"' || c == '\\') putchar('\\');
            putchar(c);
        }
    }
    putchar('"');
}

// Iterate an array or object's contents. For objects each call returns a key
// then a value. The cursor is a borrowed slice of an already validated document.
Json json_next(Json *cursor, char open) {
    if (!cursor->p) return (Json){0};
    space(cursor);
    if (cursor->p < cursor->end && *cursor->p == open) ++cursor->p;
    else if (!take(cursor, ',')) take(cursor, ':');
    space(cursor);
    if (cursor->p == cursor->end || *cursor->p == ']' || *cursor->p == '}') return (Json){0};
    const char *start = cursor->p;
    skip(cursor, 0);
    return (Json){start, cursor->p};
}

void print_string(const char *s) { print_bytes(s, strlen(s)); }
