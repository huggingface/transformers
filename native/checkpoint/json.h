#ifndef LF_JSON_H
#define LF_JSON_H
#include <stddef.h>
#include <stdio.h>

// A borrowed slice into an owned, validated JSON document.
typedef struct { const char *p, *end; } Json;
_Noreturn void fail(const char *format, ...);
void *allocate(size_t count, size_t unit);
Json json_read(FILE *file, size_t size);
Json json_next(Json *cursor, char open);
Json member(Json object, const char *key);
char *string_value(Json value);
size_t unsigned_value(Json value);
size_t dimensions(Json array, size_t *out, size_t capacity);
void print_bytes(const char *value, size_t length);
void print_string(const char *value);
#endif
