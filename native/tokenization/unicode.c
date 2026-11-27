#include "unicode.h"
#include "unicode_data.h"
#include "../checkpoint/json.h"
#include <stdlib.h>
#include <wchar.h>

#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))
static const unsigned *property(unsigned cp) {
    size_t lo = 0, hi = LENGTH(properties);
    while (lo < hi) {
        size_t m = lo + (hi - lo) / 2;
        if (properties[m][1] < cp)
            lo = m + 1;
        else
            hi = m;
    }
    return lo < LENGTH(properties) && properties[lo][0] <= cp ? properties[lo] : NULL;
}
unsigned unicode_group(unsigned cp) {
    const unsigned *p = property(cp);
    return p ? p[2] : 0;
}
static unsigned combining(unsigned cp) {
    const unsigned *p = property(cp);
    return p ? p[3] : 0;
}

typedef struct {
    unsigned *cp;
    size_t n, capacity;
} Scalars;
static void append(Scalars *s, unsigned cp) {
    if (s->n == s->capacity) {
        s->capacity = s->capacity ? s->capacity * 2 : 32;
        unsigned *p = realloc(s->cp, s->capacity * sizeof(*p));
        if (!p)
            fail("cannot normalize text");
        s->cp = p;
    }
    size_t i = s->n++;
    unsigned cc = combining(cp);
    while (cc && i && combining(s->cp[i - 1]) > cc) {
        s->cp[i] = s->cp[i - 1];
        --i;
    }
    s->cp[i] = cp;
}
static void decompose(Scalars *s, unsigned cp) {
    if (cp >= 0xac00 && cp <= 0xd7a3) {
        unsigned index = cp - 0xac00;
        append(s, 0x1100 + index / 588);
        append(s, 0x1161 + (index % 588) / 28);
        if (index % 28)
            append(s, 0x11a7 + index % 28);
        return;
    }
    size_t lo = 0, hi = LENGTH(decomposition);
    while (lo < hi) {
        size_t m = lo + (hi - lo) / 2;
        if (decomposition[m][0] < cp)
            lo = m + 1;
        else
            hi = m;
    }
    if (lo == LENGTH(decomposition) || decomposition[lo][0] != cp) {
        append(s, cp);
        return;
    }
    decompose(s, decomposition[lo][1]);
    if (decomposition[lo][2])
        decompose(s, decomposition[lo][2]);
}
static unsigned compose(unsigned a, unsigned b) {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176)
        return 0xac00 + (a - 0x1100) * 588 + (b - 0x1161) * 28;
    if (a >= 0xac00 && a <= 0xd7a3 && (a - 0xac00) % 28 == 0 && b > 0x11a7 && b < 0x11c3)
        return a + b - 0x11a7;
    size_t lo = 0, hi = LENGTH(composition);
    while (lo < hi) {
        size_t m = lo + (hi - lo) / 2;
        if (composition[m][0] < a || (composition[m][0] == a && composition[m][1] < b))
            lo = m + 1;
        else
            hi = m;
    }
    return lo < LENGTH(composition) && composition[lo][0] == a && composition[lo][1] == b ? composition[lo][2]
                                                                                          : 0;
}
char *normalize_nfc(const char *s) {
    Scalars scalars = {0};
    while (*s) {
        wchar_t cp;
        size_t n = mbrtowc(&cp, s, MB_CUR_MAX, NULL);
        if (n == (size_t)-1 || n == (size_t)-2)
            fail("invalid UTF-8 input");
        decompose(&scalars, cp);
        s += n;
    }
    size_t used = 0, starter = 0;
    unsigned prev = 0;
    for (size_t i = 0; i < scalars.n; ++i) {
        unsigned cp = scalars.cp[i], cc = combining(cp);
        unsigned combined = used && (!prev || prev < cc) ? compose(scalars.cp[starter], cp) : 0;
        if (combined)
            scalars.cp[starter] = combined;
        else {
            if (!cc)
                starter = used;
            scalars.cp[used++] = cp;
            prev = cc;
        }
    }
    char *text = allocate(used + 1, 4);
    size_t bytes = 0;
    for (size_t i = 0; i < used; ++i)
        bytes += wcrtomb(text + bytes, scalars.cp[i], NULL);
    free(scalars.cp);
    return text;
}
