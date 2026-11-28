#ifndef LF_UNICODE_H
#define LF_UNICODE_H
#include <stddef.h>
enum { UNICODE_OTHER, UNICODE_LETTER, UNICODE_MARK, UNICODE_NUMBER };
unsigned unicode_group(unsigned cp);
char *normalize_nfc(const char *s);
#endif
