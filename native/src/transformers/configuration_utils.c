#include "configuration_utils.h"
#include <math.h>
#include <stdlib.h>

size_t config_size(Json obj, const char *key) {
    size_t n = unsigned_value(member(obj, key));
    if (!n)
        fail("invalid zero dimension: %s", key);
    return n;
}

float config_float(Json obj, const char *key, float fallback) {
    Json j = member(obj, key);
    if (!j.p)
        return fallback;
    char *end;
    float n = strtof(j.p, &end);
    if (end != j.end || !isfinite(n) || n <= 0)
        fail("invalid %s", key);
    return n;
}
