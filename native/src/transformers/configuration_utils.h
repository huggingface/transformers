#ifndef LF_CONFIGURATION_UTILS_H
#define LF_CONFIGURATION_UTILS_H
#include "utils/json.h"

size_t config_size(Json obj, const char *key);
float config_float(Json obj, const char *key, float fallback);
#endif
