/* A small JSON reader (RFC 8259) producing a tree. Enough for pack headers and
 * manifests; strings are decoded to UTF-8, numbers kept as double plus their text. */
#ifndef ND_JSON_H
#define ND_JSON_H

#include <stddef.h>

enum { NDJ_NULL, NDJ_FALSE, NDJ_TRUE, NDJ_NUMBER, NDJ_STRING, NDJ_ARRAY, NDJ_OBJECT };

typedef struct nd_json nd_json;
struct nd_json {
    int type;
    double num;          /* NDJ_NUMBER */
    int num_is_int;      /* number text had no fraction or exponent */
    char *str;           /* NDJ_STRING: UTF-8, NUL-terminated (may contain no NULs) */
    size_t slen;
    char *key;           /* member name when inside an object */
    nd_json **items;     /* NDJ_ARRAY / NDJ_OBJECT children */
    size_t n;
};

/* Parses exactly one JSON value (surrounding whitespace allowed). Returns NULL on
 * error and writes a message to err (if not NULL). */
nd_json *nd_json_parse(const char *text, size_t len, char *err, size_t errlen);
void nd_json_free(nd_json *j);

const nd_json *nd_json_get(const nd_json *obj, const char *key); /* NULL if absent */
/* helpers: return 0 on success */
int nd_json_get_int(const nd_json *obj, const char *key, long long *out);
const char *nd_json_get_str(const nd_json *obj, const char *key);

#endif
