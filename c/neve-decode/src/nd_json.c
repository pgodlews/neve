#include "nd_json.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DEPTH 64

typedef struct {
    const char *p, *end;
    char *err;
    size_t errlen;
    int depth;
} parser;

static void fail(parser *ps, const char *msg)
{
    if (ps->err && ps->errlen && !ps->err[0])
        snprintf(ps->err, ps->errlen, "JSON: %s (%ld bytes before the end)", msg, (long)(ps->end - ps->p));
}

static void skip_ws(parser *ps)
{
    while (ps->p < ps->end && (*ps->p == ' ' || *ps->p == '\t' || *ps->p == '\n' || *ps->p == '\r'))
        ps->p++;
}

static nd_json *new_node(int type)
{
    nd_json *j = (nd_json *)calloc(1, sizeof *j);
    if (j) j->type = type;
    return j;
}

void nd_json_free(nd_json *j)
{
    size_t i;
    if (!j) return;
    for (i = 0; i < j->n; i++) nd_json_free(j->items[i]);
    free(j->items);
    free(j->str);
    free(j->key);
    free(j);
}

static int push(nd_json *parent, nd_json *child, size_t *cap)
{
    if (parent->n == *cap) {
        size_t nc = *cap ? *cap * 2 : 8;
        nd_json **ni = (nd_json **)realloc(parent->items, nc * sizeof *ni);
        if (!ni) return -1;
        parent->items = ni;
        *cap = nc;
    }
    parent->items[parent->n++] = child;
    return 0;
}

static int hexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int read_u4(parser *ps, unsigned *out)
{
    int i;
    unsigned v = 0;
    if (ps->end - ps->p < 4) return -1;
    for (i = 0; i < 4; i++) {
        int h = hexval(ps->p[i]);
        if (h < 0) return -1;
        v = v * 16 + (unsigned)h;
    }
    ps->p += 4;
    *out = v;
    return 0;
}

/* parses a string starting at '"'; returns malloc'd UTF-8 */
static char *parse_string(parser *ps, size_t *outlen)
{
    size_t cap = 16, n = 0;
    char *s;
    if (ps->p >= ps->end || *ps->p != '"') { fail(ps, "expected string"); return NULL; }
    ps->p++;
    s = (char *)malloc(cap);
    if (!s) return NULL;
    for (;;) {
        unsigned cp;
        unsigned char c;
        if (ps->p >= ps->end) { fail(ps, "unterminated string"); free(s); return NULL; }
        c = (unsigned char)*ps->p++;
        if (c == '"') break;
        if (c < 0x20) { fail(ps, "control character in string"); free(s); return NULL; }
        if (c != '\\') {
            cp = 0x100000u + c; /* raw byte marker */
        } else {
            if (ps->p >= ps->end) { fail(ps, "bad escape"); free(s); return NULL; }
            c = (unsigned char)*ps->p++;
            switch (c) {
            case '"': cp = '"'; break;
            case '\\': cp = '\\'; break;
            case '/': cp = '/'; break;
            case 'b': cp = 8; break;
            case 'f': cp = 12; break;
            case 'n': cp = 10; break;
            case 'r': cp = 13; break;
            case 't': cp = 9; break;
            case 'u':
                if (read_u4(ps, &cp)) { fail(ps, "bad \\u escape"); free(s); return NULL; }
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    unsigned lo;
                    if (ps->end - ps->p >= 6 && ps->p[0] == '\\' && ps->p[1] == 'u') {
                        ps->p += 2;
                        if (read_u4(ps, &lo) || lo < 0xDC00 || lo > 0xDFFF) {
                            fail(ps, "bad surrogate pair"); free(s); return NULL;
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else { fail(ps, "lone surrogate"); free(s); return NULL; }
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    fail(ps, "lone surrogate"); free(s); return NULL;
                }
                break;
            default: fail(ps, "bad escape"); free(s); return NULL;
            }
        }
        if (n + 5 > cap) {
            char *ns;
            cap *= 2;
            ns = (char *)realloc(s, cap);
            if (!ns) { free(s); return NULL; }
            s = ns;
        }
        if (cp >= 0x100000u) s[n++] = (char)(cp - 0x100000u);
        else if (cp < 0x80) s[n++] = (char)cp;
        else if (cp < 0x800) { s[n++] = (char)(0xC0 | (cp >> 6)); s[n++] = (char)(0x80 | (cp & 63)); }
        else if (cp < 0x10000) {
            s[n++] = (char)(0xE0 | (cp >> 12)); s[n++] = (char)(0x80 | ((cp >> 6) & 63));
            s[n++] = (char)(0x80 | (cp & 63));
        } else {
            s[n++] = (char)(0xF0 | (cp >> 18)); s[n++] = (char)(0x80 | ((cp >> 12) & 63));
            s[n++] = (char)(0x80 | ((cp >> 6) & 63)); s[n++] = (char)(0x80 | (cp & 63));
        }
    }
    s[n] = 0;
    if (memchr(s, 0, n)) { fail(ps, "NUL in string"); free(s); return NULL; }
    *outlen = n;
    return s;
}

static nd_json *parse_value(parser *ps);

static nd_json *parse_number(parser *ps)
{
    const char *start = ps->p;
    char buf[64];
    size_t len;
    nd_json *j;
    int isint = 1;
    if (ps->p < ps->end && *ps->p == '-') ps->p++;
    if (ps->p >= ps->end) { fail(ps, "bad number"); return NULL; }
    if (*ps->p == '0') ps->p++;
    else if (*ps->p >= '1' && *ps->p <= '9') { while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++; }
    else { fail(ps, "bad number"); return NULL; }
    if (ps->p < ps->end && *ps->p == '.') {
        isint = 0;
        ps->p++;
        if (ps->p >= ps->end || *ps->p < '0' || *ps->p > '9') { fail(ps, "bad number"); return NULL; }
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    }
    if (ps->p < ps->end && (*ps->p == 'e' || *ps->p == 'E')) {
        isint = 0;
        ps->p++;
        if (ps->p < ps->end && (*ps->p == '+' || *ps->p == '-')) ps->p++;
        if (ps->p >= ps->end || *ps->p < '0' || *ps->p > '9') { fail(ps, "bad number"); return NULL; }
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    }
    len = (size_t)(ps->p - start);
    if (len >= sizeof buf) { fail(ps, "number too long"); return NULL; }
    memcpy(buf, start, len);
    buf[len] = 0;
    j = new_node(NDJ_NUMBER);
    if (!j) return NULL;
    j->num = strtod(buf, NULL);
    j->num_is_int = isint;
    return j;
}

static int match_lit(parser *ps, const char *lit)
{
    size_t n = strlen(lit);
    if ((size_t)(ps->end - ps->p) < n || memcmp(ps->p, lit, n) != 0) return 0;
    ps->p += n;
    return 1;
}

static nd_json *parse_container(parser *ps, int obj)
{
    nd_json *j = new_node(obj ? NDJ_OBJECT : NDJ_ARRAY);
    size_t cap = 0;
    char close = obj ? '}' : ']';
    if (!j) return NULL;
    if (++ps->depth > MAX_DEPTH) { fail(ps, "nesting too deep"); nd_json_free(j); return NULL; }
    ps->p++; /* opening bracket */
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == close) { ps->p++; ps->depth--; return j; }
    for (;;) {
        char *key = NULL;
        size_t klen;
        nd_json *v;
        skip_ws(ps);
        if (obj) {
            key = parse_string(ps, &klen);
            if (!key) { nd_json_free(j); return NULL; }
            skip_ws(ps);
            if (ps->p >= ps->end || *ps->p != ':') { fail(ps, "expected ':'"); free(key); nd_json_free(j); return NULL; }
            ps->p++;
        }
        v = parse_value(ps);
        if (!v) { free(key); nd_json_free(j); return NULL; }
        v->key = key;
        if (push(j, v, &cap)) { nd_json_free(v); nd_json_free(j); return NULL; }
        skip_ws(ps);
        if (ps->p >= ps->end) { fail(ps, "unterminated container"); nd_json_free(j); return NULL; }
        if (*ps->p == ',') { ps->p++; continue; }
        if (*ps->p == close) { ps->p++; break; }
        fail(ps, "expected ',' or closing bracket");
        nd_json_free(j);
        return NULL;
    }
    ps->depth--;
    return j;
}

static nd_json *parse_value(parser *ps)
{
    skip_ws(ps);
    if (ps->p >= ps->end) { fail(ps, "unexpected end"); return NULL; }
    switch (*ps->p) {
    case '{': return parse_container(ps, 1);
    case '[': return parse_container(ps, 0);
    case '"': {
        size_t n;
        char *s = parse_string(ps, &n);
        nd_json *j;
        if (!s) return NULL;
        j = new_node(NDJ_STRING);
        if (!j) { free(s); return NULL; }
        j->str = s;
        j->slen = n;
        return j;
    }
    case 't': if (match_lit(ps, "true")) return new_node(NDJ_TRUE); break;
    case 'f': if (match_lit(ps, "false")) return new_node(NDJ_FALSE); break;
    case 'n': if (match_lit(ps, "null")) return new_node(NDJ_NULL); break;
    default:
        /* Python's json.dumps may write NaN / Infinity / -Infinity (allow_nan=True) */
        if (match_lit(ps, "NaN")) { nd_json *j = new_node(NDJ_NUMBER); if (j) j->num = NAN; return j; }
        if (match_lit(ps, "Infinity")) { nd_json *j = new_node(NDJ_NUMBER); if (j) j->num = HUGE_VAL; return j; }
        if (match_lit(ps, "-Infinity")) { nd_json *j = new_node(NDJ_NUMBER); if (j) j->num = -HUGE_VAL; return j; }
        if (*ps->p == '-' || (*ps->p >= '0' && *ps->p <= '9')) return parse_number(ps);
    }
    fail(ps, "unexpected character");
    return NULL;
}

nd_json *nd_json_parse(const char *text, size_t len, char *err, size_t errlen)
{
    parser ps;
    nd_json *j;
    ps.p = text;
    ps.end = text + len;
    ps.err = err;
    ps.errlen = errlen;
    ps.depth = 0;
    if (err && errlen) err[0] = 0;
    j = parse_value(&ps);
    if (!j) return NULL;
    skip_ws(&ps);
    if (ps.p != ps.end) { fail(&ps, "trailing data"); nd_json_free(j); return NULL; }
    return j;
}

const nd_json *nd_json_get(const nd_json *obj, const char *key)
{
    size_t i;
    if (!obj || obj->type != NDJ_OBJECT) return NULL;
    for (i = 0; i < obj->n; i++)
        if (strcmp(obj->items[i]->key, key) == 0) return obj->items[i];
    return NULL;
}

int nd_json_get_int(const nd_json *obj, const char *key, long long *out)
{
    const nd_json *v = nd_json_get(obj, key);
    if (!v || v->type != NDJ_NUMBER || !v->num_is_int) return -1;
    if (!(v->num >= -9.0e15 && v->num <= 9.0e15)) return -1;
    *out = (long long)v->num;
    return 0;
}

const char *nd_json_get_str(const nd_json *obj, const char *key)
{
    const nd_json *v = nd_json_get(obj, key);
    if (!v || v->type != NDJ_STRING) return NULL;
    return v->str;
}
