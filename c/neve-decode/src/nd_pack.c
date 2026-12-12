/* Month packs (E5CM v2, FORMAT.md section 2). */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "nd_internal.h"
#include "nd_hash.h"
#include "nd_json.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define ND_HAVE_PREAD 1
#endif

#ifdef ND_THREADS
#include <pthread.h>
#endif

#define FIXED 42 /* magic 4 + version 2 + L 4 + sha256 32 */

struct nd_pack {
    int fd;                 /* -1 for memory packs */
    const uint8_t *mem;
    uint64_t size;          /* file size */
    char *header;           /* JSON text, NUL-terminated */
    size_t header_len;
    nd_json *json;
    const char *var;
    int tier;
    int n_days, hpd;
    char **dates;
    uint8_t *era5t;         /* per day: 1 if the header's products says "era5t" */
    uint8_t *index;         /* 256 * D * 24 bytes */
    uint64_t data_start;
};

/* ------------------------------------------------------------------ I/O */

static int read_at(const nd_pack *p, uint64_t off, void *dst, size_t n, nd_error *err)
{
    if (off > p->size || n > p->size - off)
        return nd_fail(err, ND_ERR_FORMAT, "read of %lu bytes at %llu past the end of the file (%llu)",
                       (unsigned long)n, (unsigned long long)off, (unsigned long long)p->size);
    if (p->mem) {
        memcpy(dst, p->mem + off, n);
        return ND_OK;
    }
#ifdef ND_HAVE_PREAD
    {
        uint8_t *d = (uint8_t *)dst;
        while (n > 0) {
            ssize_t r = pread(p->fd, d, n, (off_t)off);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return nd_fail(err, ND_ERR_IO, "read failed at offset %llu", (unsigned long long)off);
            d += r; n -= (size_t)r; off += (uint64_t)r;
        }
        return ND_OK;
    }
#else
    return nd_fail(err, ND_ERR_UNSUPPORTED, "file packs need POSIX pread; use nd_pack_open_mem");
#endif
}

/* ------------------------------------------------------------------ tiles */

static int edge(int i, int n) /* round_half_even(i * n / 16) */
{
    int num = i * n, q = num / 16, r = num % 16;
    if (2 * r > 16 || (2 * r == 16 && (q & 1))) q++;
    return q;
}

void nd_tile_bounds(int t, int *y0, int *y1, int *x0, int *x1)
{
    int r = t / 16, c = t % 16;
    *y0 = edge(r, ND_GRID_Y);
    *y1 = edge(r + 1, ND_GRID_Y);
    *x0 = edge(c, ND_GRID_X);
    *x1 = edge(c + 1, ND_GRID_X);
}

/* ------------------------------------------------------------------ open */

static int json_int_array2(const nd_json *v, long long a, long long b)
{
    return v && v->type == NDJ_ARRAY && v->n == 2 && v->items[0]->type == NDJ_NUMBER &&
           v->items[1]->type == NDJ_NUMBER && v->items[0]->num == (double)a && v->items[1]->num == (double)b;
}

/* 1 if v is the JSON string s exactly (no embedded NUL tricks) */
static int json_str_is(const nd_json *v, const char *s)
{
    size_t n = strlen(s);
    return v->type == NDJ_STRING && v->slen == n && memcmp(v->str, s, n) == 0;
}

static int open_common(nd_pack *p, nd_error *err)
{
    uint8_t fixed[FIXED], digest[32];
    uint32_t L;
    long long nd, hpd, ib, tier;
    const nd_json *dates, *v;
    size_t i, isize;
    nd_sha256_ctx sc;
    char jerr[160];
    int rc;

    if (p->size < FIXED) return nd_fail(err, ND_ERR_FORMAT, "file too short for an E5CM pack");
    if ((rc = read_at(p, 0, fixed, FIXED, err))) return rc;
    if (memcmp(fixed, "E5CM", 4) != 0) return nd_fail(err, ND_ERR_FORMAT, "not an E5CM pack (bad magic)");
    if (nd_le16(fixed + 4) != 2)
        return nd_fail(err, ND_ERR_UNSUPPORTED, "E5CM version %u (only 2 is supported)", nd_le16(fixed + 4));
    L = nd_le32(fixed + 6);
    if ((uint64_t)L > p->size - FIXED) return nd_fail(err, ND_ERR_FORMAT, "header length %u past the end", L);
    p->header = (char *)malloc((size_t)L + 1);
    if (!p->header) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    if ((rc = read_at(p, FIXED, p->header, L, err))) return rc;
    p->header[L] = 0;
    p->header_len = L;
    p->json = nd_json_parse(p->header, L, jerr, sizeof jerr);
    if (!p->json || p->json->type != NDJ_OBJECT)
        return nd_fail(err, ND_ERR_FORMAT, "pack header: %s", p->json ? "not a JSON object" : jerr);

    if (nd_json_get_int(p->json, "n_days", &nd) || nd < 1 || nd > 1000)
        return nd_fail(err, ND_ERR_FORMAT, "pack header: bad or missing n_days");
    if (nd_json_get_int(p->json, "hours_per_day", &hpd) || hpd < 1 || hpd > 65535)
        return nd_fail(err, ND_ERR_FORMAT, "pack header: bad or missing hours_per_day");
    if (nd_json_get_int(p->json, "index_bytes", &ib) || ib != 256LL * nd * 24)
        return nd_fail(err, ND_ERR_FORMAT, "pack header: index_bytes is not 256 * n_days * 24");
    if (nd_json_get_int(p->json, "tier", &tier) || tier < -1000000 || tier > 1000000)
        return nd_fail(err, ND_ERR_FORMAT, "pack header: bad or missing tier");
    p->var = nd_json_get_str(p->json, "var");
    if (!p->var) return nd_fail(err, ND_ERR_FORMAT, "pack header: missing var");
    dates = nd_json_get(p->json, "dates");
    if (!dates || dates->type != NDJ_ARRAY || (long long)dates->n != nd)
        return nd_fail(err, ND_ERR_FORMAT, "pack header: dates is not a list of n_days strings");
    v = nd_json_get(p->json, "tiles");
    if (v && !json_int_array2(v, 16, 16)) return nd_fail(err, ND_ERR_UNSUPPORTED, "pack header: tiles is not [16, 16]");
    v = nd_json_get(p->json, "grid");
    if (v && !json_int_array2(v, ND_GRID_Y, ND_GRID_X))
        return nd_fail(err, ND_ERR_UNSUPPORTED, "pack header: grid is not [721, 1440]");
    p->n_days = (int)nd;
    p->hpd = (int)hpd;
    p->tier = (int)tier;
    p->dates = (char **)calloc((size_t)nd, sizeof *p->dates);
    if (!p->dates) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    for (i = 0; i < (size_t)nd; i++) {
        if (dates->items[i]->type != NDJ_STRING) return nd_fail(err, ND_ERR_FORMAT, "pack header: date %lu not a string", (unsigned long)i);
        p->dates[i] = dates->items[i]->str;
    }
    /* optional products: one "era5" or "era5t" per day; absent (or null, as the Python
     * reader treats it) means all "era5" */
    p->era5t = (uint8_t *)calloc((size_t)nd, 1);
    if (!p->era5t) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    v = nd_json_get(p->json, "products");
    if (v && v->type != NDJ_NULL) {
        if (v->type != NDJ_ARRAY || (long long)v->n != nd)
            return nd_fail(err, ND_ERR_FORMAT, "pack header: products is not a list of n_days entries");
        for (i = 0; i < (size_t)nd; i++) {
            if (json_str_is(v->items[i], "era5t")) p->era5t[i] = 1;
            else if (!json_str_is(v->items[i], "era5"))
                return nd_fail(err, ND_ERR_FORMAT, "pack header: products[%lu] is not \"era5\" or \"era5t\"",
                               (unsigned long)i);
        }
    }

    isize = (size_t)ib;
    if ((uint64_t)isize > p->size - FIXED - L) return nd_fail(err, ND_ERR_FORMAT, "index past the end of the file");
    p->index = (uint8_t *)malloc(isize);
    if (!p->index) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    if ((rc = read_at(p, FIXED + (uint64_t)L, p->index, isize, err))) return rc;
    p->data_start = FIXED + (uint64_t)L + isize;

    nd_sha256_init(&sc);
    nd_sha256_update(&sc, p->header, L);
    nd_sha256_update(&sc, p->index, isize);
    nd_sha256_final(&sc, digest);
    if (memcmp(digest, fixed + 10, 32) != 0)
        return nd_fail(err, ND_ERR_CHECKSUM, "SHA-256 of header + index does not match");
    return ND_OK;
}

int nd_pack_open(const char *path, nd_pack **out, nd_error *err)
{
    nd_pack *p;
    int rc;
    *out = NULL;
    p = (nd_pack *)calloc(1, sizeof *p);
    if (!p) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    p->fd = -1;
#ifdef ND_HAVE_PREAD
    {
        struct stat st;
        p->fd = open(path, O_RDONLY);
        if (p->fd < 0) { free(p); return nd_fail(err, ND_ERR_IO, "cannot open %s", path); }
        if (fstat(p->fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            close(p->fd);
            free(p);
            return nd_fail(err, ND_ERR_IO, "%s is not a regular file", path);
        }
        p->size = (uint64_t)st.st_size;
    }
#else
    (void)path;
    free(p);
    return nd_fail(err, ND_ERR_UNSUPPORTED, "file packs need POSIX pread; use nd_pack_open_mem");
#endif
    rc = open_common(p, err);
    if (rc) { nd_pack_close(p); return rc; }
    *out = p;
    return ND_OK;
}

int nd_pack_open_mem(const uint8_t *data, size_t n, nd_pack **out, nd_error *err)
{
    nd_pack *p;
    int rc;
    *out = NULL;
    p = (nd_pack *)calloc(1, sizeof *p);
    if (!p) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    p->fd = -1;
    p->mem = data;
    p->size = n;
    rc = open_common(p, err);
    if (rc) { nd_pack_close(p); return rc; }
    *out = p;
    return ND_OK;
}

void nd_pack_close(nd_pack *p)
{
    if (!p) return;
#ifdef ND_HAVE_PREAD
    if (p->fd >= 0) close(p->fd);
#endif
    free(p->header);
    nd_json_free(p->json);
    free(p->dates);
    free(p->era5t);
    free(p->index);
    free(p);
}

const char *nd_pack_var(const nd_pack *p) { return p->var; }
int nd_pack_tier(const nd_pack *p) { return p->tier; }
int nd_pack_n_days(const nd_pack *p) { return p->n_days; }
int nd_pack_hours_per_day(const nd_pack *p) { return p->hpd; }
const char *nd_pack_date(const nd_pack *p, int d) { return (d >= 0 && d < p->n_days) ? p->dates[d] : NULL; }
const char *nd_pack_product(const nd_pack *p, int d)
{
    return (d >= 0 && d < p->n_days) ? (p->era5t[d] ? "era5t" : "era5") : NULL;
}
uint64_t nd_pack_file_size(const nd_pack *p) { return p->size; }
const char *nd_pack_header_json(const nd_pack *p, size_t *len)
{
    if (len) *len = p->header_len;
    return p->header;
}

int nd_pack_index(const nd_pack *p, int t, int d, int64_t *offset, int64_t *length, uint8_t digest[8])
{
    const uint8_t *e;
    if (t < 0 || t >= ND_TILES || d < 0 || d >= p->n_days) return ND_ERR_ARG;
    e = p->index + ((size_t)t * (size_t)p->n_days + (size_t)d) * 24;
    if (offset) *offset = (int64_t)nd_le64(e);
    if (length) *length = (int64_t)nd_le64(e + 8);
    if (digest) memcpy(digest, e + 16, 8);
    return ND_OK;
}

/* ------------------------------------------------------------------ blob key */

/* appends s as a JSON string the way Python's json.dumps (ensure_ascii) writes it */
static size_t put_json_str(char *o, size_t cap, size_t n, const char *s)
{
    const unsigned char *u = (const unsigned char *)s;
#define PUT(ch) do { if (n < cap) o[n] = (char)(ch); n++; } while (0)
    PUT('"');
    while (*u) {
        unsigned cp;
        int extra, k;
        unsigned char c = *u;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else { cp = c & 0x07; extra = 3; }
        u++;
        for (k = 0; k < extra && (*u & 0xC0) == 0x80; k++, u++) cp = (cp << 6) | (*u & 0x3F);
        if (cp == '"') { PUT('\\'); PUT('"'); }
        else if (cp == '\\') { PUT('\\'); PUT('\\'); }
        else if (cp == '\n') { PUT('\\'); PUT('n'); }
        else if (cp == '\r') { PUT('\\'); PUT('r'); }
        else if (cp == '\t') { PUT('\\'); PUT('t'); }
        else if (cp == '\b') { PUT('\\'); PUT('b'); }
        else if (cp == '\f') { PUT('\\'); PUT('f'); }
        else if (cp >= 0x20 && cp < 0x7F) PUT(cp);
        else {
            char tmp[16];
            int m, len;
            if (cp >= 0x10000) {
                unsigned v = cp - 0x10000;
                len = sprintf(tmp, "\\u%04x\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF));
            } else len = sprintf(tmp, "\\u%04x", cp);
            for (m = 0; m < len; m++) PUT(tmp[m]);
        }
    }
    PUT('"');
#undef PUT
    return n;
}

/* json.dumps([var, tier, date, t]) */
static size_t blob_key(const nd_pack *p, int t, int d, char *o, size_t cap)
{
    char num[32];
    size_t n = 0, k, len;
    if (n < cap) o[n] = '[';
    n++;
    n = put_json_str(o, cap, n, p->var);
    len = (size_t)sprintf(num, ", %d, ", p->tier);
    for (k = 0; k < len; k++, n++) if (n < cap) o[n] = num[k];
    n = put_json_str(o, cap, n, p->dates[d]);
    len = (size_t)sprintf(num, ", %d]", t);
    for (k = 0; k < len; k++, n++) if (n < cap) o[n] = num[k];
    return n;
}

int nd_pack_read_blob(const nd_pack *p, int t, int d, uint8_t **blob, size_t *n, nd_error *err)
{
    int64_t off, len;
    uint8_t want[8], got[8];
    uint8_t *buf;
    char keybuf[512], *key = keybuf;
    size_t klen;
    nd_blake2b_ctx bc;
    int rc;

    *blob = NULL;
    *n = 0;
    if (nd_pack_index(p, t, d, &off, &len, want))
        return nd_fail(err, ND_ERR_ARG, "tile %d day %d out of range", t, d);
    if (off < 0 || len <= 0 || (uint64_t)off > p->size - p->data_start ||
        (uint64_t)len > p->size - p->data_start - (uint64_t)off)
        return nd_fail(err, ND_ERR_FORMAT, "index entry (tile %d, day %d) outside the data area", t, d);
    buf = (uint8_t *)malloc((size_t)len);
    if (!buf) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    if ((rc = read_at(p, p->data_start + (uint64_t)off, buf, (size_t)len, err))) { free(buf); return rc; }

    klen = blob_key(p, t, d, keybuf, sizeof keybuf);
    if (klen > sizeof keybuf) {
        key = (char *)malloc(klen);
        if (!key) { free(buf); return nd_fail(err, ND_ERR_NOMEM, "out of memory"); }
        blob_key(p, t, d, key, klen);
    }
    nd_blake2b_init(&bc, 8);
    nd_blake2b_update(&bc, key, klen);
    nd_blake2b_update(&bc, buf, (size_t)len);
    nd_blake2b_final(&bc, got);
    if (key != keybuf) free(key);
    if (memcmp(got, want, 8) != 0) {
        free(buf);
        return nd_fail(err, ND_ERR_CHECKSUM, "index digest mismatch for tile %d day %d", t, d);
    }
    *blob = buf;
    *n = (size_t)len;
    return ND_OK;
}

int nd_pack_decode_tile(const nd_pack *p, int t, int d, const nd_options *opt, float *out, nd_error *err)
{
    int y0, y1, x0, x1, rc;
    uint8_t *blob;
    size_t n;
    nd_options dflt;
    if (!opt) { nd_options_init(&dflt); opt = &dflt; }
    if (t < 0 || t >= ND_TILES || d < 0 || d >= p->n_days)
        return nd_fail(err, ND_ERR_ARG, "tile %d day %d out of range", t, d);
    nd_tile_bounds(t, &y0, &y1, &x0, &x1);
    if ((rc = nd_pack_read_blob(p, t, d, &blob, &n, err))) return rc;
    rc = nd_blob_decode_into(blob, n, opt, (unsigned)p->hpd, (unsigned)(y1 - y0), (unsigned)(x1 - x0), out,
                             (size_t)p->hpd * (size_t)(y1 - y0) * (size_t)(x1 - x0), NULL, err);
    free(blob);
    if (rc && err) {
        char tmp[sizeof err->msg];
        memcpy(tmp, err->msg, sizeof tmp);
        snprintf(err->msg, sizeof err->msg, "tile %d day %d: %s", t, d, tmp);
    }
    return rc;
}

/* ------------------------------------------------------------------ region decode */

typedef struct {
    const nd_pack *p;
    const nd_options *opt;
    int h0, h1, d0, njobs;
    float *out;
    int next;               /* next job */
    int rc;                 /* first error */
    nd_error err;
#ifdef ND_THREADS
    pthread_mutex_t mu;
#endif
} job_state;

static int run_job(job_state *s, int job, float *tilebuf, nd_error *err)
{
    int d = s->d0 + job / ND_TILES, t = job % ND_TILES;
    int y0, y1, x0, x1, hpd = s->p->hpd, h, ha, hb, rc;
    size_t rows, cols, r;
    nd_tile_bounds(t, &y0, &y1, &x0, &x1);
    rows = (size_t)(y1 - y0);
    cols = (size_t)(x1 - x0);
    if ((rc = nd_pack_decode_tile(s->p, t, d, s->opt, tilebuf, err))) return rc;
    ha = s->h0 > d * hpd ? s->h0 : d * hpd;
    hb = s->h1 < (d + 1) * hpd ? s->h1 : (d + 1) * hpd;
    for (h = ha; h < hb; h++) {
        const float *src = tilebuf + (size_t)(h - d * hpd) * rows * cols;
        float *dst = s->out + (size_t)(h - s->h0) * ND_GRID_Y * ND_GRID_X;
        for (r = 0; r < rows; r++)
            memcpy(dst + ((size_t)y0 + r) * ND_GRID_X + (size_t)x0, src + r * cols, cols * sizeof(float));
    }
    return ND_OK;
}

static void *worker(void *arg)
{
    job_state *s = (job_state *)arg;
    float *tilebuf = (float *)malloc((size_t)s->p->hpd * 46 * 90 * sizeof(float));
    nd_error err;
    for (;;) {
        int job, rc;
#ifdef ND_THREADS
        pthread_mutex_lock(&s->mu);
#endif
        job = (s->rc == ND_OK) ? s->next++ : s->njobs;
#ifdef ND_THREADS
        pthread_mutex_unlock(&s->mu);
#endif
        if (job >= s->njobs) break;
        err.code = 0;
        err.msg[0] = 0;
        rc = tilebuf ? run_job(s, job, tilebuf, &err) : nd_fail(&err, ND_ERR_NOMEM, "out of memory");
        if (rc) {
#ifdef ND_THREADS
            pthread_mutex_lock(&s->mu);
#endif
            if (s->rc == ND_OK) { s->rc = rc; s->err = err; }
#ifdef ND_THREADS
            pthread_mutex_unlock(&s->mu);
#endif
        }
    }
    free(tilebuf);
    return NULL;
}

int nd_pack_decode_hours(const nd_pack *p, int h0, int h1, const nd_options *opt, int nthreads, float *out,
                         nd_error *err)
{
    job_state s;
    nd_options dflt;
    int total = p->n_days * p->hpd, d1;
    if (!opt) { nd_options_init(&dflt); opt = &dflt; }
    if (h0 < 0 || h1 > total || h0 >= h1)
        return nd_fail(err, ND_ERR_ARG, "hour range %d:%d outside 0:%d", h0, h1, total);
    memset(&s, 0, sizeof s);
    s.p = p;
    s.opt = opt;
    s.h0 = h0;
    s.h1 = h1;
    s.out = out;
    s.d0 = h0 / p->hpd;
    d1 = (h1 - 1) / p->hpd + 1;
    s.njobs = (d1 - s.d0) * ND_TILES;
    nd_crc32(0, "", 0); /* fill the CRC tables before any thread starts */
#ifdef ND_THREADS
    if (nthreads > 1) {
        pthread_t *th;
        int i, started = 0;
        if (nthreads > s.njobs) nthreads = s.njobs;
        th = (pthread_t *)malloc((size_t)nthreads * sizeof *th);
        if (!th) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
        pthread_mutex_init(&s.mu, NULL);
        for (i = 0; i < nthreads; i++) {
            if (pthread_create(&th[i], NULL, worker, &s) != 0) break;
            started++;
        }
        if (started == 0) worker(&s);
        for (i = 0; i < started; i++) pthread_join(th[i], NULL);
        pthread_mutex_destroy(&s.mu);
        free(th);
    } else
#endif
    {
        (void)nthreads;
        worker(&s);
    }
    if (s.rc) {
        if (err) *err = s.err;
        return s.rc;
    }
    return ND_OK;
}

/* ------------------------------------------------------------------ verify */

int nd_pack_verify_structure(const nd_pack *p, int check_blob_digests, nd_error *err)
{
    int t, d, rc;
    int64_t expect = 0, off, len;
    for (t = 0; t < ND_TILES; t++)
        for (d = 0; d < p->n_days; d++) {
            nd_pack_index(p, t, d, &off, &len, NULL);
            if (off != expect)
                return nd_fail(err, ND_ERR_FORMAT, "blob (tile %d, day %d) at offset %lld, expected %lld", t, d,
                               (long long)off, (long long)expect);
            if (len <= 0) return nd_fail(err, ND_ERR_FORMAT, "blob (tile %d, day %d) has length %lld", t, d, (long long)len);
            if (len > INT64_MAX - expect) return nd_fail(err, ND_ERR_FORMAT, "blob lengths overflow");
            expect += len;
        }
    if ((uint64_t)expect != p->size - p->data_start)
        return nd_fail(err, ND_ERR_FORMAT, "file is %llu bytes, blobs end at %llu", (unsigned long long)p->size,
                       (unsigned long long)(p->data_start + (uint64_t)expect));
    if (check_blob_digests)
        for (t = 0; t < ND_TILES; t++)
            for (d = 0; d < p->n_days; d++) {
                uint8_t *b;
                size_t n;
                if ((rc = nd_pack_read_blob(p, t, d, &b, &n, err))) return rc;
                free(b);
            }
    return ND_OK;
}

int nd_pack_sha256(const nd_pack *p, uint8_t out[32], nd_error *err)
{
    nd_sha256_ctx c;
    uint64_t off = 0;
    size_t chunk = 1 << 22;
    uint8_t *buf = (uint8_t *)malloc(chunk);
    int rc;
    if (!buf) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    nd_sha256_init(&c);
    while (off < p->size) {
        size_t n = p->size - off < chunk ? (size_t)(p->size - off) : chunk;
        if ((rc = read_at(p, off, buf, n, err))) { free(buf); return rc; }
        nd_sha256_update(&c, buf, n);
        off += n;
    }
    nd_sha256_final(&c, out);
    free(buf);
    return ND_OK;
}
