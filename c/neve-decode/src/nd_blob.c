/* Tile blobs: E5C1 v3 container, masks, exceptions, bound map, post-processing,
 * digest, and the EWD1 rain wrapper (FORMAT.md sections 3-7, 11-13). */
#include "nd_internal.h"
#include "nd_hash.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <zstd.h>

int nd_fail(nd_error *err, int code, const char *fmt, ...)
{
    if (err) {
        va_list ap;
        err->code = code;
        va_start(ap, fmt);
        vsnprintf(err->msg, sizeof err->msg, fmt, ap);
        va_end(ap);
    }
    return code;
}

const char *nd_status_str(int code)
{
    switch (code) {
    case ND_OK: return "ok";
    case ND_ERR_IO: return "I/O error";
    case ND_ERR_NOMEM: return "out of memory";
    case ND_ERR_FORMAT: return "malformed input";
    case ND_ERR_CHECKSUM: return "checksum mismatch";
    case ND_ERR_DIGEST: return "decoded-value digest mismatch";
    case ND_ERR_UNSUPPORTED: return "unsupported";
    case ND_ERR_ARG: return "bad argument";
    case ND_ERR_LIMIT: return "size limit exceeded";
    }
    return "unknown error";
}

void nd_options_init(nd_options *o)
{
    o->check_digest = 1;
    o->max_values = (uint64_t)1 << 28;
}

static const char *const METHOD_NAMES[8] = {"", "ctx", "ctx-2d", "ctx3", "hier", "hier2", "varbound", "const"};

const char *nd_method_name(int m) { return (m >= 1 && m <= 7) ? METHOD_NAMES[m] : "?"; }

const char *nd_mask_name(int k)
{
    switch (k) {
    case ND_MASK_NONE: return "none";
    case ND_MASK_ALL: return "all";
    case ND_MASK_CTX: return "ctx";
    case ND_MASK_ZSTD: return "zstd";
    }
    return "?";
}

int nd_models_alloc(nd_models *m, size_t nc, size_t nsign)
{
    size_t i;
    m->S0 = nc;
    m->NSIGN = nsign;
    m->E0 = nc + nc * nsign;
    m->M0 = m->E0 + nc * 64;
    m->total = m->M0 + 64 * 64;
    m->pf = (uint16_t *)malloc(2 * m->total * sizeof(uint16_t));
    if (!m->pf) return -1;
    m->ps = m->pf + m->total;
    for (i = 0; i < 2 * m->total; i++) m->pf[i] = 16384;
    return 0;
}

void nd_models_free(nd_models *m)
{
    free(m->pf);
    m->pf = m->ps = NULL;
}

/* Decompresses one or more concatenated zstd frames (the reference accepts several;
 * bytes that are not a frame are an error). At most cap bytes of output. */
int nd_zstd_frame(const uint8_t *src, size_t n, uint8_t *dst, size_t cap, size_t *outn,
                  nd_error *err, const char *what)
{
    ZSTD_DCtx *d;
    size_t pos = 0, opos = 0;
    int rc = ND_OK;
    if (n == 0) return nd_fail(err, ND_ERR_FORMAT, "%s: empty zstd data", what);
    d = ZSTD_createDCtx();
    if (!d) return nd_fail(err, ND_ERR_NOMEM, "out of memory (zstd)");
    while (pos < n && rc == ND_OK) {
        ZSTD_inBuffer in;
        ZSTD_outBuffer out;
        size_t ret, fsize = ZSTD_findFrameCompressedSize(src + pos, n - pos);
        if (ZSTD_isError(fsize)) {
            rc = nd_fail(err, ND_ERR_FORMAT, "%s: bad zstd frame at byte %lu (%s)", what, (unsigned long)pos,
                         ZSTD_getErrorName(fsize));
            break;
        }
        ZSTD_DCtx_reset(d, ZSTD_reset_session_only);
        in.src = src + pos; in.size = fsize; in.pos = 0;
        out.dst = dst + opos; out.size = cap - opos; out.pos = 0;
        for (;;) {
            ret = ZSTD_decompressStream(d, &out, &in);
            if (ZSTD_isError(ret)) {
                rc = nd_fail(err, ND_ERR_FORMAT, "%s: zstd error (%s)", what, ZSTD_getErrorName(ret));
                break;
            }
            if (ret == 0) break;                   /* frame complete */
            if (out.pos == out.size) {             /* output full: is there more? */
                uint8_t extra;
                ZSTD_outBuffer o2;
                o2.dst = &extra; o2.size = 1; o2.pos = 0;
                ret = ZSTD_decompressStream(d, &o2, &in);
                if (!ZSTD_isError(ret) && o2.pos == 0 && ret == 0) break; /* exact fit */
                rc = nd_fail(err, ND_ERR_FORMAT, "%s: decompressed size exceeds %lu bytes", what,
                             (unsigned long)cap);
                break;
            }
            if (in.pos == in.size) {
                rc = nd_fail(err, ND_ERR_FORMAT, "%s: truncated zstd frame", what);
                break;
            }
        }
        opos += out.pos;
        pos += fsize;
    }
    ZSTD_freeDCtx(d);
    if (rc == ND_OK) *outn = opos;
    return rc;
}

/* ------------------------------------------------------------------ container */

static int parse_e5c1(const uint8_t *b, size_t n, nd_blob_header *h, nd_error *err)
{
    const uint8_t *body, *p, *end;
    size_t blen, k;
    uint32_t crc;
    uint16_t ver;
    const uint8_t **sec[4];
    size_t *slen[4];

    if (n < 10 || memcmp(b, "E5C1", 4) != 0) return nd_fail(err, ND_ERR_FORMAT, "not an E5C1 blob");
    ver = nd_le16(b + 4);
    if (ver != 3 && ver != 4) return nd_fail(err, ND_ERR_UNSUPPORTED, "E5C1 version %u", ver);
    body = b + 10;
    blen = n - 10;
    crc = nd_crc32(0, body, blen);
    if (crc != nd_le32(b + 6))
        return nd_fail(err, ND_ERR_CHECKSUM, "E5C1 CRC-32 mismatch (stored %08x, computed %08x)",
                       nd_le32(b + 6), crc);
    if (blen < 32) return nd_fail(err, ND_ERR_FORMAT, "E5C1 body too short");
    h->method = body[0];
    if (h->method < 1 || h->method > 7)
        return nd_fail(err, ND_ERR_FORMAT, "E5C1 method index %d invalid", h->method);
    h->T = nd_le16(body + 1);
    h->Y = nd_le16(body + 3);
    h->X = nd_le16(body + 5);
    h->eb = nd_lef64(body + 7);
    h->lo = nd_lef64(body + 15);
    h->hi = nd_lef64(body + 23);
    h->n_rules = body[31];
    p = body + 32;
    end = body + blen;
    if ((size_t)(end - p) < 24 * (size_t)h->n_rules + 8)
        return nd_fail(err, ND_ERR_FORMAT, "E5C1 body too short for %u rules", h->n_rules);
    h->rules = p;
    p += 24 * (size_t)h->n_rules;
    memcpy(h->digest, p, 8);
    p += 8;
    sec[0] = &h->payload; sec[1] = &h->mask; sec[2] = &h->outliers; sec[3] = &h->ebmap;
    slen[0] = &h->payload_len; slen[1] = &h->mask_len; slen[2] = &h->outliers_len; slen[3] = &h->ebmap_len;
    for (k = 0; k < 4; k++) {
        uint32_t L;
        if (end - p < 4) return nd_fail(err, ND_ERR_FORMAT, "E5C1 section %u header missing", (unsigned)k);
        L = nd_le32(p);
        p += 4;
        if ((size_t)(end - p) < L)
            return nd_fail(err, ND_ERR_FORMAT, "E5C1 section %u (%u bytes) runs past the body",
                           (unsigned)k, L);
        *sec[k] = p;
        *slen[k] = L;
        p += L;
    }
    if (p != end)
        return nd_fail(err, ND_ERR_FORMAT, "E5C1 body has %lu bytes after the fourth section",
                       (unsigned long)(end - p));
    if ((ver == 4) != (h->ebmap_len >= 2 && nd_le16(h->ebmap) == 0)
        || (ver == 4 && h->method != ND_METHOD_VARBOUND))
        return nd_fail(err, ND_ERR_FORMAT, "inconsistent voxel map and blob version");
    if (h->T == 0 || h->Y == 0 || h->X == 0)
        return nd_fail(err, ND_ERR_FORMAT, "E5C1 shape (%u, %u, %u) is empty", h->T, h->Y, h->X);
    if (h->mask_len == 0) h->mask_kind = ND_MASK_NONE;
    else if (h->mask_len == 1 && h->mask[0] == 1) h->mask_kind = ND_MASK_ALL;
    else if (h->mask[0] == 2) h->mask_kind = ND_MASK_CTX;
    else h->mask_kind = ND_MASK_ZSTD;
    return ND_OK;
}

int nd_blob_parse(const uint8_t *b, size_t n, nd_blob_header *h, nd_error *err)
{
    memset(h, 0, sizeof *h);
    if (n >= 4 && memcmp(b, "EWD1", 4) == 0) {
        int rc;
        if (n < 12) return nd_fail(err, ND_ERR_FORMAT, "EWD1 blob too short");
        rc = parse_e5c1(b + 12, n - 12, h, err);
        h->kind = ND_KIND_EWD1;
        h->wd_c = nd_lef32(b + 4);
        h->wd_dry_below = nd_lef32(b + 8);
        /* the encoder writes a finite c with the sign bit clear; anything else would
         * decode negative or non-finite rain (the wrapper has no checksum of its own) */
        if (rc == ND_OK && (!isfinite(h->wd_c) || signbit(h->wd_c)))
            return nd_fail(err, ND_ERR_FORMAT, "EWD1 correction %g is not finite and non-negative",
                           (double)h->wd_c);
        return rc;
    }
    if (n >= 4 && memcmp(b, "E5C1", 4) == 0) {
        h->kind = ND_KIND_E5C1;
        return parse_e5c1(b, n, h, err);
    }
    return nd_fail(err, ND_ERR_FORMAT, "unknown blob magic");
}

/* ------------------------------------------------------------------ mask */

/* The rows are len / T bytes each; only the first Y*X bits of a row are used, so rows
 * longer than ceil(Y*X/8) are accepted (as the reference decoders do, shown by
 * spec_probe.py). The decompressed size is capped at 8 x the exact size + 4 KiB. */
static int decode_mask_zstd(const nd_blob_header *h, uint8_t *M, nd_error *err)
{
    size_t YX = (size_t)h->Y * h->X, need = (YX + 7) / 8, total = need * h->T, cap = 8 * total + 4096;
    size_t got, nrow, t, k;
    uint8_t *buf = (uint8_t *)malloc(cap);
    int rc;
    if (!buf) return nd_fail(err, ND_ERR_NOMEM, "out of memory (mask)");
    rc = nd_zstd_frame(h->mask, h->mask_len, buf, cap, &got, err, "mask");
    if (rc) { free(buf); return rc; }
    nrow = got / h->T;
    if (got % h->T != 0 || nrow < need) {
        free(buf);
        return nd_fail(err, ND_ERR_FORMAT, "mask: %lu bytes is not %u rows of at least %lu bytes",
                       (unsigned long)got, h->T, (unsigned long)need);
    }
    for (t = 1; t < h->T; t++) { /* running XOR over rows */
        uint8_t *row = buf + t * nrow, *prev = row - nrow;
        for (k = 0; k < nrow; k++) row[k] ^= prev[k];
    }
    for (t = 0; t < h->T; t++) {
        const uint8_t *row = buf + t * nrow;
        uint8_t *m = M + t * YX;
        for (k = 0; k < YX; k++) m[k] = (row[k >> 3] >> (7 - (k & 7))) & 1;
    }
    free(buf);
    return ND_OK;
}

static int decode_mask_ctx(const nd_blob_header *h, uint8_t *M, nd_error *err)
{
    size_t T = h->T, Y = h->Y, X = h->X, YX = Y * X, t, i, j, pos;
    const uint8_t *s;
    size_t n;
    uint64_t n0[1024], n1[1024];
    uint32_t range = 0xFFFFFFFFu, code = 0;
    int k;

    if (h->mask_len < 5) return nd_fail(err, ND_ERR_FORMAT, "ctx mask: too short");
    if ((uint64_t)nd_le32(h->mask + 1) != (uint64_t)T * YX)
        return nd_fail(err, ND_ERR_FORMAT, "ctx mask: count %u does not match the shape",
                       nd_le32(h->mask + 1));
    s = h->mask + 5;
    n = h->mask_len - 5;
    for (k = 0; k < 1024; k++) n0[k] = n1[k] = 1;
    pos = 1; /* stream byte 0 is the encoder's initial cache byte */
    for (k = 0; k < 4; k++) { code = (code << 8) | (pos < n ? s[pos] : 0); pos++; }

    for (t = 0; t < T; t++) {
        uint8_t *m = M + t * YX, *mp = t > 0 ? M + (t - 1) * YX : NULL;
        for (i = 0; i < Y; i++)
            for (j = 0; j < X; j++) {
                unsigned ctx = 0;
                uint64_t p0;
                uint32_t bound;
                int bit;
                if (j > 0) ctx |= (unsigned)m[i * X + j - 1];
                if (i > 0) {
                    ctx |= (unsigned)m[(i - 1) * X + j] << 1;
                    if (j > 0) ctx |= (unsigned)m[(i - 1) * X + j - 1] << 2;
                    if (j + 1 < X) ctx |= (unsigned)m[(i - 1) * X + j + 1] << 3;
                }
                if (t > 0) {
                    ctx |= (unsigned)mp[i * X + j] << 4;
                    if (j > 0) ctx |= (unsigned)mp[i * X + j - 1] << 5;
                    if (j + 1 < X) ctx |= (unsigned)mp[i * X + j + 1] << 6;
                    if (i > 0) ctx |= (unsigned)mp[(i - 1) * X + j] << 7;
                    if (i + 1 < Y) ctx |= (unsigned)mp[(i + 1) * X + j] << 8;
                } else {
                    ctx |= 1u << 9;
                }
                p0 = (n0[ctx] << 12) / (n0[ctx] + n1[ctx]);
                if (p0 < 1) p0 = 1;
                if (p0 > 4095) p0 = 4095;
                bound = (range >> 12) * (uint32_t)p0;
                if (code < bound) { range = bound; bit = 0; n0[ctx] += 2; }
                else { code -= bound; range -= bound; bit = 1; n1[ctx] += 2; }
                while (range < (1u << 24)) {
                    range <<= 8;
                    code = (code << 8) | (pos < n ? s[pos] : 0);
                    pos++;
                }
                m[i * X + j] = (uint8_t)bit;
            }
    }
    return ND_OK;
}

static int decode_mask(const nd_blob_header *h, uint8_t *M, nd_error *err)
{
    size_t N = (size_t)h->T * h->Y * h->X;
    switch (h->mask_kind) {
    case ND_MASK_NONE: memset(M, 0, N); return ND_OK;
    case ND_MASK_ALL: memset(M, 1, N); return ND_OK;
    case ND_MASK_CTX: return decode_mask_ctx(h, M, err);
    default: return decode_mask_zstd(h, M, err);
    }
}

/* ------------------------------------------------------------------ exceptions */

static int read_outliers(const nd_blob_header *h, uint8_t **content, size_t *count, nd_error *err)
{
    size_t N = (size_t)h->T * h->Y * h->X, cap = 12 * N, got;
    uint8_t *buf;
    int rc;
    *content = NULL;
    *count = 0;
    if (h->outliers_len == 0) return ND_OK;
    buf = (uint8_t *)malloc(cap);
    if (!buf) return nd_fail(err, ND_ERR_NOMEM, "out of memory (exceptions)");
    rc = nd_zstd_frame(h->outliers, h->outliers_len, buf, cap, &got, err, "exceptions");
    if (rc) { free(buf); return rc; }
    if (got % 12 != 0) {
        free(buf);
        return nd_fail(err, ND_ERR_FORMAT, "exceptions: %lu bytes is not a multiple of 12",
                       (unsigned long)got);
    }
    *content = buf;
    *count = got / 12;
    return ND_OK;
}

int nd_blob_count_outliers(const nd_blob_header *h, size_t *count, nd_error *err)
{
    uint8_t *c;
    int rc = read_outliers(h, &c, count, err);
    free(c);
    return rc;
}

/* ------------------------------------------------------------------ bound map */

static int read_ebmap(const nd_blob_header *h, double *map, size_t count, nd_error *err)
{
    const uint8_t *p = h->ebmap;
    size_t n = h->ebmap_len, got, k;
    unsigned nb;
    double bounds[255];
    uint8_t *idx;
    int rc;
    int volume = n >= 2 && nd_le16(p) == 0;
    if (volume) {
        if (n < 9 || nd_le16(p + 2) != h->T)
            return nd_fail(err, ND_ERR_FORMAT, "bound map: invalid depth");
        p += 4;
        n -= 4;
    }
    if (n < 5) return nd_fail(err, ND_ERR_FORMAT, "bound map: too short");
    if (nd_le16(p) != h->Y || nd_le16(p + 2) != h->X)
        return nd_fail(err, ND_ERR_FORMAT, "bound map: shape (%u, %u) differs from the blob's (%u, %u)",
                       nd_le16(p), nd_le16(p + 2), h->Y, h->X);
    nb = p[4];
    if (n < 5 + 8 * (size_t)nb) return nd_fail(err, ND_ERR_FORMAT, "bound map: bounds truncated");
    for (k = 0; k < nb; k++) {
        bounds[k] = nd_lef64(p + 5 + 8 * k);
        if (volume && (!isfinite(bounds[k]) || bounds[k] <= 0))
            return nd_fail(err, ND_ERR_FORMAT, "invalid voxel bound");
    }
    idx = (uint8_t *)malloc(count);
    if (!idx) return nd_fail(err, ND_ERR_NOMEM, "out of memory (bound map)");
    rc = nd_zstd_frame(p + 5 + 8 * nb, n - 5 - 8 * nb, idx, count, &got, err, "bound map");
    if (rc) { free(idx); return rc; }
    if (got != count) {
        free(idx);
        return nd_fail(err, ND_ERR_FORMAT, "bound map: %lu indexes, expected %lu", (unsigned long)got,
                       (unsigned long)count);
    }
    for (k = 0; k < count; k++) {
        double v;
        if (idx[k] >= nb) {
            unsigned bad = idx[k];
            free(idx);
            return nd_fail(err, ND_ERR_FORMAT, "bound map: index %u out of range (%u bounds)", bad, nb);
        }
        v = bounds[idx[k]];
        map[k] = isnan(v) ? v : (v < h->eb ? v : h->eb); /* numpy.minimum(map, eb) */
    }
    free(idx);
    return ND_OK;
}

/* ------------------------------------------------------------------ decode */

static int decode_e5c1(const nd_blob_header *h, const nd_options *opt, float *out, nd_error *err)
{
    size_t N = (size_t)h->T * h->Y * h->X, k;
    uint8_t *M = NULL, *outl = NULL;
    double *x = NULL, *ebmap = NULL, *rules = NULL;
    size_t n_out = 0;
    int rc = ND_OK;

    M = (uint8_t *)malloc(N);
    x = (double *)malloc(N * sizeof *x);
    if (!M || !x) { rc = nd_fail(err, ND_ERR_NOMEM, "out of memory (%lu values)", (unsigned long)N); goto done; }
    if ((rc = decode_mask(h, M, err))) goto done;

    if (h->method == ND_METHOD_CONST) {
        double v;
        if (h->payload_len == 0) v = (double)nd_nan32();
        else if (h->payload_len == 8) v = nd_lef64(h->payload);
        else { rc = nd_fail(err, ND_ERR_FORMAT, "const payload of %lu bytes", (unsigned long)h->payload_len); goto done; }
        for (k = 0; k < N; k++) x[k] = v;
    } else {
        nd_payload_in in;
        memset(&in, 0, sizeof in);
        in.T = h->T; in.Y = h->Y; in.X = h->X;
        in.eb = h->eb; in.lo = h->lo; in.hi = h->hi;
        in.M = M;
        in.payload = h->payload;
        in.payload_len = h->payload_len;
        /* a range-coded payload starts with the 5 bytes the decoder primes itself with;
         * shorter ones are refused by every decoder (FORMAT.md section 16) rather than
         * read as zero-extended (ctx-2d checks each frame) */
        if (h->method != ND_METHOD_CTX2D && h->payload_len < ND_RC_PRIMING) {
            rc = nd_fail(err, ND_ERR_FORMAT, "range-coded payload of %lu bytes, shorter than its %d priming bytes",
                         (unsigned long)h->payload_len, ND_RC_PRIMING);
            goto done;
        }
        if (h->method == ND_METHOD_VARBOUND) {
            if (h->n_rules) {
                rules = (double *)malloc(3 * h->n_rules * sizeof *rules);
                if (!rules) { rc = nd_fail(err, ND_ERR_NOMEM, "out of memory"); goto done; }
                for (k = 0; k < 3 * (size_t)h->n_rules; k++) rules[k] = nd_lef64(h->rules + 8 * k);
            }
            in.n_rules = h->n_rules;
            in.rules = rules;
            if (h->ebmap_len) {
                in.voxel_map = h->ebmap_len >= 2 && nd_le16(h->ebmap) == 0;
                size_t count = in.voxel_map ? N : (size_t)h->Y * h->X;
                ebmap = (double *)malloc(count * sizeof *ebmap);
                if (!ebmap) { rc = nd_fail(err, ND_ERR_NOMEM, "out of memory"); goto done; }
                if ((rc = read_ebmap(h, ebmap, count, err))) goto done;
                in.ebmap = ebmap;
            }
        }
        switch (h->method) {
        case ND_METHOD_HIER: case ND_METHOD_HIER2: case ND_METHOD_VARBOUND:
            rc = nd_decode_hier(&in, h->method, x, err); break;
        case ND_METHOD_CTX: rc = nd_decode_ctx(&in, x, err); break;
        case ND_METHOD_CTX2D: rc = nd_decode_ctx2d(&in, x, err); break;
        case ND_METHOD_CTX3: rc = nd_decode_ctx3(&in, x, err); break;
        default: rc = nd_fail(err, ND_ERR_FORMAT, "method %d", h->method);
        }
        if (rc) goto done;
    }

    /* section 12: float32, clip to the float32 limits, NaN, exceptions, digest.
     * lo32 = float32(lo) if the double lo is finite, else -inf (hi likewise, +inf); a
     * finite lo beyond the float32 range thus becomes +inf (IEEE conversion). The clip
     * runs if either float32 limit is finite, as min(max(v, lo32), hi32): with lo32 =
     * +inf and a finite hi32 every value becomes hi32. That is what the Python and
     * Rust decoders do (spec_probe.py, mixed limits); if both float32 limits are
     * infinite there is no clip. */
    {
        float lo32 = isfinite(h->lo) ? (float)h->lo : -HUGE_VALF;
        float hi32 = isfinite(h->hi) ? (float)h->hi : HUGE_VALF;
        float nanv = nd_nan32();
        for (k = 0; k < N; k++) out[k] = (float)x[k];
        if (isfinite(lo32) || isfinite(hi32))
            for (k = 0; k < N; k++) {
                float t = out[k] < lo32 ? lo32 : out[k];
                out[k] = t > hi32 ? hi32 : t;
            }
        for (k = 0; k < N; k++)
            if (M[k]) out[k] = nanv;
    }
    if ((rc = read_outliers(h, &outl, &n_out, err))) goto done;
    {
        /* running sum of the deltas; indexes must stay inside [0, N) (Python's fancy
         * indexing would also accept negative ones; the encoder never writes them) */
        int64_t idx = 0;
        for (k = 0; k < n_out; k++) {
            int64_t d = (int64_t)nd_le64(outl + 8 * k);
            if (k == 0) idx = d;
            else if (d > (int64_t)N || d < -(int64_t)N) idx = -1; /* certainly out of range */
            else idx += d;
            if (idx < 0 || (uint64_t)idx >= (uint64_t)N) {
                rc = nd_fail(err, ND_ERR_FORMAT, "exception %lu: index out of range", (unsigned long)k);
                goto done;
            }
            memcpy(&out[idx], outl + 8 * n_out + 4 * k, 4);
        }
    }
    if (opt->check_digest) {
        nd_blake2b_ctx bc;
        uint8_t dg[8];
        nd_blake2b_init(&bc, 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        for (k = 0; k < N; k++) {
            uint32_t u;
            uint8_t le[4];
            memcpy(&u, &out[k], 4);
            le[0] = (uint8_t)u; le[1] = (uint8_t)(u >> 8); le[2] = (uint8_t)(u >> 16); le[3] = (uint8_t)(u >> 24);
            nd_blake2b_update(&bc, le, 4);
        }
#else
        nd_blake2b_update(&bc, out, N * 4);
#endif
        nd_blake2b_final(&bc, dg);
        if (memcmp(dg, h->digest, 8) != 0) {
            char a[17], b[17];
            nd_hex(h->digest, 8, a);
            nd_hex(dg, 8, b);
            rc = nd_fail(err, ND_ERR_DIGEST, "decoded values do not match the blob digest (stored %s, got %s)", a, b);
            goto done;
        }
    }
done:
    free(M); free(x); free(outl); free(ebmap); free(rules);
    return rc;
}

int nd_blob_decode_into(const uint8_t *blob, size_t n, const nd_options *opt, unsigned eT,
                        unsigned eY, unsigned eX, float *out, size_t out_count, nd_blob_header *hout,
                        nd_error *err)
{
    nd_blob_header hh, *h = hout ? hout : &hh;
    nd_options dflt;
    size_t N, k;
    int rc;
    if (!opt) { nd_options_init(&dflt); opt = &dflt; }
    if ((rc = nd_blob_parse(blob, n, h, err))) return rc;
    if ((eT && h->T != eT) || (eY && h->Y != eY) || (eX && h->X != eX))
        return nd_fail(err, ND_ERR_FORMAT, "blob shape (%u, %u, %u), expected (%u, %u, %u)", h->T,
                       h->Y, h->X, eT, eY, eX);
    N = (size_t)h->T * h->Y * h->X;
    if ((uint64_t)N > opt->max_values)
        return nd_fail(err, ND_ERR_LIMIT, "blob of %lu values exceeds the limit", (unsigned long)N);
    if (out_count < N) return nd_fail(err, ND_ERR_ARG, "output buffer too small");
    if ((rc = decode_e5c1(h, opt, out, err))) return rc;
    if (h->kind == ND_KIND_EWD1) {
        float c = h->wd_c;
        for (k = 0; k < N; k++) {
            if (isnan(out[k])) out[k] = 0.0f;
            else if (out[k] == 0.0f) out[k] = c;
        }
    }
    return ND_OK;
}

int nd_blob_decode(const uint8_t *blob, size_t n, const nd_options *opt, float **out,
                   nd_blob_header *hout, nd_error *err)
{
    nd_blob_header h;
    nd_options dflt;
    size_t N;
    int rc;
    *out = NULL;
    if (!opt) { nd_options_init(&dflt); opt = &dflt; }
    if ((rc = nd_blob_parse(blob, n, &h, err))) return rc;
    N = (size_t)h.T * h.Y * h.X;
    if ((uint64_t)N > opt->max_values)
        return nd_fail(err, ND_ERR_LIMIT, "blob of %lu values exceeds the limit", (unsigned long)N);
    *out = (float *)malloc(N * sizeof(float));
    if (!*out) return nd_fail(err, ND_ERR_NOMEM, "out of memory");
    rc = nd_blob_decode_into(blob, n, opt, 0, 0, 0, *out, N, hout, err);
    if (rc) { free(*out); *out = NULL; }
    return rc;
}
