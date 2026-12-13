/* Internal helpers shared by the decoder modules. */
#ifndef ND_INTERNAL_H
#define ND_INTERNAL_H

#include "neve_decode.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define ND_INLINE static __inline__
#define ND_PRINTF(a, b) __attribute__((format(printf, a, b)))
#else
#define ND_INLINE static
#define ND_PRINTF(a, b)
#endif

int nd_fail(nd_error *err, int code, const char *fmt, ...) ND_PRINTF(3, 4);

/* little-endian loads */
ND_INLINE uint16_t nd_le16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
ND_INLINE uint32_t nd_le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
ND_INLINE uint64_t nd_le64(const uint8_t *p)
{
    return (uint64_t)nd_le32(p) | ((uint64_t)nd_le32(p + 4) << 32);
}
ND_INLINE double nd_lef64(const uint8_t *p)
{
    uint64_t u = nd_le64(p);
    double d;
    memcpy(&d, &u, 8);
    return d;
}
ND_INLINE float nd_lef32(const uint8_t *p)
{
    uint32_t u = nd_le32(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* NaN as written by the reference decoder for missing points */
#define ND_NAN_BITS 0x7FC00000u
ND_INLINE float nd_nan32(void)
{
    uint32_t u = ND_NAN_BITS;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Python's max(a, b) / min(a, b): the first argument unless the second compares
 * greater / smaller (so a NaN first argument is kept). */
ND_INLINE double nd_pymax(double a, double b) { return b > a ? b : a; }
ND_INLINE double nd_pymin(double a, double b) { return b < a ? b : a; }

/* zstd: decompress exactly one frame into dst (capacity cap). The output length is
 * stored in *outn; more output than cap is an error. */
int nd_zstd_frame(const uint8_t *src, size_t n, uint8_t *dst, size_t cap, size_t *outn,
                  nd_error *err, const char *what);

/* ------------------------------------------------------------------ range decoder
 * (FORMAT.md section 8) */
typedef struct {
    const uint8_t *buf;
    size_t n, pos;
    uint32_t range, code;
} nd_rc;

ND_INLINE uint32_t nd_rc_byte(nd_rc *r)
{
    uint32_t b = r->pos < r->n ? r->buf[r->pos] : 0; /* past the end reads as 0 */
    r->pos++;
    return b;
}

/* bytes the range decoder reads before the first symbol; payloads must have them */
#define ND_RC_PRIMING 5

ND_INLINE void nd_rc_init(nd_rc *r, const uint8_t *buf, size_t n)
{
    int i;
    r->buf = buf;
    r->n = n;
    r->pos = 0;
    r->code = 0;
    for (i = 0; i < 5; i++) r->code = (r->code << 8) | nd_rc_byte(r);
    r->range = 0xFFFFFFFFu;
}

/* pf and ps: the fast and slow probability (of a 0 bit, 15-bit fixed point) */
ND_INLINE int nd_rc_bit(nd_rc *r, uint16_t *pf, uint16_t *ps, size_t i)
{
    uint32_t p = ((uint32_t)pf[i] + (uint32_t)ps[i]) >> 1;
    uint32_t bound;
    int bit;
    if (p < 48) p = 48;
    if (p > 32768 - 48) p = 32768 - 48;
    bound = (r->range >> 15) * p;
    if (r->code < bound) {
        r->range = bound;
        bit = 0;
    } else {
        r->code -= bound;
        r->range -= bound;
        bit = 1;
    }
    while (r->range < (1u << 24)) {
        r->range <<= 8;
        r->code = (r->code << 8) | nd_rc_byte(r);
    }
    if (bit == 0) {
        pf[i] = (uint16_t)(pf[i] + ((32768u - pf[i]) >> 4));
        ps[i] = (uint16_t)(ps[i] + ((32768u - ps[i]) >> 7));
    } else {
        pf[i] = (uint16_t)(pf[i] - (pf[i] >> 4));
        ps[i] = (uint16_t)(ps[i] - (ps[i] >> 7));
    }
    return bit;
}

typedef struct {
    size_t S0, NSIGN, E0, M0, total;
    uint16_t *pf, *ps;
} nd_models;

int nd_models_alloc(nd_models *m, size_t nc, size_t nsign);
void nd_models_free(nd_models *m);

/* Signed residual (section 8). Values with exponent 63 do not fit in int64; they
 * wrap like the reference's int64 arithmetic (only reachable on corrupt input). */
ND_INLINE int64_t nd_rc_residual(nd_rc *r, nd_models *m, size_t c, size_t s)
{
    int neg, k = 0, j;
    uint64_t mag = 1;
    if (nd_rc_bit(r, m->pf, m->ps, c) == 1) return 0; /* Z0 = 0 */
    neg = nd_rc_bit(r, m->pf, m->ps, m->S0 + c * m->NSIGN + s);
    while (k < 63 && nd_rc_bit(r, m->pf, m->ps, m->E0 + c * 64 + (size_t)k) == 1) k++;
    for (j = 0; j < k; j++)
        mag = (mag << 1) | (uint64_t)nd_rc_bit(r, m->pf, m->ps, m->M0 + (size_t)k * 64 + (size_t)j);
    return neg ? (int64_t)(0 - mag) : (int64_t)mag; /* two's complement wrap */
}

/* ------------------------------------------------------------------ payloads
 * Each decodes into x (T*Y*X doubles); M is the mask (1 = missing or exception). */
typedef struct {
    unsigned T, Y, X;
    double eb, lo, hi;            /* header values, unmodified */
    const uint8_t *M;
    const uint8_t *payload;
    size_t payload_len;
    /* varbound only */
    unsigned n_rules;
    const double *rules;          /* n_rules x 3 */
    const double *ebmap;          /* Y*X or T*Y*X bounds (already min-ed with eb) or NULL */
    int voxel_map;
} nd_payload_in;

int nd_decode_hier(const nd_payload_in *in, int method, double *x, nd_error *err);
int nd_decode_ctx(const nd_payload_in *in, double *x, nd_error *err);   /* ctx and ctx-2d frames */
int nd_decode_ctx2d(const nd_payload_in *in, double *x, nd_error *err);
int nd_decode_ctx3(const nd_payload_in *in, double *x, nd_error *err);

#endif
