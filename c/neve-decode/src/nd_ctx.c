/* Payload methods ctx, ctx-2d and ctx3 (FORMAT.md section 10).
 *
 * Integer arithmetic that could overflow on corrupt input is done in uint64 and
 * wraps like the reference's int64; float-to-integer conversions are checked. */
#include "nd_internal.h"

#include <math.h>
#include <stdlib.h>

#define NK 6

/* wrapping int64 helpers */
ND_INLINE int64_t wadd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
ND_INLINE int64_t wsub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
ND_INLINE int64_t wabs(int64_t a) { return a < 0 ? (int64_t)(0 - (uint64_t)a) : a; }

static int64_t floordiv2(int64_t a) { return a >= 0 ? a / 2 : -((-(a + 1)) / 2) - 1; }

/* double -> int64, refusing values the conversion cannot represent */
static int to_i64(double v, int64_t *out)
{
    if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0)) return -1;
    *out = (int64_t)v;
    return 0;
}

static int64_t medi(int64_t a, int64_t b, int64_t c)
{
    int64_t mx = a > b ? a : b, mn = a < b ? a : b;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return wsub(wadd(a, b), c);
}

static double medf(double a, double b, double c)
{
    /* max(a, b) / min(a, b) as Python's builtins: the first argument unless the
     * second compares greater / smaller */
    double mx = b > a ? b : a, mn = b < a ? b : a;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return a + b - c;
}

static int abucket(int64_t a)
{
    if (a <= 2) return (int)a;
    if (a <= 4) return 3;
    if (a <= 7) return 4;
    if (a <= 12) return 5;
    if (a <= 20) return 6;
    if (a <= 35) return 7;
    if (a <= 60) return 8;
    if (a <= 100) return 9;
    return 10;
}

static int sbucket(int64_t s)
{
    if (s == 0) return 0;
    if (s <= 2) return 1;
    if (s <= 6) return 2;
    return 3;
}

/* causal neighbours of (y, x) in the same hour (flat indexes within the hour) */
typedef struct {
    int has;
    size_t A, B, C, D;
} cn_t;

static void causal(size_t y, size_t x, size_t X, cn_t *n)
{
    size_t i = y * X + x;
    if (y == 0 && x == 0) {
        n->has = 0;
        n->A = n->B = n->C = n->D = 0;
        return;
    }
    n->has = 1;
    n->A = x > 0 ? i - 1 : i - X;
    if (y > 0) {
        n->B = i - X;
        n->C = x > 0 ? i - X - 1 : i - X;
        n->D = (y - 1) * X + (x + 1) % X;
    } else {
        n->B = n->C = n->D = n->A;
    }
}

/* ------------------------------------------------------------------ ctx */

/* one ctx stream for shape (T, Y, X) with mask M, values into x */
static int ctx_stream(const uint8_t *buf, size_t len, size_t T, size_t Y, size_t X,
                      const uint8_t *M, double step, double *xout, nd_error *err)
{
    size_t YX = Y * X, t, y, xx, k;
    int64_t *q = NULL, *rcur = NULL, *rprev = NULL, bsum[44 * 3], bcnt[44 * 3];
    float *ea = NULL, *ecur[NK], *eprev[NK];
    nd_models m;
    nd_rc rc;
    int rcode = ND_OK;

    q = (int64_t *)malloc(T * YX * sizeof *q);
    rcur = (int64_t *)calloc(YX, sizeof *rcur);
    rprev = (int64_t *)calloc(YX, sizeof *rprev);
    ea = (float *)calloc(2 * NK * YX, sizeof *ea);
    if (!q || !rcur || !rprev || !ea || nd_models_alloc(&m, 44, 3)) {
        free(q); free(rcur); free(rprev); free(ea);
        return nd_fail(err, ND_ERR_NOMEM, "out of memory (ctx)");
    }
    for (k = 0; k < NK; k++) { ecur[k] = ea + k * YX; eprev[k] = ea + (NK + k) * YX; }
    memset(bsum, 0, sizeof bsum);
    memset(bcnt, 0, sizeof bcnt);
    nd_rc_init(&rc, buf, len);

    for (t = 0; t < T; t++) {
        size_t nk = t > 0 ? 6 : 5;
        int64_t *qt = q + t * YX, *qp = t > 0 ? q + (t - 1) * YX : NULL;
        for (y = 0; y < Y; y++)
            for (xx = 0; xx < X; xx++) {
                size_t i = y * X + xx;
                cn_t n;
                int64_t A, B, C, D, P = 0, dA = 0, dB = 0, dC = 0, dD = 0, pred0, pred, act, qv;
                double p[NK], sw = 0.0, swp = 0.0, pmin = 0.0, pmax = 0.0, tmp;
                int sl, c, bc;

                causal(y, xx, X, &n);
                if (t > 0) P = qp[i];
                if (n.has) {
                    A = qt[n.A]; B = qt[n.B]; C = qt[n.C]; D = qt[n.D];
                    if (t > 0) {
                        dA = wsub(A, qp[n.A]); dB = wsub(B, qp[n.B]);
                        dC = wsub(C, qp[n.C]); dD = wsub(D, qp[n.D]);
                    }
                } else if (t > 0) {
                    A = B = C = D = P;
                } else {
                    A = B = C = D = 0;
                }
                if (t > 0) {
                    p[0] = (double)P;
                    p[1] = (double)wsub(wadd(wadd(P, dA), dB), dC);
                    p[2] = (double)wadd(P, medi(dA, dB, dC));
                    p[3] = (double)P + 0.25 * (double)wadd(wadd(wadd(dA, dB), dB), dD);
                    p[4] = (double)medi(A, B, C);
                    p[5] = t > 1 ? (double)wsub(wadd(P, P), q[(t - 2) * YX + i]) : (double)P;
                } else {
                    p[0] = (double)A;
                    p[1] = (double)B;
                    p[2] = (double)wsub(wadd(A, B), C);
                    p[3] = (double)medi(A, B, C);
                    p[4] = 0.5 * (double)wadd(A, D);
                    p[5] = (double)A; /* listed in the spec; not used (nk = 5) */
                }
                for (k = 0; k < nk; k++) {
                    double e = 0.0, w;
                    if (n.has) {
                        float s4 = ecur[k][n.A] + ecur[k][n.B];
                        s4 = s4 + ecur[k][n.C];
                        s4 = s4 + ecur[k][n.D];
                        e += (double)s4;
                    }
                    if (t > 0) e += (double)eprev[k][i];
                    w = 1.0 / ((e + 0.3) * (e + 0.3));
                    sw += w;
                    swp += w * p[k];
                    if (k == 0) pmin = pmax = p[0];
                    else {
                        if (p[k] < pmin) pmin = p[k];
                        if (p[k] > pmax) pmax = p[k];
                    }
                }
                if (to_i64(floor(swp / sw + 0.5), &pred0)) { rcode = -1; goto bad; }
                act = 0;
                if (n.has)
                    act = wadd(wadd(wadd(wabs(rcur[n.A]), wabs(rcur[n.B])), wabs(rcur[n.C])),
                               wabs(rcur[n.D]));
                if (t > 0) act = wadd(act, wabs(rprev[i]));
                if (act < 0) { rcode = -1; goto bad; }
                sl = !n.has ? 0 : (rcur[n.A] == 0 ? 0 : (rcur[n.A] > 0 ? 1 : 2));
                {
                    int64_t sp;
                    if (to_i64(trunc(pmax - pmin + 0.5), &sp)) { rcode = -1; goto bad; }
                    c = abucket(act) * 4 + sbucket(sp);
                }
                bc = c * 3 + sl;
                pred = pred0;
                if (bcnt[bc] > 0) {
                    int64_t adj;
                    tmp = (double)bsum[bc] / (double)bcnt[bc];
                    if (to_i64(floor(tmp + 0.5), &adj)) { rcode = -1; goto bad; }
                    pred = wadd(pred0, adj);
                }
                if (M[t * YX + i]) {
                    qt[i] = pred;
                    rcur[i] = 0;
                    for (k = 0; k < nk; k++) ecur[k][i] = 0.0f;
                    continue;
                }
                {
                    int64_t r = nd_rc_residual(&rc, &m, (size_t)c, (size_t)sl);
                    qv = wadd(pred, r);
                    qt[i] = qv;
                    rcur[i] = r;
                    for (k = 0; k < nk; k++) ecur[k][i] = (float)fabs((double)qv - p[k]);
                    bsum[bc] = wadd(bsum[bc], wsub(qv, pred0));
                    bcnt[bc] += 1;
                    if (bcnt[bc] >= 128) {
                        bsum[bc] = floordiv2(bsum[bc]);
                        bcnt[bc] = bcnt[bc] / 2;
                    }
                }
            }
        /* swap current and previous hour (not cleared) */
        for (k = 0; k < NK; k++) { float *tf = ecur[k]; ecur[k] = eprev[k]; eprev[k] = tf; }
        { int64_t *ti = rcur; rcur = rprev; rprev = ti; }
    }
    for (k = 0; k < T * YX; k++) xout[k] = (double)q[k] * step;
bad:
    free(q); free(rcur); free(rprev); free(ea);
    nd_models_free(&m);
    if (rcode) return nd_fail(err, ND_ERR_FORMAT, "ctx: corrupt stream (prediction out of range)");
    return ND_OK;
}

int nd_decode_ctx(const nd_payload_in *in, double *x, nd_error *err)
{
    return ctx_stream(in->payload, in->payload_len, in->T, in->Y, in->X, in->M, 2.0 * in->eb, x, err);
}

int nd_decode_ctx2d(const nd_payload_in *in, double *x, nd_error *err)
{
    size_t YX = (size_t)in->Y * in->X, pos = 0, t;
    for (t = 0; t < in->T; t++) {
        uint32_t n;
        int rc;
        if (in->payload_len - pos < 4)
            return nd_fail(err, ND_ERR_FORMAT, "ctx-2d: frame %u header past the payload", (unsigned)t);
        n = nd_le32(in->payload + pos);
        pos += 4;
        if (in->payload_len - pos < n)
            return nd_fail(err, ND_ERR_FORMAT, "ctx-2d: frame %u longer than the payload", (unsigned)t);
        if (n < ND_RC_PRIMING)
            return nd_fail(err, ND_ERR_FORMAT, "ctx-2d: frame %u of %u bytes, shorter than its %d priming bytes",
                           (unsigned)t, (unsigned)n, ND_RC_PRIMING);
        rc = ctx_stream(in->payload + pos, n, 1, in->Y, in->X, in->M + t * YX, 2.0 * in->eb,
                        x + t * YX, err);
        if (rc) return rc;
        pos += n;
    }
    if (pos != in->payload_len)
        return nd_fail(err, ND_ERR_FORMAT, "ctx-2d: %lu trailing payload bytes",
                       (unsigned long)(in->payload_len - pos));
    return ND_OK;
}

/* ------------------------------------------------------------------ ctx3 */

static int bucket3(double ex)
{
    static const double th[11] = {0.05, 0.1, 0.18, 0.3, 0.45, 0.7, 1.0, 1.5, 2.5, 4.5, 9.0};
    int i;
    for (i = 0; i < 11; i++)
        if (ex < th[i]) return i;
    return 11;
}

static int sb3(double s)
{
    if (s < 0.25) return 0;
    if (s < 0.75) return 1;
    if (s < 2.0) return 2;
    return 3;
}

int nd_decode_ctx3(const nd_payload_in *in, double *x, nd_error *err)
{
    size_t T = in->T, Y = in->Y, X = in->X, YX = Y * X, t, y, xx, k;
    double lo = nd_pymax(in->lo, -1e308);
    double hi = nd_pymin(in->hi, 1e308);
    double eb = in->eb, step = 2.0 * in->eb, inv = 1.0 / step, mid;
    double bsum[48 * 3], bcnt[48 * 3];
    float *ea, *ecur[NK], *eprev[NK], *acur, *aprev;
    nd_models m;
    nd_rc rc;

    if (lo > -1e300 && hi < 1e300) mid = 0.5 * (lo + hi);
    else if (lo > -1e300) mid = lo;
    else mid = 0.0;

    ea = (float *)calloc((2 * NK + 2) * YX, sizeof *ea);
    if (!ea || nd_models_alloc(&m, 48, 3)) {
        free(ea);
        return nd_fail(err, ND_ERR_NOMEM, "out of memory (ctx3)");
    }
    for (k = 0; k < NK; k++) { ecur[k] = ea + k * YX; eprev[k] = ea + (NK + k) * YX; }
    acur = ea + 2 * NK * YX;
    aprev = acur + YX;
    for (k = 0; k < 48 * 3; k++) bsum[k] = bcnt[k] = 0.0;
    nd_rc_init(&rc, in->payload, in->payload_len);

    for (t = 0; t < T; t++) {
        size_t nk = t > 0 ? 6 : 5;
        double *xt = x + t * YX, *xp = t > 0 ? x + (t - 1) * YX : NULL;
        for (y = 0; y < Y; y++)
            for (xx = 0; xx < X; xx++) {
                size_t i = y * X + xx;
                cn_t n;
                double A, B, C, D, P = 0.0, dA = 0.0, dB = 0.0, dC = 0.0, dD = 0.0;
                double p[NK], sw = 0.0, swp = 0.0, pmin = 0.0, pmax = 0.0, pf0, pred, ex, nn;
                int c, bc;

                causal(y, xx, X, &n);
                if (t > 0) P = xp[i];
                if (n.has) {
                    A = xt[n.A]; B = xt[n.B]; C = xt[n.C]; D = xt[n.D];
                    if (t > 0) {
                        dA = A - xp[n.A]; dB = B - xp[n.B]; dC = C - xp[n.C]; dD = D - xp[n.D];
                    }
                } else if (t > 0) {
                    A = B = C = D = P;
                } else {
                    A = B = C = D = mid;
                }
                if (t > 0) {
                    p[0] = P;
                    p[1] = P + dA + dB - dC;
                    p[2] = P + medf(dA, dB, dC);
                    p[3] = P + 0.25 * (dA + dB + dB + dD);
                    p[4] = medf(A, B, C);
                    p[5] = t > 1 ? 2.0 * P - x[(t - 2) * YX + i] : P;
                } else {
                    p[0] = A;
                    p[1] = B;
                    p[2] = A + B - C;
                    p[3] = medf(A, B, C);
                    p[4] = 0.5 * (A + D);
                    p[5] = A; /* not used (nk = 5) */
                }
                for (k = 0; k < nk; k++) {
                    double e = 0.0, w;
                    if (n.has) {
                        float s4 = ecur[k][n.A] + ecur[k][n.B];
                        s4 = s4 + ecur[k][n.C];
                        s4 = s4 + ecur[k][n.D];
                        e += (double)s4;
                    }
                    if (t > 0) e += (double)eprev[k][i];
                    w = 1.0 / ((e + 0.05) * (e + 0.05));
                    sw += w;
                    swp += w * p[k];
                    if (k == 0) pmin = pmax = p[0];
                    else {
                        if (p[k] < pmin) pmin = p[k];
                        if (p[k] > pmax) pmax = p[k];
                    }
                }
                pf0 = swp / sw;
                ex = 0.0;
                nn = 0.0;
                if (n.has) {
                    float s4 = acur[n.A] + acur[n.B];
                    s4 = s4 + acur[n.C];
                    s4 = s4 + acur[n.D];
                    ex = (double)s4;
                    nn = 4.0;
                }
                if (t > 0) {
                    ex += 2.0 * (double)aprev[i];
                    nn += 2.0;
                }
                ex = nn > 0 ? ex / nn : 1.0;
                c = bucket3(ex) * 4 + sb3((pmax - pmin) * inv);
                bc = c * 3;
                pred = pf0;
                if (bcnt[bc] > 0) pred = pf0 + bsum[bc] / bcnt[bc];
                if (pred < lo + eb) pred = lo;
                if (pred > hi - eb) pred = hi;
                if (in->M[t * YX + i]) {
                    xt[i] = pred;
                    acur[i] = 0.0f;
                    for (k = 0; k < nk; k++) ecur[k][i] = 0.0f;
                    continue;
                }
                {
                    double v = pred + (double)nd_rc_residual(&rc, &m, (size_t)c, 0) * step;
                    if (v < lo) v = lo;
                    if (v > hi) v = hi;
                    xt[i] = v;
                    acur[i] = (float)(fabs(v - pf0) * inv);
                    for (k = 0; k < nk; k++) ecur[k][i] = (float)(fabs(v - p[k]) * inv);
                    bsum[bc] += v - pf0;
                    bcnt[bc] += 1.0;
                    if (bcnt[bc] >= 64) {
                        bsum[bc] *= 0.5;
                        bcnt[bc] *= 0.5;
                    }
                }
            }
        for (k = 0; k < NK; k++) { float *tf = ecur[k]; ecur[k] = eprev[k]; eprev[k] = tf; }
        { float *tf = acur; acur = aprev; aprev = tf; }
    }
    free(ea);
    nd_models_free(&m);
    return ND_OK;
}
