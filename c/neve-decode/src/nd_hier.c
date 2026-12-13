/* Payload methods hier, hier2 and varbound (FORMAT.md section 9).
 *
 * Every floating-point expression is written in the order of the specification;
 * the file must be compiled without FMA contraction (-ffp-contract=off). */
#include "nd_internal.h"

#include <math.h>
#include <stdlib.h>

#define ANCHOR 16
#define NLI 21 /* 7 levels x 3 passes */

typedef struct {
    double *x;
    const uint8_t *M;
    size_t T, Y, X, YX;
    int per, method;
    double eb, lo, hi, step;
    unsigned n_rules;
    const double *rules;
    const double *ebmap;
    int voxel_map;
    nd_rc rc;
    nd_models m;
    double errc[NLI], errl[NLI];
    double E[NLI][3];
} H;

static int gb(double g)
{
    static const double th[9] = {0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0};
    int i;
    for (i = 0; i < 9; i++)
        if (g < th[i]) return i;
    return 9;
}

static double minbound(const H *h, double ebp, double a, double b)
{
    double m = ebp;
    unsigned k;
    for (k = 0; k < h->n_rules; k++) {
        const double *r = h->rules + 3 * k;
        if (r[0] <= b && r[1] >= a && r[2] < m) m = r[2];
    }
    return m;
}

static double clampv(const H *h, double v)
{
    if (v < h->lo) v = h->lo;
    if (v > h->hi) v = h->hi;
    return v;
}

/* Section 9.1. Returns the stored value; *masked tells whether the point was masked. */
static double code_point(H *h, size_t i, double pred, int c, int *masked)
{
    double v;
    if (h->method != ND_METHOD_VARBOUND) {
        if (pred < h->lo + h->eb) pred = h->lo;
        if (pred > h->hi - h->eb) pred = h->hi;
        if (h->M[i]) {
            h->x[i] = pred;
            *masked = 1;
            return pred;
        }
        *masked = 0;
        v = pred + (double)nd_rc_residual(&h->rc, &h->m, (size_t)c, 0) * h->step;
        v = clampv(h, v);
        h->x[i] = v;
        return v;
    } else {
        double ebp = h->ebmap ? h->ebmap[h->voxel_map ? i : i % h->YX] : h->eb;
        double E = minbound(h, ebp, pred - 2.0 * ebp, pred + 2.0 * ebp);
        double pad, need;
        if (c < 210 && E < ebp) c += 210;
        if (pred < h->lo + E) pred = h->lo;
        if (pred > h->hi - E) pred = h->hi;
        if (h->M[i]) {
            h->x[i] = pred;
            *masked = 1;
            return pred;
        }
        *masked = 0;
        v = pred + (double)nd_rc_residual(&h->rc, &h->m, (size_t)c, 0) * (2.0 * E);
        v = clampv(h, v);
        pad = E * 1e-6 + fabs(v) * 1e-12;
        need = minbound(h, ebp, v - E - pad, v + E + pad);
        if (need < E) {
            v = v + (double)nd_rc_residual(&h->rc, &h->m, 421, 0) * (2.0 * need);
            v = clampv(h, v);
        }
        h->x[i] = v;
        return v;
    }
}

typedef struct {
    int ha, hc, hd;
    size_t ia, ib, ic, id; /* flat indexes of the neighbours (valid when the flag is set) */
} nb_t;

/* neighbours of point i = (t, y, x) along axis (0 = t, 1 = y, 2 = x) at distance hh */
static void neighbours(const H *h, int axis, size_t t, size_t y, size_t x, size_t hh, nb_t *nb)
{
    size_t i = (t * h->Y + y) * h->X + x;
    size_t u, n, stride;
    if (axis == 2 && h->per) {
        size_t row = i - x, X = h->X;
        nb->ha = nb->hc = nb->hd = 1;
        nb->ib = row + (x - hh);                       /* x >= hh always */
        nb->ic = row + (x + hh) % X;
        nb->ia = row + (x + X * 4 - 3 * hh) % X;       /* Python modulo: non-negative */
        nb->id = row + (x + 3 * hh) % X;
        return;
    }
    if (axis == 0) { u = t; n = h->T; stride = h->YX; }
    else if (axis == 1) { u = y; n = h->Y; stride = h->X; }
    else { u = x; n = h->X; stride = 1; }
    nb->ib = i - hh * stride;
    nb->hc = u + hh < n;
    nb->ic = nb->hc ? i + hh * stride : 0;
    nb->ha = u >= 3 * hh;
    nb->ia = nb->ha ? i - 3 * hh * stride : 0;
    nb->hd = u + 3 * hh < n;
    nb->id = nb->hd ? i + 3 * hh * stride : 0;
}

static void interp(int ha, int hc, int hd, double a, double b, double c, double d, double *cub,
                   double *lin)
{
    if (hc) {
        *lin = 0.5 * (b + c);
        if (ha && hd) *cub = (-a + 9.0 * b + 9.0 * c - d) / 16.0;
        else if (ha) *cub = (-a + 6.0 * b + 3.0 * c) / 8.0;
        else if (hd) *cub = (3.0 * b + 6.0 * c - d) / 8.0;
        else *cub = *lin;
    } else if (ha) {
        *cub = 1.5 * b - 0.5 * a;
        *lin = b;
    } else {
        *cub = b;
        *lin = b;
    }
}

static void visit(H *h, int p, int li, size_t t, size_t y, size_t x, size_t hh)
{
    const double *X = h->x;
    size_t i = (t * h->Y + y) * h->X + x;
    nb_t nb;
    double a, b, c, d, cub, lin, g, pred, v;
    int ctx, masked;

    neighbours(h, p, t, y, x, hh, &nb);
    b = X[nb.ib];
    c = nb.hc ? X[nb.ic] : 0.0;
    a = nb.ha ? X[nb.ia] : 0.0;
    d = nb.hd ? X[nb.id] : 0.0;
    interp(nb.ha, nb.hc, nb.hd, a, b, c, d, &cub, &lin);
    if (nb.hc) g = (fabs(b - c) * 0.5 + fabs(cub - lin) * 2.0) / h->step;
    else g = fabs(cub - lin) / h->step + 1.0;

    if (h->method == ND_METHOD_HIER) {
        pred = h->errc[li] <= h->errl[li] ? cub : lin;
        ctx = li * 10 + gb(g);
        v = code_point(h, i, pred, ctx, &masked);
        if (!masked) {
            h->errc[li] += fabs(v - cub);
            h->errl[li] += fabs(v - lin);
        }
    } else {
        double *E = h->E[li];
        int cont = p > 0 && t >= hh;
        double tc = 0.0, w0, w1, ws;
        if (cont) {
            size_t sh = hh * h->YX; /* same neighbours at hour t - hh */
            double a2 = nb.ha ? X[nb.ia - sh] : 0.0;
            double b2 = X[nb.ib - sh];
            double c2 = nb.hc ? X[nb.ic - sh] : 0.0;
            double d2 = nb.hd ? X[nb.id - sh] : 0.0;
            double cub2, lin2;
            interp(nb.ha, nb.hc, nb.hd, a2, b2, c2, d2, &cub2, &lin2);
            tc = X[i - sh] + (cub - cub2);
        }
        w0 = 1.0 / (E[0] * E[0]);
        w1 = 1.0 / (E[1] * E[1]);
        pred = w0 * cub + w1 * lin;
        ws = w0 + w1;
        if (cont) {
            double w2 = 1.0 / (E[2] * E[2]);
            pred += w2 * tc;
            ws += w2;
        }
        pred /= ws;
        if (cont) g = 0.5 * g + fabs(tc - cub) / h->step;
        ctx = li * 10 + gb(g);
        v = code_point(h, i, pred, ctx, &masked);
        if (!masked) {
            E[0] = 0.98 * E[0] + 0.02 * fabs(v - cub) + 1e-12;
            E[1] = 0.98 * E[1] + 0.02 * fabs(v - lin) + 1e-12;
            if (cont) E[2] = 0.98 * E[2] + 0.02 * fabs(v - tc) + 1e-12;
        }
    }
}

int nd_decode_hier(const nd_payload_in *in, int method, double *x, nd_error *err)
{
    H h;
    size_t t, y, xx, s, hh, n;
    int lvl, li, k, masked, anchor_ctx;

    memset(&h, 0, sizeof h);
    h.x = x;
    h.M = in->M;
    h.T = in->T; h.Y = in->Y; h.X = in->X;
    h.YX = h.Y * h.X;
    h.method = method;
    h.eb = in->eb;
    h.lo = nd_pymax(in->lo, -1e308);
    h.hi = nd_pymin(in->hi, 1e308);
    h.step = 2.0 * in->eb;
    h.per = (h.X == 1440);
    h.n_rules = method == ND_METHOD_VARBOUND ? in->n_rules : 0;
    h.rules = in->rules;
    h.voxel_map = in->voxel_map;
    h.ebmap = method == ND_METHOD_VARBOUND ? in->ebmap : NULL;
    for (k = 0; k < NLI; k++) {
        h.errc[k] = h.errl[k] = 0.0;
        h.E[k][0] = h.E[k][1] = h.E[k][2] = 1e-3;
    }
    if (nd_models_alloc(&h.m, method == ND_METHOD_VARBOUND ? 422 : 211, 1))
        return nd_fail(err, ND_ERR_NOMEM, "out of memory (models)");
    nd_rc_init(&h.rc, in->payload, in->payload_len);
    n = h.T * h.YX;
    for (t = 0; t < n; t++) x[t] = 0.0;

    /* anchors */
    anchor_ctx = method == ND_METHOD_VARBOUND ? 420 : 210;
    for (t = 0; t < h.T; t += ANCHOR)
        for (y = 0; y < h.Y; y += ANCHOR)
            for (xx = 0; xx < h.X; xx += ANCHOR) {
                size_t i = (t * h.Y + y) * h.X + xx;
                double pred;
                if (xx >= ANCHOR) pred = x[i - ANCHOR];
                else if (y >= ANCHOR) pred = x[i - ANCHOR * h.X];
                else if (t >= ANCHOR) pred = x[i - ANCHOR * h.YX];
                else if (h.lo > -1e300) pred = h.lo;
                else pred = 0.0;
                code_point(&h, i, pred, anchor_ctx, &masked);
            }

    /* levels */
    for (s = ANCHOR, lvl = 0; s >= 2; s /= 2, lvl++) {
        int p;
        hh = s / 2;
        for (p = 0; p < 3; p++) {
            li = (lvl < 6 ? lvl : 6) * 3 + p;
            if (p == 0) {
                for (t = hh; t < h.T; t += s)
                    for (y = 0; y < h.Y; y += s)
                        for (xx = 0; xx < h.X; xx += s) visit(&h, 0, li, t, y, xx, hh);
            } else if (p == 1) {
                for (t = 0; t < h.T; t += hh)
                    for (y = hh; y < h.Y; y += s)
                        for (xx = 0; xx < h.X; xx += s) visit(&h, 1, li, t, y, xx, hh);
            } else {
                for (t = 0; t < h.T; t += hh)
                    for (y = 0; y < h.Y; y += hh)
                        for (xx = hh; xx < h.X; xx += s) visit(&h, 2, li, t, y, xx, hh);
            }
        }
    }
    nd_models_free(&h.m);
    return ND_OK;
}
