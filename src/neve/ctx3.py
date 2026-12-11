"""ctx3: predict-then-quantise version of ctx.

Differences from ctx (which quantises x onto a fixed lattice first):
  * the residual quantised is x - prediction, so recon = pred + 2e * r and a
    prediction within e of the truth always costs one "zero" symbol;
  * predictors and weights run on reconstructed floats, keeping sub-step detail;
  * contexts use the expected error of the blend measured in steps of 2e;
  * physical limits: a prediction below lo + e snaps to lo (rain stays exactly 0
    where it was 0), and reconstructions are clamped into [lo, hi]. Clamping can
    only move a value towards the truth, so the bound still holds.
"""
import numpy as np
from numba import njit

from .ctx import _bit, _shift_low, _med, MASK32, ONE

NA, NS = 12, 4
NC = NA * NS
NSG = 3
Z0 = 0
S0 = Z0 + NC
E0 = S0 + NC * NSG
M0 = E0 + NC * 64
NPROB = M0 + 64 * 64
K = 6


@njit(cache=True, inline="always")
def _residual(enc, st, buf, pf, ps, c, sctx, r):
    z = _bit(enc, st, buf, pf, ps, Z0 + c, 1 if (enc and r == 0) else 0)
    if z == 1:
        return 0
    neg = _bit(enc, st, buf, pf, ps, S0 + c * NSG + sctx, 1 if (enc and r < 0) else 0)
    k = 0
    if enc:
        m = -r if r < 0 else r
        t = m
        while t > 1:
            t >>= 1
            k += 1
        for i in range(k):
            _bit(enc, st, buf, pf, ps, E0 + c * 64 + i, 1)
        if k < 63:
            _bit(enc, st, buf, pf, ps, E0 + c * 64 + k, 0)
        for j in range(k - 1, -1, -1):
            _bit(enc, st, buf, pf, ps, M0 + k * 64 + (k - 1 - j), (m >> j) & 1)
    else:
        while k < 63 and _bit(enc, st, buf, pf, ps, E0 + c * 64 + k, 0) == 1:
            k += 1
        m = 1
        for j in range(k - 1, -1, -1):
            m = (m << 1) | _bit(enc, st, buf, pf, ps, M0 + k * 64 + (k - 1 - j), 0)
    return -m if neg else m


@njit(cache=True, inline="always")
def _bucket(a):
    # a: expected |error| in quantisation steps (float)
    if a < 0.05:
        return 0
    if a < 0.1:
        return 1
    if a < 0.18:
        return 2
    if a < 0.3:
        return 3
    if a < 0.45:
        return 4
    if a < 0.7:
        return 5
    if a < 1.0:
        return 6
    if a < 1.5:
        return 7
    if a < 2.5:
        return 8
    if a < 4.5:
        return 9
    if a < 9.0:
        return 10
    return 11


@njit(cache=True, inline="always")
def _sb(s):
    if s < 0.25:
        return 0
    if s < 0.75:
        return 1
    if s < 2.0:
        return 2
    return 3


@njit(cache=True)
def _run(x, mask, enc, buf, eb, lo, hi):
    """x: float64 (T, Y, X). Encoder reads x and overwrites it with the
    reconstruction; decoder fills x with the reconstruction."""
    T, Y, X = x.shape
    step = 2.0 * eb
    inv = 1.0 / step
    pf = np.full(NPROB, ONE // 2, np.int64)
    ps = np.full(NPROB, ONE // 2, np.int64)
    st = np.zeros(5, np.int64)
    st[1] = MASK32
    if enc:
        st[3] = 1
    else:
        for _ in range(5):
            st[0] = ((st[0] << 8) | buf[st[2]]) & MASK32
            st[2] += 1
    ecur = np.zeros((K, Y, X), np.float32)
    eprev = np.zeros((K, Y, X), np.float32)
    acur = np.zeros((Y, X), np.float32)     # |actual - blend| in steps
    aprev = np.zeros((Y, X), np.float32)
    bsum = np.zeros(NC * 3, np.float64)
    bcnt = np.zeros(NC * 3, np.float64)
    p = np.zeros(K, np.float64)
    for t in range(T):
        for y in range(Y):
            for xx in range(X):
                if y == 0 and xx == 0:
                    ay = -1
                    ax = by = bx = cy = cx = dy = dx = 0
                else:
                    if xx > 0:
                        ay, ax = y, xx - 1
                    else:
                        ay, ax = y - 1, xx
                    if y > 0:
                        by, bx = y - 1, xx
                        cy, cx = (y - 1, xx - 1) if xx > 0 else (y - 1, xx)
                        dy, dx = y - 1, (xx + 1) % X
                    else:
                        by, bx = ay, ax
                        cy, cx = ay, ax
                        dy, dx = ay, ax
                if t > 0:
                    P = x[t - 1, y, xx]
                    if ay < 0:
                        A = B = C = D = P
                        dA = dB = dC = dD = 0.0
                    else:
                        A = x[t, ay, ax]; B = x[t, by, bx]
                        C = x[t, cy, cx]; D = x[t, dy, dx]
                        dA = A - x[t - 1, ay, ax]; dB = B - x[t - 1, by, bx]
                        dC = C - x[t - 1, cy, cx]; dD = D - x[t - 1, dy, dx]
                    p[0] = P
                    p[1] = P + dA + dB - dC
                    p[2] = P + _med(dA, dB, dC)
                    p[3] = P + 0.25 * (dA + dB + dB + dD)
                    p[4] = _med(A, B, C)
                    p[5] = 2 * P - x[t - 2, y, xx] if t > 1 else P
                    nk = K
                else:
                    if ay < 0:
                        A = B = C = D = 0.5 * (lo + hi) if (lo > -1e300 and hi < 1e300) else (lo if lo > -1e300 else 0.0)
                    else:
                        A = x[t, ay, ax]; B = x[t, by, bx]
                        C = x[t, cy, cx]; D = x[t, dy, dx]
                    p[0] = A
                    p[1] = B
                    p[2] = A + B - C
                    p[3] = _med(A, B, C)
                    p[4] = 0.5 * (A + D)
                    p[5] = A
                    nk = 5
                sw = 0.0
                swp = 0.0
                swe = 0.0
                pmin = p[0]
                pmax = p[0]
                for k in range(nk):
                    e = 0.0
                    if ay >= 0:
                        e += ecur[k, ay, ax] + ecur[k, by, bx] + ecur[k, cy, cx] + ecur[k, dy, dx]
                    if t > 0:
                        e += eprev[k, y, xx]
                    w = 1.0 / ((e + 0.05) * (e + 0.05))
                    sw += w
                    swp += w * p[k]
                    swe += w * e
                    if p[k] < pmin:
                        pmin = p[k]
                    if p[k] > pmax:
                        pmax = p[k]
                pf0 = swp / sw
                # expected error of the blend, from actual blend misses nearby
                ex = 0.0
                nn = 0.0
                if ay >= 0:
                    ex += acur[ay, ax] + acur[by, bx] + acur[cy, cx] + acur[dy, dx]
                    nn += 4.0
                if t > 0:
                    ex += 2.0 * aprev[y, xx]
                    nn += 2.0
                ex = ex / nn if nn > 0 else 1.0
                c = _bucket(ex) * NS + _sb((pmax - pmin) * inv)
                bc = c * 3
                pred = pf0
                if bcnt[bc] > 0:
                    pred += bsum[bc] / bcnt[bc]
                if pred < lo + eb:
                    pred = lo
                if pred > hi - eb:
                    pred = hi
                if mask[t, y, xx]:
                    x[t, y, xx] = pred
                    acur[y, xx] = 0.0
                    for k in range(nk):
                        ecur[k, y, xx] = 0.0
                    continue
                if enc:
                    r = int(np.floor((x[t, y, xx] - pred) * inv + 0.5))
                    _residual(enc, st, buf, pf, ps, c, 0, r)
                else:
                    r = _residual(enc, st, buf, pf, ps, c, 0, 0)
                v = pred + r * step
                if v < lo:
                    v = lo
                if v > hi:
                    v = hi
                x[t, y, xx] = v
                acur[y, xx] = abs(v - pf0) * inv
                for k in range(nk):
                    ecur[k, y, xx] = abs(v - p[k]) * inv
                bsum[bc] += v - pf0
                bcnt[bc] += 1.0
                if bcnt[bc] >= 64:
                    bsum[bc] *= 0.5
                    bcnt[bc] *= 0.5
        acur, aprev = aprev, acur
        ecur, eprev = eprev, ecur
    if enc:
        for _ in range(5):
            _shift_low(st, buf)
        return st[4]
    return st[2]


def encode(x, eb, lo=-np.inf, hi=np.inf):
    """x float array (T, Y, X), NaN = missing. Returns (bytes, reconstruction)."""
    m = np.isnan(x).astype(np.uint8)
    w = np.where(m, 0.0, x).astype(np.float64)
    buf = np.zeros(x.size * 9 + 1024, np.uint8)
    n = _run(w, m, True, buf, float(eb), float(max(lo, -1e308)), float(min(hi, 1e308)))
    return buf[:n].tobytes(), w


def decode(data, shape, mask, eb, lo=-np.inf, hi=np.inf):
    w = np.zeros(shape, np.float64)
    _run(w, np.ascontiguousarray(mask, np.uint8), False, np.frombuffer(data, np.uint8).copy(),
         float(eb), float(max(lo, -1e308)), float(min(hi, 1e308)))
    return w
