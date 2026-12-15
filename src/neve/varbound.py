"""varbound: hier2 with a value-dependent error bound.

rules = [(lo_k, hi_k, eb_k), ...]: values inside [lo_k, hi_k] must be within
eb_k; everything else within the default eb. Guarantee, per point:
  1. step from the prediction: the tightest bound of any rule within +-2*eb of it;
  2. after decoding, the true value is known to lie in [v - E, v + E]; if a rule
     with a tighter bound touches that interval, one refinement symbol follows.
So every point whose TRUE value is in a rule's range meets that rule's bound,
even when the prediction was far off, and the decoder always knows when to read
the refinement.

hier2: hier plus a continuity candidate (see below).

hier: hierarchical interpolation over (hour, lat, lon) + context-modelled coding.

Order: an anchor grid every S points in all three dimensions, then each level
halves the stride, filling hours first, then latitudes, then longitudes. Each
new point is predicted by interpolating between already-decoded points on BOTH
sides (cubic where four are available, else linear, else extrapolation), so
the prediction averages out quantisation noise instead of compounding it.
Longitude wraps only when a blob spans the whole globe; production tiles do not wrap.

Residuals are quantised SZ-style (x - pred, step 2e) and range-coded with
contexts: (level, pass) x local roughness (gap between the two neighbours and
between cubic and linear guesses, in steps). Per (level, pass) the coder keeps
running errors of cubic and linear and uses the better one. Physical limits are
handled as in ctx3.
"""
import numpy as np
from numba import njit

from .ctx import _bit, _shift_low, MASK32, ONE

NL = 7                  # levels (stride 64 .. 1)
NP = 3                  # passes: hour, lat, lon
NG = 10                 # roughness buckets
NCB = NL * NP * NG
NC = NCB * 2 + 2        # coarse/fine copies + anchor + refinement
Z0 = 0
S0 = Z0 + NC
E0 = S0 + NC
M0 = E0 + NC * 64
NPROB = M0 + 64 * 64


@njit(cache=True, inline="always")
def _res(enc, st, buf, pf, ps, c, r):
    z = _bit(enc, st, buf, pf, ps, Z0 + c, 1 if (enc and r == 0) else 0)
    if z == 1:
        return 0
    neg = _bit(enc, st, buf, pf, ps, S0 + c, 1 if (enc and r < 0) else 0)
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
def _gb(g):
    if g < 0.1:
        return 0
    if g < 0.25:
        return 1
    if g < 0.5:
        return 2
    if g < 1.0:
        return 3
    if g < 2.0:
        return 4
    if g < 4.0:
        return 5
    if g < 8.0:
        return 6
    if g < 16.0:
        return 7
    if g < 40.0:
        return 8
    return 9


@njit(cache=True, inline="always")
def _minbound(a, b, eb, rlo, rhi, reb):
    m = eb
    for k in range(rlo.shape[0]):
        if rlo[k] <= b and rhi[k] >= a and reb[k] < m:
            m = reb[k]
    return m


@njit(cache=True, inline="always")
def _code_point(x, mask, enc, st, buf, pf, ps, t, y, xx, pred, c, eb, lo, hi, rlo, rhi, reb, cnt):
    E = _minbound(pred - 2.0 * eb, pred + 2.0 * eb, eb, rlo, rhi, reb)
    if c < NCB and E < eb:
        c += NCB
    if pred < lo + E:
        pred = lo
    if pred > hi - E:
        pred = hi
    if mask[t, y, xx]:
        x[t, y, xx] = pred
        return pred
    step = 2.0 * E
    if enc:
        r = int(np.floor((x[t, y, xx] - pred) / step + 0.5))
        _res(enc, st, buf, pf, ps, c, r)
    else:
        r = _res(enc, st, buf, pf, ps, c, 0)
    v = pred + r * step
    if v < lo:
        v = lo
    if v > hi:
        v = hi
    # pad by a hair so a true value exactly on a rule edge is never missed to
    # floating-point rounding (review finding); costs a refinement now and then
    pad = E * 1e-6 + abs(v) * 1e-12
    need = _minbound(v - E - pad, v + E + pad, eb, rlo, rhi, reb)
    if need < E:
        cnt[0] += 1
        s2 = 2.0 * need
        if enc:
            r2 = int(np.floor((x[t, y, xx] - v) / s2 + 0.5))
            _res(enc, st, buf, pf, ps, NC - 1, r2)
        else:
            r2 = _res(enc, st, buf, pf, ps, NC - 1, 0)
        v = v + r2 * s2
        if v < lo:
            v = lo
        if v > hi:
            v = hi
    x[t, y, xx] = v
    return v


@njit(cache=True, inline="always")
def _interp(a, b, c, d, has_a, has_c, has_d):
    """Neighbours at -3h (a), -h (b), +h (c), +3h (d). Returns (cubic-ish, linear-ish)."""
    if has_c:
        lin = 0.5 * (b + c)
        if has_a and has_d:
            cub = (-a + 9.0 * b + 9.0 * c - d) / 16.0
        elif has_a:
            cub = (-a + 6.0 * b + 3.0 * c) / 8.0
        elif has_d:
            cub = (3.0 * b + 6.0 * c - d) / 8.0
        else:
            cub = lin
        return cub, lin
    if has_a:
        return 1.5 * b - 0.5 * a, b
    return b, b


@njit(cache=True)
def _run(x, mask, enc, buf, eb, lo, hi, per, S, rlo, rhi, reb, cnt, ebmap):
    T, Y, X = x.shape
    step = 2.0 * eb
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
    # decayed running |err| per (level, pass) for: cubic, linear, continuity
    E = np.full((NL * NP, 3), 1e-3, np.float64)
    # anchors: raster order on the coarse grid, Lorenzo on anchors
    anc = NC - 2
    for t in range(0, T, S):
        for y in range(0, Y, S):
            for xx in range(0, X, S):
                if xx >= S:
                    pr = x[t, y, xx - S]
                elif y >= S:
                    pr = x[t, y - S, xx]
                elif t >= S:
                    pr = x[t - S, y, xx]
                else:
                    pr = lo if lo > -1e300 else 0.0
                _code_point(x, mask, enc, st, buf, pf, ps, t, y, xx, pr, anc, ebmap[t, y, xx], lo, hi, rlo, rhi, reb, cnt)
    s = S
    lvl = 0
    while s >= 2:
        h = s // 2
        for ps_ in range(3):
            li = min(lvl, NL - 1) * NP + ps_
            if ps_ == 0:
                t0, ts, y0, ys, x0, xs = h, s, 0, s, 0, s
            elif ps_ == 1:
                t0, ts, y0, ys, x0, xs = 0, h, h, s, 0, s
            else:
                t0, ts, y0, ys, x0, xs = 0, h, 0, h, h, s
            for t in range(t0, T, ts):
                for y in range(y0, Y, ys):
                    for xx in range(x0, X, xs):
                        if ps_ == 0:
                            b = x[t - h, y, xx]
                            has_c = t + h < T
                            c = x[t + h, y, xx] if has_c else 0.0
                            has_a = t - 3 * h >= 0
                            a = x[t - 3 * h, y, xx] if has_a else 0.0
                            has_d = t + 3 * h < T
                            d = x[t + 3 * h, y, xx] if has_d else 0.0
                        elif ps_ == 1:
                            b = x[t, y - h, xx]
                            has_c = y + h < Y
                            c = x[t, y + h, xx] if has_c else 0.0
                            has_a = y - 3 * h >= 0
                            a = x[t, y - 3 * h, xx] if has_a else 0.0
                            has_d = y + 3 * h < Y
                            d = x[t, y + 3 * h, xx] if has_d else 0.0
                        else:
                            b = x[t, y, xx - h]
                            if per:
                                has_c = True
                                c = x[t, y, (xx + h) % X]
                                has_a = True
                                a = x[t, y, (xx - 3 * h) % X]
                                has_d = True
                                d = x[t, y, (xx + 3 * h) % X]
                            else:  # a tile: no wrap, only points already decoded
                                has_c = xx + h < X
                                c = x[t, y, xx + h] if has_c else 0.0
                                has_a = xx - 3 * h >= 0
                                a = x[t, y, xx - 3 * h] if has_a else 0.0
                                has_d = xx + 3 * h < X
                                d = x[t, y, xx + 3 * h] if has_d else 0.0
                        cub, lin = _interp(a, b, c, d, has_a, has_c, has_d)
                        # continuity: this point an earlier hour, moved by how the
                        # same interpolation changed over that time
                        ntc = 2
                        tc = 0.0
                        if ps_ > 0 and t >= h:
                            tp_ = t - h
                            if ps_ == 1:
                                b2 = x[tp_, y - h, xx]
                                c2 = x[tp_, y + h, xx] if has_c else 0.0
                                a2 = x[tp_, y - 3 * h, xx] if has_a else 0.0
                                d2 = x[tp_, y + 3 * h, xx] if has_d else 0.0
                            else:
                                b2 = x[tp_, y, xx - h]
                                if per:
                                    c2 = x[tp_, y, (xx + h) % X]
                                    a2 = x[tp_, y, (xx - 3 * h) % X]
                                    d2 = x[tp_, y, (xx + 3 * h) % X]
                                else:
                                    c2 = x[tp_, y, xx + h] if has_c else 0.0
                                    a2 = x[tp_, y, xx - 3 * h] if has_a else 0.0
                                    d2 = x[tp_, y, xx + 3 * h] if has_d else 0.0
                            cub2, lin2 = _interp(a2, b2, c2, d2, has_a, has_c, has_d)
                            tc = x[tp_, y, xx] + (cub - cub2)
                            ntc = 3
                        w0 = 1.0 / (E[li, 0] * E[li, 0])
                        w1 = 1.0 / (E[li, 1] * E[li, 1])
                        pred = w0 * cub + w1 * lin
                        ws = w0 + w1
                        if ntc == 3:
                            w2 = 1.0 / (E[li, 2] * E[li, 2])
                            pred += w2 * tc
                            ws += w2
                        pred /= ws
                        g = (abs(b - c) * 0.5 + abs(cub - lin) * 2.0) / step if has_c else abs(cub - lin) / step + 1.0
                        if ntc == 3:
                            g = 0.5 * g + abs(tc - cub) / step
                        cc = li * NG + _gb(g)
                        v = _code_point(x, mask, enc, st, buf, pf, ps, t, y, xx, pred, cc, ebmap[t, y, xx], lo, hi, rlo, rhi, reb, cnt)
                        if not mask[t, y, xx]:
                            E[li, 0] = 0.98 * E[li, 0] + 0.02 * abs(v - cub) + 1e-12
                            E[li, 1] = 0.98 * E[li, 1] + 0.02 * abs(v - lin) + 1e-12
                            if ntc == 3:
                                E[li, 2] = 0.98 * E[li, 2] + 0.02 * abs(v - tc) + 1e-12
        s = h
        lvl += 1
    if enc:
        for _ in range(5):
            _shift_low(st, buf)
        return st[4]
    return st[2]


def _periodic(shape):
    """Longitude wraps only when the chunk spans the whole globe (1440 x 0.25 deg)."""
    return shape[2] == 1440 and shape[2] % _stride(shape) == 0


def _stride(shape):
    return 16


def _rules(rules):
    r = np.array(rules if rules else np.zeros((0, 3)), np.float64).reshape(-1, 3)
    return (np.ascontiguousarray(r[:, 0]), np.ascontiguousarray(r[:, 1]),
            np.ascontiguousarray(r[:, 2]))


def _ebmap(shape, eb, ebmap):
    bounds = float(eb) if ebmap is None else np.minimum(np.asarray(ebmap, np.float64), eb)
    return np.ascontiguousarray(np.broadcast_to(bounds, shape), np.float64)


def encode(x, eb, lo=-np.inf, hi=np.inf, rules=(), ebmap=None):
    """Returns (bytes, reconstruction, number of refined points).
    ebmap: optional (Y, X) or (T, Y, X) bound map (e.g. fine inside a region);
    the decoder must be given the same map (rebuild it from the region)."""
    m = np.isnan(x).astype(np.uint8)
    w = np.where(m, 0.0, x).astype(np.float64)
    buf = np.zeros(x.size * 9 + 1024, np.uint8)
    cnt = np.zeros(1, np.int64)
    n = _run(w, m, True, buf, float(eb), float(max(lo, -1e308)), float(min(hi, 1e308)),
             _periodic(x.shape), _stride(x.shape), *_rules(rules), cnt, _ebmap(x.shape, eb, ebmap))
    return buf[:n].tobytes(), w, int(cnt[0])


@njit(cache=True)
def _run_levels(x, mask, enc, buf, eb, lo, hi, per, rlo, rhi, reb, cnt, ebmap,
                pf, ps, E, s_start, s_stop, lvl_start, do_anchors, S):
    """Progressive varbound traversal from s=s_start down to s>s_stop, preserving state."""
    T, Y, X = x.shape
    step = 2.0 * eb
    st = np.zeros(5, np.int64)
    st[1] = MASK32
    if enc:
        st[3] = 1
    else:
        for _ in range(5):
            st[0] = ((st[0] << 8) | buf[st[2]]) & MASK32
            st[2] += 1
    if do_anchors:
        anc = NC - 2
        for t in range(0, T, S):
            for y in range(0, Y, S):
                for xx in range(0, X, S):
                    if xx >= S:
                        pr = x[t, y, xx - S]
                    elif y >= S:
                        pr = x[t, y - S, xx]
                    elif t >= S:
                        pr = x[t - S, y, xx]
                    else:
                        pr = lo if lo > -1e300 else 0.0
                    _code_point(x, mask, enc, st, buf, pf, ps, t, y, xx, pr, anc, ebmap[t, y, xx], lo, hi, rlo, rhi, reb, cnt)
    s = s_start
    lvl = lvl_start
    while s > s_stop:
        h = s // 2
        for ps_ in range(3):
            li = min(lvl, NL - 1) * NP + ps_
            if ps_ == 0:
                t0, ts, y0, ys, x0, xs = h, s, 0, s, 0, s
            elif ps_ == 1:
                t0, ts, y0, ys, x0, xs = 0, h, h, s, 0, s
            else:
                t0, ts, y0, ys, x0, xs = 0, h, 0, h, h, s
            for t in range(t0, T, ts):
                for y in range(y0, Y, ys):
                    for xx in range(x0, X, xs):
                        if ps_ == 0:
                            b = x[t - h, y, xx]
                            has_c = t + h < T
                            c = x[t + h, y, xx] if has_c else 0.0
                            has_a = t - 3 * h >= 0
                            a = x[t - 3 * h, y, xx] if has_a else 0.0
                            has_d = t + 3 * h < T
                            d = x[t + 3 * h, y, xx] if has_d else 0.0
                        elif ps_ == 1:
                            b = x[t, y - h, xx]
                            has_c = y + h < Y
                            c = x[t, y + h, xx] if has_c else 0.0
                            has_a = y - 3 * h >= 0
                            a = x[t, y - 3 * h, xx] if has_a else 0.0
                            has_d = y + 3 * h < Y
                            d = x[t, y + 3 * h, xx] if has_d else 0.0
                        else:
                            b = x[t, y, xx - h]
                            if per:
                                has_c = True
                                c = x[t, y, (xx + h) % X]
                                has_a = True
                                a = x[t, y, (xx - 3 * h) % X]
                                has_d = True
                                d = x[t, y, (xx + 3 * h) % X]
                            else:
                                has_c = xx + h < X
                                c = x[t, y, xx + h] if has_c else 0.0
                                has_a = xx - 3 * h >= 0
                                a = x[t, y, xx - 3 * h] if has_a else 0.0
                                has_d = xx + 3 * h < X
                                d = x[t, y, xx + 3 * h] if has_d else 0.0
                        cub, lin = _interp(a, b, c, d, has_a, has_c, has_d)
                        ntc = 2
                        tc = 0.0
                        if ps_ > 0 and t >= h:
                            tp_ = t - h
                            if ps_ == 1:
                                b2 = x[tp_, y - h, xx]
                                c2 = x[tp_, y + h, xx] if has_c else 0.0
                                a2 = x[tp_, y - 3 * h, xx] if has_a else 0.0
                                d2 = x[tp_, y + 3 * h, xx] if has_d else 0.0
                            else:
                                b2 = x[tp_, y, xx - h]
                                if per:
                                    c2 = x[tp_, y, (xx + h) % X]
                                    a2 = x[tp_, y, (xx - 3 * h) % X]
                                    d2 = x[tp_, y, (xx + 3 * h) % X]
                                else:
                                    c2 = x[tp_, y, xx + h] if has_c else 0.0
                                    a2 = x[tp_, y, xx - 3 * h] if has_a else 0.0
                                    d2 = x[tp_, y, xx + 3 * h] if has_d else 0.0
                            cub2, lin2 = _interp(a2, b2, c2, d2, has_a, has_c, has_d)
                            tc = x[tp_, y, xx] + (cub - cub2)
                            ntc = 3
                        w0 = 1.0 / (E[li, 0] * E[li, 0])
                        w1 = 1.0 / (E[li, 1] * E[li, 1])
                        pred = w0 * cub + w1 * lin
                        ws = w0 + w1
                        if ntc == 3:
                            w2 = 1.0 / (E[li, 2] * E[li, 2])
                            pred += w2 * tc
                            ws += w2
                        pred /= ws
                        g = (abs(b - c) * 0.5 + abs(cub - lin) * 2.0) / step if has_c else abs(cub - lin) / step + 1.0
                        if ntc == 3:
                            g = 0.5 * g + abs(tc - cub) / step
                        cc = li * NG + _gb(g)
                        v = _code_point(x, mask, enc, st, buf, pf, ps, t, y, xx, pred, cc, ebmap[t, y, xx], lo, hi, rlo, rhi, reb, cnt)
                        if not mask[t, y, xx]:
                            E[li, 0] = 0.98 * E[li, 0] + 0.02 * abs(v - cub) + 1e-12
                            E[li, 1] = 0.98 * E[li, 1] + 0.02 * abs(v - lin) + 1e-12
                            if ntc == 3:
                                E[li, 2] = 0.98 * E[li, 2] + 0.02 * abs(v - tc) + 1e-12
        s = h
        lvl += 1
    if enc:
        for _ in range(5):
            _shift_low(st, buf)
        return st[4]
    return st[2]


def _lvl_for_stride(S, coarse_stride):
    if coarse_stride not in (2, 4, 8):
        raise ValueError(f"coarse_stride must be 2, 4 or 8, got {coarse_stride}")
    lvl, s = 0, S
    while s > coarse_stride:
        s //= 2
        lvl += 1
    return lvl


def encode_progressive(x, eb, lo=-np.inf, hi=np.inf, rules=(), ebmap=None, coarse_stride=4):
    """Progressive varbound encode: returns (base_bytes, detail_bytes, full_reconstruction)."""
    S = _stride(x.shape)
    lvl_split = _lvl_for_stride(S, coarse_stride)
    m = np.isnan(x).astype(np.uint8)
    w = np.where(m, 0.0, x).astype(np.float64)
    pf = np.full(NPROB, ONE // 2, np.int64)
    ps = np.full(NPROB, ONE // 2, np.int64)
    E = np.full((NL * NP, 3), 1e-3, np.float64)
    cnt = np.zeros(1, np.int64)
    rlo, rhi, reb = _rules(rules)
    em = _ebmap(x.shape, eb, ebmap)
    lo_c, hi_c = float(max(lo, -1e308)), float(min(hi, 1e308))
    per = _periodic(x.shape)

    buf_b = np.zeros(x.size * 9 + 1024, np.uint8)
    nb = _run_levels(w, m, True, buf_b, float(eb), lo_c, hi_c, per, rlo, rhi, reb, cnt, em,
                     pf, ps, E, S, coarse_stride, 0, True, S)
    buf_d = np.zeros(x.size * 9 + 1024, np.uint8)
    nd = _run_levels(w, m, True, buf_d, float(eb), lo_c, hi_c, per, rlo, rhi, reb, cnt, em,
                     pf, ps, E, coarse_stride, 1, lvl_split, False, S)
    return buf_b[:nb].tobytes(), buf_d[:nd].tobytes(), w


def decode_progressive_base(base_data, shape, mask, eb, lo=-np.inf, hi=np.inf, rules=(), ebmap=None, coarse_stride=4):
    """Decode progressive varbound base layer; returns warm state for preview or detail resume."""
    S = _stride(shape)
    _lvl_for_stride(S, coarse_stride)
    w = np.zeros(shape, np.float64)
    pf = np.full(NPROB, ONE // 2, np.int64)
    ps = np.full(NPROB, ONE // 2, np.int64)
    E = np.full((NL * NP, 3), 1e-3, np.float64)
    cnt = np.zeros(1, np.int64)
    rlo, rhi, reb = _rules(rules)
    em = _ebmap(shape, eb, ebmap)
    mu = np.ascontiguousarray(mask, np.uint8)
    _run_levels(w, mu, False, np.frombuffer(base_data, np.uint8).copy(), float(eb),
                float(max(lo, -1e308)), float(min(hi, 1e308)), _periodic(shape),
                rlo, rhi, reb, cnt, em, pf, ps, E, S, coarse_stride, 0, True, S)
    return w, pf, ps, E, rlo, rhi, reb, em


def decode_progressive_detail(detail_data, state, mask, eb, lo=-np.inf, hi=np.inf, coarse_stride=4):
    """Resume progressive varbound from `decode_progressive_base` state to full resolution."""
    w, pf, ps, E, rlo, rhi, reb, em = state
    w, pf, ps, E = w.copy(), pf.copy(), ps.copy(), E.copy()
    cnt = np.zeros(1, np.int64)
    S = _stride(w.shape)
    lvl_split = _lvl_for_stride(S, coarse_stride)
    mu = np.ascontiguousarray(mask, np.uint8)
    _run_levels(w, mu, False, np.frombuffer(detail_data, np.uint8).copy(), float(eb),
                float(max(lo, -1e308)), float(min(hi, 1e308)), _periodic(w.shape),
                rlo, rhi, reb, cnt, em, pf, ps, E, coarse_stride, 1, lvl_split, False, S)
    return w


def decode(data, shape, mask, eb, lo=-np.inf, hi=np.inf, rules=(), ebmap=None):
    w = np.zeros(shape, np.float64)
    cnt = np.zeros(1, np.int64)
    _run(w, np.ascontiguousarray(mask, np.uint8), False, np.frombuffer(data, np.uint8).copy(),
         float(eb), float(max(lo, -1e308)), float(min(hi, 1e308)), _periodic(shape), _stride(shape), *_rules(rules), cnt, _ebmap(shape, eb, ebmap))
    return w
