"""ctx: an error-bounded codec for gridded weather built around continuity.

1. Quantise: q = round(x / 2e). Decoding q * 2e is then within e of x, which is
   the whole error guarantee. Everything after this step is lossless.
2. Predict each q from values already decoded: the same point an hour earlier,
   how its neighbours changed over that hour (3-D Lorenzo, median of changes),
   linear extrapolation in time, and purely spatial guesses. The candidates are
   blended, each weighted by how badly it did at the neighbouring points just
   decoded, so the mix follows the weather: persistence in calm areas, spatial
   in fronts and showers. A per-context bias correction removes drift.
3. Code the residual with an adaptive binary range coder. Its contexts are
   (local residual activity) x (how much the predictors disagree), so the coder
   knows in advance where the field is hard.

Missing points (NaN: land in SST, waves) are sent as a separate bit mask and
cost nothing in the main stream: the decoder fills them with the prediction.
"""
import numpy as np
from numba import njit

PB = 15
ONE = 1 << PB
MASK32 = 0xFFFFFFFF
TOP = 1 << 24

NA, NS, NF = 11, 4, 3  # activity x predictor-spread x distance-to-rounding-boundary
NC = NA * NS * NF
NSG = 9                 # sign contexts: left residual sign x which way the prediction leans
Z0 = 0
S0 = Z0 + NC
E0 = S0 + NC * NSG
M0 = E0 + NC * 33
NPROB = M0 + 33 * 33
K = 6                   # predictors blended per point


@njit(cache=True, inline="always")
def _shift_low(st, out):
    low = st[0]
    if low < 0xFF000000 or low >= (1 << 32):
        carry = low >> 32
        temp = st[2]
        while True:
            out[st[4]] = (temp + carry) & 0xFF
            st[4] += 1
            temp = 0xFF
            st[3] -= 1
            if st[3] == 0:
                break
        st[2] = (low >> 24) & 0xFF
    st[3] += 1
    st[0] = (low & 0x00FFFFFF) << 8


@njit(cache=True, inline="always")
def _bit(enc, st, buf, pf, ps, i, bit):
    p = (pf[i] + ps[i]) >> 1
    if p < 48:
        p = 48
    elif p > ONE - 48:
        p = ONE - 48
    bound = (st[1] >> PB) * p
    if enc:
        if bit == 0:
            st[1] = bound
        else:
            st[0] += bound
            st[1] -= bound
        while st[1] < TOP:
            st[1] = (st[1] << 8) & MASK32
            _shift_low(st, buf)
    else:
        if st[0] < bound:
            st[1] = bound
            bit = 0
        else:
            st[0] -= bound
            st[1] -= bound
            bit = 1
        while st[1] < TOP:
            st[1] = (st[1] << 8) & MASK32
            b = 0
            if st[2] < buf.shape[0]:
                b = buf[st[2]]
            st[2] += 1
            st[0] = ((st[0] << 8) | b) & MASK32
    if bit == 0:
        pf[i] += (ONE - pf[i]) >> 4
        ps[i] += (ONE - ps[i]) >> 7
    else:
        pf[i] -= pf[i] >> 4
        ps[i] -= ps[i] >> 7
    return bit


@njit(cache=True, inline="always")
def _residual(enc, st, buf, pf, ps, c, sctx, r):
    """Code one signed residual: zero flag, sign, exponent (unary), mantissa."""
    z = _bit(enc, st, buf, pf, ps, Z0 + c, 1 if (enc and r == 0) else 0)
    if z == 1:
        return 0
    neg = _bit(enc, st, buf, pf, ps, S0 + c * NSG + sctx, 1 if (enc and r < 0) else 0)
    m = 0
    k = 0
    if enc:
        m = -r if r < 0 else r
        t = m
        while t > 1:
            t >>= 1
            k += 1
        for i in range(k):
            _bit(enc, st, buf, pf, ps, E0 + c * 33 + i, 1)
        if k < 32:
            _bit(enc, st, buf, pf, ps, E0 + c * 33 + k, 0)
        for j in range(k - 1, -1, -1):
            _bit(enc, st, buf, pf, ps, M0 + k * 33 + (k - 1 - j), (m >> j) & 1)
    else:
        while k < 32 and _bit(enc, st, buf, pf, ps, E0 + c * 33 + k, 0) == 1:
            k += 1
        m = 1
        for j in range(k - 1, -1, -1):
            m = (m << 1) | _bit(enc, st, buf, pf, ps, M0 + k * 33 + (k - 1 - j), 0)
    return -m if neg else m


@njit(cache=True, inline="always")
def _med(a, b, c):
    mx = a if a > b else b
    mn = a if a < b else b
    if c >= mx:
        return mn
    if c <= mn:
        return mx
    return a + b - c


@njit(cache=True, inline="always")
def _abucket(a):
    if a <= 2:
        return a
    if a <= 4:
        return 3
    if a <= 7:
        return 4
    if a <= 12:
        return 5
    if a <= 20:
        return 6
    if a <= 35:
        return 7
    if a <= 60:
        return 8
    if a <= 100:
        return 9
    return 10


@njit(cache=True, inline="always")
def _sbucket(s):
    if s == 0:
        return 0
    if s <= 2:
        return 1
    if s <= 6:
        return 2
    return 3


@njit(cache=True)
def _run(q, mask, enc, buf):
    """Encode q (int64, T x Y x X) into buf, or decode buf into q.

    mask is uint8 (1 = missing). Returns bytes written (enc) or consumed (dec).
    Encode and decode run this same code, so prediction is bit-identical.
    """
    T, Y, X = q.shape
    pf = np.full(NPROB, ONE // 2, np.int64)
    ps = np.full(NPROB, ONE // 2, np.int64)
    st = np.zeros(5, np.int64)
    if enc:
        st[1] = MASK32
        st[3] = 1
    else:
        st[1] = MASK32
        for _ in range(5):
            st[0] = ((st[0] << 8) | buf[st[2]]) & MASK32
            st[2] += 1
    rcur = np.zeros((Y, X), np.int64)
    rprev = np.zeros((Y, X), np.int64)
    ecur = np.zeros((K, Y, X), np.float32)
    eprev = np.zeros((K, Y, X), np.float32)
    bsum = np.zeros(NA * NS * 3, np.float64)
    bcnt = np.zeros(NA * NS * 3, np.float64)
    p = np.zeros(K, np.float64)
    for t in range(T):
        for y in range(Y):
            for x in range(X):
                # causal neighbours: A left, B up, C up-left, D up-right
                if y == 0 and x == 0:
                    ay = ax = by = bx = cy = cx = dy = dx = -1
                else:
                    if x > 0:
                        ay, ax = y, x - 1
                    else:
                        ay, ax = y - 1, x
                    if y > 0:
                        by, bx = y - 1, x
                        cy, cx = (y - 1, x - 1) if x > 0 else (y - 1, x)
                        dy, dx = y - 1, (x + 1) % X
                    else:
                        by, bx = ay, ax
                        cy, cx = ay, ax
                        dy, dx = ay, ax
                if t > 0:
                    P = q[t - 1, y, x]
                    if ay < 0:
                        A = B = C = D = P
                        dA = dB = dC = dD = 0
                    else:
                        A = q[t, ay, ax]; B = q[t, by, bx]
                        C = q[t, cy, cx]; D = q[t, dy, dx]
                        dA = A - q[t - 1, ay, ax]; dB = B - q[t - 1, by, bx]
                        dC = C - q[t - 1, cy, cx]; dD = D - q[t - 1, dy, dx]
                    p[0] = P
                    p[1] = P + dA + dB - dC
                    p[2] = P + _med(dA, dB, dC)
                    p[3] = P + 0.25 * (dA + dB + dB + dD)
                    p[4] = _med(A, B, C)
                    p[5] = 2 * P - q[t - 2, y, x] if t > 1 else P
                    nk = K
                else:
                    if ay < 0:
                        A = B = C = D = 0
                    else:
                        A = q[t, ay, ax]; B = q[t, by, bx]
                        C = q[t, cy, cx]; D = q[t, dy, dx]
                    p[0] = A
                    p[1] = B
                    p[2] = A + B - C
                    p[3] = _med(A, B, C)
                    p[4] = 0.5 * (A + D)
                    p[5] = A
                    nk = 5
                # weight each predictor by its recent error around this point
                sw = 0.0
                swp = 0.0
                pmin = p[0]
                pmax = p[0]
                for k in range(nk):
                    e = 0.0
                    if ay >= 0:
                        e += ecur[k, ay, ax] + ecur[k, by, bx] + ecur[k, cy, cx] + ecur[k, dy, dx]
                    if t > 0:
                        e += eprev[k, y, x]
                    w = 1.0 / ((e + 0.3) * (e + 0.3))
                    sw += w
                    swp += w * p[k]
                    if p[k] < pmin:
                        pmin = p[k]
                    if p[k] > pmax:
                        pmax = p[k]
                pf0 = swp / sw
                # context: residual activity nearby and predictor disagreement
                act = 0
                sl = 0
                if ay >= 0:
                    ra = rcur[ay, ax]
                    act += abs(ra) + abs(rcur[by, bx]) + abs(rcur[cy, cx]) + abs(rcur[dy, dx])
                    sl = 0 if ra == 0 else (1 if ra > 0 else 2)
                if t > 0:
                    act += abs(rprev[y, x])
                c0 = _abucket(act) * NS + _sbucket(int(pmax - pmin + 0.5))
                bc = c0 * 3 + sl
                pfl = pf0
                if bcnt[bc] > 0:
                    pfl += bsum[bc] / bcnt[bc]
                pred = int(np.floor(pfl + 0.5))
                fr = pfl - pred          # in [-0.5, 0.5]: how close to a rounding boundary
                af = abs(fr)
                fb = 0 if af < 0.15 else (1 if af < 0.32 else 2)
                c = c0 * NF + fb
                lean = 0 if af < 0.08 else (1 if fr > 0 else 2)
                sctx = sl * 3 + lean
                if mask[t, y, x]:
                    q[t, y, x] = pred
                    rcur[y, x] = 0
                    for k in range(nk):
                        ecur[k, y, x] = 0.0
                    continue
                if enc:
                    r = q[t, y, x] - pred
                    _residual(enc, st, buf, pf, ps, c, sctx, r)
                else:
                    r = _residual(enc, st, buf, pf, ps, c, sctx, 0)
                    q[t, y, x] = pred + r
                v = q[t, y, x]
                rcur[y, x] = r
                for k in range(nk):
                    ecur[k, y, x] = abs(v - p[k])
                bsum[bc] += v - pf0
                bcnt[bc] += 1.0
                if bcnt[bc] >= 128:
                    bsum[bc] *= 0.5
                    bcnt[bc] *= 0.5
        rcur, rprev = rprev, rcur
        ecur, eprev = eprev, ecur
    if enc:
        for _ in range(5):
            _shift_low(st, buf)
        return st[4]
    return st[2]


def encode_ints(q, mask):
    """q: int64 array (T, Y, X); mask: uint8 same shape (1 = missing)."""
    q = np.ascontiguousarray(q, np.int64).copy()
    buf = np.zeros(q.size * 9 + 1024, np.uint8)
    n = _run(q, np.ascontiguousarray(mask, np.uint8), True, buf)
    return buf[:n].tobytes()


def decode_ints(data, shape, mask):
    q = np.zeros(shape, np.int64)
    _run(q, np.ascontiguousarray(mask, np.uint8), False, np.frombuffer(data, np.uint8).copy())
    return q
