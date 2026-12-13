"""Research-only blending experiments for finite, nonperiodic hier2 volumes.

Use matched encoders and decoders on trusted data in memory. Only the stock
control produces a public hier2 payload. A trace supplies training moments
and the exact contexts needed to time the range decoder on its own.
"""
import numpy as np
from numba import njit

from cube_predictor import _line
from neve import hier2
from neve.ctx import MASK32, ONE, _shift_low

KEYS = 4 * 3 * hier2.NG * 4
WIDTH = 4
BLOCK_WIDTH = 8


@njit(cache=True, inline="always")
def _network(w, level, axis, bucket, cont, interior):
    # Six inputs, four hidden ReLUs, two mixing coefficients.
    b, c = w[WIDTH, 0], w[WIDTH, 1]
    for i in range(WIDTH):
        v = w[i, 0] + w[i, 1]*(level/3.) + w[i, 2]*(bucket/9.)
        v += w[i, 3]*(axis == 0) + w[i, 4]*(axis == 1)
        v += w[i, 5]*cont + w[i, 6]*interior
        v = max(0., v)
        b += w[i, 7]*v
        c += w[i, 8]*v
    return b, c


@njit(cache=True)
def tabulate(w):
    table = np.empty((KEYS, 2))
    for k in range(KEYS):
        li, bucket = divmod(k // 4, hier2.NG)
        table[k] = _network(w, li//3, li%3, bucket, bool(k & 2), bool(k & 1))
    return table


@njit(cache=True)
def replay(buf, contexts, residuals):
    """Decode stock residuals with the context sequence supplied externally."""
    pf = np.full(hier2.NPROB, ONE // 2, np.int64)
    ps = np.full(hier2.NPROB, ONE // 2, np.int64)
    st = np.zeros(5, np.int64)
    st[1] = MASK32
    for _ in range(5):
        st[0] = ((st[0] << 8) | buf[st[2]]) & MASK32
        st[2] += 1
    for i in range(len(contexts)):
        residuals[i] = hier2._res(False, st, buf, pf, ps, contexts[i], 0)
    return st[2]


@njit(cache=True, inline="always")
def _block_weights(w, ec, el, et):
    # Approximate the normalised inverse-square rule from relative errors.
    total = ec + el + et
    x, y = el/total, et/total
    b, c = w[BLOCK_WIDTH, 0], w[BLOCK_WIDTH, 1]
    for i in range(BLOCK_WIDTH):
        h = max(0., w[i, 0] + w[i, 1]*x + w[i, 2]*y)
        b += w[i, 7]*h
        c += w[i, 8]*h
    b = min(1., max(0., b))
    return b, min(1.-b, max(0., c))


def make_kernel(mode):
    """Specialise each kernel so timed paths have no tracing or model switches."""
    if mode not in ("trace", "hier2", "equal", "network", "table", "block", "student"):
        raise ValueError("unknown predictor")
    trace = mode == "trace"
    stock = trace or mode == "hier2"
    equal = mode == "equal"
    live = mode == "network"
    block = mode in ("block", "student")
    student = mode == "student"

    @njit(cache=True)
    def run(x, mask, enc, buf, eb, limits, weights, moments, contexts, residuals):
        nz, ny, nx = x.shape
        plane = ny*nx
        a = x.reshape(-1)
        pf = np.full(hier2.NPROB, ONE // 2, np.int64)
        ps = np.full(hier2.NPROB, ONE // 2, np.int64)
        st = np.zeros(5, np.int64)
        st[1] = MASK32
        if enc:
            st[3] = 1
        else:
            for _ in range(5):
                st[0] = ((st[0] << 8) | buf[st[2]]) & MASK32
                st[2] += 1
        p = 0
        for z in range(0, nz, 16):
            for y in range(0, ny, 16):
                for col in range(0, nx, 16):
                    pred = 0.0
                    if col:
                        pred = x[z, y, col-16]
                    elif y:
                        pred = x[z, y-16, col]
                    elif z:
                        pred = x[z-16, y, col]
                    e = limits[z, y, col]
                    if trace:
                        contexts[p] = hier2.NC-1
                        residuals[p] = int(np.floor((x[z, y, col]-pred)/(2*e)+0.5))
                        p += 1
                    hier2._code_point(x, mask, enc, st, buf, pf, ps, z, y, col, pred,
                                      hier2.NC-1, e, 2*e, -1e308, 1e308)
        for level in range(4):
            h = 8 >> level
            s = 2*h
            for axis in range(3):
                li = level*3 + axis
                ec, el, et = 1e-3, 1e-3, 1e-3
                z0, y0, x0 = (h if axis == 0 else 0), (h if axis == 1 else 0), (h if axis == 2 else 0)
                zs, ys = (s if axis == 0 else h), (h if axis == 2 else s)
                stride = h * (1 if axis == 2 else (nx if axis == 1 else plane))
                n = nx if axis == 2 else (ny if axis == 1 else nz)
                for z in range(z0, nz, zs):
                    cont = axis != 0 and z >= h
                    remaining = 0
                    b, c = 0., 0.
                    for y in range(y0, ny, ys):
                        for col in range(x0, nx, s):
                            i = (z*ny+y)*nx+col
                            u = col if axis == 2 else (y if axis == 1 else z)
                            cub, lin, gap = _line(a, i, stride, u, n, h)
                            interior = u+h < n
                            g = ((gap + 2*abs(cub-lin))/(2*eb) if interior
                                 else abs(cub-lin)/(2*eb) + 1.)
                            tc = cub
                            if cont:
                                j = i - h*plane
                                before, _, _ = _line(a, j, stride, u, n, h)
                                tc = a[j] + (cub-before)
                                g = 0.5*g + abs(tc-cub)/(2*eb)
                            bucket = hier2._gb(g)
                            ctx = li*hier2.NG + bucket
                            k = 4*ctx + 2*cont + interior
                            if stock:
                                w0, w1 = 1./(ec*ec), 1./(el*el)
                                pred, denom = w0*cub + w1*lin, w0+w1
                                if cont:
                                    w2 = 1./(et*et)
                                    pred += w2*tc
                                    denom += w2
                                pred /= denom
                            elif block:
                                if not remaining:
                                    if student and cont:
                                        b, c = _block_weights(weights, ec, el, et)
                                    else:
                                        w0, w1 = 1./(ec*ec), 1./(el*el)
                                        w2 = 1./(et*et) if cont else 0.
                                        denom = w0+w1+w2
                                        b, c = w1/denom, w2/denom
                                    remaining = 8
                                remaining -= 1
                                pred = cub + b*(lin-cub) + c*(tc-cub)
                            elif equal:
                                pred = (cub+lin+tc)/3. if cont else (cub+lin)/2.
                            else:
                                if live:
                                    b, c = _network(weights, level, axis, bucket, cont, interior)
                                else:
                                    b, c = weights[k, 0], weights[k, 1]
                                pred = cub + b*(lin-cub) + c*(tc-cub)
                            e = limits[z, y, col]
                            if trace:
                                contexts[p] = ctx
                                residuals[p] = int(np.floor((a[i]-pred)/(2*e)+0.5))
                                p += 1
                                # Weighted least squares sufficient statistics.
                                l, t, r = lin-cub, tc-cub, a[i]-cub
                                scale = 1./(4*e*e+l*l+t*t+r*r)
                                moments[k, 0] += scale*l*l
                                moments[k, 1] += scale*l*t
                                moments[k, 2] += scale*t*t
                                moments[k, 3] += scale*l*r
                                moments[k, 4] += scale*t*r
                            v = hier2._code_point(x, mask, enc, st, buf, pf, ps, z, y, col,
                                                  pred, ctx, e, 2*e, -1e308, 1e308)
                            if stock or block:
                                ec = 0.98*ec + 0.02*abs(v-cub) + 1e-12
                                el = 0.98*el + 0.02*abs(v-lin) + 1e-12
                                if cont:
                                    et = 0.98*et + 0.02*abs(v-tc) + 1e-12
        if enc:
            for _ in range(5):
                _shift_low(st, buf)
            return st[4]
        return st[2]

    return run
