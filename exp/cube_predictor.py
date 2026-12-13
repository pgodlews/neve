"""Research-only hier2 traversal with spatial prediction at cube centres.

The payload has no public format identifier. Only use matching in-memory trials
created here, never store them as E5C1 blobs. Inputs are finite scalar volumes
with uniform or voxel precision, without clipping, wraparound or value rules.
"""
import pathlib
import sys

import numpy as np
from numba import njit

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from neve import hier2
from neve.ctx import MASK32, ONE, _shift_low

# Bits mark odd coordinates in units of the current half-stride, Z first.
# All three edges, all three faces, then centres. Earlier points are immutable.
ORDER = (4, 2, 1, 6, 5, 3, 7)
PREDICTORS = ("axis", "faces6", "cube26", "adaptive26")
TRAVERSALS = ("stock", "edges", "late")


@njit(cache=True, inline="always")
def _line(a, i, stride, u, n, h):
    """Cubic and linear candidates and their roughness numerator."""
    b = a[i - stride]
    c = a[i + stride] if u + h < n else 0.0
    left = a[i - 3*stride] if u >= 3*h else 0.0
    right = a[i + 3*stride] if u + 3*h < n else 0.0
    cubic, linear = hier2._interp(left, b, c, right, u >= 3*h, u+h < n, u+3*h < n)
    return cubic, linear, abs(b-c) * 0.5


@njit(cache=True, inline="always")
def _faces(a, i, z, y, x):
    return (a[i-z] + a[i+z] + a[i-y] + a[i+y] + a[i-x] + a[i+x]) / 6.0


@njit(cache=True, inline="always")
def _correction(a, i, z, y, x, faces):
    """Adding this to the face mean gives 3F - 3E + C (shell means)."""
    edges = 0.0
    corners = 0.0
    for s in (-1, 1):
        for t in (-1, 1):
            edges += a[i+s*z+t*y] + a[i+s*z+t*x] + a[i+s*y+t*x]
            corners += a[i+s*z+t*y-x] + a[i+s*z+t*y+x]
    return 2.0*faces - 0.25*edges + 0.125*corners


@njit(cache=True)
def _run(x, mask, enc, buf, eb, limits, traversal, mode):
    """Match hier2's anchors, quantisation, range coder and roughness contexts."""
    if traversal < 0 or traversal > 2 or mode < 0 or mode > 3:
        raise ValueError("unknown traversal or predictor")
    if traversal == 0 and mode != 0:
        raise ValueError("stock order cannot use future neighbours")
    nz, ny, nx = x.shape
    plane = ny * nx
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
                hier2._code_point(x, mask, enc, st, buf, pf, ps, z, y, col, pred,
                                  hier2.NC-1, e, 2*e, -1e308, 1e308)
    errors = np.full((12, 4), 1e-3, np.float64)
    for level in range(4):
        h = 8 >> level
        s = 2*h
        # Online least squares coefficient for the diagonal correction.
        cross, energy = 0.0, 0.0
        passes = 7 if traversal == 1 else (4 if traversal == 2 else 3)
        for part in range(passes):
            # Edge order uses seven parity classes. Late order leaves the
            # first two passes intact, splitting only the final column pass.
            if traversal == 1:
                parity = ORDER[part]
                axis = 2 if parity & 1 else (1 if parity & 2 else 0)
                z0, y0, x0 = (h if parity & 4 else 0), (h if parity & 2 else 0), (h if parity & 1 else 0)
                zs, ys = s, s
            elif part == 3:
                axis = 2
                z0, y0, x0, zs, ys = h, h, h, s, s
            else:
                axis = part
                z0, y0, x0 = (h if axis == 0 else 0), (h if axis == 1 else 0), (h if axis == 2 else 0)
                zs, ys = (s if axis == 0 else h), (h if axis == 2 else s)
            stride = h * (1 if axis == 2 else (nx if axis == 1 else plane))
            n = nx if axis == 2 else (ny if axis == 1 else nz)
            li = 3*level + axis
            for z in range(z0, nz, zs):
                for y in range(y0, ny, ys):
                    if traversal == 2 and part == 2 and z % s and y % s:
                        continue
                    # On an even layer, the previous odd layer may still be
                    # future. In that case use the last completed even layer.
                    delayed = traversal == 1 or (traversal == 2 and axis == 2 and y % s != 0)
                    dz = s if delayed and z % s == 0 else h
                    for col in range(x0, nx, s):
                        i = (z*ny + y)*nx + col
                        u = col if axis == 2 else (y if axis == 1 else z)
                        cub, lin, gap = _line(a, i, stride, u, n, h)
                        g = ((gap + 2.0*abs(cub-lin))/(2*eb) if u+h < n
                             else abs(cub-lin)/(2*eb) + 1.0)
                        w0 = 1.0 / (errors[li, 0]**2)
                        w1 = 1.0 / (errors[li, 1]**2)
                        pred = w0*cub + w1*lin
                        ws = w0+w1
                        cont = axis != 0 and z >= dz
                        tc = 0.0
                        if cont:
                            j = i - dz*plane
                            before, _, _ = _line(a, j, stride, u, n, h)
                            tc = a[j] + (cub - before)
                            w2 = 1.0 / (errors[li, 2]**2)
                            pred += w2*tc
                            ws += w2
                            g = 0.5*g + abs(tc-cub)/(2*eb)
                        centre = (mode > 0 and part == passes - 1 and z+h < nz
                                  and y+h < ny and col+h < nx)
                        faces, delta, extra = 0.0, 0.0, 0.0
                        if centre:
                            faces = _faces(a, i, plane*h, nx*h, h)
                            extra = faces
                            if mode >= 2:
                                delta = _correction(a, i, plane*h, nx*h, h, faces)
                                alpha = 1.0
                                if mode == 3:
                                    alpha = min(1.0, max(0.0, cross/energy)) if energy else 0.0
                                extra += alpha*delta
                            w3 = 1.0 / (errors[li, 3]**2)
                            pred += w3*extra
                            ws += w3
                        ctx = li*hier2.NG + hier2._gb(g)
                        e = limits[z, y, col]
                        v = hier2._code_point(x, mask, enc, st, buf, pf, ps, z, y, col,
                                              pred/ws, ctx, e, 2*e, -1e308, 1e308)
                        errors[li, 0] = 0.98*errors[li, 0] + 0.02*abs(v-cub) + 1e-12
                        errors[li, 1] = 0.98*errors[li, 1] + 0.02*abs(v-lin) + 1e-12
                        if cont:
                            errors[li, 2] = 0.98*errors[li, 2] + 0.02*abs(v-tc) + 1e-12
                        if centre:
                            errors[li, 3] = 0.98*errors[li, 3] + 0.02*abs(v-extra) + 1e-12
                            if mode == 3:
                                cross = 0.98*cross + (v-faces)*delta
                                energy = 0.98*energy + delta*delta
    if enc:
        for _ in range(5):
            _shift_low(st, buf)
        return st[4]
    return st[2]
