"""Local precision choices for 2-D scalar fields and 3-D volumes."""
import itertools
import math

import numpy as np

from . import backend


def surface_change(x, *, spacing=None, neighbours=None):
    """Largest absolute difference per unit distance to a neighbour.

    Default to faces (6 in 3-D, 4 in 2-D). Pass neighbours=26 in 3-D
    or neighbours=8 in 2-D to include diagonals at their actual distance.

    Use spacing in array axis order, e.g. (dz, dy, dx). Both ends of each
    finite pair receive its score. Missing, isolated and flat cells score zero.
    There is no wrap at boundaries. Returns a float64 grid of the input shape.
    """
    if np.ma.isMaskedArray(x):
        raise TypeError("fill masked values with NaN first")
    x = np.asarray(x)
    if x.ndim not in (2, 3) or not x.size or x.dtype.kind not in "iuf":
        raise TypeError("expected a nonempty 2-D or 3-D real grid")
    step = np.ones(x.ndim) if spacing is None else np.asarray(spacing, dtype=np.float64)
    if step.shape != (x.ndim,) or not (np.isfinite(step) & (step > 0)).all():
        raise ValueError("spacing needs one positive finite distance per axis")
    faces, full = 2 * x.ndim, 3**x.ndim - 1
    if neighbours not in (None, faces, full):
        raise ValueError(f"expected {faces} or {full} neighbours for a {x.ndim}-D array")
    offsets = []
    for shift in itertools.product((-1, 0, 1), repeat=x.ndim):
        # Visit each undirected pair once, then update both endpoints.
        if shift <= (0,) * x.ndim:
            continue
        if neighbours != full and shift.count(0) != x.ndim - 1:
            continue
        distance = math.hypot(*(s * h for s, h in zip(shift, step)))
        offsets.append((*shift, distance))

    if x.ndim == 3 and x.dtype == np.float32 and x.flags.c_contiguous and x.flags.aligned:
        scan = getattr(backend.neve_rs(), "_surface_change", None)
        if scan is not None:
            return scan(x, offsets)
    return _numpy_change(x, offsets)


def _numpy_change(x, offsets):
    x = x.astype(np.float64, copy=False)
    score = np.zeros_like(x)
    for *shift, distance in offsets:
        left = tuple(slice(max(0, -s), n - max(0, s)) for n, s in zip(x.shape, shift))
        right = tuple(slice(max(0, s), n - max(0, -s)) for n, s in zip(x.shape, shift))
        a, b = x[left], x[right]
        valid = np.isfinite(a) & np.isfinite(b)
        delta = np.zeros_like(a)
        np.subtract(a, b, out=delta, where=valid)
        np.abs(delta, out=delta)
        delta /= distance
        np.maximum(score[left], delta, out=score[left])
        np.maximum(score[right], delta, out=score[right])
    return score


def surface_bounds(x, *, coarse, fine, threshold=None, spacing=None, neighbours=None):
    """Build a two-level absolute error map for compress_array(ebmap=...).

    Use fine wherever surface_change is positive and at least threshold.
    By default take the 90th percentile of positive scores, including ties.
    Use an explicit threshold for consistent decisions across chunks.
    """
    coarse, fine = float(coarse), float(fine)
    if not 0 < fine <= coarse < np.inf:
        raise ValueError("require finite bounds with 0 < fine <= coarse")
    score = surface_change(x, spacing=spacing, neighbours=neighbours)
    if threshold is None:
        positive = score[score > 0]
        if not positive.size:
            return np.full(score.shape, coarse)
        threshold = np.quantile(positive, 0.9, method="higher")
    else:
        threshold = float(threshold)
        if not 0 <= threshold < np.inf:
            raise ValueError("threshold must be finite and nonnegative")
    return np.where((score > 0) & (score >= threshold), fine, coarse)
