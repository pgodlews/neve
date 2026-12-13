"""Local precision choices for 2-D scalar fields and 3-D volumes."""
import numpy as np


def surface_change(x, *, spacing=None):
    """Largest absolute difference per unit distance to a face neighbour.

    Use spacing in array axis order, e.g. (dz, dy, dx). Both ends of each
    finite pair receive its score. Missing, isolated and flat cells score zero.
    There is no wrap at boundaries. Returns a float64 grid of the input shape.
    """
    if np.ma.isMaskedArray(x):
        raise TypeError("fill masked values with NaN first")
    x = np.asarray(x)
    if x.ndim not in (2, 3) or not x.size or x.dtype.kind not in "iuf":
        raise TypeError("expected a nonempty 2-D or 3-D real grid")
    x = x.astype(np.float64, copy=False)
    step = np.ones(x.ndim) if spacing is None else np.asarray(spacing, dtype=np.float64)
    if step.shape != (x.ndim,) or not (np.isfinite(step) & (step > 0)).all():
        raise ValueError("spacing needs one positive finite distance per axis")
    score = np.zeros_like(x)
    for axis, distance in enumerate(step):
        v = np.moveaxis(x, axis, 0)
        out = np.moveaxis(score, axis, 0)
        valid = np.isfinite(v[1:]) & np.isfinite(v[:-1])
        delta = np.zeros_like(v[1:])
        np.subtract(v[1:], v[:-1], out=delta, where=valid)
        np.abs(delta, out=delta)
        delta /= distance
        np.maximum(out[:-1], delta, out=out[:-1])
        np.maximum(out[1:], delta, out=out[1:])
    return score


def surface_bounds(x, *, coarse, fine, threshold=None, spacing=None):
    """Build a two-level absolute error map for compress_array(ebmap=...).

    Use fine wherever surface_change is positive and at least threshold.
    By default take the 90th percentile of positive scores, including ties.
    Use an explicit threshold for consistent decisions across chunks.
    """
    coarse, fine = float(coarse), float(fine)
    if not 0 < fine <= coarse < np.inf:
        raise ValueError("require finite bounds with 0 < fine <= coarse")
    score = surface_change(x, spacing=spacing)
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
