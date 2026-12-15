"""Portable pointwise relative-error transform for hier2 / NVPK chunks.

Maps values into log space so a uniform additive bound of <= ln(1 + rtol)
guarantees |y - x| <= rtol * |x| in exact arithmetic, preserving exact zeros
and NaN missing masks.

Unlike post-exp output digests (which can fail across platforms with 1-ULP
differences in libm exp()), chunk integrity is anchored to the deterministic
E5C1 log-space reconstruction and verified against |y - x| <= rtol * |x| at
encode time (with an extra 1-ULP safety margin on the log bound).
"""
import math
from numbers import Real

import numpy as np

_MAX = float(np.finfo("f").max)
_MIN = float(np.finfo("f").smallest_subnormal)


def forward_params(x, rtol):
    """Inspect `x` and compute (log_eb, signed, log_offset) for pointwise `rtol`."""
    if not isinstance(rtol, Real) or isinstance(rtol, bool) or not 0 < float(rtol) < 1:
        raise ValueError("rtol must be a finite fraction strictly between 0 and 1")
    rtol = float(rtol)
    arr = np.asarray(x)
    if np.isinf(arr).any():
        raise ValueError("infinities are unsupported in relative error mode")
    signed = bool(np.any(arr <= 0))
    nonzero = arr[(arr != 0) & ~np.isnan(arr)]
    smallest = math.inf
    if nonzero.size:
        mags = np.abs(nonzero.astype(np.float64))
        smallest = float(mags.min())
        if float(mags.max()) > _MAX or smallest < _MIN:
            raise ValueError("nonzero magnitude outside finite float32 range")
    offset = 2.0 - math.log(smallest) if signed and math.isfinite(smallest) else 0.0
    return rtol, signed, offset


def encode_log(x, rtol, signed, offset):
    """Transform `x` into float32 log space and return (log_f32, log_eb)."""
    arr = np.asarray(x)
    encoded = np.zeros(arr.shape, dtype=np.float32)
    valid = (arr != 0) & ~np.isnan(arr)
    nan = np.isnan(arr)
    cast = 0.0
    if valid.any():
        a = arr[valid].astype(np.float64)
        logs = np.log(np.abs(a))
        if signed:
            logs = np.copysign(logs + offset, a)
        logs32 = logs.astype(np.float32)
        encoded[valid] = logs32
        cast = float(np.max(np.abs(logs - logs32.astype(np.float64))))
    encoded[nan] = np.nan
    # Reserve input float32 cast error + 2 ULPs of float32 exp rounding slack
    eb = math.log1p(rtol) - cast - 2.0 * float(np.finfo("f").eps)
    if eb <= 0:
        raise ValueError("rtol too small for float32 log representation")
    return encoded, eb


def decode_log(z, signed, offset):
    """Inverse transform from log-space float32 back to physical float32."""
    values = np.asarray(z, dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("invalid infinite log value")
    if signed:
        values = np.abs(values) - offset
    out = np.exp(np.clip(values, math.log(_MIN), math.log(_MAX))).astype(np.float32)
    if signed:
        np.copysign(out, z, out=out)
        out[np.abs(z) < 1.0] = 0.0
    out[np.isnan(z)] = np.nan
    return out


def verify_relative(original, restored, rtol):
    """Verify exact NaN mask, zero preservation, and |y - x| <= rtol * |x|."""
    orig = np.asarray(original)
    valid = ~np.isnan(orig)
    if not np.array_equal(valid, ~np.isnan(restored)):
        raise ValueError("relative reconstruction changed missing values")
    if valid.any():
        a = orig[valid].astype(np.float64)
        y = restored[valid].astype(np.float64)
        if not np.all(np.abs(y - a) <= rtol * np.abs(a)):
            raise ValueError("float32 reconstruction cannot meet requested rtol")
