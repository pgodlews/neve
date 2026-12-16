"""Rain encoding (used for all published rain) that keeps the rain total: a wet/dry map plus one
correction value per tile.

Why: under an error bound eb, drizzle (0 < x <= eb) may decode as exactly 0. Every
such cell keeps the bound, but the errors all point down and cannot be balanced by
values below 0, so coarse tiers lose rain mass (tier 2: about 6 % of the global
total, tier 0: about 40 %).

How:
  * dry cells (x <= dry_below; the build uses 1e-8 m, build.DRY_BELOW, which covers
    the -1.86e-9 / +1.86e-9 m that some ERA5 days use for dry, a packing offset) are
    stored as missing values in the safe.py mask, so they decode exactly 0 and never
    get drizzle;
  * wet cells are coded by safe.py with the same bound and limit (rain >= 0);
  * wet cells that still decode as 0 (set S, known to the decoder from the mask and
    the decoded values) are all set to one per-tile value c, chosen by the encoder to
    give back the tile's missing rain: c = (sum x - sum y over wet cells) / |S|,
    kept within [smallest wet value in S, eb].

Guarantees (same as safe.py): every decoded value is within eb of the original,
never negative, and every cell keeps its wet/dry state relative to dry_below
(dry decodes 0, wet decodes > 0). A wet cell in S has
0 < x <= eb (it decoded to 0 within the bound), so any c in [0, eb] keeps the bound;
the encoder checks this on the float32 value it stores.

What it does NOT promise: an exact total. The correction is capped at eb per cell, so
a tile whose deficit is larger than |S| * eb keeps part of it.

Blob: b"EWD1" + float32 c + float32 dry_below + safe.py blob. The wet/dry map is the
safe.py mask, context-coded (ctxmask.py) where that is smaller: about half the size.
"""
import struct

import numpy as np

from . import progressive as _prog
from . import safe

MAGIC = b"EWD1"
MAGIC_V2 = b"EWD2"
_EWD2_HEAD = struct.Struct("<4sffBI")  # magic, c, dry_below, nan_mode, nan_len


def _c32(c, xs, eb):
    """A float32 near c (at most eb) that keeps |c - x| <= eb for every x in xs.
    xs are float32 values in (0, eb], so their own minimum always qualifies."""
    xs64 = xs.astype(np.float64)
    v = np.float32(min(c, eb))
    for _ in range(8):
        if v > 0 and np.all(np.abs(np.float64(v) - xs64) <= eb):
            return v
        v = np.nextafter(v, np.float32(0))
    return np.float32(xs.min())


def compress(x, eb, method="hier2", dry_below=0.0, return_decoded=False, mask_coder="ctx"):
    x = np.asarray(x, np.float32)
    if np.isnan(x).any():
        raise ValueError("wetdry: missing values are not supported (rain has none)")
    if x.size and float(x.min()) < -eb:
        raise ValueError("wetdry: rain below -eb in the source")
    # float32 values against the float64 threshold, whatever its type: comparing in
    # float32 (NumPy 2 does, for a Python float) calls a value just above dry_below
    # dry, and with dry_below = eb it then decodes 0, more than eb away (review).
    # 0 and the build's 1e-8 m classify the same either way (no ERA5 rain value lies
    # near them). The range check is
    # in float64 too: float32(eb) is above eb for most eb and is refused.
    dry_below = float(dry_below)
    if not 0 <= dry_below <= float(eb):
        raise ValueError("wetdry: dry_below must be within [0, eb]")
    wet = x.astype(np.float64) > dry_below
    xm = np.where(wet, x, np.nan).astype(np.float32)
    blob, y = safe.compress(xm, eb, method, 0.0, np.inf, return_decoded=True, mask_coder=mask_coder)
    y = np.where(wet, y, np.float32(0))
    s = wet & (y == 0)
    c = np.float32(0)
    if s.any():
        deficit = float(x[wet].astype(np.float64).sum() - y[wet].astype(np.float64).sum())
        # at least the smallest wet value in S, so no wet cell decodes dry: rain
        # occurrence then matches ERA5 exactly (when dry_below = 0)
        floor = float(x[s].min())
        c = _c32(max(deficit / int(s.sum()), floor), x[s], eb)
    out = MAGIC + struct.pack("<ff", c, np.float32(dry_below)) + blob
    y = y.copy()
    y[s] = c
    # the delivered values (dry cells 0, corrected cells c) against the source
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    if not ((y64 == x64) | (np.abs(y64 - x64) <= eb)).all():
        raise RuntimeError("wetdry: a decoded value is more than eb from the source; please report")
    if return_decoded:
        return out, y
    return out


def _correction(blob):
    """The per-tile value c: the encoder writes a finite value with the sign bit clear,
    anything else is refused (a standalone blob could otherwise decode negative rain;
    the wrapper has no checksum of its own, a pack's index digest covers it)."""
    if blob[:4] != MAGIC or len(blob) < 12:
        raise ValueError("not a wetdry blob")
    c, = struct.unpack("<f", blob[4:8])
    if not np.isfinite(c) or np.signbit(c):
        raise ValueError(f"wetdry correction {c} is not a finite non-negative value")
    return c


def decompress(blob):
    c = _correction(blob)
    y = safe.decompress(blob[12:])
    wet = ~np.isnan(y)
    y = np.where(wet, y, np.float32(0)).astype(np.float32)
    y[wet & (y == 0)] = np.float32(c)
    return y


def peek(blob):
    """Header of the inner safe.py blob, plus this wrapper's own fields."""
    if blob[:4] != MAGIC:
        raise ValueError("not a wetdry blob")
    c, dry_below = struct.unpack("<ff", blob[4:12])
    return dict(safe.peek(blob[12:]), wetdry=dict(c=float(c), dry_below=float(dry_below)))


def _encode_nan_mask(nan_mask: np.ndarray, mask_coder: str = "zstd") -> tuple[int, bytes]:
    if not nan_mask.any():
        return 0, b""
    if nan_mask.shape[0] == 1 or bool(np.all(nan_mask == nan_mask[0:1])):
        return 1, safe._mask_enc(nan_mask[0:1], mask_coder)
    return 2, safe._mask_enc(nan_mask, mask_coder)


def _parse_ewd2(blob: bytes) -> tuple[float, float, int, bytes, bytes]:
    if len(blob) < _EWD2_HEAD.size or blob[:4] != MAGIC_V2:
        raise ValueError("not a wetdry v2 blob (magic EWD2)")
    _, c, dry_below, nan_mode, nan_len = _EWD2_HEAD.unpack_from(blob, 0)
    if not np.isfinite(c) or np.signbit(np.float32(c)):
        raise ValueError(f"wetdry v2 correction {c} is not a finite non-negative value")
    if not np.isfinite(dry_below) or np.signbit(np.float32(dry_below)):
        raise ValueError(f"wetdry v2 dry_below {dry_below} is not a finite non-negative value")
    if nan_mode > 2:
        raise ValueError(f"unsupported EWD2 nan_mode {nan_mode}")
    if nan_mode == 0 and nan_len != 0:
        raise ValueError("EWD2 nan_mode=0 must have nan_len=0")
    end = _EWD2_HEAD.size + nan_len
    if end > len(blob):
        raise ValueError("EWD2 nan mask truncated")
    return float(c), float(dry_below), int(nan_mode), blob[_EWD2_HEAD.size:end], blob[end:]


def _apply_ewd2_post(y: np.ndarray, c: float, nan_mode: int, nan_bytes: bytes) -> np.ndarray:
    wet = ~np.isnan(y)
    out = np.where(wet, y, np.float32(0.0)).astype(np.float32)
    out[wet & (out == 0.0)] = np.float32(c)
    if nan_mode == 1:
        m2 = safe._mask_dec(nan_bytes, (1, out.shape[1], out.shape[2]))
        out[np.broadcast_to(m2, out.shape)] = np.nan
    elif nan_mode == 2:
        m3 = safe._mask_dec(nan_bytes, out.shape)
        out[m3] = np.nan
    elif nan_mode != 0:
        raise ValueError(f"invalid EWD2 nan_mode {nan_mode}")
    return out


def _compute_correction(x: np.ndarray, y_inner: np.ndarray, wet: np.ndarray, eb: float, mass_correct: bool) -> np.float32:
    if not mass_correct:
        return np.float32(0.0)
    y_tmp = np.where(wet, y_inner, np.float32(0.0))
    s = wet & (y_tmp == 0.0)
    if not s.any():
        return np.float32(0.0)
    deficit = float(x[wet].astype(np.float64).sum() - y_tmp[wet].astype(np.float64).sum())
    floor = float(x[s].min())
    c = _c32(max(deficit / int(s.sum()), floor), x[s], eb)
    # float64 sources only: _c32's last resort, float32(min), can round away from a
    # float64 value. 0.0 always qualifies (these cells decoded to 0 within eb). A
    # float32 minimum is exact, so for float32 sources this never changes c.
    if not np.all(np.abs(np.float64(c) - x[s].astype(np.float64)) <= eb):
        c = np.float32(0.0)
    return c


def _source(x) -> np.ndarray:
    """The array the bound is promised against: float64 input stays float64 (rounding it
    to float32 first would add up to half a float32 spacing to the error, unchecked);
    everything else becomes float32, as before."""
    x = np.asarray(x)
    if x.dtype.kind == "f" and x.dtype.itemsize == 8:
        return x.astype(np.float64, copy=False)
    return np.asarray(x, np.float32)


def _verify_ewd2(x: np.ndarray, y: np.ndarray, nan_mask: np.ndarray, eb: float) -> None:
    if not np.array_equal(np.isnan(y), nan_mask):
        raise RuntimeError("wetdry v2: NaN mask mismatch")
    valid = ~nan_mask
    if valid.any():
        x64 = x[valid].astype(np.float64)
        y64 = y[valid].astype(np.float64)
        if (y64 < 0.0).any():
            raise RuntimeError("wetdry v2: decoded negative value")
        if not ((y64 == x64) | (np.abs(y64 - x64) <= eb)).all():
            raise RuntimeError("wetdry v2: a decoded value is more than eb from the source")


# Defaults of the total-preserving retry of the EWD2 writers (compress_v2 and
# compress_progressive_v2, with mass_correct).
MASS_RETRIES = 2      # at most this many halvings of the bound, per chunk
MASS_RTOL = 1e-4      # accepted error of a chunk's total, relative to the source's total
MASS_NOISE = 0.5      # and absolute, in units of eb * sqrt(number of wet points)


def _total_tolerance(x: np.ndarray, wet: np.ndarray, eb: float, rtol: float, noise: float) -> tuple[float, float]:
    """The float64 total of the source over its wet points, and the error of the decoded
    total that is accepted without a retry: `rtol` of that total or, where that is
    larger, `noise * eb * sqrt(n_wet)`. The second term is for chunks with a small
    total (a few wet points, or many points near the bound), where `rtol` of the total
    is far below what the bound can deliver: n_wet errors of either sign within eb sum
    to about eb * sqrt(n_wet / 3), while a surplus from values that all decode high
    grows with n_wet, so the term passes the first and still catches the second."""
    xw = x[wet].astype(np.float64)
    total = float(xw.sum())
    return total, max(float(rtol) * abs(total), float(noise) * float(eb) * float(np.sqrt(xw.size)))


def _total_score(y: np.ndarray, wet: np.ndarray, total: float, tol: float) -> float:
    """|decoded total - source total| over the wet points, in float64, divided by the
    accepted error: at most 1 when the total is kept. `y` is the delivered array (c
    applied): dry points are exactly 0 in it and add nothing."""
    err = abs(float(y[wet].astype(np.float64).sum()) - total)
    if tol > 0.0:
        return err / tol
    return 0.0 if err == 0.0 else float("inf")


def _retry_for_total(encode_at, eb: float, dry_below: float, retries: int, score):
    """`encode_at(bound)` encodes the chunk and returns its result; `score(result)` is
    the error of its total over the accepted error. The first result is the one at
    `eb`. While the score is above 1, encode again with half the previous bound, at
    most `retries` times, and return the result with the lowest score (the earliest,
    so the largest bound, on a tie). A halved bound is never below `dry_below`: a dry
    source value decodes to 0 and must stay within the bound the blob states."""
    best = encode_at(eb)
    if retries <= 0:
        return best
    best_score = score(best)
    bound = float(eb)
    for _ in range(int(retries)):
        if best_score <= 1.0:
            break
        bound /= 2.0
        if not (bound > 0.0 and bound >= dry_below):
            break
        res = encode_at(bound)
        sc = score(res)
        if sc < best_score:
            best, best_score = res, sc
    return best


def _check_retry_args(mass_retries, mass_rtol, mass_noise) -> int:
    retries = int(mass_retries)
    if retries < 0 or retries > 16:
        raise ValueError(f"wetdry v2: mass_retries must be within 0..16, got {mass_retries}")
    if not (np.isfinite(mass_rtol) and mass_rtol >= 0 and np.isfinite(mass_noise) and mass_noise >= 0):
        raise ValueError("wetdry v2: mass_rtol and mass_noise must be finite and not negative")
    return retries


def compress_v2(
    x,
    eb: float,
    *,
    dry_below: float = 0.0,
    mass_correct: bool = True,
    mass_retries: int = MASS_RETRIES,
    mass_rtol: float = MASS_RTOL,
    mass_noise: float = MASS_NOISE,
    encode_fn=None,
    mask_coder: str = "ctx",
    return_decoded: bool = False,
):
    """NaN-aware exact-zero / wet-dry compression (`EWD2` wrapping `E5C1`).

    Preserves NaN ocean/missing cells, exact 0.0 on dry cells (`x <= dry_below`),
    non-negativity everywhere, and optional per-chunk mass conservation (`mass_correct=True`).
    Uses context-coded wet/dry masks (`mask_coder="ctx"`) by default, cutting sparse
    flux packs (e.g. `tp`) by ~27-40% and halving progressive preview size.

    With `mass_correct`, the total is also checked after `c` is applied: `c` can only
    add, and wet values that decode non-zero lean upward, so a chunk whose values sit
    just above the bound decodes with a surplus that `c` cannot remove. When the
    decoded total (float64, wet points) is further from the source's than
    `max(mass_rtol * total, mass_noise * eb * sqrt(n_wet))`, the chunk is encoded again
    with half the bound, at most `mass_retries` times, and the attempt closest to the
    source's total is kept. The blob states the bound it was coded with, so a reader
    needs nothing new; `mass_retries=0` gives the bytes written before this check
    existed.

    float64 input is encoded and verified as float64 (by the Python encoder: the Rust
    one takes float32), so `eb` holds against the values passed in; other dtypes are
    converted to float32 first. The decoded array is float32 either way.
    """
    x = _source(x)
    nan_mask = np.isnan(x)
    valid = ~nan_mask
    if valid.any() and float(x[valid].min()) < -eb:
        raise ValueError("wetdry v2: value below -eb in the source")
    dry_below = float(dry_below)
    if not 0.0 <= dry_below <= float(eb):
        raise ValueError("wetdry v2: dry_below must be within [0, eb]")
    retries = _check_retry_args(mass_retries, mass_rtol, mass_noise) if mass_correct else 0
    wet = valid & (x.astype(np.float64) > dry_below)
    xm = np.where(wet, x, np.nan).astype(x.dtype, copy=False)
    nan_mode, nan_bytes = _encode_nan_mask(nan_mask, "zstd")

    def encode_at(bound: float):
        if encode_fn is None:
            blob, y_inner = safe.compress(xm, bound, "hier2", 0.0, np.inf, return_decoded=True, mask_coder=mask_coder)
        else:
            blob, y_inner = encode_fn(xm, bound, method="hier2", lo=0.0, hi=np.inf, return_decoded=True, mask_coder=mask_coder)
        c = _compute_correction(x, y_inner, wet, bound, mass_correct)
        out = _EWD2_HEAD.pack(MAGIC_V2, float(c), dry_below, nan_mode, len(nan_bytes)) + nan_bytes + blob
        y = _apply_ewd2_post(y_inner, float(c), nan_mode, nan_bytes)
        _verify_ewd2(x, y, nan_mask, bound)
        return out, y

    score = None
    if retries and wet.any():
        total, tol = _total_tolerance(x, wet, float(eb), mass_rtol, mass_noise)

        def score(res):
            return _total_score(res[1], wet, total, tol)
    else:
        retries = 0              # no wet point: there is no total to keep
    out, y = _retry_for_total(encode_at, float(eb), dry_below, retries, score)
    return (out, y) if return_decoded else out


def compress_progressive_v2(
    x,
    eb: float,
    *,
    coarse_stride: int = 4,
    dry_below: float = 0.0,
    mass_correct: bool = True,
    mass_retries: int = MASS_RETRIES,
    mass_rtol: float = MASS_RTOL,
    mass_noise: float = MASS_NOISE,
    encode_prog_fn=None,
    mask_coder: str = "ctx",
    return_decoded: bool = False,
):
    """NaN-aware exact-zero / wet-dry progressive compression (`EWD2` around `NVB1` + `NVD1`).
    float64 input is handled as in `compress_v2`: `eb` holds against the values passed in.

    The total-preserving retry of `compress_v2` applies to the chunk as a whole: base
    and detail are always coded with the same bound (the `NVB1` header states it for
    both). It is judged on the full-resolution total alone. The preview is a sample of
    one point in `coarse_stride**3`, not a sum; it is coded with the tighter bound too,
    and its own total moves closer to the source's as a by-product (judging on both
    totals was tried on real runoff and left the full-resolution total further off)."""
    x = _source(x)
    nan_mask = np.isnan(x)
    valid = ~nan_mask
    if valid.any() and float(x[valid].min()) < -eb:
        raise ValueError("wetdry v2: value below -eb in the source")
    dry_below = float(dry_below)
    if not 0.0 <= dry_below <= float(eb):
        raise ValueError("wetdry v2: dry_below must be within [0, eb]")
    retries = _check_retry_args(mass_retries, mass_rtol, mass_noise) if mass_correct else 0
    wet = valid & (x.astype(np.float64) > dry_below)
    xm = np.where(wet, x, np.nan).astype(x.dtype, copy=False)
    s = coarse_stride
    x_c = x[::s, ::s, ::s]
    nan_c = nan_mask[::s, ::s, ::s]
    wet_c = wet[::s, ::s, ::s]
    nm_c, nb_c = _encode_nan_mask(nan_c, "zstd")
    nm_f, nb_f = _encode_nan_mask(nan_mask, "zstd")

    def encode_at(bound: float):
        if encode_prog_fn is None:
            base_b, det_b, yc_inner, yf_inner = _prog.compress_progressive(
                xm, bound, coarse_stride=coarse_stride, lo=0.0, hi=np.inf, return_decoded=True, mask_coder=mask_coder
            )
        else:
            base_b, det_b, yc_inner, yf_inner = encode_prog_fn(
                xm, bound, coarse_stride=coarse_stride, lo=0.0, hi=np.inf, return_decoded=True, mask_coder=mask_coder
            )
        c_base = _compute_correction(x_c, yc_inner, wet_c, bound, mass_correct)
        c_full = _compute_correction(x, yf_inner, wet, bound, mass_correct)
        out_base = _EWD2_HEAD.pack(MAGIC_V2, float(c_base), dry_below, nm_c, len(nb_c)) + nb_c + base_b
        out_det = _EWD2_HEAD.pack(MAGIC_V2, float(c_full), dry_below, nm_f, len(nb_f)) + nb_f + det_b
        y_c = _apply_ewd2_post(yc_inner, float(c_base), nm_c, nb_c)
        y_f = _apply_ewd2_post(yf_inner, float(c_full), nm_f, nb_f)
        _verify_ewd2(x_c, y_c, nan_c, bound)
        _verify_ewd2(x, y_f, nan_mask, bound)
        return out_base, out_det, y_c, y_f

    score = None
    if retries and wet.any():
        total, tol = _total_tolerance(x, wet, float(eb), mass_rtol, mass_noise)

        def score(res):
            return _total_score(res[3], wet, total, tol)
    else:
        retries = 0              # no wet point: there is no total to keep
    res = _retry_for_total(encode_at, float(eb), dry_below, retries, score)
    return res if return_decoded else res[:2]


def decompress_v2(blob: bytes) -> np.ndarray:
    c, _dry_below, nan_mode, nan_bytes, inner = _parse_ewd2(blob)
    y = safe.decompress(inner)
    return _apply_ewd2_post(y, c, nan_mode, nan_bytes)


def decode_progressive_base(base_blob: bytes, *, check: bool = True) -> np.ndarray:
    if base_blob[:4] == MAGIC_V2:
        c, _dry_below, nan_mode, nan_bytes, inner = _parse_ewd2(base_blob)
        y = _prog.decode_base(inner, check=check)
        return _apply_ewd2_post(y, c, nan_mode, nan_bytes)
    return _prog.decode_base(base_blob, check=check)


def decode_progressive_full(base_blob: bytes, detail_blob: bytes, *, check: bool = True) -> np.ndarray:
    base_ewd2 = base_blob[:4] == MAGIC_V2
    det_ewd2 = detail_blob[:4] == MAGIC_V2
    if base_ewd2 != det_ewd2:
        raise ValueError("progressive base and detail must both use EWD2 or neither")
    if base_ewd2:
        _, _, _, _, inner_base = _parse_ewd2(base_blob)
        c, _dry_below, nan_mode, nan_bytes, inner_det = _parse_ewd2(detail_blob)
        y = _prog.decode_full(inner_base, inner_det, check=check)
        return _apply_ewd2_post(y, c, nan_mode, nan_bytes)
    return _prog.decode_full(base_blob, detail_blob, check=check)


def decode_any(blob):
    """Decode a tile blob of any kind (`E5C1`, `EWD1`, or `EWD2`), by its magic."""
    if blob[:4] == MAGIC:
        return decompress(blob)
    if blob[:4] == MAGIC_V2:
        return decompress_v2(blob)
    return safe.decompress(blob)


def stored_bound(blob) -> float:
    """The bound a stored blob states for itself: the `eb` in the header of an `E5C1`
    or `NVB1` blob, also inside an `EWD1` or `EWD2` wrapper. In an exact-zero pack this
    is below the pack's `bound.eb` for a chunk that was encoded again to keep its total
    (`compress_v2`). An `NVD1` detail blob states none: its base blob's applies."""
    if blob[:4] == MAGIC:
        blob = blob[12:]
    elif blob[:4] == MAGIC_V2:
        blob = _parse_ewd2(blob)[4]
    if blob[:4] == _prog.BASE_MAGIC:
        return float(_prog.unpack_base(blob)[0]["eb"])
    if blob[:4] == _prog.DETAIL_MAGIC:
        raise ValueError("an NVD1 detail blob states no bound: read it from its base blob")
    return float(safe.peek(blob)["eb"])


def peek_any(blob):
    if blob[:4] == MAGIC:
        return peek(blob)
    if blob[:4] == MAGIC_V2:
        c, dry_below, nan_mode, _, inner = _parse_ewd2(blob)
        return dict(safe.peek(inner), wetdry=dict(version=2, c=c, dry_below=dry_below, nan_mode=nan_mode))
    return safe.peek(blob)
