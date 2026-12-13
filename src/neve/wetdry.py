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

from . import safe

MAGIC = b"EWD1"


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


def decode_any(blob):
    """Decode a tile blob of either kind (safe.py or wetdry), by its magic."""
    return decompress(blob) if blob[:4] == MAGIC else safe.decompress(blob)


def peek_any(blob):
    return peek(blob) if blob[:4] == MAGIC else safe.peek(blob)
