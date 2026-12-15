"""The Rust encoder (neve_rs, rust/neve-encode) behind the same calls as the Python one.

Blobs are byte-identical to neve.safe.compress / neve.wetdry.compress /
neve.build.encode_day: the Rust encoder runs the same traversal as the Rust decoder
(one generic implementation), follows the Python float64 arithmetic step by step and
writes the same zstd bytes as pyzstd (checked on golden payloads by
neve.backend.zstd_problem, not by version string). Tests: tests/test_rust_encoder.py.

Selected with NEVE_ENCODER=rust (neve.backend.encoder); build.encode_day then calls
encode_day() below. Cases the Rust encoder does not implement (value rules, bound
maps, the ctx/ctx3 codecs, float64 input) go to the Python encoder; encode_day takes
float32 only (build.encode_day sends anything else to the Python encoder).
"""
import os

import numpy as np

from . import backend


def _rs():
    backend._require_rust_encoder()
    return backend.neve_rs()


def _threads():
    # build.build_month runs one process per variable-day, so one thread each by default
    return int(os.environ.get("NEVE_ENCODE_THREADS", "1"))


def _verify():
    # 1 (default): decode every new blob again with the Rust decoder, digest checked, as
    # the Python encoder's self-check does. 0: trust the encoder's own reconstruction
    # (the same traversal code as the decoder); the bound is still checked on it.
    return os.environ.get("NEVE_ENCODE_VERIFY", "1").strip() not in ("0", "false", "no")


def encode_day(var, x, tiers, threads=None, verify=None):
    """build.encode_day(var, x, tiers) with the Rust encoder: same return value.
    threads: NEVE_ENCODE_THREADS (default 1); verify: NEVE_ENCODE_VERIFY (default on)."""
    from . import build
    from .tiers import TIERS
    if not isinstance(x, np.ndarray) or x.dtype != np.float32:
        # the Python encoder keeps float64 input as float64 (it rounds the
        # reconstruction, not the source); converting here would change the bytes
        raise TypeError(f"rust_encode.encode_day takes float32 input, got "
                        f"{getattr(x, 'dtype', type(x).__name__)}; use the Python encoder")
    tiers = [int(t) for t in tiers]           # an iterator would be empty the second time
    x = np.ascontiguousarray(x)
    lo, hi = build.limits(var)
    res = _rs().encode_day(x, [(t, float(TIERS[var][t])) for t in tiers],
                           wetdry=var in build.WETDRY, lo=float(lo), hi=float(hi), method=build.CODEC,
                           verify=_verify() if verify is None else verify,
                           threads=threads or _threads(),
                           dry_below=float(build.DRY_BELOW) if var in build.WETDRY else 0.0)
    return {t: res[t] for t in tiers}


def _plain(x, rules, ebmap):
    return (not rules and ebmap is None and isinstance(x, np.ndarray) and x.dtype == np.float32
            and x.ndim == 3 and x.size > 0)


def compress(x, eb, method="hier2", lo=-np.inf, hi=np.inf, rules=(), ebmap=None, strict=True,
             return_decoded=False, allow_const=True, mask_coder="zstd"):
    """neve.safe.compress with the Rust encoder where it applies (float32 input, method
    hier2 or hier, no rules or bound map), else the Python encoder. Same bytes."""
    if _plain(x, rules, ebmap) and method in ("hier2", "hier") and mask_coder in ("zstd", "ctx"):
        b, y = _rs().encode_safe(np.ascontiguousarray(x), float(eb), method, float(lo), float(hi),
                                 strict, allow_const, mask_coder)
        return (b, y) if return_decoded else b
    from . import safe
    return safe.compress(x, eb, method, lo, hi, rules, ebmap, strict, return_decoded, allow_const, mask_coder)


def wetdry_compress(x, eb, method="hier2", dry_below=0.0, return_decoded=False, mask_coder="ctx"):
    """neve.wetdry.compress with the Rust encoder (methods hier2, hier), else Python."""
    if _plain(x, (), None) and method in ("hier2", "hier") and mask_coder in ("zstd", "ctx"):
        b, y = _rs().encode_wetdry(np.ascontiguousarray(x), float(eb), method, float(dry_below), mask_coder)
        return (b, y) if return_decoded else b
    from . import wetdry
    return wetdry.compress(x, eb, method, dry_below, return_decoded, mask_coder)


def compress_progressive(x, eb, *, coarse_stride=4, lo=-np.inf, hi=np.inf, rules=(), ebmap=None,
                         strict=True, return_decoded=False, allow_const=True, mask_coder="zstd"):
    """neve.progressive.compress_progressive in native Rust when plain float32, else Python/Numba."""
    if _plain(x, rules, ebmap) and mask_coder in ("zstd", "ctx"):
        enc = getattr(_rs(), "encode_progressive", None)
        if enc is not None:
            bb, db, yc, yf = enc(
                np.ascontiguousarray(x), float(eb), int(coarse_stride),
                float(lo), float(hi), strict, allow_const, mask_coder, _verify(),
            )
            return (bb, db, yc, yf) if return_decoded else (bb, db)
    from . import progressive
    return progressive.compress_progressive(
        x, eb, coarse_stride=coarse_stride, lo=lo, hi=hi, rules=rules, ebmap=ebmap,
        strict=strict, return_decoded=return_decoded, allow_const=allow_const, mask_coder=mask_coder,
    )
