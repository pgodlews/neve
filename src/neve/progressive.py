"""Safe two-layer progressive containers (`NVB1` base + `NVD1` detail) for hier2 and varbound.

A chunk is split cleanly at a coarse lattice stride `s` in {2, 4, 8}:
  * `NVB1` v1 (plain `hier2` or `const`) / `NVB1` v2 (adaptive `varbound` with
    value `rules` and/or 2-D/3-D `ebmap`): decodes the exact coarse sub-lattice
    `(::s, ::s, ::s)` with guaranteed local bounds, NaN mask, physical limits
    and its own 64-bit BLAKE2b digest — AND holds the warm predictor/probability
    state to refine to full resolution without re-downloading base bytes.
  * `NVD1` v1 (detail blob): resumes from the base state down to stride 1,
    patches full-resolution exceptions and verifies the exact full-chunk float32
    BLAKE2b digest.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np
import pyzstd

from . import safe


def _hier2():
    """The numba hier2 coder, imported on first use: importing this module (and wetdry,
    cloudpack) must work without numba, e.g. on Intel Macs where the Rust codec is used."""
    from . import hier2
    return hier2


def _varbound():
    """The numba varbound coder, imported on first use (see _hier2)."""
    from . import varbound
    return varbound


BASE_MAGIC = b"NVB1"
DETAIL_MAGIC = b"NVD1"
VERSION = 1
ADAPTIVE_VERSION = 2
_BASE_HEAD = struct.Struct("<BB3Hddd")  # method_id, coarse_stride, T, Y, X, eb, lo, hi


def _pack_sections(sections: list[bytes]) -> bytes:
    return b"".join(struct.pack("<I", len(s)) + s for s in sections)


def _unpack_sections(buf: bytes, offset: int, expected: int) -> list[bytes]:
    secs: list[bytes] = []
    i = offset
    while i < len(buf):
        if i + 4 > len(buf):
            raise ValueError("progressive section length truncated")
        n = struct.unpack_from("<I", buf, i)[0]
        if i + 4 + n > len(buf):
            raise ValueError("progressive section truncated")
        secs.append(buf[i + 4:i + 4 + n])
        i += 4 + n
    if len(secs) != expected:
        raise ValueError(f"expected {expected} progressive sections, found {len(secs)}")
    return secs


def _pack_base(method: str, stride: int, shape: tuple[int, int, int], eb: float, lo: float, hi: float,
               dig: bytes, sections: list[bytes], rules: list[tuple[float, float, float]] = ()) -> bytes:
    mi = safe.METHODS.index(method)
    adaptive = method == "varbound"
    if adaptive:
        ver = ADAPTIVE_VERSION
        rb = np.asarray(rules, "<f8").reshape(-1).tobytes() if rules else b""
        body = _BASE_HEAD.pack(mi, stride, *shape, eb, lo, hi) + struct.pack("<B", len(rules)) + rb + dig + _pack_sections(sections)
    else:
        ver = VERSION
        body = _BASE_HEAD.pack(mi, stride, *shape, eb, lo, hi) + dig + _pack_sections(sections)
    return BASE_MAGIC + struct.pack("<HI", ver, zlib.crc32(body)) + body


def _pack_detail(dig: bytes, sections: list[bytes]) -> bytes:
    body = dig + _pack_sections(sections)
    return DETAIL_MAGIC + struct.pack("<HI", VERSION, zlib.crc32(body)) + body


def unpack_base(blob: bytes):
    if len(blob) < 10 or blob[:4] != BASE_MAGIC:
        raise ValueError("not an NVB1 progressive base blob")
    ver, crc = struct.unpack_from("<HI", blob, 4)
    if ver not in (VERSION, ADAPTIVE_VERSION):
        raise ValueError(f"unsupported NVB1 version {ver}")
    body = blob[10:]
    if zlib.crc32(body) != crc:
        raise ValueError("checksum mismatch: NVB1 base blob is corrupt")
    if len(body) < _BASE_HEAD.size + 8:
        raise ValueError("NVB1 header truncated")
    mi, stride, t, y, x, eb, lo, hi = _BASE_HEAD.unpack_from(body, 0)
    if mi >= len(safe.METHODS):
        raise ValueError(f"unsupported NVB1 method index {mi}")
    method = safe.METHODS[mi]
    if ver == VERSION and method not in ("hier2", "const"):
        raise ValueError(f"unsupported NVB1 v1 method {method!r}")
    if ver == ADAPTIVE_VERSION and method != "varbound":
        raise ValueError(f"NVB1 v2 requires varbound, got {method!r}")
    if stride not in (2, 4, 8):
        raise ValueError(f"unsupported NVB1 coarse stride {stride}")
    if min(t, y, x) == 0:
        raise ValueError(f"empty NVB1 shape {(t, y, x)}")

    i = _BASE_HEAD.size
    rules: list[tuple[float, float, float]] = []
    if ver == ADAPTIVE_VERSION:
        if i + 1 > len(body):
            raise ValueError("NVB1 v2 rule count truncated")
        nr = body[i]
        i += 1
        if len(body) < i + 24 * nr + 8:
            raise ValueError("NVB1 v2 rules/digest truncated")
        if nr:
            rules = [tuple(r) for r in np.frombuffer(body[i:i + 24 * nr], "<f8").reshape(-1, 3).tolist()]
            i += 24 * nr
        dig = body[i:i + 8]
        secs = _unpack_sections(body, i + 8, 4)
    else:
        dig = body[i:i + 8]
        secs = _unpack_sections(body, i + 8, 3) + [b""]

    hdr = dict(m=method, stride=stride, s=(t, y, x), eb=eb, lo=lo, hi=hi, r=rules)
    return hdr, dig, secs


def unpack_detail(blob: bytes):
    if len(blob) < 10 or blob[:4] != DETAIL_MAGIC:
        raise ValueError("not an NVD1 progressive detail blob")
    ver, crc = struct.unpack_from("<HI", blob, 4)
    if ver != VERSION:
        raise ValueError(f"unsupported NVD1 version {ver}")
    body = blob[10:]
    if zlib.crc32(body) != crc:
        raise ValueError("checksum mismatch: NVD1 detail blob is corrupt")
    if len(body) < 8:
        raise ValueError("NVD1 header truncated")
    dig = body[:8]
    secs = _unpack_sections(body, 8, 2)
    return dig, secs


def _encode_exceptions(flat_values: np.ndarray, oi: np.ndarray) -> bytes:
    if not len(oi):
        return b""
    return pyzstd.compress(
        np.diff(oi, prepend=0).astype("<i8").tobytes() + flat_values[oi].astype("<f4").tobytes(),
        19,
    )


def _apply_exceptions(arr: np.ndarray, outl: bytes):
    if not outl:
        return
    raw = safe._zstd_dec(outl, 12 * arr.size, "progressive exceptions")
    if len(raw) % 12:
        raise ValueError("progressive exception list length is not a multiple of 12")
    n = len(raw) // 12
    oi = np.cumsum(np.frombuffer(raw[:8 * n], "<i8"))
    if n and (oi.min() < 0 or oi.max() >= arr.size):
        raise ValueError("progressive exception index out of range")
    arr.ravel()[oi] = np.frombuffer(raw[8 * n:], "<f4")


def _finalize_f32(y64: np.ndarray, lo: float, hi: float, mask: np.ndarray, outl: bytes) -> np.ndarray:
    y = y64.astype(np.float32)
    lo32, hi32 = safe._limits32(lo, hi)
    if np.isfinite(lo32) or np.isfinite(hi32):
        np.clip(y, lo32, hi32, out=y)
    y[mask] = np.nan
    _apply_exceptions(y, outl)
    return y


def compress_progressive(
    x,
    eb: float,
    *,
    coarse_stride: int = 4,
    lo: float = -np.inf,
    hi: float = np.inf,
    rules=(),
    ebmap=None,
    strict: bool = True,
    allow_const: bool = True,
    mask_coder: str = "zstd",
    return_decoded: bool = False,
):
    """Compress a 3-D `(T, Y, X)` chunk into verified `(base_blob, detail_blob)`.

    Supports plain `hier2` (`NVB1` v1) and adaptive `varbound` with `rules`
    and/or a 2-D/3-D `ebmap` (`NVB1` v2).
    """
    if coarse_stride not in (2, 4, 8):
        raise ValueError(f"coarse_stride must be 2, 4 or 8, got {coarse_stride}")
    x = np.asarray(x, np.float64)
    eb, rules, ebmap = safe._validate(x, eb, rules, ebmap)
    if len(rules) > 255:
        raise ValueError("at most 255 precision rules are supported")
    ebm = None if ebmap is None else np.minimum(ebmap, eb)
    eb_min = min([eb] + [r[2] for r in rules] + ([float(ebm.min())] if ebm is not None else []))

    nan = np.isnan(x)
    out = ~nan & (~np.isfinite(x) | (np.abs(x) > safe.LIM * eb_min))
    valid = ~nan & ~out
    vmax = float(np.abs(x[valid]).max()) if valid.any() else 0.0
    half_src = 0.5 * float(np.spacing(np.float32(vmax)))
    if half_src >= 0.5 * eb_min:
        raise ValueError(f"bound {eb_min:g} is finer than float32 can hold at magnitude {vmax:g}")
    half = 0.5 * float(np.spacing(np.float32(min(vmax + eb, 3.0e38))))
    if half >= 0.5 * eb_min:
        half = half_src
    margin = half * 1.001 + 1e-300 if strict else 0.0
    eb_e = eb - margin
    lo_e, hi_e = float(lo), float(hi)
    if valid.any():
        beyond = valid & ((x < lo_e - eb_min + margin) | (x > hi_e + eb_min - margin))
        out |= beyond
        valid &= ~beyond
    if valid.any():
        if lo_e < float(x[valid].min()) - eb:
            lo_e = -np.inf
        if hi_e > float(x[valid].max()) + eb:
            hi_e = np.inf

    bound = safe.local_bounds(x, eb, rules, ebm)
    bound_c = bound[::coarse_stride, ::coarse_stride, ::coarse_stride]
    fo = out & np.isfinite(x)
    if fo.any():
        e32 = x[fo].astype(np.float32).astype(np.float64)
        if not (np.abs(e32 - x[fo]) <= bound[fo]).all():
            raise ValueError("an exceptional value is not representable in float32 within its bound")

    rules_e = [(a, c, e - margin) for a, c, e in rules]
    ebm_e = None if ebm is None else ebm - margin
    m_all = nan | out
    xc = np.where(m_all, np.nan, x)
    vv = x[~m_all]
    cv = safe._const_value(vv, lo_e, hi_e, min(eb_e, eb_min - margin)) if allow_const and vv.size else None

    if not vv.size:
        method, base_pay, det_pay = "const", b"", b""
        ebm_store, rules_store = None, []
    elif cv is not None:
        method, base_pay, det_pay = "const", struct.pack("<d", cv), b""
        ebm_store, rules_store = None, []
    elif rules or ebm is not None:
        method = "varbound"
        if ebm_e is not None and ebm_e.ndim == 3:
            ebm_e = np.ascontiguousarray(ebm_e)
            xc = np.ascontiguousarray(xc)
        base_pay, det_pay, _ = _varbound().encode_progressive(
            xc, eb_e, lo_e, hi_e, rules_e, ebm_e, coarse_stride=coarse_stride
        )
        ebm_store, rules_store = ebm_e, rules_e
    else:
        method = "hier2"
        base_pay, det_pay, _ = _hier2().encode_progressive(xc, eb_e, lo_e, hi_e, coarse_stride=coarse_stride)
        ebm_store, rules_store = None, []

    mask_b = safe._mask_enc(m_all, mask_coder)
    ebm_b = safe._ebmap_enc(ebm_store)
    x_coarse = np.ascontiguousarray(x[::coarse_stride, ::coarse_stride, ::coarse_stride])
    x_full_flat = x.ravel()
    x_coarse_flat = x_coarse.ravel()
    valid_coarse = valid[::coarse_stride, ::coarse_stride, ::coarse_stride]
    fo_coarse = fo[::coarse_stride, ::coarse_stride, ::coarse_stride]

    def seal(oi_full: np.ndarray, oi_coarse: np.ndarray):
        outl_c = _encode_exceptions(x_coarse_flat, oi_coarse)
        outl_f = _encode_exceptions(x_full_flat, oi_full)
        base_secs = [base_pay, mask_b, outl_c, ebm_b] if method == "varbound" else [base_pay, mask_b, outl_c]
        tmp_base = _pack_base(method, coarse_stride, x.shape, eb_e, lo_e, hi_e, bytes(8), base_secs, rules_store)
        tmp_det = _pack_detail(bytes(8), [det_pay, outl_f])
        y_coarse, state = decode_base(tmp_base, check=False, return_state=True)
        y_full = decode_full(tmp_base, tmp_det, state=state, check=False)
        base_blob = _pack_base(
            method, coarse_stride, x.shape, eb_e, lo_e, hi_e, safe._digest(y_coarse), base_secs, rules_store
        )
        det_blob = _pack_detail(safe._digest(y_full), [det_pay, outl_f])
        return base_blob, det_blob, y_coarse, y_full

    oi_full = np.flatnonzero(out)
    oi_coarse = np.flatnonzero(out[::coarse_stride, ::coarse_stride, ::coarse_stride])
    base_blob, det_blob, y_coarse, y_full = seal(oi_full, oi_coarse)

    if strict:
        with np.errstate(invalid="ignore"):
            bad_f = valid & ~(np.abs(y_full.astype(np.float64) - x) <= bound)
            bad_c = valid_coarse & ~(np.abs(y_coarse.astype(np.float64) - x_coarse) <= bound_c)
        if bad_f.any() or bad_c.any():
            oi_full = np.union1d(oi_full, np.flatnonzero(bad_f))
            oi_coarse = np.union1d(oi_coarse, np.flatnonzero(bad_c))
            base_blob, det_blob, y_coarse, y_full = seal(oi_full, oi_coarse)
            chk_f = valid | fo
            chk_c = valid_coarse | fo_coarse
            if not (np.abs(y_full[chk_f].astype(np.float64) - x[chk_f]) <= bound[chk_f]).all():
                raise RuntimeError("progressive full bound broken after patching")
            if not (np.abs(y_coarse[chk_c].astype(np.float64) - x_coarse[chk_c]) <= bound_c[chk_c]).all():
                raise RuntimeError("progressive coarse bound broken after patching")

    if return_decoded:
        return base_blob, det_blob, y_coarse, y_full
    return base_blob, det_blob


def decode_base(base_blob: bytes, *, check: bool = True, return_state: bool = False):
    """Decode only the coarse preview from an `NVB1` (v1 or v2) blob."""
    h, dig, (base_pay, mask_b, outl_c, eb_b) = unpack_base(base_blob)
    shape = h["s"]
    stride = h["stride"]
    m_all = safe._mask_dec(mask_b, shape)
    m_coarse = m_all[::stride, ::stride, ::stride]
    if h["m"] == "const":
        if len(base_pay) not in (0, 8):
            raise ValueError("const NVB1 payload must be 0 or 8 bytes")
        val = struct.unpack("<d", base_pay)[0] if base_pay else np.nan
        y64_coarse = np.full(m_coarse.shape, val, dtype=np.float64)
        state = ("const", val, m_all, h)
    elif h["m"] == "varbound":
        if len(base_pay) < 5:
            raise ValueError("NVB1 varbound range payload shorter than 5 priming bytes")
        ebm = safe._ebmap_dec(eb_b, shape)
        st = _varbound().decode_progressive_base(
            base_pay, shape, m_all.astype(np.uint8), h["eb"], h["lo"], h["hi"],
            h["r"], ebm, coarse_stride=stride,
        )
        y64_coarse = st[0][::stride, ::stride, ::stride]
        state = ("varbound", st, m_all, h)
    else:
        if len(base_pay) < 5:
            raise ValueError("NVB1 range payload shorter than 5 priming bytes")
        st = _hier2().decode_progressive_base(
            base_pay, shape, m_all.astype(np.uint8), h["eb"], h["lo"], h["hi"], coarse_stride=stride
        )
        y64_coarse = st[0][::stride, ::stride, ::stride]
        state = ("hier2", st, m_all, h)
    y_coarse = _finalize_f32(y64_coarse, h["lo"], h["hi"], m_coarse, outl_c)
    if check and safe._digest(y_coarse) != dig:
        raise ValueError("NVB1 coarse preview digest mismatch")
    return (y_coarse, state) if return_state else y_coarse


def decode_full(base_blob: bytes, detail_blob: bytes, *, state=None, check: bool = True) -> np.ndarray:
    """Decode full resolution by combining `NVB1` base and `NVD1` detail."""
    if state is None:
        _, state = decode_base(base_blob, check=check, return_state=True)
    kind, inner, m_all, h = state
    full_dig, (det_pay, outl_f) = unpack_detail(detail_blob)
    if kind == "const":
        y64 = np.full(h["s"], inner, dtype=np.float64)
    elif kind == "varbound":
        if len(det_pay) < 5:
            raise ValueError("NVD1 range payload shorter than 5 priming bytes")
        y64 = _varbound().decode_progressive_detail(
            det_pay, inner, m_all.astype(np.uint8), h["eb"], h["lo"], h["hi"], coarse_stride=h["stride"]
        )
    else:
        if len(det_pay) < 5:
            raise ValueError("NVD1 range payload shorter than 5 priming bytes")
        y64 = _hier2().decode_progressive_detail(
            det_pay, inner, m_all.astype(np.uint8), h["eb"], h["lo"], h["hi"], coarse_stride=h["stride"]
        )
    y_full = _finalize_f32(y64, h["lo"], h["hi"], m_all, outl_f)
    if check and safe._digest(y_full) != full_dig:
        raise ValueError("NVD1 full reconstruction digest mismatch")
    return y_full
