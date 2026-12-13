"""Safe container for our codecs. Use compress()/decompress(); the raw modules
(ctx, ctx3, hier, hier2, varbound) assume clean input and are not safe alone.

What it adds, each closing a hole found in review:
  * Exceptions: NaN stays missing; +-inf, fill values and anything larger than
    2**40 x the bound are stored exactly in a side list, so the range coder never
    sees a residual it cannot represent.
  * Physical limits (rain >= 0, cloud <= 1) hold for every decoded value: small
    excursions in the source are clamped (within the bound) and larger ones are
    stored exactly as exceptions.
  * float32 margin: output is float32, which rounds by up to half a float32 step.
    The codec runs with bound - margin, so the delivered float32 values meet the
    requested bound exactly. If the margin would eat half the bound or more, the
    bound is finer than float32 can represent there and compress() refuses.
  * Side information (missing mask, exception list, per-point bound map) is stored
    in the blob, never rebuilt from geometry, so encoder and decoder cannot differ.
  * Header with magic, version and CRC32: corruption raises instead of decoding
    silently wrong. A 64-bit digest of the decoded values: a decoder that differs
    from the encoder's (another CPU or numba version) raises too.
  * Compact binary header (about 70 bytes); a tile whose values all fit within the
    bound of one value is stored as that value ("const"), an all-missing tile as a
    flag, so empty ocean or dry tiles cost almost nothing.
  * Self-check: compress() decodes its own blob; any point outside its bound
    (float32 rounding at a power of two, say) is stored exactly. Inputs that could
    break the promise (non-finite bounds, NaN in a bound map, empty arrays,
    exceptions float32 cannot carry) are refused.

Trade-off, documented: the margin makes files a hair larger than the raw codec at
the same bound (e.g. 0.01 K at 300 K: margin 1.5e-5 K, 0.15 % of the bound).
"""
import hashlib, json, struct, zlib
import numpy as np
import pyzstd

MAGIC = b"E5C1"
VERSION = 3
VOXEL_VERSION = 4  # experimental varbound blobs with a full volume map
LIM = 2.0 ** 40


METHODS = ["", "ctx", "ctx-2d", "ctx3", "hier", "hier2", "varbound", "const"]
_HEAD = struct.Struct("<B3HdddB")       # method, shape, bound, lo, hi, number of rules


def _digest(y):
    """64-bit digest of the delivered float32 values (NaN is numpy's canonical NaN)."""
    return hashlib.blake2b(np.ascontiguousarray(y, "<f4").tobytes(), digest_size=8).digest()


def _pack(h, dig, sections):
    head = _HEAD.pack(METHODS.index(h["m"]), *h["s"], h["eb"], h["lo"], h["hi"], len(h["r"]))
    head += np.asarray(h["r"], "<f8").reshape(-1).tobytes() + dig
    body = head + b"".join(struct.pack("<I", len(x)) + x for x in sections)
    version = VOXEL_VERSION if len(sections) == 4 and sections[3].startswith(b"\0\0") else VERSION
    return MAGIC + struct.pack("<HI", version, zlib.crc32(body)) + body


def _unpack(blob):
    """Header, digest and the four sections. Malformed blobs raise ValueError, the
    same blobs the Rust and C decoders refuse (FORMAT.md section 16)."""
    if blob[:4] != MAGIC or len(blob) < 10:
        raise ValueError("not an neve blob")
    ver, crc = struct.unpack("<HI", blob[4:10])
    if ver not in (VERSION, VOXEL_VERSION):
        raise ValueError(f"unsupported blob version {ver}")
    body = blob[10:]
    if zlib.crc32(body) != crc:
        raise ValueError("checksum mismatch: blob is corrupt")
    if len(body) < _HEAD.size:
        raise ValueError("blob header truncated")
    mi, T, Y, X, eb, lo, hi, nr = _HEAD.unpack_from(body)
    i = _HEAD.size
    if len(body) < i + 24 * nr + 8:
        raise ValueError("blob rules/digest truncated")
    rules = np.frombuffer(body[i:i + 24 * nr], "<f8").reshape(-1, 3).tolist(); i += 24 * nr
    dig = body[i:i + 8]; i += 8
    secs = []
    while i < len(body):
        if i + 4 > len(body):
            raise ValueError("section length truncated")
        n = struct.unpack("<I", body[i:i + 4])[0]
        if i + 4 + n > len(body):
            raise ValueError("section truncated")
        secs.append(body[i + 4:i + 4 + n]); i += 4 + n
    if len(secs) != 4:
        raise ValueError(f"expected 4 sections, found {len(secs)}")
    if not 1 <= mi < len(METHODS):
        raise ValueError(f"unknown method index {mi}")
    if (ver == VOXEL_VERSION) != secs[3].startswith(b"\0\0") or (
            ver == VOXEL_VERSION and METHODS[mi] != "varbound"):
        raise ValueError("inconsistent voxel bound map and blob version")
    if min(T, Y, X) == 0:
        raise ValueError(f"blob shape {(T, Y, X)} is empty")
    h = dict(m=METHODS[mi], s=[T, Y, X], eb=eb, lo=lo, hi=hi, r=rules)
    return h, dig, secs


def _zstd_dec(b, cap, what):
    """Every zstd frame of b, at most cap bytes of output (no zstd bomb)."""
    d = pyzstd.EndlessZstdDecompressor()
    try:
        out = d.decompress(b, max_length=cap + 1)
    except pyzstd.ZstdError as e:                  # a corrupt frame: malformed input
        raise ValueError(f"{what}: {e}") from None
    if len(out) > cap or d.needs_input is False:
        raise ValueError(f"{what}: decompressed size exceeds {cap} bytes")
    if not d.at_frame_edge:
        raise ValueError(f"{what}: truncated zstd frame")
    return out


def _mask_enc(m, coder="zstd"):
    """Missing-value mask. b"" none missing, b"\x01" all missing, a zstd frame
    (first byte 0x28) of packbits XOR the previous frame, or with coder="ctx" (and a
    3-D mask) b"\x02" + a context-coded map (ctxmask.py), whichever is smaller."""
    if not m.any():
        return b""
    if m.all():
        return b"\x01"                     # all missing (a zstd frame is never 1 byte)
    pk = np.packbits(m.reshape(m.shape[0], -1), axis=1)
    pk[1:] ^= pk[:-1]
    z = pyzstd.compress(pk.tobytes(), 19)
    if coder == "ctx" and m.ndim == 3:
        from . import ctxmask
        c = b"\x02" + ctxmask.encode(m)
        if len(c) < len(z):
            return c
    return z


def _mask_dec(b, shape):
    if not b:
        return np.zeros(shape, bool)
    if b == b"\x01":
        return np.ones(shape, bool)
    if b[:1] == b"\x02":
        from . import ctxmask
        return ctxmask.decode(b[1:], shape)
    exact = shape[0] * ((shape[1] * shape[2] + 7) // 8)
    raw = _zstd_dec(b, 8 * exact + 4096, "mask")    # rows may be longer, not without limit
    if len(raw) % shape[0] or (len(raw) // shape[0]) * 8 < shape[1] * shape[2]:
        raise ValueError("mask: packed rows do not fit the shape")
    pk = np.frombuffer(raw, np.uint8).reshape(shape[0], -1).copy()
    for i in range(1, shape[0]):
        pk[i] ^= pk[i - 1]
    n = int(np.prod(shape[1:]))
    return np.unpackbits(pk, axis=1)[:, :n].reshape(shape).astype(bool)


def _ebmap_enc(e):
    if e is None:
        return b""
    vals, idx = np.unique(e, return_inverse=True)
    if len(vals) > 255:
        raise ValueError("bound map may hold at most 255 distinct bounds")
    header = struct.pack("<HHHH", 0, *e.shape) if e.ndim == 3 else struct.pack("<HH", *e.shape)
    return (header + struct.pack("<B", len(vals)) + vals.astype("<f8").tobytes()
            + pyzstd.compress(idx.astype(np.uint8).tobytes(), 19))


def _ebmap_dec(b, grid):
    if not b:
        return None
    volume = b.startswith(b"\0\0")
    offset = 9 if volume else 5
    if len(b) < offset:
        raise ValueError("ebmap truncated")
    shape = struct.unpack_from("<3H", b, 2) if volume else struct.unpack_from("<2H", b)
    expected = tuple(grid) if volume else tuple(grid[-2:])
    if shape != expected:
        raise ValueError(f"bound map shape {shape} != grid {expected}")
    n = b[offset - 1]
    if not n or len(b) < offset + 8 * n:
        raise ValueError("ebmap values truncated")
    vals = np.frombuffer(b, "<f8", n, offset)
    if volume and not (np.isfinite(vals).all() and (vals > 0).all()):
        raise ValueError("invalid voxel bounds")
    count = int(np.prod(shape))
    idx = np.frombuffer(_zstd_dec(b[offset + 8 * n:], count, "ebmap"), np.uint8)
    if len(idx) != count or idx.max() >= n:
        raise ValueError("ebmap indexes do not match its shape and bounds")
    return vals[idx].reshape(shape)


def _limits32(lo, hi):
    """float32 limits, meant to be rounded inward so clipping never steps outside [lo, hi].

    Under NumPy 2 the comparisons below run in float32, so no inward step is taken: the
    limits are float32(lo) and float32(hi). The limits used in production (0, 1, inf) are
    exact in float32, so this changes nothing there. Kept as is: changing it would change
    encoded bytes for other limits (FORMAT.md describes this behaviour)."""
    lo32 = np.float32(lo) if np.isfinite(lo) else np.float32(-np.inf)
    hi32 = np.float32(hi) if np.isfinite(hi) else np.float32(np.inf)
    if np.isfinite(lo) and lo32 < lo:
        lo32 = np.nextafter(lo32, np.float32(np.inf))
    if np.isfinite(hi) and hi32 > hi:
        hi32 = np.nextafter(hi32, np.float32(-np.inf))
    return lo32, hi32


def local_bounds(x, eb, rules=(), ebmap=None):
    """The bound every point of x is promised: the default bound, tightened by the
    bound map at its grid cell and by every rule whose closed interval holds its
    ORIGINAL value. Used by compress() to verify itself and by tests as the oracle."""
    b = np.full(x.shape, float(eb))
    if ebmap is not None:
        b = np.minimum(b, np.asarray(ebmap, np.float64))
    for a, c, e in rules:
        b = np.where((x >= a) & (x <= c), np.minimum(b, e), b)
    return b


def _validate(x, eb, rules, ebmap):
    if x.ndim != 3:
        raise ValueError("expected (T, Y, X)")
    if min(x.shape) == 0:
        raise ValueError(f"empty array {x.shape}")
    eb = float(eb)
    if not (np.isfinite(eb) and eb > 0):
        raise ValueError(f"bound must be finite and positive, got {eb}")
    rules = [tuple(float(v) for v in r) for r in rules]
    for a, c, e in rules:
        if np.isnan(a) or np.isnan(c) or a > c:
            raise ValueError(f"rule interval [{a}, {c}] is not ordered")
        if not (np.isfinite(e) and e > 0):
            raise ValueError(f"rule bound must be finite and positive, got {e}")
    if ebmap is not None:
        if np.ma.isMaskedArray(ebmap):
            raise TypeError("fill masked bounds with a positive tolerance first")
        ebmap = np.asarray(ebmap, np.float64)
        if ebmap.shape not in (x.shape[1:], x.shape):
            raise ValueError(f"bound map shape {ebmap.shape} must match {x.shape[1:]} or {x.shape}")
        if not (np.isfinite(ebmap).all() and (ebmap > 0).all()):
            raise ValueError("bound map must be finite and positive everywhere")
    return eb, rules, ebmap


def _const_value(v, lo, hi, e):
    """One value within e of every value in v that keeps the physical limits, or None.
    Near a limit the constant must BE the limit: a midpoint would turn a dry tile into
    drizzle everywhere (review: 1.8 M dry rain cells decoded wet on one day)."""
    vmin, vmax = float(v.min()), float(v.max())
    if np.isfinite(lo) and vmax <= lo + e:
        return lo                                 # e.g. dry within the bound: exactly 0
    if np.isfinite(hi) and vmin >= hi - e:
        return hi                                 # e.g. overcast within the bound: exactly 1
    if vmax - vmin <= 2 * e and vmin - lo > e and hi - vmax > e:
        return 0.5 * (vmin + vmax)                # well inside the limits
    return None


def compress(x, eb, method="hier2", lo=-np.inf, hi=np.inf, rules=(), ebmap=None, strict=True,
             return_decoded=False, allow_const=True, mask_coder="zstd"):
    """x: (T, Y, X) array, NaN = missing. eb: default absolute bound.
    rules: [(lo_k, hi_k, eb_k)], values in [lo_k, hi_k] within eb_k (rules only tighten).
    ebmap: optional (Y, X) or (T, Y, X) bound map (tighter of it and eb applies).
    strict=True: delivered float32 values meet the bound exactly. compress() decodes
    its own blob and stores any point that misses its bound exactly, so the promise
    holds by construction, not only by the margin arithmetic. strict=False: the codec
    uses the full bound and float32 rounding may add up to half a float32 step.
    mask_coder="ctx": code the missing-value mask with the context coder when that is
    smaller (rain's wet/dry map); readers handle either.
    Returns bytes (and the decoded float32 array if return_decoded)."""
    from . import ctx, ctx3, hier, hier2, varbound
    x = np.asarray(x, np.float64)
    eb, rules, ebmap = _validate(x, eb, rules, ebmap)
    ebm = None if ebmap is None else np.minimum(ebmap, eb)
    eb_min = min([eb] + [r[2] for r in rules] + ([float(ebm.min())] if ebm is not None else []))
    nan = np.isnan(x)
    out = ~nan & (~np.isfinite(x) | (np.abs(x) > LIM * eb_min))
    valid = ~nan & ~out
    vmax = float(np.abs(x[valid]).max()) if valid.any() else 0.0
    # Reconstructions reach up to vmax + eb, possibly past a power of two where the
    # float32 step doubles (review: 255.99 K decoding to 256.05 K), so the margin is
    # taken at the largest magnitude a reconstruction can reach.
    half_src = 0.5 * float(np.spacing(np.float32(vmax)))
    if half_src >= 0.5 * eb_min:
        raise ValueError(f"bound {eb_min:g} is finer than float32 can hold at magnitude {vmax:g} "
                         f"(float32 step {2 * half_src:g}); use a looser bound")
    half = 0.5 * float(np.spacing(np.float32(min(vmax + eb, 3.0e38))))
    if half >= 0.5 * eb_min:      # a bound this tight next to a power of two: the
        half = half_src           # self-check below stores any miss exactly
    margin = half * 1.001 + 1e-300 if strict else 0.0
    eb_e = eb - margin
    # Physical limits. ERA5 itself holds tiny excursions (rain -2e-9 m, night sunlight
    # -0.25 J/m2: packing artefacts). A value within the bound of a limit is clamped to
    # it, which keeps the bound. Larger excursions are stored exactly as exceptions,
    # so the limit holds for every other point (review: widening the limit for the
    # whole tile let dry neighbours decode negative). Real ERA5 has none at our tiers.
    # Python floats from here on: a NumPy float32 limit would make the thresholds
    # float32 arithmetic (NEP 50) and classify points near a limit differently from
    # the Rust encoder, which gets the limits as float64 (review). Same for float limits.
    lo_e, hi_e = float(lo), float(hi)
    if valid.any():
        beyond = valid & ((x < lo_e - eb_min + margin) | (x > hi_e + eb_min - margin))
        out |= beyond
        valid &= ~beyond
    if valid.any():
        # a limit the reconstruction can never reach only costs precision (review: a
        # limit at -1e17 swallowed a value of 1), so it is dropped
        if lo_e < float(x[valid].min()) - eb:
            lo_e = -np.inf
        if hi_e > float(x[valid].max()) + eb:
            hi_e = np.inf
    # exceptions are delivered as float32: refuse values float32 cannot carry
    bound = local_bounds(x, eb, rules, ebm)
    fo = out & np.isfinite(x)
    if fo.any():
        e32 = x[fo].astype(np.float32).astype(np.float64)
        if not (np.abs(e32 - x[fo]) <= bound[fo]).all():
            raise ValueError("an exceptional value is not representable in float32 within its bound")
    rules_e = [(a, c, e - margin) for a, c, e in rules]
    ebm_e = None if ebm is None else ebm - margin
    m_all = nan | out
    xc = np.where(m_all, np.nan, x)
    if rules or ebm is not None:
        method = "varbound"
    vv = x[~m_all]
    cv = _const_value(vv, lo_e, hi_e, min(eb_e, eb_min - margin)) if allow_const and vv.size else None
    if not vv.size:
        method, payload = "const", b""            # nothing to code: all missing/exceptions
    elif cv is not None:
        method = "const"                          # one value serves the whole tile
        payload = struct.pack("<d", cv)
    elif method in ("ctx", "ctx-2d"):
        q = np.rint(np.where(m_all, 0, x) / (2 * eb_e)).astype(np.int64)
        mu = m_all.astype(np.uint8)
        if method == "ctx":
            payload = ctx.encode_ints(q, mu)
        else:
            parts = [ctx.encode_ints(q[i:i + 1], mu[i:i + 1]) for i in range(q.shape[0])]
            payload = b"".join(struct.pack("<I", len(p)) + p for p in parts)
    elif method == "varbound":
        # Keep transposed volumes on the same compiled traversal as C-order grids.
        if ebm_e is not None and ebm_e.ndim == 3:
            ebm_e = np.ascontiguousarray(ebm_e)
            xc = np.ascontiguousarray(xc)
        payload = varbound.encode(xc, eb_e, lo_e, hi_e, rules_e, ebm_e)[0]
    else:
        payload = {"ctx3": ctx3, "hier": hier, "hier2": hier2}[method].encode(xc, eb_e, lo_e, hi_e)[0]
    hdr = dict(m=method, s=list(x.shape), eb=eb_e, lo=lo_e, hi=hi_e, r=rules_e)
    if method == "const" and ebm_e is not None and ebm_e.ndim == 3:
        ebm_e = None  # const already satisfies the tightest bound
    mask_b, ebm_b = _mask_enc(m_all, mask_coder), _ebmap_enc(ebm_e)

    def seal(oi):
        outl = b"" if not len(oi) else pyzstd.compress(
            np.diff(oi, prepend=0).astype("<i8").tobytes() + x.ravel()[oi].astype("<f4").tobytes(), 19)
        secs = [payload, mask_b, outl, ebm_b]
        y = _decode_unchecked(_pack(hdr, bytes(8), secs))
        return _pack(hdr, _digest(y), secs), y   # digest of what this machine decodes

    oi = np.flatnonzero(out)
    blob, y = seal(oi)
    if strict:
        # Infinities are exact exceptions. Avoid warnings from inf - inf.
        with np.errstate(invalid="ignore"):
            ok = np.abs(y.astype(np.float64) - x) <= bound
        bad = valid & ~ok
        if bad.any():                                           # rare: patch exactly
            oi = np.union1d(oi, np.flatnonzero(bad))
            blob, y = seal(oi)
            check = valid | fo
            if not (np.abs(y[check].astype(np.float64) - x[check]) <= bound[check]).all():
                raise RuntimeError("bound still broken after patching; please report")
    return (blob, y) if return_decoded else blob


def _decode_unchecked(blob):
    """What a decoder delivers for blob, digest not checked: the Rust decoder when the
    backend switch selects it (neve.backend: NEVE_BACKEND, default rust when neve_rs is
    installed), else decompress(). Both give the same float32 bits, so the blob (and
    its digest) does not depend on the choice; Rust is 1.3-1.6x faster here."""
    from . import backend
    if backend.resolve() == "rust" and (
            blob[4] != VOXEL_VERSION or getattr(backend.neve_rs(), "HAS_VOXEL_BOUNDS", False)):
        return backend.neve_rs().decode_blobs(blob, [(0, len(blob))], threads=1, check_digest=False)[0]
    return decompress(blob, check=False)


def decompress(blob, check=True):
    """Decode a blob to float32. check=True compares the result with the digest the
    encoder stored: a decoder that differs (another CPU, compiler or library version)
    raises instead of returning different values."""
    from . import ctx, ctx3, hier, hier2, varbound
    h, dig, (payload, mb, outl, eb_b) = _unpack(blob)
    shape = tuple(h["s"]); method = h["m"]; eb_e = h["eb"]
    lo, hi = h["lo"], h["hi"]
    if method != "const" and method != "ctx-2d" and len(payload) < 5:
        # range-coded payloads start with the 5 bytes the decoder primes itself with
        # (numba would index past the end); the Rust and C decoders refuse these too
        raise ValueError(f"range-coded payload of {len(payload)} bytes, shorter than its 5 priming bytes")
    if method == "const" and len(payload) not in (0, 8):
        raise ValueError("const payload must be 0 or 8 bytes")
    m_all = _mask_dec(mb, shape)
    mu = m_all.astype(np.uint8)
    if method == "const":
        y = np.full(shape, struct.unpack("<d", payload)[0] if payload else np.nan)
    elif method == "ctx":
        y = ctx.decode_ints(payload, shape, mu) * (2 * eb_e)
    elif method == "ctx-2d":
        frames, i = [], 0
        for t in range(shape[0]):
            if len(payload) - i < 4:
                raise ValueError("ctx-2d frame length truncated")
            n = struct.unpack("<I", payload[i:i + 4])[0]
            if n < 5 or i + 4 + n > len(payload):
                raise ValueError("ctx-2d frame truncated or shorter than its 5 priming bytes")
            frames.append(ctx.decode_ints(payload[i + 4:i + 4 + n], (1,) + shape[1:], mu[t:t + 1]))
            i += 4 + n
        y = np.concatenate(frames) * (2 * eb_e)
    elif method == "varbound":
        y = varbound.decode(payload, shape, mu, eb_e, lo, hi, [tuple(r) for r in h["r"]],
                            _ebmap_dec(eb_b, shape))
    else:
        y = {"ctx3": ctx3, "hier": hier, "hier2": hier2}[method].decode(payload, shape, mu, eb_e, lo, hi)
    y = y.astype(np.float32)
    lo32, hi32 = _limits32(lo, hi)
    if np.isfinite(lo32) or np.isfinite(hi32):
        np.clip(y, lo32, hi32, out=y)       # every method keeps the stored limits
    y[m_all] = np.nan
    if outl:
        raw = _zstd_dec(outl, 12 * y.size, "exceptions")   # at most one per value
        if len(raw) % 12:
            raise ValueError("outlier list length is not a multiple of 12")
        n = len(raw) // 12
        oi = np.cumsum(np.frombuffer(raw[:8 * n], "<i8"))
        if n and (oi.min() < 0 or oi.max() >= y.size):
            raise ValueError("outlier index out of range")
        y.ravel()[oi] = np.frombuffer(raw[8 * n:], "<f4")
    if check and _digest(y) != dig:
        raise ValueError("decoded values differ from what the encoder produced (decoder "
                         "mismatch: different CPU, compiler or library version?)")
    return y


def peek(blob):
    """The blob's header (method, shape, bounds, limits, rules) without decoding it."""
    return _unpack(blob)[0]
