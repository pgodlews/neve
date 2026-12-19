"""Generic 2-D / 3-D cloud-native indexed pack format (`NVPK` v1).

Generalizes Névé's ERA5 month pack (`E5CM`) to arbitrary 2-D and 3-D scientific
grids with any chunk grid, pick-and-mix precision (uniform absolute `eb`,
pointwise relative `rtol`, value `rules`, 2-D/3-D `ebmap`, physical limits,
native NaN masks) and HTTP Range-friendly storage layouts.

Binary layout (little-endian):

    offset    size   field
    0         4      magic = b"NVPK"
    4         2      u16 version = 1
    6         4      u32 header_len (L)
    10        4      u32 index_len  (B)
    14        32     SHA-256(header_bytes + index_bytes)
    46        L      header: canonical UTF-8 JSON (sort_keys, compact)
    46+L      B      index: (u64 offset, u64 length, i64 digest) per chunk
                     in logical row-major (it, iy, ix) order; 24 bytes/entry
    46+L+B    ...    chunk blobs (E5C1, or EWD2 / NVB1 / NVD1: see CLOUD_PACK.md) laid
                     out contiguously in `header["order"]`

Readers refuse header_len + index_len above MAX_HEAD_INDEX (256 MiB), an unknown
`bound.mode` or `dtype`, and chunk byte ranges that leave the file.

There is no trailing whole-file CRC: every chunk carries its own E5C1 CRC32 and
decoded-value digest, and the index binds each chunk to its exact (it, iy, ix)
position and array shape via an 8-byte BLAKE2b digest. Opening a remote pack
takes one HTTP Range GET (up to HEAD_READ = 192 KiB), and reading any sub-box
fetches only the touched chunks, coalesced into minimal HTTP Range requests.
"""
from __future__ import annotations

import bisect
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import operator
import os
import struct
import threading
import time
from typing import Any

import numpy as np

from . import _relative, backend as _backend, pack as _e5pack, progressive as _prog, safe, wetdry as _wetdry

MAGIC = b"NVPK"
VERSION = 1
FORMAT = "nvpk-1"
PREAMBLE = struct.Struct("<4sHII32s")  # 46 bytes
INDEX_DTYPE = np.dtype([("offset", "<u8"), ("length", "<u8"), ("digest", "<i8")])
PROG_INDEX_DTYPE = np.dtype([
    ("base_offset", "<u8"), ("base_length", "<u8"), ("base_digest", "<i8"),
    ("detail_offset", "<u8"), ("detail_length", "<u8"), ("detail_digest", "<i8"),
])
HEAD_READ = _e5pack.HEAD_READ
MERGE_GAP = _e5pack.MERGE_GAP
MAX_REQUEST = _e5pack.MAX_REQUEST
ORDERS = ("spatial-major", "axis0-major", "morton")
_MAX_CHUNK_DIM = 65535
_MAX_CHUNK_VALUES = 1 << 28
# Readers refuse a preamble whose header_len + index_len exceeds this (CLOUD_PACK.md,
# section 1): the two lengths are not covered by any checksum, so a damaged or hostile
# preamble could otherwise ask for up to 8 GiB before the SHA-256 is checked.
MAX_HEAD_INDEX = 256 << 20
BOUND_MODES = ("abs", "adaptive", "rel")
DTYPES = ("float32",)
_MAX_DIM = 0xFFFFFFFF  # shape, chunk and grid values are u32 in the chunk digest tag


def _morton3(z: int, y: int, x: int) -> int:
    """Interleave bits of three non-negative integers (3-D Z-order key)."""
    out = 0
    bit = 0
    while (z | y | x) >> bit:
        out |= ((x >> bit) & 1) << (3 * bit)
        out |= ((y >> bit) & 1) << (3 * bit + 1)
        out |= ((z >> bit) & 1) << (3 * bit + 2)
        bit += 1
    return out


def chunk_coords_in_order(grid: tuple[int, int, int], order: str) -> list[tuple[int, int, int]]:
    """Return all `(it, iy, ix)` chunk coordinates in the requested physical order."""
    nt, ny, nx = grid
    if order == "spatial-major":
        return [(it, iy, ix) for iy in range(ny) for ix in range(nx) for it in range(nt)]
    if order == "axis0-major":
        return [(it, iy, ix) for it in range(nt) for iy in range(ny) for ix in range(nx)]
    if order == "morton":
        coords = [(it, iy, ix) for it in range(nt) for iy in range(ny) for ix in range(nx)]
        coords.sort(key=lambda c: _morton3(*c))
        return coords
    raise ValueError(f"order must be one of {ORDERS}, got {order!r}")


def chunk_digest(
    shape3: tuple[int, int, int],
    coord: tuple[int, int, int],
    blob: bytes,
    *,
    band: bytes = b"NVPK1",
) -> int:
    """Position- and shape-bound 64-bit BLAKE2b digest (signed int64) for one chunk."""
    tag = band + struct.pack("<6I", *shape3, *coord)
    return int.from_bytes(hashlib.blake2b(tag + blob, digest_size=8).digest(), "little", signed=True)


def _chunk_bounds(n: int, c: int, idx: int) -> tuple[int, int]:
    start = idx * c
    return start, min(n, start + c)


def _normalize_chunks(shape3: tuple[int, int, int], rank: int, chunks) -> tuple[int, int, int]:
    t, y, x = shape3
    if chunks is None or chunks == "auto":
        # Aim for chunks small enough for targeted range reads (~16k-131k values)
        # while retaining cross-plane continuity along axis 0 when 3-D.
        ct = 1 if rank == 2 else min(t, 16)
        target_spatial = max(64, int(math.sqrt(65536 / max(1, ct))))
        # Round spatial chunk to a multiple of 16 (hier2 anchor stride) when smaller than axis
        def _pick(dim: int, target: int) -> int:
            if dim <= target:
                return dim
            return max(16, min(dim, ((target + 8) // 16) * 16))
        cy = _pick(y, target_spatial)
        cx = _pick(x, target_spatial)
        return (ct, cy, cx)
    chunks = tuple(operator.index(c) for c in chunks)
    if rank == 2:
        if len(chunks) == 2:
            chunks = (1, chunks[0], chunks[1])
        elif len(chunks) != 3 or chunks[0] != 1:
            raise ValueError(f"2-D array requires (cy, cx) chunks, got {chunks}")
    elif len(chunks) != 3:
        raise ValueError(f"3-D array requires (ct, cy, cx) chunks, got {chunks}")
    ct, cy, cx = chunks
    if min(ct, cy, cx) < 1:
        raise ValueError(f"chunk dimensions must be positive, got {chunks}")
    ct, cy, cx = min(ct, t), min(cy, y), min(cx, x)
    if max(ct, cy, cx) > _MAX_CHUNK_DIM or ct * cy * cx > _MAX_CHUNK_VALUES:
        raise ValueError(f"chunk shape {(ct, cy, cx)} exceeds E5C1 limits")
    return (ct, cy, cx)


def _normalize_selector(shape: tuple[int, ...], key) -> tuple[list[slice], list[int]]:
    """Parse NumPy-like indexing into per-axis slices plus integer-squeezed axes.

    Supports slices (with step == 1), integers, Ellipsis, and None is rejected.
    """
    ndim = len(shape)
    if not isinstance(key, tuple):
        key = (key,)
    expanded: list[Any] = []
    seen_ellipsis = False
    for item in key:
        if item is Ellipsis:
            if seen_ellipsis:
                raise IndexError("an index can only have a single ellipsis ('...')")
            seen_ellipsis = True
            missing = ndim - (len(key) - 1)
            if missing < 0:
                raise IndexError("too many indices for array")
            expanded.extend([slice(None)] * missing)
        elif item is None:
            raise IndexError("newaxis indexing is not supported on CloudPack")
        else:
            expanded.append(item)
    if len(expanded) > ndim:
        raise IndexError(f"too many indices for array: expected at most {ndim}, got {len(expanded)}")
    while len(expanded) < ndim:
        expanded.append(slice(None))

    slices: list[slice] = []
    squeezed: list[int] = []
    for axis, (item, dim) in enumerate(zip(expanded, shape)):
        if isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
            idx = operator.index(item)
            if idx < 0:
                idx += dim
            if not 0 <= idx < dim:
                raise IndexError(f"index {item} is out of bounds for axis {axis} with size {dim}")
            slices.append(slice(idx, idx + 1))
            squeezed.append(axis)
        elif isinstance(item, slice):
            start, stop, step = item.indices(dim)
            if step != 1:
                raise ValueError(f"slice step must be 1 for CloudPack reads, got {step} on axis {axis}")
            slices.append(slice(start, stop))
        else:
            raise TypeError(f"unsupported index type {type(item).__name__} on axis {axis}")
    return slices, squeezed


def _encode_chunk_blob(
    sub: np.ndarray,
    *,
    eb: float,
    lo: float,
    hi: float,
    rules: list[tuple[float, float, float]],
    ebmap: np.ndarray | None,
    encode_fn,
    rel_params: tuple[float, bool, float] | None,
    exact_zero_params: tuple[float, bool, dict[str, Any]] | None = None,
) -> bytes:
    if rel_params is not None:
        rtol, signed, offset = rel_params
        log_sub, log_eb = _relative.encode_log(sub, rtol, signed, offset)
        blob, decoded_log = encode_fn(
            log_sub, log_eb, method="hier2", lo=-np.inf, hi=np.inf,
            rules=(), ebmap=None, return_decoded=True,
        )
        restored = _relative.decode_log(decoded_log, signed, offset)
        _relative.verify_relative(sub, restored, rtol)
        return blob
    if exact_zero_params is not None:
        dry_below, mass_correct, retry = exact_zero_params
        return _wetdry.compress_v2(
            sub, eb, dry_below=dry_below, mass_correct=mass_correct, encode_fn=encode_fn, **retry,
        )
    return encode_fn(sub, eb, method="hier2", lo=lo, hi=hi, rules=rules, ebmap=ebmap)


def _encode_progressive_chunk(
    sub: np.ndarray,
    *,
    eb: float,
    lo: float,
    hi: float,
    rules: list[tuple[float, float, float]],
    ebmap: np.ndarray | None,
    stride: int,
    encode_prog_fn,
    rel_params: tuple[float, bool, float] | None,
    exact_zero_params: tuple[float, bool, dict[str, Any]] | None = None,
) -> tuple[bytes, bytes]:
    if rel_params is not None:
        rtol, signed, offset = rel_params
        log_sub, log_eb = _relative.encode_log(sub, rtol, signed, offset)
        base_b, det_b, dec_c, dec_f = encode_prog_fn(
            log_sub, log_eb, coarse_stride=stride, lo=-np.inf, hi=np.inf,
            rules=(), ebmap=None, return_decoded=True,
        )
        _relative.verify_relative(sub[::stride, ::stride, ::stride], _relative.decode_log(dec_c, signed, offset), rtol)
        _relative.verify_relative(sub, _relative.decode_log(dec_f, signed, offset), rtol)
        return base_b, det_b
    if exact_zero_params is not None:
        dry_below, mass_correct, retry = exact_zero_params
        return _wetdry.compress_progressive_v2(
            sub, eb, coarse_stride=stride, dry_below=dry_below, mass_correct=mass_correct,
            encode_prog_fn=encode_prog_fn, **retry,
        )
    return encode_prog_fn(sub, eb, coarse_stride=stride, lo=lo, hi=hi, rules=rules, ebmap=ebmap)


def write_pack(
    path,
    x,
    eb: float | None = None,
    *,
    rtol: float | None = None,
    chunks="auto",
    order: str | None = None,
    base_order: str | None = None,
    progressive: int | None = None,
    sparse_nan: bool = True,
    exact_zero: bool = False,
    dry_below: float = 0.0,
    mass_correct: bool = True,
    mass_retries: int = _wetdry.MASS_RETRIES,
    mass_rtol: float = _wetdry.MASS_RTOL,
    mass_noise: float = _wetdry.MASS_NOISE,
    rules=(),
    ebmap=None,
    lo: float = -np.inf,
    hi: float = np.inf,
    axes=None,
    attrs: dict[str, Any] | None = None,
    encoder: str | None = None,
    threads: int = 1,
    verify: bool = True,
    geo=None,
) -> dict[str, Any]:
    """Compress a 2-D or 3-D array into a generic cloud-native `NVPK` pack file.

    Supply either `eb` (absolute error bound, optionally refined with `rules`
    and/or a 2-D or 3-D `ebmap`) or `rtol` (pointwise relative error bound).
    Pass `progressive=4` (or `2`/`8`) to emit a two-band progressive pack
    (contiguous coarse base band + contiguous detail band) enabling 1-GET
    coarse previews and zero-redownload zoom refinement.

    With `exact_zero` and `mass_correct`, a chunk whose decoded total is further from
    the source's than `max(mass_rtol * total, mass_noise * eb * sqrt(n_wet))` is
    encoded again with half the bound, at most `mass_retries` times
    (`neve.wetdry.compress_v2`). Such a chunk is within a tighter bound than the pack
    states; readers need nothing new. `mass_retries=0` turns this off.

    `geo` (a `neve.geo.Grid`) says where the last two axes lie on the ground; it is stored
    as `attrs["geo"]` and gives the opened pack `pack.geo` (CLOUD_PACK.md, section 9).
    """
    if geo is not None:
        if tuple(int(v) for v in geo.shape) != tuple(np.shape(x)[-2:]):
            raise ValueError(f"geo shape {tuple(geo.shape)} does not match the array's last two axes {np.shape(x)[-2:]}")
        if geo.levels is not None and (np.ndim(x) != 3 or len(geo.levels) != np.shape(x)[0]):
            raise ValueError("geo levels must match axis 0 of a 3-D array")
        attrs = {**(attrs or {}), "geo": geo.to_attrs()}
    if np.ma.isMaskedArray(x):
        raise TypeError("fill masked values with NaN before writing a pack")
    arr = np.asarray(x)
    if arr.ndim not in (2, 3) or arr.dtype.kind != "f" or arr.dtype.itemsize > 8:
        raise TypeError("expected a 2-D or 3-D float16, float32 or float64 array")
    if min(arr.shape) == 0:
        raise ValueError(f"empty array {arr.shape}")
    rank = arr.ndim
    shape_logical = list(arr.shape)
    arr3 = arr[None] if rank == 2 else arr
    shape3 = tuple(int(d) for d in arr3.shape)

    if order is None:
        order = "axis0-major" if rank == 2 else "spatial-major"
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
    if base_order is not None and base_order not in ORDERS:
        raise ValueError(f"base_order must be one of {ORDERS}, got {base_order!r}")
    base_order_eff = order if base_order is None else base_order
    if progressive is not None:
        progressive = operator.index(progressive)
        if progressive not in (2, 4, 8):
            raise ValueError(f"progressive stride must be 2, 4 or 8, got {progressive}")

    if rtol is not None:
        if eb is not None or len(rules) or ebmap is not None or lo != -np.inf or hi != np.inf or exact_zero:
            raise ValueError("rtol cannot be combined with eb, rules, ebmap, lo, hi or exact_zero")
        rtol_f, signed, offset = _relative.forward_params(arr3, rtol)
        rel_params = (rtol_f, signed, offset)
        exact_zero_params = None
        eb_val = 0.0
        rules_list: list[tuple[float, float, float]] = []
        ebmap_arr = None
        bound_meta: dict[str, Any] = {
            "mode": "rel",
            "rtol": rtol_f,
            "signed": signed,
            "log_offset": offset,
        }
        codec_name = "hier2"
    else:
        if eb is None:
            raise TypeError("provide either eb or rtol")
        if not float(lo) < float(hi):
            raise ValueError("lo must be less than hi")
        eb_val, rules_list, ebmap_arr = safe._validate(arr3, eb, rules, ebmap)
        if len(rules_list) > 255:
            raise ValueError("at most 255 precision rules are supported")
        rel_params = None
        if exact_zero:
            if rules_list or ebmap_arr is not None:
                raise ValueError("exact_zero cannot be combined with rules or ebmap")
            if float(lo) > 0.0:
                raise ValueError("exact_zero requires lo <= 0.0")
            if np.isfinite(hi):
                # the EWD2 wrapper has no upper limit: a finite hi would be recorded in
                # the header but never applied to the values
                raise ValueError("exact_zero cannot be combined with hi")
            lo = 0.0
            _wetdry._check_retry_args(mass_retries, mass_rtol, mass_noise)
            exact_zero_params = (
                float(dry_below), bool(mass_correct),
                dict(mass_retries=int(mass_retries), mass_rtol=float(mass_rtol), mass_noise=float(mass_noise)),
            )
        else:
            exact_zero_params = None
        adaptive = bool(rules_list) or ebmap_arr is not None
        bound_meta = {
            "mode": "adaptive" if adaptive else "abs",
            "eb": eb_val,
            "lo": float(lo) if np.isfinite(lo) else None,
            "hi": float(hi) if np.isfinite(hi) else None,
            "rules": [list(r) for r in rules_list],
            "has_ebmap": ebmap_arr is not None,
            "ebmap_ndim": int(ebmap_arr.ndim) if ebmap_arr is not None else 0,
        }
        if exact_zero_params is not None:
            bound_meta["exact_zero"] = {
                "dry_below": float(dry_below),
                "mass_correct": bool(mass_correct),
            }
        codec_name = "varbound" if adaptive else ("ewd2+hier2" if exact_zero else "hier2")

    chunks3 = _normalize_chunks(shape3, rank, chunks)
    if progressive is not None:
        for axis_idx, (dim, c) in enumerate(zip(shape3, chunks3)):
            if rank == 2 and axis_idx == 0:
                continue
            if c < dim and c % progressive != 0:
                raise ValueError(
                    f"progressive={progressive} requires non-full chunk dimension {c} (axis {axis_idx}) "
                    f"to be a multiple of {progressive} for seamless global lattice alignment"
                )
    grid = tuple((d + c - 1) // c for d, c in zip(shape3, chunks3))
    nt, ny, nx = grid

    if axes is None:
        axes_list = ["y", "x"] if rank == 2 else ["t", "y", "x"]
    else:
        axes_list = [str(a) for a in axes]
        if len(axes_list) != rank:
            raise ValueError(f"axes length {len(axes_list)} != rank {rank}")

    if arr3.dtype.itemsize <= 4:
        arr3 = arr3.astype(np.float32, copy=False)

    enc_name = _backend.encoder(encoder)
    if enc_name == "rust":
        from . import rust_encode
        encode_fn = rust_encode.compress
        encode_prog_fn = rust_encode.compress_progressive
        can_parallel = (
            rel_params is not None
            or (not rules_list and ebmap_arr is None and arr3.dtype == np.float32)
        )
    else:
        encode_fn = safe.compress
        encode_prog_fn = _prog.compress_progressive
        can_parallel = False

    n_threads = max(1, operator.index(threads))
    if not can_parallel:
        n_threads = 1

    phys_coords = chunk_coords_in_order(grid, order)

    if progressive is not None:
        def _encode_prog_one(coord: tuple[int, int, int]) -> tuple[tuple[int, int, int], bytes, bytes]:
            it, iy, ix = coord
            t0, t1 = _chunk_bounds(shape3[0], chunks3[0], it)
            y0, y1 = _chunk_bounds(shape3[1], chunks3[1], iy)
            x0, x1 = _chunk_bounds(shape3[2], chunks3[2], ix)
            sub = np.ascontiguousarray(arr3[t0:t1, y0:y1, x0:x1])
            if sparse_nan and np.isnan(sub).all():
                return coord, b"", b""
            sub_map = None
            if ebmap_arr is not None:
                if ebmap_arr.ndim == 3:
                    sub_map = np.ascontiguousarray(ebmap_arr[t0:t1, y0:y1, x0:x1])
                    if sub_map.shape[0] == 1 or np.all(sub_map == sub_map[0]):
                        sub_map = sub_map[0]
                else:
                    sub_map = np.ascontiguousarray(ebmap_arr[y0:y1, x0:x1])
            base_b, det_b = _encode_progressive_chunk(
                sub, eb=eb_val, lo=float(lo), hi=float(hi),
                rules=rules_list, ebmap=sub_map, stride=progressive,
                encode_prog_fn=encode_prog_fn, rel_params=rel_params,
                exact_zero_params=exact_zero_params,
            )
            return coord, base_b, det_b

        if n_threads > 1 and len(phys_coords) > 1:
            with ThreadPoolExecutor(max_workers=min(n_threads, len(phys_coords))) as pool:
                encoded_prog = list(pool.map(_encode_prog_one, phys_coords))
        else:
            encoded_prog = [_encode_prog_one(c) for c in phys_coords]

        base_phys = chunk_coords_in_order(grid, base_order_eff)
        blob_by_coord = {coord: (base_b, det_b) for coord, base_b, det_b in encoded_prog}

        index = np.zeros((nt, ny, nx), dtype=PROG_INDEX_DTYPE)
        base_bytes = sum(len(b) for _, b, _ in encoded_prog)
        base_off = 0
        det_off = base_bytes
        empty_chunks = 0
        for coord in base_phys:
            base_b, _ = blob_by_coord[coord]
            if not base_b:
                empty_chunks += 1
                index[coord]["base_offset"] = base_off
                index[coord]["base_length"] = 0
                index[coord]["base_digest"] = 0
            else:
                index[coord]["base_offset"] = base_off
                index[coord]["base_length"] = len(base_b)
                index[coord]["base_digest"] = chunk_digest(shape3, coord, base_b, band=b"NVPKB")
                base_off += len(base_b)
        for coord in phys_coords:
            _, det_b = blob_by_coord[coord]
            if not det_b:
                index[coord]["detail_offset"] = det_off
                index[coord]["detail_length"] = 0
                index[coord]["detail_digest"] = 0
            else:
                index[coord]["detail_offset"] = det_off
                index[coord]["detail_length"] = len(det_b)
                index[coord]["detail_digest"] = chunk_digest(shape3, coord, det_b, band=b"NVPKD")
                det_off += len(det_b)
        payload_bytes = det_off
        detail_bytes = det_off - base_bytes
        prog_hdr: dict[str, Any] = {"stride": progressive}
        if base_order_eff != order:
            prog_hdr["base_order"] = base_order_eff
        header = {
            "format": FORMAT,
            "version": VERSION,
            "rank": rank,
            "shape": shape_logical,
            "chunks": list(chunks3[1:] if rank == 2 else chunks3),
            "grid": list(grid),
            "order": order,
            "axes": axes_list,
            "dtype": "float32",
            "codec": codec_name,
            "bound": bound_meta,
            "progressive": prog_hdr,
            "sparse_nan_chunks": empty_chunks,
            "attrs": dict(attrs) if attrs else {},
        }
        hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ib = index.tobytes()
        preamble = PREAMBLE.pack(MAGIC, VERSION, len(hb), len(ib), hashlib.sha256(hb + ib).digest())
        path_str = os.fspath(path)
        tmp = f"{path_str}.tmp"
        with open(tmp, "wb") as f:
            f.write(preamble)
            f.write(hb)
            f.write(ib)
            for coord in base_phys:
                base_b = blob_by_coord[coord][0]
                if base_b:
                    f.write(base_b)
            for coord in phys_coords:
                det_b = blob_by_coord[coord][1]
                if det_b:
                    f.write(det_b)
    else:
        def _encode_one(coord: tuple[int, int, int]) -> tuple[tuple[int, int, int], bytes]:
            it, iy, ix = coord
            t0, t1 = _chunk_bounds(shape3[0], chunks3[0], it)
            y0, y1 = _chunk_bounds(shape3[1], chunks3[1], iy)
            x0, x1 = _chunk_bounds(shape3[2], chunks3[2], ix)
            sub = np.ascontiguousarray(arr3[t0:t1, y0:y1, x0:x1])
            if sparse_nan and np.isnan(sub).all():
                return coord, b""
            sub_map = None
            if ebmap_arr is not None:
                if ebmap_arr.ndim == 3:
                    sub_map = np.ascontiguousarray(ebmap_arr[t0:t1, y0:y1, x0:x1])
                    if sub_map.shape[0] == 1 or np.all(sub_map == sub_map[0]):
                        sub_map = sub_map[0]
                else:
                    sub_map = np.ascontiguousarray(ebmap_arr[y0:y1, x0:x1])
            blob = _encode_chunk_blob(
                sub, eb=eb_val, lo=float(lo), hi=float(hi),
                rules=rules_list, ebmap=sub_map, encode_fn=encode_fn, rel_params=rel_params,
                exact_zero_params=exact_zero_params,
            )
            return coord, blob

        if n_threads > 1 and len(phys_coords) > 1:
            with ThreadPoolExecutor(max_workers=min(n_threads, len(phys_coords))) as pool:
                encoded = list(pool.map(_encode_one, phys_coords))
        else:
            encoded = [_encode_one(c) for c in phys_coords]

        index = np.zeros((nt, ny, nx), dtype=INDEX_DTYPE)
        off = 0
        empty_chunks = 0
        for (it, iy, ix), blob in encoded:
            n = len(blob)
            if n == 0:
                empty_chunks += 1
                index[it, iy, ix] = (off, 0, 0)
            else:
                index[it, iy, ix] = (off, n, chunk_digest(shape3, (it, iy, ix), blob))
                off += n
        payload_bytes = off
        base_bytes = 0
        detail_bytes = 0

        header = {
            "format": FORMAT,
            "version": VERSION,
            "rank": rank,
            "shape": shape_logical,
            "chunks": list(chunks3[1:] if rank == 2 else chunks3),
            "grid": list(grid),
            "order": order,
            "axes": axes_list,
            "dtype": "float32",
            "codec": codec_name,
            "bound": bound_meta,
            "sparse_nan_chunks": empty_chunks,
            "attrs": dict(attrs) if attrs else {},
        }
        hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ib = index.tobytes()
        preamble = PREAMBLE.pack(MAGIC, VERSION, len(hb), len(ib), hashlib.sha256(hb + ib).digest())

        path_str = os.fspath(path)
        tmp = f"{path_str}.tmp"
        with open(tmp, "wb") as f:
            f.write(preamble)
            f.write(hb)
            f.write(ib)
            for _, blob in encoded:
                if blob:
                    f.write(blob)

    try:
        if verify:
            with CloudPack(tmp) as p:
                p.verify()
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    os.replace(tmp, path_str)

    total_bytes = len(preamble) + len(hb) + len(ib) + payload_bytes
    raw_bytes = int(np.prod(shape3)) * 4
    summary = {
        "path": path_str,
        "format": FORMAT,
        "shape": tuple(shape_logical),
        "chunks": tuple(chunks3[1:] if rank == 2 else chunks3),
        "grid": grid,
        "order": order,
        "n_chunks": len(phys_coords),
        "empty_chunks": empty_chunks,
        "populated_chunks": len(phys_coords) - empty_chunks,
        "header_index_bytes": len(preamble) + len(hb) + len(ib),
        "payload_bytes": payload_bytes,
        "total_bytes": total_bytes,
        "raw_bytes": raw_bytes,
        "ratio": raw_bytes / total_bytes if total_bytes else 0.0,
        "bpv": 8.0 * total_bytes / int(np.prod(shape3)),
    }
    if progressive is not None:
        summary["progressive_stride"] = progressive
        summary["base_bytes"] = base_bytes
        summary["detail_bytes"] = detail_bytes
        summary["preview_fraction"] = base_bytes / total_bytes if total_bytes else 0.0
    return summary


class CloudPack:
    """Read a generic `NVPK` pack from a local path or remote URL (HTTP/S3/R2/HF).

    Opens with one `HEAD_READ` (192 KiB) request. Slicing fetches only the
    touched chunks, coalesced into minimal HTTP Range requests (`merge_ranges`),
    verifies every chunk's position-bound BLAKE2b digest, and decodes chunks in
    parallel via Rust `neve_rs` (falling back cleanly to Numba for v4 voxel maps
    if the installed extension predates v4).
    """

    def __init__(self, src, *, backend: str | None = None, size: int | None = None):
        """`size`, the file's length in bytes if already known (a catalogue records it),
        saves the HEAD request a remote open would otherwise make."""
        self.src = src
        self.backend = _backend.resolve(backend)
        self._lock = threading.Lock()
        self.local = _e5pack._local_file(src) is not None
        fs, path = _e5pack.url_to_fs(src)
        if size is not None and not self.local and "http" in getattr(fs, "protocol", ()):
            self.f = fs.open(path, "rb", cache_type="none", size=int(size))
        else:
            self.f = fs.open(path, "rb", cache_type="none")
        self._ranged = None if self.local else getattr(self.f, "_fetch_range", None)
        size = getattr(self.f, "size", None)
        self._size: int | None = int(size) if isinstance(size, (int, np.integer)) and size >= 0 else None
        try:
            self._open()
        except BaseException:
            self.close()
            raise

    def _open(self):
        src = self.src
        t0 = time.perf_counter()
        with self._lock:
            self.f.seek(0)
            first = self.f.read(HEAD_READ)
        _e5pack._note("read", bytes=len(first), requests=1, seconds=time.perf_counter() - t0, local=self.local)

        if len(first) < PREAMBLE.size:
            raise ValueError(f"{src}: truncated NVPK preamble")
        magic, ver, hl, il, expected_sha = PREAMBLE.unpack_from(first, 0)
        if magic != MAGIC:
            raise ValueError(f"{src}: not an NVPK cloud pack (magic {magic!r})")
        if ver != VERSION:
            raise ValueError(f"{src}: unsupported NVPK version {ver}")

        if hl + il > MAX_HEAD_INDEX:
            raise ValueError(
                f"{src}: NVPK header_len + index_len is {hl + il} bytes, above the "
                f"{MAX_HEAD_INDEX}-byte limit (corrupt preamble?)"
            )
        head_end = PREAMBLE.size + hl
        idx_end = head_end + il
        if len(first) >= idx_end:
            hb = first[PREAMBLE.size:head_end]
            ib = first[head_end:idx_end]
        elif len(first) >= head_end:
            hb = first[PREAMBLE.size:head_end]
            ib = self._read(head_end, il)
        else:
            rest = self._read(PREAMBLE.size, hl + il)
            hb, ib = rest[:hl], rest[hl:]

        if hashlib.sha256(hb + ib).digest() != expected_sha:
            raise ValueError(f"{src}: header/index SHA-256 mismatch")

        self.data0 = idx_end
        self._base_cache: dict[tuple[int, int, int], bytes] = {}
        self._rs_pack = None
        # Everything below reads the header JSON, which a damaged or hostile file
        # controls: any failure is reported as one kind of error.
        try:
            self._parse_header(hb, ib)
        except ValueError as e:  # includes json.JSONDecodeError and UnicodeDecodeError
            if str(e).startswith(f"{src}: "):
                raise
            raise ValueError(f"{src}: malformed NVPK header ({e})") from e
        except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError, RecursionError) as e:
            raise ValueError(f"{src}: malformed NVPK header ({type(e).__name__}: {e})") from e

    def _parse_header(self, hb: bytes, ib: bytes):
        src = self.src

        def dims(key: str, n: int) -> tuple[int, ...]:
            v = header[key]
            if not isinstance(v, list) or len(v) != n or not all(type(d) is int and 1 <= d <= _MAX_DIM for d in v):
                raise ValueError(f"{src}: header {key!r} must be {n} integers in 1..2^32-1, got {repr(v)[:80]}")
            return tuple(v)

        header = json.loads(hb)
        if not isinstance(header, dict):
            raise ValueError(f"{src}: NVPK header is not a JSON object")
        self.header: dict[str, Any] = header
        if header.get("format") != FORMAT or header.get("version") != VERSION:
            raise ValueError(f"{src}: invalid NVPK header metadata")
        rank = header["rank"]
        if type(rank) is not int or rank not in (2, 3):
            raise ValueError(f"{src}: unsupported rank {rank!r}")
        self.rank = rank
        dtype = header.get("dtype")
        if dtype not in DTYPES:
            raise ValueError(f"{src}: unsupported dtype {dtype!r} (this reader knows {DTYPES})")
        self.shape = dims("shape", rank)
        self._shape3 = (1, *self.shape) if rank == 2 else self.shape
        self.chunks = dims("chunks", rank)
        self._chunks3 = (1, *self.chunks) if rank == 2 else self.chunks
        self.grid = dims("grid", 3)
        self.order = header["order"]
        if self.order not in ORDERS:
            raise ValueError(f"{src}: unknown storage order {self.order!r}")
        expected_grid = tuple((d + c - 1) // c for d, c in zip(self._shape3, self._chunks3))
        if self.grid != expected_grid:
            raise ValueError(f"{src}: grid {self.grid} does not match shape/chunks {expected_grid}")
        n_chunks = math.prod(self.grid)
        prog_meta = header.get("progressive")
        if prog_meta is not None:
            stride = prog_meta["stride"]
            if type(stride) is not int or stride not in (2, 4, 8):
                raise ValueError(f"{src}: unsupported progressive stride {stride!r}")
            for d, c in zip(self._shape3, self._chunks3):
                if c < d and c % stride:
                    raise ValueError(f"{src}: chunk dimension {c} is not a multiple of the progressive stride {stride}")
            self.progressive_stride: int | None = stride
            self.base_order: str = prog_meta.get("base_order", self.order)
            if self.base_order not in ORDERS:
                raise ValueError(f"{src}: unknown progressive base_order {self.base_order!r}")
            idx_dtype = PROG_INDEX_DTYPE
        else:
            self.progressive_stride = None
            self.base_order = self.order
            idx_dtype = INDEX_DTYPE

        if len(ib) != n_chunks * idx_dtype.itemsize:
            raise ValueError(f"{src}: index length {len(ib)} != {n_chunks * idx_dtype.itemsize}")

        axes = header.get("axes", ["y", "x"] if rank == 2 else ["t", "y", "x"])
        if not isinstance(axes, list) or len(axes) != rank or not all(isinstance(a, str) for a in axes):
            raise ValueError(f"{src}: header 'axes' must be {rank} strings")
        self.axes = tuple(axes)
        self.bound = dict(header["bound"])
        mode = self.bound.get("mode")
        if mode not in BOUND_MODES:
            # an unknown mode may transform the stored values (as "rel" does): decoding
            # it as an absolute bound would return wrong numbers without any error
            raise ValueError(f"{src}: unknown bound.mode {mode!r} (this reader knows {BOUND_MODES})")
        if mode == "rel":
            if type(self.bound["signed"]) is not bool or not math.isfinite(float(self.bound["log_offset"])):
                raise ValueError(f"{src}: invalid relative-bound parameters")
        self.attrs = dict(header.get("attrs", {}))
        self.index = np.frombuffer(ib, dtype=idx_dtype).reshape(self.grid)

    @property
    def _rs(self):
        """Native Rust `neve_rs.CloudPack` for local files when available."""
        if self.backend != "rust" or self._rs_pack is False or self.bound.get("mode") == "rel":
            return None  # the native reader refuses relative-bound packs (no inverse transform)
        if self._rs_pack is None:
            path = _e5pack._local_file(self.src)
            cls = getattr(_backend.neve_rs(), "CloudPack", None) if path else None
            self._rs_pack = cls(path) if cls is not None else False
        return self._rs_pack or None

    @property
    def preview_shape(self) -> tuple[int, ...] | None:
        """Shape of the full coarse preview array, or None for non-progressive packs."""
        s = self.progressive_stride
        if s is None:
            return None
        if self.rank == 2:
            return tuple((d + s - 1) // s for d in self.shape)
        return tuple((d + s - 1) // s for d in self.shape)

    def close(self):
        if getattr(self, "f", None) is not None:
            self.f.close()
            self.f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _check_range(self, start: int, end: int):
        """Refuse a byte range the file cannot hold before reading or allocating for it."""
        if start < 0 or end < start or (self._size is not None and end > self._size):
            raise ValueError(
                f"{self.src}: truncated or corrupt (bytes {start}..{end} are outside the "
                f"{'?' if self._size is None else self._size}-byte file)"
            )

    def _read(self, off: int, n: int) -> bytes:
        t0 = time.perf_counter()
        self._check_range(off, off + n)
        try:
            if self._ranged is not None:
                b = self._ranged(off, off + n)
            else:
                with self._lock:
                    self.f.seek(off)
                    b = self.f.read(n)
        except (OverflowError, MemoryError) as e:  # a length no file has, size unknown
            raise ValueError(f"{self.src}: cannot read {n} bytes at {off} ({type(e).__name__})") from e
        _e5pack._note("read", bytes=len(b), requests=1, seconds=time.perf_counter() - t0, local=self.local)
        if len(b) != n:
            raise ValueError(f"{self.src}: truncated (wanted {n} bytes at {off}, got {len(b)})")
        return b

    def _fetch(
        self,
        ranges: list[tuple[int, int]],
        *,
        merge_gap: int | None = None,
        max_request: int | None = None,
    ) -> list[memoryview]:
        if not ranges:
            return []
        for a, b in ranges:
            self._check_range(a, b)
        reqs = _e5pack.merge_ranges(ranges, gap=merge_gap, max_request=max_request)
        if len(reqs) > 1 and self._ranged is not None:
            got = list(_e5pack._fetch_pool().map(lambda r: self._read(r[0], r[1] - r[0]), reqs))
        else:
            got = [self._read(a, b - a) for a, b in reqs]
        starts = [a for a, _ in reqs]
        views = [memoryview(g) for g in got]
        out: list[memoryview] = []
        for a, b in ranges:
            k = bisect.bisect_right(starts, a) - 1
            out.append(views[k][a - starts[k]:b - starts[k]])
        return out

    def _touched_chunks(self, slices3: list[slice]) -> list[tuple[int, int, int]]:
        ranges = []
        for s, c, g in zip(slices3, self._chunks3, self.grid):
            if s.start >= s.stop:
                return []
            c0 = s.start // c
            c1 = min(g - 1, (s.stop - 1) // c)
            ranges.append(range(c0, c1 + 1))
        return [(it, iy, ix) for it in ranges[0] for iy in ranges[1] for ix in ranges[2]]

    def preview_plan(
        self,
        key=slice(None),
        *,
        merge_gap: int = MERGE_GAP,
        max_request: int = MAX_REQUEST,
    ) -> dict[str, Any]:
        """Estimate the wire cost of fetching a coarse preview for `key` (base band only)."""
        if self.progressive_stride is None:
            raise ValueError(f"{self.src}: not a progressive pack")
        slices, _ = _normalize_selector(self.shape, key)
        slices3 = [slice(0, 1), *slices] if self.rank == 2 else slices
        coords = self._touched_chunks(slices3)
        non_empty = [c for c in coords if int(self.index[c]["base_length"]) > 0]
        chunk_ranges = [
            (
                self.data0 + int(self.index[c]["base_offset"]),
                self.data0 + int(self.index[c]["base_offset"]) + int(self.index[c]["base_length"]),
            )
            for c in non_empty
        ]
        reqs = _e5pack.merge_ranges(chunk_ranges, gap=merge_gap, max_request=max_request) if chunk_ranges else []
        return {
            "chunks_touched": len(non_empty),
            "empty_chunks_skipped": len(coords) - len(non_empty),
            "total_chunks": int(self.index.size),
            "http_requests": len(reqs),
            "chunk_bytes": sum(b - a for a, b in chunk_ranges),
            "wire_bytes": sum(b - a for a, b in reqs),
            "stride": self.progressive_stride,
        }

    def query_plan(
        self,
        key=slice(None),
        *,
        merge_gap: int = MERGE_GAP,
        max_request: int = MAX_REQUEST,
    ) -> dict[str, Any]:
        """Estimate the exact wire cost of a full-resolution slice without fetching data."""
        slices, squeezed = _normalize_selector(self.shape, key)
        slices3 = [slice(0, 1), *slices] if self.rank == 2 else slices
        coords = self._touched_chunks(slices3)
        cached_base = 0
        chunk_ranges: list[tuple[int, int]] = []
        non_empty: list[tuple[int, int, int]] = []
        if self.progressive_stride is None:
            for c in coords:
                length = int(self.index[c]["length"])
                if length == 0:
                    continue
                non_empty.append(c)
                off = int(self.index[c]["offset"])
                chunk_ranges.append((self.data0 + off, self.data0 + off + length))
        else:
            for c in coords:
                bl = int(self.index[c]["base_length"])
                if bl == 0:
                    continue
                non_empty.append(c)
                if c in self._base_cache:
                    cached_base += 1
                else:
                    bo = int(self.index[c]["base_offset"])
                    chunk_ranges.append((self.data0 + bo, self.data0 + bo + bl))
                do = int(self.index[c]["detail_offset"])
                dl = int(self.index[c]["detail_length"])
                chunk_ranges.append((self.data0 + do, self.data0 + do + dl))
        reqs = _e5pack.merge_ranges(chunk_ranges, gap=merge_gap, max_request=max_request) if chunk_ranges else []
        useful_bytes = sum(b - a for a, b in chunk_ranges)
        wire_bytes = sum(b - a for a, b in reqs)
        requested_values = math.prod(s.stop - s.start for s in slices3)
        decoded_values = 0
        for it, iy, ix in non_empty:
            t0, t1 = _chunk_bounds(self._shape3[0], self._chunks3[0], it)
            y0, y1 = _chunk_bounds(self._shape3[1], self._chunks3[1], iy)
            x0, x1 = _chunk_bounds(self._shape3[2], self._chunks3[2], ix)
            decoded_values += (t1 - t0) * (y1 - y0) * (x1 - x0)
        plan = {
            "chunks_touched": len(non_empty),
            "empty_chunks_skipped": len(coords) - len(non_empty),
            "total_chunks": int(self.index.size),
            "http_requests": len(reqs),
            "chunk_bytes": useful_bytes,
            "wire_bytes": wire_bytes,
            "requested_raw_bytes": requested_values * 4,
            "decoded_raw_bytes": decoded_values * 4,
            "value_amplification": (decoded_values / requested_values) if requested_values else 0.0,
            "out_shape": tuple(
                s.stop - s.start for i, s in enumerate(slices) if i not in squeezed
            ),
        }
        if self.progressive_stride is not None:
            plan["cached_base_chunks"] = cached_base
        return plan

    def _decode_blobs(self, blobs: list[bytes], threads: int | None) -> list[np.ndarray]:
        t0 = time.perf_counter()
        use_rust = self.backend == "rust"
        if use_rust and not getattr(_backend.neve_rs(), "HAS_VOXEL_BOUNDS", False):
            if any(len(b) >= 6 and b[4] == safe.VOXEL_VERSION for b in blobs):
                use_rust = False
        if use_rust and blobs:
            spans = []
            off = 0
            for b in blobs:
                spans.append((off, len(b)))
                off += len(b)
            arrs = _backend.neve_rs().decode_blobs(b"".join(blobs), spans, threads)
        else:
            arrs = [_wetdry.decode_any(b) for b in blobs]
        _e5pack._note("decode", blobs=len(blobs), seconds=time.perf_counter() - t0)
        if self.bound.get("mode") == "rel":
            signed = bool(self.bound["signed"])
            offset = float(self.bound["log_offset"])
            arrs = [_relative.decode_log(a, signed, offset) for a in arrs]
        return arrs

    def _decode_progressive_bases(self, base_blobs: list[bytes], threads: int | None) -> list[np.ndarray]:
        t0 = time.perf_counter()
        fn = getattr(_backend.neve_rs(), "decode_progressive_bases", None) if self.backend == "rust" else None
        if fn is not None and base_blobs:
            arrs = fn(base_blobs, threads)
        else:
            arrs = [_wetdry.decode_progressive_base(b) for b in base_blobs]
        _e5pack._note("decode", blobs=len(base_blobs), seconds=time.perf_counter() - t0)
        if self.bound.get("mode") == "rel":
            signed = bool(self.bound["signed"])
            offset = float(self.bound["log_offset"])
            arrs = [_relative.decode_log(a, signed, offset) for a in arrs]
        return arrs

    def _decode_progressive_full(
        self,
        pairs: list[tuple[bytes, bytes]],
        threads: int | None,
    ) -> list[np.ndarray]:
        t0 = time.perf_counter()
        fn = getattr(_backend.neve_rs(), "decode_progressive_full", None) if self.backend == "rust" else None
        if fn is not None and pairs:
            arrs = fn(pairs, threads)
        else:
            arrs = [_wetdry.decode_progressive_full(b, d) for b, d in pairs]
        _e5pack._note("decode", blobs=len(pairs), seconds=time.perf_counter() - t0)
        if self.bound.get("mode") == "rel":
            signed = bool(self.bound["signed"])
            offset = float(self.bound["log_offset"])
            arrs = [_relative.decode_log(a, signed, offset) for a in arrs]
        return arrs

    def read_preview(
        self,
        key=slice(None),
        *,
        cache_base: bool = True,
        threads: int | None = None,
        merge_gap: int = MERGE_GAP,
        max_request: int = MAX_REQUEST,
    ) -> np.ndarray:
        """Read only the coarse base layer for `key` (global lattice `::stride`).

        When `cache_base=True` (default), verified base blobs are cached on this
        `CloudPack` instance so a subsequent `read()` over any zoomed sub-cube
        fetches ONLY detail bytes with zero redundant base re-downloads.
        """
        stride = self.progressive_stride
        if stride is None:
            raise ValueError(f"{self.src}: not a progressive pack")
        slices, squeezed = _normalize_selector(self.shape, key)
        slices3 = [slice(0, 1), *slices] if self.rank == 2 else slices

        # Coarse global lattice indices inside each requested axis slice: k*stride in [start, stop)
        c_starts = [(s.start + stride - 1) // stride for s in slices3]
        c_stops = [(s.stop + stride - 1) // stride for s in slices3]
        if self.rank == 2:
            c_starts[0], c_stops[0] = 0, 1
        out_shape3 = tuple(max(0, b - a) for a, b in zip(c_starts, c_stops))
        out = np.full(out_shape3, np.nan, dtype=np.float32)
        if 0 in out_shape3:
            return self._finalize_shape(out, squeezed)

        coords = [c for c in self._touched_chunks(slices3) if int(self.index[c]["base_length"]) > 0]
        if not coords:
            return self._finalize_shape(out, squeezed)
        missing_coords = [c for c in coords if c not in self._base_cache]
        if missing_coords:
            ranges = [
                (
                    self.data0 + int(self.index[c]["base_offset"]),
                    self.data0 + int(self.index[c]["base_offset"]) + int(self.index[c]["base_length"]),
                )
                for c in missing_coords
            ]
            fetched = [bytes(v) for v in self._fetch(ranges, merge_gap=merge_gap, max_request=max_request)]
            for coord, blob in zip(missing_coords, fetched):
                if chunk_digest(self._shape3, coord, blob, band=b"NVPKB") != int(self.index[coord]["base_digest"]):
                    raise ValueError(f"{self.src}: progressive base chunk {coord} digest mismatch")
                if cache_base:
                    self._base_cache[coord] = blob
            fetched_map = dict(zip(missing_coords, fetched))
        else:
            fetched_map = {}

        base_blobs = [self._base_cache[c] if c in self._base_cache else fetched_map[c] for c in coords]
        decoded = self._decode_progressive_bases(base_blobs, threads)
        for coord, arr in zip(coords, decoded):
            it, iy, ix = coord
            t0, t1 = _chunk_bounds(self._shape3[0], self._chunks3[0], it)
            y0, y1 = _chunk_bounds(self._shape3[1], self._chunks3[1], iy)
            x0, x1 = _chunk_bounds(self._shape3[2], self._chunks3[2], ix)
            expected_shape = tuple(-(-(b - a) // stride) for a, b in ((t0, t1), (y0, y1), (x0, x1)))
            if arr.shape != expected_shape:
                raise ValueError(f"{self.src}: base chunk {coord} decoded shape {arr.shape} != {expected_shape}")
            ct0 = 0 if self.rank == 2 else t0 // stride
            ct1 = 1 if self.rank == 2 else ct0 + arr.shape[0]
            cy0 = y0 // stride
            cy1 = cy0 + arr.shape[1]
            cx0 = x0 // stride
            cx1 = cx0 + arr.shape[2]
            ot0, ot1 = max(ct0, c_starts[0]), min(ct1, c_stops[0])
            oy0, oy1 = max(cy0, c_starts[1]), min(cy1, c_stops[1])
            ox0, ox1 = max(cx0, c_starts[2]), min(cx1, c_stops[2])
            if ot0 < ot1 and oy0 < oy1 and ox0 < ox1:
                out[ot0 - c_starts[0]:ot1 - c_starts[0],
                    oy0 - c_starts[1]:oy1 - c_starts[1],
                    ox0 - c_starts[2]:ox1 - c_starts[2]] = arr[ot0 - ct0:ot1 - ct0,
                                                               oy0 - cy0:oy1 - cy0,
                                                               ox0 - cx0:ox1 - cx0]
        return self._finalize_shape(out, squeezed)

    def read(
        self,
        key=slice(None),
        *,
        threads: int | None = None,
        merge_gap: int = MERGE_GAP,
        max_request: int = MAX_REQUEST,
    ) -> np.ndarray:
        """Read and decode the requested slice/box, fetching only touched chunks."""
        slices, squeezed = _normalize_selector(self.shape, key)
        slices3 = [slice(0, 1), *slices] if self.rank == 2 else slices
        out_shape3 = tuple(s.stop - s.start for s in slices3)
        if 0 in out_shape3:
            return self._finalize_shape(np.empty(out_shape3, dtype=np.float32), squeezed)

        rs = self._rs
        if rs is not None:
            t0 = time.perf_counter()
            out3 = rs.read_slice(
                (slices3[0].start, slices3[0].stop),
                (slices3[1].start, slices3[1].stop),
                (slices3[2].start, slices3[2].stop),
                threads,
            )
            _e5pack._note("decode", blobs=len(self._touched_chunks(slices3)), seconds=time.perf_counter() - t0)
            return self._finalize_shape(out3, squeezed)

        out = np.full(out_shape3, np.nan, dtype=np.float32)
        all_coords = self._touched_chunks(slices3)
        if self.progressive_stride is None:
            coords = [c for c in all_coords if int(self.index[c]["length"]) > 0]
        else:
            coords = [c for c in all_coords if int(self.index[c]["base_length"]) > 0]
        if not coords:
            return self._finalize_shape(out, squeezed)

        if self.progressive_stride is None:
            ranges = [
                (
                    self.data0 + int(self.index[c]["offset"]),
                    self.data0 + int(self.index[c]["offset"]) + int(self.index[c]["length"]),
                )
                for c in coords
            ]
            blobs = [bytes(v) for v in self._fetch(ranges, merge_gap=merge_gap, max_request=max_request)]
            for coord, blob in zip(coords, blobs):
                expected_dig = int(self.index[coord]["digest"])
                if chunk_digest(self._shape3, coord, blob) != expected_dig:
                    raise ValueError(f"{self.src}: chunk {coord} digest mismatch")
            decoded = self._decode_blobs(blobs, threads)
        else:
            # Reuse cached base blobs; fetch only missing base + needed detail blobs in one coalesced pass
            fetch_tags: list[tuple[str, tuple[int, int, int]]] = []
            ranges = []
            for c in coords:
                if c not in self._base_cache:
                    bo = int(self.index[c]["base_offset"])
                    bl = int(self.index[c]["base_length"])
                    fetch_tags.append(("base", c))
                    ranges.append((self.data0 + bo, self.data0 + bo + bl))
                do = int(self.index[c]["detail_offset"])
                dl = int(self.index[c]["detail_length"])
                fetch_tags.append(("detail", c))
                ranges.append((self.data0 + do, self.data0 + do + dl))
            fetched = [bytes(v) for v in self._fetch(ranges, merge_gap=merge_gap, max_request=max_request)]
            det_map: dict[tuple[int, int, int], bytes] = {}
            base_map: dict[tuple[int, int, int], bytes] = {}
            for (kind, coord), blob in zip(fetch_tags, fetched):
                if kind == "base":
                    if chunk_digest(self._shape3, coord, blob, band=b"NVPKB") != int(self.index[coord]["base_digest"]):
                        raise ValueError(f"{self.src}: progressive base chunk {coord} digest mismatch")
                    base_map[coord] = blob
                else:
                    if chunk_digest(self._shape3, coord, blob, band=b"NVPKD") != int(self.index[coord]["detail_digest"]):
                        raise ValueError(f"{self.src}: progressive detail chunk {coord} digest mismatch")
                    det_map[coord] = blob
            pairs = [
                (self._base_cache[c] if c in self._base_cache else base_map[c], det_map[c])
                for c in coords
            ]
            decoded = self._decode_progressive_full(pairs, threads)

        st, sy, sx = slices3
        for coord, arr in zip(coords, decoded):
            it, iy, ix = coord
            t0, t1 = _chunk_bounds(self._shape3[0], self._chunks3[0], it)
            y0, y1 = _chunk_bounds(self._shape3[1], self._chunks3[1], iy)
            x0, x1 = _chunk_bounds(self._shape3[2], self._chunks3[2], ix)
            expected_shape = (t1 - t0, y1 - y0, x1 - x0)
            if arr.shape != expected_shape:
                raise ValueError(f"{self.src}: chunk {coord} decoded shape {arr.shape} != {expected_shape}")
            ot0, ot1 = max(t0, st.start), min(t1, st.stop)
            oy0, oy1 = max(y0, sy.start), min(y1, sy.stop)
            ox0, ox1 = max(x0, sx.start), min(x1, sx.stop)
            out[ot0 - st.start:ot1 - st.start,
                oy0 - sy.start:oy1 - sy.start,
                ox0 - sx.start:ox1 - sx.start] = arr[ot0 - t0:ot1 - t0,
                                                     oy0 - y0:oy1 - y0,
                                                     ox0 - x0:ox1 - x0]
        return self._finalize_shape(out, squeezed)

    def _finalize_shape(self, out3: np.ndarray, squeezed: list[int]) -> np.ndarray:
        out = out3[0] if self.rank == 2 else out3
        if squeezed:
            out = np.squeeze(out, axis=tuple(squeezed))
        return out

    def __getitem__(self, key) -> np.ndarray:
        return self.read(key)

    @property
    def geo(self):
        """Place-based reading (`neve.geo.GeoPack`), if the pack has attrs["geo"]; else None."""
        g = self.__dict__.get("_geo", False)
        if g is False:
            g = None
            if isinstance(self.attrs.get("geo"), dict):
                from .geo import GeoPack, Grid
                g = GeoPack(self, Grid.from_attrs(self.attrs["geo"]))
            self.__dict__["_geo"] = g
        return g

    def to_xarray(self, *, preview: bool = False, name: str | None = None, coords=None):
        """Return an `xarray.DataArray` view (eager 1-GET preview or lazy Dask full-res)."""
        from .xarray_io import to_xarray
        return to_xarray(self, preview=preview, name=name, coords=coords)

    def verify(self) -> int:
        """Verify chunk contiguity, exact file size and every chunk digest without decoding."""
        phys = chunk_coords_in_order(self.grid, self.order)
        if self.progressive_stride is None:
            expected_off = 0
            for coord in phys:
                entry = self.index[coord]
                off, length, dig = int(entry["offset"]), int(entry["length"]), int(entry["digest"])
                if off != expected_off:
                    raise ValueError(f"{self.src}: chunk {coord} offset not contiguous")
                if length == 0:
                    if dig != 0:
                        raise ValueError(f"{self.src}: empty sparse chunk {coord} has non-zero digest")
                    continue
                expected_off += length
            end = self.data0 + expected_off
            with self._lock:
                self.f.seek(0, 2)
                size = self.f.tell()
            if size != end:
                raise ValueError(f"{self.src}: file is {size} bytes, index expects {end}")
            self._verify_band(phys, "offset", "length", "digest", b"NVPK1")
            return len(phys)

        base_phys = chunk_coords_in_order(self.grid, self.base_order)
        expected_off = 0
        for coord in base_phys:
            e = self.index[coord]
            off, length, dig = int(e["base_offset"]), int(e["base_length"]), int(e["base_digest"])
            if off != expected_off:
                raise ValueError(f"{self.src}: progressive base chunk {coord} not contiguous")
            if length == 0:
                if dig != 0 or int(e["detail_length"]) != 0 or int(e["detail_digest"]) != 0:
                    raise ValueError(f"{self.src}: inconsistent empty sparse progressive chunk {coord}")
                continue
            expected_off += length
        for coord in phys:
            e = self.index[coord]
            off, length = int(e["detail_offset"]), int(e["detail_length"])
            if off != expected_off:
                raise ValueError(f"{self.src}: progressive detail chunk {coord} not contiguous")
            if length == 0:
                if int(e["base_length"]) != 0 or int(e["detail_digest"]) != 0:
                    raise ValueError(f"{self.src}: inconsistent empty sparse progressive detail chunk {coord}")
                continue
            expected_off += length
        end = self.data0 + expected_off
        with self._lock:
            self.f.seek(0, 2)
            size = self.f.tell()
        if size != end:
            raise ValueError(f"{self.src}: file is {size} bytes, index expects {end}")
        self._verify_band(base_phys, "base_offset", "base_length", "base_digest", b"NVPKB")
        self._verify_band(phys, "detail_offset", "detail_length", "detail_digest", b"NVPKD")
        return len(phys)

    def _verify_band(self, phys, off_field: str, len_field: str, dig_field: str, band: bytes):
        non_empty = [c for c in phys if int(self.index[c][len_field]) > 0]
        batch_start = 0
        while batch_start < len(non_empty):
            o0 = int(self.index[non_empty[batch_start]][off_field])
            batch_end = batch_start
            while batch_end < len(non_empty):
                e = self.index[non_empty[batch_end]]
                if batch_end > batch_start and (int(e[off_field]) + int(e[len_field]) - o0) > 8 << 20:
                    break
                batch_end += 1
            last = self.index[non_empty[batch_end - 1]]
            buf = self._read(self.data0 + o0, int(last[off_field]) + int(last[len_field]) - o0)
            for coord in non_empty[batch_start:batch_end]:
                e = self.index[coord]
                rel = int(e[off_field]) - o0
                blob = buf[rel:rel + int(e[len_field])]
                if chunk_digest(self._shape3, coord, blob, band=band) != int(e[dig_field]):
                    raise ValueError(f"{self.src}: chunk {coord} digest mismatch")
            batch_start = batch_end
