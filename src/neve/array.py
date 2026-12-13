"""Névé array interface to hier2 for 2-D and 3-D scientific grids.

NVA1 is a small envelope around E5C1 blobs. See FORMAT.md.
"""
import math
import operator
import os
import struct
import zlib

import numpy as np

from . import backend as engines
from . import safe

_HEADER = struct.Struct("<4sBB3H")  # magic, rank, layout, T, Y, X
_U32 = struct.Struct("<I")
_MAX_VALUES = 1 << 28  # same limit as the Rust blob decoder
_LAYOUTS = ("stack", "slices")


def _check_shape(shape):
    if not all(1 <= d <= 65535 for d in shape) or math.prod(shape) > _MAX_VALUES:
        raise ValueError(f"unsupported grid shape {shape}, split into smaller nonempty chunks")


def _pack(rank, shape, layout, blobs):
    header = _HEADER.pack(b"NVA1", rank, _LAYOUTS.index(layout), *shape)
    sizes = b"".join(_U32.pack(len(b)) for b in blobs)
    body = b"".join((header, sizes, *blobs))
    return body + _U32.pack(zlib.crc32(body))


def _parse(data):
    if len(data) < _HEADER.size + 8:
        raise ValueError("truncated array header")
    magic, rank, code, t, y, x = _HEADER.unpack_from(data)
    if magic != b"NVA1" or rank not in (2, 3) or code >= len(_LAYOUTS):
        raise ValueError("invalid array header")
    if rank == 2 and t != 1:
        raise ValueError("2-D array must have one plane")
    _check_shape((t, y, x))
    if zlib.crc32(memoryview(data)[:-4]) != _U32.unpack_from(data, len(data) - 4)[0]:
        raise ValueError("array checksum mismatch")
    count = t if code else 1
    expected = (1 if code else t, y, x)
    offset = _HEADER.size + 4 * count
    spans = []
    if offset > len(data) - 4:
        raise ValueError("truncated array index")
    for i in range(count):
        n = _U32.unpack_from(data, _HEADER.size + 4*i)[0]
        # Validate dimensions before either decoder allocates the output.
        if (n < 17 or offset + n > len(data) - 4 or data[offset:offset+4] != safe.MAGIC
                or struct.unpack_from("<3H", data, offset + 11) != expected):
            raise ValueError("invalid array blob size, type or shape")
        spans.append((offset, n))
        offset += n
    if offset != len(data) - 4:
        raise ValueError("unexpected trailing bytes in array")
    return (y, x) if rank == 2 else (t, y, x), _LAYOUTS[code], spans


def array_info(data):
    """Return original shape, chosen layout and number of independently coded blobs."""
    shape, layout, spans = _parse(data)
    return dict(shape=shape, layout=layout, blobs=len(spans))


def _threads(threads):
    if isinstance(threads, (bool, np.bool_)):
        raise TypeError("threads must be a positive integer")
    threads = operator.index(threads)
    if threads < 1:
        raise ValueError("threads must be a positive integer")
    if threads == 1:
        return 1
    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
    return min(threads, cpu_count() or 1)


def _encode(x, layout, encode, options, threads=1):
    if layout == "stack":
        return [encode(x, **options)]

    limits = options["ebmap"]
    if limits is not None and limits.ndim == 3:
        return [encode(frame[None], **dict(options, ebmap=limit)) for frame, limit in zip(x, limits)]

    def plane(frame):
        return encode(frame[None], **options)

    if threads == 1 or len(x) == 1:
        return [plane(frame) for frame in x]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(threads, len(x))) as pool:
        return list(pool.map(plane, x))


def _smallest(x, encode, options, threads):
    """Compare complete outputs. Every alternative can only tighten the map."""
    def candidates():
        yield "stack", options
        if len(x) > 1:
            yield "slices", options
        limits = options["ebmap"]
        if limits is not None:
            if limits.ndim == 3:
                yield "stack", dict(options, ebmap=limits.min(axis=0))
            tight = min(options["eb"], float(limits.min()))
            yield "stack", dict(options, eb=tight, ebmap=None)

    # Header and checksum have fixed size. Include the per-blob index.
    best_size = math.inf
    for layout, settings in candidates():
        blobs = _encode(x, layout, encode, settings, threads)
        size = sum(4 + len(blob) for blob in blobs)
        if size < best_size:
            best_layout, best_blobs, best_size = layout, blobs, size
    return best_layout, best_blobs


def _choose(x, encode, options):
    # A contiguous sample retains correlations along all three axes. Reuse both
    # trials when the sample covers the input. Include the per-blob index cost.
    t, y, w = x.shape
    if t == 1:
        return "stack", None
    if x.size <= 128 * 1024:
        sample = x
    else:
        def middle(n, size):
            start = max(0, (n - size) // 2)
            return slice(start, start + size)

        rows, cols = middle(y, 96), middle(w, 96)
        planes = middle(t, 8)
        sample = x[planes, rows, cols]
        if not np.isfinite(sample).any():
            return "stack", None
        if options["ebmap"] is not None:
            limits = options["ebmap"]
            index = (planes, rows, cols) if limits.ndim == 3 else (rows, cols)
            options = dict(options, ebmap=limits[index])
    trials = {layout: _encode(sample, layout, encode, options) for layout in _LAYOUTS}
    layout = min(trials, key=lambda k: sum(4 + len(b) for b in trials[k]))
    return layout, trials[layout] if sample is x else None


def compress_array(x, eb, *, layout="auto", rules=(), ebmap=None, lo=-np.inf, hi=np.inf,
                   encoder=None, threads=1):
    """Compress a floating-point (Y, X) or (T, Y, X) array to bytes.

    eb is the maximum absolute error for each finite input value. Rules are
    (lower, upper, tighter_bound) intervals on original values. ebmap is a
    shared (Y, X) map or a full (T, Y, X) array of local tolerances. The
    tightest applicable bound wins. NaNs mark missing values. The first
    axis can be time, depth or another ordered dimension. Use layout='stack' to
    predict across it, 'slices' to code planes independently, or 'auto' to
    compare trial sizes. 'smallest' compares complete streams, including
    stricter shared and uniform bounds for maps, at extra encoding cost.
    The experimental NVA1 envelope stores hier2 blobs
    or its varbound extension for rules and per-cell bounds.

    threads limits CPU workers for independent Rust slices. Layout trials,
    stacks and the reference encoder run serially.
    """
    threads = _threads(threads)
    if np.ma.isMaskedArray(x):
        raise TypeError("fill masked values with NaN before compression")
    x = np.asarray(x)
    if x.ndim not in (2, 3) or x.dtype.kind != "f" or x.dtype.itemsize > 8:
        raise TypeError("expected a 2-D or 3-D float16, float32 or float64 array")
    rank = x.ndim
    if rank == 2:
        x = x[None]
    _check_shape(x.shape)
    if layout not in ("auto", "smallest", *_LAYOUTS):
        raise ValueError("layout must be 'auto', 'smallest', 'stack' or 'slices'")
    if not float(lo) < float(hi):
        raise ValueError("lo must be less than hi")
    eb, rules, ebmap = safe._validate(x, eb, rules, ebmap)
    if ebmap is not None and ebmap.ndim == 3:
        if rank != 3:
            raise ValueError("a 3-D bound map requires a 3-D input")
        if np.all(ebmap == ebmap[0]):
            ebmap = ebmap[0]
    if len(rules) > 255:
        raise ValueError("at most 255 precision rules are supported")
    if x.dtype.itemsize <= 4:
        x = x.astype(np.float32, copy=False)
    encode = safe.compress
    if engines.encoder(encoder) == "rust":
        from . import rust_encode
        encode = rust_encode.compress
        if not rust_encode._plain(x, rules, ebmap):
            threads = 1
    else:
        threads = 1
    options = dict(eb=eb, rules=rules, ebmap=ebmap, lo=float(lo), hi=float(hi))
    blobs = None
    if layout == "auto":
        layout, blobs = _choose(x, encode, options)
    elif layout == "smallest":
        layout, blobs = _smallest(x, encode, options, threads)
    if blobs is None:
        blobs = _encode(x, layout, encode, options, threads)
    return _pack(rank, x.shape, layout, blobs)


def decompress_array(data, *, index=None, backend=None, threads=1):
    """Decode NVA1 bytes to float32. For a 3-D input, index selects a 2-D plane.

    The checksum covers the whole buffer. Only the requested plane is decoded
    for a slices layout. A stack needs a full decode even for one plane.
    threads limits CPU workers for independent Rust slices. Stacks, selected
    planes and the reference decoder run serially.
    """
    threads = _threads(threads)
    data = bytes(data)
    shape, layout, spans = _parse(data)
    if index is not None:
        index = operator.index(index)
        if len(shape) != 3 or not -shape[0] <= index < shape[0]:
            raise IndexError(f"no plane {index} for array of shape {shape}")
        if layout == "slices":
            spans = [spans[index]]
    rust = engines.resolve(backend) == "rust"
    if rust and layout == "stack" and data[spans[0][0] + 4] == safe.VOXEL_VERSION:
        if not getattr(engines.neve_rs(), "HAS_VOXEL_BOUNDS", False):
            if backend == "rust":
                raise ImportError("rebuild neve-rs for voxel bounds or use backend='numba'")
            rust = False
    if rust:
        blocks = engines.neve_rs().decode_blobs(data, spans, threads=min(threads, len(spans)))
    else:
        blocks = [safe.decompress(data[start:start+n]) for start, n in spans]
    if index is not None:
        return blocks[0][0] if layout == "slices" else blocks[0][index].copy()
    result = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
    return result.reshape(shape)
