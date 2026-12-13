"""Névé array interface to hier2 for 2-D and 3-D scientific grids.

NVA1 wraps E5C1 blobs. NVR1 adds pointwise relative limits. See FORMAT.md.
"""
import math
import operator
import os
import struct
import zlib

import numpy as np

from . import backend as engines
from . import _relative, safe

_HEADER = struct.Struct("<4sBB3H")  # magic, rank, layout, T, Y, X
_U32 = struct.Struct("<I")
_MAX_VALUES = 1 << 28  # same limit as the Rust blob decoder
_GROUPS = {"group2": 2, "group4": 4, "group8": 8}
_SPLITS = {"split2": 2, "split4": 4, "split8": 8}
_LAYOUTS = ("stack", "slices", *_GROUPS, *_SPLITS)  # on-disk codes, append only


def _depth(layout, t):
    if layout in _SPLITS:
        n = _SPLITS[layout]
        return (t + n - 1) // n
    return t if layout == "stack" else (1 if layout == "slices" else _GROUPS[layout])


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
    layout = _LAYOUTS[code]
    if rank == 2 and (layout in _GROUPS or layout in _SPLITS):
        raise ValueError("grouped planes require a 3-D grid")
    depth = _depth(layout, t)
    count = (t + depth - 1) // depth
    offset = _HEADER.size + 4 * count
    spans = []
    if offset > len(data) - 4:
        raise ValueError("truncated array index")
    for i in range(count):
        n = _U32.unpack_from(data, _HEADER.size + 4*i)[0]
        expected = (min(depth, t - i*depth), y, x)
        # Validate dimensions before either decoder allocates the output.
        if (n < 17 or offset + n > len(data) - 4 or data[offset:offset+4] != safe.MAGIC
                or struct.unpack_from("<3H", data, offset + 11) != expected):
            raise ValueError("invalid array blob size, type or shape")
        spans.append((offset, n))
        offset += n
    if offset != len(data) - 4:
        raise ValueError("unexpected trailing bytes in array")
    return (y, x) if rank == 2 else (t, y, x), layout, spans


def array_info(data):
    """Return original shape, chosen layout and number of independently coded blobs."""
    extra = {}
    if data[:4] == _relative.MAGIC:
        data, params, _ = _relative.unwrap(data)
        extra["rtol"] = params[1]
    shape, layout, spans = _parse(data)
    return dict(shape=shape, layout=layout, blobs=len(spans), **extra)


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

    depth = _depth(layout, len(x))
    starts = range(0, len(x), depth)
    limits = options["ebmap"]

    def block(i):
        settings = options
        if limits is not None and limits.ndim == 3:
            # Preserve the legacy 2-D per-plane map in the slices layout.
            local = limits[i] if depth == 1 else limits[i:i+depth]
            settings = dict(options, ebmap=local)
        return encode(x[i:i+depth], **settings)

    if threads == 1 or len(starts) == 1:
        return [block(i) for i in starts]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(threads, len(starts))) as pool:
        return list(pool.map(block, starts))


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


def _choose(x, encode, options, *, balanced=False):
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

        # Same maximum trial size, more spatial coverage for the speed policy.
        count, width = (2, 192) if balanced else (8, 96)
        rows, cols = middle(y, width), middle(w, width)
        planes = middle(t, count)
        sample = x[planes, rows, cols]
        if not np.isfinite(sample).any():
            return "stack", None
        if options["ebmap"] is not None:
            limits = options["ebmap"]
            index = (planes, rows, cols) if limits.ndim == 3 else (rows, cols)
            options = dict(options, ebmap=limits[index])
    trials = {layout: _encode(sample, layout, encode, options) for layout in ("stack", "slices")}
    sizes = {k: _HEADER.size + 4 + sum(4 + len(b) for b in blobs) for k, blobs in trials.items()}
    if balanced:
        layout = "slices" if 100*sizes["slices"] <= 101*sizes["stack"] else "stack"
    else:
        layout = min(sizes, key=sizes.get)
    return layout, trials[layout] if sample is x else None


def compress_array(x, eb=None, *, rtol=None, layout="auto", rules=(), ebmap=None, lo=-np.inf, hi=np.inf,
                   encoder=None, threads=1):
    """Compress a floating-point (Y, X) or (T, Y, X) array to bytes.

    Supply either eb (absolute error) or rtol (pointwise relative error).
    With 0 < rtol < 1, each finite value has |error| <= rtol * abs(value).
    Zeros stay zero and NaNs stay missing. Infinities, absolute bounds,
    rules and maps are unsupported in this mode. The encoder verifies
    the final float32 reconstruction and refuses unattainable precision.

    With eb, rules are (lower, upper, tighter_bound) intervals on
    original values. ebmap is a shared (Y, X) map or a full (T, Y, X)
    array of local tolerances. The tightest applicable bound wins.
    NaNs mark missing values. The first
    axis can be time, depth or another ordered dimension. Use layout='stack' to
    predict across it, 'slices' to code planes independently, or 'auto' to
    compare trial sizes. 'balanced' prefers slices within 1% of the stack
    on a wider two-plane sample. The full size can differ. For 3-D inputs,
    'group2', 'group4' and 'group8' code independent stacks of that depth.
    'split2', 'split4' and 'split8' instead target up to that many
    groups by using depth ceil(T / requested groups).
    'smallest' compares complete stack and slice streams, including
    stricter shared and uniform bounds for maps, at extra encoding cost.
    The experimental NVA1 envelope stores hier2 blobs
    or its varbound extension for rules and per-cell bounds.

    threads limits CPU workers for independent Rust blobs. Layout trials,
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
    choices = ("auto", "balanced", "smallest", *_LAYOUTS)
    if layout not in choices:
        raise ValueError(f"layout must be one of {choices}")
    if rank == 2 and (layout in _GROUPS or layout in _SPLITS):
        raise ValueError("grouped planes require a 3-D grid")
    relative = None
    if rtol is not None:
        if eb is not None or len(rules) or ebmap is not None or lo != -np.inf or hi != np.inf:
            raise ValueError("rtol cannot be combined with eb, rules, ebmap, lo or hi")
        original = x
        x, eb, relative = _relative.forward(x, rtol)
    elif eb is None:
        raise TypeError("provide eb or rtol")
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
    encoder = engines.encoder(encoder)
    if encoder == "rust":
        from . import rust_encode
        encode = rust_encode.compress
        if not rust_encode._plain(x, rules, ebmap):
            threads = 1
    else:
        threads = 1
    options = dict(eb=eb, rules=rules, ebmap=ebmap, lo=float(lo), hi=float(hi))
    blobs = None
    if layout in ("auto", "balanced"):
        layout, blobs = _choose(x, encode, options, balanced=layout == "balanced")
    elif layout == "smallest":
        layout, blobs = _smallest(x, encode, options, threads)
    if blobs is None:
        blobs = _encode(x, layout, encode, options, threads)
    data = _pack(rank, x.shape, layout, blobs)
    if relative is None:
        return data
    decoded = decompress_array(data, backend=encoder, threads=threads)
    return _relative.seal(data, relative, original, decoded.reshape(x.shape))


def decompress_array(data, *, index=None, backend=None, threads=1):
    """Decode absolute NVA1 or relative NVR1 bytes to float32.

    For a 3-D input, index selects a 2-D plane. The checksum covers
    the whole buffer. Slices decode only the requested plane. Grouped
    layouts decode its group. A stack needs a full decode.
    threads limits CPU workers for independent Rust blobs. Stacks, selected
    planes and the reference decoder run serially.
    """
    threads = _threads(threads)
    data = bytes(data)
    relative = None
    plane = None
    if data[:4] == _relative.MAGIC:
        data, relative, digests = _relative.unwrap(data)
    shape, layout, spans = _parse(data)
    if index is not None:
        index = operator.index(index)
        if len(shape) != 3 or not -shape[0] <= index < shape[0]:
            raise IndexError(f"no plane {index} for array of shape {shape}")
        plane = index % shape[0]
        group, index = divmod(plane, _depth(layout, shape[0]))
        spans = [spans[group]]
    rust = engines.resolve(backend) == "rust"
    if rust and not getattr(engines.neve_rs(), "HAS_VOXEL_BOUNDS", False):
        if any(data[start + 4] == safe.VOXEL_VERSION for start, _ in spans):
            if backend == "rust":
                raise ImportError("rebuild neve-rs for voxel bounds or use backend='numba'")
            rust = False
    if rust:
        blocks = engines.neve_rs().decode_blobs(data, spans, threads=min(threads, len(spans)))
    else:
        blocks = [safe.decompress(data[start:start+n]) for start, n in spans]
    if index is not None:
        result = blocks[0][0] if layout == "slices" else blocks[0][index].copy()
    else:
        result = (blocks[0] if len(blocks) == 1 else np.concatenate(blocks)).reshape(shape)
    if relative is not None:
        return _relative.restore(result, relative, digests, plane)
    return result
