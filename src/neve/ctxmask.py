"""Context-coded bitmaps: a (T, H, W) boolean map coded cell by cell with a binary
range coder, each cell predicted from cells the decoder already has.

Context (10 bits, 1024 adaptive models): west, north, north-west, north-east in the
same frame; the same cell and its west, east, north and south neighbours in the frame
before; and whether this is the first frame. For rain's wet/dry map this costs about
half of packbits + XOR-with-previous-hour + zstd (exp/mask_ctx.py: 0.250 -> 0.126
bits per value over four test days, 1980-2024).

Everything is integer arithmetic (an LZMA-style range coder with 12-bit
probabilities from per-context counts), so encoder and decoder agree bit for bit on
every machine. Probability of a 0 in context k: n0 * 4096 // (n0 + n1), clamped to
[1, 4095]; counts start at 1 each (Krichevsky-Trofimov, doubled) and grow by 2.

Stream: uint32 little-endian count of coded cells (a sanity check), then the range
coder's bytes.
"""
import struct

import numba
import numpy as np

PROB_BITS = 12
TOP = 1 << 24


@numba.njit(cache=True)
def _ctx(m, t, i, j, H, W):
    w = m[t, i, j - 1] if j > 0 else 0
    n = m[t, i - 1, j] if i > 0 else 0
    nw = m[t, i - 1, j - 1] if i > 0 and j > 0 else 0
    ne = m[t, i - 1, j + 1] if i > 0 and j + 1 < W else 0
    if t > 0:
        p = m[t - 1, i, j]
        pw = m[t - 1, i, j - 1] if j > 0 else 0
        pe = m[t - 1, i, j + 1] if j + 1 < W else 0
        pn = m[t - 1, i - 1, j] if i > 0 else 0
        ps = m[t - 1, i + 1, j] if i + 1 < H else 0
        first = 0
    else:
        p = pw = pe = pn = ps = 0
        first = 1
    return (w | (n << 1) | (nw << 2) | (ne << 3) | (p << 4) | (pw << 5) | (pe << 6)
            | (pn << 7) | (ps << 8) | (first << 9))


@numba.njit(cache=True)
def _p0(n0, n1):
    p = (n0 << PROB_BITS) // (n0 + n1)
    if p < 1:
        p = 1
    elif p > (1 << PROB_BITS) - 1:
        p = (1 << PROB_BITS) - 1
    return p


@numba.njit(cache=True)
def _encode(m):
    T, H, W = m.shape
    n0 = np.ones(1024, np.int64)
    n1 = np.ones(1024, np.int64)
    out = np.zeros(2 * T * H * W + 64, np.uint8)
    pos = 0
    low = np.uint64(0)
    rng = np.uint64(0xFFFFFFFF)
    cache = np.uint64(0)
    csize = np.int64(1)
    for t in range(T):
        for i in range(H):
            for j in range(W):
                k = _ctx(m, t, i, j, H, W)
                bound = (rng >> np.uint64(PROB_BITS)) * np.uint64(_p0(n0[k], n1[k]))
                if m[t, i, j]:
                    low += bound
                    rng -= bound
                    n1[k] += 2
                else:
                    rng = bound
                    n0[k] += 2
                while rng < np.uint64(TOP):
                    rng = (rng << np.uint64(8)) & np.uint64(0xFFFFFFFF)
                    # shift low: LZMA carry handling
                    if low < np.uint64(0xFF000000) or low >= np.uint64(1 << 32):
                        carry = np.uint64(1) if low >= np.uint64(1 << 32) else np.uint64(0)
                        c = cache
                        while True:
                            out[pos] = np.uint8((c + carry) & np.uint64(0xFF)); pos += 1
                            c = np.uint64(0xFF)
                            csize -= 1
                            if csize == 0:
                                break
                        cache = (low >> np.uint64(24)) & np.uint64(0xFF)
                    csize += 1
                    low = (low << np.uint64(8)) & np.uint64(0xFFFFFFFF)
    for _ in range(5):                                   # flush
        if low < np.uint64(0xFF000000) or low >= np.uint64(1 << 32):
            carry = np.uint64(1) if low >= np.uint64(1 << 32) else np.uint64(0)
            c = cache
            while True:
                out[pos] = np.uint8((c + carry) & np.uint64(0xFF)); pos += 1
                c = np.uint64(0xFF)
                csize -= 1
                if csize == 0:
                    break
            cache = (low >> np.uint64(24)) & np.uint64(0xFF)
        csize += 1
        low = (low << np.uint64(8)) & np.uint64(0xFFFFFFFF)
    return out[:pos]


@numba.njit(cache=True)
def _decode(buf, T, H, W):
    m = np.zeros((T, H, W), np.uint8)
    n0 = np.ones(1024, np.int64)
    n1 = np.ones(1024, np.int64)
    nb = buf.shape[0]
    pos = 1                                              # first byte is the encoder's initial cache (0)
    code = np.uint64(0)
    for _ in range(4):
        b = buf[pos] if pos < nb else 0
        code = (code << np.uint64(8)) | np.uint64(b); pos += 1
    rng = np.uint64(0xFFFFFFFF)
    for t in range(T):
        for i in range(H):
            for j in range(W):
                k = _ctx(m, t, i, j, H, W)
                bound = (rng >> np.uint64(PROB_BITS)) * np.uint64(_p0(n0[k], n1[k]))
                if code < bound:
                    rng = bound
                    n0[k] += 2
                else:
                    code -= bound
                    rng -= bound
                    m[t, i, j] = 1
                    n1[k] += 2
                while rng < np.uint64(TOP):
                    rng = (rng << np.uint64(8)) & np.uint64(0xFFFFFFFF)
                    b = buf[pos] if pos < nb else 0
                    code = ((code << np.uint64(8)) | np.uint64(b)) & np.uint64(0xFFFFFFFF); pos += 1
    return m


def encode(m):
    """m: boolean array (T, H, W). Returns bytes."""
    m = np.ascontiguousarray(np.asarray(m, bool).astype(np.uint8))
    if m.ndim != 3:
        raise ValueError("ctxmask: need a (T, H, W) map")
    return struct.pack("<I", m.size) + _encode(m).tobytes()


def decode(b, shape):
    shape = tuple(int(s) for s in shape)
    if len(shape) != 3:
        raise ValueError("ctxmask: need a (T, H, W) shape")
    n = struct.unpack("<I", b[:4])[0]
    if n != int(np.prod(shape)):
        raise ValueError("ctxmask: cell count does not match the shape")
    return _decode(np.frombuffer(b[4:], np.uint8), *shape).astype(bool)
