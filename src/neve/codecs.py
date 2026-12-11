"""Every codec takes a float32 chunk (T, Y, X), NaN where a field has no value,
and an absolute error bound eb. encode -> list of byte blobs; decode -> array.

Missing-value masks are coded once, the same way for every codec, so sizes
compare fairly.
"""
import io
import math
import numpy as np
import pyzstd
import numcodecs
from numcodecs import Blosc

from . import ctx

_blosc = Blosc(cname="zstd", clevel=9, shuffle=Blosc.SHUFFLE)
_blosc_bit = Blosc(cname="zstd", clevel=9, shuffle=Blosc.BITSHUFFLE)


# ---------- shared helpers ----------
def mask_encode(m):
    if not m.any():
        return b""
    pk = np.packbits(m.reshape(m.shape[0], -1), axis=1)
    pk[1:] ^= pk[:-1]
    return pyzstd.compress(pk.tobytes(), 19)


def fill_nan(x):
    """Replace NaN (land in SST/waves) for codecs that cannot skip points: linear
    interpolation along each latitude row, wrapping round the globe; rows with no
    valid value copy the nearest row that has one. Smooth fill matters: a crude
    fill (row mean) made SZ3 up to 2x larger on SST (found in review)."""
    m = np.isnan(x)
    if not m.any():
        return x
    x = x.copy()
    T, Y, X = x.shape
    idx = np.arange(X)
    for t in range(T):
        good_rows = []
        for y in range(Y):
            r = x[t, y]; mm = m[t, y]
            if mm.all():
                continue
            good_rows.append(y)
            if mm.any():
                r[mm] = np.interp(idx[mm], idx[~mm], r[~mm], period=X)
        if not good_rows:
            x[t] = 0.0
            continue
        g = np.array(good_rows)
        for y in range(Y):
            if m[t, y].all():
                x[t, y] = x[t, g[np.argmin(np.abs(g - y))]]
    return x


def quantise(x, eb):
    return np.rint(x.astype(np.float64) / (2 * eb)).astype(np.int64)


def dequantise(q, eb):
    return (q * (2 * eb)).astype(np.float32)


def zigzag(d):
    return ((d << 1) ^ (d >> 63)).astype(np.uint64)


def unzigzag(z):
    z = z.astype(np.int64)
    return (z >> 1) ^ -(z & 1)


def tdelta(q):
    """Frame 0: delta along longitude; later frames: delta to the previous hour."""
    d = np.empty_like(q)
    d[0] = q[0]
    d[0, :, 1:] = q[0, :, 1:] - q[0, :, :-1]
    d[1:] = q[1:] - q[:-1]
    return d


def tdelta_inv(d):
    q = np.empty_like(d)
    q[0] = np.cumsum(d[0], axis=1)
    q[1:] = d[1:]
    return np.cumsum(q, axis=0)


def _narrow(z):
    mx = int(z.max()) if z.size else 0
    for dt in (np.uint8, np.uint16, np.uint32):
        if mx <= np.iinfo(dt).max:
            return z.astype(dt)
    return z


# ---------- codecs ----------
class Codec:
    name = "?"
    lossless = False

    def encode(self, x, eb):
        raise NotImplementedError

    def decode(self, blobs, shape, eb):
        raise NotImplementedError


class F32Zstd(Codec):
    """Reference: the float32 values as they are, lossless."""
    name, lossless = "f32+zstd", True

    def encode(self, x, eb):
        return [_blosc.encode(np.ascontiguousarray(x))]

    def decode(self, b, shape, eb):
        return np.frombuffer(_blosc.decode(b[0]), np.float32).reshape(shape)


class Grib16(Codec):
    """Reference proxy: 16-bit simple packing per hourly field from that hour's own
    min/max (the scheme ERA5's GRIB/netCDF files use), then zstd. NOT lossless with
    respect to our float32 input: re-packing the decoded values with a fresh
    offset/scale rounds them again (t2m: up to 0.00076 K). It sizes "what a 16-bit
    distribution costs", not a lossless copy of the input (review finding)."""
    name, lossless = "grib16+zstd", False
    reference = True        # sized once per day, at the first tier, like the lossless rows

    def encode(self, x, eb):
        m = np.isnan(x)
        lo = np.nanmin(x, axis=(1, 2)).astype(np.float64)
        hi = np.nanmax(x, axis=(1, 2)).astype(np.float64)
        sc = np.where(hi > lo, (hi - lo) / 65535, 1.0)
        q = np.rint((np.where(m, lo[:, None, None], x) - lo[:, None, None]) / sc[:, None, None])
        q = q.astype(np.uint16)
        return [np.stack([lo, sc]).tobytes(), _blosc.encode(q), mask_encode(m)]

    def decode(self, b, shape, eb):
        lo, sc = np.frombuffer(b[0], np.float64).reshape(2, -1)
        q = np.frombuffer(_blosc.decode(b[1]), np.uint16).reshape(shape)
        return (q * sc[:, None, None] + lo[:, None, None]).astype(np.float32)


class QuantZstd(Codec):
    """Quantise to the error bound, then plain zstd (no prediction)."""
    name = "quant+zstd"

    def encode(self, x, eb):
        m = np.isnan(x)
        q = quantise(np.where(m, 0, x), eb)
        mn = int(q.min())
        z = _narrow((q - mn).astype(np.uint64))
        return [np.array([mn, z.dtype.itemsize], np.int64).tobytes(),
                Blosc(cname="zstd", clevel=9, shuffle=Blosc.SHUFFLE, typesize=z.dtype.itemsize).encode(z),
                mask_encode(m)]

    def decode(self, b, shape, eb):
        mn, isz = np.frombuffer(b[0], np.int64)
        dt = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[int(isz)]
        z = np.frombuffer(numcodecs.blosc.decompress(b[1]), dt).reshape(shape)
        return dequantise(z.astype(np.int64) + mn, eb)


class QuantDeltaZstd(Codec):
    """Quantise, subtract the previous hour (continuity), zstd."""
    name = "quant+dt+zstd"

    def encode(self, x, eb):
        m = np.isnan(x)
        q = quantise(fill_nan(x), eb)
        z = _narrow(zigzag(tdelta(q)))
        return [np.array([z.dtype.itemsize], np.int64).tobytes(),
                Blosc(cname="zstd", clevel=9, shuffle=Blosc.SHUFFLE, typesize=z.dtype.itemsize).encode(z),
                mask_encode(m)]

    def decode(self, b, shape, eb):
        isz = int(np.frombuffer(b[0], np.int64)[0])
        dt = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[isz]
        z = np.frombuffer(numcodecs.blosc.decompress(b[1]), dt).reshape(shape)
        return dequantise(tdelta_inv(unzigzag(z)), eb)


class QuantDeltaPcodec(Codec):
    """Quantise, previous-hour delta, then pcodec (a modern numeric entropy coder)."""
    name = "quant+dt+pcodec"

    def encode(self, x, eb):
        from pcodec import standalone
        m = np.isnan(x)
        q = quantise(fill_nan(x), eb)
        d = tdelta(q)
        return [standalone.simple_compress(d.ravel(), standalone_config()), mask_encode(m)]

    def decode(self, b, shape, eb):
        from pcodec import standalone
        d = standalone.simple_decompress(b[0]).reshape(shape)
        return dequantise(tdelta_inv(d.astype(np.int64)), eb)


def standalone_config():
    from pcodec import ChunkConfig
    return ChunkConfig(compression_level=8)


class BitRoundZstd(Codec):
    """Round away float mantissa bits (xbitinfo/numcodecs style). Bits kept are
    chosen so the largest value in the chunk still meets the bound."""
    name = "bitround+zstd"

    def encode(self, x, eb):
        amax = float(np.nanmax(np.abs(x)))
        e = math.floor(math.log2(amax)) if amax > 0 else 0
        kb = max(0, min(23, math.ceil(e - 1 - math.log2(eb))))
        from numcodecs import BitRound
        y = BitRound(keepbits=kb).encode(np.ascontiguousarray(fill_nan(x)))
        y = np.frombuffer(y, np.float32).reshape(x.shape)
        return [_blosc_bit.encode(np.ascontiguousarray(y)), mask_encode(np.isnan(x))]

    def decode(self, b, shape, eb):
        return np.frombuffer(_blosc_bit.decode(b[0]), np.float32).reshape(shape)


class SZ3(Codec):
    """SZ3, absolute error bound. 3-D uses the hour axis; 2-D codes each hour alone.
    algo: SZ3's predictor (default INTERP_LORENZO; LORENZO_REG; INTERP).
    axes 'xyt' stores the block lon-lat-hour order (tried in review: helps some fields)."""

    def __init__(self, dims=3, algo=None, axes="tyx"):
        self.dims, self.algo, self.axes = dims, algo, axes
        base = "sz3" if dims == 3 else "sz3-2d"
        tag = {None: "", "LORENZO_REG": "-lr", "INTERP": "-interp"}[algo]
        self.name = base + tag + ("-xyt" if axes == "xyt" else "")

    def _cfg(self, shape, eb):
        from pysz import szConfig, szErrorBoundMode, szAlgorithm
        cfg = szConfig(tuple(int(s) for s in shape))
        cfg.errorBoundMode = szErrorBoundMode.ABS
        cfg.absErrorBound = eb
        if self.algo:
            cfg.cmprAlgo = getattr(szAlgorithm, self.algo)
        return cfg

    def _one(self, a, eb):
        from pysz import sz
        a = np.ascontiguousarray(a, np.float32)
        c, _ = sz.compress(a, self._cfg(a.shape, eb))
        return c.tobytes()

    def encode(self, x, eb):
        xf = fill_nan(x)
        if self.axes == "xyt":
            xf = xf.transpose(2, 1, 0)
        if self.dims == 3:
            blobs = [self._one(xf, eb)]
        else:
            blobs = [self._one(f, eb) for f in xf]
        return blobs + [mask_encode(np.isnan(x))]

    def decode(self, b, shape, eb):
        from pysz import sz
        sh = tuple(int(s) for s in (shape[::-1] if self.axes == "xyt" else shape))
        if self.dims == 3:
            d, _ = sz.decompress(np.frombuffer(b[0], np.uint8), np.float32, sh)
        else:
            d = np.stack([sz.decompress(np.frombuffer(bb, np.uint8), np.float32, sh[1:])[0]
                          for bb in b[:-1]])
        return d.transpose(2, 1, 0) if self.axes == "xyt" else d


class ZFP(Codec):
    """ZFP fixed-accuracy mode (tolerance = eb), 3-D blocks over hours."""
    name = "zfp"

    def encode(self, x, eb):
        import zfpy
        return [zfpy.compress_numpy(np.ascontiguousarray(fill_nan(x)), tolerance=eb),
                mask_encode(np.isnan(x))]

    def decode(self, b, shape, eb):
        import zfpy
        return zfpy.decompress_numpy(b[0])


class Sperr(Codec):
    """SPERR (wavelets + outlier correction), point-wise absolute error, via HDF5."""
    name = "sperr"

    def encode(self, x, eb):
        import h5py, hdf5plugin
        bio = io.BytesIO()
        with h5py.File(bio, "w") as f:
            f.create_dataset("x", data=fill_nan(x), chunks=x.shape,
                             **hdf5plugin.Sperr(absolute=eb))
            f.flush()
        return [bio.getvalue(), mask_encode(np.isnan(x))]

    def decode(self, b, shape, eb):
        import h5py, hdf5plugin  # noqa: F401
        with h5py.File(io.BytesIO(b[0]), "r") as f:
            return f["x"][...]


class Ctx(Codec):
    """Our codec: quantise, blended adaptive prediction (hour + neighbours),
    context-modelled range coding. 2-D variant codes each hour alone."""

    def __init__(self, dims=3):
        self.dims = dims
        self.name = "ctx" if dims == 3 else "ctx-2d"

    def encode(self, x, eb):
        m = np.isnan(x)
        q = quantise(np.where(m, 0, x), eb)
        mu = m.astype(np.uint8)
        if self.dims == 3:
            blobs = [ctx.encode_ints(q, mu)]
        else:
            blobs = [ctx.encode_ints(q[i:i + 1], mu[i:i + 1]) for i in range(q.shape[0])]
        return blobs + [mask_encode(m)]

    def decode(self, b, shape, eb):
        # The mask travels in b[-1]; decode it the way a reader would.
        m = mask_decode(b[-1], shape)
        if self.dims == 3:
            q = ctx.decode_ints(b[0], shape, m)
        else:
            q = np.concatenate([ctx.decode_ints(bb, (1,) + shape[1:], m[i:i + 1])
                                for i, bb in enumerate(b[:-1])])
        return dequantise(q, eb)


def mask_decode(blob, shape):
    if not blob:
        return np.zeros(shape, np.uint8)
    n = int(np.prod(shape[1:]))
    pk = np.frombuffer(pyzstd.decompress(blob), np.uint8).reshape(shape[0], -1).copy()
    for i in range(1, shape[0]):
        pk[i] ^= pk[i - 1]
    return np.unpackbits(pk, axis=1)[:, :n].reshape(shape)


class FloatPred(Codec):
    """Our codecs (ctx, ctx-2d, ctx3, hier, hier2) through the safe container
    (safe.py): input checks, exceptions, float32 margin, header + CRC. The harness
    sets .var so physical limits (rain >= 0, cloud in 0..1) apply."""
    var = None

    def __init__(self, mod):
        self.name = mod
        self.mod = mod

    def _lims(self):
        from .tiers import NONNEG, UNIT_INTERVAL
        lo = 0.0 if self.var in NONNEG else -np.inf
        hi = 1.0 if self.var in UNIT_INTERVAL else np.inf
        return lo, hi

    def encode(self, x, eb):
        from . import safe
        lo, hi = self._lims()
        return [safe.compress(x, eb, self.mod, lo, hi)]

    def decode(self, b, shape, eb):
        from . import safe
        return safe.decompress(b[0])


ALL = [F32Zstd(), Grib16(), QuantZstd(), QuantDeltaZstd(), QuantDeltaPcodec(),
       BitRoundZstd(), SZ3(3), SZ3(2), SZ3(3, "LORENZO_REG"), SZ3(3, "INTERP"), SZ3(3, None, "xyt"),
       ZFP(), Sperr(),
       FloatPred("ctx"), FloatPred("ctx-2d"), FloatPred("ctx3"), FloatPred("hier"), FloatPred("hier2")]
BY_NAME = {c.name: c for c in ALL}


# Adapters whose last blob is the missing-value mask: the benchmark applies the mask
# decoded from that blob, never the source's own mask (review finding).
for _c in (Grib16, QuantZstd, QuantDeltaZstd, QuantDeltaPcodec, BitRoundZstd, SZ3, ZFP, Sperr):
    _c.mask_last = True
