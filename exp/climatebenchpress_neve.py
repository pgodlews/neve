"""Névé as a compressor in ClimateBenchPress (Reichelt et al., GMD 19, 5933-5960, 2026,
https://github.com/ClimateBenchPress).

The benchmark hands each variable to a numcodecs codec as one N-D float array (or one
array per chunk with --chunked) and checks the decoded array against the original at a
pointwise absolute or relative bound. This file gives it

    NeveCodec   numcodecs codec: the array becomes (leading dims flattened, lat, lon) and is
                coded as verified E5C1 blobs (neve.safe, method hier2), the same blobs the
                Zarr v3 codec and the NVPK packs hold. Relative bounds go through the log
                transform of neve._relative (zeros and NaN kept exactly).
    Neve        the benchmark's Compressor subclass, registered under the name "neve"
    Neve2D      "neve-2d": the same codec with every time step (or level) coded alone.
                hier2 predicts along the first axis, which pays for hourly fields and
                costs bytes when the steps are far apart (the IFS fields are 12-hourly:
                sea-level pressure is 39 % smaller coded step by step)

and a launcher that registers them and then runs one of the benchmark's own scripts:

    cd <ClimateBenchPress compressor checkout>
    PYTHONPATH=<neve>/src:<neve>/exp uv run python -m climatebenchpress_neve compress \
        --data-loader-basepath ../data-loader --include-dataset ifs-uncompressed \
        --include-compressor neve
    ... -m climatebenchpress_neve compute_metrics --data-loader-basepath ../data-loader

The benchmark's environment pins zarr 2 and an old dask, so Névé is not installed into
it: only numba, pyzstd and neve-rs are added (uv pip install numba pyzstd neve-rs) and
neve is imported from src.

float64 input (the IFS fields) is coded from the float64 values by the Python encoder,
which checks every delivered float32 value against the float64 original; float32 input
uses the Rust encoder when it is installed (same bytes).
"""
import runpy
import struct
import sys

import numcodecs
import numpy as np
from numcodecs.abc import Codec

MAGIC = b"NVCB"
TMAX = 65535                      # E5C1 holds each dimension in a uint16
_HEAD = struct.Struct("<4sBBBdI")  # magic, ndim, dtype itemsize, flags, log offset, blobs
REL, SIGNED = 1, 2


def _encode3(x3, eb):
    """One E5C1 blob and the float32 values a decoder delivers for it."""
    from neve import backend, safe
    if x3.dtype.itemsize <= 4:
        x3 = np.ascontiguousarray(x3, np.float32)
        if backend.encoder(None) == "rust":
            from neve import rust_encode
            return rust_encode.compress(x3, eb, method="hier2", return_decoded=True)
    return safe.compress(x3, eb, method="hier2", return_decoded=True)


def _decode3(blob):
    from neve import backend, safe
    if backend.resolve(None) == "rust":
        return backend.neve_rs().decode_blobs(blob, [(0, len(blob))], threads=1)[0]
    return safe.decompress(blob)


class NeveCodec(Codec):
    """Error-bounded Névé (hier2) codec. Exactly one of eb_abs, eb_rel is set.
    slab: how many steps of the flattened leading axis go into one blob (None: all of
    them, the 3-D codec; 1: each step alone)."""

    codec_id = "neve.hier2"

    def __init__(self, eb_abs=None, eb_rel=None, slab=None):
        if (eb_abs is None) == (eb_rel is None):
            raise ValueError("give exactly one of eb_abs, eb_rel")
        self.eb_abs = None if eb_abs is None else float(eb_abs)
        self.eb_rel = None if eb_rel is None else float(eb_rel)
        self.slab = None if slab is None else int(slab)
        if self.slab is not None and not 1 <= self.slab <= TMAX:
            raise ValueError(f"slab must be between 1 and {TMAX}")

    def encode(self, buf):
        from neve import _relative
        a = np.asarray(buf)
        if a.dtype.kind != "f" or a.ndim < 2:
            raise TypeError(f"expected a float array with at least 2 dimensions, got {a.dtype} {a.shape}")
        if max(a.shape[-2:]) > TMAX:
            raise ValueError(f"grid {a.shape[-2:]} exceeds {TMAX} points on a side")
        x = a.reshape((-1,) + a.shape[-2:])
        flags, offset = 0, 0.0
        if self.eb_rel is not None:
            rtol, signed, offset = _relative.forward_params(x, self.eb_rel)
            flags = REL | (SIGNED if signed else 0)
        blobs = []
        step = self.slab or TMAX
        for t0 in range(0, x.shape[0], step):
            sub = x[t0:t0 + step]
            if flags & REL:
                log_sub, log_eb = _relative.encode_log(sub, rtol, signed, offset)
                blob, dec_log = _encode3(log_sub, log_eb)
                _relative.verify_relative(sub, _relative.decode_log(dec_log, signed, offset), rtol)
            else:
                blob, dec = _encode3(sub, self.eb_abs)
                err = np.abs(dec.astype(np.float64) - sub)          # NaN where missing
                if not np.array_equal(np.isnan(dec), np.isnan(sub)) or np.nanmax(err, initial=0.0) > self.eb_abs:
                    raise ValueError("decoded values miss the bound")
            blobs.append(blob)
        out = [_HEAD.pack(MAGIC, a.ndim, a.dtype.itemsize, flags, offset, len(blobs)),
               struct.pack(f"<{a.ndim}I", *a.shape)]
        for b in blobs:
            out += [struct.pack("<I", len(b)), b]
        return b"".join(out)

    def decode(self, buf, out=None):
        from neve import _relative
        raw = bytes(numcodecs.compat.ensure_contiguous_ndarray(buf))
        magic, ndim, itemsize, flags, offset, n = _HEAD.unpack_from(raw)
        if magic != MAGIC:
            raise ValueError("not a Névé ClimateBenchPress blob")
        i = _HEAD.size
        shape = struct.unpack_from(f"<{ndim}I", raw, i); i += 4 * ndim
        parts = []
        for _ in range(n):
            (m,) = struct.unpack_from("<I", raw, i); i += 4
            y = _decode3(raw[i:i + m]); i += m
            if flags & REL:
                y = _relative.decode_log(y, bool(flags & SIGNED), offset)
            parts.append(y)
        y = np.concatenate(parts).reshape(shape).astype(f"<f{itemsize}", copy=False)
        return numcodecs.compat.ndarray_copy(y, out)


numcodecs.register_codec(NeveCodec)


def register():
    """Add Névé to the benchmark's compressor registry (needs the benchmark installed)."""
    from climatebenchpress.compressor.compressors.abc import Compressor

    if "neve" in Compressor.registry:
        return Compressor.registry["neve"], Compressor.registry["neve-2d"]

    class Neve(Compressor):
        """Névé: verified hier2, pointwise absolute and relative bounds."""

        name = "neve"
        description = "Névé"

        @staticmethod
        def abs_bound_codec(error_bound, **kwargs):
            return NeveCodec(eb_abs=error_bound)

        @staticmethod
        def rel_bound_codec(error_bound, **kwargs):
            return NeveCodec(eb_rel=error_bound)

    class Neve2D(Compressor):
        """Névé with each time step or level coded alone."""

        name = "neve-2d"
        description = "Névé-2D"

        @staticmethod
        def abs_bound_codec(error_bound, **kwargs):
            return NeveCodec(eb_abs=error_bound, slab=1)

        @staticmethod
        def rel_bound_codec(error_bound, **kwargs):
            return NeveCodec(eb_rel=error_bound, slab=1)

    return Neve, Neve2D


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m climatebenchpress_neve SCRIPT [args], SCRIPT one of the benchmark's "
                 "scripts: create_error_bounds, compress, compute_metrics, concatenate_metrics")
    import climatebenchpress.compressor.compressors  # noqa: F401  (the baselines register themselves)
    register()
    script = sys.argv.pop(1)
    runpy.run_module(f"climatebenchpress.compressor.scripts.{script}", run_name="__main__", alter_sys=True)
