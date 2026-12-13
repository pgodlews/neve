"""Verify delivered pointwise errors on positive, signed and masked fields."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

import independent as study
import transfer
import neve


def inputs(cache):
    for source, sample, field, x, _ in transfer.fields(cache, "nyx"):
        for limit in study.FRACTIONS:
            yield source, sample, field, x, limit
    for source, sample, field, x, _ in transfer.fields(cache, "roms"):
        yield source, sample, field, x, .001
    for source, sample, field, x in study.fields(cache):
        if source == "athena" and field.startswith("vel"):
            yield source, sample, field, x, .001


def trials(cache):
    for source, sample, field, x, limit in inputs(cache):
        print(source, sample, field, limit, flush=True)
        data = neve.compress_array(x, rtol=limit, encoder="rust")
        info = neve.array_info(data)
        y = neve.decompress_array(data, backend="rust", threads=4)
        if info["rtol"] != limit or y.shape != x.shape or y.dtype != np.float32:
            raise ValueError("metadata or shape mismatch")
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            raise ValueError("mask changed")
        for i in (0, len(x)//2, -1):
            plane = neve.decompress_array(data, backend="rust", index=i)
            if plane.tobytes() != y[i].tobytes():
                raise ValueError("indexed read changed values")
        valid = np.isfinite(x) & (x != 0)
        a, b = x[valid].astype(float), y[valid].astype(float)
        err = np.abs(a-b)/np.abs(a)
        if (not err.max() <= limit or np.any(y[x == 0] != 0)
                or not np.array_equal(np.sign(a), np.sign(b))):
            raise ValueError("relative limit, sign or zero violation")
        yield dict(source=source, sample=sample, field=field, rtol=limit, layout=info["layout"],
                   raw_bytes=x.nbytes, nbytes=len(data), max_relative=err.max(),
                   median_relative=np.median(err), missing=np.isnan(y).sum(),
                   negative=(y < 0).sum(), zeros=(y == 0).sum(),
                   stream_sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study.write(trials(args.cache), args.output)
