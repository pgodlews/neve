"""Compare uniform, column and voxel bounds on spatial volumes and a time sequence."""
import argparse
import csv
import itertools
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import neve
from neve import safe
import grid_bench


def volumes(cache):
    z, y, x = np.ogrid[-48:48, -48:48, -48:48]
    r = np.sqrt(x*x + y*y + z*z)
    sphere = np.tanh((r-30)/2) + 0.1*np.cos(x/8) + 0.1*np.sin(z/9)
    yield "sphere", "scalar", sphere.astype("f"), 0.04, 0.005, (1, 1, 1)
    for sample, field, x, _ in grid_bench.imaging(cache):
        spacing = (0.29, 0.26, 0.26) if sample == "cells3d" else (1, 1, 1)
        yield sample, field, x, 128, 16, spacing


def measure(x, coarse, fine, target, mode, order):
    limits = target.transpose(order)
    if mode == "columns":
        limits = limits.min(axis=0)
    elif mode in ("fine", "coarse"):
        limits = None
    eb = fine if mode == "fine" else coarse
    layout = mode if mode in ("auto", "smallest", "slices") else "stack"
    blob = neve.compress_array(x.transpose(order), eb, layout=layout, ebmap=limits)
    y = neve.decompress_array(blob).transpose(np.argsort(order))
    error = y.astype(float) - x
    edge = target == fine
    promised = eb
    if limits is not None:
        expanded = np.broadcast_to(limits, x.transpose(order).shape)
        promised = np.minimum(eb, expanded.transpose(np.argsort(order)))
    ratio = np.max(np.abs(error) / promised)
    if not ratio <= 1:
        raise ValueError(f"{mode} exceeded its supplied bound")
    _, actual, spans = neve.array._parse(blob)
    map_size = sum(len(safe._unpack(blob[start:start+n])[2][3]) for start, n in spans)
    return dict(mode=mode, order="".join("zyx"[i] for i in order), layout=actual,
                nbytes=len(blob), map_bytes=map_size, fine_fraction=edge.mean(), worst_ratio=ratio,
                target_misses=int(np.count_nonzero(np.abs(error) > target)),
                edge_rmse=np.sqrt(np.mean(error[edge]**2)), rmse=np.sqrt(np.mean(error**2)))


def speed(cache, output):
    """Paired whole-array reads of the three real spatial fields."""
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["field", "mode", "threads", "raw_bytes", "nbytes", "run", "ns"])
        for sample, field, x, coarse, fine, spacing in volumes(cache):
            if sample in ("nickel", "sphere"):
                continue
            target = neve.surface_bounds(x, coarse=coarse, fine=fine, spacing=spacing)
            blobs = {mode: neve.compress_array(x, eb, layout=layout, ebmap=m)
                     for mode, eb, layout, m in [("fine", fine, "stack", None),
                                                 ("fine-slices", fine, "slices", None),
                                                 ("stack", coarse, "stack", target),
                                                 ("slices", coarse, "slices", target)]}
            jobs = [("fine", 1), ("fine-slices", 1), ("fine-slices", 8),
                    ("stack", 1), ("slices", 1), ("slices", 8)]
            for run in range(-1, 12):
                i = run % len(jobs)
                for mode, threads in jobs[i:] + jobs[:i]:
                    blob = blobs[mode]
                    start = time.perf_counter_ns()
                    y = neve.decompress_array(blob, backend="rust", threads=threads)
                    elapsed = time.perf_counter_ns() - start
                    if not np.all(np.abs(y.astype(float) - x) <= (fine if mode.startswith("fine") else target)):
                        raise ValueError("wrong reconstruction")
                    del y
                    if run >= 0:
                        writer.writerow([field, mode, threads, x.nbytes, len(blob), run, elapsed])
            f.flush()


def run(cache, output):
    with output.open("w", newline="") as f:
        writer = None
        for sample, field, x, coarse, fine, spacing in volumes(cache):
            print(sample, field, x.shape, flush=True)
            target = neve.surface_bounds(x, coarse=coarse, fine=fine, spacing=spacing)
            configs = [(mode, (0, 1, 2)) for mode in ("coarse", "fine", "columns", "auto", "smallest", "slices", "stack")]
            if sample != "nickel":
                configs.extend(("stack", o) for o in itertools.permutations(range(3)) if o != (0, 1, 2))
            for mode, order in configs:
                row = dict(sample=sample, field=field, coarse=coarse, fine=fine, values=x.size,
                           **measure(x, coarse, fine, target, mode, order))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--speed", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    (speed if args.speed else run)(args.cache, args.output)
