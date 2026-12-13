"""Compare layout sizes at all three tolerances, including new windows."""
import argparse
import csv
from pathlib import Path

import numpy as np

import grid_bench as grids
from layout_speed import MODES, digest
import neve


def cases(cache):
    for fn in (grids.native, grids.ocean, grids.physics, grids.convection):
        for item in fn(cache):
            yield "original", *item
    for item in grids.validation(cache):
        yield "followup", *item
    yield from new_cases(cache)
    for item in grids.imaging(cache):
        yield "imaging", *item


def new_cases(cache):
    # Fixed before running the balanced selector. Distinct time or depth windows.
    windows = (("window_a_level2", 2, 150, 780), ("window_b_level4", 4, 320, 90))
    for source in (grids.ocean(cache, windows=windows), grids.native(cache, start=8430),
                   grids.physics(cache, start=8)):
        for item in source:
            yield "new", *item


def prepare(cache, directory):
    """Save the middle tolerance of the new windows in grid_speed format."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"cases.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "sample", "field", "bound", "sha256"])
        for _, sample, field, x, bounds in new_cases(cache):
            source = "physics" if sample.startswith("well") else (
                "native" if sample.startswith("grand_bank") else "ocean")
            x = np.ascontiguousarray(x, dtype="<f4")
            np.save(directory/f"{sample}-{field}.npy", x)
            writer.writerow([source, sample, field, bounds[1], digest(x)])


def measure(x, eb):
    valid = np.isfinite(x)
    if not valid.any():
        raise ValueError("empty sample")
    streams = {}
    for mode in MODES:
        blob = neve.compress_array(x, eb, layout=mode, threads=8, encoder="rust")
        result = neve.decompress_array(blob, threads=8, backend="rust")
        np.testing.assert_array_equal(x[~valid], result[~valid])
        error = np.abs(x[valid].astype(float)-result[valid])
        ratio = error.max()/eb
        if not ratio <= 1:
            raise ValueError(f"{mode} exceeded its error bound")
        layout = neve.array_info(blob)["layout"]
        streams[mode] = layout, len(blob), digest(blob), ratio
    for mode in ("auto", "balanced"):
        if streams[mode] != streams[streams[mode][0]]:
            raise ValueError(f"{mode} differs from forced layout")
    return dict(auto=streams["auto"][0], balanced=streams["balanced"][0],
                **{key: entry[1] for key, entry in streams.items() if key not in ("auto", "balanced")},
                worst_ratio=max(entry[3] for entry in streams.values()))


def run(cache, output):
    with output.open("w", newline="") as f:
        writer = None
        for split, sample, field, x, bounds in cases(cache):
            print(split, sample, field, flush=True)
            for eb in bounds:
                row = dict(split=split, sample=sample, field=field, bound=eb,
                           raw_bytes=x.nbytes, **measure(x, eb))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare-new", action="store_true", help="write inputs to an output directory")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    (prepare if args.prepare_new else run)(args.cache, args.output)
