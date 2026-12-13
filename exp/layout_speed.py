"""Compare complete grid calls at a fixed worker budget on grid_speed inputs."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import neve

MODES = ("auto", "balanced", "stack", "group2", "group4", "group8", "slices")


def digest(x):
    return hashlib.sha256(x).hexdigest()


def measure(x, eb, threads, repeats):
    """Time full writes, full reads and an indexed read of the middle plane."""
    index = len(x)//2
    streams, hashes, planes, times = {}, {}, {}, {}
    for mode in MODES:
        blob = neve.compress_array(x, eb, layout=mode, encoder="rust")
        y = neve.decompress_array(blob, backend="rust")
        valid = np.isfinite(x)
        np.testing.assert_array_equal(x[~valid], y[~valid])
        if y.shape != x.shape or not np.all(np.abs(x[valid].astype(float) - y[valid]) <= eb):
            raise ValueError("shape or tolerance changed")
        streams[mode] = blob
        hashes[mode] = digest(y)
        planes[mode] = digest(y[index])
        times[mode] = ([], [], [])
    for r in range(-1, repeats):
        j = r % len(MODES)
        for mode in MODES[j:] + MODES[:j]:
            start = perf_counter_ns()
            blob = neve.compress_array(x, eb, layout=mode, encoder="rust", threads=threads)
            a = perf_counter_ns()
            y = neve.decompress_array(blob, backend="rust", threads=threads)
            b = perf_counter_ns()
            plane = neve.decompress_array(blob, backend="rust", threads=threads, index=index)
            end = perf_counter_ns()
            if blob != streams[mode] or digest(y) != hashes[mode] or digest(plane) != planes[mode]:
                raise ValueError(f"{mode} changed with thread count or index")
            if r >= 0:
                for values, ns in zip(times[mode], (a-start, b-a, end-b)):
                    values.append(ns)
            del blob, y, plane
    for mode, blob in streams.items():
        info = neve.array_info(blob)
        if blob != streams[info["layout"]]:
            raise ValueError("selector differs from forced layout")
        enc, dec, one = map(median, times[mode])
        yield dict(requested=mode, layout=info["layout"], blobs=info["blobs"], raw_bytes=x.nbytes,
                   nbytes=len(blob), stream_sha256=digest(blob), decoded_sha256=hashes[mode],
                   workers=threads, repeats=repeats, encode_ns=enc, decode_ns=dec, plane_ns=one)


def run(directory, output, threads, repeats):
    with (directory/"cases.csv").open() as inputs, output.open("w", newline="") as f:
        writer = None
        for case in csv.DictReader(inputs):
            sample, field = case["sample"], case["field"]
            print(sample, field, flush=True)
            x = np.load(directory/f"{sample}-{field}.npy", allow_pickle=False)
            if digest(x) != case["sha256"]:
                raise ValueError("input checksum mismatch")
            for result in measure(x, float(case["bound"]), threads, repeats):
                row = {**case, **result}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("threads and repeats must be positive")
    run(args.directory, args.output, args.threads, args.repeats)
