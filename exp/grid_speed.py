"""Time the Rust array interface and SZ3 on the middle tolerance of each grid_bench field."""
import argparse
import csv
import hashlib
import pathlib
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import neve


def prepare(cache, directory):
    """Store only the grids needed for timing, so a second CPU can use the same inputs."""
    import grid_bench

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "cases.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "sample", "field", "bound", "sha256"])
        for source in (grid_bench.native, grid_bench.ocean, grid_bench.physics, grid_bench.convection):
            for sample, field, x, bounds in source(cache):
                x = np.ascontiguousarray(x, dtype="<f4")
                np.save(directory / f"{sample}-{field}.npy", x)
                writer.writerow([source.__name__, sample, field, bounds[1], digest(x)])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def benchmark(x, eb, requested, repeats):
    if requested.startswith("sz3"):
        from neve import codecs
        codec = codecs.BY_NAME[requested]

        def encode(n):
            return codec.encode(x, eb)

        blob = encode(1)
        stream = b"".join(blob)
        layout = "stack" if requested == "sz3" else "slices"
        counts = (1,)

        def decode(n):
            result = codec.decode(blob, x.shape, eb)
            result[codecs.mask_decode(blob[-1], x.shape).astype(bool)] = np.nan
            return result
    else:
        def encode(n):
            return neve.compress_array(x, eb, encoder="rust", layout=requested, threads=n)

        blob = stream = encode(1)
        info = neve.array_info(blob)
        layout = info["layout"]
        counts = (1, 2, 4, 8) if info["blobs"] > 1 else (1,)

        def decode(n):
            return neve.decompress_array(blob, backend="rust", threads=n)

    y = decode(1)
    if y.shape != x.shape or y.dtype != x.dtype:
        raise ValueError("shape or dtype changed")
    valid = np.isfinite(x)
    np.testing.assert_array_equal(x[~valid], y[~valid])
    if not np.all(np.abs(x[valid].astype(float) - y[valid]) <= eb):
        raise ValueError("error bound exceeded")
    expected = digest(y)
    times = {n: ([], []) for n in counts}
    # Warm each configuration, then rotate the order to vary who runs first.
    for i in range(-1, repeats):
        offset = i % len(counts)
        for n in counts[offset:] + counts[:offset]:
            start = time.perf_counter_ns()
            encoded = encode(n)
            middle = time.perf_counter_ns()
            decoded = decode(n)
            end = time.perf_counter_ns()
            if encoded != blob or digest(decoded) != expected:
                raise ValueError(f"result changed with {n} threads")
            del encoded, decoded
            if i >= 0:
                times[n][0].append(middle - start)
                times[n][1].append(end - middle)
    for n, (enc, dec) in times.items():
        yield [requested, layout, x.nbytes, len(stream), digest(stream), expected, n,
               repeats, statistics.median(enc), statistics.median(dec)]


def run(directory, output, repeats):
    with (directory / "cases.csv").open() as inputs, output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "sample", "field", "bound", "requested", "layout", "raw_bytes",
                         "nbytes", "stream_sha256", "decoded_sha256", "threads", "repeats",
                         "encode_ns", "decode_ns"])
        for source, sample, field, bound, sha in list(csv.reader(inputs))[1:]:
            x = np.load(directory / f"{sample}-{field}.npy", allow_pickle=False)
            if digest(x) != sha:
                raise ValueError(f"input hash mismatch for {sample}-{field}")
            for layout in ("auto", "slices", "sz3", "sz3-2d"):
                for row in benchmark(x, float(bound), layout, repeats):
                    writer.writerow([source, sample, field, bound, *row])
                f.flush()


def summarize(path):
    """Report MB/s per workload, reusing the serial timing of indivisible stacks."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    print("requested workers bytes encode_MB/s decode_MB/s")
    for mode in ("auto", "slices", "sz3", "sz3-2d"):
        group = [r for r in rows if r["requested"] == mode]
        for n in sorted({int(r["threads"]) for r in group}):
            cases = [r for r in group if r["layout"] == "stack" or int(r["threads"]) == n]
            raw = sum(int(r["raw_bytes"]) for r in cases)
            size = sum(int(r["nbytes"]) for r in cases)
            rates = [raw * 1e3 / sum(float(r[k]) for r in cases) for k in ("encode_ns", "decode_ns")]
            print(mode, n, size, *(round(rate, 2) for rate in rates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-from", type=pathlib.Path, metavar="CACHE")
    action.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.prepare_from:
        prepare(args.prepare_from, args.directory)
    else:
        run(args.directory, args.output, args.repeats)
        summarize(args.output)
