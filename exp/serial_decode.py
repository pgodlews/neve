"""Paired timings for two local builds of the Rust decoder on identical NVA1 streams."""
import argparse
import csv
import hashlib
import importlib.util
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import neve
from neve import backend


def extension(name, path):
    spec = importlib.util.spec_from_file_location(name + "._neve_rs", path)
    if spec is None:
        raise ValueError(f"expected a Python extension at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases(cache, validation, independent=False):
    import grid_bench

    if independent:
        from independent import fields
        for source, sample, field, x in fields(cache):
            yield source, sample, field, x, (float(x.max())-float(x.min()))*.001
        return
    if validation:
        for sample, field, x, bounds in grid_bench.validation(cache):
            yield "validation", sample, field, x, bounds[1]
        return
    for source in (grid_bench.native, grid_bench.ocean, grid_bench.physics,
                   grid_bench.convection, grid_bench.imaging):
        for sample, field, x, bounds in source(cache):
            for eb in bounds if source == grid_bench.imaging else bounds[1:2]:
                yield source.__name__, sample, field, x, eb


def prepare(cache, directory, validation=False, independent=False):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "cases.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "sample", "field", "bound", "raw_bytes", "stream_sha256"])
        for i, (source, sample, field, x, eb) in enumerate(cases(cache, validation, independent)):
            blob = neve.compress_array(x, eb, encoder="rust")
            (directory / f"{i}.nva").write_bytes(blob)
            writer.writerow([source, sample, field, eb, x.nbytes, hashlib.sha256(blob).hexdigest()])


def paired(blob, builds, repeats):
    """Preload each extension, time whole calls and compare bytes outside the timer."""
    original = backend.neve_rs()
    times = [[], []]
    expected = None
    try:
        for run in range(-1, repeats):
            for j in ((1, 0) if run % 2 else (0, 1)):
                # Only replace the extension in this single-threaded benchmark.
                backend._rs = builds[j]
                start = time.perf_counter_ns()
                y = neve.decompress_array(blob, backend="rust", threads=1)
                elapsed = time.perf_counter_ns() - start
                fingerprint = hashlib.sha256(y).hexdigest()
                del y
                if expected is None:
                    expected = fingerprint
                if fingerprint != expected:
                    raise ValueError("decoded bytes differ between builds or repetitions")
                if run >= 0:
                    times[j].append(elapsed)
    finally:
        backend._rs = original
    return expected, times


def run(directory, builds, repeats, output):
    raw = 0
    totals = [0, 0]
    with (directory / "cases.csv").open() as f:
        rows = list(csv.reader(f))[1:]
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "sample", "field", "bound", "layout", "raw_bytes",
                         "stream_sha256", "decoded_sha256", "run", "original_ns", "candidate_ns"])
        for index, (source, sample, field, eb, size, sha) in enumerate(rows):
            blob = (directory / f"{index}.nva").read_bytes()
            if hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError(f"stream {index} has changed")
            layout = neve.array_info(blob)["layout"]
            decoded, times = paired(blob, builds, repeats)
            for i, (a, b) in enumerate(zip(*times)):
                writer.writerow([source, sample, field, eb, layout, size, sha, decoded, i, a, b])
            f.flush()
            raw += int(size)
            for j in range(2):
                totals[j] += statistics.median(times[j])
    print("Original and candidate MB/s", *(round(raw * 1e3 / ns, 2) for ns in totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--prepare-from", type=pathlib.Path, metavar="CACHE")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--independent", action="store_true", help="prepare 16 fields at 0.1% of range")
    inputs.add_argument("--validation", action="store_true", help="prepare separate ocean and mixing windows")
    parser.add_argument("--original", type=pathlib.Path)
    parser.add_argument("--candidate", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.prepare_from:
        prepare(args.prepare_from, args.directory, args.validation, args.independent)
        sys.exit(0)
    if args.validation or args.independent:
        parser.error("dataset selection applies only to --prepare-from")
    if not (args.original and args.candidate and args.output):
        parser.error("provide --original, --candidate and --output to time both decoders")
    if args.repeats < 2 or args.repeats % 2:
        parser.error("choose an even repetition count of at least 2 to balance call order")
    if args.original.samefile(args.candidate):
        parser.error("provide two different extension files")
    modules = (extension("original", args.original), extension("candidate", args.candidate))
    run(args.directory, modules, args.repeats, args.output)
