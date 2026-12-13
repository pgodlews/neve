"""Recreate the measured streams, then verify their decoded bytes on another host."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import neve


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def recreate(cache):
    import relative_bench
    import split_bench

    root = Path(__file__).resolve().parents[1]/"results"
    rows = iter(r for r in read(root/"split.csv") if r["threads"] == "1")
    for source, sample, field, x in split_bench.fields(cache):
        for _ in range(5):
            r = next(rows)
            if (r["source"], r["sample"], r["field"]) != (source, sample, field):
                raise ValueError("split input order changed")
            data = neve.compress_array(x, float(r["bound"]), layout=r["layout"], encoder="rust")
            yield r, data
    if next(rows, None) is not None:
        raise ValueError("missing inputs")
    for r, (source, sample, field, x, limit) in zip(
            read(root/"relative.csv"), relative_bench.inputs(cache), strict=True):
        if (r["source"], r["sample"], r["field"], float(r["rtol"])) != (source, sample, field, limit):
            raise ValueError("relative input order changed")
        yield r, neve.compress_array(x, rtol=limit, encoder="rust")


def fingerprints(data, backend):
    y = neve.decompress_array(data, backend=backend, threads=4)
    mid = len(y)//2
    for i in (mid, -1):
        plane = neve.decompress_array(data, backend=backend, index=i)
        if plane.tobytes() != y[i].tobytes():
            raise ValueError("plane differs from full decode")
    return digest(y)


def prepare(cache, directory):
    directory.mkdir(exist_ok=True, parents=True)
    records = []
    for i, (r, data) in enumerate(recreate(cache)):
        if digest(data) != r["stream_sha256"]:
            raise ValueError(f"stream {i} differs from the benchmark")
        (directory/f"{i}.bin").write_bytes(data)
        records.append(dict(source=r["source"], sample=r["sample"], field=r["field"],
                            mode=r["rtol"] if "rtol" in r else r["layout"], stream_sha256=digest(data),
                            decoded_sha256=fingerprints(data, "rust")))
    with (directory/"manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("Prepared", len(records))


def verify(directory, backend):
    records = read(directory/"manifest.csv")
    if len(records) != 114:
        raise ValueError("expected 100 absolute and 14 relative streams")
    for i, r in enumerate(records):
        data = (directory/f"{i}.bin").read_bytes()
        if digest(data) != r["stream_sha256"] or fingerprints(data, backend) != r["decoded_sha256"]:
            raise ValueError(f"stream or reconstruction mismatch at {i}")
    print("Verified", len(records), "streams and", 2*len(records), "planes using", backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-from", type=Path)
    action.add_argument("--verify", choices=("rust", "numba"))
    args = parser.parse_args()
    if args.prepare_from:
        prepare(args.prepare_from, args.directory)
    else:
        verify(args.directory, args.verify)
