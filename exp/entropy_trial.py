"""Prepare existing arrays for the isolated Rust residual-coder experiment."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
CORPORA = {"dev": 36, "validation": 20, "loose": 16, "new": 16, "tight": 16, "transfer": 18}


def prepare(cache, root):
    import independent as study
    import serial_decode as serial

    for corpus in ("dev", "validation"):
        serial.prepare(cache, root/corpus, validation=corpus == "validation")

    def records(directory, fraction):
        for i, (source, sample, field, x) in enumerate(study.fields(cache)):
            eb = (float(x.max())-float(x.min()))*fraction
            data = serial.neve.compress_array(x, eb, encoder="rust")
            (directory/f"{i}.nva").write_bytes(data)
            yield dict(source=source, sample=sample, field=field, bound=eb, raw_bytes=x.nbytes,
                       stream_sha256=hashlib.sha256(data).hexdigest())

    for corpus, fraction in zip(("loose", "new", "tight"), study.FRACTIONS, strict=True):
        directory = root/corpus
        directory.mkdir(exist_ok=True, parents=True)
        study.write(records(directory, fraction), directory/"cases.csv")

    prepare_transfer(cache, root)


def prepare_transfer(cache, root):
    import independent as study
    import serial_decode as serial
    import transfer
    import numpy as np

    directory = root/"transfer"
    directory.mkdir(exist_ok=True, parents=True)

    def records():
        i = 0
        for source, sample, field, x, _ in transfer.fields(cache):
            span = float(np.nanmax(x))-float(np.nanmin(x))
            for fraction in study.FRACTIONS:
                eb = span*fraction
                data = serial.neve.compress_array(x, eb, encoder="rust")
                (directory/f"{i}.nva").write_bytes(data)
                i += 1
                yield dict(source=source, sample=sample, field=field, bound=eb, raw_bytes=x.nbytes,
                           stream_sha256=hashlib.sha256(data).hexdigest())

    study.write(records(), directory/"cases.csv")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate(rows):
    previous = {r["stream_sha256"]: r["decoded_sha256"] for r in read(ROOT/"results/rc_select.csv")}
    frozen = {(r["family"], r["sample"], r["field"], r["bound"]): r
              for stem in ("independent", "transfer") for r in read(ROOT/f"results/{stem}.csv")
              if r["codec"] == "hier2-auto"}
    checked = set()
    matches = set()
    cases = {}
    for r in rows:
        key = r["stream_sha256"]
        if key in previous:
            if previous[key] != r["decoded_sha256"]:
                raise ValueError("reconstruction differs from paired serial study")
            matches.add(key)
        if r["codec"] == "range":
            if r["trial_sha256"] != key:
                raise ValueError("original stream changed")
            if r["corpus"] in ("loose", "new", "tight", "transfer"):
                field = tuple(r[k] for k in ("source", "sample", "field", "bound"))
                old = frozen[field]
                if old["passed"] != "1" or r["nbytes"] != old["nbytes"]:
                    raise ValueError("original stream differs from frozen evaluation")
                checked.add(field)
        if any(int(r[f"decode_ns_{i}"]) <= 0 for i in range(1, 10)):
            raise ValueError("invalid timings")
        case = cases.setdefault(key, {})
        if r["codec"] in case:
            raise ValueError("duplicate trial")
        case[r["codec"]] = r
    if matches != set(previous) or checked != set(frozen):
        raise ValueError("incomplete baseline coverage")
    for group in cases.values():
        if set(group) != {"range", "rans", "zstd"}:
            raise ValueError("missing trial")
        for k in ("corpus", "source", "sample", "field", "bound", "decoded_sha256", "raw_bytes"):
            if len({r[k] for r in group.values()}) != 1:
                raise ValueError(f"mismatched {k}")
    for name, n in CORPORA.items():
        if sum(g["range"]["corpus"] == name for g in cases.values()) != n:
            raise ValueError(f"incomplete {name} corpus")
    return list(cases.values())


def choose(case):
    original = int(case["range"]["nbytes"])
    candidate = int(case["rans"]["nbytes"])
    return "rans" if (32*original >= int(case["range"]["raw_bytes"])
                      and 100*candidate <= 103*original) else "range"


def metrics(cases, codec):
    def duration(row):
        return median(int(row[f"decode_ns_{i}"]) for i in range(1, 10))

    if codec == "limit":
        cases = [dict(case, limit=case[choose(case)]) for case in cases]
    raw = sum(int(case[codec]["raw_bytes"]) for case in cases)
    size = sum(int(case[codec]["nbytes"]) for case in cases)
    base = sum(int(case["range"]["nbytes"]) for case in cases)
    ns = sum(duration(case[codec]) for case in cases)
    original = sum(duration(case["range"]) for case in cases)
    faster = sum(duration(c[codec]) < duration(c["range"]) for c in cases)
    return dict(n=len(cases), nbytes=size, growth=100*(size/base-1), mb_s=1000*raw/ns,
                speedup=original/ns, faster=faster)


def summary(rows):
    cases = validate(rows)
    subsets = {name: [c for c in cases if c["range"]["corpus"] == name] for name in CORPORA}
    subsets["grids"] = [c for c in subsets["dev"] if c["range"]["source"] != "imaging"]
    subsets["imaging"] = [c for c in subsets["dev"] if c["range"]["source"] == "imaging"]
    subsets["independent"] = subsets["loose"]+subsets["new"]+subsets["tight"]
    print("set codec cases bytes growth_pct MB/s speedup faster")
    subsets["all"] = cases
    for name, subset in subsets.items():
        for codec in ("range", "rans", "zstd", "limit"):
            r = metrics(subset, codec)
            print(name, codec, r["n"], r["nbytes"], round(r["growth"], 2), round(r["mb_s"], 1),
                  round(r["speedup"], 3), r["faster"])


def run(directory, output):
    import os
    import subprocess

    results = directory/"trials"
    results.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NEVE_ENTROPY_ROOT=str((directory/"inputs").resolve()),
               NEVE_ENTROPY_OUT=str(results.resolve()), NEVE_ENTROPY_CASES=",".join(CORPORA))
    subprocess.run(["cargo", "test", "--manifest-path", str(ROOT/"rust/neve-decode/Cargo.toml"),
                    "--locked", "--release", "--lib", "hier::entropy", "--", "--include-ignored",
                    "--test-threads=1"], check=True, env=env)
    merge(results, output)


def merge(results, output):
    rows = [dict(corpus=name, **r) for name in CORPORA for r in read(results/f"{name}.csv")]
    summary(rows)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-from", type=Path, help="prepare 122 fixtures from a grid cache")
    parser.add_argument("--work", type=Path, help="scratch directory for preparation and timing")
    parser.add_argument("--output", type=Path, help="run the timed experiment and write a CSV")
    args = parser.parse_args()
    if (args.prepare_from or args.output) and not args.work:
        parser.error("specify --work to prepare or benchmark")
    if args.prepare_from:
        prepare(args.prepare_from, args.work/"inputs")
    if args.output:
        run(args.work, args.output)
    if not (args.prepare_from or args.output):
        summary(read(ROOT/"results/entropy.csv"))
