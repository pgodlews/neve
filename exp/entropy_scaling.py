"""Validate and summarize paired scratch buffer and parallel entropy measurements."""
from pathlib import Path
from statistics import median
import argparse
import csv
import hashlib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entropy_trial as trial

ROOT = trial.ROOT
LEVELS = ("loose", "new", "tight")
CHIPS = ("m5", "i9", "ryzen")


def prepare(cache, directory):
    """Use identical absolute limits across all partitions of a field."""
    trial.prepare(cache, directory/"inputs")
    prepare_groups(cache, directory/"inputs")
    verify_inputs(directory/"inputs")


def prepare_groups(cache, root):
    import independent as study
    from grid_bench import neve

    for part, fraction in zip(LEVELS, study.FRACTIONS, strict=True):
        target = root/("groups-"+part)
        target.mkdir(parents=True, exist_ok=True)
        for i, (_, _, _, x) in enumerate(study.fields(cache)):
            eb = (float(x.max())-float(x.min()))*fraction
            for count, layout in [(1, "stack"), (4, "split4"), (8, "split8")]:
                data = neve.compress_array(x, eb, encoder="rust", layout=layout)
                (target/f"{i}-{count}.nva").write_bytes(data)


def verify_inputs(root):
    """Check every prepared group stream against the original finite field."""
    import numpy as np
    from grid_bench import neve

    controls = [r for r in trial.read(ROOT/"results/independent.csv") if r["codec"] == "hier2-auto"]
    known = {(r["corpus"], int(r["field_index"]), int(r["target"])): r
             for r in trial.read(ROOT/"results/entropy_m5_parallel.csv") if r["codec"] == "range"}
    for level, fraction in zip(LEVELS, ("0.01", "0.001", "0.0001"), strict=True):
        for i, row in enumerate(r for r in controls if r["fraction"] == fraction):
            shape = tuple(map(int, row["shape"].split("x")))
            x = np.fromfile(root/"original"/f"{i}.f32", "<f4").reshape(shape)
            if hashlib.sha256(x).hexdigest() != row["source_sha256"]:
                raise ValueError("source changed")
            for target in (1, 4, 8):
                b = (root/f"groups-{level}"/f"{i}-{target}.nva").read_bytes()
                y = neve.decompress_array(b, backend="rust")
                ref = known[level, i, target]
                if (hashlib.sha256(b).hexdigest() != ref["trial_sha256"]
                        or hashlib.sha256(y).hexdigest() != ref["decoded_sha256"]
                        or not np.max(np.abs(y.astype(float)-x)) <= float(row["bound"])):
                    raise ValueError("unexpected grouped bytes or error")


def measure(binary, directory):
    """Run on a single CPU host with prepared inputs and a release Rust test binary."""
    import os
    import subprocess
    import entropy_rss

    inputs = (directory/"inputs").resolve()
    out = (directory/"measured").resolve()
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, NEVE_ENTROPY_ROOT=str(inputs), NEVE_ENTROPY_OUT=str(out),
               NEVE_ENTROPY_CASES=",".join(trial.CORPORA), NEVE_COMPARE_BUFFERS="1")
    for test in ("benchmark", "write::verified_writes", "parallel::grouped_reads"):
        subprocess.run([str(binary.resolve()), "hier::entropy::"+test, "--ignored",
                        "--exact", "--test-threads=1"], env=env, check=True)
    write(out/"rss.csv", list(entropy_rss.measure(binary, inputs)))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timings(row, action, runs):
    values = [int(row[f"{action}_ns_{i}"]) for i in range(1, runs+1)]
    if min(values) <= 0:
        raise ValueError("invalid measurement")
    return median(values)


def serial(rows):
    cases = trial.validate(rows)
    def fingerprints(data):
        return {(r["stream_sha256"], r["codec"]):
                (r["corpus"], r["raw_bytes"], r["trial_sha256"], r["decoded_sha256"], r["nbytes"])
                for r in data}

    if fingerprints(rows) != fingerprints(trial.read(ROOT/"results/entropy.csv")):
        raise ValueError("serial streams changed")
    return [trial.metrics(cases, m) for m in ("range", "rans", "zstd")]


def memory(rows, rss):
    reference = {(r["stream_sha256"], r["mode"]): r for r in trial.read(ROOT/"results/entropy_writes.csv")}
    sizes = {r["stream_sha256"]: int(r["raw_bytes"]) for r in trial.read(ROOT/"results/entropy.csv")}
    modes = ("range", "wide", "rans")
    by_mode = {}
    for r in rows:
        key, mode = r["stream_sha256"], r["mode"]
        old = reference[key, "rans" if mode == "wide" else mode]
        if any(r[k] != old[k] for k in ("corpus", "trial_sha256", "source_sha256", "nbytes")):
            raise ValueError("different input or output bytes")
        n = sizes[key]//4
        lower, upper = {"range": (0, 0), "wide": (16, 16), "rans": (2, 10)}[mode]
        if not lower*n <= int(r["event_bytes"]) <= upper*n:
            raise ValueError("unexpected buffer allocation")
        by_mode[key, mode] = r
    if len(rows) != 144 or set(by_mode) != {(k, m) for k, _ in reference for m in modes}:
        raise ValueError("incomplete writes")
    probe = next(r["stream_sha256"] for r in trial.read(ROOT/"results/entropy.csv")
                 if r["corpus"] == "tight" and r["source"] == "athena" and r["sample"] == "18903"
                 and r["field"] == "velx" and r["codec"] == "range")
    if len(rss) != 18 or {(r["mode"], int(r["run"])) for r in rss} != {(m, i) for m in modes for i in range(1, 7)}:
        raise ValueError("incomplete peak measurements")
    for r in rss:
        if int(r["rss_bytes"]) <= 0 or any(r[k] != by_mode[probe, r["mode"]][k]
                                           for k in ("trial_sha256", "event_bytes")):
            raise ValueError("peak probe mismatch")
    stats = {}
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        raw = sum(sizes[r["stream_sha256"]] for r in subset)
        allocated = [int(r["event_bytes"]) for r in subset]
        time = sum(timings(r, "write", 6) for r in subset)
        peak = median(int(r["rss_bytes"]) for r in rss if r["mode"] == mode)
        stats[mode] = dict(bytes_per_value=4*sum(allocated)/raw, max_mib=max(allocated)/2**20,
                           write_mb_s=raw*1000/time, peak_mib=peak/2**20)
    return stats


def parallel(rows):
    # The earlier matched SZ3 study identifies the inputs and hashes every
    # four-group reconstruction. The original three tolerances use the same fields.
    original = trial.read(ROOT/"results/group_control.csv")
    fraction = dict(zip(LEVELS, ("0.01", "0.001", "0.0001")))
    inputs = {level: [r for r in original if r["fraction"] == f] for level, f in fraction.items()}
    sizes, outputs, streams, data = {}, {}, {}, {}
    for row in rows:
        level, i = row["corpus"], int(row["field_index"])
        ref = inputs[level][i]
        groups, workers, codec = int(row["target"]), int(row["workers"]), row["codec"]
        t = int(ref["shape"].split("x")[0])
        depth = (t+groups-1)//groups
        count = (t+depth-1)//depth
        if workers not in (1, count):
            raise ValueError("worker count does not match group count")
        key = level, i, groups
        if outputs.setdefault(key, row["decoded_sha256"]) != row["decoded_sha256"]:
            raise ValueError("reconstruction mismatch")
        if groups == 4 and (row["decoded_sha256"] != ref["hier2_sha256"] or
                            (codec == "range" and row["trial_sha256"] != ref["stream_sha256"])):
            raise ValueError("changed four-group reference")
        stamp = row["trial_sha256"], row["nbytes"]
        if streams.setdefault((key, codec), stamp) != stamp:
            raise ValueError("input stream differs between worker counts")
        sizes[level, i] = int(ref["raw_bytes"])
        data[level, i, groups, workers > 1, codec] = int(row["nbytes"]), timings(row, "decode", 8)
    options = [(g, concurrent, m) for g, concurrent in [(1, False), (4, False), (4, True), (8, True)]
               for m in ("range", "rans")]
    expected = {(level, i, *opt) for level in LEVELS for i in range(16) for opt in options}
    if len(rows) != len(expected) or set(data) != expected:
        raise ValueError("incomplete partition comparison")
    stats = {}
    for level in (*LEVELS, "all", "athena"):
        if level == "athena":
            cases = [k for k in sizes if inputs[k[0]][k[1]]["family"] == "athena"]
        else:
            cases = [k for k in sizes if level == "all" or k[0] == level]
        raw = sum(sizes[k] for k in cases)
        for opt in options:
            size, ns = map(sum, zip(*(data[k+opt] for k in cases)))
            stats[(level, *opt)] = (size, 1000*raw/ns)
    return stats


def collect(directory, chip, output):
    """Collect a measurement directory into the same layout as results/."""
    paths = ("buffers", "parallel", "rss")
    rows = {stem: trial.read(directory/f"{stem}.csv") for stem in paths}
    memory(rows["buffers"], rows["rss"])
    parallel(rows["parallel"])
    rows["serial"] = [dict(corpus=part, **r) for part in trial.CORPORA
                      for r in trial.read(directory/f"{part}.csv")]
    serial(rows["serial"])
    output.mkdir(parents=True, exist_ok=True)
    for stem, samples in rows.items():
        write(output/f"entropy_{chip}_{stem}.csv", samples)


def reports(root=ROOT/"results"):
    saved = {}
    result = {}
    for chip in CHIPS:
        def load(stem):
            return trial.read(root/f"entropy_{chip}_{stem}.csv")

        base = root/"entropy.csv"
        raw = trial.read(base) if chip == "m5" and not (root/"entropy_m5_serial.csv").exists() else load("serial")
        groups = load("parallel")
        for row in groups:
            key = row["corpus"], row["field_index"], row["target"], row["codec"]
            stamp = row["trial_sha256"], row["decoded_sha256"], row["nbytes"]
            if saved.setdefault(key, stamp) != stamp:
                raise ValueError("different grouped streams or outputs across platforms")
        result[chip] = serial(raw), memory(load("buffers"), load("rss")), parallel(groups)
    return result


def summary(root):
    for chip, (single, mem, groups) in reports(root).items():
        print(chip, "serial range, rANS, Zstd MB/s", *(round(m["mb_s"], 1) for m in single))
        for mode, r in mem.items():
            print(chip, mode, *(f"{k}={v:.3f}" for k, v in r.items()))
        print("limit groups parallel codec bytes MB/s speedup vs stack extra_pct")
        for (level, n, concurrent, codec), (size, rate) in groups.items():
            baseline, speed = groups[level, 1, False, "range"]
            print(level, n, concurrent, codec, size, round(rate, 1),
                  round(rate/speed, 3), round(100*(size/baseline-1), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--prepare-from", type=Path, metavar="CACHE")
    parser.add_argument("--measure", type=Path, metavar="RUST_TEST_BINARY")
    parser.add_argument("--collect", choices=CHIPS)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    if args.prepare_from or args.measure or args.collect:
        if not args.work:
            parser.error("provide --work to prepare, measure or collect")
        if args.prepare_from:
            prepare(args.prepare_from, args.work)
        if args.measure:
            measure(args.measure, args.work)
        if args.collect:
            collect(args.work/"measured", args.collect, args.results)
    else:
        summary(args.results)
