"""Measure and audit persistent workers for guarded hier2 reads and writes."""
import argparse
from pathlib import Path
from random import Random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection_summary as selection
import entropy_rss
from entropy_scaling import CHIPS, ROOT, timings, trial, write

SETS = selection.SETS
READ = ("scoped", "joined", "direct")
WRITE = ("serial_encode", "pool_encode", "serial_verified", "pool_verified")
PAIRS = (("scoped", "joined"), ("scoped", "direct"),
         ("serial_encode", "pool_encode"), ("serial_verified", "pool_verified"))


def measure(inputs, work, binary, chip):
    import os
    import subprocess

    for group in ("confirm", "transfer", "dev"):
        out = work/chip/group
        out.mkdir(exist_ok=True, parents=True)
        env = dict(os.environ, NEVE_ENTROPY_ROOT=str((inputs/group).resolve()),
                   NEVE_ENTROPY_OUT=str(out.resolve()))
        subprocess.run([str(binary.resolve()),
                        "hier::entropy::write::adaptive::selection::workers::pooled_io",
                        "--ignored", "--exact", "--test-threads=1"], env=env, check=True)
        if len(trial.read(out/"pool.csv")) != 60:
            raise ValueError("incomplete worker benchmark")
    write(work/chip/"rss.csv", list(entropy_rss.measure(binary, inputs/"dev", pool=True)))


def controls():
    """The earlier unpruned search hashes are independent fixed-stream controls."""
    expected = {}
    for group, hosts in selection.reports().items():
        refs = {r["case"]: r for r in trial.read(ROOT/f"results/selection_{group}_m5.csv")
                if r["profile"] == "original"}
        for r in hosts["m5"]:
            choice, passes, replays, skipped = selection.predict(r["shape"], r["sizes"], r["gain"],
                                                                "screen", 2)
            if choice != r["choices"]["original"]:
                raise ValueError("conservative policy requires another reference")
            k, codec = choice
            ref = refs[r["case"]]
            expected[group, r["case"]] = (r["raw"], dict(
                target=k, codec=codec, groups=selection.adaptive.workers(r["shape"][0], k),
                passes=passes, replays=replays, skipped=skipped, nbytes=r["sizes"][choice],
                trial_sha256=ref["trial_sha256"], decoded_sha256=ref["decoded_sha256"]))
    return expected


def audit(records, expected):
    result = {}
    for r in records:
        key = r["sample"], r["case"]
        if key not in expected or key in result:
            raise ValueError("unexpected or duplicate worker case")
        raw, ref = expected[key]
        for name, value in ref.items():
            if r[name] != str(value):
                raise ValueError(f"changed {name} in {key}")
        for worker in ("serial", "pool"):
            for run in range(1, 5):
                if int(r[f"{worker}_encode_ns_{run}"]) >= int(r[f"{worker}_verified_ns_{run}"]):
                    raise ValueError("verification timer must include encoding")
        metrics = {p: timings(r, p, 9 if p in READ else 4) for p in READ+WRITE}
        result[key] = dict(raw=raw, sample=key[0], field=key[1].split("-")[0], **ref, **metrics)
    if result.keys() != expected.keys():
        raise ValueError("incomplete worker trials")
    return [result[k] for k in sorted(result)]


def collect(work, output):
    expected = controls()
    rows = {chip: [dict(sample=g, **r) for g in SETS for r in trial.read(work/chip/g/"pool.csv")]
            for chip in CHIPS}
    peaks = {chip: trial.read(work/chip/"rss.csv") for chip in CHIPS}
    for chip, records in rows.items():
        audit(records, expected)
        memory(peaks[chip], expected)
    output.mkdir(parents=True, exist_ok=True)
    for chip, records in rows.items():
        write(output/f"pool_{chip}.csv", records)
    write(output/"pool_rss.csv", [dict(chip=c, **r) for c in CHIPS for r in peaks[c]])


def memory(rows, expected, modes=("serial", "pool")):
    if len(rows) != 6*len(modes) or {(r["mode"], int(r["run"])) for r in rows} != {
            (mode, i) for mode in modes for i in range(1, 7)}:
        raise ValueError("missing memory probes")
    _, ref = expected["dev", "16-tight"]
    for r in rows:
        if (int(r["rss_bytes"]) <= 0 or int(r["nbytes"]) != ref["nbytes"]
                or r["trial_sha256"] != ref["trial_sha256"]):
            raise ValueError("invalid memory probe")
    return {m: median(int(r["rss_bytes"]) for r in rows if r["mode"] == m)/2**20 for m in modes}


def peaks(root=ROOT/"results"):
    ref = controls()
    rows = trial.read(root/"pool_rss.csv")
    if len(rows) != 36:
        raise ValueError("unexpected memory record count")
    return {c: memory([r for r in rows if r["chip"] == c], ref) for c in CHIPS}


def reports(root=ROOT/"results"):
    expected = controls()
    return {chip: audit(trial.read(root/f"pool_{chip}.csv"), expected) for chip in CHIPS}


def rate(rows, mode):
    return 1000*sum(r["raw"] for r in rows)/sum(r[mode] for r in rows)


def speed(rows, control, mode):
    return sum(r[control] for r in rows)/sum(r[mode] for r in rows)


def intervals(rows, draws=4000, pairs=PAIRS):
    """Resample fields within sets, always keeping their three bounds together."""
    fields = tuple(dict.fromkeys(name for pair in pairs for name in pair))
    if len({mode for _, mode in pairs}) != len(pairs):
        raise ValueError("each measured mode needs a unique denominator")
    rng = Random(6401)
    by_set = {g: {} for g in SETS}
    for r in rows:
        totals = by_set[r["sample"]].setdefault(r["field"], [0.] * len(fields))
        for i, p in enumerate(fields):
            totals[i] += r[p]
    strata = [list(group.values()) for group in by_set.values()]
    estimates = {mode: [] for _, mode in pairs}
    for _ in range(draws):
        picked = [x for values in strata for x in rng.choices(values, k=len(values))]
        sums = dict(zip(fields, map(sum, zip(*picked)), strict=True))
        for control, mode in pairs:
            estimates[mode].append(sums[control]/sums[mode])
    for ratios in estimates.values():
        ratios.sort()
    return {k: (v[draws//40], v[draws-1-draws//40]) for k, v in estimates.items()}


def show(results):
    for chip, rows in results.items():
        print(chip, len(rows), "cases", sum(r["raw"] for r in rows), "input bytes")
        print("MB/s", *(f"{k}={rate(rows, k):.2f}" for k in READ+WRITE))
        ci = intervals(rows)
        for control, mode in PAIRS:
            lo, hi = ci[mode]
            wins = sum(r[mode] < r[control] for r in rows)
            print(f"{mode}/{control} {speed(rows, control, mode):.4f} [{lo:.4f}, {hi:.4f}] wins={wins}")
        for name in (*SETS, "split", "single"):
            if name in SETS:
                sub = [r for r in rows if r["sample"] == name]
            else:
                sub = [r for r in rows if (r["groups"] > 1) == (name == "split")]
            print(name, len(sub), *(f"{speed(sub, a, b):.4f}" for a, b in PAIRS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--measure", type=Path, metavar="RUST_TEST_BINARY")
    parser.add_argument("--chip", choices=CHIPS)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    if (args.measure or args.collect) and not args.work:
        parser.error("measure and collect require --work")
    if args.measure:
        if not (args.chip and args.inputs):
            parser.error("measure requires --chip and --inputs")
        measure(args.inputs, args.work, args.measure, args.chip)
    if args.collect:
        collect(args.work, args.results)
    if args.collect or not args.measure:
        show(reports(args.results))
        for chip, peak in peaks(args.results).items():
            print(chip, "peak MiB", *(f"{k}={v:.2f}" for k, v in peak.items()))
