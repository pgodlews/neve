"""Verify raw-input hier2 trials against earlier streams and the public NVA1 reader."""
import argparse
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_trial import CHIPS, ROOT, cases, pool, timings, trial, write


def references():
    refs = {}
    for sample in pool.SETS:
        prefix = "adaptive" if sample == "dev" else "selection_"+sample
        lengths = {r["case"]: r for r in trial.read(ROOT/f"results/selection_{sample}_m5.csv")
                   if r["profile"] == "original"}
        for r in trial.read(ROOT/f"results/{prefix}_cases.csv"):
            key = r["index"]+"-"+r["level"]
            refs[sample, key] = r, lengths[key]
    return refs


def measure(binary, inputs, work, chip):
    test = "hier::entropy::write::adaptive::selection::workers::fast::plain::raw_arrays"
    for g in reversed(pool.SETS):
        out = work/chip/g
        out.mkdir(exist_ok=True, parents=True)
        env = dict(os.environ, NEVE_ENTROPY_ROOT=str((inputs/g).resolve()),
                   NEVE_ENTROPY_OUT=str(out.resolve()))
        subprocess.run([str(binary.resolve()), test, "--ignored", "--exact", "--test-threads=1"],
                       env=env, check=True)
        subprocess.run([str(binary.resolve()), test.replace("raw_arrays", "raw_speed"),
                        "--ignored", "--exact", "--test-threads=1"], env=env, check=True)
        with (out/"hashes").open("w") as f:
            for path in sorted([*out.glob("*.trial"), *out.glob("*.nva")]):
                print(sha256(path.read_bytes()).hexdigest(), path.name, file=f)


def collect(work, inputs):
    import numpy as np
    from neve import decompress_array

    records = []
    hashes = {}
    for chip in CHIPS:
        for sample in pool.SETS:
            lines = (work/chip/sample/"hashes").read_text().splitlines()
            files = {name: digest for digest, name in (s.split() for s in lines)}
            if len(files) != 120 or len(lines) != 120:
                raise ValueError("missing streams")
            if hashes.setdefault(sample, files) != files:
                raise ValueError("CPU outputs disagree")
    for (sample, key), r in cases(inputs).items():
        data = (work/"m5"/sample/(key+".nva")).read_bytes()
        stream = sha256(data).hexdigest()
        if hashes[sample][key+".nva"] != stream:
            raise ValueError("range stream changed")
        source = np.fromfile(inputs/sample/(key.split("-")[0]+".f32"), dtype="<f4")
        source = source.reshape(r["t"], r["y"], r["x"])
        y = decompress_array(data, backend="rust", threads=8)
        plane = decompress_array(data, index=-1, backend="rust")
        if y.shape != source.shape or not np.array_equal(plane, y[-1]):
            raise ValueError("wrong shape or plane")
        err = np.max(np.abs(y.astype(np.float64)-source))
        records.append(dict(sample=sample, case=key, target={0: 1, 5: 2, 6: 4, 7: 8}[data[5]],
                            nbytes=len(data), max_error=float(err), range_sha256=stream,
                            decoded_sha256=sha256(y.astype("<f4").tobytes()).hexdigest(),
                            trial_sha256=hashes[sample][key+".trial"]))
    return records


def audit(rows):
    expected = cases()
    refs = references()
    for row in rows:
        key = row["sample"], row["case"]
        if key not in expected:
            raise ValueError("extra or duplicate case")
        ref = expected.pop(key)
        hashes, lengths = refs[key]
        k = str(row["target"])
        if k not in ("1", "2", "4", "8"):
            raise ValueError("unsupported layout")
        n = int(row["nbytes"])
        if k != str(ref["target"]) or row["decoded_sha256"] != ref["decoded_sha256"]:
            raise ValueError("range and mixed trials differ in partition or reconstruction")
        if (n != int(lengths["range_"+k]) or n*100 > 108*int(lengths["range_1"])
                or row["range_sha256"] != hashes["range_"+k]
                or row["decoded_sha256"] != hashes["decoded_"+k]
                or row["trial_sha256"] != ref["trial_sha256"]):
            raise ValueError(f"size or digest mismatch {key}")
        error = float(row["max_error"])
        if not isfinite(error) or not 0 <= error <= float(ref["bound"]):
            raise ValueError("bound violation")
    if expected:
        raise ValueError("incomplete raw-input records")
    return sum(int(r["nbytes"]) for r in rows)


def paired(records, rows, expected):
    controls = {(r["sample"], r["case"]): r for r in rows}
    result = {}
    seen = set()
    for r in records:
        key, mode = (r["sample"], r["case"]), r["mode"]
        if key not in controls or mode not in ("range", "mixed") or (key, mode) in seen:
            raise ValueError("unexpected or duplicate timing")
        seen.add((key, mode))
        stream = controls[key]["range_sha256" if mode == "range" else "trial_sha256"]
        if r["stream_sha256"] != stream:
            raise ValueError("timed different stream")
        ref = expected[key]
        m = result.setdefault(key, dict(sample=key[0], field=key[1].split("-")[0],
                                        raw=4*ref["t"]*ref["y"]*ref["x"],
                                        ans=ref["codec"] == "rans"))
        m[mode+"_verified"] = timings(r, "verified", 4)
        m[mode+"_read"] = timings(r, "read", 6)
    if len(seen) != 2*len(expected):
        raise ValueError("incomplete timings")
    return list(result.values())


def reports(rows, root=ROOT/"results", work=None):
    expected = cases()
    data = {c: trial.read(root/f"plain_{c}.csv") if work is None else [
        dict(sample=g, **r) for g in pool.SETS for r in trial.read(work/c/g/"raw.csv")]
            for c in CHIPS}
    results = {c: paired(records, rows, expected) for c, records in data.items()}
    if work is not None:
        for c in CHIPS:
            write(root/f"plain_{c}.csv", data[c])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--chip", choices=CHIPS)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results/plain.csv")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--measure", type=Path)
    action.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if (args.measure or args.collect) and not (args.inputs and args.work):
        parser.error("measurement and collection require --inputs and --work")
    if args.measure:
        if not args.chip:
            parser.error("measurement requires --chip")
        measure(args.measure, args.inputs, args.work, args.chip)
    else:
        rows = collect(args.work, args.inputs) if args.collect else trial.read(args.output)
        print(len(rows), "checked cases,", audit(rows), "range bytes")
        results = reports(rows, args.output.parent, args.work if args.collect else None)
        if args.collect:
            write(args.output, rows)
        for chip, data in results.items():
            ci = pool.intervals(data, pairs=(("range_read", "mixed_read"),))
            lo, hi = ci["mixed_read"]
            print(chip, f"read gain interval {100*(lo-1):.2f}% to {100*(hi-1):.2f}%")
            for group in (data, [r for r in data if r["ans"]]):
                print(chip, len(group), "MB/s", *(f"{m}={pool.rate(group, m):.2f}" for m in
                      ("range_verified", "mixed_verified", "range_read", "mixed_read")))
                print("mixed gains", *(f"{op}={100*(pool.speed(group, 'range_'+op, 'mixed_'+op)-1):.2f}%"
                                       for op in ("verified", "read")))
