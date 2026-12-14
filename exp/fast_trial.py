"""Reproduce and audit shared scratch, exact reference and matched native controls."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
import os
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_trial as pool
from entropy_scaling import CHIPS, ROOT, timings, trial, write

WRITERS = ("pool", "slab", "pipe")
NATIVE = ("sz3", "zfp")


def cases(inputs=None):
    expected = pool.controls()
    result = {}
    for sample in pool.SETS:
        prefix = "adaptive" if sample == "dev" else "selection_"+sample
        for row in trial.read(ROOT/f"results/{prefix}_cases.csv"):
            case = row["index"]+"-"+row["level"]
            raw, ref = expected[sample, case]
            t, y, x = map(int, row["shape"].split("x"))
            if inputs is not None:
                data = (inputs/sample/(row["index"]+".f32")).read_bytes()
                if len(data) != raw or sha256(data).hexdigest() != row["source_sha256"]:
                    raise ValueError("source mismatch")
            if raw != 4*t*y*x or (sample, case) in result:
                raise ValueError("incorrect shape or duplicate case")
            result[sample, case] = dict(sample=sample, case=case, t=t, y=y, x=x,
                                        bound=row["bound"], **ref)
    if result.keys() != expected.keys():
        raise ValueError("missing case")
    return result


def plan(path, inputs=None):
    fields = ("sample", "case", "target", "t", "y", "x", "bound")
    write(path, [{k: r[k] for k in fields} for r in cases(inputs).values()])


def measure(work, inputs, chip, binary, native):
    out = work/chip
    out.mkdir(exist_ok=True, parents=True)
    plan(out/"plan.csv", inputs)
    for sample in reversed(pool.SETS):
        (out/sample).mkdir(exist_ok=True)
        env = dict(os.environ, NEVE_ENTROPY_ROOT=str((inputs/sample).resolve()),
                   NEVE_ENTROPY_OUT=str((out/sample).resolve()))
        subprocess.run([str(binary.resolve()),
                        "hier::entropy::write::adaptive::selection::workers::fast::fast_io",
                        "--ignored", "--exact", "--test-threads=1"], env=env, check=True)
    write(out/"rss.csv", list(pool.entropy_rss.measure(binary, inputs/"dev", fast=True)))
    subprocess.run([str(native.resolve()), out/"plan.csv", inputs, out/"rivals.csv"], check=True)


def audit(rows, rivals, reference):
    metrics = {}
    seen = set()
    for records, modes in ((rows, WRITERS), (rivals, NATIVE)):
        for r in records:
            key = r["sample"], r["case"]
            name = r["mode"] if modes == WRITERS else r["codec"]
            if key not in reference or name not in modes or (key, name) in seen:
                raise ValueError("unexpected or duplicate case")
            seen.add((key, name))
            ref = reference[key]
            m = metrics.setdefault(key, dict(field=key[1].split("-")[0], raw=4*ref["t"]*ref["y"]*ref["x"], **ref))
            error = float(r["max_error"])
            if not isfinite(error) or error < 0 or int(r["nbytes"]) < 1:
                raise ValueError("bad reconstruction or size")
            if name in WRITERS:
                for k in ("target", "codec", "nbytes", "trial_sha256", "decoded_sha256"):
                    if str(ref[k]) != r[k]:
                        raise ValueError(f"changed {k}")
                if error > float(ref["bound"]) or error != m.setdefault("max_error", error):
                    raise ValueError("changed or out-of-bound reconstruction")
                if any(int(r[f"verified_ns_{i}"]) <= int(r[f"encode_ns_{i}"]) for i in range(1, 4)):
                    raise ValueError("verification must include encoding")
                m[name+"_verified"] = timings(r, "verified", 3)
                m[name+"_encode"] = timings(r, "encode", 3)
            else:
                if int(r["groups"]) != ref["groups"]:
                    raise ValueError("unmatched group count")
                m[name+"_bytes"] = int(r["nbytes"])
                m[name+"_error"] = error
                m[name+"_encode"] = timings(r, "encode", 4)
            if name != "pipe":
                m[name+"_read"] = timings(r, "read", 6)
            elif any(r[f"read_ns_{i}"] != "" for i in range(1, 7)):
                raise ValueError("pipe shares the slab reader")
    if len(seen) != len(reference)*(len(WRITERS)+len(NATIVE)):
        raise ValueError("incomplete benchmark")
    return metrics


def reports(root=ROOT/"results", work=None):
    ref = cases()
    expected = pool.controls()
    runs, peaks, files = {}, {}, {}
    rss = trial.read(root/"fast_rss.csv") if work is None else [
        dict(chip=c, **r) for c in CHIPS for r in trial.read(work/c/"rss.csv")]
    if len(rss) != 6*len(CHIPS)*len(WRITERS):
        raise ValueError("wrong peak sample count")
    files["fast_rss.csv"] = rss
    for chip in CHIPS:
        name, native = f"fast_{chip}.csv", f"matched_{chip}.csv"
        files[name] = trial.read(root/name) if work is None else [
            dict(sample=g, **r) for g in pool.SETS for r in trial.read(work/chip/g/"fast.csv")]
        files[native] = trial.read(root/native if work is None else work/chip/"rivals.csv")
        runs[chip] = audit(files[name], files[native], ref)
        peaks[chip] = pool.memory([r for r in rss if r["chip"] == chip], expected, WRITERS)
    for key in ref:
        if len({runs[c][key]["max_error"] for c in CHIPS}) != 1:
            raise ValueError("cross-platform error mismatch")
    if work is not None:
        root.mkdir(parents=True, exist_ok=True)
        for name, rows in files.items():
            write(root/name, rows)
    return runs, peaks


def common(runs):
    return [key for key in runs[CHIPS[0]] if all(
        host[key][name+"_error"] <= float(host[key]["bound"])
        for host in runs.values() for name in NATIVE)]


def show(runs, peaks):
    valid = common(runs)
    for chip, host in runs.items():
        rows = list(host.values())
        print(chip, len(rows), "verified cases. Peak MiB",
              *(f"{m}={v:.2f}" for m, v in peaks[chip].items()))
        for name in WRITERS:
            print(name, *(f"{op}={pool.rate(rows, name+'_'+op):.2f}" for op in
                          ("encode", "verified", "read") if name != "pipe" or op != "read"))
        ci = pool.intervals(rows, pairs=(("pool_encode", "pipe_encode"),
                                         ("pool_verified", "pipe_verified")))
        for op, (lo, hi) in ci.items():
            print(op, f"gain interval {100*(lo-1):.2f}% to {100*(hi-1):.2f}%")
        for name in NATIVE:
            failed = [key for key, r in host.items() if r[name+"_error"] > float(r["bound"])]
            print(name, len(failed), "bound failures", failed[:5])
        paired = [host[k] for k in valid]
        print(len(paired), "common cases")
        if len(paired) == len(rows):
            for name, (lo, hi) in pool.intervals(rows, pairs=[
                    ("nbytes", m+"_bytes") for m in NATIVE]).items():
                print(name, f"saving interval {100*(1-hi):.2f}% to {100*(1-lo):.2f}%")
        if paired:
            for name in ("pipe", *NATIVE):
                size = "nbytes" if name == "pipe" else name+"_bytes"
                reader = "slab" if name == "pipe" else name
                print(name, sum(r[size] for r in paired), "bytes, encode/read MB/s",
                      f"{pool.rate(paired, name+'_encode'):.2f}",
                      f"{pool.rate(paired, reader+'_read'):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--chip", choices=CHIPS)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true")
    action.add_argument("--measure", nargs=2, type=Path, metavar=("RUST_TEST", "NATIVE"))
    action.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.plan:
        plan(args.plan, args.inputs)
    elif args.measure:
        if not (args.chip and args.work and args.inputs):
            parser.error("measure requires --chip, --inputs and --work")
        measure(args.work, args.inputs, args.chip, *args.measure)
    else:
        if args.collect and not args.work:
            parser.error("collect requires --work")
        show(*reports(args.results, args.work if args.collect else None))
