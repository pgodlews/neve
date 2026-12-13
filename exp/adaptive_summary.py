"""Audit adaptive decisions independently and summarize matched in-memory timings."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isfinite, prod
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entropy_adaptive import CHIPS, LEVELS, TARGETS
from entropy_scaling import ROOT, timings, trial, write

JOINT = (1, "range")
OPTIONS = tuple((k, coder) for k in TARGETS for coder in ("range", "rans"))
PROFILES = ("joint", "fixed8", "quick", "bounded")


def sample_hits(data, width, eb):
    """Repeat the Rust spatial probe on the original little-endian float32 bytes."""
    from struct import unpack_from

    seed = 42
    hits = 0
    interior = len(data)//4//width*(width-2)
    for _ in range(4096):
        seed = (seed*6364136223846793005+1) % (1 << 64)
        row, col = divmod((seed >> 32) % interior, width-2)
        left, mid, right = unpack_from("<fff", data, (row*width+col)*4)
        hits += abs(mid-(left+right)/2) > eb
    return hits


def collect(directory, output):
    inputs = directory/"inputs"
    cases = trial.read(inputs/"cases.csv")
    for r in cases:
        data = (inputs/(r["index"]+".f32")).read_bytes()
        if sha256(data).hexdigest() != r["source_sha256"]:
            raise ValueError("source hash changed")
        r["hits"] = sample_hits(data, int(r["shape"].split("x")[-1]), float(r["bound"]))
    samples = {f"{chip}_{op}": trial.read(directory/chip/(op+".csv"))
               for chip in CHIPS for op in ("reads", "writes")}
    audit(cases, samples)
    output.mkdir(exist_ok=True, parents=True)
    for stem, rows in dict(cases=cases, **samples).items():
        write(output/f"adaptive_{stem}.csv", rows)


def workers(planes, k):
    depth = (planes+k-1)//k
    return (planes+depth-1)//depth


def targets(shape, limit=8):
    for k in reversed(TARGETS):
        count = workers(shape[0], k)
        if k == 1 or (workers(shape[0], k//2) < count <= limit and prod(shape) >= 65536*count):
            yield k


def bounded(shape, sizes, percent=8, entropy=True):
    """Reconstruct the trial order and exact integer byte comparison."""
    joint = sizes[JOINT]
    ans = entropy and 16*joint >= 3*prod(shape)
    attempts = 1
    for k in targets(shape):
        for coder in (("rans", "range") if ans else ("range",)):
            opt = (k, coder)
            if opt == JOINT:
                break
            attempts += 1
            if 100*sizes[opt] <= (100+percent)*joint:
                return opt, attempts
    return JOINT, attempts


def decisions(shape, sizes, hits):
    if not 0 <= hits <= 4096:
        raise ValueError("invalid sample count")
    ans = hits >= 1024
    quick = next(targets(shape, 8 if ans else 4)), "rans" if ans else "range"
    return dict(joint=(JOINT, 1), fixed8=((8, "rans"), 1), quick=(quick, 1),
                bounded=bounded(shape, sizes))


def check_hash(value):
    if len(value) != 64 or len(bytes.fromhex(value)) != 32:
        raise ValueError("invalid digest")


def audit(cases, samples):
    inputs = {r["index"]+"-"+r["level"]: r for r in cases}
    if len(cases) != 60 or set(inputs) != {f"{i}-{level}" for i in range(20) for level in LEVELS}:
        raise ValueError("incomplete case manifest")
    if len({r["source_sha256"] for r in cases}) != 20:
        raise ValueError("expected 20 distinct inputs")
    for i in range(20):
        group = [inputs[f"{i}-{level}"] for level in LEVELS]
        bounds = [float(r["bound"]) for r in group]
        if (not isfinite(bounds[0]) or not bounds[0] > bounds[1] > bounds[2] > 0
                or any(len({r[key] for r in group}) != 1
                       for key in ("sample", "field", "source_sha256", "shape"))):
            raise ValueError("inconsistent field or bound")
    reference = {}
    reports = {}
    for chip in CHIPS:
        reads = samples[chip+"_reads"]
        writes = samples[chip+"_writes"]
        by_case = {(r["case"], (int(r["target"]), r["codec"])): r for r in reads}
        measured = {(r["case"], r["profile"], int(r["run"])): r for r in writes}
        if len(reads) != len(by_case) or set(by_case) != {(c, o) for c in inputs for o in OPTIONS}:
            raise ValueError("incomplete or duplicate reads")
        if len(writes) != len(measured) or set(measured) != {
                (c, p, i) for c in inputs for p in PROFILES for i in range(1, 5)}:
            raise ValueError("incomplete or duplicate writes")

        rows = []
        for case, meta in inputs.items():
            shape = tuple(map(int, meta["shape"].split("x")))
            if len(shape) != 3 or min(shape) < 1:
                raise ValueError("unexpected dimensions")
            check_hash(meta["source_sha256"])
            sizes, ns = {}, {}
            for opt in OPTIONS:
                k, coder = opt
                r = by_case[case, opt]
                sizes[opt] = int(r["nbytes"])
                ns[opt] = timings(r, "decode", 8)
                check_hash(r["trial_sha256"])
                check_hash(r["decoded_sha256"])
                if sizes[opt] <= 0 or int(r["workers"]) != workers(shape[0], k):
                    raise ValueError("invalid size or worker count")
                if (r["decoded_sha256"] != meta[f"decoded_{k}"]
                        or (coder == "range" and r["trial_sha256"] != meta[f"range_{k}"])):
                    raise ValueError("changed reference")
                stamp = sizes[opt], r["trial_sha256"]
                if reference.setdefault((case, opt), stamp) != stamp:
                    raise ValueError("different cross-platform streams")
            expected = decisions(shape, sizes, int(meta["hits"]))
            costs, chosen = {}, {}
            for profile, (opt, attempts) in expected.items():
                times = []
                for run in range(1, 5):
                    r = measured[case, profile, run]
                    if ((int(r["target"]), r["codec"]) != opt or int(r["attempts"]) != attempts
                            or int(r["write_ns"]) <= 0):
                        raise ValueError("unexpected decision or timing")
                    times.append(int(r["write_ns"]))
                costs[profile] = median(times)
                chosen[profile] = opt
            if sizes[chosen["bounded"]]*100 > sizes[JOINT]*108:
                raise ValueError("budget exceeded")
            # Counterfactuals use the measured bytes and reads only.
            chosen.update({f"{k}-{c}": (k, c) for k, c in OPTIONS})
            chosen["fixed8_cap"] = ((8, "rans") if 100*sizes[8, "rans"] <= 108*sizes[JOINT]
                                    else JOINT)
            chosen["range_cap"] = bounded(shape, sizes, entropy=False)[0]
            chosen["quick_range"] = chosen["quick"][0], "range"
            chosen["quick_rans"] = chosen["quick"][0], "rans"
            chosen["oracle"] = min((o for o in OPTIONS if 100*sizes[o] <= 108*sizes[JOINT]),
                                   key=ns.get)
            for percent in (0, 4, 8, 12, 16):
                chosen[f"cap{percent}"] = bounded(shape, sizes, percent)[0]
            rows.append(dict(meta=meta, sizes=sizes, ns=ns, costs=costs, chosen=chosen,
                             attempts=expected["bounded"][1], raw=4*prod(shape)))
        reports[chip] = rows
    return reports


def reports(root=ROOT/"results"):
    def load(stem):
        return trial.read(root/f"adaptive_{stem}.csv")

    return audit(load("cases"), {f"{c}_{op}": load(f"{c}_{op}")
                                 for c in CHIPS for op in ("reads", "writes")})


def metrics(rows, profile):
    raw = sum(r["raw"] for r in rows)
    joint = sum(r["sizes"][JOINT] for r in rows)
    control = sum(r["ns"][JOINT] for r in rows)
    sizes = [r["sizes"][r["chosen"][profile]] for r in rows]
    elapsed = sum(r["ns"][r["chosen"][profile]] for r in rows)
    growth = [sz/r["sizes"][JOINT]-1 for sz, r in zip(sizes, rows, strict=True)]
    out = dict(count=len(rows), extra=100*(sum(sizes)/joint-1), worst=100*max(growth),
               over=sum(sz*100 > 108*r["sizes"][JOINT] for sz, r in zip(sizes, rows, strict=True)),
               speed=control/elapsed, read=raw*1000/elapsed,
               choices=Counter(r["chosen"][profile] for r in rows))
    if profile in PROFILES:
        cost = sum(r["costs"][profile] for r in rows)
        base = sum(r["costs"]["joint"] for r in rows)
        out.update(write=raw*1000/cost, write_ratio=cost/base)
        if control > elapsed:
            out["payback"] = max(0., (cost-base)/(control-elapsed))
    return out


def show(results):
    for chip, rows in results.items():
        print(chip, "profile extra% worst% over8 read_MB/s speed write_MB/s write_ratio payback")
        for profile in rows[0]["chosen"]:
            m = metrics(rows, profile)
            print(profile, *(round(m[k], 3) for k in (
                "extra", "worst", "over", "read", "speed", "write", "write_ratio", "payback") if k in m))
        cap = metrics(rows, "bounded")["read"]
        print("bounded percent of fastest eligible", round(100*cap/metrics(rows, "oracle")["read"], 2))
        print("bounded percent gain over range-only search",
              round(100*(cap/metrics(rows, "range_cap")["read"]-1), 2))
        print("bounded attempts", sum(r["attempts"] for r in rows))
        for p in ("quick", "bounded"):
            print(p, metrics(rows, p)["choices"])
            for level in LEVELS:
                m = metrics([r for r in rows if r["meta"]["level"] == level], p)
                print(level, *(round(m[k], 3) for k in ("extra", "over", "speed", "write_ratio")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="WORK")
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.results)
    show(reports(args.results))
