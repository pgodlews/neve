"""Reconstruct capped decisions and compare matched encoder costs."""
import argparse
from hashlib import sha256
from math import ceil, frexp, isfinite, prod
from pathlib import Path
from struct import unpack_from
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_summary as adaptive
from entropy_scaling import CHIPS, ROOT, timings, trial, write

SETS = ("dev", "transfer", "confirm")
MODES = ("original", "reuse", "screen")
PROBES = 4096


def continuity(raw, shape, bound):
    """Independent check of the integer score against the original floats."""
    t, h, w = shape
    if t < 2 or w < 3:
        return 0

    def residual(row, col):
        a, b, c = unpack_from("<fff", raw, (row*w+col)*4)
        return b-.5*(a+c)

    seed, gain = 42, 0
    for _ in range(PROBES):
        seed = (seed*6364136223846793005+1) % 2**64
        row, col = divmod((seed >> 32) % ((t-1)*h*(w-2)), w-2)
        error = residual(row+h, col)
        change = error-residual(row, col)
        gain += frexp(1+abs(error)/bound)[1]-frexp(1+abs(change)/bound)[1]
    return gain


def predict(shape, sizes, gain, mode, margin=1):
    """Return (target, codec), prediction passes, entropy replays, skipped targets."""
    joint = sizes[adaptive.JOINT]
    rate = 8*joint/prod(shape)
    reset = 256
    if rate < 1/16 or gain*20 > PROBES*rate:
        reset += ceil(min(.875, max(.125, rate/2))*prod(shape[1:])/8)
    passes, replays, skipped = 1, 0, 0
    for k in adaptive.targets(shape):
        if k == 1 and rate < 1.5:
            break
        if mode == "screen" and (adaptive.workers(shape[0], k)-1)*reset > (8*joint//100)*margin:
            skipped += 1
            continue
        passes += 1
        if rate >= 1.5:
            if 100*sizes[k, "rans"] <= 108*joint:
                return (k, "rans"), passes, replays, skipped
            if k == 1:
                break
            if mode == "original":
                passes += 1
            else:
                replays += 1
        if 100*sizes[k, "range"] <= 108*joint:
            return (k, "range"), passes, replays, skipped
    return adaptive.JOINT, passes, replays, skipped


def case_id(r):
    return r["index"]+"-"+r["level"]


def shape_of(r):
    return tuple(map(int, r["shape"].split("x")))


def audit(meta, samples, previous=None, margin=1):
    cases = {case_id(r): r for r in meta}
    if len(meta) != 60 or set(cases) != {f"{i}-{level}" for i in range(20) for level in adaptive.LEVELS}:
        raise ValueError("incomplete metadata")
    if len({r["source_sha256"] for r in meta}) != 20:
        raise ValueError("expected 20 fields")
    for i in range(20):
        group = [cases[f"{i}-{l}"] for l in adaptive.LEVELS]
        bounds = [float(r["bound"]) for r in group]
        if (not isfinite(bounds[0]) or not bounds[0] > bounds[1] > bounds[2] > 0
                or any(len({r[key] for r in group}) != 1 for key in ("shape", "source_sha256", "sample", "field"))):
            raise ValueError("inconsistent inputs")

    results, fingerprints = {}, {}
    for chip in CHIPS:
        data = samples[chip]
        if margin == 2:
            if any(r["profile"] == "screen" for r in data):
                raise ValueError("expected conservative screening")
            data = [dict(r, profile="screen") if r["profile"] == "guarded" else r for r in data]
        index = {(r["case"], r["profile"]): r for r in data}
        if len(data) != len(index) or set(index) != {(c, p) for c in cases for p in MODES}:
            raise ValueError("incomplete or duplicate profiles")
        records = []
        for key, m in cases.items():
            shape = shape_of(m)
            if len(shape) != 3 or min(shape) < 1:
                raise ValueError("invalid shape")
            adaptive.check_hash(m["source_sha256"])
            orig = index[key, "original"]
            sizes = {opt: int(orig[f"{opt[1]}_{opt[0]}"]) for opt in adaptive.OPTIONS}
            if min(sizes.values()) <= 0:
                raise ValueError("invalid stream size")
            choices, writes, reads, counts = {}, {}, {}, {}
            for mode in MODES:
                row = index[key, mode]
                gain = int(row["gain"])
                if (mode != "screen" and gain) or abs(gain) > 1024*PROBES:
                    raise ValueError("invalid continuity score")
                opt = int(row["target"]), row["codec"]
                stats = tuple(int(row[k]) for k in ("passes", "replays", "skipped"))
                if (opt, *stats) != predict(shape, sizes, gain, mode, margin):
                    raise ValueError("incorrect selection or work counts")
                if 100*sizes[opt] > 108*sizes[adaptive.JOINT]:
                    raise ValueError("exceeds cap")
                if any(sizes[k, c] != int(row[f"{c}_{k}"]) for k, c in adaptive.OPTIONS):
                    raise ValueError("inconsistent lengths")
                digest = row["trial_sha256"]
                adaptive.check_hash(digest)
                adaptive.check_hash(row["decoded_sha256"])
                if (row["decoded_sha256"] != m[f"decoded_{opt[0]}"]
                        or (opt[1] == "range" and digest != m[f"range_{opt[0]}"])):
                    raise ValueError("changed reference output")
                stamp = (opt, stats, gain, digest, tuple(sizes.values()))
                if fingerprints.setdefault((key, mode), stamp) != stamp:
                    raise ValueError("different cross-platform decisions or streams")
                if previous is not None:
                    if any(sizes[o] != int(previous[key, o]["nbytes"]) for o in adaptive.OPTIONS):
                        raise ValueError("different development lengths")
                    if digest != previous[key, opt]["trial_sha256"]:
                        raise ValueError("different development stream")
                choices[mode], counts[mode] = opt, stats
                writes[mode] = timings(row, "write", 3)
                if mode != "reuse":
                    reads[mode] = timings(row, "read", 6)
                elif any(row[f"read_ns_{i}"] for i in range(1, 7)):
                    raise ValueError("unexpected reuse timing")
                if opt == choices["original"] and digest != orig["trial_sha256"]:
                    raise ValueError("stream changed for identical choice")
            if (choices["original"], counts["original"][0]) != adaptive.bounded(shape, sizes):
                raise ValueError("original search mismatch")
            if choices["reuse"] != choices["original"]:
                raise ValueError("replay changed decisions")
            records.append(dict(case=key, raw=4*prod(shape), sizes=sizes, writes=writes,
                                shape=shape, gain=int(index[key, "screen"]["gain"]),
                                reads=reads, choices=choices, counts=counts))
        results[chip] = records
    return results


def collect(directory, output):
    data = {}
    for group in SETS:
        meta = trial.read(directory/group/"cases.csv")
        if group == "dev":
            existing = trial.read(ROOT/"results/adaptive_cases.csv")
            if meta != [{k: v for k, v in r.items() if k != "hits"} for r in existing]:
                raise ValueError("development fixtures changed")
        else:
            data[group+"_cases"] = meta
        scores = {}
        for r in meta:
            raw = (directory/group/(r["index"]+".f32")).read_bytes()
            if sha256(raw).hexdigest() != r["source_sha256"]:
                raise ValueError("source changed")
            for k in adaptive.TARGETS:
                reference = directory/group/f"{case_id(r)}-{k}.nva"
                if sha256(reference.read_bytes()).hexdigest() != r[f"range_{k}"]:
                    raise ValueError("reference stream changed")
            scores[case_id(r)] = continuity(raw, shape_of(r), float(r["bound"]))
        for chip in CHIPS:
            rows = trial.read(directory/chip/group/"selection.csv")
            if any(scores[r["case"]] != int(r["gain"]) for r in rows if r["profile"] in ("screen", "guarded")):
                raise ValueError("spatial probe disagrees")
            data[group+"_"+chip] = rows
    assemble(data.__getitem__)
    output.mkdir(exist_ok=True, parents=True)
    for key, records in data.items():
        write(output/f"selection_{key}.csv", records)


def assemble(load):
    dev = trial.read(ROOT/"results/adaptive_cases.csv")
    meta = {g: dev if g == "dev" else load(g+"_cases") for g in SETS}
    if len({r["source_sha256"] for rows in meta.values() for r in rows}) != 20*len(SETS):
        raise ValueError("overlapping fields")
    prior = {(r["case"], (int(r["target"]), r["codec"])): r
             for r in trial.read(ROOT/"results/adaptive_m5_reads.csv")}
    return {g: audit(meta[g], {c: load(g+"_"+c) for c in CHIPS},
                     prior if g == "dev" else None, 2 if g == "confirm" else 1) for g in SETS}


def reports(root=ROOT/"results"):
    return assemble(lambda k: trial.read(root/f"selection_{k}.csv"))


def metrics(rows, mode):
    raw = sum(r["raw"] for r in rows)
    base = sum(r["writes"]["original"] for r in rows)
    time = sum(r["writes"][mode] for r in rows)
    joint = sum(r["sizes"][adaptive.JOINT] for r in rows)
    size = sum(r["sizes"][r["choices"][mode]] for r in rows)
    worst = max(r["sizes"][r["choices"][mode]]/r["sizes"][adaptive.JOINT] for r in rows)
    passes, replays, skipped = (sum(r["counts"][mode][j] for r in rows) for j in range(3))
    changed = [r for r in rows if r["choices"][mode] != r["choices"]["original"]]
    # Assign identical streams their common baseline time. This isolates
    # the read cost of making a different layout or entropy decision.
    original = sum(r["reads"]["original"] for r in rows)
    delta = sum(r["reads"][mode]-r["reads"]["original"] for r in changed)
    return dict(passes=passes, replays=replays, skipped=skipped, changed=len(changed),
                write_mb_s=raw*1000/time, saved=100*(1-time/base), extra=100*(size/joint-1),
                worst=100*(worst-1), read_delta=100*(original/(original+delta)-1))


def replay(rows, margin):
    """Count hypothetical passes and decisions only, without predicting timings."""
    projected = [predict(r["shape"], r["sizes"], r["gain"], "screen", margin) for r in rows]
    changed = sum(o[0] != r["choices"]["original"] for o, r in zip(projected, rows, strict=True))
    return sum(o[1] for o in projected), changed


def show(results):
    for group, hosts in results.items():
        for chip, rows in hosts.items():
            if chip == "m5":
                for margin in (1, 2):
                    passes, changed = replay(rows, margin)
                    print(group, "replay", margin, "passes", passes, "changed", changed)
            for mode in MODES:
                stats = metrics(rows, mode)
                label = "guarded" if group == "confirm" and mode == "screen" else mode
                print(group, chip, label, *(f"{k}={round(v, 3)}" for k, v in stats.items()))
            fallback = [r for r in rows if r["counts"]["reuse"][1]]
            if fallback:
                print("fallback cases", len(fallback), "reuse saved %",
                      round(metrics(fallback, "reuse")["saved"], 2))


    for chip in CHIPS:
        rows = [r for g in SETS for r in results[g][chip]]
        fallback = [r for r in rows if r["counts"]["reuse"][1]]
        print(chip, "overall reuse saved %", round(metrics(rows, "reuse")["saved"], 2),
              "fallback cases", len(fallback), "saved %", round(metrics(fallback, "reuse")["saved"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="WORK")
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.results)
    show(reports(args.results))
