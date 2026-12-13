"""Recalculate the registered and secondary comparisons using only CSV files."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean, median

RESULTS = Path(__file__).resolve().parents[1]/"results"


def read(name):
    with (RESULTS/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def collect(names=("independent", "independent_cliz", "independent_guard", "mgard_huffman")):
    groups = defaultdict(dict)
    for name in names:
        for row in read(name):
            key = tuple(row[k] for k in ("family", "sample", "field", "fraction"))
            g = groups[key]
            if row["codec"] in g:
                raise ValueError(f"duplicate trial {key}")
            g[row["codec"]] = row
    return groups


def size(row):
    return int(row["nbytes"])


def primary(name):
    return not name.endswith(("-guard", "-huffman"))


def complete(g):
    return all(int(v["passed"]) for k, v in g.items() if primary(k))


def compare(groups, policy="auto", extra=False):
    sizes, reference, savings, winners = [], [], {}, Counter()
    for key, g in groups.items():
        experiment = g["hier2-"+policy]
        if not int(experiment["passed"]):
            raise ValueError(f"hier2 failed {key}")
        best = min((r for c, r in g.items() if not c.startswith("hier2-") and
                    (extra or primary(c)) and int(r["passed"])), key=size)
        sizes.append(size(experiment))
        reference.append(size(best))
        winners[best["codec"]] += 1
        savings[key] = 100*(1-sizes[-1]/reference[-1])
    worst = min(savings, key=savings.get)
    return dict(cases=len(savings), wins=sum(v > 0 for v in savings.values()),
                nbytes=sum(sizes), control=sum(reference), saved=100*(1-sum(sizes)/sum(reference)),
                median=median(savings.values()), worst=savings[worst], case=worst, winners=dict(winners))


def performance():
    records = defaultdict(list)
    for row in read("independent_speed"):
        records[row["codec"], int(row["workers"])].append(row)
    for key, rows in records.items():
        def med(field):
            return median(int(r[field]) for r in rows)
        yield (*key, med("stored_bytes"), med("indexed"), med("raw_bytes")*1e3/med("write_ns"),
               med("raw_bytes")*1e3/med("read_ns"), med("plane_ns")/1e6,
               med("max_worker_rss")/2**20, med("sum_worker_peaks")/2**20)


def transfer_summary():
    groups = collect(("transfer",))
    for family in ("roms", "nyx", "f3"):
        g = {k: v for k, v in groups.items() if k[0] == family}
        print(family, compare(g), "extra controls", compare(g, extra=True)["saved"])
    print("all pass", compare({k: g for k, g in groups.items() if complete(g)}))
    relative = defaultdict(dict)
    for row in read("nyx_relative"):
        relative[row["field"], row["relative_limit"]][row["codec"]] = row
    print("Nyx relative", compare(relative))


def sensitivity(groups):
    """Descriptive checks using whole families and tolerance strata."""
    sources = sorted({k[0] for k in groups})
    equally_weighted = mean(compare({k: v for k, v in groups.items() if k[0] == f})["saved"]
                            for f in sources)
    omitted = {f: compare({k: v for k, v in groups.items() if k[0] != f})["saved"]
               for f in sources}
    by_limit = {r: compare({k: v for k, v in groups.items() if k[3] == r})["saved"]
                for r in sorted({k[3] for k in groups})}
    return equally_weighted, omitted, by_limit


def group_comparison():
    """Four-process grouped read rates and paired sizes at each tolerance."""
    rows, times = read("group_control"), read("group_times")
    for fraction in dict.fromkeys(r["fraction"] for r in rows):
        cases = [r for r in rows if r["fraction"] == fraction]
        sizes, rates = {}, {}
        for method in ("hier2", "sz3"):
            if not all(0 <= float(r[method+"_error"]) <= float(r["bound"]) for r in cases):
                raise ValueError(f"failed group bound {method} {fraction}")
            sizes[method] = sum(int(r[method+"_bytes"]) for r in cases)
            raw = sum(int(r["raw_bytes"]) for r in cases)
            trials = [t for t in times if t["fraction"] == fraction and t["method"] == method]
            if not trials or any(int(t["raw_bytes"]) != raw or int(t["stored_bytes"]) != sizes[method]
                                 or t["workers"] != "4" for t in trials):
                raise ValueError("timing records differ from grouped streams")
            rates[method] = raw*1000/median(int(t["decode_ns"]) for t in trials)
        yield dict(fraction=fraction, sizes=sizes, rates=rates,
                   wins=sum(int(r["hier2_bytes"]) < int(r["sz3_bytes"]) for r in cases),
                   saved=100*(1-sizes["hier2"]/sizes["sz3"]))


def main():
    groups = collect()
    print("equal family mean, omit one family, grouped by tolerance", sensitivity(groups))
    for trial in group_comparison():
        print("four groups", trial)
    for family in dict.fromkeys(k[0] for k in groups):
        print(family, compare({k: g for k, g in groups.items() if k[0] == family}))
    for policy in ("auto", "balanced", "stack", "slices"):
        print(policy, compare(groups, policy))
    print("all pass", compare({k: g for k, g in groups.items() if complete(g)}))
    print("extra controls", compare(groups, extra=True))
    print("failures", Counter((k, r["failure"]) for g in groups.values()
                              for k, r in g.items() if not int(r["passed"])))
    print("method, workers, bytes, indexed, write MB/s, read MB/s, plane ms, max and sum peak MiB")
    for trial in performance():
        print(*[round(v, 2) if isinstance(v, float) else v for v in trial])
    rows = read("continuity")
    for field in ("air", "density", "vx"):
        for step in (1, 2, 4, 8, 16, 32):
            g = [r for r in rows if r["field"] == field and int(r["step"]) == step]
            def total(key):
                return sum(int(r[key]) for r in g)
            print(field, step, "joint vs slices", round(100*(total("stack")/total("slices")-1), 2),
                  "remove continuity", round(100*(total("no_continuity")/total("stack")-1), 2))


if __name__ == "__main__":
    main()
