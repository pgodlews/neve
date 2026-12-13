"""Recalculate the registered and secondary comparisons using only CSV files."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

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


def main():
    groups = collect()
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
