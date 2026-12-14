"""Offline arithmetic checks for the hier2 draft. Requires only Python 3.11+."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import adaptive_summary as adaptive
import entropy_scaling
import entropy_trial as entropy
import independent_summary as study
import fast_trial
import plain_trial
import pool_trial
import selection_summary as selection_costs


def report(label, value, expected, places=2, unit="%"):
    if round(value, places) != expected:
        raise ValueError(f"{label} changed from {expected} to {value}")
    print(f"{label:<56} {value:.{places}f}{unit}")


def selection():
    for name, count, expected in (("grids", 72, 6.9), ("grids_validation", 60, 14.5)):
        groups = defaultdict(dict)
        for row in study.read(name):
            key = row["sample"], row["field"], row["bound"]
            groups[key][row["codec"]] = row
        if len(groups) != count:
            raise ValueError(f"unexpected case count for {name}")
        stats = study.compare(groups)
        report(name+" saving vs best passing control", stats["saved"], expected, 1)
        if name == "grids":
            exhaustive = sum(min(study.size(r["hier2-"+layout]) for layout in ("stack", "slices"))
                             for r in groups.values())
            report("Sampled selection overhead vs exhaustive", 100*(stats["nbytes"]/exhaustive-1), .46)


def frozen():
    groups = study.collect()
    auto, stack = study.compare(groups), study.compare(groups, "stack")
    if (auto["wins"], auto["cases"]) != (36, 48):
        raise ValueError("unexpected frozen counts")
    report("Frozen auto saving vs best passing control", auto["saved"], 7.59)
    report("Stack saving vs auto", 100*(1-stack["nbytes"]/auto["nbytes"]), .05)
    mean, omitted, _ = study.sensitivity(groups)
    report("Equal weight per source", mean, 9.36)
    report("Minimum saving after omitting one source", min(omitted.values()), 6.47)
    report("Maximum saving after omitting one source", max(omitted.values()), 9.81)
    speed = {r[0]: r[5] for r in study.performance() if r[1] == 1}
    report("Serial SZ3 throughput / hier2 auto", speed["sz3"]/speed["hier2-auto"], 5.54, unit="x")


def parallel():
    rows = study.read("split")
    for extra, growth, speedup in ((False, 3.58, 3.60), (True, 7.05, 3.58)):
        def total(mode, workers, key):
            return sum(float(r[key]) for r in rows if r["layout"] == mode and int(r["threads"]) == workers
                       and (r["source"] in ("roms", "f3")) == extra)

        name = "ROMS and F3" if extra else "16 fields"
        ratio = total("split4", 4, "nbytes")/total("auto", 8, "nbytes")
        report(name+" four-group storage overhead", 100*(ratio-1), growth)
        rate = total("auto", 8, "decode_ns")/total("split4", 4, "decode_ns")
        report(name+" four-group throughput / auto", rate, speedup, unit="x")
    groups = list(study.group_comparison())
    if sum(r["wins"] for r in groups) != 48:
        raise ValueError("unexpected matched group wins")
    size = {m: sum(r["sizes"][m] for r in groups) for m in ("hier2", "sz3")}
    report("Four-group saving vs grouped SZ3", 100*(1-size["hier2"]/size["sz3"]), 20.41)
    ratios = [r["rates"]["sz3"]/r["rates"]["hier2"] for r in groups]
    report("Lowest grouped SZ3 throughput / hier2", min(ratios), 6.0, 1, "x")
    report("Highest grouped SZ3 throughput / hier2", max(ratios), 8.2, 1, "x")


def residual_coding():
    cases = entropy.validate(study.read("entropy"))
    rates = entropy.write_rates(study.read("entropy_writes"), cases)
    overall = entropy.metrics(cases, "rans")
    independent = [c for c in cases if c["range"]["corpus"] in ("loose", "new", "tight")]
    tight = [c for c in independent if c["range"]["corpus"] == "tight"]
    report("rANS storage increase across all cases", overall["growth"], 1.50)
    report("rANS read throughput across all cases", overall["mb_s"], 231.6, 1, " MB/s")
    gain = 100*(entropy.metrics(independent, "rans")["speedup"]-1)
    report("rANS independent read throughput gain", gain, 23.8, 1)
    report("rANS tight-limit read speed ratio", entropy.metrics(tight, "rans")["speedup"], 1.56, 2, "x")
    report("rANS tight-limit change in write time", 100*(rates["tight", "rans"][1]-1), -18.34)
    report("rANS loose-limit change in write time", 100*(rates["loose", "rans"][1]-1), 15.52)


def scaling():
    results = entropy_scaling.reports()
    _, mem, groups = results["m5"]
    ratio = mem["rans"]["bytes_per_value"]/mem["wide"]["bytes_per_value"]
    report("Reduction in event buffer capacity", 100*(1-ratio), 87.37)
    for level, expected in (("all", 5.64), ("tight", 4.35)):
        overhead = groups[level, 4, True, "rans"][0]/groups[level, 1, False, "range"][0]-1
        report(f"Four-group rANS overhead ({level})", 100*overhead, expected)
    for chip, serial, peak, tight in (("m5", 1.39, 42.3, 5.61), ("i9", 1.41, 41.1, 5.32),
                                       ("ryzen", 1.44, 41.6, 5.41)):
        single, mem, groups = results[chip]
        report(f"{chip} rANS serial throughput ratio", single[1]["speedup"], serial, 2, "x")
        report(f"{chip} compact verified write peak", mem["rans"]["peak_mib"], peak, 1, " MiB")
        rate = groups["tight", 4, True, "rans"][1]/groups["tight", 1, False, "range"][1]
        report(f"{chip} tight four-group rANS / joint range", rate, tight, 2, "x")


def adaptive_choices():
    results = adaptive.reports()
    rows = results["m5"]
    capped = adaptive.metrics(rows, "bounded")
    report("Capped storage growth", capped["extra"], 1.97)
    report("Capped maximum growth", capped["worst"], 7.85)
    for profile, expected in (("bounded", 0), ("quick", 21), ("fixed8", 25)):
        report(profile+" cases exceeding 8%", adaptive.metrics(rows, profile)["over"], expected, 0, "")
    report("Capped encoding attempts", sum(r["attempts"] for r in rows), 161, 0, "")
    for chip, ratio, gain, fraction, reads in (("m5", 3.98, 18.9, 96.5, 2.10),
                                             ("i9", 3.47, 20.9, 95.6, 1.83),
                                             ("ryzen", 3.75, 16.8, 96.8, 1.71)):
        rows = results[chip]
        cap = adaptive.metrics(rows, "bounded")
        baseline = adaptive.metrics(rows, "range_cap")
        best = adaptive.metrics(rows, "oracle")
        report(f"{chip} capped read speedup", cap["speed"], ratio, 2, "x")
        report(f"{chip} gain over capped range search", 100*(cap["read"]/baseline["read"]-1), gain, 1)
        report(f"{chip} fraction of best eligible throughput", 100*cap["read"]/best["read"], fraction, 1)
        report(f"{chip} break-even reads", cap["payback"], reads, 2, "")


def selection_work():
    results = selection_costs.reports()
    stats = selection_costs.metrics
    for chip, reuse, fallback, loss, guarded in (("m5", 3.69, 18.90, -5.82, 11.43),
                                                 ("i9", 2.42, 16.49, -4.40, 11.38),
                                                 ("ryzen", 3.65, 17.07, -4.23, 10.95)):
        rows = [r for hosts in results.values() for r in hosts[chip]]
        affected = [r for r in rows if r["counts"]["reuse"][1]]
        if len(affected) != 23 or stats(results["confirm"][chip], "screen")["changed"]:
            raise ValueError("different fallback or confirmation cases")
        report(f"{chip} write time saved by reuse", stats(rows, "reuse")["saved"], reuse)
        report(f"{chip} saving on fallback cases", stats(affected, "reuse")["saved"], fallback)
        report(f"{chip} transfer read throughput change",
               stats(results["transfer"][chip], "screen")["read_delta"], loss)
        report(f"{chip} conservative write time saving",
               stats(results["confirm"][chip], "screen")["saved"], guarded)


def pooled_io():
    peaks = pool_trial.peaks()
    results = pool_trial.reports()
    for chip, enc, full, joined, direct, serial_mem, pool_mem in (
            ("m5", 1.73, 1.92, -.12, .95, 65.67, 78.03),
            ("i9", 1.58, 1.76, 8.16, 9.00, 43.71, 62.11),
            ("ryzen", 1.61, 1.78, .97, 2.15, 43.90, 62.48)):
        rows = results[chip]
        report(f"{chip} parallel encode speedup",
               pool_trial.speed(rows, "serial_encode", "pool_encode"), enc, 2, "x")
        report(f"{chip} verified write speedup",
               pool_trial.speed(rows, "serial_verified", "pool_verified"), full, 2, "x")
        for mode, expected in (("joined", joined), ("direct", direct)):
            gain = 100*(pool_trial.speed(rows, "scoped", mode)-1)
            report(f"{chip} pooled read gain ({mode})", gain, expected)
        for mode, expected in (("serial", serial_mem), ("pool", pool_mem)):
            report(f"{chip} peak memory ({mode})", peaks[chip][mode], expected, 2, " MiB")


def pipeline():
    hosts, peaks = fast_trial.reports()
    common = fast_trial.common(hosts)
    if len(common) != 180:
        raise ValueError("matched control failed a tolerance")
    streams = fast_trial.trial.read(plain_trial.ROOT/"results/plain.csv")
    total = plain_trial.audit(streams)
    raw = plain_trial.reports(streams)
    for chip, encode, verified, rss, read, subset in (
            ("m5", 11.38, 9.58, 25.84, 19.27, 81.85),
            ("i9", 21.95, 18.81, 10.99, 19.81, 72.52),
            ("ryzen", 16.88, 14.80, 12.71, 18.63, 67.85)):
        rows = list(hosts[chip].values())
        for op, expected in (("encode", encode), ("verified", verified)):
            speed = pool_trial.speed(rows, "pool_"+op, "pipe_"+op)
            report(f"{chip} pipeline {op} gain", 100*(speed-1), expected)
        report(f"{chip} pipeline peak reduction",
               100*(1-peaks[chip]["pipe"]/peaks[chip]["pool"]), rss)
        ans = [r for r in raw[chip] if r["ans"]]
        if len(ans) != 69 or not all(r["mixed_read"] < r["range_read"] for r in ans):
            raise ValueError("changed rANS subset or read wins")
        for group, expected in ((raw[chip], read), (ans, subset)):
            speed = pool_trial.speed(group, "range_read", "mixed_read")
            report(f"{chip} mixed read gain ({len(group)} cases)", 100*(speed-1), expected)
    rows = list(hosts["m5"].values())
    mixed = sum(r["nbytes"] for r in rows)
    report("Mixed byte overhead vs range only", 100*(mixed/total-1), .77)
    for name, expected in (("sz3", 11.56), ("zfp", 68.18)):
        if any(host[k][name+"_bytes"] != hosts["m5"][k][name+"_bytes"]
               for host in hosts.values() for k in common):
            raise ValueError("changed control sizes")
        report(f"Saving vs matched {name}",
               100*(1-mixed/sum(r[name+"_bytes"] for r in rows)), expected)
    for mode, expected in (("slab", 646), ("sz3", 3930), ("zfp", 3167)):
        report(f"Apple matched read ({mode})", pool_trial.rate(rows, mode+"_read"),
               expected, 0, " MB/s")


def secondary():
    controls = defaultdict(list)
    for r in study.read("nyx_relative"):
        if r["passed"] == "1" and not r["codec"].startswith("hier2-"):
            controls[r["field"], r["relative_limit"]].append(study.size(r))
    rows = [r for r in study.read("relative") if r["source"] == "nyx"]
    if len(rows) != 6 or any(float(r["max_relative"]) > float(r["rtol"]) for r in rows):
        raise ValueError("Nyx relative checks failed")
    best = sum(min(controls[r["field"], r["rtol"]]) for r in rows)
    report("Nyx relative saving with wrapper", 100*(1-sum(map(study.size, rows))/best), 5.35)
    hybrid = [r for r in study.read("ccsds") if r["task"] == "absolute" and r["coder"] == "hybrid"
              and r["bits"] == "16" and r["bands"] == "3"]
    auto = [r for r in study.read("spectra") if r["codec"] == "hier2-auto"]
    if len(hybrid) != 9 or len(auto) != 9:
        raise ValueError("expected nine spectral cases")
    report("CCSDS hybrid saving vs auto", 100*(1-sum(map(study.size, hybrid))/sum(map(study.size, auto))),
           13.6, 1)


if __name__ == "__main__":
    selection()
    frozen()
    parallel()
    residual_coding()
    scaling()
    adaptive_choices()
    selection_work()
    pooled_io()
    pipeline()
    secondary()
