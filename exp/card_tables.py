"""Tables for the dataset card from exp/rivals.py's 1 % stratified sample.

    python exp/card_tables.py results/card_sample.csv.gz [results/rain_totals.csv] > results/card_tables.md

Rules (stated in the output too):
  * valid: the codec ran, kept the missing-value mask, and every error is within the
    bound (max |error| / bound <= 1).
  * did not meet the bound: ran, but some error exceeded the bound. Not compared on size.
  * not comparable: the codec cannot code the field as given (changes the missing-value
    mask, or refuses missing values). Not compared on size.
  * EBCC ran on every 5th sampled variable-day (sample index % 5 == 0); its rows outside
    that subset are dropped so its counts refer to one even subset.
  * size ratio = competitor bytes / Névé bytes on the same case, over the cases where both
    are valid; > 1 means Névé is smaller.
"""
import pathlib, sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rivals  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from neve.tiers import PROFILES, TIERS, UNITS  # noqa: E402

PROF = {"compact": "C", "standard": "S", "fine": "F"}


def published(var, tier):
    """'C', 'SF', ... : the profiles that publish var at this tier ('' if none)."""
    return "".join(PROF[p] for p in PROF if PROFILES[p][var] == tier)

LOSSY = ["sz3", "sz3-2d", "sz3-lr", "sz3-interp", "sz3-xyt", "zfp", "sperr", "ebcc", "om"]
LOSSLESS = ["blosc-lz4", "pcodec", "f32+zstd"]
NAMES = {"ours": "Névé", "sz3": "SZ3", "sz3-2d": "SZ3 2-D", "sz3-lr": "SZ3 Lorenzo/regression",
         "sz3-interp": "SZ3 interpolation", "sz3-xyt": "SZ3 x-y-t order", "zfp": "ZFP",
         "sperr": "SPERR", "ebcc": "EBCC", "om": "Open-Meteo", "blosc-lz4": "Blosc LZ4",
         "pcodec": "pcodec", "f32+zstd": "float32 + zstd"}
SZ3 = ["sz3", "sz3-2d", "sz3-lr", "sz3-interp", "sz3-xyt"]


def load(path):
    d = pd.read_csv(path)
    idx = {k: n for n, k in enumerate(rivals.stratified_sample(0.01))}
    d["sample_index"] = [idx[(a, b)] for a, b in zip(d.date, d["var"])]
    d = d[(d.codec != "ebcc") | (d.sample_index % 5 == 0)].copy()
    d["status"] = np.where(d.error.notna(), "not comparable",
                           np.where(d.max_over_eb > 1.0, "did not meet the bound", "valid"))
    return d


def pct(a, b):
    return f"{100 * a / b:.0f} %" if b else "-"


def main(path, rain=None):
    d = load(path)
    lossy = d[d.codec.isin(["ours"] + LOSSY)]
    ours = lossy[lossy.codec == "ours"].set_index(["date", "var", "tier"])
    out = []
    p = out.append
    p("# Névé against other codecs: 1 % stratified sample of ERA5 days\n")
    p(__doc__.split("Rules (stated in the output too):")[1].strip().replace("\n  ", "\n") + "\n")
    nvd = d.groupby(["date", "var"]).ngroups
    p(f"{nvd} variable-days, {d.date.nunique()} dates from {d.date.min()} to {d.date.max()}; "
      f"bounds: tiers {sorted(int(t) for t in lossy.tier.dropna().unique())} of each variable "
      "(tier 0 is the loosest).\n")

    # 1. outcome per codec
    p("## Outcome per codec (all variables and bounds)\n")
    p("| Codec | Cases | Valid | Did not meet the bound | Worst error / bound | Not comparable |")
    p("|---|---:|---:|---:|---:|---:|")
    for c in ["ours"] + LOSSY:
        x = lossy[lossy.codec == c]
        n = len(x)
        over = x[x.status == "did not meet the bound"]
        worst = f"{over.max_over_eb.max():.4g}x" if len(over) else "-"
        p(f"| {NAMES[c]} | {n} | {pct((x.status == 'valid').sum(), n)} | {len(over)} | {worst} | "
          f"{(x.status == 'not comparable').sum()} |")
    p("")

    # 2. who is smallest among valid codecs
    v = lossy[lossy.status == "valid"]
    best = v.loc[v.groupby(["date", "var", "tier"]).bytes.idxmin()]
    p("## Smallest valid codec per case\n")
    p("| Bound | Cases | Névé smallest | Next most often smallest |")
    p("|---|---:|---:|---|")
    for t, g in best.groupby("tier"):
        vc = g.codec.value_counts()
        other = vc.drop("ours", errors="ignore")
        nxt = f"{NAMES[other.index[0]]} ({pct(other.iloc[0], len(g))})" if len(other) else "-"
        p(f"| tier {int(t)} | {len(g)} | {pct(vc.get('ours', 0), len(g))} | {nxt} |")
    vc = best.codec.value_counts()
    p(f"| all | {len(best)} | {pct(vc.get('ours', 0), len(best))} | |")
    pb = best[[bool(published(a, int(t))) for a, t in zip(best["var"], best.tier)]]
    vc = pb.codec.value_counts()
    p(f"| published bounds only | {len(pb)} | {pct(vc.get('ours', 0), len(pb))} | |\n")
    nv = v[v.codec != "ours"].groupby(["date", "var", "tier"]).size()
    alone = len(best) - len(nv)
    p(f"Cases where no other codec met the bound, so Névé is smallest by default: {alone} of "
      f"{len(best)}.\n")
    # sensitivity: overshoots that are float32 rounding (SPERR, Open-Meteo) counted as valid
    cut = 1.002
    v2 = lossy[(lossy.status == "valid") | ((lossy.status == "did not meet the bound") & (lossy.max_over_eb <= cut))]
    best2 = v2.loc[v2.groupby(["date", "var", "tier"]).bytes.idxmin()]
    changed = (best2.set_index(["date", "var", "tier"]).codec != best.set_index(["date", "var", "tier"]).codec).sum()
    ov = lossy[lossy.status == "did not meet the bound"].groupby("codec").max_over_eb
    f = lambda r: f"{100 * (r - 1):.3f} % over" if r < 1.1 else f"{r:.1f}x the bound"
    det = "; ".join(f"{NAMES[c]} median {f(m)}, worst {f(w)}"
                    for c, m, w in zip(ov.median().index, ov.median(), ov.max()))
    p(f"Overshoots ({det}). Counting every case within {cut}x the bound as valid changes the "
      f"smallest codec in {changed} of {len(best)} cases (Névé smallest: "
      f"{pct((best2.codec == 'ours').sum(), len(best2))}).\n")

    # 3. per variable: Névé size and best valid competitor
    p("## Per variable\n")
    p("Bits per value for Névé (median over sampled days; 32 = uncompressed float32), and the "
      "median size of the smallest valid competitor on the same case relative to Névé "
      "(> 1: Névé smaller), with the share of cases where Névé is smaller.\n")
    tiers = sorted(int(t) for t in lossy.tier.dropna().unique())
    p("Each bound is followed by the profiles that publish it (C compact, S standard, F fine); "
      "a bound without letters is benchmarked but not published. Standard publishes msl and sp at "
      "5 Pa, sd at 0.1 mm w.e. and swh at 5 cm (tier 3), which the sample did not cover.\n")
    p("| Variable | " + " | ".join(f"tier {t} bound | Névé bits/value | best other / Névé" for t in tiers) + " |")
    p("|---|" + "---|---:|---:|" * len(tiers))
    comp = v[v.codec != "ours"]
    bo = comp.loc[comp.groupby(["date", "var", "tier"]).bytes.idxmin()].set_index(["date", "var", "tier"])
    for var in sorted(lossy["var"].unique()):
        cells = []
        for t in tiers:
            o = ours[(ours.index.get_level_values("var") == var) & (ours.index.get_level_values("tier") == t)]
            o = o[o.status == "valid"]
            j = o.join(bo[["bytes"]].rename(columns={"bytes": "bytes_b"}), how="inner")
            pub = published(var, t)
            cells.append(f"{TIERS[var][t]:g} {UNITS.get(var, '').replace('0-1', '(fraction)')}" + (f" ({pub})" if pub else ""))
            if not len(o):
                cells += ["-", "-"]; continue
            r = j.bytes_b / j.bytes
            cells += [f"{o.bpv.median():.2f}",
                      f"{r.median():.2f} ({pct((r > 1).sum(), len(r))})" if len(r) else "no valid other"]
        p(f"| {var} | " + " | ".join(cells) + " |")
    p("")

    # 4. per variable, per competitor family: failures
    p("## Where competitors were not compared\n")
    p("Counts of cases per variable (all bounds) that a codec could not be compared on. "
      "SZ3 counts the five SZ3 configurations together.\n")
    fam = lossy[lossy.codec != "ours"].copy()
    fam["family"] = np.where(fam.codec.isin(SZ3), "SZ3", fam.codec.map(NAMES))
    fams = ["SZ3", "ZFP", "SPERR", "EBCC", "Open-Meteo"]
    p("| Variable | " + " | ".join(f"{f}: over bound / not comparable" for f in fams) + " |")
    p("|---|" + "---:|" * len(fams))
    for var, g in fam.groupby("var"):
        cells = []
        for f in fams:
            h = g[g.family == f]
            cells.append(f"{(h.status == 'did not meet the bound').sum()} / {(h.status == 'not comparable').sum()}"
                         if len(h) else "-")
        p(f"| {var} | " + " | ".join(cells) + " |")
    p("")

    # 5. physical limits
    p("## Values outside physical limits (valid cases only)\n")
    p("Share of valid cases with any value below 0 for a variable that cannot be negative, or any "
      "cloud cover above 1. ERA5 itself holds a few tiny negatives on some days (rain stored as "
      "-1.9e-9 m for dry, night-time sunlight just below 0), which a codec that keeps them "
      "within the bound also counts here; Névé clamps to the physical range. Rain's dry/wet "
      "pattern is measured separately below, with a definition of dry that covers ERA5's packing "
      "offsets.\n")
    p("| Codec | below 0 (cape, sd, ssrd, tp, tcwv, swh, i10fg) | tcc above 1 |")
    p("|---|---:|---:|")
    nonneg = ["cape", "sd", "ssrd", "tp", "tcwv", "swh", "i10fg"]
    for c in ["ours"] + LOSSY:
        x = v[v.codec == c]
        a = x[x["var"].isin(nonneg)]; b = x[x["var"] == "tcc"]
        p(f"| {NAMES[c]} | {pct((a.neg_share > 0).sum(), len(a))} | {pct((b.over1_share > 0).sum(), len(b))} |")
    p("")

    # 6. lossless
    ll = d[d.codec.isin(LOSSLESS)]
    p("## Lossless reference\n")
    p("Median bits per value over all sampled variable-days (exact, no error).\n")
    p("| Codec | bits/value | ratio to float32 |")
    p("|---|---:|---:|")
    for c in LOSSLESS:
        b = ll[ll.codec == c].bpv.median()
        p(f"| {NAMES[c]} | {b:.2f} | {32 / b:.1f}x |")
    for t in tiers:
        b = ours[(ours.index.get_level_values("tier") == t)].bpv.median()
        p(f"| Névé tier {t} (for comparison) | {b:.2f} | {32 / b:.1f}x |")
    p("")
    if rain:
        out += rain_section(rain)
    print("\n".join(out))


def rain_section(path):
    """Rain totals and the wet/dry pattern (exp/rain_totals.py)."""
    r = pd.read_csv(path)
    out = []; p = out.append
    n = r.date.nunique()
    errs = r.error.notna().sum() if "error" in r else 0
    p("## Rain: daily totals and the dry/wet pattern\n")
    p(f"Every rain (tp) day of the sample ({n} days, {r.date.min()} to {r.date.max()}), whole globe, "
      "24 hours. Total: the area-weighted global rain of the day against ERA5's. A point-hour "
      "changed from dry (at most 1e-8 m) to wet, or wet to dry, counts once; values below 0 are "
      f"negative rain. Névé is the published coding; 'Névé without the wet/dry map' is the same "
      f"coder with the map turned off. Failed runs: {errs}.\n")
    names = {"neve": "Névé", "plain": "Névé without the wet/dry map", "sz3": "SZ3"}
    p("| Bound | Codec | bits/value | total off by (median / worst) | days with dry→wet | "
      "dry→wet points per day (median) | wet→dry (median) | days with negative rain |")
    p("|---|---|---:|---:|---:|---:|---:|---:|")
    ok = r[r.error.isna()] if "error" in r else r
    for (eb, c), g in sorted(ok.groupby(["eb_mm", "codec"]), key=lambda k: (-k[0][0], list(names).index(k[0][1]))):
        a = g.total_pct.abs()
        p(f"| {eb:g} mm | {names[c]} | {g.bpv.median():.2f} | {a.median():.3f} % / {a.max():.3f} % | "
          f"{pct((g.dry_to_wet > 0).sum(), len(g))} | {g.dry_to_wet.median():,.0f} | {g.wet_to_dry.median():,.0f} | "
          f"{pct((g.neg > 0).sum(), len(g))} |")
    p(f"\nA day has 24 x 721 x 1440 = {24 * 721 * 1440:,} point-hours.\n")
    if "era5_dry" in ok:
        p("### By how ERA5 stores dry on the day\n")
        p("ERA5 stores dry as 0, -1.86e-9 m or +1.86e-9 m depending on the day (rarely +-0.93e-9 or "
          "+-3.73e-9 m), a packing offset; the smallest real rain is about 5e-7 m. Névé's wet/dry map "
          "treats values at or below 1e-8 m as dry, so dry decodes as exactly 0 on every kind of day. "
          "Rain published before neve 0.4.0 used 0 as the threshold, so on the days stored above 0 "
          "its dry points decoded as drizzle up to the bound; all rain was re-encoded with the "
          "threshold, and results/rain_dry_changes.csv.gz lists the 2,847 of 17,410 days that changed.\n")
        p("| ERA5 dry stored as | Days | Bound | Codec | days with dry→wet | largest value on a dry point (median / worst) | total off by (median) |")
        p("|---|---:|---|---|---:|---:|---:|")
        for (kind, eb, c), g in sorted(ok.groupby(["era5_dry", "eb_mm", "codec"]),
                                       key=lambda k: (k[0][0], -k[0][1], list(names).index(k[0][2]))):
            p(f"| {kind} | {g.date.nunique()} | {eb:g} mm | {names[c]} | {pct((g.dry_to_wet > 0).sum(), len(g))} | "
              f"{g.dry_max_mm.median():.3g} / {g.dry_max_mm.max():.3g} mm | {g.total_pct.abs().median():.3f} % |")
        p("")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "results/card_sample.csv.gz", a[1] if len(a) > 1 else None)
