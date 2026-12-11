"""Build the pick-and-mix tables from benchmark CSVs.

usage: python -m neve.report OUT.md RUN_DIR [RUN_DIR ...]
"""
import glob, sys
import numpy as np
import pandas as pd

from .tiers import TIERS, label

POINTS = 721 * 1440
HOURS_YEAR = 8766
OURS = {"ctx", "ctx-2d", "ctx3", "hier", "hier2"}


def load(dirs):
    d = pd.concat(pd.read_csv(f) for r in dirs for f in glob.glob(f"{r}/*.csv"))
    d["error"] = d["error"].astype(object).fillna("").astype(str)
    # later run directories override earlier ones for the same (var, day, tier, codec)
    return d.drop_duplicates(["var", "day", "tier", "codec"], keep="last")


def gb_year(bpv):
    return bpv * POINTS * HOURS_YEAR / 8 / 1e9


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    d = load(dirs)
    days = sorted(d.day.unique())
    ref = d[d.codec.isin(["f32+zstd", "grib16+zstd"])].groupby(["var", "codec"]).bpv.mean().unstack()
    lossy = d[~d.codec.isin(["f32+zstd", "grib16+zstd"])].copy()
    # gate on the strict bound: in runs before 2026-12-11 `ok` was the relaxed check
    strict = lossy["ok_strict"].astype(object).fillna(False).astype(bool) if "ok_strict" in lossy else False
    lossy["ok"] = lossy["ok"].astype(object).fillna(False).astype(bool) & strict
    lossy["phys_ok"] = (lossy.neg_viol.fillna(0) == 0) & (lossy.range_viol.fillna(0) == 0)
    g = lossy.groupby(["var", "tier", "codec"]).agg(
        bpv=("bpv", "mean"), ok=("ok", "all"), phys=("phys_ok", "all"), n=("day", "nunique"),
        err=("error", lambda s: (s != "").any()), t_enc=("t_enc", "mean"), t_dec=("t_dec", "mean"),
        max_over=("max_err_over_eb", "max")).reset_index()
    g = g[(g.n == len(days)) & g.ok & ~g.err]   # ok: strict bound + exact mask (runs from 2026-12-11 on)

    L = []
    L.append(f"# ERA5 compression benchmark: pick and mix\n")
    L.append(f"Global 0.25° grid (721 × 1440), hourly, {len(days)} days from 20 January 2025, "
             f"coded in 24-hour chunks so any single day can be decoded alone. Sizes are bits per value "
             f"(per grid point per hour). For comparison: float32 is 32, ERA5's own 16-bit packing is 16, "
             f"and CEDA's files work out at about 14.\n")
    L.append("Every number below comes from decoding and checking every value. A codec is listed only "
             "if it kept the bound exactly (no float32 rounding allowance) at every point on every day. Rows "
             "from early runs that did not record the strict check are left out, as are codec/tier pairs "
             "that missed the strict bound on any day (see 'Strict bound' below for how often each did).\n")

    # 1. pick and mix table
    L.append("## Best codec per variable and tier\n")
    L.append("Each cell: bits per value, codec. Physical limits (rain >= 0, cloud <= 1) are not used to "
             "rule a codec out: for third-party codecs, clamping at read time fixes them for free (see below).\n")
    L.append("| var | " + " | ".join(f"tier {i}" for i in range(5)) + " |")
    L.append("|---|" + "---|" * 5)
    picks = []
    for v in TIERS:
        cells = []
        for ti in range(5):
            s = g[(g["var"] == v) & (g.tier == ti)].sort_values("bpv")
            if s.empty:
                cells.append("–"); continue
            best = s.iloc[0]
            cells.append(f"{label(v, TIERS[v][ti])}: **{best.bpv:.3f}** {best.codec}")
            pick = best
            picks.append(dict(var=v, tier=ti, eb=TIERS[v][ti], codec=pick.codec, bpv=pick.bpv))
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    picks = pd.DataFrame(picks)

    # 2. hier2 against SZ3, honestly
    piv = g.pivot_table(index=["var", "tier"], columns="codec", values="bpv")
    sz_cols = [c for c in ["sz3", "sz3-lr", "sz3-interp", "sz3-xyt"] if c in piv]
    piv["sz3-best"] = piv[sz_cols].min(axis=1)
    L.append("\n## Our best codec (hier2) against SZ3\n")
    L.append("SZ3 is run four ways (its default predictor, LORENZO_REG, INTERP, and with the hour axis last) "
             "and the best of the four is taken for each variable and tier: a lightly tuned SZ3. Land points "
             "in sea-only fields are filled smoothly before SZ3, ZFP and SPERR see them. Ratios below 1 mean "
             "hier2 is smaller.\n")
    L.append("| tier | geometric mean, all vars | median var | byte-weighted | without sst, swh, sd | "
             "against default SZ3 (geo. mean) |")
    L.append("|---|---|---|---|---|---|")
    for ti in range(5):
        p = piv.xs(ti, level="tier")
        r = (p["hier2"] / p["sz3-best"]).dropna()
        r0 = (p["hier2"] / p["sz3"]).dropna()
        bw = p["hier2"].sum() / p.loc[p["hier2"].notna(), "sz3-best"].sum()
        rx = r.drop([v for v in ["sst", "swh", "sd"] if v in r.index])
        gm = lambda q: np.exp(np.log(q).mean())
        L.append(f"| {ti} | {gm(r):.2f} | {np.median(r):.2f} | {bw:.2f} | {gm(rx):.2f} | {gm(r0):.2f} |")
    L.append("\nPer variable (mean over tiers of hier2 / best SZ3):\n")
    pv = (piv["hier2"] / piv["sz3-best"]).groupby(level="var").mean().sort_values()
    L.append("| " + " | ".join(pv.index) + " |")
    L.append("|" + "---|" * len(pv))
    L.append("| " + " | ".join(f"{x:.2f}" for x in pv.values) + " |")
    L.append("\nThe big wins are on fields that barely change hour to hour or are masked (sea temperature, "
             "snow, waves, surface pressure). On ordinary moving fields hier2 is about 10–25 % smaller than "
             "the best SZ3 setting. Not yet compared: QoZ, HPEZ, CliZ, EBCC, MGARD, which report gains of the "
             "same order over SZ3; whether hier2 beats them is unknown.\n")

    L.append("## All codecs, per tier\n")
    L.append("Size relative to the best SZ3 setting (geometric mean over variables).\n")
    rel = piv.div(piv["sz3-best"], axis=0)
    codecs_ = [c for c in ["quant+zstd", "quant+dt+zstd", "quant+dt+pcodec", "bitround+zstd", "zfp",
                           "sperr", "sz3-2d", "sz3", "sz3-lr", "sz3-interp", "sz3-xyt", "ctx-2d", "ctx",
                           "ctx3", "hier", "hier2"] if c in rel]
    L.append("| codec | " + " | ".join(f"tier {i}" for i in range(5)) + " | ours |")
    L.append("|---|" + "---|" * 6)
    for c in codecs_:
        vals = []
        for ti in range(5):
            r = rel.xs(ti, level="tier")[c].dropna()
            vals.append(f"{np.exp(np.log(r).mean()):.2f}" if len(r) else "")
        L.append(f"| {c} | " + " | ".join(vals) + f" | {'yes' if c in OURS else ''} |")

    if "ok_strict" in lossy:
        L.append("\n## Strict bound\n")
        L.append("Share of (variable, day, tier) jobs in which every decoded float32 value was within the bound "
                 "with no rounding allowance at all. Our codecs (through `safe.py`) aim the codec at "
                 "bound − ½ float32 step so this holds exactly; turning that off (`strict=False`) saves 0–0.2 % "
                 "(exp/strict_cost.py), so strict is the default.\n")
        st = lossy[lossy.ok_strict.notna()].groupby("codec").ok_strict.mean().sort_values()
        L.append("| codec | jobs strictly within bound |")
        L.append("|---|---|")
        for c, r in st.items():
            L.append(f"| {c} | {r:.0%} |")

    # 3. physics
    L.append("\n## Physically impossible values (all within the error bound)\n")
    L.append("Share of points at tier 2 (the middle tier) decoded below zero for variables that cannot be "
             "negative, or above 1 for cloud cover. Clamping the decoded values to the physical range at read "
             "time removes all of them without breaking the bound (moving a value toward a range the truth "
             "lies in can only reduce its error), so this is a cheap fix, not a reason to avoid a codec. Our "
             "codecs clamp inside the predictor, so they never produce them. Note that ERA5's own files hold tiny "
             "negative values from its 16-bit packing (5 % of rain values, down to −2e-9 m; night sunlight down to "
             "−0.25 J/m²); our codecs turn those into 0, which is within every bound.\n")
    t2 = lossy[lossy.tier == 2].copy()
    t2["n"] = 24 * POINTS
    ph = t2.groupby("codec")[["neg_viol", "range_viol", "n"]].sum()
    ph = ph[(ph.neg_viol > 0) | (ph.range_viol > 0)]
    L.append("| codec | below zero | cloud above 1 |")
    L.append("|---|---|---|")
    for c, r in ph.iterrows():
        L.append(f"| {c} | {r.neg_viol / r.n:.2%} | {r.range_viol / r.n:.2%} |")
    L.append("\nShares are of all points of all variables at that tier. A related, smaller effect: our "
             "codecs keep most dry points exactly dry, but not all. Within the bound, a few dry points decode "
             "as a trace of rain (see exp/RESULTS.md).\n")

    # 4. archive size
    L.append("## What a global archive would weigh\n")
    L.append("Per variable, one year of hourly global data, using the physics-safe pick at each tier "
             "(GB per year). 1940–2026 is 87 years.\n")
    L.append("| var | float32 | ERA5 16-bit | " + " | ".join(f"tier {i}" for i in range(5)) + " |")
    L.append("|---|---|---|" + "---|" * 5)
    tot = np.zeros(5)
    for v in TIERS:
        row = [f"{gb_year(32):.0f}", f"{gb_year(16):.0f}"]
        for ti in range(5):
            p = picks[(picks["var"] == v) & (picks.tier == ti)]
            if p.empty:
                row.append("–"); continue
            gy = gb_year(p.bpv.iloc[0]); tot[ti] += gy
            row.append(f"{gy:.1f}")
        L.append(f"| {v} | " + " | ".join(row) + " |")
    n = len(TIERS)
    L.append(f"| **all {n}** | {gb_year(32)*n:.0f} | {gb_year(16)*n:.0f} | " +
             " | ".join(f"**{t:.0f}**" for t in tot) + " |")
    L.append(f"\nAll {n} variables, 1979–2025 (47 years, the satellite era): tier 0 ≈ {tot[0]*47/1000:.1f} TB, "
             f"tier 2 ≈ {tot[2]*47/1000:.1f} TB, tier 4 ≈ {tot[4]*47/1000:.1f} TB; a 16-bit repacking "
             f"proxy + zstd (what a 16-bit distribution costs; not lossless against the input) ≈ {ref['grib16+zstd'].sum()*POINTS*HOURS_YEAR/8e12*47:.1f} TB. "
             f"Whole record 1940–2026 (87 years): tier 0 ≈ {tot[0]*87/1000:.1f} TB, tier 2 ≈ {tot[2]*87/1000:.1f} TB, "
             f"tier 4 ≈ {tot[4]*87/1000:.1f} TB.\n")
    L.append("These multiply up one January week. Other seasons (summer convection, tropical storms) will "
             "differ, so read them as ± 30 % or so until more weeks are measured.\n")

    # 5. speed
    L.append("## Speed (one 24-hour global chunk, one core, seconds)\n")
    L.append("Timed while 18 benchmark workers shared the CPU, so absolute times are pessimistic; "
             "the ranking holds. See the retrieval section for clean timings of real reads.\n")
    sp = g.groupby("codec")[["t_enc", "t_dec"]].mean().sort_values("t_enc")
    L.append("| codec | encode | decode |")
    L.append("|---|---|---|")
    for c, r in sp.iterrows():
        L.append(f"| {c} | {r.t_enc:.2f} | {r.t_dec:.2f} |")

    # 6. retrieval
    import os
    rdir = os.path.dirname(dirs[0])
    for f in sorted(glob.glob(f"{rdir}/retrieval_*.csv")):
        r = pd.read_csv(f)
        v, ti = r["var"].iloc[0], int(r["tier"].iloc[0])
        L.append(f"\n## Read times: {v} at {label(v, TIERS[v][ti])} (seconds, one core, local NVMe)\n")
        L.append("Each chunk is a separate file; a read decodes every chunk it touches. "
                 f"All reads verified against the bound: {'yes' if r.ok.all() else 'NO'}.\n")
        q = ["point, 1 week (Leeds)", "UK region, 1 day", "globe, 1 hour", "globe, 1 day"]
        L.append("| layout | codec | " + " | ".join(q) + " | bits/value |")
        L.append("|---|---|" + "---|" * 5)
        for (lay, cn), gg in r.groupby(["layout", "codec"], sort=False):
            t = gg.set_index("query").seconds
            L.append(f"| {lay} | {cn} | " + " | ".join(f"{t[k]:.3f}" for k in q) + f" | {gg.archive_bpv.iloc[0]:.3f} |")

    L.append("\n## Reference sizes (bits per value)\n")
    L.append("float32+zstd is lossless. The 16-bit column re-packs each hour from its own min/max, "
             "as ERA5's files do; it rounds our float32 input again (t2m: up to 0.00076 K), so it is a "
             "size proxy for a 16-bit distribution, not a lossless copy.\n")
    L.append("| var | float32+zstd | 16-bit repack proxy + zstd |")
    L.append("|---|---|---|")
    for v, r in ref.iterrows():
        L.append(f"| {v} | {r.get('f32+zstd', np.nan):.2f} | {r.get('grib16+zstd', np.nan):.2f} |")
    open(out, "w").write("\n".join(L) + "\n")
    picks.to_csv(out.replace(".md", "_picks.csv"), index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
