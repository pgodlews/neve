"""Tables, figures and numbers for the paper, generated from the repository's result files.

    .venv/bin/python paper-access/make.py        # writes paper-access/gen/

Sources (nothing here is typed in by hand except what is read from the dataset card):
    results/card_sample.csv.gz                 ERA5 sample, every codec, every case
    results/rain_totals.csv                    rain totals and wet/dry pattern
    results/read_speed.csv                     timed reads from Hugging Face
    examples/results.json                      measured cost of 20 assistant tool calls
    results/climatebenchpress/*_all_results.csv   ClimateBenchPress IFS task
    paper-access/spacing.csv                   frame-spacing experiment (spacing.py)
    hf/README.md                               published sizes and the training test
    src/neve/tiers.py                          bounds per variable and profile
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GEN = HERE / "gen"
sys.path.insert(0, str(ROOT / "exp"))
sys.path.insert(0, str(ROOT / "src"))
import card_tables as ct  # noqa: E402
from neve.tiers import PROFILES, TIERS, label  # noqa: E402

# Chart colours: three categorical slots, checked with the dataviz palette validator
# (colour-blind separation and normal-vision floor pass on a white surface).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif", "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "text.color": INK,
})

NUM = {}


def num(name, value):
    """A number the text quotes: \\name in LaTeX."""
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in NUM, name
    NUM[name] = str(value)


def write(name, text):
    (GEN / name).write_text(text)


def tex(s):
    s = str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")
    return s.replace("W/m2", r"W\,m$^{-2}$").replace("kg/m2", r"kg\,m$^{-2}$").replace(" (fraction)", "")


def commas(n):
    return f"{int(round(n)):,}".replace(",", r"{,}")


# --------------------------------------------------------------------------- dataset card

def card():
    """Sizes and the training test, read from the published dataset card."""
    t = (ROOT / "hf" / "README.md").read_text()

    def grab(pattern, n=1):
        m = re.search(pattern, t, re.S)
        if not m:
            raise SystemExit(f"hf/README.md no longer contains: {pattern}")
        return m.groups() if n > 1 else m.group(1)

    sizes = {}
    for prof in ("compact", "standard", "fine"):
        gb, tb = grab(rf"\|\s*{prof}\s*\|\s*([\d.]+) GB\s*\|\s*([\d.]+) TB\s*\|", 2)
        sizes[prof] = (float(gb), float(tb))
    total = float(grab(r"([\d.]+) TB in all"))
    train = {}
    t = t[t.index("### Which profile to train on"):]
    for key, pat in [("standard", r"Névé standard[^|]*"), ("fine", r"Névé fine[^|]*"),
                     ("era5", r"ERA5 \(from ARCO-ERA5\)"), ("persistence", r"Persistence[^|]*")]:
        train[key] = [c.strip() for c in grab(rf"\|\s*{pat}\s*\|([^\n]+)\|").split("|")]
    return sizes, total, train


# --------------------------------------------------------------------------- ERA5 sample

def era5_sample():
    d = ct.load(ROOT / "results" / "card_sample.csv.gz")
    # SPERR is left out: the build the sample used (the HDF5 filter in hdf5plugin) gives files
    # 1.5 to 3.3 times larger than a current SPERR on the same data. See sperr_check.py.
    used = [c for c in ct.LOSSY if c != "sperr"]
    lossy = d[d.codec.isin(["ours"] + used)]
    key = ["date", "var", "tier"]
    ours = lossy[lossy.codec == "ours"].set_index(key)
    assert (ours.status == "valid").all()
    cases = len(ours)
    num("sampleCases", commas(cases))
    num("sampleDays", commas(d.groupby(["date", "var"]).ngroups))
    num("sampleDates", commas(d.date.nunique()))

    def best_other(strict):
        ok = lossy.codec != "ours"
        v = (lossy.status == "valid") if strict else (
            (lossy.status == "valid") | ((lossy.status == "did not meet the bound") & (lossy.max_over_eb <= 1.002)))
        o = lossy[ok & v]
        i = o.groupby(key).bytes.idxmin()
        return o.loc[i].set_index(key)[["bytes", "codec"]]

    strict, lenient = best_other(True), best_other(False)
    assert len(strict) == cases and len(lenient) == cases
    j = ours[["bytes", "bpv"]].join(strict.rename(columns={"bytes": "best", "codec": "bestc"}))
    j = j.join(lenient.rename(columns={"bytes": "best2", "codec": "bestc2"})).reset_index()

    # outcome per codec
    rows = []
    for c in ["ours"] + used:
        x = lossy[lossy.codec == c]
        over = x[x.status == "did not meet the bound"]
        worst = "" if not len(over) else (
            f"{100 * (over.max_over_eb.max() - 1):.2f}\\,\\% over" if over.max_over_eb.max() < 1.1
            else f"{over.max_over_eb.max():.1f}$\\times$ the bound")
        smallest = ((j.bytes < j.best).sum() if c == "ours" else (j.bestc == c).mul(j.best < j.bytes).sum())
        rows.append((ct.NAMES[c], len(x), (x.status == "valid").mean(), len(over), worst,
                     (x.status == "not comparable").sum(), smallest))
    body = "\n".join(
        f"{tex(n)} & {commas(k)} & {100 * v:.0f}\\,\\% & {commas(o) if o else '--'} & {w or '--'} & "
        f"{commas(nc) if nc else '--'} & {commas(s)} \\\\" for n, k, v, o, w, nc, s in rows)
    write("tab_outcome.tex", body + "\n")

    # size by tier
    lines = []
    for t, g in list(j.groupby("tier")) + [("all", j)]:
        name = "all" if t == "all" else f"tier {int(t)}"
        nxt = g.bestc[g.best < g.bytes].value_counts()
        lines.append(
            f"{name} & {commas(len(g))} & {g.bpv.median():.2f} & {100 * (g.bytes < g.best).mean():.0f}\\,\\% & "
            f"{100 * (1 - g.bytes.sum() / g.best.sum()):.1f}\\,\\% & {(g.best / g.bytes).median():.2f} \\\\")
        tag = "All" if t == "all" else {0: "Zero", 2: "Two", 4: "Four"}[int(t)]
        num(f"smallest{tag}", f"{100 * (g.bytes < g.best).mean():.0f}")
        num(f"fewer{tag}", f"{100 * (1 - g.bytes.sum() / g.best.sum()):.1f}")
        num(f"bits{tag}", f"{g.bpv.median():.2f}")
    write("tab_size.tex", "\n".join(lines) + "\n")
    raw = 24 * 721 * 1440 * 4
    num("sampleRatio", f"{raw * cases / j.bytes.sum():.0f}")

    # per variable: total bytes of the best other valid codec over Névé's, per tier
    pv = j.groupby(["var", "tier"]).apply(lambda g: g.best.sum() / g.bytes.sum(), include_groups=False).unstack()
    bp = j.groupby(["var", "tier"]).bpv.median().unstack()
    order = ["t2m", "d2m", "skt", "sst", "u10", "v10", "u100", "v100", "i10fg", "msl", "sp", "tcc", "tcwv",
             "tp", "sd", "ssrd", "cape", "swh"]
    assert sorted(order) == sorted(pv.index)
    out = []
    for v in order:
        cells = []
        for t in (0, 2, 4):
            r = pv.loc[v, t]
            s = f"{r:.2f}"
            cells.append(f"{tex(label(v, TIERS[v][t]))} & {bp.loc[v, t]:.2f} & " + (s if r >= 1 else f"\\textit{{{s}}}"))
        out.append(f"\\texttt{{{v}}} & " + " & ".join(cells) + " \\\\")
    write("tab_pervar.tex", "\n".join(out) + "\n")
    lose = [(v, int(t)) for v in order for t in (0, 2, 4) if pv.loc[v, t] < 1]
    num("losingCells", len(lose))
    num("winningCells", 54 - len(lose))
    num("bestVarRatio", f"{pv.max().max():.1f}")

    ll = d[d.codec.isin(ct.LOSSLESS)].groupby("codec").bpv.median()
    num("bitsBlosc", f"{ll['blosc-lz4']:.1f}")
    num("bitsZstd", f"{ll['f32+zstd']:.1f}")
    num("bitsPcodec", f"{ll['pcodec']:.1f}")

    om = lossy[lossy.codec == "om"]
    num("omOverShare", f"{100 * (om.status == 'did not meet the bound').mean():.0f}")
    eb = lossy[lossy.codec == "ebcc"]
    num("ebccCases", commas(len(eb)))
    num("ebccOver", (eb.status == "did not meet the bound").sum())
    num("ebccNotComparable", (eb.status == "not comparable").sum())

    # values outside physical limits, valid cases
    v = lossy[lossy.status == "valid"]
    nn = v[v["var"].isin(["cape", "sd", "ssrd", "tp", "tcwv", "swh", "i10fg"])]
    for c, tag in [("sz3", "Sz"), ("zfp", "Zfp"), ("ours", "Neve")]:
        x = nn[nn.codec == c]
        num(f"negShare{tag}", f"{100 * (x.neg_share > 0).mean():.0f}")


# --------------------------------------------------------------------------- rain

def rain():
    r = pd.read_csv(ROOT / "results" / "rain_totals.csv")
    assert r.error.isna().all()
    num("rainDays", r.date.nunique())
    names = {"neve": "N\\'ev\\'e (map on, as published)", "plain": "same coder, map off", "sz3": "SZ3"}
    lines = []
    for eb in (0.1, 0.01):
        for c in names:
            g = r[(r.eb_mm == eb) & (r.codec == c)]
            a = g.total_pct.abs()
            lines.append(
                f"$\\pm${eb:g}\\,mm & {names[c]} & {g.bpv.median():.2f} & {a.median():.3f} & {a.max():.3f} & "
                f"{100 * (g.dry_to_wet > 0).mean():.0f}\\,\\% & {commas(g.dry_to_wet.median())} & "
                f"{commas(g.wet_to_dry.median())} & {100 * (g.neg > 0).mean():.0f}\\,\\% \\\\")
        if eb == 0.1:
            lines.append("\\addlinespace")
    write("tab_rain.tex", "\n".join(lines) + "\n")
    g = r[(r.eb_mm == 0.1)]
    for c, tag in [("neve", "Neve"), ("plain", "Plain"), ("sz3", "Sz")]:
        x = g[g.codec == c]
        num(f"rainTotal{tag}", f"{x.total_pct.abs().median():.3f}".rstrip("0"))
        num(f"rainSign{tag}", "below" if (x.total_pct < 0).all() else "above" if (x.total_pct > 0).all() else "mixed")
        num(f"rainBits{tag}", f"{x.bpv.median():.2f}")


# --------------------------------------------------------------------------- profiles

def profiles(sizes, total):
    show = ["t2m", "u10", "msl", "tp", "sst", "tcc", "ssrd"]
    lines = []
    for v in show:
        cells = [tex(label(v, TIERS[v][PROFILES[p][v]])) for p in ("compact", "standard", "fine")]
        lines.append(f"\\texttt{{{v}}} & " + " & ".join(cells) + " \\\\")
    hours = (np.datetime64("2026-09-01") - np.datetime64("1979-01-01")).astype("timedelta64[h]").astype(int)
    raw_tb = 18 * hours * 721 * 1440 * 4 / 1e12
    lines.append("\\midrule")
    lines.append("one year, 18 variables & " + " & ".join(f"{sizes[p][0]:g}\\,GB" for p in sizes) + " \\\\")
    lines.append("whole record & " + " & ".join(f"{sizes[p][1]:g}\\,TB" for p in sizes) + " \\\\")
    lines.append("against 32-bit floats & " + " & ".join(
        f"{raw_tb / sizes[p][1]:.0f}$\\times$ smaller" for p in sizes) + " \\\\")
    write("tab_profiles.tex", "\n".join(lines) + "\n")
    num("recordHours", commas(hours))
    num("rawTB", f"{raw_tb:.0f}")
    num("totalTB", f"{total:g}")
    for p in sizes:
        num(f"{p}GB", f"{sizes[p][0]:g}")
        num(f"{p}TB", f"{sizes[p][1]:g}")
        # hours to download one year of the profile at 20 and 100 Mbit/s
        for rate, tag in [(20, "Slow"), (100, "Fast")]:
            h = sizes[p][0] * 8e3 / rate / 3600
            num(f"{p}Year{tag}", f"{h * 60:.0f} minutes" if h < 1 else f"{h:.1f} hours")
    arco_year = 18 * 8760 * 721 * 1440 * float(NUM["bitsBlosc"]) / 8 / 1e9
    num("arcoYearGB", f"{arco_year:.0f}")
    num("arcoYearFast", f"{arco_year * 8e3 / 100 / 3600:.0f}")
    num("arcoYearSlow", f"{arco_year * 8e3 / 20 / 3600 / 24:.1f}")
    num("gribVarYearGB", f"{8760 * 721 * 1440 * 2 / 1e9:.0f}")


# --------------------------------------------------------------------------- timed reads

def reads():
    r = pd.read_csv(ROOT / "results" / "read_speed.csv")
    r = r[r.neve == "0.3.2"]
    what = {"point": "one grid point, ten years, hourly", "region": "two variables over Europe, one month",
            "globe": "whole globe, one day (24 hours)"}
    labels = {"home-uk-wired-16cpu": "home", "datacentre-8cpu": "dc"}
    lines = []
    for q, text in what.items():
        a = r[(r["read"] == q) & (r.label == "home-uk-wired-16cpu")].iloc[0]
        b = r[(r["read"] == q) & (r.label == "datacentre-8cpu")].iloc[0]
        raw = a["values"] * 4 / 1e6
        lines.append(f"{text} & {commas(a['values'])} & {raw:.1f} & {a.mb_received_median:.1f} & "
                     f"{a.seconds_median:.1f} & {b.seconds_median:.1f} \\\\")
        tag = q.capitalize()
        num(f"read{tag}MB", f"{a.mb_received_median:.0f}" if a.mb_received_median > 20 else f"{a.mb_received_median:.1f}")
        num(f"read{tag}Seconds", f"{a.seconds_median:.0f}" if a.seconds_median > 10 else f"{a.seconds_median:.1f}")
    write("tab_reads.tex", "\n".join(lines) + "\n")
    a = r[(r["read"] == "point") & (r.label == "home-uk-wired-16cpu")].iloc[0]
    num("pointBytesPerValue", commas(a.mb_received_median * 1e6 / a["values"]))


# --------------------------------------------------------------------------- ERA5-Land

LAND_READS = [
    ("open", "open the pack (header and index)"),
    ("preview_day", "whole globe at 0.4$^\\circ$, one day"),
    ("preview_month", "whole globe at 0.4$^\\circ$, one month"),
    ("zoom_day_after_preview", "Central Europe at 0.1$^\\circ$, one day, after the preview"),
    ("zoom_month_after_preview", "Central Europe at 0.1$^\\circ$, one month, after the preview"),
    ("region_month_cold", "Central Europe at 0.1$^\\circ$, one month, no preview first"),
    ("point_month_cold", "one grid point, one month, hourly"),
    ("ocean_month", "a box of open ocean, one month"),
]


def land():
    import calendar

    sz = pd.read_csv(HERE / "land_sizes.csv", dtype={"month": str}).fillna("")
    hourly = sz[sz.profile != "static"]
    num("landPacks", commas(len(sz)))
    num("landTB", f"{sz.bytes.sum() / 1e12:.2f}")
    for prof in ("compact", "standard", "fine"):
        num(f"landTB{prof.capitalize()}", f"{hourly[hourly.profile == prof].bytes.sum() / 1e12:.2f}")
    std = hourly[hourly.profile == "standard"]
    per_month = std.groupby("month")["var"].nunique()
    nvar = int(per_month.max())
    full = per_month[per_month == nvar].index
    num("landVars", nvar)
    long_vars = std.groupby("var").month.nunique()
    n_long = int((long_vars > 100).sum())
    num("landVarsLong", n_long)
    num("landVarsShort", nvar - n_long)
    first_long = per_month[per_month >= n_long].index.min()
    month_name = lambda m: f"{calendar.month_name[int(m[5:])]} {m[:4]}"
    num("landFirstLong", month_name(first_long))
    num("landFirstFull", month_name(full.min()))
    num("landLast", month_name(per_month.index.max()))
    num("landMonthsLong", int((per_month >= n_long).sum()))
    num("landMonthsFull", len(full))

    # one complete calendar year with every variable
    years = pd.Series(full).str[:4].value_counts()
    year = sorted(y for y, n in years.items() if n == 12)[-1]
    num("landYear", year)
    hours = (366 if calendar.isleap(int(year)) else 365) * 24
    NY, NX = 1801, 3600
    pilot = pd.read_csv(ROOT / "results" / "era5land_pilot_eodc.csv")
    land_frac = float(pilot.land_frac.iloc[0])
    assert pilot.land_frac.nunique() == 1
    land_cells = land_frac * NY * NX
    num("landFraction", f"{100 * land_frac:.0f}")
    num("landCells", f"{land_cells / 1e6:.1f}")
    num("landGridCells", f"{NY * NX / 1e6:.1f}")
    num("landGridRatio", f"{NY * NX / (721 * 1440):.1f}")
    yr = hourly[hourly.month.str[:4] == year]
    lines, tot = [], 0.0
    for prof in ("compact", "standard", "fine"):
        x = yr[yr.profile == prof]
        gb, nv = x.bytes.sum() / 1e9, x["var"].nunique()
        raw_land = nv * hours * land_cells * 4 / 1e9
        bits = x.bytes.sum() * 8 / (nv * hours * land_cells)
        tot += gb
        num(f"landYearGB{prof.capitalize()}", f"{gb:.1f}")
        num(f"landBits{prof.capitalize()}", f"{bits:.2f}")
        num(f"landRatio{prof.capitalize()}", f"{raw_land / gb:.0f}")
        lines.append(f"{prof} & {nv} & {gb:.1f} & {raw_land / 1e3:.2f} & {raw_land / gb:.0f} & {bits:.2f} \\\\")
        if prof == "standard":
            num("landRawYearTB", f"{raw_land / 1e3:.1f}")
            num("landRawYearGridTB", f"{nv * hours * NY * NX * 4 / 1e12:.1f}")
            num("landStandardRecordTB", f"{gb * 575 / 12 / 1e3:.1f}")
    num("landYearGBAll", f"{tot:.0f}")
    num("landFineVars", yr[yr.profile == "fine"]["var"].nunique())
    write("tab_land_sizes.tex", "\n".join(lines) + "\n")
    v = yr[yr.profile == "standard"].groupby("var").bytes.sum() * 8 / (hours * land_cells)
    num("landBitsVarMin", f"{v.min():.2f}")
    num("landBitsVarMinName", f"\\code{{{v.idxmin()}}}")
    num("landBitsVarMax", f"{v.max():.2f}")
    num("landBitsVarMaxName", f"\\code{{{v.idxmax()}}}")

    # the nine variables stored with the exact-zero wrapper (codec ewd2+hier2)
    sys.path.insert(0, str(ROOT / "src"))
    from neve import era5land as L
    ez = [k for k, v in L.VARIABLES.items() if v.get("exact_zero")]
    names = {"tp": "precipitation", "sf": "snowfall", "ro": "runoff", "sro": "surface runoff",
             "smlt": "snowmelt", "sd": "snow depth, water equivalent", "sde": "snow depth",
             "ssrd": "solar radiation, downward", "ssr": "solar radiation, net"}
    assert set(ez) == set(names), ez
    num("landZeroVars", len(ez))
    num("landPlainVars", nvar - len(ez))
    ys = yr[yr.profile == "standard"]
    rows = []
    for k in names:
        v = L.VARIABLES[k]
        eb = v["eb"]["standard"]
        bound = f"{eb * 1e3:g}\\,mm" if v["units"] == "m" else f"{eb:g}\\,W\\,m$^{{-2}}$"
        bits = ys[ys["var"] == k].bytes.sum() * 8 / (hours * land_cells)
        assert v["dry_below"] in (0.0, 1e-8)
        dry = "$10^{-5}$\\,mm" if v["dry_below"] else "0"
        rows.append(f"{names[k]} & \\code{{{k}}} & {bound} & {dry} & "
                    f"{'yes' if v['mass_correct'] else 'no'} & {bits:.2f} \\\\")
    write("tab_land_zero.tex", "\n".join(rows) + "\n")
    zb = ys[ys["var"].isin(ez)].bytes.sum()
    num("landZeroShare", f"{100 * zb / ys.bytes.sum():.0f}")
    num("landZeroBits", f"{zb * 8 / (len(ez) * hours * land_cells):.2f}")
    num("landPlainBits", f"{(ys.bytes.sum() - zb) * 8 / ((nvar - len(ez)) * hours * land_cells):.2f}")
    num("landMassVars", sum(1 for k in ez if L.VARIABLES[k]["mass_correct"]))

    # do the published profiles agree on a day's land total? (land_totals.py)
    lt = pd.read_csv(HERE / "land_totals.csv")
    assert (lt.groupby(["var", "date"]).wet_values.nunique() == 1).all()   # same wet/dry map
    spread = lt.groupby(["var", "date"]).total_m.agg(lambda x: 100 * (x.max() - x.min()) / x.min())
    num("landRainAgree", f"{spread['tp'].max():.3f}")
    num("landTotalDays", {1: "one", 2: "two", 3: "three", 4: "four"}[lt[lt["var"] == "tp"].date.nunique()])
    ro = spread["ro"]
    num("landRunoffDiffLow", f"{ro.min():.2f}")
    num("landRunoffDiffHigh", f"{ro.max():.2f}")
    ch = pd.read_csv(HERE / "land_totals_chunks.csv")
    ch = ch[ch["var"] == "ro"]
    rel = (ch.standard - ch.compact).abs() / ch[["standard", "compact"]].max(axis=1)
    num("landRunoffChunks", commas(len(ch)))
    num("landRunoffChunksOff", int((rel > 0.01).sum()))
    num("landRunoffChunkWorst", f"{100 * rel.max():.0f}")
    # against a source, and the retry that fixes it (results/era5land_totals_check)
    txt = (ROOT / "results" / "era5land_totals_check" / "retry_test.txt").read_text()
    runs = {}
    for block in re.split(r"\n(?=\S)", txt.strip()):
        head, *rows = block.splitlines()
        got = {}
        for row in rows:
            m = re.search(r"max halvings (\d+): mass err ([+-][\d.]+)% .*? pack ([\d.]+) MB", row)
            got[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
        runs[" ".join(head.split()[:2])] = got
    for key, tag in [("tp fine", "RainFine"), ("ro standard", "RunoffStandard"), ("ro compact", "RunoffCompact")]:
        g = runs[key]
        num(f"land{tag}Off", f"{abs(g[0][0]):.2f}")
        num(f"land{tag}Fixed", f"{abs(g[1][0]):.3f}")
        num(f"land{tag}FixCost", f"{100 * (g[1][1] / g[0][1] - 1):.0f}")
    assert runs["ro standard"][0][0] > 0 and runs["ro compact"][0][0] > 0 and runs["tp fine"][0][0] > 0

    # live reads
    r = pd.read_csv(HERE / "land_reads.csv")
    g = r.groupby(["var", "query"]).agg(values=("values", "first"), requests=("requests", "median"),
                                        bytes=("bytes", "median"), seconds=("seconds", "median"))
    assert (r.groupby(["var", "query"]).bytes.nunique() == 1).all()

    def mb(b):
        return "0" if b == 0 else (f"{b / 1e6:.1f}" if b >= 1e6 else f"{b / 1e6:.2f}")

    lines = []
    for q, text in LAND_READS:
        a, b = g.loc[("t2m", q)], g.loc[("tp", q)]
        vals = commas(a["values"]) if a["values"] else "--"
        sec = lambda x: f"{x.seconds:.1f}" if x.seconds >= 0.05 else "0.0"
        lines.append(f"{text} & {vals} & {a.requests:.0f} & {mb(a.bytes)} & {sec(a)} & "
                     f"{b.requests:.0f} & {mb(b.bytes)} & {sec(b)} \\\\")
        tag = "".join(w.capitalize() for w in q.split("_"))
        num(f"land{tag}MB", mb(a.bytes))
        num(f"land{tag}Seconds", f"{a.seconds:.1f}")
        num(f"land{tag}RainMB", mb(b.bytes))
    write("tab_land_reads.tex", "\n".join(lines) + "\n")
    assert (r[r["query"] == "ocean_month"].nan_share == 1).all()
    num("landPointBytesPerValue", commas(g.loc[("t2m", "point_month_cold")].bytes
                                         / g.loc[("t2m", "point_month_cold")]["values"]))
    num("landZoomRaw", f"{g.loc[('t2m', 'zoom_month_after_preview')]['values'] * 4 / 1e6:.0f}")

    pk = pd.read_csv(HERE / "land_packs.csv").set_index("var")
    assert pk.chunks.nunique() == 1 and pk.sparse_chunks.nunique() == 1
    num("landChunks", commas(pk.chunks.iloc[0]))
    num("landSparseChunks", commas(pk.sparse_chunks.iloc[0]))
    num("landSparseShare", f"{100 * pk.sparse_chunks.iloc[0] / pk.chunks.iloc[0]:.0f}")
    num("landIndexMB", f"{pk.header_index_bytes.iloc[0] / 1e6:.1f}")
    num("landPackMB", f"{pk.pack_bytes['t2m'] / 1e6:.0f}")
    num("landPackRainMB", f"{pk.pack_bytes['tp'] / 1e6:.0f}")
    num("landPackRawGB", f"{744 * NY * NX * 4 / 1e9:.1f}")
    num("landBaseShare", f"{100 * pk.base_bytes['t2m'] / pk.pack_bytes['t2m']:.0f}")
    num("landBaseShareRain", f"{100 * pk.base_bytes['tp'] / pk.pack_bytes['tp']:.0f}")

    # pilot: bounds and rain totals against the source (four one-week windows of 2022)
    num("landPilotRuns", len(pilot))
    num("landPilotVars", pilot["var"].nunique())
    assert (pilot.max_err <= pilot.eb * (1 + 1e-6)).all()
    z = pilot[pilot.exact_zero]
    assert (z.false_wet_pct == 0).all()
    tp = pilot[pilot["var"] == "tp"]
    for prof in ("compact", "standard", "fine"):
        num(f"landRainOff{prof.capitalize()}", f"{tp[tp.profile == prof].mass_err_pct.abs().max():.3f}")

# --------------------------------------------------------------------------- data other than ERA5

OWN_ROWS = [
    # group, families, source, field of science
    ("frozen", ["oisst"], "NOAA OI sea-surface temperature", "ocean analysis"),
    ("frozen", ["ncep"], "NCEP/NCAR air temperature", "atmospheric reanalysis"),
    ("frozen", ["wrf"], "WRF temperature and wind", "regional weather model"),
    ("frozen", ["athena"], "Athena++ density and velocity", "astrophysical turbulence"),
    ("later", ["roms"], "ROMS salinity, 25\\,\\% land", "regional ocean model"),
    ("later", ["f3"], "Netherlands F3 amplitudes", "seismic survey"),
    ("later", ["nyx_relative"], "Nyx density and temperature$^{a}$", "cosmology"),
    ("exploratory", ["glorys_native", "glorys_regrid"], "GLORYS12 temperature, salinity, current", "ocean reanalysis"),
    ("exploratory", ["well_mixing"], "The Well, turbulent radiative layer", "fluid simulation"),
    ("exploratory", ["rayleigh_benard"], "Rayleigh--B\\'enard convection", "fluid simulation"),
    ("imaging", ["imaging_bound1", "imaging_bound16", "imaging_bound128"],
     "Brain scan, cell microscopy, radiographs", "16-bit imaging"),
    ("spectra", ["spectra_bound1", "spectra_bound16", "spectra_bound128"],
     "Three hyperspectral scenes", "remote sensing"),
    ("ccsds", ["ccsds_bound1", "ccsds_bound16", "ccsds_bound128"],
     "the same, against CCSDS 123$^{b}$", "remote sensing"),
]
OWN_GROUP = {"frozen": "Protocol fixed before the data were chosen; SPERR in both builds",
             "later": "Chosen after seeing the first results$^{c}$",
             "exploratory": "Exploratory$^{c}$",
             "imaging": "Integer data$^{c}$", "spectra": "Integer data$^{c}$", "ccsds": "Integer data$^{c}$"}
OWN_RECIPE = {"ncep_air": ("NCEP/NCAR air temperature, 2021", "0.05\\,K"),
              "roms_salt": ("ROMS salinity, 25\\,\\% land", "0.01"),
              "athena_dens": ("Athena++ density", "0.1\\,\\% of range"),
              "nyx_density": ("Nyx baryon density", "1\\,\\% of each value")}


def own():
    s = pd.read_csv(HERE / "other_data_study.csv").set_index("family")
    s.loc["nyx_relative", ["min_values", "max_values"]] = s.loc["nyx", ["min_values", "max_values"]].values

    # The frozen study again with SPERR as ClimateBenchPress builds it: the study's own
    # SPERR ran through hdf5plugin, the build Section 7.1 found far from SPERR's best.
    key = ["family", "sample", "field", "fraction"]
    m = pd.read_csv(HERE / "other_data_cases.csv").merge(pd.read_csv(HERE / "other_data_sperr.csv"), on=key)
    assert len(m) == 48
    for fam, g in m.groupby("family"):
        assert (int(g.hier2_bytes.sum()), int(g.best_other_bytes.sum())) == \
            (int(s.loc[fam, "hier2_bytes"]), int(s.loc[fam, "best_other_bytes"])), fam
    num("ownFrozenWinsStudy", int((m.hier2_bytes < m.best_other_bytes).sum()))
    num("ownFrozenPctStudy", f"{100 * (1 - m.hier2_bytes.sum() / m.best_other_bytes.sum()):.1f}")
    num("ownSperrBeatsBest", int((m.sperr_bytes < m.best_other_bytes).sum()))
    num("ownSperrBeatsNeve", int((m.sperr_bytes < m.hier2_bytes).sum()))
    num("ownSperrAlonePct", f"{100 * (1 - m.hier2_bytes.sum() / m.sperr_bytes.sum()):.0f}")
    over = m.sperr_max_error_over_bound
    num("ownSperrOver", int((over > 1).sum()))
    num("ownSperrOverMax", f"{100 * (over.max() - 1):.1f}")
    m["best"] = m[["best_other_bytes", "sperr_bytes"]].min(axis=1)
    for fam, g in m.groupby("family"):
        s.loc[fam, "wins"] = int((g.hier2_bytes < g.best).sum())
        s.loc[fam, "best_other_bytes"] = int(g.best.sum())
    lost = m[m.hier2_bytes >= m.best]
    num("ownFrozenLostAthena", int((lost.family == "athena").sum()))
    num("ownFrozenLost", len(lost))

    def agg(fams):
        r = s.loc[fams]
        return int(r.cases.sum()), int(r.wins.sum()), int(r.hier2_bytes.sum()), int(r.best_other_bytes.sum()), \
            int(r.min_values.min()), int(r.max_values.max())

    def diff(mine, other):                       # size against the best other codec
        return f"{'$-$' if mine < other else '+'}{abs(100 * (mine / other - 1)):.1f}\\,\\%"

    def values(lo, hi):
        f = lambda v: f"{v / 1e6:.1f}" if v >= 95_000 else f"{v / 1e6:.2f}"
        return f(lo) if lo == hi else f"{f(lo)}--{f(hi)}"

    lines, last = [], None
    for group, fams, name, field in OWN_ROWS:
        head = OWN_GROUP.get(group)
        if head and head != last:
            lines.append((r"\addlinespace" if lines else "") + rf"\multicolumn{{5}}{{l}}{{\emph{{{head}}}}} \\")
            last = head
        c, w, mine, other, lo, hi = agg(fams)
        lines.append(f"\\quad {name} & {field} & {values(lo, hi)} & {w} of {c} & {diff(mine, other)} \\\\")
    write("tab_own_study.tex", "\n".join(lines) + "\n")

    for tag, fams in [("Frozen", ["oisst", "ncep", "wrf", "athena"]),
                      ("Explore", ["glorys_native", "glorys_regrid", "well_mixing", "rayleigh_benard"]),
                      ("Later", ["roms", "f3"]), ("Nyx", ["nyx_relative"]), ("NyxAbs", ["nyx"]),
                      ("Athena", ["athena"]), ("Roms", ["roms"]),
                      ("Imaging", ["imaging_bound1", "imaging_bound16", "imaging_bound128"]),
                      ("ImagingTight", ["imaging_bound1"]),
                      ("Spectra", ["spectra_bound1", "spectra_bound16", "spectra_bound128"]),
                      ("Ccsds", ["ccsds_bound1", "ccsds_bound16", "ccsds_bound128"])]:
        c, w, mine, other, lo, hi = agg(fams)
        num(f"own{tag}Cases", c)
        num(f"own{tag}Wins", w)
        num(f"own{tag}Pct", f"{abs(100 * (1 - mine / other)):.1f}" if tag not in ("Ccsds",)
            else f"{100 * (1 - other / mine):.0f}")       # CCSDS: its saving against hier2
    assert (s.loc[["oisst", "ncep", "wrf", "athena"], "hier2_bytes"]
            < s.loc[["oisst", "ncep", "wrf", "athena"], "best_other_bytes"]).all()
    c, w, mine, other, _, _ = agg(["imaging_bound1", "imaging_bound16", "imaging_bound128"])
    assert mine > other and w == 6
    c, w, mine, other, _, _ = agg(["imaging_bound1"])
    assert mine > other and w == 0
    assert agg(["spectra_bound1"])[1] == 0 and agg(["spectra_bound16", "spectra_bound128"])[1] == 6
    assert agg(["ccsds_bound1", "ccsds_bound16", "ccsds_bound128"])[1] == 0
    nz = s.loc["nyx_nonpositive"]
    num("ownNyxBadPct", f"{100 * nz.hier2_bytes / nz.best_other_bytes:.0f}")
    allv = s[~s.group.isin(["speed", "nyx_nonpositive"])]
    num("ownMaxValuesM", f"{allv.max_values.max() / 1e6:.0f}")
    sp = s[s.group == "speed"]
    rd, wr = sp.hier2_bytes, sp.best_other_bytes          # MB/s read and write
    num("ownReadMBs", f"{rd['hier2-auto']:.0f}")
    num("ownReadSzMBs", commas(rd["sz3"]))
    num("ownReadSlower", f"{rd['sz3'] / rd['hier2-auto']:.1f}")
    num("ownWriteSlower", f"{wr['sz3'] / wr['hier2-auto']:.0f}")
    num("ownSpeedMB", f"{sp.min_values.iloc[0] / 1e6:.0f}")

    r = pd.read_csv(HERE / "other_data_repro.csv")
    d = r.study_bytes - r.released_payload_bytes
    assert len(r) == 48 and d.nunique() == 1 and r.groupby("family").size().to_dict() == \
        {"athena": 24, "ncep": 6, "oisst": 6, "wrf": 12}
    num("ownReproCases", len(r))
    num("ownReproBytes", int(d.iloc[0]))

    q = pd.read_csv(HERE / "other_data_recipe.csv").set_index("name")
    assert (q.max_error_over_bound <= 1).all() and list(q.index) == list(OWN_RECIPE)
    assert (q.chunks == "16x64x64").all() and (q.order == "spatial-major").all()
    kb = lambda b: f"{b / 1e3:.0f}"
    lines = []
    for name, (label, bound) in OWN_RECIPE.items():
        a = q.loc[name]
        shape = a["shape"].replace("x", r"$\times$")
        lines.append(f"{label} & {shape} & {bound} & {a.raw_bytes / 1e6:.1f} & {a.pack_bytes / 1e6:.2f} & "
                     f"{a.raw_bytes / a.pack_bytes:.1f} & {kb(a.point_bytes)} & {kb(a.cube_bytes)} & "
                     f"{kb(a.plane_bytes)} \\\\")
    write("tab_own_recipe.tex", "\n".join(lines) + "\n")
    est = (q.est_pack_bytes / q.pack_bytes - 1).abs() * 100
    num("ownEstWorst", f"{est.max():.0f}")
    over = (q.pack_bytes / q.one_chunk_bytes - 1) * 100
    num("ownChunkCostLow", f"{over.min():.0f}")
    num("ownChunkCostHigh", f"{over.max():.0f}")
    num("ownProfileSeconds", f"{q.profile_s.max():.1f}")
    num("ownRatioLow", f"{(q.raw_bytes / q.pack_bytes).min():.0f}")
    num("ownRatioHigh", f"{(q.raw_bytes / q.pack_bytes).max():.0f}")
    num("ownOpenKB", kb(q.open_bytes.iloc[0]))
    assert q.open_bytes.nunique() == 1 and (q.open_requests == 1).all()
    a = q.loc["ncep_air"]
    num("ownAirPointShare", f"{100 * a.point_bytes / a.pack_bytes:.0f}")
    a = q.loc["roms_salt"]
    num("ownRomsPointKB", kb(a.point_bytes))
    num("ownRomsPlaneShare", f"{100 * a.plane_bytes / a.pack_bytes:.0f}")
    num("ownRomsNanShare", f"{100 * a.nan_fraction:.0f}")


# --------------------------------------------------------------------------- tool-call costs

SHORT = {
    ("katrina", 1): "Hurricane track, 7 days",
    ("gulfstream", 1): "84 monthly sea-temperature maps",
    ("heatwave2003", 0): "27 days at one point",
    ("heatwave2003", 2): "August against 24 earlier Augusts, Europe",
    ("heatwave2003", 3): "same again, reference cached",
    ("greatstorm1987", 0): "single maps",
    ("elnino1997", 0): "December against 18 earlier, tropical Pacific",
}


def costs():
    res = json.loads((ROOT / "examples" / "results.json").read_text())
    pts = []
    for ex, v in res.items():
        for i, c in enumerate(v["calls"]):
            k = c["cost"]
            if k["blobs_decoded"] == 0:
                continue                      # the coverage listing reads no data
            pts.append((ex, i, k["mb_fetched"], k["wall_s"], k["requests"], k["blobs_decoded"], c["tool"]))
    mb = np.array([p[2] for p in pts]); s = np.array([p[3] for p in pts])
    num("callCount", len(pts))
    num("callMedianMB", f"{np.median(mb):.1f}")
    num("callMedianSeconds", f"{np.median(s):.1f}")
    num("callMaxMB", f"{mb.max():.0f}")
    num("callUnderThreeMB", int((mb <= 3).sum()))
    num("callTotalMB", f"{mb.sum():.0f}")

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    x = np.array([0.15, 140])
    for rate, yoff in [(10, 0), (100, 0)]:
        ax.plot(x, x * 8 / rate, color=GRID, lw=1, zorder=1)
    ax.text(150, 75, "10 Mbit/s", color=INK2, fontsize=6.5, ha="left", va="center")
    ax.text(150, 7.5, "100 Mbit/s", color=INK2, fontsize=6.5, ha="left", va="center")
    ax.scatter(mb, s, s=26, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    place = {("katrina", 1): (6, -3, "left"), ("gulfstream", 1): (-6, 3, "right"),
             ("heatwave2003", 0): (-6, 3, "right"), ("heatwave2003", 2): (-6, -9, "right"),
             ("heatwave2003", 3): (7, -3, "left"), ("greatstorm1987", 0): (-4, 7, "left"),
             ("elnino1997", 0): (-7, -2, "right")}
    for ex, i, m, w, *_ in pts:
        if (ex, i) in SHORT:
            dx, dy, ha = place[(ex, i)]
            ax.annotate(SHORT[(ex, i)], (m, w), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                        ha=ha, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.15, 400); ax.set_ylim(0.1, 100)
    ax.set_xticks([0.3, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("megabytes downloaded"); ax.set_ylabel("seconds in the tool (fetch and decode)")
    ax.grid(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(GEN / "fig_costs.pdf"); fig.savefig(GEN / "fig_costs.png", dpi=200)
    plt.close(fig)

    lines = []
    for ex, i, m, w, req, blobs, tool in sorted(pts, key=lambda p: p[2]):
        a = res[ex]["calls"][i]["args"]
        var = a.get("var", "msl, gust" if tool == "storm_track" else "")
        lines.append(f"{tex(ex)} & \\texttt{{{tex(tool)}}} & \\texttt{{{tex(var)}}} & {m:.2f} & {req} & "
                     f"{commas(blobs)} & {w:.1f} \\\\")
    write("tab_costs.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- ClimateBenchPress

CBP = [("neve-2d", "N\\'ev\\'e, each time step alone"), ("neve", "N\\'ev\\'e, as shipped (3-D)"),
       ("sperr", "SPERR"), ("sz3", "SZ3"), ("ebcc", "EBCC"), ("tthresh", "TTHRESH"),
       ("stochround-pco", "StochRound + PCodec"), ("bitround-pco-conservative-rel", "BitRound + PCodec"),
       ("zfp-round", "ZFP-ROUND"), ("zfp", "ZFP"), ("stochround", "StochRound + Zstd"),
       ("bitround-conservative-rel", "BitRound + Zstd"), ("jpeg2000", "JPEG2000")]


def cbp():
    d = pd.read_csv(ROOT / "results" / "climatebenchpress" / "ifs-uncompressed_all_results.csv")
    d = d.rename(columns={"Compression Ratio [raw B / enc B]": "ratio", "Error Bound Name": "level",
                          "Satisfies Bound (Passed)": "ok"})
    d["ok"] = d.ok.astype(str) == "True"
    cols = [(lv, v) for lv in ("low", "mid", "high") for v in ("10u", "10v", "msl")]
    piv = d.pivot_table(index="Compressor", columns=["level", "Variable"], values="ratio")
    okp = d.pivot_table(index="Compressor", columns=["level", "Variable"], values="ok", aggfunc="all")
    present = [c for c, _ in CBP if c in piv.index]
    valid = [c for c in present if okp.loc[c].all()]
    best = {col: max(piv.loc[c, col] for c in valid if not np.isnan(piv.loc[c, col])) for col in cols}
    lines = []
    for c, name in CBP:
        if c not in piv.index:
            continue
        cells = []
        for col in cols:
            r = piv.loc[c].get(col, np.nan)
            if np.isnan(r):
                cells.append("--")
            elif not okp.loc[c, col]:
                cells.append(f"\\textit{{({r:.1f})}}")
            elif r == best[col]:
                cells.append(f"\\textbf{{{r:.1f}}}")
            else:
                cells.append(f"{r:.1f}")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if c == "neve":
            lines.append("\\addlinespace")
    write("tab_cbp.tex", "\n".join(lines) + "\n")
    num("cbpCompressors", len(present))
    fails = pd.read_csv(ROOT / "results" / "climatebenchpress" / "ifs-uncompressed_failures.csv")
    failed = {c for c, g in fails.groupby("compressor") if len(g) == 3}
    note = [f"{n} is absent: the benchmark's build of it raised a runtime error at all three bounds."
            for c, n in CBP if c in failed and c not in piv.index]
    late = [n for c, n in CBP if c not in piv.index and c not in failed]
    if late:
        note.append(" and ".join(late) + " had not finished running when the paper was built.")
    num("cbpNote", " ".join(note))

    raw = 21 * 721 * 1440 * 8                           # one variable, float64
    size = lambda c: sum(raw / piv.loc[c, col] for col in cols) / 1e6
    for c, tag in [("neve", "Neve"), ("neve-2d", "NevePlane"), ("sperr", "Sperr"), ("sz3", "Sz")]:
        num(f"cbpTotal{tag}", f"{size(c):.1f}")
    rel = lambda a, b, sel: [piv.loc[a, col] / piv.loc[b, col] for col in cols if sel(col)]
    wind = lambda col: col[1] != "msl"
    w = rel("neve", "sperr", wind)
    num("cbpWindVsSperrLow", f"{100 * (min(w) - 1):.0f}")
    num("cbpWindVsSperrHigh", f"{100 * (max(w) - 1):.0f}")
    m = {col[0]: piv.loc["neve", col] / piv.loc["sperr", col] for col in cols if col[1] == "msl"}
    for lv in m:
        num(f"cbpMslVsSperr{lv.capitalize()}", f"{100 * (m[lv] - 1):+.0f}".replace("-", "$-$").replace("+", "$+$"))
    z = rel("neve", "sz3", lambda col: True)
    num("cbpVsSzLow", f"{100 * (min(z) - 1):.0f}")
    num("cbpVsSzHigh", f"{100 * (max(z) - 1):.0f}")
    e = rel("neve", "ebcc", lambda col: True)
    assert len(e) == 9
    num("cbpVsEbccLow", f"{100 * (min(e) - 1):.0f}")
    num("cbpVsEbccHigh", f"{100 * (max(e) - 1):.0f}")
    p = rel("neve-2d", "sperr", lambda col: True)
    num("cbpPlaneVsSperrLow", f"{100 * (min(p) - 1):.0f}")
    num("cbpPlaneVsSperrHigh", f"{100 * (max(p) - 1):.0f}")
    q = [1 - piv.loc["neve", col] / piv.loc["neve-2d", col] for col in cols]
    num("cbpPlaneSavingLow", f"{100 * min(q):.1f}")
    num("cbpPlaneSavingHigh", f"{100 * max(q):.1f}")
    mid = d[d.level == "mid"].groupby("Compressor")
    for c, tag in [("neve", "Neve"), ("sperr", "Sperr"), ("sz3", "Sz")]:
        g = mid.get_group(c)
        num(f"cbpPsnr{tag}", f"{g.PSNR.mean():.1f}")
        num(f"cbpEnc{tag}", f"{g['Encode Throughput [raw B / s]'].mean() / 1e6:.0f}")
        num(f"cbpDec{tag}", f"{g['Decode Throughput [raw B / s]'].mean() / 1e6:.0f}")
    mae = d.pivot_table(index="Compressor", columns=["level", "Variable"], values="MAE")
    r = [mae.loc["sperr", col] / mae.loc["neve", col] for col in cols]
    num("cbpSperrMaeLow", f"{min(r):.2f}")
    num("cbpSperrMaeHigh", f"{max(r):.2f}")
    r2 = d.assign(p=d["R^2 Correlation (Passed)"].astype(str) == "True").groupby("Compressor").p.sum()
    num("cbpRsqNeve", int(r2["neve"]))
    num("cbpRsqZfp", int(r2["zfp"]))


# --------------------------------------------------------------------------- frame spacing

def spacing():
    d = pd.read_csv(HERE / "spacing.csv")
    assert (d.max_err_joint <= d.bound).all() and (d.max_err_separate <= d.bound).all()
    d["gain"] = 100 * (d.separate_bytes / d.joint_bytes - 1)     # > 0: coding together is smaller
    m = d.groupby(["var", "spacing_h"]).gain.mean().unstack()
    names = {"u10": "10 m wind, eastward", "v10": "10 m wind, northward", "msl": "sea-level pressure"}
    colour = {"u10": BLUE, "v10": ORANGE, "msl": AQUA}
    hs = list(m.columns)
    xs = np.arange(len(hs))
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.axhline(0, color=INK2, lw=0.6)
    for v in ("u10", "v10", "msl"):
        for _, g in d[d["var"] == v].groupby("start"):
            ax.scatter(xs, g.sort_values("spacing_h").gain, s=9, color=colour[v], alpha=0.45, linewidth=0, zorder=2)
        ax.plot(xs, m.loc[v], color=colour[v], lw=2, zorder=3)
    end = {"u10": 5, "v10": -5, "msl": 0}
    for v in names:
        ax.annotate(names[v], (xs[-1], m.loc[v].iloc[-1]), xytext=(8, end[v] - 3), textcoords="offset points",
                    fontsize=7.5, color=INK, ha="left")
        ax.scatter([xs[-1] + 0.08], [m.loc[v].iloc[-1] + end[v] * 0.55], s=0)
    ax.text(0.02, 0.97, "coding the frames together is smaller", transform=ax.transAxes, fontsize=7, color=INK2,
            va="top")
    ax.text(0.02, 0.03, "coding each frame alone is smaller", transform=ax.transAxes, fontsize=7, color=INK2,
            va="bottom")
    ax.set_xticks(xs); ax.set_xticklabels([f"{h} h" for h in hs])
    ax.set_xlim(-0.3, len(hs) - 1 + 1.75)
    ax.set_ylim(-40, 35)
    ax.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    ax.set_yticklabels([f"{t:+d} %".replace("-", "\u2212") if t else "0" for t in [-30, -20, -10, 0, 10, 20, 30]])
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("time between frames"); ax.set_ylabel("size of 21 separate frames\nagainst one 3-D block")
    fig.tight_layout(pad=0.4)
    fig.savefig(GEN / "fig_spacing.pdf"); fig.savefig(GEN / "fig_spacing.png", dpi=200)
    plt.close(fig)

    lines = []
    for v in ("u10", "v10", "msl"):
        g = d[d["var"] == v]
        lo = g.groupby("spacing_h").gain.min(); hi = g.groupby("spacing_h").gain.max()
        lines.append(f"\\texttt{{{v}}} & {g.bound.iloc[0]:g} & " + " & ".join(
            f"${lo[h]:+.1f}$ / ${hi[h]:+.1f}$" for h in hs) + " \\\\")
    write("tab_spacing.tex", "\n".join(lines) + "\n")
    wind = d[d["var"] != "msl"].groupby("spacing_h").gain
    num("spacingWindHourly", f"{wind.mean()[1]:.0f}")
    num("spacingWindThree", f"{wind.mean()[3]:+.1f}".replace("+", ""))
    num("spacingWindSix", f"{-wind.mean()[6]:.0f}")
    num("spacingWindTwelve", f"{-wind.mean()[12]:.0f}")
    num("spacingWindDay", f"{-wind.mean()[24]:.0f}")
    msl = d[d["var"] == "msl"].groupby("spacing_h").gain.mean()
    num("spacingMslHourly", f"{msl[1]:.0f}")
    num("spacingMslThree", f"{-msl[3]:.0f}")
    num("spacingMslTwelve", f"{-msl[12]:.0f}")
    num("spacingRuns", len(d))


# --------------------------------------------------------------------------- one model, three profiles

def ablation():
    d = json.loads((ROOT / "results" / "profile_ablation" / "profile_ablation_summary.json").read_text())
    P = d["profiles"]
    rows = [("2m_temperature", "2 m temperature", "K"), ("mean_sea_level_pressure", "sea-level pressure", "hPa"),
            ("10m_u_component_of_wind", "10 m eastward wind", "m\\,s$^{-1}$"),
            ("instantaneous_10m_wind_gust", "10 m gust", "m\\,s$^{-1}$"),
            ("total_column_water_vapour", "column water vapour", "kg\\,m$^{-2}$"),
            ("total_cloud_cover", "cloud cover", "fraction"),
            ("surface_solar_radiation_downwards", "solar radiation", "W\\,m$^{-2}$")]
    lines, rel = [], {"standard": [], "compact": []}
    for k, name, unit in rows:
        m = {p: P[p]["interior_metrics"][k] for p in ("fine", "standard", "compact")}
        f = lambda x: f"{x:.3f}" if x < 1 else f"{x:.2f}" if x < 10 else f"{x:.1f}"
        lines.append(f"{name} ({unit}) & " + " & ".join(f(m[p]["rmse_3h"]) for p in m) + " & " +
                     " & ".join(f(m[p]["rmse_24h"]) for p in m) + f" & {f(m['fine']['pers_24h'])} \\\\")
        for p in rel:
            for h in ("rmse_3h", "rmse_24h"):
                rel[p].append(100 * (m[p][h] / m["fine"][h] - 1))
    sz = d["download_sizes_6tiles"]
    lines.append("\\midrule")
    lines.append("download for the box, 46 years (GB, estimated) & \\multicolumn{3}{c}{" + " / ".join(
        f"{sz[p]['box_6tiles_46yrs_gb']:g}" for p in ("fine", "standard", "compact")) + "} & & & & \\\\")
    write("tab_ablation.tex", "\n".join(lines) + "\n")
    for p, tag in [("standard", "Standard"), ("compact", "Compact")]:
        num(f"abl{tag}Low", f"{min(rel[p]):+.0f}".replace("-", "$-$").replace("+", "$+$"))
        num(f"abl{tag}High", f"{max(rel[p]):+.0f}".replace("-", "$-$").replace("+", "$+$"))
        num(f"ablBox{tag}", f"{sz[p]['box_6tiles_46yrs_gb']:g}")
    num("ablBoxFine", f"{sz['fine']['box_6tiles_46yrs_gb']:g}")


# --------------------------------------------------------------------------- layout test

def layout():
    d = pd.read_csv(ROOT / "results" / "retrieval_t2m_t2.csv")
    d = d[d.codec == "hier2"]
    assert d.ok.all()
    bpv = d.groupby("layout").archive_bpv.first()
    mb = d.pivot_table(index="layout", columns="query", values="mb_read")
    g, t, s = "day x globe", "day x 16x16 tiles", "6h x 16x16 tiles"
    num("layoutTileCost", f"{100 * (bpv[t] / bpv[g] - 1):.1f}")
    num("layoutSixHourCost", f"{100 * (bpv[s] / bpv[t] - 1):.0f}")
    q = "point, 1 week (Leeds)"
    num("layoutPointGlobeMB", f"{mb.loc[g, q]:.0f}")
    num("layoutPointTileMB", f"{mb.loc[t, q]:.2f}")
    q = "UK region, 1 day"
    num("layoutRegionGlobeMB", f"{mb.loc[g, q]:.1f}")
    num("layoutRegionTileMB", f"{mb.loc[t, q]:.2f}")


# --------------------------------------------------------------------------- SPERR, current build

def sperr_check():
    d = pd.read_csv(HERE / "sperr_check.csv")
    d["ratio"] = d.sperr_bytes / d.neve_bytes                 # > 1: Névé is smaller
    d["over"] = d.sperr_max_error_over_bound > 1
    order = [v for v in ["t2m", "d2m", "skt", "u10", "v10", "u100", "v100", "i10fg", "msl", "sp", "tcc",
                         "tcwv", "tp", "sd", "ssrd", "cape"] if v in set(d["var"])]
    assert set(order) == set(d["var"]), set(d["var"]) - set(order)
    lines = []
    for v in order:
        cells = []
        for t in (0, 2, 4):
            r = d[(d["var"] == v) & (d.tier == t)]
            if not len(r):
                cells += ["", "--"]; continue
            r = r.iloc[0]
            s = f"{r.ratio:.2f}"
            s = s if r.ratio >= 1 else f"\\textit{{{s}}}"
            cells += [tex(label(v, TIERS[v][t])), s + ("$^{*}$" if r.over else "")]
        lines.append(f"\\texttt{{{v}}} & " + " & ".join(cells) + " \\\\")
    write("tab_sperr.tex", "\n".join(lines) + "\n")
    bd = pd.read_csv(HERE / "sperr_builds.csv").set_index(["codec", "field"]).sample_over_benchmark_size
    num("sperrBuildWind", f"{bd[('sperr', '10u')]:.1f}")
    num("sperrBuildPressure", f"{bd[('sperr', 'msl')]:.1f}")
    num("szBuildLow", f"{100 * (1 - bd['sz3'].max()):.0f}")
    num("szBuildHigh", f"{100 * (1 - bd['sz3'].min()):.0f}")
    assert (bd["zfp"] - 1).abs().max() < 0.01
    num("sperrCases", len(d))
    num("sperrVars", d["var"].nunique())
    num("sperrNeveSmaller", int((d.ratio > 1).sum()))
    num("sperrOver", int(d.over.sum()))
    num("sperrWorstOver", f"{100 * (d.sperr_max_error_over_bound.max() - 1):.2f}")
    num("sperrTotal", f"{100 * (d.sperr_bytes.sum() / d.neve_bytes.sum() - 1):+.0f}".replace("-", "$-$").replace("+", "$+$"))
    for t, tag in [(0, "Zero"), (2, "Two"), (4, "Four")]:
        g = d[d.tier == t]
        num(f"sperrTotal{tag}", f"{100 * (g.sperr_bytes.sum() / g.neve_bytes.sum() - 1):+.0f}".replace("-", "$-$").replace("+", "$+$"))
    w = d[d["var"].isin(["t2m", "d2m", "skt", "u10", "v10", "u100", "v100", "i10fg"])]
    num("sperrWindTempLow", f"{100 * (w.ratio.min() - 1):.0f}")
    num("sperrWindTempHigh", f"{100 * (w.ratio.max() - 1):.0f}")
    pr = d[d["var"] == "msl"]
    assert (pr[pr.tier < 4].ratio < 1).all() and abs(pr[pr.tier == 4].ratio.iloc[0] - 1) < 0.02
    num("sperrPressureLoose", f"{100 * (1 - pr[pr.tier < 4].ratio.max()):.0f}")
    num("sperrPressureLooseMax", f"{100 * (1 - pr[pr.tier < 4].ratio.min()):.0f}")
    sp = d[d["var"] == "sp"]
    assert (sp.ratio > 1).all()
    num("sperrSpLow", f"{100 * (sp.ratio.min() - 1):.0f}")
    num("sperrSpHigh", f"{100 * (sp.ratio.max() - 1):.0f}")
    sd = d[d["var"] == "sd"]
    num("sperrSnowLow", f"{sd.ratio.min():.0f}")
    num("sperrSnowHigh", f"{sd.ratio.max():.0f}")
    num("sperrTotalPlain", f"{100 * (d.sperr_bytes.sum() / d.neve_bytes.sum() - 1):.0f}")
    num("sperrPending", 48 - len(d))
    tp = d[(d["var"] == "tp") & (d.tier == 0)]
    num("sperrRainLoose", f"{1 / tp.ratio.iloc[0]:.1f}")
    lose = d[d.ratio < 1]
    assert set(zip(lose["var"], lose.tier)) == {("msl", 0), ("msl", 2), ("tp", 0)}, lose
    rest = d[~d["var"].isin(["t2m", "d2m", "skt", "u10", "v10", "u100", "v100", "i10fg", "msl", "sp", "sd", "tp"])]
    num("sperrOtherLow", f"{100 * (rest.ratio.min() - 1):.0f}")
    num("sperrOtherHigh", f"{100 * (rest.ratio.max() - 1):.0f}")
    rain = d[(d["var"] == "tp") & (d.tier > 0)]
    num("sperrRainTightLow", f"{100 * (rain.ratio.min() - 1):.0f}")
    num("sperrRainTightHigh", f"{100 * (rain.ratio.max() - 1):.0f}")
    num("sperrSmallerVars", ", ".join(sorted(set(d[d.ratio < 1]["var"]))))


# --------------------------------------------------------------------------- ERA5-Land: check and comparison

def land_rivals():
    """The 1 % check of the published ERA5-Land files (exp/era5land_validate.py) and the
    comparison with other codecs on a tenth of its days (exp/era5land_rivals.py)."""
    R = ROOT / "results"
    chk = pd.read_csv(R / "era5land_sample" / "rows.csv")
    assert chk.error.isna().all() and (chk.n_over == 0).all() and (chk.mask_diff == 0).all()
    assert (chk.dry_to_wet.fillna(0) == 0).all() and (chk.below_lo == 0).all() and (chk.above_hi == 0).all()
    num("landCheckVars", chk["var"].nunique())
    num("landCheckDays", commas(chk[["date", "var"]].drop_duplicates().shape[0]))
    num("landCheckProfiles", commas(len(chk)))
    sfc = 100 * chk[(chk["var"] == "sf") & (chk.profile == "compact")].total_rel
    assert sfc.mean() < 0 and sfc.abs().max() == -sfc.min()
    num("landCheckSnowMean", f"{-sfc.mean():.1f}")
    num("landCheckSnowWorst", f"{-sfc.min():.1f}")
    rest = chk[chk.total_rel.notna() & ~((chk["var"] == "sf") & (chk.profile == "compact"))]
    num("landCheckTotalRest", f"{100 * rest.groupby(['var', 'profile']).total_rel.mean().abs().max():.1f}")
    assert (100 * chk[chk.total_grid_rel.notna()].groupby(["var", "profile"]).total_grid_rel.mean().abs()).max() < 0.02

    d = pd.read_csv(R / "era5land_rivals" / "rows.csv")
    d.loc[d.codec == "neve", "bytes"] += 48 * 19 * 38        # the day's share of the file index, as in the summary
    key = ["date", "var", "profile"]
    lossy = d[d.profile.notna()].copy()
    assert lossy.error.isna().all() and d.error.isna().all()
    lossy["ok"] = (lossy.mask_diff == 0) & ((lossy.max_over_eb <= 1.0) | ((lossy.codec == "sperr") & (lossy.max_over_eb <= 1.01)))
    ok = lossy[lossy.ok]
    nv = ok[ok.codec == "neve"][key + ["bytes"]].rename(columns={"bytes": "neve"})
    assert len(nv) == len(lossy[lossy.codec == "neve"])
    best = ok[ok.codec != "neve"].sort_values("bytes").groupby(key, as_index=False).first()
    j = nv.merge(best, on=key)
    j["ratio"] = j.bytes / j.neve
    ship = ok[(ok.codec == "sz3") & (ok.fill == "asis")][key + ["bytes"]].rename(columns={"bytes": "shipped"})
    j = j.merge(ship, on=key)
    j["r0"] = j.shipped / j.neve
    assert len(j) == len(nv)
    num("landRivalDays", d[["date", "var"]].drop_duplicates().shape[0])
    num("landRivalCases", len(j))
    num("landRivalSmallest", int((j.ratio > 1).sum()))
    num("landRivalSmallestShare", f"{100 * (j.ratio > 1).mean():.0f}")
    num("landRivalMedian", f"{j.ratio.median():.2f}")
    assert (j.r0 > 1).all()
    num("landRivalShipped", f"{j.r0.median():.1f}")
    num("landRivalShippedLow", f"{j.r0.min():.1f}")
    num("landRivalShippedHigh", f"{j.r0.max():.1f}")
    num("landRivalWork", f"{100 * (1 - (j.bytes / j.shipped).median()):.0f}")
    num("landRivalMaskKB", f"{lossy[lossy.codec == 'sperr'].mask_bytes.iloc[0] / 1e3:.1f}")

    # ZFP on the field with its missing values
    za = lossy[(lossy.codec == "zfp") & (lossy.fill == "asis")]
    zf = lossy[(lossy.codec == "zfp") & (lossy.fill != "asis")]
    assert len(za) == len(j) and (za.max_over_eb > 1).all() and zf.ok.all()
    num("landRivalZfpPoints", commas(za.n_over.median()))
    num("landRivalZfpShare", f"{100 * (za.n_over / za.n_values).median():.2f}")
    num("landRivalZfpSlack", f"{zf.max_over_eb.max():.2f}")
    assert all(lossy[lossy.codec == c].ok.all() for c in ("neve", "sz3", "sz3-lr", "sz3-interp", "sz3-xyt", "sz3-2d"))

    # SPERR
    sp = lossy[lossy.codec == "sperr"].merge(nv, on=key)
    assert sp.ok.all()
    num("landRivalSperrCases", len(sp))
    num("landRivalSperrSmaller", int((sp.bytes < sp.neve).sum()))
    assert set(sp[sp.bytes < sp.neve]["var"]) <= {"ssrd", "strd", "tp", "sf"}, set(sp[sp.bytes < sp.neve]["var"])
    num("landRivalSperrMedian", f"{(sp.bytes / sp.neve).median():.2f}")
    num("landRivalSperrOver", int((sp.max_over_eb > 1).sum()))
    num("landRivalSperrWorstOver", f"{100 * (sp.max_over_eb.max() - 1):.1f}")
    num("landRivalBestSperr", int((j.codec == "sperr").sum()))
    assert set(j.codec) <= {"sperr", "sz3", "sz3-lr", "sz3-interp", "sz3-xyt", "sz3-2d"}, set(j.codec)

    # where Névé is not the smallest
    med = j.groupby(["var", "profile"]).ratio.median()
    behind = {k for k, v in med.items() if v < 1}
    assert behind == {("ssrd", "compact"), ("ssrd", "standard"), ("strd", "compact"), ("strd", "standard"),
                      ("tp", "compact"), ("tp", "standard"), ("sf", "compact"), ("sf", "standard"),
                      ("stl3", "compact")}, behind
    wins = j.groupby(["var", "profile"]).ratio.apply(lambda r: (r > 1).sum())
    assert all(wins[k] == 0 for k in behind - {("stl3", "compact")})
    ahead = med[[k for k in med.index if k not in behind]]
    num("landRivalAheadLow", f"{ahead.min():.2f}")
    num("landRivalAheadHigh", f"{ahead.max():.2f}")
    rad = med[[k for k in behind if k[0] in ("ssrd", "strd")]]
    num("landRivalRadLow", f"{rad.min():.2f}")
    num("landRivalRadHigh", f"{rad.max():.2f}")
    num("landRivalSoilThree", f"{med[('stl3', 'compact')]:.2f}")
    wet = j[j["var"].isin(["tp", "sf"]) & (j.ratio < 1)]
    assert len(wet) == len(j[j["var"].isin(["tp", "sf"]) & (j.profile != "fine")])
    num("landRivalWetLow", f"{100 * (wet.dry_to_wet / wet.n_dry).min():.0f}")
    num("landRivalWetHigh", f"{100 * (wet.dry_to_wet / wet.n_dry).max():.0f}")
    num("landRivalWetTotal", f"{100 * wet.total_rel.abs().max():.0f}")
    num("landRivalWetTotalMedian", f"{100 * wet.total_rel.abs().median():.1f}")
    nvw = lossy[(lossy.codec == "neve") & lossy["var"].isin(["tp", "sf"])]
    assert (nvw.dry_to_wet == 0).all()
    num("landRivalRainFine", f"{med[('tp', 'fine')]:.2f}")

    # speed, MB of float32 per second, measured with all eight cores busy
    for c, tag in [("neve", "Neve"), ("sz3", "Sz"), ("zfp", "Zfp"), ("sperr", "Sperr")]:
        g = lossy[lossy.codec == c]
        mb = g.n_grid * 4 / 1e6
        num(f"landRivalEnc{tag}", f"{(mb / g.t_enc).median():.0f}")
        num(f"landRivalDec{tag}", f"{(mb / g.t_dec).median():.0f}")

    sp_ = lambda c, col: float(NUM[f"landRival{col}{c}"])
    assert sp_("Neve", "Enc") < sp_("Sz", "Enc") < sp_("Zfp", "Enc") and sp_("Sz", "Dec") < sp_("Neve", "Dec") < sp_("Zfp", "Dec")
    names = [("t2m", "2\\,m temperature"), ("d2m", "2\\,m dewpoint"), ("skt", "skin temperature"),
             ("stl1", "soil temperature, layer 1"), ("stl2", "soil temperature, layer 2"),
             ("stl3", "soil temperature, layer 3"), ("stl4", "soil temperature, layer 4"),
             ("swvl1", "soil water, layer 1"), ("swvl2", "soil water, layer 2"), ("swvl3", "soil water, layer 3"),
             ("swvl4", "soil water, layer 4"), ("u10", "10\\,m wind, eastward"), ("v10", "10\\,m wind, northward"),
             ("sp", "surface pressure"), ("snowc", "snow cover"), ("sde", "snow depth"),
             ("strd", "thermal radiation, downward"), ("ssrd", "solar radiation, downward"),
             ("tp", "precipitation"), ("sf", "snowfall")]
    assert {k for k, _ in names} == set(j["var"]), set(j["var"]) ^ {k for k, _ in names}
    m0 = j.groupby(["var", "profile"]).r0.median()
    lines = []
    for k, n in names:
        cells = []
        for prof in ("compact", "standard", "fine"):
            if (k, prof) not in med.index:
                cells += ["", ""]; continue
            r = f"{med[(k, prof)]:.2f}"
            cells += [f"{m0[(k, prof)]:.1f}", r if med[(k, prof)] >= 1 else f"\\textit{{{r}}}"]
        lines.append(f"{n} & \\code{{{k}}} & " + " & ".join(cells) + " \\\\")
    write("tab_land_rivals.tex", "\n".join(lines) + "\n")


def main():
    GEN.mkdir(exist_ok=True)
    sizes, total, train = card()
    era5_sample()
    rain()
    profiles(sizes, total)
    reads()
    costs()
    cbp()
    spacing()
    ablation()
    layout()
    sperr_check()
    land()
    land_rivals()
    own()
    write("tab_train.tex", "\n".join(
        f"{n} & " + " & ".join(c.replace("±", "$\\pm$") for c in train[k]) + " \\\\"
        for k, n in [("era5", "ERA5 from ARCO-ERA5 (uncompressed values)"),
                     ("fine", "N\\'ev\\'e fine ($\\pm$0.01\\,K)"),
                     ("standard", "N\\'ev\\'e standard ($\\pm$0.1\\,K)"),
                     ("persistence", "persistence (no model)")]) + "\n")
    write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(NUM.items())))
    (GEN / "numbers.json").write_text(json.dumps(NUM, indent=1, sort_keys=True) + "\n")
    print(f"{len(NUM)} numbers, tables and figures in {GEN}")


if __name__ == "__main__":
    main()
