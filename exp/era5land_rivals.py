"""ERA5-Land against other codecs, on whole days from the validation sample.

Takes every N-th day of each variable from the sample that exp/era5land_validate.py
drew (OUT/sample.csv of that run), reads the day from ECMWF's ARCO store, and codes it
at the bounds the dataset publishes with:

    neve        the builder's settings (24 x 96 x 96 chunks, two bands; the bytes a
                month file stores for that day; the summary adds the day's share of
                the file's index, 34,656 bytes)
    sz3*        SZ3, five settings (the best of them is the fair comparison)
    zfp         ZFP fixed accuracy
    sperr       SPERR point-wise error, the build ClimateBenchPress ships
                (numcodecs-wasm-sperr), not the HDF5 filter
    lossless    blosc-lz4 per hour (the codec of the ARCO store), pcodec on float32

ERA5-Land has no values over sea (two thirds of the grid). Névé skips those points.
The other codecs are the released packages, unmodified; what differs is what they are
given. Each of SZ3 and ZFP is run on three inputs and the smallest result within the
bound counts for it:

    asis        the field as it is, NaN over sea (--fills asis). SZ3 codes it and returns
                the NaN, so no mask is stored. ZFP returns numbers over sea, so the mask is
                stored and counted; whether it keeps the bound on land depends on the
                machine (it did on arm64 macOS, it did not on x86-64 Linux; see
                exp/zfp_missing_values.py). SPERR refuses NaN.
    smooth      the sea filled with the mean of the nearest land (coarse to fine), then
                100 steps of 4-neighbour averaging over the sea points; the missing-value
                mask is stored and counted
    const       the sea filled with the hour's land mean; mask stored and counted

The row-wise interpolation of the ERA5 comparison (exp/rivals.py) and a nearest-land
fill were tried on three days and were never the smaller. SPERR runs with the smooth
fill only (the better one for it in every trial). Its WebAssembly build took about 35
seconds per case on x86-64 Linux and 6 to 8 minutes on an Apple arm64 laptop, so on a
slow machine it can be given fewer days with --every and --tag. EBCC is left out: it
does not take missing values.

Every output is decoded and checked with the checks of era5land_validate.py: error
against the bound at every land point, limits, dry and wet points, totals.

usage:
  python exp/era5land_rivals.py run OUT --sample SAMPLE.csv [--every 10] [--workers N]
                                        [--codecs a,b] [--vars a,b] [--limit K] [--tag T]
                                        [--fills asis,smooth,const]
  (a second run with --tag T writes OUT/rows_T: e.g. --codecs sperr --tag sperr)
  python exp/era5land_rivals.py summary OUT
"""
import argparse, csv, datetime as dt, os, pathlib, sys, tempfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import era5land_validate as V     # noqa: E402

SZ3 = ["sz3", "sz3-lr", "sz3-interp", "sz3-xyt", "sz3-2d"]
LOSSY = ["neve"] + SZ3 + ["zfp", "sperr"]
LOSSLESS = ["blosc-lz4", "pcodec"]
PROFILES = ("compact", "standard", "fine")
FIELDS = ["date", "var", "profile", "eb", "codec", "fill", "bytes", "mask_bytes", "n_values", "n_grid", "error",
          "mask_diff", "max_over_eb", "n_over", "rmse", "bias", "below_lo", "above_hi",
          "n_dry", "dry_to_wet", "wet_to_dry", "total_src", "total_rel", "total_grid_rel", "band_abs_rel",
          "chunks_wet", "chunks_off",
          "t_enc", "t_dec", "code"]
# A month file's index holds 48 bytes for each of a day's 19 x 38 chunks (offsets, lengths
# and digests of both bands). The rows record Névé's chunk bytes; the summary adds this,
# as the others are charged for their missing-value mask.
NEVE_INDEX_DAY = 48 * (-(-1801 // 96)) * (-(-3600 // 96))
SPERR_HOURS = int(os.environ.get("SPERR_HOURS", "24"))   # hours coded as one SPERR volume


FILLS = {"sperr": ("smooth",)}                           # other codecs: both fills
SMOOTH_STEPS = 100


def fill_smooth(x, steps=SMOOTH_STEPS):
    """Fill NaN smoothly in both grid directions: every missing point takes the mean of
    the nearest block of valid points (coarse to fine), then `steps` rounds of 4-neighbour
    averaging over the missing points only (east-west wraps, the rows at the poles repeat)."""
    m = np.isnan(x)
    T = x.shape[0]
    levels = [(np.where(m, np.float32(0), x), (~m).astype(np.float32))]
    while levels[-1][0].shape[1] > 1 or levels[-1][0].shape[2] > 1:
        a, b = levels[-1]
        y2, x2 = (a.shape[1] + 1) // 2, (a.shape[2] + 1) // 2
        pa = np.zeros((T, 2 * y2, 2 * x2), np.float32); pb = np.zeros_like(pa)
        pa[:, :a.shape[1], :a.shape[2]] = a; pb[:, :b.shape[1], :b.shape[2]] = b
        levels.append((pa.reshape(T, y2, 2, x2, 2).sum((2, 4)), pb.reshape(T, y2, 2, x2, 2).sum((2, 4))))
    a, b = levels[-1]
    cur = a / np.maximum(b, 1)
    for a, b in levels[-2::-1]:
        up = np.repeat(np.repeat(cur, 2, 1), 2, 2)[:, :a.shape[1], :a.shape[2]]
        cur = np.where(b > 0, a / np.maximum(b, 1), up)
    out = np.where(m, cur, x).astype(np.float32)
    del levels, cur
    for _ in range(steps):
        s = np.roll(out, 1, 2); s += np.roll(out, -1, 2)
        s[:, 1:] += out[:, :-1]; s[:, 0] += out[:, 0]
        s[:, :-1] += out[:, 1:]; s[:, -1] += out[:, -1]
        s *= np.float32(0.25)
        np.copyto(out, s, where=m)
    return out


def fill_const(x):
    m = np.isnan(x)
    out = x.copy()
    for t in range(x.shape[0]):
        out[t][m[t]] = np.float32(np.nanmean(x[t], dtype=np.float64))
    return out


def pick(sample, every):
    """Every `every`-th day of each variable, in date order."""
    by = {}
    for d, v, p in sample:
        by.setdefault(v, []).append((d, v, p))
    return sorted(x for v in sorted(by) for x in by[v][::every])


# ---- codecs: each returns (bytes, decoded float32 array, decode seconds)

def c_neve(x, xf, eb, var, prof, threads):
    from neve import cloudpack, era5land
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "x.nvpk"
        era5land.pack_era5land(p, x, var, profile=prof, chunks=era5land.DEFAULT_CHUNKS, order="spatial-major",
                               progressive=era5land.DEFAULT_PROGRESSIVE, deaccumulate=False, threads=threads)
        with cloudpack.CloudPack(p) as pk:
            n = int(V._lengths(pk, 0).sum())
            t = time.perf_counter()
            y = pk.read(slice(None))
    return n, y, time.perf_counter() - t


def c_adapter(name):
    def f(x, xf, eb, var, prof, threads):
        from neve import codecs
        c = codecs.BY_NAME[name]
        blobs = c.encode(xf, eb)              # xf has no NaN: the adapter adds no mask of its own
        t = time.perf_counter()
        y = np.asarray(c.decode(blobs, x.shape, eb), np.float32).reshape(x.shape)
        return sum(map(len, blobs)), y, time.perf_counter() - t
    return f


def c_asis(name):
    """The released codec on the field as it is, NaN included (no fill, no adapter)."""
    def f(x, xf, eb, var, prof, threads):
        from neve import codecs
        if name == "zfp":
            import zfpy
            b = zfpy.compress_numpy(np.ascontiguousarray(x), tolerance=eb)
            t = time.perf_counter()
            y = zfpy.decompress_numpy(b)
            return len(b), y, time.perf_counter() - t
        c = codecs.BY_NAME[name]
        a = x.transpose(2, 1, 0) if c.axes == "xyt" else x
        blobs = [c._one(a, eb)] if c.dims == 3 else [c._one(h, eb) for h in a]
        t = time.perf_counter()
        y = np.array(c.decode(blobs + [b""], x.shape, eb), np.float32).reshape(x.shape)
        return sum(map(len, blobs)), y, time.perf_counter() - t
    return f


def c_sperr(x, xf, eb, var, prof, threads):
    import numcodecs_wasm_sperr
    c = numcodecs_wasm_sperr.Sperr(mode="pwe", pwe=float(eb))
    n, parts, t_dec = 0, [], 0.0
    for h in range(0, x.shape[0], SPERR_HOURS):
        b = c.encode(np.ascontiguousarray(xf[h:h + SPERR_HOURS]))
        n += b.nbytes if hasattr(b, "nbytes") else len(bytes(b))
        t = time.perf_counter()
        parts.append(np.asarray(c.decode(b), np.float32).reshape(xf[h:h + SPERR_HOURS].shape))
        t_dec += time.perf_counter() - t
    return n, np.concatenate(parts), t_dec


def c_blosc(x):
    import numcodecs
    c = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)
    return sum(len(c.encode(np.ascontiguousarray(x[i]))) for i in range(x.shape[0]))


def c_pcodec(x):
    from pcodec import standalone, ChunkConfig
    return len(standalone.simple_compress(np.ascontiguousarray(x).ravel(), ChunkConfig()))


CODECS = dict(neve=c_neve, sperr=c_sperr, **{n: c_adapter(n) for n in SZ3 + ["zfp"]})
ASIS = {n: c_asis(n) for n in SZ3 + ["zfp"]}

_SRC = None


def pair_job(date, var, profiles, rows_dir, codecs_, threads, code, fills_=("smooth", "const")):
    global _SRC
    from neve import backend, codecs, era5land, era5land_ingest as ing
    try:
        backend.set_encoder("rust")
    except Exception:
        pass
    if _SRC is None:
        _SRC = ing.ECMWFArcoSource(dl_threads=16)
    short, spec = era5land.resolve_var(var)
    day = dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc)
    x = _SRC.load_hours(short, day, 24)
    m = np.isnan(x)
    mask_bytes = len(codecs.mask_encode(m))
    need = {f for c in codecs_ if c in LOSSY and c != "neve" for f in FILLS.get(c, fills_)}
    fills = {k: fn(x) for k, fn in (("smooth", fill_smooth), ("const", fill_const)) if k in need}
    base = dict(date=date, var=short, n_values=int((~m).sum()), n_grid=int(x.size), code=code)
    rows = []
    for cn, fn in (("blosc-lz4", c_blosc), ("pcodec", c_pcodec)):
        if cn in codecs_:
            r = dict(base, profile="", eb=0.0, codec=cn, fill="", error="", mask_bytes=0)
            try:
                t = time.perf_counter(); r["bytes"] = fn(x); r["t_enc"] = round(time.perf_counter() - t, 2)
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {e}"[:200]; traceback.print_exc()
            rows.append(r)
    for prof in [p for p in PROFILES if p in profiles]:
        eb = float(spec["eb"][prof])
        for cn in [c for c in LOSSY if c in codecs_]:
            for fl in ("",) if cn == "neve" else FILLS.get(cn, fills_):
                r = dict(base, profile=prof, eb=eb, codec=cn, fill=fl, error="", mask_bytes=0 if cn == "neve" else mask_bytes)
                try:
                    t = time.perf_counter()
                    n, y, t_dec = (ASIS if fl == "asis" else CODECS)[cn](x, fills.get(fl), eb, short, prof, threads)
                    r["t_enc"] = round(time.perf_counter() - t - t_dec, 2); r["t_dec"] = round(t_dec, 2)
                    if fl == "asis" and np.array_equal(np.isnan(y), m):
                        r["mask_bytes"] = 0               # the codec returned the missing values itself
                    elif cn != "neve":
                        y[m] = np.nan                     # the stored mask is the source's
                    r["bytes"] = int(n) + r["mask_bytes"]
                    r.update(V.compare(x, y, eb, spec, era5land.DEFAULT_CHUNKS))
                    del y
                except Exception as e:
                    r["error"] = f"{type(e).__name__}: {e}"[:200]; traceback.print_exc()
                rows.append(r)
    f = rows_dir / f"{date}_{short}.csv"
    with open(f.with_suffix(".tmp"), "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
    os.replace(f.with_suffix(".tmp"), f)
    return sum(1 for r in rows if r["error"])


def summary(out):
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for f in sorted(out.glob("rows*/*.csv"))], ignore_index=True)
    d.to_csv(out / "rows.csv", index=False)
    d.loc[d.codec == "neve", "bytes"] += NEVE_INDEX_DAY
    d["bpv"] = 8 * d["bytes"] / d["n_values"]
    lossy = d[d.codec.isin(LOSSY)].copy()
    # SPERR's output, read as float32, can pass the bound by rounding; up to 1 % over is counted for it
    lossy["ok"] = lossy.error.isna() & (lossy.mask_diff == 0) & (
        (lossy.max_over_eb <= 1.0) | ((lossy.codec == "sperr") & (lossy.max_over_eb <= 1.01)))
    key = ["date", "var", "profile"]
    L = ["# ERA5-Land against other codecs\n",
         f"{d[['date', 'var']].drop_duplicates().shape[0]} variable-days, {lossy[key].drop_duplicates().shape[0]} cases "
         f"(a variable-day at one published bound). Bits are per land value. Névé's size is its chunk bytes for the day "
         f"plus {NEVE_INDEX_DAY:,} bytes for that day's share of the month file's index; the others' size includes "
         f"the missing-value mask where they need one. Code: {', '.join(sorted(set(d.code.astype(str))))}.\n",
         "## Bound\n", "| Codec | Cases | Within the bound | Worst error / bound | Failed to run |", "|---|---:|---:|---:|---:|"]
    for c in LOSSY:
        g = lossy[lossy.codec == c]
        if len(g):
            L.append(f"| {c} | {len(g)} | {int(g.ok.sum())} | {g.max_over_eb.max():.4f} | {int(g.error.notna().sum())} |")
    n_vd = d[["date", "var"]].drop_duplicates().shape[0]
    n_sp = lossy[lossy.codec == "sperr"][["date", "var"]].drop_duplicates().shape[0]
    L.append("\nA case of SZ3 or ZFP is counted once per input (as is, smooth fill, constant fill). "
             + (f"SPERR ran on {n_sp} of the {n_vd} variable-days. " if 0 < n_sp < n_vd else "")
             + "Where SPERR's output as float32 is over the bound by at most 1 %, the case is still counted for it "
             "in the size tables.")
    za = lossy[(lossy.codec == "zfp") & (lossy.fill == "asis") & lossy.error.isna()]
    zf = lossy[(lossy.codec == "zfp") & (lossy.fill != "asis") & lossy.error.isna()]
    zfp_note = ""
    if len(za):
        bad = za[za.max_over_eb > 1]
        zfp_note = (f"given the field with its missing values, ZFP was over the bound on land in {len(bad)} of {len(za)} cases"
                    + (f" (median {int(bad.n_over.median()):,} of {int(bad.n_values.median()):,} land values in a case, "
                       f"by {bad.max_over_eb.median():,.0f} times the bound at the median)" if len(bad) else ""))
        L.append(f"\nAll of ZFP's failures are on one input: {zfp_note}. With the sea filled it was within the bound in "
                 f"{int(zf.ok.sum())} of {len(zf)}. ZFP's documentation does not support missing values in its lossy "
                 "modes, and what it does with them depends on the machine: the same package on the same array kept "
                 "the bound on an Apple arm64 laptop and broke it on this x86-64 machine (README).")
    ok = lossy[lossy.ok]
    best = ok[ok.codec != "neve"].sort_values("bytes").groupby(key, as_index=False).first()
    nv = ok[ok.codec == "neve"][key + ["bytes"]].rename(columns={"bytes": "neve"})
    j = nv.merge(best[key + ["bytes", "codec"]], on=key, how="left")
    j["ratio"] = j["bytes"] / j["neve"]
    L += ["\n## Size: the best other codec within the bound, relative to Névé\n",
          "Above 1 means Névé is smaller.\n",
          "| Variable | Profile | Cases | Névé smallest | Median ratio | Lowest | Highest | Best other codec (most often) |",
          "|---|---|---:|---:|---:|---:|---:|---|"]
    for (v, p), g in sorted(j.groupby(["var", "profile"]), key=lambda t: (t[0][0], PROFILES.index(t[0][1]))):
        r = g.ratio.dropna()
        L.append(f"| {v} | {p} | {len(g)} | {int((r > 1).sum())} | {r.median():.2f} | {r.min():.2f} | {r.max():.2f} | "
                 f"{g.codec.mode().iat[0] if g.codec.notna().any() else 'none'} |")
    r = j.ratio.dropna()
    L.append(f"\nAll cases: Névé is the smallest in {int((r > 1).sum())} of {len(j)} "
             f"({int(j.ratio.isna().sum())} with no other codec within the bound); median ratio {r.median():.2f}.\n")
    oo = ok[(ok.codec == "sz3") & (ok.fill == "asis")][key + ["bytes"]].rename(columns={"bytes": "shipped"})
    if len(oo):
        jj = j.merge(oo, on=key)
        jj["r0"] = jj.shipped / jj.neve
        L += ["## As shipped, and after our work on the others\n",
              "What someone gets who hands each codec the array as it is, missing values included, with its default "
              "settings and the bound, against what the others reach after the work described in the README (filling "
              "the sea, storing a mask, five SZ3 settings, three inputs, the smallest result kept). As shipped, SZ3 is "
              "the only one of the three that returns a usable field: ZFP returns numbers where values are missing"
              + (f" and, {zfp_note}," if zfp_note else "") + " and "
              "SPERR refuses the array. Névé is the same in both columns: one call, no preparation.\n",
              "| Variable | Profile | Cases | SZ3 as shipped / Névé | Névé smaller | Best other after our work / Névé | Névé smaller |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for (v, p), g in sorted(jj.groupby(["var", "profile"]), key=lambda t: (t[0][0], PROFILES.index(t[0][1]))):
            L.append(f"| {v} | {p} | {len(g)} | {g.r0.median():.2f} | {int((g.r0 > 1).sum())} | "
                     f"{g.ratio.median():.2f} | {int((g.ratio > 1).sum())} |")
        L.append(f"\nAll {len(jj)} cases: as shipped, Névé is smaller than SZ3 in {int((jj.r0 > 1).sum())} (median ratio "
                 f"{jj.r0.median():.2f}); after our work on the others, in {int((jj.ratio > 1).sum())} (median "
                 f"{jj.ratio.median():.2f}). The work makes the best other file {100 * (1 - (jj['bytes'] / jj.shipped).median()):.0f} % "
                 "smaller than SZ3 as shipped (median).\n")
    inp = ok[ok.codec.isin(SZ3 + ["zfp"])]
    if inp.fill.nunique() > 1:
        w = inp.sort_values("bytes").groupby(key + ["codec"], as_index=False).first()
        names = [f for f in ("asis", "smooth", "const") if f in set(inp.fill)]
        L += ["## Which input gave SZ3 and ZFP their smallest file\n",
              "Cases won by each input, per codec, among results within the bound. `asis` is the field as it is, "
              "with missing values; the other two are the sea filled by us, with the mask stored beside it.\n",
              "| Codec | " + " | ".join(names) + " | Median size as is / best fill |", "|---|" + "---:|" * (len(names) + 1)]
        for c in SZ3 + ["zfp"]:
            g = w[w.codec == c]
            if len(g):
                a = inp[(inp.codec == c) & (inp.fill == "asis")].set_index(key).bytes
                b = inp[(inp.codec == c) & (inp.fill != "asis")].groupby(key).bytes.min()
                q = (a / b).dropna()
                L.append(f"| {c} | " + " | ".join(str(int((g.fill == f).sum())) for f in names) + " | "
                         + (f"{q.median():.2f}" if len(q) else "n/a") + " |")
        L.append("")
    L += ["## Median bits per land value\n", "| Codec | " + " | ".join(PROFILES) + " |", "|---|" + "---:|" * len(PROFILES)]
    for c in LOSSY:
        g = lossy[(lossy.codec == c) & lossy.error.isna()].groupby(key, as_index=False).bpv.min()   # the better fill
        if len(g):
            L.append(f"| {c} | " + " | ".join(f"{g[g.profile == p].bpv.median():.3f}" for p in PROFILES) + " |")
    for c in LOSSLESS:
        g = d[(d.codec == c) & d.error.isna()]
        if len(g):
            L.append(f"| {c} (lossless) | {g.bpv.median():.2f} | | |")
    sp = lossy[(lossy.codec == "sperr") & lossy.error.isna()]
    if len(sp):
        o = ok[~ok.codec.isin(["neve", "sperr"])].sort_values("bytes").groupby(key, as_index=False).first()
        k = sp[key + ["bytes", "max_over_eb", "n_over"]].merge(nv, on=key).merge(
            o[key + ["bytes", "codec"]].rename(columns={"bytes": "other", "codec": "other_codec"}), on=key, how="left")
    if len(sp) and len(k):
        L += ["\n## SPERR, case by case\n",
              f"{sp[['date', 'var']].drop_duplicates().shape[0]} variable-days, {len(sp)} cases. Sizes relative to Névé; "
              "above 1 means Névé is smaller.\n",
              "| Variable | Profile | Date | SPERR / Névé | Best of the rest / Névé | Rest: codec | "
              "SPERR worst error / bound | Points over |", "|---|---|---|---:|---:|---|---:|---:|"]
        for _, r in k.sort_values(["var", "profile", "date"], key=lambda c: c.map(PROFILES.index) if c.name == "profile" else c).iterrows():
            L.append(f"| {r['var']} | {r['profile']} | {r['date']} | {r['bytes'] / r['neve']:.2f} | "
                     f"{r['other'] / r['neve']:.2f} | {r['other_codec']} | {r['max_over_eb']:.5f} | {int(r['n_over'])} |")
        q = k["bytes"] / k["neve"]
        L.append(f"\nSPERR is smaller than Névé in {int((q < 1).sum())} of {len(k)} cases and smaller than every other "
                 f"codec but Névé in {int((k['bytes'] < k['other']).sum())}; median SPERR / Névé {q.median():.2f}. "
                 f"Over the bound as float32 in {int((k.max_over_eb > 1).sum())} cases, by at most "
                 f"{100 * (k.max_over_eb.max() - 1):.2f} %.")
    tm = d[d.error.isna() & d.t_enc.notna()].copy()
    if len(tm):
        tm["mb"] = tm.n_grid * 4 / 1e6
        L += ["\n## Speed\n",
              "Seconds for one variable-day at one bound (24 hours of the 1801 x 3600 grid, 622 MB as float32), "
              "and the throughput that is. Measured while the machine's eight cores were all busy with other "
              "cases, so every figure is lower than on an idle machine; the order between codecs is what to read. "
              "Névé's time is the dataset's writer on two threads, with its checks, and its reader. The others "
              "run as their packages do by default, and their time leaves out filling the sea and coding the mask. "
              "SPERR is a WebAssembly build on one thread, coding the day as one volume, and its speed depends "
              "heavily on the machine (README).\n\n"
              "There are two SPERR builds in common use and they are far apart. This run uses "
              "`numcodecs-wasm-sperr` 0.2.0, the one ClimateBenchPress ships: the slowest codec here, and the one "
              "that gives small files. The HDF5 filter in `hdf5plugin` is an older SPERR that runs natively and faster but gave "
              "files 1.9 to 3.3 times larger at the same bound on the benchmark's fields "
              "(`paper-access/sperr_builds.csv`); it is not used here.\n",
              "| Codec | Cases | Encode, median s | Decode, median s | Encode MB/s | Decode MB/s |", "|---|---:|---:|---:|---:|---:|"]
        for c in LOSSY + LOSSLESS:
            g = tm[tm.codec == c]
            if len(g):
                e, dd = g.t_enc.median(), g.t_dec.median()
                sec = lambda t: f"{t:.0f}" if t >= 10 else f"{t:.1f}"
                rate = lambda t: f"{(g.mb / t.clip(lower=0.01)).median():.0f}" if (g.mb / t.clip(lower=0.01)).median() >= 10 else f"{(g.mb / t.clip(lower=0.01)).median():.1f}"
                L.append(f"| {c} | {len(g)} | {sec(e)} | " + (sec(dd) if dd == dd else "n/a") + f" | {rate(g.t_enc)} | "
                         + (rate(g.t_dec) if dd == dd else "n/a") + " |")
    tot = lossy[lossy.total_src.notna() & lossy.error.isna()]
    if len(tot):
        L += ["\n## Rain and snowfall: totals and dry points\n",
              "| Variable | Profile | Codec | Days | Global total, mean error | worst | Dry points made wet |", "|---|---|---|---:|---:|---:|---:|"]
        for (v, p, c), g in tot.groupby(["var", "profile", "codec"]):
            a = 100 * g.total_rel
            L.append(f"| {v} | {p} | {c} | {len(g)} | {a.mean():+.3f} % | {a[a.abs().idxmax()]:+.3f} % | "
                     f"{100 * g.dry_to_wet.sum() / max(1, g.n_dry.sum()):.2f} % |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--sample", type=pathlib.Path)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--codecs", default=",".join(LOSSY + LOSSLESS))
    ap.add_argument("--vars", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fills", default="smooth,const", help="inputs for SZ3 and ZFP: asis, smooth, const")
    a = ap.parse_args()
    if a.cmd == "summary":
        return summary(a.out)
    with open(a.sample) as fh:
        sample = [(r["date"], r["var"], r["profiles"].split("+")) for r in csv.DictReader(fh)]
    todo = pick(sample, a.every)
    if a.vars:
        todo = [p for p in todo if p[1] in set(a.vars.split(","))]
    rows_dir = a.out / ("rows_" + a.tag if a.tag else "rows")
    rows_dir.mkdir(parents=True, exist_ok=True)
    n_all = len(todo)
    todo = [p for p in todo if not (rows_dir / f"{p[0]}_{p[1]}.csv").exists()]
    if a.limit:
        todo = todo[:a.limit]
    code = V.code_version()
    print(f"{n_all} variable-days picked, {len(todo)} to do, code {code}", flush=True)
    t0, done, errs = time.time(), 0, 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(pair_job, d, v, p, rows_dir, a.codecs.split(","), a.threads, code, tuple(a.fills.split(","))): (d, v) for d, v, p in todo}
        for f in as_completed(futs):
            done += 1
            try:
                errs += f.result()
            except Exception as e:
                errs += 1
                print(f"FAILED {futs[f]}: {type(e).__name__}: {e}", flush=True)
            el = time.time() - t0
            print(f"{done}/{len(todo)} done, {errs} errors, {el / 60:.0f} min, "
                  f"about {el / done * (len(todo) - done) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
