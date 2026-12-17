"""ERA5-Land rain and snowfall: what the encoder's tolerance for a chunk total costs and buys.

An exact-zero pack with the total correction encodes a chunk again with half the bound
when its decoded total is further from the source's than

    max(mass_rtol * total, mass_noise * eb * sqrt(n_wet)).

This script takes every N-th rain and snowfall day of the validation sample
(OUT/sample.csv of exp/era5land_validate.py), reads it from ECMWF's ARCO store, and
encodes it at each published bound with several settings of (mass_retries, mass_noise).
Per setting: the day's bytes, the error of the global total (area-weighted), the sum of
the chunks' absolute total errors as a share of the global total, and the worst error
against the bound. Setting (0, -) is the encoder before the check existed.

usage:
  python exp/era5land_total_tolerance.py run OUT --sample SAMPLE.csv [--every 3] [--workers N]
  python exp/era5land_total_tolerance.py summary OUT
"""
import argparse, csv, datetime as dt, os, pathlib, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import era5land_validate as V     # noqa: E402

VARS = ("tp", "sf")
PROFILES = ("compact", "standard", "fine")
SETTINGS = [(0, 0.5), (2, 0.5), (2, 0.2), (2, 0.1), (4, 0.1), (4, 0.05), (6, 0.02), (8, 0.0)]
FIELDS = ["date", "var", "profile", "eb", "retries", "noise", "bytes", "total_src", "total_rel",
          "chunk_abs_rel", "max_over_eb", "n_over", "dry_to_wet", "wet_to_dry", "t_enc", "code"]

_SRC = None


def job(date, var, profiles, out, threads, code):
    global _SRC
    from neve import backend, cloudpack, era5land, era5land_ingest as ing
    backend.set_encoder("rust")
    if _SRC is None:
        _SRC = ing.ECMWFArcoSource(dl_threads=16)
    short, spec = era5land.resolve_var(var)
    x = _SRC.load_hours(short, dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc), 24)
    wet = x > 0                                                    # NaN compares false
    w = np.cos(np.deg2rad(np.linspace(90, -90, x.shape[1])))[:, None]
    sx = np.where(wet, x, 0).sum(0, dtype=np.float64)
    cx = V._blocks(sx, *era5land.DEFAULT_CHUNKS[1:])
    tx = float((sx * w).sum())
    rows = []
    for prof in [p for p in PROFILES if p in profiles]:
        eb = float(spec["eb"][prof])
        ref = None
        for retries, noise in SETTINGS:
            with tempfile.TemporaryDirectory() as d:
                p = pathlib.Path(d) / "x.nvpk"
                t = time.perf_counter()
                cloudpack.write_pack(p, x, eb=eb, chunks=era5land.DEFAULT_CHUNKS, order="spatial-major",
                                     base_order="axis0-major", progressive=era5land.DEFAULT_PROGRESSIVE,
                                     sparse_nan=True, exact_zero=True, dry_below=float(spec["dry_below"]),
                                     mass_correct=True, mass_retries=retries, mass_noise=noise,
                                     lo=float(spec["lo"]), hi=float(spec["hi"]), axes=("time", "lat", "lon"),
                                     threads=threads)
                t_enc = time.perf_counter() - t
                with cloudpack.CloudPack(p) as pk:
                    y = pk.read(slice(None)); n = int(V._lengths(pk, 0).sum())
            if (retries, noise) == (2, 0.5):                      # the builder's call must give the same day
                with tempfile.TemporaryDirectory() as d:
                    z, zlen = V._encode_day(x, short, prof, pathlib.Path(d) / "b.nvpk", threads)
                    if int(zlen.sum()) != n or not np.array_equal(z, y, equal_nan=True):
                        raise AssertionError(f"{date} {short} {prof}: write_pack call differs from pack_era5land")
                    del z
            c = V.compare(x, y, eb, spec, era5land.DEFAULT_CHUNKS)
            sy = np.where(wet, y, 0).sum(0, dtype=np.float64)
            cy = V._blocks(sy, *era5land.DEFAULT_CHUNKS[1:])
            rows.append(dict(date=date, var=short, profile=prof, eb=eb, retries=retries, noise=noise, bytes=n,
                             total_src=tx, total_rel=(float((sy * w).sum()) - tx) / tx if tx else 0.0,
                             chunk_abs_rel=float(np.abs(cy - cx).sum() / cx.sum()) if cx.sum() else 0.0,
                             max_over_eb=c["max_over_eb"], n_over=c["n_over"], dry_to_wet=c["dry_to_wet"],
                             wet_to_dry=c["wet_to_dry"], t_enc=round(t_enc, 1), code=code))
            del y
    f = out / "rows" / f"{date}_{short}.csv"
    with open(f.with_suffix(".tmp"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, FIELDS); wr.writeheader(); wr.writerows(rows)
    os.replace(f.with_suffix(".tmp"), f)


def summary(out):
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for f in sorted((out / "rows").glob("*.csv"))], ignore_index=True)
    d.to_csv(out / "rows.csv", index=False)
    base = d[d.retries == 0].set_index(["date", "var", "profile"]).bytes
    d["grow"] = d.bytes / d.set_index(["date", "var", "profile"]).index.map(base).values - 1
    L = ["# ERA5-Land rain and snowfall: tolerance for a chunk total\n",
         f"{d[['date', 'var']].drop_duplicates().shape[0]} variable-days. Code: {', '.join(sorted(set(d.code.astype(str))))}.\n",
         "Global total: error of the day's area-weighted total, mean and worst over the days. Chunk totals: the sum "
         "of the chunks' absolute total errors as a share of the global total, mean over the days. Bytes: against "
         "the encoder without the check (retries 0).\n",
         "| Variable | Profile | Retries | Noise term | Days | Global total, mean | worst | Chunk totals | Bytes | Worst error / bound |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (v, p), g in sorted(d.groupby(["var", "profile"]), key=lambda t: (t[0][0], PROFILES.index(t[0][1]))):
        for (r, n), h in g.groupby(["retries", "noise"], sort=False):
            a = 100 * h.total_rel
            L.append(f"| {v} | {p} | {r} | {n if r else '-'} | {len(h)} | {a.mean():+.4f} % | {a[a.abs().idxmax()]:+.4f} % | "
                     f"{100 * h.chunk_abs_rel.mean():.3f} % | {100 * (h.bytes.sum() / base.loc[list(zip(h.date, h['var'], h.profile))].sum() - 1):+.2f} % | "
                     f"{h.max_over_eb.max():.6f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--sample", type=pathlib.Path)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "summary":
        return summary(a.out)
    with open(a.sample) as fh:
        sample = [(r["date"], r["var"], r["profiles"].split("+")) for r in csv.DictReader(fh)]
    todo = [x for v in VARS for x in [s for s in sample if s[1] == v][::a.every]]
    (a.out / "rows").mkdir(parents=True, exist_ok=True)
    todo = [p for p in todo if not (a.out / "rows" / f"{p[0]}_{p[1]}.csv").exists()]
    if a.limit:
        todo = todo[:a.limit]
    code = V.code_version()
    print(f"{len(todo)} variable-days to do, code {code}", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, d, v, p, a.out, a.threads, code): (d, v) for d, v, p in todo}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:
                print(f"FAILED {futs[f]}: {type(e).__name__}: {e}", flush=True)
            print(f"{done}/{len(todo)} done, {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
