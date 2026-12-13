"""Small benchmark against other compressors and archive formats, on whole days
spread across eras and seasons, at matched pointwise bounds.

    ours        neve production path: 16 x 16 tiles, safe.py, hier2 (the bytes a
                month pack actually stores per day, index excluded)
    sz3*        SZ3, five settings (best of them is the fair comparison)
    zfp, sperr  ZFP fixed accuracy, SPERR point-wise
    ebcc        EBCC (JPEG2000 base + wavelet residual, max_error_target = bound)
    om          Open-Meteo file format, pfor_delta_2d, scale = 1 / (2 x bound)
                (its rounding error then equals the bound), chunks (46, 90, 24)
    lossless    blosc-lz4 per hour (Google ARCO's codec), pcodec on float32
                (Earthmover's choice), float32 + zstd

Per row: bits per value, worst error / bound, RMSE, mean bias, error of the
east-west gradient, physical violations, encode and decode seconds.

usage: python exp/rivals.py OUT_DIR [--workers N] [--codecs a,b] [--vars ...]
"""
import argparse, csv, io, os, pathlib, sys, tempfile, time, traceback
os.environ.setdefault("EBCC_LOG_LEVEL", "4")
try:
    import ebcc
    os.environ["HDF5_PLUGIN_PATH"] = ebcc.EBCC_FILTER_DIR + os.pathsep + os.environ.get("HDF5_PLUGIN_PATH", "")
except Exception:
    ebcc = None
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from neve.tiers import TIERS, NONNEG, UNIT_INTERVAL     # noqa: E402

DATES = ["1980-01-15", "2000-04-15", "2015-07-15", "2024-10-15"]
VARS = ["t2m", "u10", "msl", "tp", "tcc", "ssrd"]
TIER_IDX = [0, 2, 4]
LOSSY = ["ours", "sz3", "sz3-2d", "sz3-lr", "sz3-interp", "sz3-xyt", "zfp", "sperr", "ebcc", "om"]
LOSSLESS = ["blosc-lz4", "pcodec", "f32+zstd"]
FIELDS = ["date", "var", "tier", "eb", "codec", "bytes", "bpv", "max_over_eb", "rmse", "bias",
          "grad_rmse", "grad_max", "neg_share", "over1_share", "dry_wet_share", "t_enc", "t_dec", "error"]


def data_dir():
    from neve.paths import DATA
    return pathlib.Path(DATA) / "rivals"


def load(date, var):
    p = data_dir() / date / f"{var}.npy"
    if not p.exists():
        from neve.build import Source
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p.with_suffix(".tmp.npy"), Source().day(var, date))
        os.replace(p.with_suffix(".tmp.npy"), p)
    return np.load(p)


# ---- codecs: each returns (bytes, decoded float32 array)

def c_ours(x, eb, var):
    from neve import build, pack, wetdry
    r = build.encode_day(var, x, (TIERS[var].index(eb),))[TIERS[var].index(eb)]
    t = time.perf_counter()
    y = np.empty_like(x)
    for b, ((y0, y1), (x0, x1)) in zip(r["blobs"], pack.TILES):
        y[:, y0:y1, x0:x1] = wetdry.decode_any(b)       # rain blobs are wetdry
    return r["bytes"], y, time.perf_counter() - t


def c_neve_codec(name):
    def f(x, eb, var):
        from neve import codecs
        c = codecs.BY_NAME[name]
        c.var = var
        blobs = c.encode(x, eb)
        t = time.perf_counter()
        y = np.array(c.decode(blobs, x.shape, eb), np.float32)
        if getattr(c, "mask_last", False):          # these adapters fill missing points to code
            y[codecs.mask_decode(blobs[-1], x.shape).astype(bool)] = np.nan   # them; the mask
        return sum(map(len, blobs)), y, time.perf_counter() - t                # travels in blobs[-1]
    return f


def c_ebcc(x, eb, var):
    if not np.isfinite(x).all():                # EBCC aborts the whole process (C exit) on NaN
        raise ValueError("EBCC does not accept missing values (NaN): not comparable on this field")
    import h5py
    from ebcc.filter_wrapper import EBCC_Filter
    flt = EBCC_Filter(base_cr=100, height=x.shape[1], width=x.shape[2],
                      residual_opt=("max_error_target", float(eb)), data_dim=3)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.h5")
        with h5py.File(p, "w") as h:
            h.create_dataset("x", data=x, **flt)
        with h5py.File(p, "r") as h:
            n = h["x"].id.get_storage_size()
            t = time.perf_counter()
            y = h["x"][...]
    return n, y, time.perf_counter() - t


def c_om(x, eb, var):
    import omfiles
    scale = 1.0 / (2.0 * eb)
    xt = np.ascontiguousarray(x.transpose(1, 2, 0))        # (lat, lon, time) as Open-Meteo stores
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.om")
        w = omfiles.OmFileWriter(p)
        v = w.write_array(xt, chunks=[46, 90, 24], scale_factor=scale, compression="pfor_delta_2d")
        w.close(v)
        n = os.path.getsize(p)
        t = time.perf_counter()
        r = omfiles.OmFileReader(p)
        y = np.asarray(r[...], np.float32).transpose(2, 0, 1)
    return n, y, time.perf_counter() - t


def c_blosc(x, eb, var):
    import numcodecs
    c = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)
    bs = [c.encode(np.ascontiguousarray(x[i])) for i in range(x.shape[0])]
    t = time.perf_counter()
    y = np.stack([np.frombuffer(c.decode(b), np.float32).reshape(x.shape[1:]) for b in bs])
    return sum(map(len, bs)), y, time.perf_counter() - t


def c_pcodec(x, eb, var):
    from pcodec import standalone, ChunkConfig
    b = standalone.simple_compress(np.ascontiguousarray(x).ravel(), ChunkConfig())
    t = time.perf_counter()
    y = standalone.simple_decompress(b).reshape(x.shape)
    return len(b), y, time.perf_counter() - t


CODECS = dict(ours=c_ours, ebcc=c_ebcc, om=c_om, **{"blosc-lz4": c_blosc, "pcodec": c_pcodec},
              **{n: c_neve_codec(n) for n in ("sz3", "sz3-2d", "sz3-lr", "sz3-interp", "sz3-xyt",
                                               "zfp", "sperr", "f32+zstd")})


def metrics(x, y, eb, var):
    """Errors over the points ERA5 has values for (sea-only fields: sea points). A codec
    that changes which points are missing fails the case (ValueError): it is reported as
    not comparable, not scored."""
    xd, yd = x.astype(np.float64), y.astype(np.float64)
    m = np.isfinite(xd)
    if not np.array_equal(m, np.isfinite(yd)):
        raise ValueError(f"missing-value mask not preserved ({int((m != np.isfinite(yd)).sum())} points differ)")
    e = (yd - xd)[m]
    a = np.abs(e)
    g = m & np.roll(m, -1, 2)                       # east-west pairs with both points present
    gx = (np.roll(xd, -1, 2) - xd)[g]
    gy = (np.roll(yd, -1, 2) - yd)[g]
    ge = np.abs(gy - gx)
    xm, ym = xd[m], yd[m]
    r = dict(max_over_eb=float(a.max() / eb) if eb else float(a.max()), rmse=float(np.sqrt((e ** 2).mean())),
             bias=float(e.mean()), grad_rmse=float(np.sqrt((ge ** 2).mean())) if ge.size else 0.0,
             grad_max=float(ge.max()) if ge.size else 0.0,
             neg_share=float((ym < 0).mean()) if var in NONNEG else 0.0,
             over1_share=float((ym > 1).mean()) if var in UNIT_INTERVAL else 0.0,
             dry_wet_share=float((ym[xm <= 0] > 0).mean()) if var in NONNEG and (xm <= 0).any() else 0.0)
    return r


def job(date, var, codecs_):
    x = load(date, var)
    rows = []
    for cn in codecs_:
        tiers = TIER_IDX if cn in LOSSY else [None]
        for ti in tiers:
            eb = TIERS[var][ti] if ti is not None else 0.0
            r = dict(date=date, var=var, tier="" if ti is None else ti, eb=eb, codec=cn, error="")
            try:
                t = time.perf_counter()
                n, y, t_dec = CODECS[cn](x, eb, var)
                r["t_enc"] = round(time.perf_counter() - t - t_dec, 3)
                r["t_dec"] = round(t_dec, 3)
                r.update(bytes=n, bpv=8 * n / x.size, **metrics(x, np.asarray(y).reshape(x.shape), eb, var))
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {e}"[:200]
                traceback.print_exc()
            rows.append(r)
    return rows


SEASONS = ((12, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
ERAS = ((1979, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026))


def stratified_sample(share=0.01, seed=2026, last="2026-08-31"):
    """A fixed random sample of variable-days for the dataset card: every variable x era
    (ERAS) x season (DJF, MAM, JJA, SON) gets round(share x its days) days, at least one,
    drawn without replacement with numpy's PCG64(seed). Final ERA5 only (to `last`).
    Returns [(date, var)] sorted by date, then variable."""
    import datetime as dt
    rng = np.random.Generator(np.random.PCG64(seed))
    days = np.arange(np.datetime64("1979-01-01"), np.datetime64(last) + np.timedelta64(1, "D"))
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    mo = days.astype("datetime64[M]").astype(int) % 12 + 1
    out = []
    for v in sorted(TIERS):
        for y0, y1 in ERAS:
            for s in SEASONS:
                pool = days[(yr >= y0) & (yr <= y1) & np.isin(mo, s)]
                k = max(1, round(share * len(pool)))
                out += [(str(d), v) for d in rng.choice(pool, k, replace=False)]
    return sorted(out)


_WARM = False


def pair_job(date, var, codecs_, out):
    """One variable-day of the sample: fetch, run, write out/<date>_<var>.csv, then drop
    the raw day (a variable-day is 100 MB; the sample is ~3,100 of them). The first job
    in a process runs Névé once untimed, so its decode time excludes numba compilation."""
    global _WARM
    try:
        if not _WARM and "ours" in codecs_:
            c_ours(load(date, var), TIERS[var][0], var)
            _WARM = True
        rows = job(date, var, codecs_)
        f = out / f"{date}_{var}.csv"
        with open(f.with_suffix(".tmp"), "w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
        os.replace(f.with_suffix(".tmp"), f)
        return sum(1 for r in rows if r["error"])
    finally:
        (data_dir() / date / f"{var}.npy").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--codecs", default=",".join(LOSSY + LOSSLESS))
    ap.add_argument("--vars", default=",".join(VARS)); ap.add_argument("--dates", default=",".join(DATES))
    ap.add_argument("--sample", type=float, help="run the card's stratified sample instead "
                    "(share of variable-days, e.g. 0.01); resumes, skipping finished CSVs")
    ap.add_argument("--shard", default="0/1", help="i/k: this machine runs every k-th pair from i")
    ap.add_argument("--list", action="store_true", help="with --sample: print the pairs and stop")
    ap.add_argument("--sparse", default="", help="with --sample: CODEC:N,... runs CODEC only on every N-th "
                    "pair of the whole sample (index %% N == 0), e.g. ebcc:5 (EBCC takes ~80%% of the time)")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs = a.codecs.split(",")
    if a.sample:
        pairs = stratified_sample(a.sample)
        i, k = map(int, a.shard.split("/"))
        if a.list:
            print(len(pairs), "pairs"); [print(d, v) for d, v in pairs]; return
        sparse = {c: int(n) for c, n in (x.split(":") for x in a.sparse.split(",") if x)}
        vs = set(a.vars.split(","))                  # --vars narrows the sample (indexes kept)
        todo = [(n, p) for n, p in enumerate(pairs)
                if n % k == i and p[1] in vs and not (out / f"{p[0]}_{p[1]}.csv").exists()]
        print(f"{len(pairs)} pairs in the sample, shard {a.shard}: {len(todo)} to do; sparse {sparse or 'none'}", flush=True)
        import multiprocessing as mp
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(pair_job, d, v, [c for c in cs if n % sparse.get(c, 1) == 0], out): (d, v)
                    for n, (d, v) in todo}
            for f in as_completed(futs):
                d, v = futs[f]
                try:
                    print(d, v, "done", f.result(), "errors", flush=True)
                except Exception as e:
                    print(d, v, "FAILED", type(e).__name__, str(e)[:200], flush=True)
        return
    for d in a.dates.split(","):                        # fetch first, serially (network)
        for v in a.vars.split(","):
            load(d, v)
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(job, d, v, cs): (d, v) for d in a.dates.split(",") for v in a.vars.split(",")}
        for f in as_completed(futs):
            d, v = futs[f]
            rows = f.result()
            with open(out / f"{d}_{v}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
            print(d, v, "done", sum(1 for r in rows if r["error"]), "errors", flush=True)


if __name__ == "__main__":
    main()
