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
        y = np.asarray(c.decode(blobs, x.shape, eb), np.float32)
        return sum(map(len, blobs)), y, time.perf_counter() - t
    return f


def c_ebcc(x, eb, var):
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
    xd, yd = x.astype(np.float64), y.astype(np.float64)
    e = yd - xd
    a = np.abs(e)
    gx = np.roll(xd, -1, 2) - xd
    gy = np.roll(yd, -1, 2) - yd
    ge = np.abs(gy - gx)
    r = dict(max_over_eb=float(a.max() / eb) if eb else float(a.max()), rmse=float(np.sqrt((e ** 2).mean())),
             bias=float(e.mean()), grad_rmse=float(np.sqrt((ge ** 2).mean())), grad_max=float(ge.max()),
             neg_share=float((yd < 0).mean()) if var in NONNEG else 0.0,
             over1_share=float((yd > 1).mean()) if var in UNIT_INTERVAL else 0.0,
             dry_wet_share=float((yd[xd <= 0] > 0).mean()) if var in NONNEG and (xd <= 0).any() else 0.0)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--codecs", default=",".join(LOSSY + LOSSLESS))
    ap.add_argument("--vars", default=",".join(VARS)); ap.add_argument("--dates", default=",".join(DATES))
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cs = a.codecs.split(",")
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
