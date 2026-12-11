"""Run codecs x tiers over day-long chunks and verify every decoded value.

usage: python -m neve.bench DATA_DIR OUT_DIR [--vars a,b] [--days 0,1] [--codecs x,y]
       [--tiers 0,2,4] [--crop T,Y,X] [--workers N]
One CSV per (variable, day) goes to OUT_DIR, so a rerun skips finished jobs.
"""
import argparse, csv, os, pathlib, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

from .tiers import TIERS, NONNEG, UNIT_INTERVAL

FIELDS = ["var", "day", "tier", "eb", "codec", "bytes", "bpv", "ratio_f32", "max_err",
          "max_err_over_eb", "rmse", "ok", "ok_strict", "ok_relaxed", "nan_ok", "neg_viol", "range_viol",
          "t_enc", "t_dec", "n", "error"]


def verify(x, y, eb, var, lossless):
    """Checks on the array the codec actually delivered (no reshaping, no imputing).
    ok = the publication gate: same shape, missing mask and infinities exact, every
    finite value within the bound in float64 (lossless: identical). ok_relaxed
    allows one float32 step on top, as earlier runs did; it is reported, not gated."""
    if y.shape != x.shape:
        return dict(max_err=np.nan, rmse=np.nan, ok=False, ok_strict=False, ok_relaxed=False,
                    nan_ok=False, neg_viol=-1, range_viol=-1)
    xd, yd = x.astype(np.float64), y.astype(np.float64)
    nan_ok = bool(np.array_equal(np.isnan(xd), np.isnan(yd)))
    inf = np.isinf(xd)
    inf_ok = bool(np.array_equal(xd[inf], yd[inf]))
    v = np.isfinite(xd)
    err = np.abs(xd[v] - yd[v])
    err = np.where(np.isnan(err), np.inf, err)
    lim = 0.0 if lossless else eb
    ok_strict = bool(np.all(err <= lim))
    tol = lim * (1 + 1e-6) + np.spacing(np.abs(xd[v]).astype(np.float32)).astype(np.float64)
    yv = yd[v]
    neg = int(np.sum(yv < 0)) if var in NONNEG else 0           # every delivered negative
    rng = int(np.sum(yv > 1)) if var in UNIT_INTERVAL else 0
    return dict(max_err=float(err.max()) if err.size else 0.0,
                rmse=float(np.sqrt(np.mean(err ** 2))) if err.size else 0.0,
                ok=ok_strict and nan_ok and inf_ok, ok_strict=ok_strict,
                ok_relaxed=bool(np.all(err <= tol)), nan_ok=nan_ok and inf_ok,
                neg_viol=neg, range_viol=rng)


def job(data_dir, out_dir, var, day, codec_names, tiers, crop):
    from . import codecs
    import hashlib, json
    from .build import code_commit
    out = pathlib.Path(out_dir) / f"{var}_d{day}.csv"
    src = pathlib.Path(data_dir) / f"{var}.npy"
    st = src.stat()
    key = json.dumps(dict(src=str(src.resolve()), size=st.st_size, mtime=int(st.st_mtime), day=day,
                          codecs=list(codec_names), tiers=list(tiers), crop=crop, code=code_commit()))
    keyf = out.with_suffix(".key")
    if out.exists() and keyf.exists() and keyf.read_text() == key:
        return str(out), "cached"
    arr = np.load(pathlib.Path(data_dir) / f"{var}.npy", mmap_mode="r")
    x = np.array(arr[day * 24:(day + 1) * 24], np.float32)
    if crop:
        x = x[:crop[0], :crop[1], :crop[2]].copy()
    rows = []
    for ti in tiers:
        eb = TIERS[var][ti]
        for cn in codec_names:
            c = codecs.BY_NAME[cn]
            c.var = var
            if (c.lossless or getattr(c, "reference", False)) and ti != tiers[0]:
                continue
            r = dict(var=var, day=day, tier=ti, eb=eb, codec=cn, n=x.size, error="")
            try:
                t = time.perf_counter(); blobs = c.encode(x, eb); r["t_enc"] = time.perf_counter() - t
                nb = sum(len(b) for b in blobs)
                t = time.perf_counter(); y = c.decode(blobs, x.shape, eb); r["t_dec"] = time.perf_counter() - t
                y = np.array(y, np.float32)
                if getattr(c, "mask_last", False) and y.shape == x.shape:
                    y[codecs.mask_decode(blobs[-1], x.shape).astype(bool)] = np.nan
                r.update(bytes=nb, bpv=8 * nb / x.size, ratio_f32=4 * x.size / nb)
                r.update(verify(x, y, eb, var, c.lossless))
                r["max_err_over_eb"] = r["max_err"] / eb
            except Exception as e:  # keep going; record the failure
                r["error"] = f"{type(e).__name__}: {e}"[:300]
                traceback.print_exc()
            rows.append(r)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    tmp.rename(out)
    keyf.write_text(key)
    return str(out), f"{len(rows)} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--vars"); ap.add_argument("--days", default="0,1,2,3,4,5,6")
    ap.add_argument("--codecs"); ap.add_argument("--tiers", default="0,1,2,3,4")
    ap.add_argument("--crop"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from . import codecs
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    vars_ = a.vars.split(",") if a.vars else list(TIERS)
    days = [int(d) for d in a.days.split(",")]
    cn = a.codecs.split(",") if a.codecs else [c.name for c in codecs.ALL]
    tiers = [int(t) for t in a.tiers.split(",")]
    crop = [int(c) for c in a.crop.split(",")] if a.crop else None
    jobs = [(a.data, a.out, v, d, cn, tiers, crop) for v in vars_ for d in days]
    if a.workers <= 1:
        for j in jobs:
            print(*job(*j), flush=True)
        return
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, *j) for j in jobs]
        for f in as_completed(futs):
            print(*f.result(), flush=True)


if __name__ == "__main__":
    main()
