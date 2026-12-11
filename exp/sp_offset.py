"""Surface pressure: code sp minus a fixed per-cell offset field.

sp costs 1.2-3x msl because it carries the terrain: up to ~500 hPa lower over the
Himalaya, with sharp steps along every coastline and mountain range. A static offset
field f (published once with the dataset) removes that step; the remainder q = sp - f
is about as smooth as msl. Decoding is one float32 addition per value, so it stays
bit-identical everywhere (no exp() at decode time).

Offsets tried:
  orog: f = 101325 * (1 - exp(-phi / (R * 288 K))), phi = surface geopotential
  clim: f = mean of (sp - msl) per cell over TRAIN days (not the test days)

Bound: q is coded with eb' = eb - (ulp(sp) + ulp(q)), so the two float32 roundings
(q = fl(sp - f), sp' = fl(q' + f)) cannot push sp' outside eb. Every value is checked.

  python exp/sp_offset.py OUT.json [--workers N] [--tiers 0,2,3,4]
"""
import argparse, json, pathlib, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from neve import pack, safe                       # noqa: E402
from neve.paths import DATA                       # noqa: E402
from neve.tiers import TIERS                      # noqa: E402
from rivals import DATES, load                    # noqa: E402

TRAIN = ["1985-03-01", "1990-09-01", "1995-12-01", "2005-06-01",
         "2010-02-01", "2018-08-01", "2021-11-01", "2023-05-01"]
STATIC = pathlib.Path(DATA) / "static"


def offsets():
    STATIC.mkdir(parents=True, exist_ok=True)
    po, pc = STATIC / "sp_off_orog.npy", STATIC / "sp_off_clim.npy"
    if not po.exists():
        import xarray as xr
        from neve.build import STORE
        ds = xr.open_zarr(STORE, chunks=None, storage_options=dict(token="anon"))
        # the store's time axis starts in 1900 with empty (NaN) fields: read a real hour
        phi = np.asarray(ds["geopotential_at_surface"].sel(time="2000-01-01T00").values, np.float64)
        if not np.isfinite(phi).all():
            raise RuntimeError("surface geopotential has missing values")
        np.save(po, (101325.0 * (1 - np.exp(-phi / (287.05 * 288.0)))).astype(np.float32))
    if not pc.exists():
        acc = np.zeros((pack.NY, pack.NX))
        for d in TRAIN:
            acc += (load(d, "sp").astype(np.float64) - load(d, "msl")).mean(axis=0)
        np.save(pc, (acc / len(TRAIN)).astype(np.float32))
    return {"orog": np.load(po), "clim": np.load(pc)}


def ulp(v):
    v = np.float32(abs(v))
    return float(np.nextafter(v, np.float32(np.inf)) - v)


def one(job):
    date, ti, t = job
    (y0, y1), (x0, x1) = pack.TILES[t]
    x = np.ascontiguousarray(load(date, "sp")[:, y0:y1, x0:x1])
    m = np.ascontiguousarray(load(date, "msl")[:, y0:y1, x0:x1])
    eb = TIERS["sp"][ti]
    row = dict(date=date, tier=ti, tile=t, n=x.size)
    row["plain"] = len(safe.compress(x, eb, "hier2"))
    row["msl"] = len(safe.compress(m, TIERS["msl"][ti], "hier2"))
    x64 = x.astype(np.float64)
    for name, f in OFF.items():
        f = np.ascontiguousarray(f[y0:y1, x0:x1])
        q = (x - f[None]).astype(np.float32)
        e2 = eb - (ulp(np.abs(x).max()) + ulp(np.abs(q).max()))
        t0 = time.time()
        b, qd = safe.compress(q, e2, "hier2", return_decoded=True)
        row[f"t_{name}"] = time.time() - t0
        y = (qd + f[None]).astype(np.float32)
        worst = float(np.abs(y - x64).max() / eb)
        assert worst <= 1.0, f"{name}: bound broken {worst}"
        row[name] = len(b)
        row[f"worst_{name}"] = worst
    return row


def init(off):
    global OFF
    OFF = off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tiers", default="0,2,3,4"); ap.add_argument("--dates", default=",".join(DATES))
    a = ap.parse_args()
    dates, tiers = a.dates.split(","), [int(t) for t in a.tiers.split(",")]
    for d in dates:
        load(d, "sp"); load(d, "msl")
    off = offsets()
    jobs = [(d, ti, t) for d in dates for ti in tiers for t in range(len(pack.TILES))]
    with Pool(a.workers, initializer=init, initargs=(off,)) as p:
        rows = p.map(one, jobs, chunksize=4)
    pathlib.Path(a.out).write_text(json.dumps(rows))
    print(f"{'date':11} tier  msl bpv  sp plain  sp-orog  sp-clim  best-of  gain vs plain")
    for ti in tiers:
        for d in dates + ["all"]:
            r = [x for x in rows if x["tier"] == ti and (d == "all" or x["date"] == d)]
            n = sum(x["n"] for x in r)
            b = lambda k: sum(x[k] for x in r) * 8 / n
            best = sum(min(x["plain"], x["orog"], x["clim"]) + 1 for x in r) * 8 / n
            print(f"{d:11} {ti:4}  {b('msl'):7.4f}  {b('plain'):8.4f}  {b('orog'):7.4f}  {b('clim'):7.4f}"
                  f"  {best:7.4f}  {100 * (1 - best / b('plain')):5.1f}%")
    print("worst error / bound:", max(max(x["worst_orog"], x["worst_clim"]) for x in rows))


if __name__ == "__main__":
    main()
