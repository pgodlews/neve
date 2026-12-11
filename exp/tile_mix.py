"""Codec choice per tile: does the best codec depend on the surface (sea, coast,
flat land, mountains, polar)? And how much does picking per tile save over one
codec for the whole globe? One global day, 16 x 16 tiles (45 x 90 points each)."""
import sys, json, pathlib, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from neve.paths import WEEK as D
CODECS = ["hier2", "hier", "ctx3", "ctx", "sz3", "quant+dt+pcodec"]


def static():
    f = pathlib.Path(D) / "static.npz"
    if not f.exists():
        import xarray as xr
        ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
                          chunks=None, storage_options=dict(token="anon")).sel(time="2025-01-20T00")
        np.savez(f, lsm=ds["land_sea_mask"].values, z=ds["geopotential_at_surface"].values / 9.80665)
    s = np.load(f)
    return s["lsm"], s["z"]


def split(n, k):
    e = [int(v) for v in np.linspace(0, n, k + 1).round()]
    return list(zip(e[:-1], e[1:]))


def job(args):
    var, tier = args
    from neve import codecs
    from neve.tiers import TIERS
    eb = TIERS[var][tier]
    x = np.asarray(np.load(f"{D}/{var}.npy", mmap_mode="r")[:24], np.float32)
    rows = []
    for (j, (y0, y1)), (k, (x0, x1)) in itertools.product(enumerate(split(721, 16)), enumerate(split(1440, 16))):
        t = np.ascontiguousarray(x[:, y0:y1, x0:x1])
        for cn in CODECS:
            c = codecs.BY_NAME[cn]; c.var = var
            nb = sum(len(b) for b in c.encode(t, eb))
            rows.append(dict(var=var, tier=tier, j=j, k=k, codec=cn, bytes=nb))
    return rows


if __name__ == "__main__":
    lsm, z = static()
    cls = {}
    for (j, (y0, y1)), (k, (x0, x1)) in itertools.product(enumerate(split(721, 16)), enumerate(split(1440, 16))):
        land = lsm[y0:y1, x0:x1].mean(); rough = z[y0:y1, x0:x1].std()
        lat = 90 - 0.25 * (y0 + y1) / 2
        c = ("polar" if abs(lat) > 66 else "sea" if land < 0.1 else "coast" if land < 0.9
             else "mountains" if rough > 300 else "flat land")
        cls[(j, k)] = c
    jobs = [(v, t) for v in sys.argv[1].split(",") for t in (0, 2, 4)]
    with ProcessPoolExecutor(12) as ex:
        d = pd.DataFrame([r for rows in ex.map(job, jobs) for r in rows])
    d["surface"] = [cls[(j, k)] for j, k in zip(d.j, d.k)]
    d.to_csv("results/tile_mix.csv", index=False)
    for (var, tier), g in d.groupby(["var", "tier"]):
        tot = g.groupby("codec").bytes.sum()
        best_single = tot.idxmin()
        per_tile = g.loc[g.groupby(["j", "k"]).bytes.idxmin()]
        mixed = per_tile.bytes.sum() + len(per_tile)        # + 1 byte per tile naming its codec
        wins = per_tile.groupby("surface").codec.agg(lambda s: s.value_counts().to_dict())
        print(f"{var} tier {tier}: best single {best_single} {tot.min()/1e3:.0f} kB; per-tile mix {mixed/1e3:.0f} kB "
              f"({(1 - mixed / tot.min())*100:.1f}% smaller)", flush=True)
        for s, w in wins.items():
            print(f"    {s:10s} {w}")
