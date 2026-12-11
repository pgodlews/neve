"""How uncertain is ERA5 itself? Compare its ensemble spread (CEDA enda/es_sfc) with
our precision tiers, across eras, and try precision tied to the spread.

usage: python exp/spread.py stats      -> table of spread per variable and era
       python exp/spread.py compress   -> bits/value with bound = K x spread
"""
import sys, glob, pathlib, numpy as np, h5py
sys.path.insert(0, "src")
from neve.tiers import TIERS, label

from neve.paths import DATA as ROOT
SP = ROOT / "spread"
SUF = {"t2m": "2t", "d2m": "2d", "skt": "skt", "sst": "sst", "u10": "10u", "v10": "10v",
       "msl": "msl", "tcc": "tcc", "tcwv": "tcwv"}
YEARS = [2025, 2000, 1980]
LAT = np.linspace(90, -90, 721)
W = np.cos(np.radians(LAT))[:, None] * np.ones((1, 1440))


def read(f):
    with h5py.File(f, "r") as h:
        name = [k for k in h if k not in ("longitude", "latitude", "time")][0]
        v = h[name]
        a = v[0].astype(np.float64)
        fill = v.attrs.get("_FillValue", [None])[0]
        bad = a == fill if fill is not None else np.zeros(a.shape, bool)
        a = a * v.attrs.get("scale_factor", [1.0])[0] + v.attrs.get("add_offset", [0.0])[0]
        a[bad] = np.nan
        return a


def spread(var, year, days=range(20, 27)):
    fs = sorted(f for d in days for f in glob.glob(str(SP / f"{year}-01-{d:02d}" / SUF[var] / "*.nc")))
    return np.stack([read(f) for f in fs]) if fs else None


def wq(a, q):
    """Area-weighted quantiles (cos latitude) over a (n, 721, 1440) array."""
    w = np.broadcast_to(W, a.shape).ravel(); v = a.ravel(); m = np.isfinite(v)
    v, w = v[m], w[m]; o = np.argsort(v); c = np.cumsum(w[o]); c /= c[-1]
    return [v[o][np.searchsorted(c, qq)] for qq in q]


def stats():
    print("| var | tiers (0 … 4) | " + " | ".join(f"{y}: median (10–90 %)" for y in YEARS) + " | 1980 / 2025 |")
    print("|---|---|" + "---|" * (len(YEARS) + 1))
    for var in SUF:
        cells, med = [], {}
        for y in YEARS:
            s = spread(var, y)
            if s is None:
                cells.append("–"); continue
            p10, p50, p90 = wq(s, [0.1, 0.5, 0.9]); med[y] = p50
            cells.append(f"{p50:.3g} ({p10:.2g}–{p90:.2g})")
        t = TIERS[var]
        r = f"{med[1980] / med[2025]:.2f}×" if 1980 in med and 2025 in med else "–"
        print(f"| {var} | {label(var, t[0])} … {label(var, t[4])} | " + " | ".join(cells) + f" | {r} |", flush=True)


def compress(K=0.5, vars_=("t2m", "u10", "msl", "tcc")):
    from neve import safe
    print(f"| var | year | uniform tier 2 | uniform tier 4 | bound = {K} × spread | median bound | "
          f"worst error / local bound |")
    print("|---|---|---|---|---|---|---|")
    for var in vars_:
        for y in YEARS:
            src = ROOT / ("week-2025-01-20" if y == 2025 else f"day-{y}-01-20") / f"{var}.npy"
            s = spread(var, y, days=[20])
            if s is None or not src.exists():
                continue
            x = np.asarray(np.load(src, mmap_mode="r")[:24], np.float32)
            t = TIERS[var]
            # bound map: K x the day's smallest spread at each point, rounded down onto a
            # 2^(1/4) ladder (so it stays below K x spread), between the finest and coarsest tier
            e = np.clip(K * np.nanmin(s, axis=0), t[4], t[0])
            e = np.where(np.isfinite(e), e, t[4])
            lad = t[4] * 2.0 ** (np.floor(np.log2(e / t[4]) * 4) / 4)
            lad = np.minimum(lad, t[0])
            b = safe.compress(x, float(lad.max()), ebmap=lad)
            yv = safe.decompress(b)
            m = ~np.isnan(x)
            worst = (np.abs(yv.astype(np.float64) - x) / lad[None])[m].max()
            u2 = 8 * len(safe.compress(x, t[2])) / x.size
            u4 = 8 * len(safe.compress(x, t[4])) / x.size
            print(f"| {var} | {y} | {u2:.3f} | {u4:.3f} | **{8 * len(b) / x.size:.3f}** | "
                  f"{label(var, float(np.median(lad)))} | {worst:.4f} |", flush=True)


if __name__ == "__main__":
    {"stats": stats, "compress": compress}[sys.argv[1]]()
