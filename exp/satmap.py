"""Cloud cover: does a saturation map (exact clear sky / exact overcast) pay?

27-29 % of ERA5 total cloud cover is exactly 1 and about 6 % exactly 0. The plain
coder already keeps them within the bound, but spends bits on them inside mixed
tiles. Here cells at the limits go into the safe.py missing-value mask, a second
bitmap (over masked cells only) says which limit, and only the cells in between are
coded. Bonus guarantee: clear sky and overcast decode exactly.

  python exp/satmap.py OUT.json [--workers N] [--dates ...] [--tiers 0,2,4] [--var tcc]

Reports bytes per value for: plain (as in production), satmap, and best-of-both per
tile (one flag byte per tile). Checks the bound and exactness of 0 and 1.
"""
import argparse, json, pathlib, struct, sys, time
from multiprocessing import Pool

import numpy as np
import pyzstd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from neve import pack, safe                       # noqa: E402
from neve.tiers import TIERS                      # noqa: E402
from rivals import DATES, load                    # noqa: E402

MAGIC = b"ESM1"


def sat_compress(x, eb, lo=0.0, hi=1.0):
    z, o = x <= lo, x >= hi
    m = z | o
    blob, y = safe.compress(np.where(m, np.nan, x).astype(np.float32), eb, "hier2", lo, hi,
                            return_decoded=True)
    which = o[m]
    if not which.size or which.all() or not which.any():
        side = b"" if not which.any() else b"\x01"
    else:
        side = pyzstd.compress(np.packbits(which).tobytes(), 19)
    out = MAGIC + struct.pack("<I", len(side)) + side + blob
    y = y.copy(); y[z] = lo; y[o] = hi
    return out, y


def sat_decompress(b, shape, lo=0.0, hi=1.0):
    assert b[:4] == MAGIC
    n = struct.unpack("<I", b[4:8])[0]
    side, blob = b[8:8 + n], b[8 + n:]
    y = safe.decompress(blob)
    m = np.isnan(y)
    k = int(m.sum())
    if side == b"":
        which = np.zeros(k, bool)
    elif side == b"\x01":
        which = np.ones(k, bool)
    else:
        which = np.unpackbits(np.frombuffer(pyzstd.decompress(side), np.uint8))[:k].astype(bool)
    y[m] = np.where(which, np.float32(hi), np.float32(lo))
    return y


def one(job):
    var, date, ti, t = job
    x = load(date, var)
    (y0, y1), (x0, x1) = pack.TILES[t]
    x = np.ascontiguousarray(x[:, y0:y1, x0:x1])
    eb = TIERS[var][ti]
    t0 = time.time()
    bp, yp = safe.compress(x, eb, "hier2", 0.0, 1.0, return_decoded=True)
    tp = time.time() - t0
    t0 = time.time()
    bs, ys = sat_compress(x, eb)
    ts = time.time() - t0
    yd = sat_decompress(bs, x.shape)
    assert np.array_equal(yd, ys), "satmap decode differs from encoder's view"
    x64 = x.astype(np.float64)
    worst = max(np.abs(yp - x64).max(), np.abs(ys - x64).max()) / eb
    assert worst <= 1.0, f"bound broken {worst}"
    exact_plain = int(((x <= 0) & (yp != 0)).sum() + ((x >= 1) & (yp != 1)).sum())
    exact_sat = int(((x <= 0) & (ys != 0)).sum() + ((x >= 1) & (ys != 1)).sum())
    return dict(date=date, tier=ti, tile=t, n=x.size, plain=len(bp), sat=len(bs),
                zero=int((x <= 0).sum()), one=int((x >= 1).sum()), below0=int((x < 0).sum()),
                above1=int((x > 1).sum()), limit_cells_not_exact_plain=exact_plain,
                limit_cells_not_exact_sat=exact_sat, t_plain=tp, t_sat=ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dates", default=",".join(DATES)); ap.add_argument("--tiers", default="0,2,4")
    ap.add_argument("--var", default="tcc")
    a = ap.parse_args()
    dates, tiers = a.dates.split(","), [int(t) for t in a.tiers.split(",")]
    for d in dates:
        load(d, a.var)                            # fetch once, before the pool
    jobs = [(a.var, d, ti, t) for d in dates for ti in tiers for t in range(len(pack.TILES))]
    with Pool(a.workers) as p:
        rows = p.map(one, jobs, chunksize=4)
    pathlib.Path(a.out).write_text(json.dumps(rows))
    print(f"{'date':11} tier  plain bpv  satmap bpv  best-of bpv  gain   0/1 not exact (plain)")
    for ti in tiers:
        for d in dates + ["all"]:
            r = [x for x in rows if x["tier"] == ti and (d == "all" or x["date"] == d)]
            n = sum(x["n"] for x in r)
            pl = sum(x["plain"] for x in r) * 8 / n
            sa = sum(x["sat"] for x in r) * 8 / n
            be = sum(min(x["plain"], x["sat"]) + 1 for x in r) * 8 / n
            ne = sum(x["limit_cells_not_exact_plain"] for x in r) / max(1, sum(x["zero"] + x["one"] for x in r))
            print(f"{d:11} {ti:4}  {pl:9.4f}  {sa:10.4f}  {be:11.4f}  {100 * (1 - be / pl):4.1f}%  {100 * ne:5.1f}%")
    r = [x for x in rows if x["tier"] == tiers[0]]
    print("below 0:", sum(x["below0"] for x in r), " above 1:", sum(x["above1"] for x in r),
          " exact 0:", round(100 * sum(x["zero"] for x in r) / sum(x["n"] for x in r), 1), "%",
          " exact 1:", round(100 * sum(x["one"] for x in r) / sum(x["n"] for x in r), 1), "%")
    print("encode time plain / satmap:", round(sum(x["t_plain"] for x in rows), 1), "/",
          round(sum(x["t_sat"] for x in rows), 1), "s")


if __name__ == "__main__":
    main()
