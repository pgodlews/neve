"""Retrieval benchmark: how long typical reads take, per codec and chunk layout.

A layout splits the week into chunks of Tc hours x (nty x ntx) spatial tiles.
Each chunk is compressed on its own and stored as one file. A query reads and
decodes every chunk it touches (one core, files on local NVMe), then cuts out
what it asked for. Reported: bytes read, seconds, and the total archive size of
that layout, since smaller chunks read faster but compress worse.

usage: python -m neve.retrieval DATA_DIR STORE_DIR OUT_CSV VAR TIER [codecs]
"""
import csv, itertools, pathlib, pickle, shutil, sys, time
import numpy as np

from . import codecs
from .tiers import TIERS

LAYOUTS = [  # (name, hours per chunk, tiles in latitude, tiles in longitude)
    ("day x globe", 24, 1, 1),
    ("day x 8x8 tiles", 24, 8, 8),
    ("day x 16x16 tiles", 24, 16, 16),
    ("6h x 16x16 tiles", 6, 16, 16),
]

LAT = np.linspace(90, -90, 721)
LON = np.arange(1440) * 0.25


def queries(T):
    leeds_y = int(np.argmin(np.abs(LAT - 53.8)))
    leeds_x = int(np.argmin(np.abs(LON - (360 - 1.55))))
    uk_y = np.where((LAT <= 61) & (LAT >= 49.5))[0]
    uk_x = np.where((LON >= 351.5) | (LON <= 2.0))[0]
    return [
        ("point, 1 week (Leeds)", np.arange(T), np.array([leeds_y]), np.array([leeds_x])),
        ("UK region, 1 day", np.arange(24, 48), uk_y, uk_x),
        ("globe, 1 hour", np.array([36]), np.arange(721), np.arange(1440)),
        ("globe, 1 day", np.arange(24, 48), np.arange(721), np.arange(1440)),
    ]


def split(n, k):
    edges = [int(e) for e in np.linspace(0, n, k + 1).round()]
    return list(zip(edges[:-1], edges[1:]))


def main():
    data, store, out_csv, var, tier = sys.argv[1:6]
    tier = int(tier)
    names = sys.argv[6].split(",") if len(sys.argv) > 6 else ["hier2", "sz3", "zfp", "quant+dt+pcodec", "ctx3"]
    eb = TIERS[var][tier]
    x = np.asarray(np.load(f"{data}/{var}.npy", mmap_mode="r"), np.float32)
    T = x.shape[0]
    rows = []
    for (lname, Tc, ny, nx), cn in itertools.product(LAYOUTS, names):
        c = codecs.BY_NAME[cn]; c.var = var
        d = pathlib.Path(store) / f"{var}_t{tier}_{cn}_{Tc}_{ny}x{nx}"
        shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        ts, ys, xs = split(T, T // Tc), split(721, ny), split(1440, nx)
        total = 0
        t0 = time.perf_counter()
        for (i, (a, b)), (j, (y0, y1)), (k, (x0, x1)) in itertools.product(enumerate(ts), enumerate(ys), enumerate(xs)):
            blobs = c.encode(np.ascontiguousarray(x[a:b, y0:y1, x0:x1]), eb)
            p = d / f"{i}_{j}_{k}.bin"
            p.write_bytes(pickle.dumps(blobs, protocol=5))
            total += p.stat().st_size
        t_enc = time.perf_counter() - t0
        for qname, qt, qy, qx in queries(T):
            t0 = time.perf_counter()
            nread = 0
            out = np.empty((len(qt), len(qy), len(qx)), np.float32)
            for i, (a, b) in enumerate(ts):
                tt = qt[(qt >= a) & (qt < b)]
                if not len(tt):
                    continue
                for j, (y0, y1) in enumerate(ys):
                    yy = qy[(qy >= y0) & (qy < y1)]
                    if not len(yy):
                        continue
                    for k, (x0, x1) in enumerate(xs):
                        xx = qx[(qx >= x0) & (qx < x1)]
                        if not len(xx):
                            continue
                        raw = (d / f"{i}_{j}_{k}.bin").read_bytes(); nread += len(raw)
                        y = c.decode(pickle.loads(raw), (b - a, y1 - y0, x1 - x0), eb)
                        sub = np.asarray(y)[np.ix_(tt - a, yy - y0, xx - x0)]
                        out[np.ix_(np.searchsorted(qt, tt), np.searchsorted(qy, yy), np.searchsorted(qx, xx))] = sub
            dt = time.perf_counter() - t0
            ref = x[np.ix_(qt, qy, qx)]
            ok = bool(np.nanmax(np.abs(out - ref)) <= eb * (1 + 1e-5) + 1e-4 * eb + np.spacing(np.float32(np.nanmax(np.abs(ref))))) \
                if np.isfinite(ref).any() else True
            rows.append(dict(var=var, tier=tier, eb=eb, codec=cn, layout=lname, query=qname,
                             seconds=round(dt, 4), mb_read=round(nread / 1e6, 3),
                             archive_bpv=round(8 * total / x.size, 4), encode_s=round(t_enc, 1), ok=ok))
            print(rows[-1], flush=True)
        shutil.rmtree(d, ignore_errors=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
