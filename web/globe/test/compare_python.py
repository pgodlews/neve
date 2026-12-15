"""Compare what headless.mjs (or the page, see README) decoded with the Python reader.

    python web/globe/test/compare_python.py OUT_DIR [--pack PATH_OR_URL]

Reads meta.json, preview.f32 and region.f32 from OUT_DIR and reads the same things
again with the reference readers: `neve.cloudpack.CloudPack` (`read_preview` of the
day, then the box with `__getitem__`) for ERA5-Land, `neve.pack.Pack` (the tile-days
the box touches) for ERA5. The comparison is bit for bit (float32 patterns, so NaNs
count too). --pack points at a local copy of the file; the default is the file on
Hugging Face (`hf://datasets/<repo>/<path>`, which needs access to the repository).
"""
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
meta = json.loads((out / "meta.json").read_text())
src = sys.argv[sys.argv.index("--pack") + 1] if "--pack" in sys.argv else f"hf://datasets/{meta['repo']}/{meta['path']}"
bad = 0


def same(name, mine, ref):
    global bad
    ref = np.ascontiguousarray(ref, "<f4")
    ok = mine.shape == ref.shape and np.array_equal(mine.view("<u4"), ref.view("<u4"))
    nan = int(np.isnan(ref).sum())
    print(f"{'ok  ' if ok else 'DIFF'} {name}: shape {ref.shape}, {ref.size - nan} numbers and {nan} NaN, "
          f"{'bit-identical' if ok else 'NOT identical'}")
    if not ok and mine.shape == ref.shape:
        d = mine.view("<u4") != ref.view("<u4")
        print(f"     {int(d.sum())} values differ; largest |difference| {np.nanmax(np.abs(mine - ref))}")
    bad += not ok


r = meta["region"]
region = np.fromfile(out / "region.f32", "<f4").reshape(r["shape"])
if meta["source"] == "era5-land":
    from neve.cloudpack import CloudPack

    with CloudPack(src) as pack:
        p = meta["preview"]
        same(f"preview, hours {p['t0']}..{p['t1'] - 1} (base band only)",
             np.fromfile(out / "preview.f32", "<f4").reshape(p["shape"]), pack.read_preview(slice(p["t0"], p["t1"])))
        # columns may be negative (west of Greenwich): read the two parts and join them
        nx = pack.shape[2]
        parts = []
        x = r["x0"]
        while x < r["x1"]:
            a = x % nx
            n = min(r["x1"] - x, nx - a)
            parts.append(pack[r["t0"]:r["t1"], r["y0"]:r["y1"], a:a + n])
            x += n
        same(f"box at full resolution, hours {r['t0']}..{r['t1'] - 1}, rows {r['y0']}..{r['y1'] - 1}, columns {r['x0']}..{r['x1'] - 1}",
             region, np.concatenate(parts, axis=2))
else:
    from neve import pack as e5pack

    P = e5pack.Pack(src)
    ref = np.full(r["shape"], np.nan, "<f4")
    h0 = r["t0"] - 24 * meta["day"]
    for t in r["units"]:
        (ya, yb), (xa, xb) = e5pack.TILES[t]
        a = P.tile(meta["day"], t)  # (24, rows, cols)
        for y in range(max(ya, r["y0"]), min(yb, r["y1"])):
            for k in (-1, 0, 1):
                c0, c1 = max(r["x0"], xa + k * e5pack.NX), min(r["x1"], xb + k * e5pack.NX)
                if c0 < c1:
                    ref[:, y - r["y0"], c0 - r["x0"]:c1 - r["x0"]] = a[h0:h0 + r["shape"][0], y - ya, c0 - k * e5pack.NX - xa:c1 - k * e5pack.NX - xa]
    same(f"box, {len(r['units'])} tile-days, hours {h0}..{h0 + r['shape'][0] - 1}", region, ref)
sys.exit(1 if bad else 0)
