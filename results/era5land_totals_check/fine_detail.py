"""Fine (eb=1e-5) on EODC tp: error by source level k = x/1e-5, and check the loop equals pack_era5land."""
import sys, pathlib, tempfile, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from decompose import run
import neve
from neve import era5land
arr = np.load(sys.argv[1], mmap_mode="r")
arr = np.ascontiguousarray(arr[:, 288:768, 0:1440].copy() if len(sys.argv) < 3 else arr)  # default: sub-area for the pack check
eb = 1e-5
dec, inner, cmap, info = run(arr, eb)
x = arr.astype(np.float64); y = dec.astype(np.float64); valid = ~np.isnan(arr); wet = valid & (x > 1e-8)
tot = x[valid].sum(); err = np.where(valid, y - x, 0)
print("area", arr.shape, "mass_err_pct", 100 * err.sum() / tot, "max c over chunks", float(info[:, 3].max()), "chunks with S", int((info[:, 1] > 0).sum()), "of", len(info))
k = np.rint(x / 1e-5).astype(np.int64)
print("min decoded value on wet cells / eb:", y[wet].min() / eb)
print(f"{'k':>5} {'n':>9} {'share_wet':>9} {'mean_err/eb':>11} {'err_%tot':>9} | share of cells with err/eb in: -1 | (-1,0) | 0 | (0,1) | +1")
rows = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 10**9)]
for a, b in rows:
    for par in ((None,) if a == b else (1, 0)):
        m = wet & (k >= a) & (k <= b)
        lab = f"{a}" if a == b else f"{a}-{b if b < 1e8 else ''}"
        if par is not None:
            m &= (k % 2 == par); lab += " odd" if par else " even"
        e = err[m] / eb
        h = np.histogram(e, bins=[-1.5, -0.995, -0.005, 0.005, 0.995, 1.5])[0] / max(1, m.sum())
        print(f"{lab:>9} {int(m.sum()):>9} {m.sum() / wet.sum():9.4f} {e.mean():11.4f} {100 * err[m].sum() / tot:9.4f} | " + " ".join(f"{v:.3f}" for v in h))
# decoded value of k=1 cells in units of eb
e1 = y[wet & (k == 1)] / eb
print("k=1 cells decoded/eb histogram (0,.25,.5,.75,1,1.25,1.5,1.75,1.995,2.01):", (np.histogram(e1, bins=[0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 1.995, 2.01])[0] / e1.size).round(4).tolist())
# round trip through the real writer + reader
with tempfile.TemporaryDirectory(dir=sys.argv[1].rsplit("/", 1)[0]) as d:
    p = pathlib.Path(d) / "tp_fine.nvpk"
    era5land.pack_era5land(p, arr, "tp", profile="fine", chunks=(24, 96, 96), order="spatial-major", progressive=4, deaccumulate=False, threads=8)
    with neve.open_pack(p, backend="rust") as pk:
        full = pk.read(threads=8); prev = pk.read_preview(threads=8)
    print("pack decode == loop decode:", bool(np.array_equal(full, dec, equal_nan=True)), "| pack size MB", p.stat().st_size / 1e6)
    xc = arr[::4, ::4, ::4].astype(np.float64); vc = ~np.isnan(xc)
    print("preview (stride 4) mass_err_pct vs subsampled source:", 100 * (prev[vc].astype(np.float64).sum() - xc[vc].sum()) / xc[vc].sum())
