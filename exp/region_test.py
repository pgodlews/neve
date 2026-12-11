"""Precision by place: fine inside a region, coarse (or nothing) outside. Verified per point."""
import sys, numpy as np
sys.path.insert(0, "src")
from neve import hier2, varbound, regions
from neve.paths import WEEK as D
x = np.asarray(np.load(f"{D}/t2m.npy", mmap_mode="r")[:24], np.float64)
n = x.size
bpv = lambda b: 8 * len(b) / n
coarse, fine = 1.0, 0.1
print(f"t2m, one global day: uniform {coarse} K = {bpv(hier2.encode(x, coarse)[0]):.3f}, uniform {fine} K = {bpv(hier2.encode(x, fine)[0]):.3f} bits/value\n")
shapes = {
    "Great Britain (hand-drawn polygon)": regions.polygon(regions.GREAT_BRITAIN),
    "circle, 300 km around Leeds": regions.ellipse(53.8, -1.55, 300),
    "ellipse 1500 x 600 km over the Alps, tilted 20 deg": regions.ellipse(46.5, 10.0, 750, 300, 20),
    "box: Europe 35-72N, 25W-45E": regions.box(35, 72, -25, 45),
}
for name, m in shapes.items():
    ebmap = np.where(m, fine, coarse)
    b, _, _ = varbound.encode(x, coarse, ebmap=ebmap)
    y = varbound.decode(b, x.shape, np.zeros(x.shape, np.uint8), coarse, ebmap=ebmap)
    err = np.abs(y - x)
    w_in = (err[:, m] / fine).max(); w_out = (err[:, ~m] / coarse).max()
    # region only: crop to its bounding rows/cols, everything outside the shape marked missing
    rows = np.where(m.any(1))[0]; cols = np.where(m.any(0))[0]
    if cols.max() - cols.min() > 720:   # crosses 0 deg: roll so the region is contiguous
        sh = 720; mr = np.roll(m, sh, 1); xr = np.roll(x, sh, 2)
        cols = np.where(mr.any(0))[0]
    else:
        mr, xr = m, x
    sub = xr[:, rows.min():rows.max()+1, cols.min():cols.max()+1].copy()
    sub[:, ~mr[rows.min():rows.max()+1, cols.min():cols.max()+1]] = np.nan
    bo, _ = hier2.encode(sub, fine)
    print(f"{name}: {m.mean()*100:.2f}% of the globe\n"
          f"  fine inside + coarse elsewhere: {bpv(b):.3f} bits/value (global), worst error/bound inside {w_in:.3f}, outside {w_out:.3f}\n"
          f"  region only at {fine} K: {len(bo)/1e3:.1f} kB per day (whole globe at {fine} K: {len(hier2.encode(x, fine)[0])/1e6:.2f} MB)", flush=True)
