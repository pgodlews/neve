import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from decompose import run
D, v, eb = sys.argv[1], sys.argv[2], float(sys.argv[3])
a = np.load(f"{D}/cds_{v}_2023-05-01.npy")
dec, inner, cmap, info = run(a, eb)
x = a.astype(np.float64); y = dec.astype(np.float64); valid = ~np.isnan(a); wet = valid & (x > 1e-8)
tot = x[valid].sum(); err = np.where(valid, y - x, 0)
print("total", tot, "mass err %", 100 * err.sum() / tot)
# per chunk table, worst first
rows = []
for y0 in range(0, 1801, 96):
    for x0 in range(0, 3600, 96):
        sl = (slice(None), slice(y0, y0 + 96), slice(x0, x0 + 96))
        if not valid[sl].any(): continue
        w = wet[sl]; yi = np.where(w, inner[sl], 0); s = w & (yi == 0)
        e = err[sl]; xs = x[sl]
        nz = w & ~s
        rows.append((e.sum(), y0, x0, int(w.sum()), int(s.sum()), float(np.nanmax(cmap[sl])), xs[w].sum(), e[nz].sum(), e[s].sum(),
                     float(xs[s].min()) if s.any() else np.nan, float(np.median(xs[nz])) if nz.any() else np.nan,
                     float((e[nz] / eb).mean()) if nz.any() else np.nan, float(np.mean(np.abs(e[nz]) > 0.98 * eb)) if nz.any() else np.nan))
rows.sort(reverse=True)
print("worst chunks: err(m) %oftot  y0 x0  wet  S  c  chunk_sum  err_nonzero err_S  floor  median_x_nz  mean_err_nz/eb  share|err|>0.98eb")
for r in rows[:12]:
    print(f"{r[0]:9.4f} {100 * r[0] / tot:7.4f}% {r[1]:5d} {r[2]:5d} {r[3]:7d} {r[4]:7d} {r[5]:.3e} {r[6]:9.3f} {r[7]:+9.4f} {r[8]:+9.4f} {r[9]:.2e} {r[10]:.2e} {r[11]:+.3f} {r[12]:.3f}")
print("sum of top 12:", 100 * sum(r[0] for r in rows[:12]) / tot, "%")
# inside the worst chunk: error by source value
e0, y0, x0 = rows[0][:3]
sl = (slice(None), slice(y0, y0 + 96), slice(x0, x0 + 96))
xs, es, w = x[sl], err[sl], wet[sl]; yi = np.where(w, inner[sl], 0); nz = w & (yi != 0)
print("worst chunk lat rows", y0, "lon cols", x0, "(lat %.1f lon %.1f)" % (90 - 0.1 * y0, 0.1 * x0))
for lo, hi in ((1e-8, 0.1 * eb), (0.1 * eb, 0.5 * eb), (0.5 * eb, eb), (eb, 2 * eb), (2 * eb, 5 * eb), (5 * eb, 1e9)):
    m = nz & (xs > lo) & (xs <= hi)
    if m.any(): print(f"   nonzero cells x in ({lo:.1e},{hi:.1e}]: n {int(m.sum()):7d} mean err/eb {es[m].mean() / eb:+.3f} sum err {es[m].sum():+.4f}")
# time structure of one affected cell
m2 = (nz & (xs < 0.5 * eb)).sum(axis=0)
iy, ix = np.unravel_index(np.argmax(m2), m2.shape)
print("   example cell source (x1e6):", np.round(xs[:, iy, ix] * 1e6, 3).tolist())
print("   example cell decode (x1e6):", np.round(y[sl][:, iy, ix] * 1e6, 3).tolist())
np.save(f"{D}/ro_dig_rows.npy", np.array(rows))
