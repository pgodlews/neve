"""ERA5 0.25 deg rain wrapper (EWD1, wetdry.compress per production tile): mass error by tier,
on a real ERA5 day, and on the same day rounded to a 1e-5 m lattice (what EODC does to ERA5-Land)."""
import sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from neve import wetdry, rust_encode, safe, pack
from neve.tiers import TIERS
x = np.load(sys.argv[1]).astype(np.float32)
def run(x, eb):
    dec = np.empty_like(x); stats = []
    def one(tl):
        (y0, y1), (x0, x1) = tl
        t = np.ascontiguousarray(x[:, y0:y1, x0:x1])
        b, y = rust_encode.wetdry_compress(t, eb, "hier2", dry_below=1e-8, return_decoded=True)
        dec[:, y0:y1, x0:x1] = y
        c = wetdry._correction(b); yi = safe.decompress(b[12:]); wet = ~np.isnan(yi); s = wet & (yi == 0)
        t64 = t.astype(np.float64)
        deficit = t64[wet].sum() - np.where(wet, yi, 0)[wet].astype(np.float64).sum()
        stats.append((int(wet.sum()), int(s.sum()), deficit, c, float(t[s].min()) if s.any() else np.nan, y.astype(np.float64).sum() - t64.sum()))
    with ThreadPoolExecutor(8) as p: list(p.map(one, pack.TILES))
    st = np.array(stats); tot = x.astype(np.float64).sum()
    hasS = st[:, 1] > 0
    return (100 * (dec.astype(np.float64).sum() - tot) / tot, int(hasS.sum()), int(((st[:, 0] > 0) & ~hasS).sum()), int((st[:, 2] < 0).sum()),
            int((hasS & (np.abs(st[:, 3] - st[:, 4]) < 1e-12)).sum()), int((hasS & (st[:, 3] >= 0.999 * eb)).sum()),
            100 * st[st[:, 5] > 0, 5].sum() / tot, 100 * st[st[:, 5] < 0, 5].sum() / tot)
w = x[x > 1e-8].astype(np.float64)
print("source", x.shape, "tiles", len(pack.TILES), "wet frac", w.size / x.size, "wet quantiles 1,10,50,90:", np.percentile(w, [1, 10, 50, 90]), "share of wet <= 1e-5:", float((w <= 1e-5).mean()))
xr = (np.rint(x.astype(np.float64) / 1e-5) * 1e-5).astype(np.float32)
print("tier eb | mass_err% tiles_with_S wet_tiles_without_S deficit<0 c@floor c@cap surplus% deficit%")
for label, arr in (("real ERA5 day", x), ("same, rounded to 1e-5 m", xr)):
    for ti, eb in enumerate(TIERS["tp"]):
        r = run(arr, eb)
        print(f"{label:<24} tier {ti} eb={eb:g}: {r[0]:+.5f}% | {r[1]} {r[2]} {r[3]} {r[4]} {r[5]} | {r[6]:+.5f} {r[7]:+.5f}", flush=True)
