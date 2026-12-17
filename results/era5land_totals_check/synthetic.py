"""Small synthetic reproduction: ERA5-Land-like rain (NaN sea, most cells dry, long drizzle tail,
a few heavy cells), (48,192,192) = 8 chunks of (24,96,96). Same EWD2 path as the dataset."""
import sys, pathlib, numpy as np
def gaussian_filter(a, sigma):
    """Gaussian smoothing by FFT (periodic), numpy only."""
    sig = (sigma,) * a.ndim if np.isscalar(sigma) else sigma
    f = np.fft.fftn(a)
    for ax, sg in enumerate(sig):
        k = np.fft.fftfreq(a.shape[ax]); sh = [1] * a.ndim; sh[ax] = -1
        f = f * np.exp(-2 * (np.pi * k * sg) ** 2).reshape(sh)
    return np.fft.ifftn(f).real
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from decompose import run, report
rng = np.random.default_rng(7)
T, Y, X = 48, 192, 192
g = gaussian_filter(rng.standard_normal((T, Y, X)), (3, 8, 8)); g /= g.std()
rain = np.where(g > 0.3, 2e-6 * np.expm1(2.2 * (g - 0.3)) ** 1.5, 0.0)      # ~38% wet, median ~1e-6, tail to ~1e-3
sea = gaussian_filter(rng.standard_normal((Y, X)), 20) > 0.2
cont = rain.astype(np.float32); cont[:, sea] = np.nan
quant = (np.rint(rain / 1e-5) * 1e-5).astype(np.float32); quant[:, sea] = np.nan     # uint16 * 1e-5, like EODC
plateau = cont.copy(); plateau[:, :96, :96] = np.where(np.isnan(cont[:, :96, :96]), np.nan, np.maximum(cont[:, :96, :96], np.float32(1.2e-5)))  # steady drainage in one chunk column
w = cont[np.isfinite(cont) & (cont > 1e-8)]
print("wet frac", w.size / np.isfinite(cont).sum(), "wet quantiles 10/50/90/99.9:", np.percentile(w, [10, 50, 90, 99.9]), "share <=1e-5:", (w <= 1e-5).mean())
print(f"{'field':<34}{'eb':>8} {'mass_err%':>10} {'S%wet':>6} {'err S %':>9} {'err wet-nonzero %':>18} {'mean nz err/eb':>15} {'chunks noS/def<0/floor/cap':>28}")
for name, a in (("continuous", cont), ("rounded to 1e-5 m lattice", quant), ("continuous + 1.2e-5 plateau", plateau)):
    for eb in (5e-4, 1e-4, 1e-5):
        dec, inner, cmap, info = run(a, eb, threads=4)
        r = report(a, dec, inner, info, eb); ch = r["chunks"]
        print(f"{name:<34}{eb:>8g} {r['mass_err_pct']:>+10.5f} {100 * r['n_S'] / r['n_wet']:>6.1f} {r['S_set_to_c']['sum_err_pct_of_total']:>+9.4f} {r['wet_nonzero']['sum_err_pct_of_total']:>+18.4f} {r['wet_nonzero']['mean_err_over_eb']:>+15.3f} {ch['n'] - ch['with_S']:>10}/{ch['deficit<0']}/{ch['c_at_floor']}/{ch['c_at_cap']}")
