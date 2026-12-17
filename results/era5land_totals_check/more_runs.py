import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from decompose import run, report
from neve import era5land
D = sys.argv[1]; which = sys.argv[2:]
def line(arr, eb, label, q=None):
    dec, inner, cmap, info = run(arr, eb)
    r = report(arr, dec, inner, info, eb)
    ch = r["chunks"]
    x = arr.astype(np.float64); wet = ~np.isnan(arr) & (x > 1e-8)
    at_eb = wet & (np.abs(x - eb) < 1e-9)       # source cells sitting exactly on the bound
    err_at = (dec.astype(np.float64) - x)[at_eb].sum() / r["tot_src"] * 100 if at_eb.any() else 0.0
    print(f"{label:<34} eb={eb:<8g} mass_err {r['mass_err_pct']:+9.5f}% | wet {r['n_wet']:>9} S {100 * r['n_S'] / max(1, r['n_wet']):5.1f}% of wet | "
          f"err on S {r['S_set_to_c']['sum_err_pct_of_total']:+8.4f}% on wet-nonzero {r['wet_nonzero']['sum_err_pct_of_total']:+8.4f}% (mean {r['wet_nonzero']['mean_err_over_eb']:+.3f} eb) | "
          f"cells with x==eb: {100 * at_eb.sum() / max(1, wet.sum()):5.2f}% of wet, err {err_at:+.4f}% | chunks {ch['n']} noS {ch['n'] - ch['with_S']} deficit<0 {ch['deficit<0']} c@floor {ch['c_at_floor']} c@cap {ch['c_at_cap']} "
          f"(err there: {ch['err_in_chunks_without_S_pct']:+.4f} / {ch['err_in_chunks_deficit<0_pct']:+.4f} / . / {ch['err_in_chunks_c_at_cap_pct']:+.4f} %)", flush=True)
    return r
EB = era5land.VARIABLES
if "july" in which:
    a = np.load(f"{D}/eodc_tp_2022-07-01.npy")
    for p in ("compact", "standard", "fine"): line(a, EB["tp"]["eb"][p], f"EODC tp 2022-07-01 {p}")
if "sweep" in which:
    a = np.load(f"{D}/eodc_tp_2022-01-01.npy")
    for eb in (5e-6, 9e-6, 9.99e-6, 1e-5, 1.001e-5, 1.2e-5, 1.5e-5, 2e-5, 2.5e-5, 3e-5, 1e-4, 1.05e-4):
        line(a, eb, "EODC tp 2022-01-01 sweep")
if "jitter" in which:
    a = np.load(f"{D}/eodc_tp_2022-01-01.npy")
    rng = np.random.default_rng(0)
    wet = ~np.isnan(a) & (a > 1e-8)
    j = a.astype(np.float64); j[wet] += rng.uniform(-0.5e-5, 0.5e-5, int(wet.sum())); j = j.astype(np.float32)
    for p in ("compact", "standard", "fine"): line(j, EB["tp"]["eb"][p], f"EODC tp +-0.5e-5 jitter {p}")
if "cds" in which:
    for v in ("ro", "sro", "smlt"):
        a = np.load(f"{D}/cds_{v}_2023-05-01.npy")
        for p in ("compact", "standard", "fine"): line(a, EB[v]["eb"][p], f"CDS {v} 2023-05-01 {p}")
        eb = EB[v]["eb"]["fine"]
        line(a, 1e-5, f"CDS {v} at tp-fine bound")
        k = np.rint(a.astype(np.float64) / eb); r = np.where(np.isnan(a), np.nan, k * eb).astype(np.float32)
        line(r, eb, f"CDS {v} ROUNDED to {eb:g} lattice, fine")
