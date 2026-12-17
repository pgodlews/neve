"""Decompose the tp mass error of the ERA5-Land EWD2 path by cell class.
Runs the same per-chunk call write_pack makes (wetdry.compress_progressive_v2 with the Rust
progressive encoder, chunks (24,96,96), stride 4, dry_below 1e-8, mass_correct) and keeps the
inner decode so cells set to c can be told apart from wet cells decoded non-zero."""
import sys, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
from neve import wetdry, rust_encode, era5land

def run(arr, eb, dry_below=1e-8, mass_correct=True, chunks=(24, 96, 96), stride=4, threads=8, q=1e-5):
    T, Y, X = arr.shape
    dec = np.full(arr.shape, np.nan, np.float32)
    inner = np.full(arr.shape, np.nan, np.float32)
    cmap = np.zeros(arr.shape, np.float32)
    coords = [(t, y, x) for t in range(0, T, chunks[0]) for y in range(0, Y, chunks[1]) for x in range(0, X, chunks[2])]
    info = []
    def one(c):
        t, y, x = c
        sl = (slice(t, t + chunks[0]), slice(y, y + chunks[1]), slice(x, x + chunks[2]))
        sub = np.ascontiguousarray(arr[sl])
        if np.isnan(sub).all():
            return
        cap = {}
        def enc(xm, eb_, **kw):
            r = rust_encode.compress_progressive(xm, eb_, **kw)
            cap["yf"] = r[3]
            return r
        bb, db, yc, yf = wetdry.compress_progressive_v2(sub, eb, coarse_stride=stride, dry_below=dry_below,
                                                         mass_correct=mass_correct, encode_prog_fn=enc, return_decoded=True)
        c_full = wetdry._parse_ewd2(db)[0]
        dec[sl] = yf; inner[sl] = cap["yf"]; cmap[sl] = c_full
        # per-chunk deficit bookkeeping
        valid = ~np.isnan(sub); wet = valid & (sub.astype(np.float64) > dry_below)
        yi = np.where(wet, cap["yf"], 0)
        s = wet & (yi == 0)
        deficit = float(sub[wet].astype(np.float64).sum() - yi[wet].astype(np.float64).sum())
        info.append((int(wet.sum()), int(s.sum()), deficit, c_full, float(sub[s].min()) if s.any() else np.nan,
                     float(np.nansum(yf.astype(np.float64)) - sub[valid].astype(np.float64).sum()),
                     float(sub[valid].astype(np.float64).sum())))
    with ThreadPoolExecutor(threads) as p:
        list(p.map(one, coords))
    return dec, inner, cmap, np.array(info)

def report(arr, dec, inner, info, eb, dry_below=1e-8, q=1e-5, label=""):
    x = arr.astype(np.float64); y = dec.astype(np.float64)
    valid = ~np.isnan(arr)
    wet = valid & (x > dry_below)
    dry = valid & ~wet
    yi = np.where(wet, inner, 0)
    S = wet & (yi == 0)
    NZ = wet & ~S
    tot = x[valid].sum()
    err = np.where(valid, y - x, 0.0)
    out = {"label": label, "eb": eb, "tot_src": tot, "mass_err_pct": 100 * err.sum() / tot,
           "n_valid": int(valid.sum()), "n_wet": int(wet.sum()), "n_S": int(S.sum()), "n_NZ": int(NZ.sum())}
    def cls(name, m):
        n = int(m.sum()); e = err[m]
        out[name] = {"n": n, "sum_err_pct_of_total": 100 * e.sum() / tot, "mean_err_over_eb": float(e.mean() / eb) if n else 0.0,
                     "frac_pos": float((e > 0).mean()) if n else 0.0, "frac_neg": float((e < 0).mean()) if n else 0.0}
    cls("dry", dry); cls("S_set_to_c", S); cls("wet_nonzero", NZ)
    cls("wet_nonzero_x<eb", NZ & (x < eb * 0.999)); cls("wet_nonzero_x>=eb", NZ & (x >= eb * 0.999))
    # tie analysis: source on a lattice of step q?
    k = np.rint(x / q)
    onlat = wet & (np.abs(x - k * q) < 1e-9)
    out["frac_wet_on_1e-5_lattice"] = float(onlat.sum() / max(1, wet.sum()))
    # cells whose source value is an odd multiple of eb (half-way between coder levels 0, 2eb, 4eb...)
    m = np.rint(x / eb)
    tie = NZ & (np.abs(x - m * eb) < 1e-9) & (m % 2 == 1)
    cls("NZ_tie_odd_multiple_of_eb", tie); cls("NZ_not_tie", NZ & ~tie)
    e_t = err[tie] / eb
    out["tie_err_hist(-1,-.5,0,.5,1)"] = np.histogram(e_t, bins=[-1.01, -0.99, -0.01, 0.01, 0.99, 1.01])[0].tolist() if tie.any() else []
    # what c did per chunk
    if len(info):
        n_wet, n_s, deficit, c, floor, cerr, csum = info.T
        has_s = n_s > 0
        out["chunks"] = {"n": len(info), "with_S": int(has_s.sum()),
                         "deficit<0": int((deficit < 0).sum()), "deficit<0_and_S": int(((deficit < 0) & has_s).sum()),
                         "c_at_floor": int((has_s & (np.abs(c - floor) <= 1e-12)).sum()),
                         "c_at_cap": int((has_s & (c >= eb * 0.999)).sum()),
                         "sum_pos_chunk_err_pct": 100 * cerr[cerr > 0].sum() / tot, "sum_neg_chunk_err_pct": 100 * cerr[cerr < 0].sum() / tot,
                         "err_in_chunks_without_S_pct": 100 * cerr[~has_s].sum() / tot,
                         "err_in_chunks_deficit<0_pct": 100 * cerr[deficit < 0].sum() / tot,
                         "err_in_chunks_c_at_cap_pct": 100 * cerr[has_s & (c >= eb * 0.999)].sum() / tot}
    return out

if __name__ == "__main__":
    src = sys.argv[1]
    arr = np.load(src, mmap_mode="r")
    if len(sys.argv) > 2:
        ys, xs = sys.argv[2], sys.argv[3]
        y0, y1 = map(int, ys.split(":")); x0, x1 = map(int, xs.split(":"))
        arr = arr[:, y0:y1, x0:x1]
    arr = np.ascontiguousarray(arr)
    x = arr.astype(np.float64); valid = ~np.isnan(arr); wet = valid & (x > 1e-8)
    k = np.rint(x[wet] / 1e-5)
    print("source: valid", int(valid.sum()), "wet frac of valid", wet.sum() / valid.sum(),
          "min wet", x[wet].min(), "on 1e-5 lattice", float((np.abs(x[wet] - k * 1e-5) < 1e-9).mean()))
    vals, cnt = np.unique(k[k <= 12], return_counts=True)
    print("wet cells by k = x/1e-5:", dict(zip(vals.astype(int).tolist(), (cnt / wet.sum()).round(4).tolist())))
    print("share of total mass in k<=1,<=10:", x[wet][k <= 1].sum() / x[wet].sum(), x[wet][k <= 10].sum() / x[wet].sum())
    for prof in ("compact", "standard", "fine"):
        eb = era5land.VARIABLES["tp"]["eb"][prof]
        dec, inner, cmap, info = run(arr, eb)
        r = report(arr, dec, inner, info, eb, label=prof)
        print(json.dumps(r, indent=1, default=float))
