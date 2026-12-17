"""Compare published fine/standard/compact tp decodes of one global day with each other and with EODC."""
import sys, numpy as np
D, tag, eodc_path = sys.argv[1], sys.argv[2], sys.argv[3]
EB = {"fine": 1e-5, "standard": 1e-4, "compact": 5e-4}
P = {p: np.load(f"{D}/pub_tp_{p}_{tag}.npz") for p in EB}
dec = {p: P[p]["dec"] for p in EB}
valid = ~np.isnan(dec["fine"])
for p in EB: assert np.array_equal(~np.isnan(dec[p]), valid), p
wetm = {p: valid & (dec[p] > 0) for p in EB}
print("valid cells", int(valid.sum()), "| wet maps identical across profiles:", bool(np.array_equal(wetm["fine"], wetm["standard"]) and np.array_equal(wetm["fine"], wetm["compact"])),
      "| wet frac", wetm["fine"].sum() / valid.sum())
wet = wetm["fine"]
tot = {p: dec[p][valid].astype(np.float64).sum() for p in EB}
print("global land totals (m summed over cells*hours):", {p: round(v, 4) for p, v in tot.items()})
print("fine vs standard: %+.5f %%   fine vs compact: %+.5f %%   standard vs compact: %+.5f %%" % (
    100 * (tot["fine"] / tot["standard"] - 1), 100 * (tot["fine"] / tot["compact"] - 1), 100 * (tot["standard"] / tot["compact"] - 1)))
for p in EB:
    eb = EB[p]; inner = P[p]["inner"]; cm = P[p]["cmap"]
    S = wet & (np.nan_to_num(inner, nan=1.0) == 0)        # inner NaN = dry/missing, inner 0 on a wet cell = set to c
    # per chunk stats
    cs = []; 
    Y, X = valid.shape[1:]
    for y0 in range(0, Y, 96):
        for x0 in range(0, X, 96):
            sl = (slice(None), slice(y0, y0 + 96), slice(x0, x0 + 96))
            if not valid[sl].any(): continue
            w = wet[sl]; s = S[sl]; c = float(np.nanmax(cm[sl]))
            cs.append((int(w.sum()), int(s.sum()), c, float(dec[p][sl][valid[sl]].astype(np.float64).sum())))
    cs = np.array(cs); hasS = cs[:, 1] > 0; c = cs[:, 2]
    print(f"\n[{p}] eb={eb:g}: wet cells {int(wet.sum())}, set to c (S) {int(S.sum())} = {100 * S.sum() / wet.sum():.2f}% of wet; mass carried by c cells {100 * dec[p][S].astype(np.float64).sum() / tot[p]:.3f}% of total")
    print(f"   chunks with wet cells {int((cs[:, 0] > 0).sum())}, with S {int(hasS.sum())}; c/eb quantiles over chunks with S (5,25,50,75,95): {np.round(np.percentile(c[hasS] / eb, [5, 25, 50, 75, 95]), 4).tolist() if hasS.any() else None}")
    print(f"   chunks with S and c < 1e-7 m (c stuck at its floor, i.e. deficit <= ~0): {int((hasS & (c < 1e-7)).sum())}; c >= 0.999 eb (capped): {int((hasS & (c >= 0.999 * eb)).sum())}; wet chunks without S: {int(((cs[:, 0] > 0) & ~hasS).sum())}")
    v = dec[p][wet & ~S].astype(np.float64)
    print(f"   wet non-S decoded values: min {v.min():.3e}; share below eb {100 * (v < eb).mean():.2f}%")
# versus EODC (uint16 * 1e-5 m copy of the same reanalysis), rolled to lon 0..360
e = np.load(eodc_path, mmap_mode="r"); e = np.roll(np.asarray(e), -1800, axis=2)
both = valid & ~np.isnan(e)
print("\nEODC grid match: valid cells in both", int(both.sum()), "of", int(valid.sum()), "/", int((~np.isnan(e)).sum()))
ex = e.astype(np.float64)
for p in EB:
    d = dec[p].astype(np.float64)
    print(f"   published {p} vs EODC on common cells: total %+.4f %%, max |diff| {np.nanmax(np.abs(d[both] - ex[both])):.3e} (eb + 0.5e-5 = {EB[p] + 0.5e-5:.2e}), corr {np.corrcoef(d[both], ex[both])[0, 1]:.6f}" % (100 * (d[both].sum() / ex[both].sum() - 1)))
w = both & wet
print("   cells wet in the published packs (ARCO source > 1e-8 m): %d; of these EODC stores 0: %.1f%%, 1e-5: %.1f%%" % (w.sum(), 100 * (ex[w] == 0).mean(), 100 * (np.rint(ex[w] / 1e-5) == 1).mean()))
print("   cells dry in the published packs but > 0 in EODC:", int((both & ~wet & (ex > 0)).sum()))
# source distribution seen through the fine decode: cells set to c are source values in (1e-8, 1e-5]
Sf = wet & (np.nan_to_num(P["fine"]["inner"], nan=1.0) == 0)
print("   fine: share of wet cells with source <= 1e-5 m that decoded to 0 and got c: %.1f%%" % (100 * Sf.sum() / wet.sum()))
k = np.rint(ex / 1e-5)
for kk in (0, 1, 2, 3):
    m = w & (k == kk)
    f = dec["fine"][m].astype(np.float64)
    print(f"   EODC level {kk} ({100 * m.sum() / w.sum():.1f}% of wet): fine decode mean {f.mean():.3e}, median {np.median(f):.3e}; mean(fine - EODC) = {(f - ex[m]).mean() / 1e-5:+.3f} eb")
