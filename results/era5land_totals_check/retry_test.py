"""Scratch test of a possible fix (nothing in src/ is changed: the function is replaced at run time).
When a chunk's total cannot be restored by c (c at its floor or cap, or no cell to put it on), encode that
chunk again with half the bound, up to N times. Each blob carries its own bound, so the pack stays valid."""
import sys, pathlib, tempfile, numpy as np
import neve
from neve import wetdry, era5land
orig = wetdry.compress_progressive_v2
CFG = {"max_halvings": 0, "tol": 1e-4, "retried": 0, "chunks": 0}
def patched(x, eb, **kw):
    kw2 = dict(kw); kw2["return_decoded"] = True
    xs = wetdry._source(x); valid = ~np.isnan(xs); tot = float(xs[valid].astype(np.float64).sum())
    best = None; CFG["chunks"] += 1
    for k in range(CFG["max_halvings"] + 1):
        r = orig(x, eb / 2 ** k, **kw2)
        res = abs(float(r[3][valid].astype(np.float64).sum()) - tot)
        if best is None or res < best[0]: best = (res, r)
        if not kw.get("mass_correct", True) or res <= CFG["tol"] * tot: break
        if k == 0: CFG["retried"] += 1
    r = best[1]
    return r if kw.get("return_decoded") else r[:2]
wetdry.compress_progressive_v2 = patched
src, var, prof, tmp = sys.argv[1:5]
arr = np.load(src); x64 = arr.astype(np.float64); valid = ~np.isnan(arr); tot = x64[valid].sum()
eb = era5land.VARIABLES[var]["eb"][prof]
print(f"{var} {prof} eb={eb:g} from {pathlib.Path(src).name}")
for n in (0, 1, 2, 4):
    CFG.update(max_halvings=n, retried=0, chunks=0)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        p = pathlib.Path(d) / "t.nvpk"
        era5land.pack_era5land(p, arr, var, profile=prof, chunks=(24, 96, 96), order="spatial-major", progressive=4, deaccumulate=False, threads=8)
        with neve.open_pack(p, backend="rust") as pk:
            dec = pk.read(threads=8); nver = pk.verify()
        e = np.where(valid, dec.astype(np.float64) - x64, 0)
        ct = [abs(e[:, y:y + 96, a:a + 96].sum()) / max(x64[:, y:y + 96, a:a + 96][valid[:, y:y + 96, a:a + 96]].sum(), 1e-30)
              for y in range(0, 1801, 96) for a in range(0, 3600, 96) if valid[:, y:y + 96, a:a + 96].any() and x64[:, y:y + 96, a:a + 96][valid[:, y:y + 96, a:a + 96]].sum() > 1e-4 * tot]
        print(f"   max halvings {n}: mass err {100 * e.sum() / tot:+.5f}% | max |err| {np.abs(e).max() / eb:.4f} eb | chunks re-encoded {CFG['retried']}/{CFG['chunks']} | pack {p.stat().st_size / 1e6:.3f} MB | worst chunk-total error among chunks >=0.01% of total: {100 * max(ct):.3f}% | verify ok ({nver})", flush=True)
