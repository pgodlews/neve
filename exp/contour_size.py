"""How much 'contour' is there? Count grid edges crossed by isolines at each tier,
and how many crossings sit in the same place one hour later."""
import sys, numpy as np
sys.path.insert(0, "src")
from neve.tiers import TIERS
from neve.paths import WEEK as D
for v in sys.argv[1].split(","):
    x = np.asarray(np.load(f"{D}/{v}.npy", mmap_mode="r")[:24], np.float64)
    x = np.nan_to_num(x, nan=np.nanmean(x))
    for ti in (0, 1, 2):
        eb = TIERS[v][ti]
        q = np.rint(x / (2 * eb)).astype(np.int64)
        h = q[:, :, 1:] != q[:, :, :-1]          # crossings between east-west neighbours
        w = q[:, 1:, :] != q[:, :-1, :]          # between north-south neighbours
        jumps = (np.abs(np.diff(q, axis=2)) > 1).mean()
        n_edges = (h.sum() + w.sum()) / x.size
        same = ((h[1:] & h[:-1]).sum() + (w[1:] & w[:-1]).sum()) / max(h[1:].sum() + w[1:].sum(), 1)
        print(f"{v} {eb:g}: crossings per grid point {n_edges:.3f}; "
              f"multi-level jumps {jumps*100:.2f}%; crossings unchanged after 1 h {same*100:.0f}%", flush=True)
