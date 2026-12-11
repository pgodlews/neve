"""What does the strict float32 guarantee cost? hier2 via safe, strict vs not."""
import sys, numpy as np
sys.path.insert(0, "src")
from neve import safe
from neve.tiers import TIERS, label
from neve.paths import WEEK as D
for v in sys.argv[1].split(","):
    x = np.asarray(np.load(f"{D}/{v}.npy", mmap_mode="r")[:24], np.float32)
    for ti in (0, 2, 4):
        eb = TIERS[v][ti]
        a = safe.compress(x, eb, strict=True); b = safe.compress(x, eb, strict=False)
        yb = safe.decompress(b); m = ~np.isnan(x)
        over = np.abs(yb[m].astype(np.float64) - x[m]) / eb
        print(f"{v:5s} {label(v, eb):>12s}: strict {8*len(a)/x.size:.4f}, loose {8*len(b)/x.size:.4f} bits/value "
              f"(saves {(1-len(b)/len(a))*100:.2f}%); loose worst error {over.max():.5f} x bound, "
              f"points over the bound {(over > 1).mean()*100:.3f}%", flush=True)
