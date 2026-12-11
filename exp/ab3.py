"""A/B for float-domain codecs (ctx3 and friends) vs SZ3 on full global day chunks."""
import sys, time, importlib, numpy as np
sys.path.insert(0, "src")
from neve.tiers import TIERS, NONNEG, UNIT_INTERVAL
from neve import codecs
from neve.paths import WEEK as D
mods = sys.argv[1].split(",")
vars_ = sys.argv[2].split(",")
tiers = [int(t) for t in sys.argv[3].split(",")]
day = int(sys.argv[4]) if len(sys.argv) > 4 else 0
for v in vars_:
    x = np.array(np.load(f"{D}/{v}.npy", mmap_mode="r")[day*24:(day+1)*24])
    m = np.isnan(x)
    lo = 0.0 if v in NONNEG else -np.inf
    hi = 1.0 if v in UNIT_INTERVAL else np.inf
    for ti in tiers:
        eb = TIERS[v][ti]
        out = [f"{v:6s} t{ti}"]
        for mn in mods:
            t = time.time()
            if mn == "sz3":
                b = codecs.SZ3(3).encode(x, eb); nb = len(b[0]); y = codecs.SZ3(3).decode(b, x.shape, eb)
            else:
                M = importlib.import_module("neve." + mn)
                data, _ = M.encode(x, eb, lo, hi); nb = len(data)
                y = M.decode(data, x.shape, m.astype(np.uint8), eb, lo, hi)
            te = time.time() - t
            err = np.abs(y[~m].astype(np.float64) - x[~m])
            neg = int(((y[~m] < 0) & (x[~m] >= 0)).sum()) if v in NONNEG else 0
            out.append(f"{mn}={8*nb/x.size:.3f} e/eb={err.max()/eb:.3f} neg={neg} ({te:.1f}s)")
        print("  ".join(out), flush=True)
