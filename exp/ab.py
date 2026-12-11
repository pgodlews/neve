"""Quick A/B of ctx variants on full global day chunks: bits per value, verified lossless on q."""
import sys
sys.path.insert(0, "src")
import sys, time, importlib, numpy as np
sys.path.insert(0, sys.argv[1])
from neve.tiers import TIERS
from neve.codecs import quantise
from neve.paths import WEEK as D
mods = sys.argv[2].split(",")
vars_ = sys.argv[3].split(",")
tiers = [int(t) for t in sys.argv[4].split(",")]
hours = int(sys.argv[5]) if len(sys.argv) > 5 else 24
for v in vars_:
    x = np.array(np.load(f"{D}/{v}.npy", mmap_mode="r")[:hours])
    m = np.isnan(x).astype(np.uint8)
    for ti in tiers:
        eb = TIERS[v][ti]
        q = quantise(np.where(m, 0, x), eb)
        out = [f"{v:6s} t{ti}"]
        for mn in mods:
            M = importlib.import_module("neve." + mn)
            t = time.time(); b = M.encode_ints(q, m); te = time.time() - t
            q2 = M.decode_ints(b, q.shape, m)
            assert np.array_equal(q2[m == 0], q[m == 0]), mn
            out.append(f"{mn}={8*len(b)/q.size:.3f} ({te:.1f}s)")
        print("  ".join(out), flush=True)
