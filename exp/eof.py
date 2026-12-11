"""Your 'vectors' idea, measured: how well do k spatial patterns (EOFs / SVD of
the week) reproduce each hour, versus predicting each hour from the previous one?"""
import sys
sys.path.insert(0, "src")
import sys, numpy as np
from neve.paths import WEEK as D
for v in sys.argv[1].split(","):
    x = np.load(f"{D}/{v}.npy", mmap_mode="r")
    T = x.shape[0]
    A = np.nan_to_num(np.asarray(x, np.float32).reshape(T, -1))
    mu = A.mean(0)
    A -= mu
    G = (A.astype(np.float64) @ A.T.astype(np.float64))   # T x T
    w, U = np.linalg.eigh(G); w = w[::-1]; U = U[:, ::-1]
    tot = w.sum()
    out = [f"{v}: rms about week mean {np.sqrt(tot / A.size):.3f}"]
    for k in (1, 5, 10, 20, 40):
        out.append(f"k={k}: rms {np.sqrt(max(tot - w[:k].sum(), 0) / A.size):.3f} (stores {k} maps + {T}x{k} weights)")
    d = A[1:] - A[:-1]
    out.append(f"previous hour: rms {np.sqrt((d.astype(np.float64)**2).mean()):.3f} (stores nothing extra)")
    print("\n   ".join(out), flush=True)
