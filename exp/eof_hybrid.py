"""EOF 'vectors' + error-bounded residual, versus hier2 alone, on the whole week.
total = mean map + k pattern maps (coded with hier at a looser bound) + weights
(float32) + residual coded by hier2 at the target bound. Error bound still holds
because the residual is taken against the decoded patterns."""
import sys, time, numpy as np
sys.path.insert(0, "src")
from neve import hier, hier2
from neve.paths import WEEK as D
v = sys.argv[1]; eb = float(sys.argv[2]); ks = [int(k) for k in sys.argv[3].split(",")]
x = np.asarray(np.load(f"{D}/{v}.npy", mmap_mode="r"), np.float64)
T = x.shape[0]; shp = x.shape[1:]
A = x.reshape(T, -1)
n = x.size
for k in ks:
    t0 = time.time()
    if k == 0:
        b, _ = hier2.encode(x, eb); nb = len(b)
        print(f"{v} eb={eb} hier2 alone: {8*nb/n:.3f} bpv ({time.time()-t0:.0f}s)", flush=True); continue
    mu = A.mean(0); B = A - mu
    w, U = np.linalg.eigh(B @ B.T); U = U[:, ::-1][:, :k]          # T x k
    M = U.T @ B                                                      # k x N spatial patterns
    nb = 0
    bm, mu_r = hier.encode(mu.reshape((1,) + shp), eb / 4); nb += len(bm)
    Mr = np.empty_like(M)
    for i in range(k):
        e_i = eb / (4 * np.abs(U[:, i]).max() * np.sqrt(k))
        bi, mi = hier.encode(M[i].reshape((1,) + shp), e_i); nb += len(bi); Mr[i] = mi.ravel()
    nb += U.astype(np.float32).nbytes
    approx = mu_r.ravel() + U.astype(np.float32).astype(np.float64) @ Mr
    R = (A - approx).reshape(x.shape)
    br, rr = hier2.encode(R, eb); nres = len(br); nb += nres
    y = approx.reshape(x.shape) + rr
    err = np.abs(y - x).max()
    print(f"{v} eb={eb} EOF k={k}: {8*nb/n:.3f} bpv (patterns {8*(nb-nres)/n:.3f} + residual {8*nres/n:.3f}), max err/eb {err/eb:.3f} ({time.time()-t0:.0f}s)", flush=True)
