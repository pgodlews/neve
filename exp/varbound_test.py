"""Value-dependent precision, verified point by point on one global day."""
import sys, numpy as np, pyzstd
sys.path.insert(0, "src")
from neve import hier2, varbound
from neve.paths import WEEK as D
day = int(sys.argv[1]) if len(sys.argv) > 1 else 0
load = lambda v: np.asarray(np.load(f"{D}/{v}.npy", mmap_mode="r")[day*24:(day+1)*24], np.float64)
bpv = lambda nb, n: 8 * nb / n

def banded(v, eb, rules, lo=-np.inf, label=""):
    x = load(v); n = x.size
    u_c = len(hier2.encode(x, eb, lo)[0])
    u_f = len(hier2.encode(x, min(r[2] for r in rules), lo)[0])
    b, _, nref = varbound.encode(x, eb, lo, rules=rules)
    y = varbound.decode(b, x.shape, np.zeros(x.shape, np.uint8), eb, lo, rules=rules)
    err = np.abs(y - x)
    inb = np.zeros(x.shape, bool); worst_in = 0.0
    for a, c, e in rules:
        m = (x >= a) & (x <= c); inb |= m
        if m.any():
            worst_in = max(worst_in, (err[m] / e).max())
    worst_out = (err[~inb] / eb).max()
    print(f"{label}\n  in range: {inb.mean()*100:.1f}% of points; refined afterwards: {nref/n*100:.2f}%\n"
          f"  uniform coarse {bpv(u_c,n):.3f} | uniform fine {bpv(u_f,n):.3f} | banded {bpv(len(b),n):.3f} bits/value\n"
          f"  worst error / bound: inside {worst_in:.3f}, outside {worst_out:.3f}", flush=True)

banded("t2m", 1.0, [(269.15, 277.15, 0.1)], label="t2m: 0.1 K between -4 and +4 C, 1 K elsewhere")
banded("i10fg", 1.0, [(20.0, np.inf, 0.1)], lo=0.0, label="gust: 0.1 m/s above 20 m/s, 1 m/s elsewhere")

# wind speed from components: coarse u, v; refine both where speed could exceed 20
u, v = load("u10"), load("v10"); n = u.size
E, thr, ef = 1.0, 20.0, 0.1 / np.sqrt(2)
bu, ru = hier2.encode(u, E); bv, rv = hier2.encode(v, E)
flag = np.hypot(ru, rv) + np.sqrt(2) * E > thr          # decoder can compute this
qu = np.rint((u - ru)[flag] / (2 * ef)).astype(np.int8)
qv = np.rint((v - rv)[flag] / (2 * ef)).astype(np.int8)
refine = pyzstd.compress(np.stack([qu, qv]).tobytes(), 19)
yu, yv = ru.copy(), rv.copy(); yu[flag] += qu * 2 * ef; yv[flag] += qv * 2 * ef
s, sh = np.hypot(u, v), np.hypot(yu, yv)
fast = s > thr
tot = len(bu) + len(bv) + len(refine)
uf = len(hier2.encode(u, ef)[0]) + len(hier2.encode(v, ef)[0])
print(f"10 m wind: speed within 0.1 m/s where speed > 20 m/s, components within 1 m/s elsewhere\n"
      f"  speed > 20: {fast.mean()*100:.2f}% of points; refined: {flag.mean()*100:.2f}%\n"
      f"  uniform 1 m/s {bpv(len(bu)+len(bv),2*n):.3f} | uniform 0.07 m/s {bpv(uf,2*n):.3f} | banded {bpv(tot,2*n):.3f} bits/value\n"
      f"  worst speed error where > 20: {np.abs(sh-s)[fast].max():.4f} m/s; worst component error elsewhere: {max(np.abs(yu-u).max(), np.abs(yv-v).max()):.3f}")
