"""Dry stays dry? Share of exactly-zero rain points that decode as non-zero, per tier,
and what a read-time clamp does for SZ3. One day of tp."""
import sys, numpy as np
sys.path.insert(0, "src")
from neve import codecs
from neve.paths import WEEK
from neve.tiers import TIERS, label
x = np.asarray(np.load(f"{WEEK}/tp.npy", mmap_mode="r")[:24], np.float32)
dry = x == 0
print("| tier | hier2: dry decoded wet | SZ3: dry decoded non-zero | SZ3 below zero | SZ3 + clamp: below zero, worst error / bound |")
print("|---|---|---|---|---|")
for ti, eb in enumerate(TIERS["tp"]):
    h = codecs.BY_NAME["hier2"]; h.var = "tp"
    yh = h.decode(h.encode(x, eb), x.shape, eb)
    s = codecs.BY_NAME["sz3"]; s.var = "tp"
    ys = s.decode(s.encode(x, eb), x.shape, eb)
    yc = np.maximum(ys, 0)
    print(f"| {label('tp', eb)} | {(yh[dry] != 0).mean():.3%} | {(ys[dry] != 0).mean():.1%} | {(ys < 0).mean():.1%} | "
          f"{(yc < 0).mean():.0%}, {np.abs(yc.astype(np.float64) - x).max() / eb:.4f} |", flush=True)
