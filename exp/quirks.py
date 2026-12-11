"""Fingerprint each variable: the 'quirks' a codec can exploit. One day (24 h).
Prints a markdown table. usage: python exp/quirks.py"""
import sys, numpy as np
sys.path.insert(0, "src")
from neve.tiers import TIERS, label
from neve.paths import WEEK as D
print("| var | missing | exactly zero | at upper limit | hour-to-hour change (median abs) | "
      "neighbour difference (median abs) | change / neighbour | tail: 99.9th pct of change / median |")
print("|---|---|---|---|---|---|---|---|")
for v in TIERS:
    x = np.asarray(np.load(f"{D}/{v}.npy", mmap_mode="r")[:24], np.float64)
    m = ~np.isnan(x)
    dt = np.abs(np.diff(x, axis=0)); dt = dt[np.isfinite(dt)]
    dx = np.abs(np.diff(x, axis=2)); dx = dx[np.isfinite(dx)]
    zero = (x[m] == 0).mean(); top = (x[m] >= 1).mean() if v == "tcc" else np.nan
    mdt, mdx = np.median(dt), np.median(dx)
    tail = np.percentile(dt, 99.9) / max(mdt, 1e-12)
    eb = TIERS[v][2]
    f = lambda a: f"{a / eb:.2g} × tier-2 bound"
    print(f"| {v} | {1 - m.mean():.0%} | {zero:.0%} | {'' if np.isnan(top) else f'{top:.0%}'} | {f(mdt)} | {f(mdx)} | "
          f"{mdt / max(mdx, 1e-12):.2f} | {tail:.0f}× |", flush=True)
