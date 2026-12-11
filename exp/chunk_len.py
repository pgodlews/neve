"""What does cutting at midnight cost? hier2 on 2 x 24 h chunks versus one 48 h chunk."""
import sys, numpy as np
sys.path.insert(0, "src")
from neve import safe
from neve.tiers import TIERS, label
from neve.paths import WEEK as D
for v in sys.argv[1].split(","):
    x = np.asarray(np.load(f"{D}/{v}.npy", mmap_mode="r")[:48], np.float32)
    for ti in (0, 2):
        eb = TIERS[v][ti]
        two = sum(len(safe.compress(x[i:i + 24], eb)) for i in (0, 24))
        one = len(safe.compress(x, eb))
        print(f"{v} {label(v, eb)}: daily chunks cost {(two / one - 1) * 100:+.1f}% against a 48 h chunk", flush=True)
