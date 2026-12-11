"""Rain's wet/dry map: how much would context coding save over packbits + XOR + zstd?

The map costs about 0.25 bits per value. Here each cell is predicted from cells the
decoder already has: west, north, north-west, north-east in the same hour, and the
same cell plus its four neighbours an hour earlier (10 bits of context, 1024
adaptive binary models with KT counts). We report the exact adaptive code length
(sum of -log2 p); a real binary arithmetic coder lands within a fraction of a percent
of it (plus a few bytes per tile), so this is a sound estimate of what building one
would give. Tiles are coded independently, as in the dataset.

  python exp/mask_ctx.py [--var tp] [--workers N]
"""
import argparse, pathlib, sys
from multiprocessing import Pool

import numba
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from neve import pack, safe                       # noqa: E402
from rivals import DATES, load                    # noqa: E402


@numba.njit(cache=True)
def ctx_bits(m):
    T, H, W = m.shape
    c0 = np.full(1024, 0.5)
    c1 = np.full(1024, 0.5)
    bits = 0.0
    for t in range(T):
        for i in range(H):
            for j in range(W):
                w = m[t, i, j - 1] if j > 0 else 0
                n = m[t, i - 1, j] if i > 0 else 0
                nw = m[t, i - 1, j - 1] if i > 0 and j > 0 else 0
                ne = m[t, i - 1, j + 1] if i > 0 and j + 1 < W else 0
                p = m[t - 1, i, j] if t > 0 else 0
                pw = m[t - 1, i, j - 1] if t > 0 and j > 0 else 0
                pe = m[t - 1, i, j + 1] if t > 0 and j + 1 < W else 0
                pn = m[t - 1, i - 1, j] if t > 0 and i > 0 else 0
                ps = m[t - 1, i + 1, j] if t > 0 and i + 1 < H else 0
                first = 1 if t == 0 else 0
                k = (w | n << 1 | nw << 2 | ne << 3 | p << 4 | pw << 5 | pe << 6 | pn << 7
                     | ps << 8 | first << 9)
                b = m[t, i, j]
                tot = c0[k] + c1[k]
                pr = (c1[k] if b else c0[k]) / tot
                bits -= np.log2(pr)
                if b:
                    c1[k] += 1
                else:
                    c0[k] += 1
    return bits


def one(job):
    var, date, t = job
    (y0, y1), (x0, x1) = pack.TILES[t]
    x = load(date, var)[:, y0:y1, x0:x1]
    dry = np.ascontiguousarray(x <= 0)
    now = len(safe._mask_enc(dry)) if dry.any() and not dry.all() else 1
    ctx = 0 if dry.all() or not dry.any() else ctx_bits(dry.astype(np.uint8)) / 8 + 4
    return date, x.size, now, ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", default="tp"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ctx_bits(np.zeros((2, 3, 3), np.uint8))       # compile once
    jobs = [(a.var, d, t) for d in DATES for t in range(len(pack.TILES))]
    with Pool(a.workers) as p:
        rows = p.map(one, jobs, chunksize=8)
    print(f"{'date':11}  map now bpv  context bpv  saving")
    for d in DATES + ["all"]:
        r = [x for x in rows if d == "all" or x[0] == d]
        n = sum(x[1] for x in r)
        a_, b_ = sum(x[2] for x in r) * 8 / n, sum(x[3] for x in r) * 8 / n
        print(f"{d:11}  {a_:11.4f}  {b_:11.4f}  {100 * (1 - b_ / a_):5.1f}%")


if __name__ == "__main__":
    main()
