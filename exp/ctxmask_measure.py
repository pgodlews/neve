"""Rain files with the context-coded wet/dry map vs the zstd map: real wetdry blobs,
four test days, tiers 0/2/4. Checks values are identical and times decoding.

  python exp/ctxmask_measure.py [--workers N]
"""
import argparse, pathlib, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from neve import pack, wetdry                     # noqa: E402
from neve.tiers import TIERS                      # noqa: E402
from rivals import DATES, load                    # noqa: E402


def one(job):
    date, ti, t = job
    (y0, y1), (x0, x1) = pack.TILES[t]
    x = np.ascontiguousarray(load(date, "tp")[:, y0:y1, x0:x1])
    eb = TIERS["tp"][ti]
    a, ya = wetdry.compress(x, eb, mask_coder="zstd", return_decoded=True)
    b, yb = wetdry.compress(x, eb, return_decoded=True)
    assert np.array_equal(ya, yb)
    t0 = time.perf_counter(); da = wetdry.decompress(a); ta = time.perf_counter() - t0
    t0 = time.perf_counter(); db = wetdry.decompress(b); tb = time.perf_counter() - t0
    assert np.array_equal(da, ya) and np.array_equal(db, yb)
    return date, ti, x.size, len(a), len(b), ta, tb


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    wetdry.decompress(wetdry.compress(np.zeros((2, 4, 4), np.float32) + np.eye(4, dtype=np.float32), 1e-4))
    jobs = [(d, ti, t) for d in DATES for ti in (0, 2, 4) for t in range(len(pack.TILES))]
    with Pool(a.workers) as p:
        rows = p.map(one, jobs, chunksize=8)
    print(f"{'date':11} tier  rain bpv (zstd map)  rain bpv (ctx map)  saving  decode s/day zstd -> ctx")
    for ti in (0, 2, 4):
        for d in DATES + ["all"]:
            r = [x for x in rows if x[1] == ti and (d == "all" or x[0] == d)]
            n = sum(x[2] for x in r)
            za, cb = sum(x[3] for x in r) * 8 / n, sum(x[4] for x in r) * 8 / n
            days = 1 if d != "all" else len(DATES)
            print(f"{d:11} {ti:4}  {za:19.4f}  {cb:18.4f}  {100 * (1 - cb / za):5.1f}%"
                  f"  {sum(x[5] for x in r) / days:6.2f} -> {sum(x[6] for x in r) / days:6.2f}")


if __name__ == "__main__":
    main()
