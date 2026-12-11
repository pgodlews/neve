"""Decode speed: Python reference decoder vs neve-decode, on the same month packs.

    python bench.py --bin PATH [--days N] [--procs P] [--threads T] FILE.e5c ...

For each file: Python single process (tiles one after another, numba warm), Python
with P processes over tiles (numba holds the GIL, so threads would not help), and
Rust with 1 and T threads. Every run decodes every tile of the first N days with all
checks on (index digest, CRC, decoded-value digest) and discards the values.
Reports decoded float32 MB/s and seconds per variable-month (31 days, extrapolated
from N days).
"""
import argparse, os, re, subprocess, time
from concurrent.futures import ProcessPoolExecutor

from neve import pack


def _py_tiles(args):
    path, tiles, days = args
    pk = pack.Pack(path)
    n = 0
    for t in tiles:
        for a in pk.tile_days(t, days):
            n += a.size
    return n


def py_decode(path, days, procs):
    nt = len(pack.TILES)
    if procs == 1:
        t0 = time.perf_counter()
        n = _py_tiles((path, range(nt), days))
        return time.perf_counter() - t0, n
    chunks = [(path, list(range(i, nt, procs * 4)), days) for i in range(procs * 4)]
    with ProcessPoolExecutor(procs) as ex:
        list(ex.map(_py_tiles, [(path, [0], [0])] * procs))       # start + numba cache load
        t0 = time.perf_counter()
        n = sum(ex.map(_py_tiles, chunks))
        return time.perf_counter() - t0, n


def rs_decode(binp, path, days, threads, repeat=3):
    r = subprocess.run([binp, "bench", path, "--days", f"0:{days}", "--threads", str(threads),
                        "--repeat", str(repeat)], capture_output=True, text=True, check=True)
    m = re.search(r": (\d+) values, .*?, ([\d.]+) s,", r.stdout)
    return float(m.group(2)), int(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    _py_tiles((a.files[0], [0], [0]))                                  # numba warm-up
    rows = []
    for f in a.files:
        pk = pack.Pack(f)
        nd = min(a.days, len(pk.dates))
        days = list(range(nd))
        name = f"{pk.header['var']} tier{pk.header['tier']}"
        for label, fn in [("python 1 proc", lambda: py_decode(f, days, 1)),
                          (f"python {a.procs} procs", lambda: py_decode(f, days, a.procs)),
                          ("rust 1 thread", lambda: rs_decode(a.bin, f, nd, 1)),
                          (f"rust {a.threads} threads", lambda: rs_decode(a.bin, f, nd, a.threads))]:
            s, n = fn()
            rows.append((name, nd, label, s, n * 4 / 1e6 / s, s / nd * 31))
            print(f"{name:12s} {nd:2d} days  {label:18s} {s:8.2f} s  {n * 4 / 1e6 / s:8.0f} MB/s  "
                  f"{s / nd * 31:8.1f} s per month", flush=True)
    print()
    print("| file | decoder | MB/s float32 | s per variable-month |")
    print("|---|---|---|---|")
    for name, nd, label, s, mbs, sm in rows:
        print(f"| {name} | {label} | {mbs:.0f} | {sm:.1f} |")


if __name__ == "__main__":
    main()
