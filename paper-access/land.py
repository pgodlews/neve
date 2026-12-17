"""Measurements of the published Névé ERA5-Land dataset for the paper.

    python land.py sizes    # size of every published pack -> land_sizes.csv
    python land.py reads    # timed reads over this connection -> land_reads.csv

Both read the public repository pgodlews/neve-era5-land on Hugging Face. `reads` repeats
each query three times, every repeat on a newly opened pack, and writes one row per
repeat; make.py takes the median.
"""
from __future__ import annotations

import csv
import pathlib
import re
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = "pgodlews/neve-era5-land"
MONTH = "2022-07"          # the month the dataset card times
EUROPE = (slice(340, 480), slice(50, 250))      # 56..42 N, 5..25 E at 0.1 degrees
WARSAW = (378, 210)                              # 52.2 N, 21.0 E
PACIFIC = (slice(1200, 1300), slice(2200, 2400))  # 30..40 S, 140..120 W: no land


def sizes():
    from huggingface_hub import HfApi

    rows = []
    for f in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True):
        path, size = f.path, getattr(f, "size", None)
        if not path.endswith(".nvpk") or size is None:
            continue
        parts = path.split("/")
        m = re.search(r"_(\d{4}-\d{2})\.nvpk$", path)
        rows.append((parts[0], parts[1] if m else parts[-1], m.group(1) if m else "", size))
    rows.sort()
    with open(HERE / "land_sizes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["profile", "var", "month", "bytes"])
        w.writerows(rows)
    print(len(rows), "packs,", sum(r[3] for r in rows) / 1e12, "TB")


class Meter:
    def __init__(self):
        self.bytes = self.requests = 0

    def __call__(self, kind, **info):
        if kind == "read":
            self.bytes += info.get("bytes", 0)
            self.requests += info.get("requests", 0)


def reads():
    from neve import pack as e5pack
    from neve.cloudpack import CloudPack

    out = HERE / "land_reads.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["var", "query", "repeat", "values", "requests", "bytes", "seconds",
                    "pack_bytes", "nan_share"])

        def timed(var, name, rep, fn, pack):
            m = Meter()
            e5pack._observers.append(m)
            t0 = time.perf_counter()
            try:
                a = fn()
            finally:
                dt = time.perf_counter() - t0
                e5pack._observers.remove(m)
            a = np.asarray(a)
            w.writerow([var, name, rep, a.size, m.requests, m.bytes, f"{dt:.3f}",
                        pack._size, f"{float(np.isnan(a).mean()):.4f}"])
            fh.flush()
            print(var, name, rep, a.shape, m.requests, m.bytes, f"{dt:.2f}s", flush=True)

        for var in ("t2m", "tp"):
            uri = f"hf://datasets/{REPO}/standard/{var}/{var}_{MONTH}.nvpk"
            for rep in range(3):
                # opening is timed on its own; each group below starts from a new pack
                m = Meter()
                e5pack._observers.append(m)
                t0 = time.perf_counter()
                p = CloudPack(uri)
                dt = time.perf_counter() - t0
                e5pack._observers.remove(m)
                w.writerow([var, "open", rep, 0, m.requests, m.bytes, f"{dt:.3f}", p._size, ""])
                T = p.shape[0]
                timed(var, "preview_day", rep, lambda: p.read_preview(slice(0, 24)), p)
                timed(var, "zoom_day_after_preview", rep, lambda: p[(slice(0, 24), *EUROPE)], p)
                p.close()

                p = CloudPack(uri)
                timed(var, "preview_month", rep, lambda: p.read_preview(slice(0, T)), p)
                timed(var, "zoom_month_after_preview", rep, lambda: p[(slice(0, T), *EUROPE)], p)
                p.close()

                p = CloudPack(uri)
                timed(var, "region_month_cold", rep, lambda: p[(slice(0, T), *EUROPE)], p)
                p.close()

                p = CloudPack(uri)
                timed(var, "point_month_cold", rep, lambda: p[(slice(0, T), *WARSAW)], p)
                p.close()

                p = CloudPack(uri)
                timed(var, "ocean_month", rep, lambda: p[(slice(0, T), *PACIFIC)], p)
                p.close()
    print("wrote", out)


if __name__ == "__main__":
    {"sizes": sizes, "reads": reads}[sys.argv[1]]()
