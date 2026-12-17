"""Do the profiles of published Névé ERA5-Land agree on a day's total over land?

    python land_totals.py          # -> land_totals.csv (global) and land_totals_chunks.csv

For precipitation (tp) and runoff (ro), one day, every published profile: the sum over all
land points and hours of the full-resolution decode, in float64, and the same sum for each
96 x 96 storage chunk. The profiles are coded from the same source with different bounds,
so their totals should agree; where they do not, at least one of them is off. This needs
no copy of the source, and so cannot say which profile is the wrong one.
"""
from __future__ import annotations

import csv
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = "pgodlews/neve-era5-land"
CASES = [("tp", "2022-01", 0), ("tp", "2022-07", 0), ("ro", "2024-05", 0), ("ro", "2024-01", 0)]
PROFILES = {"tp": ("compact", "standard", "fine"), "ro": ("compact", "standard")}
C = 96


def chunk_sums(a):
    """Sum over time and over each C x C block (float64), NaN as 0."""
    s = np.nansum(a, axis=0, dtype=np.float64)
    ys, xs = np.arange(0, s.shape[0], C), np.arange(0, s.shape[1], C)
    return np.add.reduceat(np.add.reduceat(s, ys, axis=0), xs, axis=1)


def main():
    from neve.cloudpack import CloudPack

    glob, chunks = [], []
    for var, month, day in CASES:
        per = {}
        for prof in PROFILES[var]:
            with CloudPack(f"hf://datasets/{REPO}/{prof}/{var}/{var}_{month}.nvpk") as p:
                a = p[day * 24:(day + 1) * 24]
                eb = float(p.bound["eb"]) if "eb" in p.bound else float("nan")
            cs = chunk_sums(a)
            per[prof] = cs
            glob.append((var, f"{month}-{day + 1:02d}", prof, eb, repr(float(cs.sum())),
                         int(np.count_nonzero(a > 0)), int(np.count_nonzero(~np.isnan(a)))))
            print(glob[-1], flush=True)
            del a
        date = f"{month}-{day + 1:02d}"
        ref = "standard"
        for iy in range(per[ref].shape[0]):
            for ix in range(per[ref].shape[1]):
                vals = [per[q][iy, ix] for q in PROFILES[var]]
                if max(vals) > 0:
                    chunks.append((var, date, iy, ix, *[repr(float(v)) for v in vals]))
    with open(HERE / "land_totals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["var", "date", "profile", "bound_m", "total_m", "wet_values", "land_values"])
        w.writerows(glob)
    with open(HERE / "land_totals_chunks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["var", "date", "iy", "ix", "compact", "standard", "fine"])
        w.writerows(chunks)


if __name__ == "__main__":
    main()
