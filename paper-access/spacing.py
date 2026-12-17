"""Does coding frames together pay? ERA5 at five frame spacings.

For each field, start date and spacing (1, 3, 6, 12, 24 hours) this reads 21 global
float32 frames from ARCO-ERA5 and codes them with Névé's hier2 twice at the same absolute
bound: as one (21, 721, 1440) block (prediction along time, as shipped) and as 21 separate
planes. Both are decoded and checked against the bound. The bounds are the middle bounds
ClimateBenchPress uses for the same fields.

The number of frames is fixed, so the time span grows with the spacing (20 to 480 hours).

usage (the project's environment, with the encode and fast extras):
    .venv/bin/python paper-access/spacing.py            # writes paper-access/spacing.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neve import backend, build, rust_encode  # noqa: E402

FIELDS = [("u10", 0.062), ("v10", 0.061), ("msl", 6.0)]
STARTS = ["2020-07-21T00", "2021-01-15T00"]
SPACINGS = [1, 3, 6, 12, 24]
FRAMES = 21


def size(x, eb, separate):
    """Encoded bytes and worst |error| of x, coded as one block or plane by plane."""
    total, worst = 0, 0.0
    for a in (np.split(x, len(x)) if separate else [x]):
        blob = rust_encode.compress(np.ascontiguousarray(a), eb, method="hier2")
        y = backend.neve_rs().decode_blobs(blob, [(0, len(blob))], threads=1)[0]
        err = float(np.abs(y.astype(np.float64) - a).max())
        if y.shape != a.shape or not err <= eb:
            raise RuntimeError(f"bound missed: {err} > {eb}")
        total, worst = total + len(blob), max(worst, err)
    return total, worst


def main(out):
    src = build.Source()
    rows = []
    for var, eb in FIELDS:
        da = src.ds[build.ARCO[var]]
        chunks = da.encoding.get("chunks") or da.encoding.get("preferred_chunks")
        for start in STARTS:
            t0 = np.datetime64(start, "h")
            for h in SPACINGS:
                times = t0 + np.arange(FRAMES) * np.timedelta64(h, "h")
                x = np.ascontiguousarray(da.sel(time=times).values, np.float32)
                assert x.shape == (FRAMES, 721, 1440) and np.isfinite(x).all()
                joint, ej = size(x, eb, False)
                sep, es = size(x, eb, True)
                row = dict(var=var, start=start, spacing_h=h, frames=FRAMES, bound=eb, joint_bytes=joint,
                           separate_bytes=sep, separate_over_joint=round(sep / joint, 4),
                           max_err_joint=ej, max_err_separate=es, source_sha256=build.sha_array(x),
                           arco_chunks=str(chunks))
                print(row, flush=True)
                rows.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(__file__).with_suffix(".csv"))
