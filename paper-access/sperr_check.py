"""Névé against a current SPERR build on hourly ERA5, one whole day per variable.

Why this exists: the ERA5 sample (exp/rivals.py) ran SPERR through the HDF5 filter in
hdf5plugin. On the ClimateBenchPress IFS fields that build gives files 1.5 to 3.3 times
larger than the SPERR build the benchmark ships (numcodecs-wasm-sperr) at the same bound, so
the sample's SPERR sizes understate SPERR. This script repeats the comparison with the
benchmark's build.

Two steps, in two environments:

    # 1. this project's environment: fetch the day from ARCO-ERA5, code it with Névé as
    #    published (256 tiles, all checks), save the arrays for step 2
    .venv/bin/python paper-access/sperr_check.py prepare WORKDIR

    # 2. the ClimateBenchPress compressor environment: SPERR in point-wise error mode on
    #    the same (24, 721, 1440) float32 arrays
    cd <ClimateBenchPress compressor checkout>
    .venv/bin/python <this file> sperr WORKDIR

    # 0. (how the problem was found) the sample's SPERR, SZ3 and ZFP setups on the benchmark's
    #    IFS fields, against the ratios the benchmark measured for its own builds. Needs
    #    WORKDIR/ifs_10u.npy and ifs_msl.npy: the (21, 721, 1440) float64 arrays of the
    #    benchmark's ifs-uncompressed dataset. Writes paper-access/sperr_builds.csv.
    .venv/bin/python paper-access/sperr_check.py builds WORKDIR

Rows are appended to paper-access/sperr_check.csv as they finish; finished rows are skipped
on a rerun. Fields with missing values (sst, swh) are left out: SPERR does not code them.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "sperr_check.csv"
DATE = "2020-07-21"
TIERS_USED = (0, 2, 4)
FIELDS = ["date", "var", "tier", "bound", "neve_bytes", "sperr_bytes", "sperr_max_error_over_bound"]


def rows():
    if not OUT.exists():
        return []
    with OUT.open() as f:
        return list(csv.DictReader(f))


def prepare(work):
    sys.path.insert(0, str(HERE.parent / "exp"))
    sys.path.insert(0, str(HERE.parent / "src"))
    import rivals
    from neve import build
    from neve.tiers import TIERS
    src = None
    out = work / "neve_sizes.csv"
    done = {}
    if out.exists():
        with out.open() as f:
            done = {(r["var"], int(r["tier"])): r for r in csv.DictReader(f)}
    with out.open("a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if not done:
            w.writerow(["date", "var", "tier", "bound", "neve_bytes"])
        for var in sorted(TIERS):
            p = work / f"{var}.npy"
            if not p.exists():
                src = src or build.Source()
                np.save(p, src.day(var, DATE))
            x = np.load(p)
            if not np.isfinite(x).all():
                continue
            for t in TIERS_USED:
                if (var, t) in done:
                    continue
                eb = TIERS[var][t]
                n, y, _ = rivals.CODECS["ours"](x, eb, var)
                assert np.abs(y.astype(np.float64) - x).max() <= eb
                w.writerow([DATE, var, t, eb, n]); f.flush()
                print(var, t, eb, n, flush=True)


def sperr(work):
    import numcodecs_wasm_sperr
    done = {(r["var"], int(r["tier"])) for r in rows()}
    with (work / "neve_sizes.csv").open() as f:
        todo = [r for r in csv.DictReader(f) if (r["var"], int(r["tier"])) not in done]
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(FIELDS)
        for r in todo:
            x = np.load(work / f"{r['var']}.npy")
            eb = float(r["bound"])
            c = numcodecs_wasm_sperr.Sperr(mode="pwe", pwe=eb)
            b = c.encode(x)
            n = b.nbytes if hasattr(b, "nbytes") else len(bytes(b))
            y = np.asarray(c.decode(b)).reshape(x.shape).astype(np.float32)
            over = float(np.abs(y.astype(np.float64) - x).max() / eb)
            w.writerow([r["date"], r["var"], r["tier"], r["bound"], r["neve_bytes"], n, f"{over:.6f}"]); f.flush()
            print(r["var"], r["tier"], n, over, flush=True)


def builds(work):
    sys.path.insert(0, str(HERE.parent / "exp"))
    sys.path.insert(0, str(HERE.parent / "src"))
    import rivals
    ref = {}
    with (HERE.parent / "results" / "climatebenchpress" / "ifs-uncompressed_all_results.csv").open() as f:
        for r in csv.DictReader(f):
            if r["Error Bound Name"] == "mid":
                ref[(r["Compressor"], r["Variable"])] = float(r["Compression Ratio [raw B / enc B]"])
    with (HERE / "sperr_builds.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["field", "bound", "codec", "sample_setup_bytes", "sample_setup_ratio", "benchmark_ratio",
                    "sample_over_benchmark_size"])
        for var, eb in (("10u", 0.062), ("msl", 6.0)):
            x64 = np.load(work / f"ifs_{var}.npy")
            x = x64.astype(np.float32)
            for c in ("sperr", "sz3", "zfp"):
                n, y, _ = rivals.CODECS[c](x, eb, "u10" if var == "10u" else "msl")
                ratio = x64.nbytes / n
                w.writerow([var, eb, c, n, f"{ratio:.3f}", f"{ref[(c, var)]:.3f}", f"{ref[(c, var)] / ratio:.3f}"])
                print(var, c, n, ratio, ref[(c, var)], flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "sperr": sperr, "builds": builds}[sys.argv[1]](Path(sys.argv[2]))
