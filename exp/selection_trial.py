"""Repeat capped writes and test transfer on separate fields from cached sources."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entropy_adaptive as adaptive


def transfer(cache):
    import grid_bench as grid
    import independent
    import spectral_bench
    from scipy.io import netcdf_file

    for year in (2003, 2005):
        with netcdf_file(independent.source(cache, f"wrf{year}.nc"), mmap=True) as f:
            for name in ("V", "W", "P", "QCLOUD", "QRAIN", "QVAPOR"):
                x = f.variables[name][-1].astype("f", order="C")
                yield f"wrf{year}", name, x
    for name, x, _ in spectral_bench.scenes(cache):
        yield "spectral", name, x
    yield "ncep250", "air", independent.air(cache)[250:266]
    for sample, name, x, _ in grid.physics(cache, start=64):
        if sample == "well_0.10":
            yield sample, name, x


def measure(directory, binary, chip):
    import os
    import subprocess

    for sample in ("dev", "transfer"):
        out = directory/chip/sample
        out.mkdir(exist_ok=True, parents=True)
        env = dict(os.environ, NEVE_ENTROPY_ROOT=str((directory/sample).resolve()),
                   NEVE_ENTROPY_OUT=str(out.resolve()))
        subprocess.run([str(binary.resolve()), "hier::entropy::write::adaptive::selection::capped_writes",
                        "--ignored", "--exact", "--test-threads=1"], env=env, check=True)
        if len((out/"selection.csv").read_text().splitlines()) != 181:
            raise ValueError("expected three measurements for each of 60 cases")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prepare-from", type=Path, metavar="CACHE")
    parser.add_argument("--measure", type=Path, metavar="RUST_TEST_BINARY")
    parser.add_argument("--chip", choices=adaptive.CHIPS)
    args = parser.parse_args()
    if not (args.prepare_from or args.measure) or (args.measure and not args.chip):
        parser.error("use --prepare-from or supply --measure and --chip")
    if args.prepare_from:
        adaptive.prepare(args.prepare_from, args.work/"dev")
        adaptive.prepare(args.prepare_from, args.work/"transfer", transfer)
    if args.measure:
        measure(args.work, args.measure, args.chip)
