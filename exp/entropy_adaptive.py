"""Prepare, measure and audit the adaptive hier2 writer on finite 3-D fields."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entropy_scaling import CHIPS, write

TARGETS = (1, 2, 4, 8)
LEVELS = ("loose", "medium", "tight")


def fields(cache):
    import grid_bench as grid
    import transfer
    from cube_bench import validation_volumes

    for sample, name, x, _ in grid.physics(cache, start=0):
        if sample == "well_0.56":
            yield sample, name, x
    for source in (grid.convection, grid.imaging):
        for sample, name, x, _ in source(cache):
            yield sample, name, x
    for family in ("nyx", "f3"):
        for source, sample, name, x, _ in transfer.fields(cache, family):
            yield source+"_"+sample, name, x
    for sample, name, x, *_ in validation_volumes(cache):
        yield sample, name, x


def prepare(cache, directory, source=fields):
    import grid_bench as grid
    from neve import array, rust_encode
    import numpy as np

    directory.mkdir(exist_ok=True, parents=True)
    cases = []
    for i, (sample, name, x) in enumerate(source(cache)):
        print(i, sample, name, flush=True)
        x = np.ascontiguousarray(x, dtype="<f4")
        if not np.isfinite(x).all():
            raise ValueError("expected finite inputs")
        x.tofile(directory/f"{i}.f32")
        for level, fraction in zip(LEVELS, (.01, .001, .0001), strict=True):
            eb = (float(x.max())-float(x.min()))*fraction
            row = dict(index=i, sample=sample, field=name, level=level, bound=eb,
                       shape="x".join(map(str, x.shape)), source_sha256=sha256(x).hexdigest())
            for k in TARGETS:
                layout = "stack" if k == 1 else f"split{k}"
                # Keep the hier2 traversal even for near-constant subvolumes.
                parts = array._encode(x, layout, rust_encode.compress,
                                      dict(eb=eb, ebmap=None, allow_const=False))
                data = array._pack(3, x.shape, layout, parts)
                y = grid.neve.decompress_array(data, backend="rust")
                if y.shape != x.shape or not np.max(abs(y.astype(float)-x)) <= eb:
                    raise ValueError("reference failed pointwise check")
                row[f"range_{k}"] = sha256(data).hexdigest()
                row[f"decoded_{k}"] = sha256(y).hexdigest()
                (directory/f"{i}-{level}-{k}.nva").write_bytes(data)
            cases.append(row)
    write(directory/"cases.csv", cases)


def measure(directory, binary, chip):
    import os
    import subprocess

    out = directory/chip
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, NEVE_ENTROPY_ROOT=str((directory/"inputs").resolve()),
               NEVE_ENTROPY_OUT=str(out.resolve()))
    subprocess.run([str(binary.resolve()), "hier::entropy::write::adaptive::adaptive_writes",
                    "--ignored", "--exact", "--test-threads=1"], env=env, check=True)
    if not all((out/file).stat().st_size for file in ("reads.csv", "writes.csv")):
        raise ValueError("no benchmark records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prepare-from", type=Path, metavar="CACHE")
    parser.add_argument("--measure", type=Path, metavar="RUST_TEST_BINARY")
    parser.add_argument("--chip", choices=CHIPS)
    args = parser.parse_args()
    if not (args.prepare_from or args.measure) or (args.measure and not args.chip):
        parser.error("use --prepare-from or supply --measure and --chip")
    if args.prepare_from:
        prepare(args.prepare_from, args.work/"inputs")
    if args.measure:
        measure(args.work, args.measure, args.chip)
