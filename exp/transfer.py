"""Secondary ROMS, Nyx and F3 checks at the independent study's settings."""
import argparse
from pathlib import Path

import numpy as np

import independent as study

ROMS = ("https://raw.githubusercontent.com/pydata/xarray-data/"
        "a35297e9da2cc99c811014f0c8a4297345a5c28d/ROMS_example.nc")
NYX = ("https://huggingface.co/datasets/sdrbench/nyx/resolve/"
       "39c39bf418c7928fbf7f1ac99eca4ae2dfbec7f7/512x512x512/")
F3 = ("https://huggingface.co/datasets/Surojit-Utah/adasemseg-seismic-facies-datasets/"
      "resolve/2b06ef290f882685418fcb46feb7cfeba5315c74/F3/test/")
F3_SHAPES = ((200, 701, 255), (601, 200, 255))


def ranges():
    yield "ROMS_example.nc", ROMS, None
    for name in ("baryon_density", "temperature"):
        size = 512*512*4
        yield f"nyx-{name}.bin", NYX+name+".f32", (248*size, 16*size)
    for n, (planes, rows, cols) in enumerate(F3_SHAPES, 1):
        # Pinned NPY v1 files, 128-byte header, C order little-endian float64.
        size = rows*cols*8
        yield f"f3-test{n}.bin", F3+f"test{n}_seismic.npy", (128+(planes-16)//2*size, 16*size)


HASHES = {
    "ROMS_example.nc": "bd61a0913de39118b4e81648a7b77e84ac37ed858f8cc0efdd4773f6b41b031e",
    "nyx-baryon_density.bin": "a81d2b483f68571ee256db449a88d5179acf845e3ea35ac0f5b3ad04dff0dde6",
    "nyx-temperature.bin": "1130a36ec6ce1a1735206368bc8f4b875d52b7b3dfb7fe32bc6c8204300f25de",
    "f3-test1.bin": "100807fa4cffa6a25145a6fa9fef8a0401610da408d3a24f06ec0e59d732af38",
    "f3-test2.bin": "c5c0a20b22ccba0446c6588828e1fb29047808bdf411e8d71ccbe232ff458fc1",
}


def fields(cache, family=None):
    for name, url, part in ranges():
        kind = name.split("-")[0] if part else "roms"
        if family and kind != family:
            continue
        study.grid.HASHES[name] = HASHES[name]
        path = study.grid.fetch(cache, name, url, part)
        if kind == "roms":
            with study.grid.h5py.File(path) as f:
                salt = f["salt"]
                if salt.shape != (2, 30, 191, 371):
                    raise ValueError("unexpected salinity volume")
                for i in range(2):
                    x = salt[i].astype("f")
                    x[x == salt.attrs["_FillValue"].item()] = np.nan
                    yield "roms", str(i), "salt", x, 0.
        elif kind == "nyx":
            x = np.fromfile(path, "<f4").reshape(16, 512, 512)
            yield "nyx", "248", name[4:-4], x, 0.
        else:
            n = int(name[-5])
            _, rows, cols = F3_SHAPES[n-1]
            a = (rows-200)//2
            raw = np.fromfile(path, "<f8").reshape(16, rows, cols)[:, a:a+200]
            x = raw.astype("f", order="C")
            yield "f3", str(n), "amplitude", x, np.max(np.abs(raw-x))


def density_checks(cache):
    """Diagnostic after the size study. All original densities must be positive."""
    from types import SimpleNamespace
    for _, _, field, x, _ in fields(cache, "nyx"):
        if field != "baryon_density":
            continue
        if not np.all(x > 0):
            raise ValueError("expected strictly positive density")
        for fraction in study.FRACTIONS:
            eb = (float(x.max())-float(x.min()))*fraction
            for codec in ("hier2-auto", "sz3", "sz3-lr", "sz3-xyt"):
                size, y, *_ = study.grid.roundtrip(x, eb, codec, SimpleNamespace(backend="rust"))
                err = np.abs(y.astype(float)-x)
                if not np.all(err <= eb):
                    raise ValueError("absolute error bound missed")
                yield dict(codec=codec, fraction=fraction, bound=eb, median_input=np.median(x),
                           nbytes=size, count=x.size, zero=np.count_nonzero(y == 0),
                           negative=np.count_nonzero(y < 0), median_relative=np.median(err/x),
                           over_ten_percent=np.count_nonzero(err > .1*x.astype(float)))


def log_input(x):
    if not np.all(np.isfinite(x) & (x > 0)):
        raise ValueError("expected positive finite samples")
    exact = np.log(x.astype(float))
    values = exact.astype("f")
    return values, np.max(np.abs(values-exact))


def relative(args):
    """Post-hoc Nyx diagnostic with a common natural-log transform."""
    import subprocess
    for _, _, field, x, _ in fields(args.cache, "nyx"):
        values, cast = log_input(x)
        for tolerance in study.FRACTIONS:
            # Reserve input conversion and one float32 epsilon for output.
            eb = np.log1p(tolerance)-cast-np.finfo("f").eps
            if eb <= 0:
                raise ValueError("insufficient log-space precision")
            print(field, tolerance, flush=True)
            for method in (*study.METHODS, "cliz"):
                row = dict(field=field, relative_limit=tolerance, log_bound=eb, codec=method,
                           nbytes="", passed=0, nonpositive="", max_relative="",
                           median_relative="", failure="")
                try:
                    n, z, *_ = study.roundtrip(values, eb, method, args, "nyx")
                    y = np.exp(z.astype(float)).astype("f")
                    if y.shape != x.shape or not np.isfinite(y).all():
                        raise ValueError("invalid reconstruction")
                    err = np.abs(y.astype(float)-x)/x
                    row.update(nbytes=n, nonpositive=np.count_nonzero(y <= 0),
                               max_relative=err.max(), median_relative=np.median(err),
                               passed=int(err.max() <= tolerance))
                    if not row["passed"]:
                        row["failure"] = "bound"
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                    if method.startswith("hier2-"):
                        raise
                    row["failure"] = type(exc).__name__
                yield row


def run(args):
    from types import SimpleNamespace
    base = dict(backend="rust", qoz=args.qoz.resolve(), mgard=args.mgard.resolve(), family=None)
    for family, sample, field, x, conversion in fields(args.cache, args.family):
        for cliz, guard, huffman in ((False, False, False), (True, False, False),
                                     (True, True, False), (False, False, True)):
            opts = SimpleNamespace(**base, cliz=args.cliz.resolve() if cliz else None,
                                   guard=guard, huffman=huffman)
            for row in study.trials(args.cache, opts, [(family, sample, field, x)]):
                row.setdefault("internal_bound", "")
                row.update(conversion_max=conversion, valid=np.isfinite(x).sum())
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mgard", type=Path, required=True)
    parser.add_argument("--qoz", type=Path, required=True)
    parser.add_argument("--cliz", type=Path, required=True)
    parser.add_argument("--relative", action="store_true", help="run the separate Nyx log test")
    parser.add_argument("--family", choices=("roms", "nyx", "f3"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for path in (args.mgard, args.qoz, args.cliz/"cliz_compress", args.cliz/"cliz_decompress"):
        if not path.is_file():
            parser.error(f"missing executable {path}")
    args.backend = "rust"
    args.mgard, args.qoz, args.cliz = (p.resolve() for p in (args.mgard, args.qoz, args.cliz))
    study.write(relative(args) if args.relative else run(args), args.output)
