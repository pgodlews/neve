"""Data and benchmarks for the frozen independent grid protocol."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import grid_bench as grid

NOAA = "https://psl.noaa.gov/thredds/dodsC/Datasets/"
WRF = "https://www.ncl.ucar.edu/Applications/Data/cdf/"
ATHENA = ("https://huggingface.co/datasets/pedrota2000/NS_simulation/"
          "resolve/fc78213176fc8096ee4ac8527edecec7e1f999e4/")
SOURCES = {
    "air21.dods": NOAA+"ncep.reanalysis.dailyavgs/pressure/air.2021.nc.dods?"
                        "air.air[0:1:344][5:1:5][0:1:72][0:1:143]",
    **{f"sst{t}.dods": NOAA+"noaa.oisst.v2/sst.mnmean.nc.dods?"
       f"sst.sst[{t}:1:{t+15}][0:1:179][0:1:359]" for t in (120, 360)},
    **{f"wrf{date[:4]}.nc": WRF+f"wrfout_d01_{date}_00:00:00"
       for date in ("2003-07-15", "2005-08-28")},
    **{f"athena{t}.vtk": ATHENA+f"Turb.hydro_w.{t}.vtk" for t in (18903, 19403)},
}
HASHES = {
    "air21.dods": "736a70c532554ec59de18fff2db36a199de6d677a0df0486b6365c06b1b22353",
    "athena18903.vtk": "06cbbd0135bafa14face5937edc86704abe0749d6d5f95e72a5c245de668e66a",
    "athena19403.vtk": "0881a8629761842ffe9c3f628fa723472e3ed8ebb5be5165e671a6c36168607d",
    "sst120.dods": "10e2daf91655d35273680c0b8d874e4cc3994ef2157634f40acbb3812feaa334",
    "sst360.dods": "499835a17d0a99f90ad0cc0d028f14707d1e6432a25270830ba45d109fd843db",
    "wrf2003.nc": "a58b2e9ac6f6b1bbb636baa6d5f82887a619359a9e879ec02021132a2f0c5354",
    "wrf2005.nc": "44c599c89b7ea1100889caf2725e86318a0564c71b3f10c9c43d84b894d11f9b",
}
VELOCITIES = ("velx", "vely", "velz")
POLICIES = ("auto", "balanced", "stack", "slices")
CONTROLS = ("sz3", "sz3-xyt", "sz3-lr", "sz3-interp", "sz3-2d",
            "zfp", "sperr", "hpez", "hpez-2d", "mgard")
METHODS = tuple("hier2-"+mode for mode in POLICIES)+CONTROLS
FRACTIONS = (.01, .001, .0001)


def source(cache, name):
    grid.HASHES[name] = HASHES[name]
    return grid.fetch(cache, name, SOURCES[name])


def dods(path, shape, packed=False):
    # NOAA DAP2 binary array, two XDR counts. Even int16 uses 4 bytes on wire.
    _, raw = path.read_bytes().split(b"Data:\n", 1)
    if not np.all(np.frombuffer(raw, ">i4", count=2) == np.prod(shape)):
        raise ValueError("incorrect DAP2 counts")
    v = np.frombuffer(raw, ">i4" if packed else ">f4", offset=8).reshape(shape)
    if packed:
        return np.where(v == 32767, np.nan, v*.01).astype("f")
    return np.where(v < -1e30, np.nan, v).astype("f")


def air(cache):
    return dods(source(cache, "air21.dods"), (345, 73, 144))


def vtk(raw, field):
    tag = f"SCALARS {field} float\nLOOKUP_TABLE default\n".encode()
    start = raw.index(tag)+len(tag)
    x = np.frombuffer(raw, ">f4", count=128**3, offset=start)
    return x.reshape((128,)*3).astype("f")


def fields(cache):
    from scipy.io import netcdf_file

    for t in (120, 360):
        x = dods(source(cache, f"sst{t}.dods"), (16, 180, 360), True)
        yield "oisst", str(t), "sst", x
    data = air(cache)
    for t in (0, 180):
        yield "ncep", str(t), "air", data[t:t+16]
    for year in (2003, 2005):
        with netcdf_file(source(cache, f"wrf{year}.nc"), mmap=True) as f:
            for name in ("T", "U"):
                x = f.variables[name][0].astype("f", order="C")
                yield "wrf", str(year), name, x
    for t in (18903, 19403):
        raw = source(cache, f"athena{t}.vtk").read_bytes()
        for name in ("dens", *VELOCITIES):
            yield "athena", str(t), name, vtk(raw, name)


def write(rows, output):
    with output.open("w", newline="") as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()


def series(cache):
    data = air(cache)
    for t in (0, 120):
        yield "air", data, t, 8, .1
    name = "turbulent_radiative_layer_tcool_0.56.hdf5"
    with grid.h5py.File(grid.fetch(cache, "well-0.56.h5", grid.WELL+name)) as f:
        for field, v in (("density", f["t0_fields/density"][0]),
                         ("vx", f["t1_fields/velocity"][0, ..., 0])):
            for t in (0, 4):
                yield field, v, t, 4, .001*float(np.ptp(v))


def continuity(cache):
    from hier2_ablation import measure
    from types import SimpleNamespace

    for field, x, t, count, eb in series(cache):
        for step in (1, 2, 4, 8, 16, 32):
            block = np.ascontiguousarray(x[t:t+step*count:step])
            if len(block) != count:
                raise ValueError("incomplete stride")
            print(field, t, step, flush=True)
            corr = np.corrcoef(block[:-1].ravel(), block[1:].ravel())[0, 1]
            _, rows = measure(block, eb, "stack")
            sizes = {r["mode"]: r["nbytes"] for r in rows}
            trials = {mode: grid.measure(block, eb, "hier2-"+mode, SimpleNamespace(backend="rust"))
                      for mode in POLICIES}
            if not all(r["passed"] for r in trials.values()) or sizes["full"] != trials["stack"]["nbytes"]:
                raise ValueError("joint baseline mismatch")
            yield dict(field=field, start=t, planes=count, step=step, bound=eb, corr=corr,
                       stack=sizes["full"], slices=trials["slices"]["nbytes"],
                       auto=trials["auto"]["layout"], balanced=trials["balanced"]["layout"],
                       no_continuity=sizes["no_continuity"], spatial=sizes["spatial"],
                       worst_ratio=max([r["worst_ratio"] for r in rows+list(trials.values())]))


def mgard(x, eb, command, lossless="huffman-zstd"):
    mask = grid.codecs.mask_encode(np.isnan(x))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        grid.codecs.fill_nan(x).tofile(root/"input")
        for args in (["-z", "-i", "input", "-o", "stream", "-dt", "s", "-dim", "3",
                      *map(str, x.shape), "-em", "abs", "-e", str(eb), "-s", "inf",
                      "-l", lossless], ["-x", "-i", "stream", "-o", "output"]):
            subprocess.run([command, *args, "-d", "serial"], cwd=root, check=True,
                           stdout=subprocess.DEVNULL, timeout=120)
        y = np.fromfile(root/"output", "<f4").reshape(x.shape)
        size = (root/"stream").stat().st_size + len(mask)
    y[grid.codecs.mask_decode(mask, x.shape).astype(bool)] = np.nan
    return size, y, "", "", ""


def cliz(x, eb, directory, time_axis):
    # Use a separate config per chunk. Charge all side information.
    dims = ("t" if time_axis else "h", "lat", "lng")
    shape = ["-dim3", *(f"{tag}{n}" for tag, n in zip(dims, x.shape, strict=True)), "-type", "f32"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # CliZ logs its method search here even outside debug mode.
        (root/"result").mkdir()
        original, stream, output, cfg, mapping = [root/s for s in
            ("source.f32", "data.cliz", "out.f32", "data.cfg", "data.map")]
        grid.codecs.fill_nan(x).tofile(original)
        mask = grid.codecs.mask_encode(np.isnan(x))
        for op, args in (("compress", ["-in", original, "-out", stream, "-set-cfg", cfg,
                                       "-set-map", mapping, *shape, "-err", "ABS", str(eb)]),
                         ("decompress", ["-in", stream, "-out", output, "-use-cfg", cfg,
                                         "-use-map", mapping, *shape])):
            subprocess.run([directory/("cliz_"+op), *args], cwd=root, timeout=120,
                           stdout=subprocess.DEVNULL, check=True)
        size = stream.stat().st_size+cfg.stat().st_size+len(mask)
        if mapping.exists():
            size += mapping.stat().st_size
        y = np.fromfile(output, "<f4").reshape(x.shape)
        y[grid.codecs.mask_decode(mask, x.shape).astype(bool)] = np.nan
        return size, y, "", "", ""


def metrics(x, y, eb):
    if (x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y))
            or not np.array_equal(np.isfinite(x), np.isfinite(y))):
        raise ValueError("shape or finite mask mismatch")
    err = y.astype(float)-x
    ratio = np.nanmax(np.abs(err))/eb
    return dict(worst_ratio=ratio, passed=int(ratio <= 1), rmse=np.sqrt(np.nanmean(err**2)),
                bias=np.nanmean(err), gradient_rmse=np.sqrt(np.nanmean(np.diff(err, axis=-1)**2)))


def guarded_bound(x, eb):
    # Same half-step reserve as safe.py for finite unconstrained float32 grids.
    vmax = float(np.nanmax(np.abs(x)))
    limit = eb-.5005*float(np.spacing(np.float32(vmax+eb)))
    if not 0 < limit < eb:
        raise ValueError("invalid rounding reserve")
    return limit


def trials(cache, args):
    # Accumulate squared speeds per vector, tolerance and method. Only
    # report a derived error after all three components passed.
    speeds = {}
    for family, sample, field, x in fields(cache):
        if args.family and family != args.family:
            continue
        key = family, sample, field
        digest = hashlib.sha256(x).hexdigest()
        span = float(np.nanmax(x))-float(np.nanmin(x))
        if not span > 0:
            raise ValueError(f"constant field: {key}")
        if field == "velx":
            speeds.clear()
            actual = np.zeros_like(x, dtype=float)
        if field in VELOCITIES:
            actual += x.astype(float)**2
        for fraction in FRACTIONS:
            eb = span*fraction
            print(*key, fraction, flush=True)
            methods = ("mgard-huffman",) if args.huffman else METHODS
            if args.cliz:
                methods = ("cliz", "sperr") if args.guard else ("cliz",)
            requested = guarded_bound(x, eb) if args.guard else eb
            for method in methods:
                row = dict(family=family, sample=sample, field=field, shape="x".join(map(str, x.shape)),
                           source_sha256=digest, fraction=fraction, bound=eb, codec=method,
                           layout="", nbytes="", worst_ratio="", passed=0, rmse="", bias="",
                           gradient_rmse="", speed_rmse="", failure="")
                if args.guard:
                    row.update(codec=method+"-guard", internal_bound=requested)
                try:
                    if method == "cliz":
                        n, y, layout, _, _ = cliz(x, requested, args.cliz, family in ("ncep", "oisst"))
                    elif method == "mgard-huffman":
                        n, y, layout, _, _ = mgard(x, eb, args.mgard, "huffman")
                    elif method == "mgard":
                        n, y, layout, _, _ = mgard(x, eb, args.mgard)
                    else:
                        n, y, layout, _, _ = grid.roundtrip(x, requested, method, args)
                    row.update(nbytes=n, layout=layout)
                    row.update(metrics(x, y, eb))
                    if not row["passed"]:
                        row["failure"] = "bound"
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                    if method.startswith("hier2-"):
                        raise
                    row["failure"] = type(exc).__name__
                    if isinstance(exc, subprocess.CalledProcessError):
                        row["failure"] += f"({exc.returncode})"
                if field in VELOCITIES and row["passed"]:
                    k = fraction, method
                    if field == "velx":
                        speeds[k] = y.astype(float)**2
                    elif k in speeds:
                        speeds[k] += y.astype(float)**2
                        if field == "velz":
                            delta = np.sqrt(speeds.pop(k))-np.sqrt(actual)
                            row["speed_rmse"] = np.sqrt(np.mean(delta**2))
                elif field in VELOCITIES:
                    speeds.pop((fraction, method), None)
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--continuity", action="store_true")
    mode.add_argument("--huffman", action="store_true", help="additional MGARD lossless stage control")
    mode.add_argument("--cliz", type=Path, help="directory containing CliZ v2 executables")
    parser.add_argument("--guard", action="store_true", help="secondary CliZ and SPERR rounding test")
    parser.add_argument("--family", choices=("ncep", "oisst", "wrf", "athena"))
    parser.add_argument("--mgard", type=Path)
    parser.add_argument("--qoz", type=Path)
    parser.set_defaults(backend="rust")
    opts = parser.parse_args()
    opts.cache.mkdir(parents=True, exist_ok=True)
    if opts.guard and not opts.cliz:
        parser.error("--guard requires --cliz")
    if opts.cliz:
        opts.cliz = opts.cliz.resolve()
        if not all((opts.cliz/exe).is_file() for exe in ("cliz_compress", "cliz_decompress")):
            parser.error("missing CliZ executables")
    elif not opts.continuity:
        for name in (("mgard",) if opts.huffman else ("mgard", "qoz")):
            path = getattr(opts, name)
            if not path or not path.is_file():
                parser.error(f"provide the executable with --{name}")
            setattr(opts, name, path.resolve())
    write(continuity(opts.cache) if opts.continuity else trials(opts.cache, opts), opts.output)
