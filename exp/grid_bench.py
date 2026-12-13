"""Repeatable whole-stack and slice benchmarks on ocean and simulation data.

Run from the checkout. See results/grids.md for the data sources and settings.
Only public subsets are downloaded, into the supplied cache directory.
"""
import argparse
import csv
import hashlib
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import h5py
import numcodecs
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import neve
from neve import codecs

WELL = ("https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D/"
        "resolve/2ee7756575ff6f90981d0308cbcb6a2ab5995bdc/data/test/")
OCEAN = ("https://huggingface.co/datasets/deinal/njord-global-reanalysis/"
         "resolve/700a92e0e91578f1384cf564300e27f43272d08c/global_data_1_4.zarr/")
NATIVE = "https://zenodo.org/records/22909109/files/xrmhw_glorys_4d_subset.nc?download=1"
RAYLEIGH = ("https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/"
            "resolve/10e143ebedae8a9b1c699b95d5b1eb8feaae09b5/"
            "data/test/rayleigh_benard_Rayleigh_1e10_Prandtl_1.hdf5")
IMAGING = "https://gitlab.com/scikit-image/data/-/raw/2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/"
HASHES = {
    "Indian_pines_gt.mat": "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
    "SalinasA_gt.mat": "17814c1d3296c0e29b27f320f2c4174d2a68adb87e376abe78f02923e2c2e454",
    "PaviaU_gt.mat": "23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829",
    "Indian_pines_corrected.mat": "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
    "SalinasA_corrected.mat": "d75684ed3ab71a1024cee0f9db9061f50a3523a92ff5edfbbb1eed976b9f1721",
    "PaviaU.mat": "28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb",
    "engine.raw.gz": "a9dfb368594d7923eb64692f122c1292cb7d480ab57cc82f077ce2886ad8bab1",
    "bonsai.raw.gz": "a5acf9afbf4a601819078a021c0b6db74754357a798fec1135863eb0b433a441",
    "fuel.raw.gz": "2bba84f5d50300714015e2f58c0e400047ba9a152d87e1909e7974edba073edc",
    "neghip.raw.gz": "c303ee224cd6c976a281a47a348f47f4a325c25221eb84c6f9b8616c0bc43d4e",
    "brain.tiff": "bcdbaf424fbad7b1fb0f855f608c68e5a838f35affc323ff04ea17f678eef5c6",
    "cells3d.tif": "afc7c7d80d38bfde09788b4064ac1e64ec14e88454ab785ebdc8dbba5ca3b222",
    "nickel_solidification.tif": "50ef9a52c621b7c0c506ad1fe1b8ee8a158a4d7c8e50ddfce1e273a422dca3f9",
    "rb-buoyancy.bin": "ef99cafe58f34c74edde7d65bc351a598dfefd622151b37673792fba33ae09df",
    "rb-pressure.bin": "c46a92dd92cabd4bee73014cd22316467ac462beb914985d155d55aa53ea1c2c",
    "rb-velocity.bin": "db1bdd740695894e2dd81bee88e237dd30cbbb4d163999d33b21e0d58b8d154a",
    "glorys.nc": "400c416856cd06528192c105e8ec669f219d142435a68464a10654dee040701d",
    "thetao.bin": "1ffd2a60404635c8b2bc0e24d23f29bb08b573d4a3411a99c39f3ff19d655d70",
    "so.bin": "48df24aa5421c76036cd822e35e0a88a96ae2c6e729b69ca4d24d359a7339803",
    "uo.bin": "512bd6290ff5e1a418a8cbe1e6334549a21aab4b69797771d3a587736bfb32c3",
    "well-0.10.h5": "4a8d39a19bea829b01de8c25a78fa7d089de82f14c676fca3a94365e6e994ebe",
    "well-0.56.h5": "d69d6f41c950d69e2a21688c65e303fd5cd415c37ec686df055db7da73a838fe",
    "well-1.00.h5": "97f5d10132c6f4b100d1c77d94e91fa2acdc4954cc359733087b9ae5fc983838",
}


def fetch(cache, name, url, byte_range=None):
    path = cache / name
    source = path
    if not path.exists():
        source = path.with_suffix(".partial")
        request = urllib.request.Request(url)
        if byte_range:
            start, size = byte_range
            request.add_header("Range", f"bytes={start}-{start+size-1}")
        with urllib.request.urlopen(request, timeout=90) as r, source.open("wb") as f:
            if byte_range and r.status != 206:
                raise ValueError(f"expected a byte range for {name}")
            shutil.copyfileobj(r, f)
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(f"unexpected input checksum for {source}")
    if source != path:
        source.replace(path)
    return path


def ocean(cache, *, windows=(("atlantic_0m", 0, 416, 380), ("pacific_541m", 5, 240, 80))):
    # 2023-09-01 to 2023-09-08 in the pinned quarter-degree regridding.
    for v, bounds in [("thetao", (.1, .05, .01)), ("so", (.05, .01, .005)), ("uo", (.05, .01, .005))]:
        p = fetch(cache, v+".bin", OCEAN + v + "/1400.0.0.0")
        a = np.frombuffer(numcodecs.blosc.decompress(p.read_bytes()), "<f4").reshape(8, 6, 680, 1440)
        for label, level, y, x in windows:
            yield label, v, a[:, level, y:y+128, x:x+256].copy(), bounds


def native(cache, *, start=11200):
    with h5py.File(fetch(cache, "glorys.nc", NATIVE)) as h:
        v = h["thetao"]
        for depth in (0, 24):
            packed = v[start:start+64, depth]
            x = packed * v.attrs["scale_factor"] + v.attrs["add_offset"]
            x[packed == v.attrs["_FillValue"]] = np.nan
            yield f"grand_bank_level{depth}", "thetao", x.astype(np.float32), (.1, .05, .01)


def physics(cache, *, start=40):
    for cooling in ("0.10", "0.56", "1.00"):
        p = fetch(cache, f"well-{cooling}.h5", WELL + f"turbulent_radiative_layer_tcool_{cooling}.hdf5")
        with h5py.File(p) as h:
            for v in ("density", "pressure", "vx", "vy"):
                if v.startswith("v"):
                    x = h["t1_fields/velocity"][0, start:start+24, ..., int(v == "vy")]
                else:
                    x = h["t0_fields/"+v][0, start:start+24]
                yield "well_"+cooling, v, x, [float(np.ptp(x))*k for k in (.01, .001, .0001)]


def convection(cache):
    # Contiguous little-endian float32 datasets in this pinned HDF5 file.
    # h5py.Dataset.id.get_offset() gives the starts below. Read only frames
    # 84:116 of trajectory zero and verify each range against its SHA-256.
    for field, offset in [("buoyancy", 16777216), ("pressure", 285212672), ("velocity", 553648128)]:
        channels = 2 if field == "velocity" else 1
        stride = 512 * 128 * channels * 4
        p = fetch(cache, f"rb-{field}.bin", RAYLEIGH, (offset + 84*stride, 32*stride))
        frames = np.fromfile(p, "<f4").reshape(32, 512, 128, channels)
        for i, v in enumerate(("vx", "vy") if channels == 2 else (field,)):
            x = frames[..., i].copy()
            yield "convection", v, x, [float(np.ptp(x))*k for k in (.01, .001, .0001)]


def imaging(cache):
    """Full uint16 volumes, exactly representable as float32. Bounds in intensity units."""
    import tifffile

    for sample, name, fields in [
        ("unc", "brain.tiff", ("brain",)),
        ("cells3d", "cells3d.tif", ("membrane", "nuclei")),
        ("nickel", "nickel_solidification.tif", ("radiograph",)),
    ]:
        x = tifffile.imread(fetch(cache, name, IMAGING + name))
        if x.dtype != np.uint16 or x.ndim != (4 if len(fields) > 1 else 3):
            raise ValueError(f"unexpected TIFF format for {name}")
        for i, field in enumerate(fields):
            channel = x[:, i] if x.ndim == 4 else x
            yield sample, field, channel.astype(np.float32), (1, 16, 128)


def integer_baseline(x, eb, name):
    """Native uint16 controls for imaging only. Charge all compressed payloads."""
    a = x.astype(np.uint16)
    if not np.array_equal(a, x) or int(eb) != eb or not 1 <= eb <= 255:
        raise ValueError("expected uint16 intensities and an integer tolerance from 1 to 255")
    if name == "jpeg-ls":
        import imagecodecs

        blobs = [imagecodecs.jpegls_encode(frame, level=int(eb)) for frame in a]
        y = np.stack([imagecodecs.jpegls_decode(b) for b in blobs])
        return sum(map(len, blobs)), y.astype(np.float32)

    import pyzstd

    # Round to the nearest multiple of an odd step, exact at both bin edges.
    # Promote before addition and clip the last bin back to the uint16 range.
    step = 2 * int(eb) + 1
    q = ((a.astype(np.uint32) + int(eb)) // step).astype("<u2")
    if name == "delta-zstd":
        q[..., 1:] = q[..., 1:] - q[..., :-1]
    elif name != "quant-zstd":
        raise ValueError(name)
    blob = pyzstd.compress(q.tobytes(), 19)
    q = np.frombuffer(pyzstd.decompress(blob), "<u2").reshape(a.shape)
    if name == "delta-zstd":
        q = q.cumsum(axis=-1, dtype=np.uint16)
    y = np.minimum(q.astype(np.uint32) * step, 65535)
    return len(blob), y.astype(np.float32)


def validation(cache):
    """Non-overlapping spatial or time windows from the same public files."""
    windows = (("south_atlantic_47m", 1, 144, 520), ("indian_222m", 3, 220, 980))
    yield from ocean(cache, windows=windows)
    yield from native(cache, start=4383)
    yield from physics(cache, start=72)


def hpez(x, eb, command, slices):
    # The qoz CLI reads dimensions from fastest to slowest. Charge the mask
    # to the stream, and use the same filled values as SZ3. No CLI timings.
    mask = codecs.mask_encode(np.isnan(x))
    total, frames = len(mask), []
    filled = codecs.fill_nan(x)
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d)
        for frame in filled if slices else [filled]:
            frame.tofile(root/"input")
            dims = [f"-{frame.ndim}", *map(str, reversed(frame.shape))]
            subprocess.run([command, "-f", "-i", "input", "-z", "encoded", "-o", "decoded",
                            *dims, "-M", "ABS", str(eb), "-q", "4"], cwd=root,
                           stdout=subprocess.DEVNULL, check=True, timeout=60)
            total += (root/"encoded").stat().st_size
            frames.append(np.fromfile(root/"decoded", np.float32).reshape(frame.shape))
            (root/"encoded").unlink()
            (root/"decoded").unlink()
    y = np.stack(frames) if slices else frames[0]
    y[codecs.mask_decode(mask, x.shape).astype(bool)] = np.nan
    return total, y


def roundtrip(x, eb, name, args):
    layout = ""
    if name in ("jpeg-ls", "quant-zstd", "delta-zstd"):
        n, y = integer_baseline(x, eb, name)
        enc = dec = ""
    elif name.startswith("hpez"):
        n, y = hpez(x, eb, args.qoz, name.endswith("-2d"))
        enc = dec = ""
    else:
        t = time.perf_counter()
        if name.startswith("hier2-"):
            blob = neve.compress_array(x, eb, layout=name.removeprefix("hier2-"), encoder=args.backend)
            t1 = time.perf_counter()
            y = neve.decompress_array(blob, backend=args.backend)
            t2 = time.perf_counter()
            n = len(blob)
            layout = neve.array_info(blob)["layout"]
        else:
            c = codecs.BY_NAME[name]
            blobs = c.encode(x, eb)
            t1 = time.perf_counter()
            y = c.decode(blobs, x.shape, eb)
            y[codecs.mask_decode(blobs[-1], x.shape).astype(bool)] = np.nan
            t2 = time.perf_counter()
            n = sum(map(len, blobs))
        enc, dec = round(t1-t, 7), round(t2-t1, 7)
    return n, y, layout, enc, dec


def measure(x, eb, name, args):
    n, y, layout, enc, dec = roundtrip(x, eb, name, args)
    if (y.shape != x.shape or not np.array_equal(np.isnan(x), np.isnan(y))
            or not np.array_equal(np.isfinite(x), np.isfinite(y))):
        raise ValueError(f"{name} failed to restore the field")
    d = y.astype(np.float64)-x
    ratio = np.nanmax(np.abs(d))/eb
    return dict(codec=name, layout=layout, nbytes=n, bpv=8*n/x.size, worst_ratio=ratio,
                passed=int(ratio <= 1), rmse=np.sqrt(np.nanmean(d*d)), bias=np.nanmean(d),
                gradient_rmse=np.sqrt(np.nanmean(np.diff(d, axis=-1)**2)),
                encode_s=enc, decode_s=dec)


def summarize(path):
    """Print comparisons from the recorded stream sizes, excluding invalid rows."""
    import pandas as pd

    rows = pd.read_csv(path)
    good = rows[rows.passed == 1]
    sizes = good.pivot(index=["sample", "field", "bound"], columns="codec", values="nbytes")
    if sizes["hier2-auto"].isna().any() or len(sizes) != len(rows[rows.codec == "hier2-auto"]):
        raise ValueError("missing or failed automatic case")
    print("Sample                  Wins    Total saving   Median saving   Layout matches")
    for label, prefix in [("Native GLORYS12", "grand_bank"), ("Regridded GLORYS12", ("atlantic", "pacific", "south_atlantic", "indian")),
                          ("Turbulent mixing", "well_"), ("Convection", "convection"),
                          ("UNC brain", "unc"), ("Microscopy", "cells3d"),
                          ("Nickel", "nickel"), ("Combined", "")]:
        group = sizes[sizes.index.get_level_values("sample").str.startswith(prefix)]
        if group.empty:
            continue
        auto = group["hier2-auto"]
        best = group.loc[:, ~group.columns.str.startswith("hier2-")].min(axis=1)
        if best.isna().any():
            raise ValueError("missing valid competitor")
        layouts = group[["hier2-stack", "hier2-slices"]].min(axis=1)
        wins = f"{(auto < best).sum()}/{len(auto)}"
        print(f"{label:22} {wins:>6} {1-auto.sum()/best.sum():14.1%} "
              f"{(1-auto/best).median():15.1%} {(auto == layouts).sum():17}")
    print("Failed or out of bound:", len(rows) - len(good))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=pathlib.Path)
    p.add_argument("output", type=pathlib.Path)
    p.add_argument("--qoz", type=pathlib.Path, help="optional path to the HPEZ qoz executable")
    p.add_argument("--backend", choices=("rust", "numba"), default="rust")
    sources = dict(ocean=ocean, physics=physics, native=native, convection=convection)
    p.add_argument("--data", nargs="+", choices=[*sources, "validation", "imaging"], default=list(sources))
    args = p.parse_args()
    if "validation" in args.data and len(args.data) > 1:
        p.error("run validation separately because it reuses field names")
    if "imaging" in args.data and len(args.data) > 1:
        p.error("run imaging separately to include integer controls")
    sources.update(validation=validation, imaging=imaging)
    args.cache.mkdir(parents=True, exist_ok=True)
    methods = ["hier2-auto", "hier2-stack", "hier2-slices", "sz3", "sz3-xyt",
               "sz3-lr", "sz3-interp", "sz3-2d", "zfp", "sperr"]
    if args.qoz:
        args.qoz = args.qoz.resolve(strict=True)
        methods += ["hpez", "hpez-2d"]
    warm = np.arange(8*32*32, dtype=np.float32).reshape(8, 32, 32)
    for method in methods:
        if not method.startswith("hpez"):
            measure(warm, 0.1, method, args)
    if "imaging" in args.data:
        methods += ["jpeg-ls", "quant-zstd", "delta-zstd"]
    with args.output.open("w", newline="") as f:
        writer = None
        for dataset in args.data:
            source = sources[dataset]
            for case, field, x, tolerances in source(args.cache):
                print(case, field, x.shape, flush=True)
                for eb in tolerances:
                    for method in methods:
                        try:
                            result = measure(x, eb, method, args)
                            failure = ""
                        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                            # One qoz process per field or plane. Retain an explicit
                            # failure row so no partial stream is counted as a win.
                            failure = (f"exit {exc.returncode}" if isinstance(
                                exc, subprocess.CalledProcessError) else "timeout")
                            print(f"{case} {field} {eb} {method}: {failure}", file=sys.stderr)
                            result = dict(codec=method, passed=0)
                        row = dict(sample=case, field=field, bound=eb, values=x.size,
                                   valid=np.isfinite(x).sum(), **result, failure=failure)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
    summarize(args.output)


if __name__ == "__main__":
    main()
