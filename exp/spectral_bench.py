"""Frozen hier2 layouts vs integer and floating-point controls on spectral cubes."""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

import grid_bench
from layout_speed import MODES

SCENES = (
    ("indian_pines", "b96c10a26b7e5a51228aabe5ce03ecb24c24321b", "Indian_pines_corrected",
     "indian_pines_corrected", (145, 145, 200)),
    ("salinas", "fc368ffdddd47bed4a3266218f5d315fafd49cb3", "SalinasA_corrected",
     "salinasA_corrected", (83, 86, 204)),
    ("pavia", "8582000f3769db8e19720efabd0692ad2edfde41", "PaviaU",
     "paviaU", (610, 340, 103)),
)
QUANTIZED = ("quant-jls", "band-delta-jls")
INTEGERS = ("jpeg-ls", "quant-zstd", "delta-zstd") + QUANTIZED
METHODS = tuple("hier2-"+mode for mode in MODES) + INTEGERS + (
    "sz3", "sz3-xyt", "sz3-lr", "sz3-interp", "sz3-2d", "zfp", "sperr", "hpez", "hpez-2d")


def center(x):
    """Align spectra and labels on the central spatial crop."""
    y0, x0 = (max(0, (n-128)//2) for n in x.shape[:2])
    return x[y0:y0+128, x0:x0+128]


def scenes(cache):
    from scipy.io import loadmat

    for repo, sha, basename, field, shape in SCENES:
        name = basename+".mat"
        url = f"https://huggingface.co/datasets/danaroth/{repo}/resolve/{sha}/{name}"
        x = loadmat(grid_bench.fetch(cache, name, url))[field]
        if x.shape != shape or x.dtype not in (np.int16, np.uint16):
            raise ValueError("unexpected spectrum array")
        # Preserve every band and take at most the central 128 by 128 pixels.
        block = center(x).transpose(2, 0, 1)
        yield field, np.ascontiguousarray(block, dtype=np.float32), x.dtype == np.int16


def angles(x, y):
    """Angle in degrees for each pair of nonzero spectra, in source units."""
    a, b = x.astype(float), y.astype(float)
    norm = np.linalg.norm(a, axis=0)*np.linalg.norm(b, axis=0)
    keep = norm > 0
    if not keep.any():
        raise ValueError("no nonzero spectrum pairs")
    cos = np.sum(a*b, axis=0)[keep] / norm[keep]
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def quantized_jls(x, eb, delta):
    """Quantise once and losslessly code each band or its quantised difference."""
    import imagecodecs

    if not 1 <= eb <= 255 or int(eb) != eb or not np.array_equal(x, x.astype(np.uint16)):
        raise ValueError("expected unsigned 16-bit intensities and an integer bound")
    step = 2*int(eb)+1
    q = (x.astype(np.int32)+int(eb))//step
    if delta:
        # q is at most 21845 for eb >= 1. Every biased delta fits uint16.
        q[1:] = np.diff(q, axis=0)+32768
    blobs = [imagecodecs.jpegls_encode(band, level=0) for band in q.astype(np.uint16)]
    restored = np.stack([imagecodecs.jpegls_decode(b) for b in blobs]).astype(np.int32)
    if delta:
        restored[1:] -= 32768
        np.cumsum(restored, axis=0, out=restored)
    return sum(map(len, blobs)), np.clip(restored*step, 0, 65535).astype(np.float32)


def measure(x, signed, eb, name, args):
    # Reversible signed int16 to unsigned mapping for unsigned-only controls.
    shifted = signed and name in INTEGERS
    source = x+32768. if shifted else x
    if name in QUANTIZED:
        layout = ""
        size, y = quantized_jls(source, eb, name == "band-delta-jls")
    else:
        size, y, layout, _, _ = grid_bench.roundtrip(source, eb, name, args)
    if shifted:
        y = y.astype(np.float32)-32768.
    if x.shape != y.shape or not np.isfinite(y).all():
        raise ValueError(f"invalid output from {name}")
    error = x.astype(float)-y
    ratio = np.max(np.abs(error))/eb
    if name.startswith("hier2-") and not ratio <= 1:
        raise ValueError("hier2 exceeded its bound")
    angle = angles(x, y)
    return dict(layout=layout, nbytes=size, worst_ratio=ratio, passed=int(ratio <= 1),
                rmse=np.sqrt(np.mean(error**2)), spectra=angle.size, mean_deg=angle.mean(),
                p95_deg=np.quantile(angle, .95), failure="")


def ablate(cache, output):
    """Reuse the grid study's controls on the selected layout for each cube."""
    import hier2_ablation

    with output.open("w", newline="") as f:
        writer = None
        for field, x, _ in scenes(cache):
            for eb in (1, 16, 128):
                print(field, eb, flush=True)
                layout, measurements = hier2_ablation.measure(x, eb, "auto")
                for metrics in measurements:
                    row = dict(field=field, bound=eb, layout=layout, **metrics)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()


def run(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    args.qoz = args.qoz.resolve(strict=True)
    with args.output.open("w", newline="") as f:
        writer = None
        for field, x, signed in scenes(args.cache):
            for eb in (1, 16, 128):
                for method in METHODS:
                    print(field, eb, method, flush=True)
                    try:
                        result = measure(x, signed, eb, method, args)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                        reason = f"exit {exc.returncode}" if hasattr(exc, "returncode") else "timeout"
                        result = dict(passed=0, failure=reason)
                    row = dict(field=field, bound=eb, values=x.size, codec=method, **result)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--qoz", type=Path)
    action.add_argument("--ablate", action="store_true")
    parser.set_defaults(backend="rust")
    args = parser.parse_args()
    if args.ablate:
        args.cache.mkdir(parents=True, exist_ok=True)
        ablate(args.cache, args.output)
    else:
        run(args)
