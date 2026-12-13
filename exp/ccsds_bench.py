"""Pinned CCSDS 123 implementation on the existing imaging spectroscopy crops."""
import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

from spectral_bench import angles, scenes
from neve import precision

CODERS = ("sample_adaptive", "hybrid", "block_adaptive")
FACTORS = (1., 1.25, 1.5, 1.75, 2., 2.5, 3.)


def bits_needed(x, signed):
    """Minimum signed or unsigned integer width, with a sign bit if needed."""
    lo, hi = int(x.min()), int(x.max())
    if signed:
        return max(2, 1 + max(hi, -1-lo).bit_length())
    if lo < 0:
        raise ValueError("negative unsigned sample")
    return max(2, hi.bit_length())


def settings(x, signed):
    # Fixed absolute tolerances from the previous general-purpose comparison.
    for bound, bits, bands, coder in product((1, 16, 128), (16, bits_needed(x, signed)), (3, 8), CODERS):
        yield "absolute", 1., bound, 0, bits, bands, coder

    # Match the seven multipliers of the angular study. Relative error is
    # based on the predicted sample. Accept only verified decoded outputs.
    floor = float(precision._spectral_limits(x, 1., 128.).min())
    for coder, factor in product(("sample_adaptive", "hybrid"), FACTORS):
        bound = int(min(128., factor*floor))
        relative = int(65536*np.sin(np.deg2rad(1.))*factor)
        yield "uniform", factor, bound, 0, 16, 3, coder
        yield "relative", factor, 128, relative, 16, 3, coder


def roundtrip(x, signed, bound, relative, bits, bands, coder):
    from ccsds import CCSDS123

    codec = CCSDS123.from_image(x, signed=signed, dynamic_range=bits,
                                num_prediction_bands=bands, entropy_coder=coder,
                                absolute_error_limit=bound, relative_error_limit=relative)
    encoded = codec.encode(x)
    data = encoded["bitstream"]
    y = CCSDS123.decompress_bytes(data)
    if y.shape != x.shape or not np.array_equal(y, encoded["reconstruction"]):
        raise ValueError("standalone decode differs from encoder")
    if not np.all(np.abs(y.astype(float)-x) <= bound):
        raise ValueError("absolute error bound exceeded")
    return data, y


def measure(x, signed, task, factor, bound, relative, bits, bands, coder):
    data, y = roundtrip(x, signed, bound, relative, bits, bands, coder)
    err = y.astype(float)-x
    angle = angles(x, y)
    valid = angle.size == x.shape[1]*x.shape[2] and angle.max() <= 1.
    return dict(task=task, factor=factor, bound=bound, relative=relative, bits=bits,
                bands=bands, coder=coder, nbytes=len(data), max_error=np.max(np.abs(err)),
                rmse=np.sqrt(np.mean(err**2)), mean_deg=angle.mean(), max_deg=angle.max(),
                angle_ok=int(valid), stream_sha256=hashlib.sha256(data).hexdigest(),
                decoded_sha256=hashlib.sha256(y.astype("<i4")).hexdigest())


def run(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = None
        for field, x, signed in scenes(cache):
            for opts in settings(x, signed):
                print(field, *opts, flush=True)
                row = dict(field=field, **measure(x, signed, *opts))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
