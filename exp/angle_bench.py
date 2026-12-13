"""Use a shared spatial error map to limit the angle of each spectrum."""
import argparse
import csv
from pathlib import Path

import numpy as np

from spectral_bench import angles, scenes
from neve import array, precision, safe


def roundtrip(x, limits, degrees, cap, levels, factor):
    # The factor sweep tests relaxed bounds. An actual angle check is
    # essential for every such stream, including the uniform controls.
    if levels == 1:
        eb = min(cap, factor*float(limits.min()))
        local = None
    else:
        local = (precision.spectral_bounds(x, degrees=degrees, cap=cap, levels=levels)
                 if factor == 1 else precision._palette(np.minimum(cap, limits*factor), levels))
        eb = float(local.max())
    blob = array.compress_array(x, eb, ebmap=local, layout="stack", encoder="rust")
    y = array.decompress_array(blob, backend="rust")
    if not np.isfinite(y).all():
        raise ValueError("invalid reconstruction")
    max_err = np.max(np.abs(x.astype(float)-y), axis=0)
    if not np.all(max_err <= (eb if local is None else local)):
        raise ValueError("local intensity error exceeded")
    angle = angles(x, y)
    passed = angle.size == limits.size and angle.max() <= degrees
    if factor == 1 and not passed:
        raise ValueError("conservative map failed the angular check")
    _, _, [(offset, n)] = array._parse(blob)
    map_bytes = len(safe._unpack(blob[offset:offset+n])[2][3])
    result = dict(levels=levels, factor=factor, min_eb=eb if local is None else local.min(),
                  max_eb=eb, nbytes=len(blob), map_bytes=map_bytes, max_error=max_err.max(),
                  mean_deg=angle.mean(), max_deg=angle.max(), passed=int(passed))
    return y, result


def run(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    degrees, cap = 1., 128.
    with output.open("w", newline="") as f:
        writer = None
        for field, x, _ in scenes(cache):
            limits = precision._spectral_limits(x, degrees, cap)
            for levels in (1, 4, 16, 64):
                factors = (1., 1.25, 1.5, 1.75, 2., 2.5, 3.) if levels in (1, 16) else (1.,)
                for factor in factors:
                    print(field, levels, factor, flush=True)
                    _, result = roundtrip(x, limits, degrees, cap, levels, factor)
                    row = dict(field=field, degrees=degrees, cap=cap, **result)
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
