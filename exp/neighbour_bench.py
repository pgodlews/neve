"""Compare face-only and full neighbourhoods on the same scalar volumes."""
import argparse
import csv
import pathlib
import time
from unittest.mock import patch

from volume_bench import volumes
import neve
import numpy as np


def run(cache, output):
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["field", "neighbours", "values", "protected", "changed", "nbytes",
                         "score_ms", "worst_ratio", "reference_rmse", "surface_recall"])
        for sample, field, x, coarse, fine, spacing in volumes(cache):
            if sample == "nickel":
                continue
            if sample == "sphere":
                z, y, col = np.ogrid[-48:48, -48:48, -48:48]
                reference = np.abs(np.sqrt(z*z+y*y+col*col) - 30) <= 1
            else:
                # Same evaluation region for both maps, from central differences.
                g = np.sqrt(sum(d*d for d in np.gradient(x.astype(float), *spacing)))
                reference = g >= np.quantile(g, 0.9)
            for count in (6, 26):
                timings = []
                for _ in range(4):
                    t = time.perf_counter()
                    limits = neve.surface_bounds(x, coarse=coarse, fine=fine, spacing=spacing,
                                                 neighbours=count)
                    timings.append(time.perf_counter() - t)
                chosen = limits == fine
                if count == 6:
                    faces = chosen
                b = neve.compress_array(x, coarse, ebmap=limits, layout="stack")
                error = neve.decompress_array(b).astype(float) - x
                ratio = np.max(np.abs(error)/limits)
                if not ratio <= 1:
                    raise ValueError("bound exceeded")
                writer.writerow([field, count, x.size, chosen.sum(), (chosen != faces).sum(), len(b),
                                 1000*np.median(timings[1:]), ratio, np.sqrt(np.mean(error[reference]**2)),
                                 chosen[reference].mean()])
                f.flush()


def speed(cache, output):
    """Alternate the native scan and the fallback in otherwise identical calls."""
    rs = neve.backend.neve_rs()
    if not hasattr(rs, "_surface_change"):
        raise RuntimeError("build the Rust extension with volume scoring")
    variants = [("numpy", None), ("rust", rs._surface_change)]
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["field", "neighbours", "operation", "implementation", "repeats", "median_ns"])
        for sample, field, x, coarse, fine, spacing in volumes(cache):
            if sample == "nickel":
                continue
            assert x.dtype == np.float32 and x.flags.c_contiguous and x.flags.aligned
            for count in (6, 26):
                for fn, opts in [(neve.surface_change, {}),
                                 (neve.surface_bounds, dict(coarse=coarse, fine=fine))]:
                    times = {key: [] for key, _ in variants}
                    reference = None
                    for r in range(11):
                        for name, scan in (variants if r % 2 == 0 else variants[::-1]):
                            with patch.object(rs, "_surface_change", scan):
                                start = time.perf_counter_ns()
                                result = fn(x, spacing=spacing, neighbours=count, **opts)
                                elapsed = time.perf_counter_ns() - start
                            if reference is None:
                                reference = result
                            if not np.array_equal(reference.view("u8"), result.view("u8")):
                                raise ValueError(f"mismatch for {field} {count} {fn.__name__}")
                            if r:
                                times[name].append(elapsed)
                            del result
                    for key, values in times.items():
                        writer.writerow([field, count, fn.__name__, key, len(values), np.median(values)])
                    f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--speed", action="store_true", help="compare native and NumPy scoring")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    (speed if args.speed else run)(args.cache, args.output)
