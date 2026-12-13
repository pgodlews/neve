"""Compare hier2 with two cube-centre traversals, with and without diagonal prediction."""
import argparse
import csv
import gzip
import hashlib
import pathlib
import statistics
import time

import numpy as np

import cube_predictor as cube
from neve import array, safe, surface_bounds
from grid_bench import fetch
from volume_bench import volumes


def prepare(x, eb, limits):
    if x.dtype != np.float32 or x.ndim != 3 or not np.isfinite(x).all() or x.shape[2] == 1440:
        raise ValueError("requires finite float32 volumes without periodic columns")
    reference = array.compress_array(x, eb, layout="stack", ebmap=limits, encoder="numba")
    _, _, [(start, size)] = array._parse(reference)
    header, digest, (original, mask, exceptions, bounds) = safe._unpack(reference[start:start+size])
    if mask or exceptions or header["m"] not in ("hier2", "varbound") or header["r"]:
        raise ValueError("expected nonconstant fields without masks, rules or exceptions")
    effective = header["eb"]
    decoded_map = safe._ebmap_dec(bounds, x.shape)
    local = np.broadcast_to(effective if decoded_map is None else decoded_map, x.shape).copy(order="C")
    expected = eb if limits is None else np.minimum(limits, eb)
    return effective, local, expected, original, digest, len(reference)-len(original)


def measure(x, eb, limits, repeats=9):
    """Round-trip raw experimental streams with all side information held fixed."""
    effective, local, expected, original, digest, overhead = prepare(x, eb, limits)
    mask = np.zeros(x.shape, np.uint8)
    jobs = [("hier2", cube._run, (effective, local, 0, 0))]
    for order, kind in enumerate(cube.TRAVERSALS[1:], 1):
        for k, name in enumerate(cube.PREDICTORS):
            jobs.append((kind + "_" + name, cube._run, (effective, local, order, k)))

    # A signed residual has at most 128 binary decisions. Clamped probabilities
    # need at most two refill bytes each. Reserve virtual space for the worst case.
    buf = np.zeros(x.size * 256 + 16, np.uint8)
    payloads = {}
    decoded = np.empty(x.shape, np.float64)
    rows = {}
    for name, kernel, args in jobs:
        src = x.astype(np.float64, order="C")
        n = kernel(src, mask, True, buf, *args)
        coded = payloads[name] = buf[:n].copy()
        # Poison all future points. Reading even one before it is reconstructed
        # will typically propagate a NaN or break exact agreement.
        decoded.fill(np.nan)
        consumed = kernel(decoded, mask, False, coded, *args)
        if n != consumed or not np.array_equal(src, decoded):
            raise ValueError(f"{name} encoder/decoder divergence")
        y = decoded.astype(np.float32)
        if name == "hier2" and (coded.tobytes() != original or safe._digest(y) != digest):
            raise ValueError("control differs from production")
        err = y.astype(float) - x
        ratio = float(np.max(np.abs(err) / expected))
        if not ratio <= 1:
            raise ValueError(f"{name} exceeded its bound")
        rows[name] = dict(mode=name, raw_bytes=x.nbytes, overhead=overhead, nbytes=overhead+n,
                          worst_ratio=ratio, rmse=np.sqrt(np.mean(err*err)),
                          stream_sha256=hashlib.sha256(coded).hexdigest(),
                          decoded_sha256=hashlib.sha256(y).hexdigest())
    times = {name: [] for name in rows}
    for j in range(repeats):
        offset = j % len(jobs)
        for name, kernel, args in jobs[offset:] + jobs[:offset]:
            coded = payloads[name]
            decoded.fill(0)
            begin = time.perf_counter_ns()
            n = kernel(decoded, mask, False, coded, *args)
            elapsed = time.perf_counter_ns() - begin
            if n != len(coded) or hashlib.sha256(decoded.astype(np.float32)).hexdigest() != rows[name]["decoded_sha256"]:
                raise ValueError("repeated decode differs")
            times[name].append(elapsed)
    for name, row in rows.items():
        yield dict(**row, repeats=repeats, decode_ns=statistics.median(times[name]))


def validation_volumes(cache):
    """Central 128-cubes of CT data and full 64-cubes of simulations."""
    base = "https://tc18.org/DataSets/3D_greyscale/"
    for name, shape in [("engine", (128, 256, 256)), ("bonsai", (256, 256, 256)),
                        ("fuel", (64, 64, 64)), ("neghip", (64, 64, 64))]:
        filename = name + ".raw.gz"
        with gzip.open(fetch(cache, filename, base + filename), "rb") as f:
            x = np.frombuffer(f.read(), np.uint8).reshape(shape)
        crop = tuple(slice(max(0, n//2-64), n//2+64) for n in shape)
        yield "tc18", name, x[crop].astype("f"), 4, 1, (1, 1, 1)


def run(cache, output, repeats, validation=False):
    source = validation_volumes if validation else volumes
    with output.open("w", newline="") as f:
        writer = None
        for sample, field, x, coarse, fine, spacing in source(cache):
            if sample == "nickel":
                continue  # time sequence
            envelope = surface_bounds(x, coarse=coarse, fine=fine, spacing=spacing)
            for target, eb, limits in [("coarse", coarse, None), ("fine", fine, None),
                                       ("mapped", coarse, envelope)]:
                print(field, target, flush=True)
                for measured in measure(x, eb, limits, repeats):
                    row = dict(sample=sample, field=field, target=target, **measured)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--validation", action="store_true", help="use the separate TC18 volumes")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    args.cache.mkdir(parents=True, exist_ok=True)
    run(args.cache, args.output, args.repeats, args.validation)
