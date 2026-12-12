"""Factorial ablations of hier2 on the fixed grid benchmark.

Only sizes and hashes leave this script. Nonstandard payloads require the same
controls at decode time and must never be written as normal Névé files.
"""
import argparse
import csv
import hashlib
from itertools import product
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "exp"))
import grid_bench
from neve import array, backend, hier2, safe

# Remove continuity from the predictor independently of its contribution to
# the roughness estimate. Also test removing both, and removing roughness alone.
MODES = {
    "full": (True, True, 2),
    "pooled": (True, True, 0),
    "equal": (True, False, 2),
    "equal_pooled": (True, False, 0),
    "spatial": (False, True, 2),
    "spatial_pooled": (False, True, 0),
    "spatial_equal": (False, False, 2),
    "spatial_equal_pooled": (False, False, 0),
    "level_pass": (True, True, 1),
    "no_continuity": (False, True, 3),
}
SOURCES = (grid_bench.ocean, grid_bench.native, grid_bench.physics, grid_bench.convection)


def trial(x, mask, adjusted, mode):
    """Encode and independently decode one payload, checking the entire traversal."""
    src = np.where(mask, 0.0, x).astype(np.float64)
    buf = np.zeros(x.size * 9 + 1024, np.uint8)
    args = (adjusted, -1e308, 1e308, hier2._periodic(x.shape), hier2._stride(x.shape), *mode)
    n = hier2._run(src, mask, True, buf, *args)
    decoded = np.zeros(x.shape, np.float64)
    consumed = hier2._run(decoded, mask, False, buf[:n], *args)
    if consumed != n or not np.array_equal(src, decoded):
        raise ValueError("encoder and decoder disagree")
    y = decoded.astype(np.float32)
    y[mask != 0] = np.nan
    return buf[:n].tobytes(), y


def measure(x, eb, layout):
    """Hold layout, masks, header costs and the float32 margin fixed across variants."""
    reference = array.compress_array(x, eb, layout=layout, encoder="numba")
    _, layout, spans = array._parse(reference)
    sizes = dict.fromkeys(MODES, len(reference))
    worst = dict.fromkeys(MODES, 0.0)
    streams = {k: hashlib.sha256() for k in MODES}
    values = {k: hashlib.sha256() for k in MODES}
    for i, (start, size) in enumerate(spans):
        block = x if layout == "stack" else x[i:i+1]
        blob = reference[start:start+size]
        h, digest, (original, mb, exceptions, bounds) = safe._unpack(blob)
        if exceptions or bounds or h["m"] not in ("const", "hier2"):
            raise ValueError("expected uniform bounds and no exceptions")
        mask = np.ascontiguousarray(safe._mask_dec(mb, block.shape), dtype=np.uint8)
        if not np.array_equal(mask, np.isnan(block)):
            raise ValueError("invalid missing mask")
        for name, mode in MODES.items():
            if h["m"] == "const":
                payload, y = original, safe.decompress(blob)
            else:
                payload, y = trial(block, mask, h["eb"], mode)
            if name == "full" and (payload != original or safe._digest(y) != digest):
                raise ValueError("full experiment differs from production")
            if not np.array_equal(np.isnan(y), np.isnan(block)):
                raise ValueError("missing points changed")
            err = np.abs(y.astype(np.float64) - block)
            ratio = float(np.nanmax(err, initial=0)) / eb
            if not ratio <= 1:
                raise ValueError(f"{name} violated the pointwise bound: {ratio}")
            sizes[name] += len(payload) - len(original)
            worst[name] = max(worst[name], ratio)
            streams[name].update(len(payload).to_bytes(4, "little"))
            streams[name].update(payload)
            values[name].update(y.astype("<f4", copy=False).tobytes())
    for name, (tc, adaptive, _) in MODES.items():
        # Changing only the context must not change a single reconstruction.
        full_context = next(k for k, v in MODES.items() if v == (tc, adaptive, 2))
        if values[name].digest() != values[full_context].digest():
            raise ValueError("entropy context changed the decoded values")
    rows = [dict(mode=k, nbytes=sizes[k], worst_ratio=worst[k],
                 payload_sha256=streams[k].hexdigest(), decoded_sha256=values[k].hexdigest())
            for k in MODES]
    return layout, rows


def run_case(job):
    sample, field, x, eb, layout, selected, expected = job
    layout, rows = measure(x, eb, layout)
    if expected is not None and rows[0]["nbytes"] != expected:
        raise ValueError(f"baseline size mismatch for {sample} {field} {eb} {layout}")
    return [dict(sample=sample, field=field, bound=eb, layout=layout,
                 selected=int(selected), **r) for r in rows]


def cases(cache):
    with (ROOT/"results/grids.csv").open() as f:
        ref = {(r["sample"], r["field"], float(r["bound"]), r["codec"]): r
               for r in csv.DictReader(f) if r["codec"].startswith("hier2-")}
    for source in SOURCES:
        for sample, field, x, bounds in source(cache):
            for eb, layout in product(bounds, ("stack", "slices")):
                key = sample, field, eb
                selected = ref[*key, "hier2-auto"]["layout"] == layout
                expected = int(ref[*key, "hier2-"+layout]["nbytes"])
                yield sample, field, x, eb, layout, selected, expected


def validation_cases(cache):
    # Same sources, disjoint windows. Fix the layout chosen on the full codec.
    for sample, field, x, bounds in grid_bench.validation(cache):
        for eb in bounds:
            yield sample, field, x, eb, "auto", True, None


def summarize(path, rivals):
    """Compare paired outputs with layout frozen to hier2-auto."""
    best = {}
    auto = {}
    with Path(rivals).open() as f:
        for r in csv.DictReader(f):
            key = r["sample"], r["field"], float(r["bound"])
            if r["codec"] == "hier2-auto":
                auto[key] = (r["layout"], int(r["nbytes"]))
            elif not r["codec"].startswith("hier2-") and r["passed"] == "1":
                best[key] = min(best.get(key, float("inf")), int(r["nbytes"]))
    sizes = {}
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            if r["selected"] != "1":
                continue
            key = r["sample"], r["field"], float(r["bound"])
            layout, expected = auto[key]
            n = int(r["nbytes"])
            mode = r["mode"]
            if r["layout"] != layout or (mode == "full" and n != expected):
                raise ValueError(f"layout or size mismatch: {key}")
            case = sizes.setdefault(key, {})
            if mode in case or not 0 <= float(r["worst_ratio"]) <= 1:
                raise ValueError(f"duplicate or invalid result: {key}, {mode}")
            case[mode] = n
    if sizes.keys() != auto.keys() or any(case.keys() != MODES.keys() for case in sizes.values()):
        raise ValueError("incomplete ablation")
    groups = {
        "ocean": [k for k in sizes if not k[0].startswith(("well_", "convection"))],
        "mixing": [k for k in sizes if k[0].startswith("well_")],
        "convection": [k for k in sizes if k[0] == "convection"],
        "combined": list(sizes),
    }
    for label, keys in groups.items():
        if not keys:
            continue
        print(label, "cases", len(keys), "best competing bytes", sum(best[k] for k in keys))
        full = sum(sizes[k]["full"] for k in keys)
        for mode in MODES:
            total = sum(sizes[k][mode] for k in keys)
            wins = sum(sizes[k][mode] < best[k] for k in keys)
            print(f"{mode:22} {total:10} {total/full-1:+8.2%}  wins {wins}/{len(keys)}")


def init():
    backend.set_backend("numba")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--validation", action="store_true", help="use disjoint ocean and mixing windows")
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    init()
    # Compile once before spawning to avoid simultaneous numba compilation.
    measure(np.arange(120, dtype=np.float32).reshape(3, 5, 8), .1, "stack")
    with mp.get_context("spawn").Pool(args.workers, initializer=init) as pool:
        with args.output.open("w", newline="") as f:
            writer = None
            jobs = validation_cases(args.cache) if args.validation else cases(args.cache)
            for i, rows in enumerate(pool.imap(run_case, jobs), 1):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                if i % 6 == 0:
                    print(i, rows[0]["sample"], rows[0]["field"], flush=True)
                    f.flush()


if __name__ == "__main__":
    main()
