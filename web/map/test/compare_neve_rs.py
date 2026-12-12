"""Decode the blobs headless.mjs fetched with the native decoder (neve_rs, the PyO3
bindings of neve-decode with C zstd) and compare with the wasm output, tile by tile
(SHA-256 of the float32 values) and at the sample points. Also times native decoding
per tile-day, single thread, for comparison with the wasm timings.

    python web/map/test/compare_neve_rs.py OUT_DIR [--repeat 5]
"""
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import neve_rs
import numpy as np

out = Path(sys.argv[1])
repeat = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 5
meta = json.loads((out / "tiles.json").read_text())
buf = (out / "blobs.bin").read_bytes()
spans = [tuple(s) for s in meta["spans"]]

arrs = neve_rs.decode_blobs(buf, spans, threads=1)
bad = 0
for t, a in zip(meta["tiles"], arrs):
    sha = hashlib.sha256(np.ascontiguousarray(a, "<f4").tobytes()).hexdigest()
    if sha != t["wasm_sha256"]:
        bad += 1
        print("MISMATCH tile", t["tile"])
print(f"{len(arrs) - bad}/{len(arrs)} tile-days bit-identical (wasm vs neve_rs {neve_rs.__version__})")

tiles = neve_rs.tiles()
for s in meta["samples"]:
    (y0, _), (x0, _) = tiles[s["tile"]]
    v = float(arrs[s["tile"]][s["hour"], s["row"] - y0, s["col"] - x0])
    same = v == s["value"] or (v != v and s["value"] is None)
    print(f"  {s['lat']},{s['lon']} h{s['hour']:02d}: neve_rs {v!r} wasm {s['value']!r} {'ok' if same else 'DIFF'}")
    bad += not same


def per_tile_ms(idx):
    best = []
    for i in idx:
        ts = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            neve_rs.decode_blobs(buf, [spans[i]], threads=1)
            ts.append((time.perf_counter() - t0) * 1e3)
        best.append(min(ts))
    return best


for name, idx in (("Europe", [t["tile"] for t in meta["tiles"] if t["eu"]]), ("globe", range(256))):
    nat = per_tile_ms(idx)
    print(f"native neve_rs, {name} ({len(nat)} tile-days): median {statistics.median(nat):.2f} ms, "
          f"mean {statistics.mean(nat):.2f} ms, sum {sum(nat):.0f} ms per tile-day pass (min of {repeat})")
t0 = time.perf_counter()
neve_rs.decode_blobs(buf, spans, threads=None)
print(f"native neve_rs, globe day, all {neve_rs.default_threads()} threads: {(time.perf_counter() - t0) * 1e3:.0f} ms")
sys.exit(1 if bad else 0)
