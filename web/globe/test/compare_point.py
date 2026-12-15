"""Compare the point series point_series.mjs decoded with the Python reader.

    python web/globe/test/compare_point.py OUT_DIR [--local DIR]

For each of the eight ERA5-Land soil variables reads `CloudPack(...)[:, row, col]` for
the month and compares it, bit for bit, with point_month.f32 and (its hours of the
day) with point_day.f32. Packs are read from Hugging Face
(`hf://datasets/<repo>/<path>`, which needs access to the repository) or, with
--local, from a copy of the repository's files under DIR.
"""
import json
import sys
from pathlib import Path

import numpy as np

from neve.cloudpack import CloudPack

out = Path(sys.argv[1])
meta = json.loads((out / "point.json").read_text())
local = Path(sys.argv[sys.argv.index("--local") + 1]) if "--local" in sys.argv else None
n, hours, day = len(meta["vars"]), meta["hours"], meta["day"]
mine_day = np.fromfile(out / "point_day.f32", "<f4").reshape(n, 24)
mine_month = np.fromfile(out / "point_month.f32", "<f4").reshape(n, hours)
bad = 0
for i, v in enumerate(meta["vars"]):
    path = meta["paths"][v]
    with CloudPack(str(local / path) if local else f"hf://datasets/{meta['repo']}/{path}") as pack:
        ref = np.ascontiguousarray(pack[:, meta["row"], meta["col"]], "<f4")
    ok_m = ref.shape == mine_month[i].shape and np.array_equal(ref.view("<u4"), mine_month[i].view("<u4"))
    ok_d = np.array_equal(ref[day * 24:day * 24 + 24].view("<u4"), mine_day[i].view("<u4"))
    print(f"{'ok  ' if ok_m and ok_d else 'DIFF'} {v} ({meta['profiles'][v]}) at row {meta['row']}, column {meta['col']}: "
          f"month ({hours} hours) {'bit-identical' if ok_m else 'NOT identical'}, "
          f"day {day + 1} ({'bit-identical' if ok_d else 'NOT identical'}); "
          f"range {np.nanmin(ref):.4f} .. {np.nanmax(ref):.4f}")
    bad += not (ok_m and ok_d)
sys.exit(1 if bad else 0)
