"""Whole and indexed reads of independent first-axis groups at 0.1% of range."""
import argparse
import hashlib
from pathlib import Path
import statistics
import time

import numpy as np

import independent as study
import transfer
import neve


def fields(cache):
    yield from study.fields(cache)
    for family in ("roms", "f3"):
        for source, sample, field, x, _ in transfer.fields(cache, family):
            yield source, sample, field, x


def trials(cache, repeats):
    for source, sample, field, x in fields(cache):
        print(source, sample, field, flush=True)
        eb = (float(np.nanmax(x))-float(np.nanmin(x)))*.001
        mid = len(x)//2
        runs = []
        for layout, workers in (("auto", 8), ("split2", 2), ("split4", 4),
                                ("split8", 8), ("slices", 8)):
            blob = neve.compress_array(x, eb, encoder="rust", layout=layout)
            info = neve.array_info(blob)
            y = neve.decompress_array(blob, backend="rust")
            err = np.nanmax(np.abs(y.astype(float)-x))
            if not np.array_equal(np.isnan(x), np.isnan(y)) or not err <= eb:
                raise ValueError("invalid reconstruction")
            for threads in sorted({1, workers}):
                row = dict(source=source, sample=sample, field=field, layout=layout,
                           selected=info["layout"], planes=len(x), blobs=info["blobs"],
                           threads=threads, bound=eb, max_error=err, raw_bytes=x.nbytes,
                           nbytes=len(blob), stream_sha256=hashlib.sha256(blob).hexdigest(),
                           repeats=repeats)
                runs.append((row, blob, y, [], []))
        # Rotate the first configuration, warm each path, verify outside the timer.
        for i in range(-1, repeats):
            j = i % len(runs)
            for row, blob, y, whole, single in runs[j:]+runs[:j]:
                for index, expected, durations in ((None, y, whole), (mid, y[mid], single)):
                    start = time.perf_counter_ns()
                    out = neve.decompress_array(blob, index=index, backend="rust", threads=row["threads"])
                    elapsed = time.perf_counter_ns()-start
                    if i >= 0:
                        durations.append(elapsed)
                    if out.tobytes() != expected.tobytes():
                        raise ValueError("indexed or concurrent output changed")
                    del out
        for row, _, _, whole, single in runs:
            yield dict(row, decode_ns=statistics.median(whole), plane_ns=statistics.median(single))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    study.write(trials(args.cache, args.repeats), args.output)
