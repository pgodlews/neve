"""Paired read throughput for identically partitioned hier2 and SZ3 groups."""
import argparse
import hashlib
import multiprocessing as mp
from pathlib import Path
import tempfile
import time

import numpy as np

import independent as study
from grid_bench import codecs, neve
from neve import array, backend

METHODS = ("hier2", "sz3")


def prepare(cache, directory, fraction, groups):
    """Use the original whole-field limit for every consecutive group."""
    for i, (family, sample, field, x) in enumerate(study.fields(cache)):
        if not np.isfinite(x).all():
            raise ValueError("expected complete float32 inputs")
        eb = (float(x.max())-float(x.min()))*fraction
        data = neve.compress_array(x, eb, layout="split4", encoder="rust")
        _, _, spans = array._parse(data)
        if len(spans) != groups:
            raise ValueError("expected four independent groups")
        depth = (len(x)+groups-1)//groups
        y = neve.decompress_array(data, backend="rust", threads=groups)
        sz = codecs.BY_NAME["sz3"]
        decoded = []
        size = 0
        for j, (offset, length) in enumerate(spans):
            a = x[j*depth:(j+1)*depth]
            blob = data[offset:offset+length]
            packed, mask = sz.encode(a, eb)
            if mask:
                raise ValueError("unexpected missing mask")
            decoded.append(sz.decode([packed, mask], a.shape, eb))
            size += len(packed)
            path = directory/f"{i}-{j}"
            path.with_suffix(".hier2").write_bytes(blob)
            path.with_suffix(".sz3").write_bytes(packed)
        z = np.concatenate(decoded)
        errors = [np.max(np.abs(a.astype(float)-x)) for a in (y, z)]
        if not all(v <= eb for v in errors):
            raise ValueError(f"failed tolerance {family} {sample} {field} {fraction} {errors}")
        yield dict(family=family, sample=sample, field=field, fraction=fraction, bound=eb,
                   raw_bytes=x.nbytes, hier2_bytes=len(data), sz3_bytes=size,
                   hier2_error=errors[0], sz3_error=errors[1],
                   stream_sha256=hashlib.sha256(data).hexdigest(),
                   hier2_sha256=hashlib.sha256(y).hexdigest(), sz3_sha256=hashlib.sha256(z).hexdigest(),
                   shape="x".join(map(str, x.shape)))


def worker(directory, records, groups, index, barrier, pipe, repeats):
    from pysz import sz
    try:
        rs = backend.neve_rs()
        hier = []
        other = []
        for i, row in enumerate(records):
            t, h, w = map(int, row["shape"].split("x"))
            depth = (t+groups-1)//groups
            shape = (min(depth, t-index*depth), h, w)
            path = directory/f"{i}-{index}"
            blob = path.with_suffix(".hier2").read_bytes()
            hier.append((blob, [(0, len(blob))]))
            packed = path.with_suffix(".sz3").read_bytes()
            other.append((np.frombuffer(packed, np.uint8), shape))

        def decode_hier():
            return [rs.decode_blobs(blob, spans, threads=1)[0] for blob, spans in hier]

        def decode_sz():
            return [sz.decompress(data, np.float32, shape)[0] for data, shape in other]

        times = {}
        outputs = {}
        for run in range(-1, repeats):
            for k in ((1, 0) if run % 2 else (0, 1)):
                decode = (decode_hier, decode_sz)[k]
                barrier.wait(timeout=120)
                start = time.perf_counter_ns()
                arrays = decode()
                end = time.perf_counter_ns()
                if run >= 0:
                    times[run, k] = start, end
                if run == repeats-1:
                    outputs[k] = arrays
                del arrays
        pipe.send((times, outputs))
    except BaseException:
        barrier.abort()
        raise
    finally:
        pipe.close()


def measure(directory, records, groups, repeats):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(groups)
    readers, processes = [], []
    for index in range(groups):
        reader, writer = ctx.Pipe(duplex=False)
        p = ctx.Process(target=worker, args=(directory, records, groups, index, barrier, writer, repeats))
        p.start()
        writer.close()
        readers.append(reader)
        processes.append(p)
    try:
        runs = [reader.recv() for reader in readers]
    finally:
        for reader in readers:
            reader.close()
        for p in processes:
            p.join()
    if any(p.exitcode for p in processes):
        raise RuntimeError("worker failed")
    for k, method in enumerate(METHODS):
        for i, r in enumerate(records):
            y = np.concatenate([outputs[k][i] for _, outputs in runs])
            if hashlib.sha256(y).hexdigest() != r[method+"_sha256"]:
                raise ValueError("worker output changed")
        for run in range(repeats):
            intervals = [times[run, k] for times, _ in runs]
            yield dict(fraction=records[0]["fraction"], method=method, workers=groups, run=run,
                       raw_bytes=sum(r["raw_bytes"] for r in records),
                       stored_bytes=sum(r[method+"_bytes"] for r in records),
                       decode_ns=max(t[1] for t in intervals)-min(t[0] for t in intervals))


def main(cache, directory, output, repeats):
    cases, times = [], []
    for fraction in study.FRACTIONS:
        print(fraction, flush=True)
        rows = list(prepare(cache, directory, fraction, 4))
        cases.extend(rows)
        times.extend(measure(directory, rows, 4, repeats))
    study.write(cases, output/"group_control.csv")
    study.write(times, output/"group_times.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("use an even number of at least two repetitions")
    with tempfile.TemporaryDirectory() as temp:
        main(args.cache, Path(temp), args.output, args.repeats)
