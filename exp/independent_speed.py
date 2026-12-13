"""Matched CPU budgets for the independent grid study, with no disk I/O in timers."""
import argparse
import hashlib
import multiprocessing as mp
from pathlib import Path
import resource
import sys
import time

import numpy as np

import independent as study
from grid_bench import codecs, neve

METHODS = ("hier2-auto", "hier2-balanced", "hier2-slices", "sz3", "sz3-2d", "zfp")
TASKS = ("write", "read", "plane")


def functions(name, x):
    eb = (float(np.max(x))-float(np.min(x)))*.001
    i = len(x)//2
    if not np.isfinite(x).all():
        raise ValueError("expected complete fields")
    if name.startswith("hier2-"):
        def encode():
            return neve.compress_array(x, eb, layout=name[6:], encoder="rust", threads=1)

        stream = encode()
        indexed = neve.array_info(stream)["layout"] == "slices"

        def decode():
            return neve.decompress_array(stream, backend="rust", threads=1)

        def plane():
            return neve.decompress_array(stream, backend="rust", index=i, threads=1)

        size = len(stream)
    else:
        codec = codecs.BY_NAME[name]

        def encode():
            return codec.encode(x, eb)

        stream = encode()
        size = sum(map(len, stream))
        indexed = name == "sz3-2d"

        def decode():
            y = codec.decode(stream, x.shape, eb)
            y[codecs.mask_decode(stream[-1], x.shape).astype(bool)] = np.nan
            return y

        def plane():
            if not indexed:
                return decode()[i]
            from pysz import sz
            # Tuple of independent plane streams held in memory. All masks empty.
            if stream[-1]:
                raise ValueError("expected empty mask")
            return sz.decompress(np.frombuffer(stream[i], np.uint8), np.float32, x.shape[1:])[0]
    return (encode, decode, plane), eb, indexed, size


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024)


def run_worker(worker, name, paths, repeats, barrier, conn):
    try:
        arrays = [np.load(p, allow_pickle=False) for p in paths]
        initial = rss()
        cases = [functions(name, x) for x in arrays]
        timings = {}
        for rep in range(-1, repeats):
            for offset in range(3):
                index = (offset+rep) % 3
                jobs = [funcs[index] for funcs, *_ in cases]
                barrier.wait(timeout=120)
                start = time.perf_counter_ns()
                for job in jobs:
                    job()
                end = time.perf_counter_ns()
                timings[rep, index] = (start, end)
        peak = rss()
        digests = []
        for x, ((_, decode, plane), eb, _, _) in zip(arrays, cases, strict=True):
            y = decode()
            if not study.metrics(x, y, eb)["passed"] or not np.array_equal(plane(), y[len(x)//2]):
                raise ValueError("output verification failed")
            digests.append(hashlib.sha256(y).hexdigest())
        counts = (sum(x.nbytes for x in arrays), sum(c[3] for c in cases), sum(c[2] for c in cases))
        conn.send((worker, timings, initial, peak, digests, counts))
    except BaseException:
        barrier.abort()
        raise
    finally:
        conn.close()


def measure(paths, name, n, repeats):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(n)
    processes, readers = [], []
    for i in range(n):
        reader, writer = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=run_worker, args=(i, name, paths[i::n], repeats, barrier, writer))
        proc.start()
        writer.close()
        processes.append(proc)
        readers.append(reader)
    try:
        rows = [r.recv() for r in readers]
    finally:
        for r in readers:
            r.close()
        for proc in processes:
            proc.join()
    if any(p.exitcode != 0 for p in processes):
        raise RuntimeError("failed worker")
    hashes = {p: h for i, _, _, _, values, _ in rows
              for p, h in zip(paths[i::n], values, strict=True)}
    digest = hashlib.sha256("".join(hashes[p] for p in paths).encode()).hexdigest()
    raw, stored, indexed = np.sum([r[-1] for r in rows], axis=0)
    for rep in range(repeats):
        times = {}
        for idx, task in enumerate(TASKS):
            periods = [r[1][rep, idx] for r in rows]
            times[task+"_ns"] = max(t[1] for t in periods)-min(t[0] for t in periods)
        yield dict(codec=name, workers=n, repeat=rep+1, raw_bytes=raw, stored_bytes=stored,
                   indexed=indexed, **times, max_worker_rss=max(r[3] for r in rows),
                   sum_worker_peaks=sum(r[3] for r in rows), sum_initial_peaks=sum(r[2] for r in rows),
                   decoded_sha256=digest)


def benchmark(cache, directory, repeats):
    import numcodecs
    numcodecs.blosc.set_nthreads(1)
    paths = []
    for f, sample, field, x in study.fields(cache):
        p = directory/f"{f}-{sample}-{field}.npy"
        np.save(p, x)
        paths.append(p)
    for i, name in enumerate(METHODS):
        expected = None
        for n in ((1, 4) if i % 2 == 0 else (4, 1)):
            print(name, n, flush=True)
            for row in measure(paths, name, n, repeats):
                key = row["decoded_sha256"], row["stored_bytes"]
                if expected is not None and key != expected:
                    raise ValueError("mismatched reconstruction or size")
                expected = key
                yield row


if __name__ == "__main__":
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        study.write(benchmark(args.cache, Path(d), args.repeats), args.output)
