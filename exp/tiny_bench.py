"""Train on the original spatial volumes, then compare predictors on TC18."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median
import time

import numpy as np

from tiny_predictor import KEYS, WIDTH, BLOCK_WIDTH, make_kernel, replay, tabulate
from cube_bench import prepare, validation_volumes, volumes
from neve import safe, surface_bounds

TRACE = make_kernel("trace")
STOCK = make_kernel("hier2")
EQUAL = make_kernel("equal")
LIVE = make_kernel("network")
TABLE = make_kernel("table")
BLOCK = make_kernel("block")
STUDENT = make_kernel("student")


def inputs():
    k = np.arange(KEYS)
    li, bucket = np.divmod(k//4, 10)
    level, axis = np.divmod(li, 3)
    return np.column_stack((np.ones(KEYS), level/3., bucket/9., axis == 0, axis == 1,
                            (k & 2) > 0, (k & 1) > 0))


def fit(moments, steps=1500):
    """Full-batch Adam on the weighted squared error, grouped by decoder key."""
    ll, lt, tt, lr, tr = moments.T
    gram = np.stack([ll, lt, lt, tt], axis=1).reshape(KEYS, 2, 2)
    rhs = np.column_stack((lr, tr))
    # One unit of ridge stabilises rarely visited contexts.
    gram += np.eye(2)
    linear = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0].copy()
    return learn(inputs(), gram, rhs, (ll+tt).sum(), WIDTH, steps), linear


def distil():
    # Synthetic errors only. The three normalised errors sum to one.
    ratios = np.random.default_rng(13).dirichlet(np.ones(3), size=2048)
    target = ratios**-2
    target /= target.sum(axis=1, keepdims=True)
    features = np.zeros((len(ratios), 7))
    features[:, 0] = 1.
    features[:, 1:3] = ratios[:, 1:]
    gram = np.broadcast_to(np.eye(2), (len(ratios), 2, 2))
    return learn(features, gram, target[:, 1:], len(ratios), BLOCK_WIDTH, 2500)


def learn(features, gram, rhs, normalizer, width, steps):
    w = np.random.default_rng(431).normal(scale=.2, size=(width+1, 9))
    w[-1] = 0.
    w[:width, 0] = .3
    m, v = np.zeros_like(w), np.zeros_like(w)
    for step in range(1, steps+1):
        h = np.maximum(0., features @ w[:width, :7].T)
        y = h @ w[:width, 7:] + w[width, :2]
        dy = (np.einsum("kij,kj->ki", gram, y) - rhs) / normalizer
        grad = np.zeros_like(w)
        grad[:width, 7:] = h.T @ dy
        grad[width, :2] = dy.sum(axis=0)
        grad[:width, :7] = ((dy @ w[:width, 7:].T)*(h > 0)).T @ features
        m = .9*m + .1*grad
        v = .999*v + .001*grad**2
        w -= .01*(m/(1-.9**step)) / (np.sqrt(v/(1-.999**step)) + 1e-8)
    return w


def trace(x, effective, local, original, mask, buf, moments):
    contexts = np.empty(x.size, np.uint8)
    residuals = np.empty(x.size, np.int64)
    src = x.astype(float, order="C")
    n = TRACE(src, mask, True, buf, effective, local, np.empty((1, 1)), moments, contexts, residuals)
    if buf[:n].tobytes() != original:
        raise ValueError("traced control differs from production")
    return contexts, residuals


def train(cache):
    moments = np.zeros((KEYS, 5))
    for sample, field, x, coarse, fine, _ in volumes(cache):
        if sample == "nickel":
            continue
        print("train", field, flush=True)
        for eb in (coarse, fine):
            effective, local, _, original, _, _ = prepare(x, eb, None)
            trace(x, effective, local, original, np.zeros(x.shape, np.uint8),
                  np.empty(x.size*256+16, np.uint8), moments)
    return fit(moments)


def measure(x, eb, limits, w, linear, repeats):
    effective, local, expected, original, digest, overhead = prepare(x, eb, limits)
    mask = np.zeros(x.shape, np.uint8)
    buf = np.empty(x.size*256+16, np.uint8)
    contexts, residuals = trace(x, effective, local, original, mask, buf, np.zeros((KEYS, 5)))
    replayed = np.empty_like(residuals)
    decoded = np.empty(x.shape, np.float64)
    unused = np.empty((0, 5)), np.empty(0, np.uint8), np.empty(0, np.int64)
    jobs = [("hier2", STOCK, w)]
    if linear is None:
        jobs.extend([("block", BLOCK, w), ("student", STUDENT, w)])
    else:
        jobs.extend([("equal", EQUAL, w), ("regression", TABLE, linear),
                     ("network", LIVE, w), ("lookup", TABLE, tabulate(w))])
    rows, payloads = {}, {}
    for name, kernel, weights in jobs:
        src = x.astype(float, order="C")
        args = effective, local, weights, *unused
        n = kernel(src, mask, True, buf, *args)
        coded = payloads[name] = buf[:n].copy()
        decoded.fill(np.nan)
        if kernel(decoded, mask, False, coded, *args) != n or not np.array_equal(decoded, src):
            raise ValueError(f"{name} diverged")
        y = decoded.astype("f")
        if name == "hier2" and (coded.tobytes() != original or safe._digest(y) != digest):
            raise ValueError("control mismatch")
        err = y.astype(float) - x
        ratio = float(np.max(np.abs(err)/expected))
        if not ratio <= 1:
            raise ValueError(f"{name} exceeded its bound")
        rows[name] = dict(mode=name, raw_bytes=x.nbytes, nbytes=overhead+n, worst_ratio=ratio,
                          rmse=np.sqrt(np.mean(err*err)), stream_sha256=hashlib.sha256(coded).hexdigest(),
                          decoded_sha256=hashlib.sha256(y).hexdigest())
    if linear is not None and not np.array_equal(payloads["network"], payloads["lookup"]):
        raise ValueError("online and tabulated streams differ")
    if linear is not None and rows["network"]["decoded_sha256"] != rows["lookup"]["decoded_sha256"]:
        raise ValueError("online and tabulated reconstructions differ")
    jobs.append(("range", None, None))
    times = {name: [] for name, _, _ in jobs}
    for r in range(-1, repeats):
        j = r % len(jobs)
        for name, kernel, weights in jobs[j:] + jobs[:j]:
            if name == "range":
                coded = payloads["hier2"]
                start = time.perf_counter_ns()
                n = replay(coded, contexts, replayed)
                elapsed = time.perf_counter_ns()-start
                if n != len(coded) or not np.array_equal(replayed, residuals):
                    raise ValueError("residual replay differs")
            else:
                coded = payloads[name]
                decoded.fill(0.)
                start = time.perf_counter_ns()
                n = kernel(decoded, mask, False, coded, effective, local, weights, *unused)
                elapsed = time.perf_counter_ns()-start
                if n != len(coded) or hashlib.sha256(decoded.astype("f")).hexdigest() != rows[name]["decoded_sha256"]:
                    raise ValueError("decode changed")
            if r >= 0:
                times[name].append(elapsed)
    for name, row in rows.items():
        yield dict(**row, repeats=repeats, decode_ns=median(times[name]),
                   range_replay_ns=median(times["range"]) if name == "hier2" else "")


def run(cache, output, repeats, blocks=False):
    w, linear = (distil(), None) if blocks else train(cache)
    with output.open("w", newline="") as f:
        writer = None
        for source in (validation_volumes, volumes):
            for sample, field, x, coarse, fine, spacing in source(cache):
                if sample == "nickel":
                    continue
                region = surface_bounds(x, coarse=coarse, fine=fine, spacing=spacing)
                for target, eb, limits in [("coarse", coarse, None), ("fine", fine, None),
                                           ("mapped", coarse, region)]:
                    print(field, target, flush=True)
                    for result in measure(x, eb, limits, w, linear, repeats):
                        row = dict(sample=sample, field=field, target=target, **result)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--blocks", action="store_true", help="refresh adaptive weights every eight values")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeat count required")
    args.cache.mkdir(parents=True, exist_ok=True)
    run(args.cache, args.output, args.repeats, args.blocks)
