"""Experimental predictors must preserve causal decoding and local tolerances."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exp"))
pytest.importorskip("h5py")
pytest.importorskip("numcodecs")
import tiny_bench as bench
import tiny_predictor as tiny


def test_precomputed_network():
    rng = np.random.default_rng(43)
    weights = rng.normal(size=(tiny.WIDTH+1, 9))
    h = np.maximum(0., bench.inputs() @ weights[:-1, :7].T)
    expected = h @ weights[:-1, 7:] + weights[-1, :2]
    np.testing.assert_allclose(tiny.tabulate(weights), expected, atol=1e-14)


def test_student_blends_are_bounded():
    weights = bench.distil()
    inputs = np.random.default_rng(9).dirichlet(np.ones(3), size=400)
    target = inputs**-2
    target /= target.sum(axis=1, keepdims=True)
    pred = np.array([tiny._block_weights(weights, *e) for e in inputs])
    assert np.all(pred >= 0)
    assert np.all(pred.sum(axis=1) <= 1)
    assert np.mean((pred - target[:, 1:])**2) < np.mean((1/3 - target[:, 1:])**2)


@pytest.mark.parametrize("shape", [(1, 3, 17), (11, 13, 15), (17, 18, 19)])
def test_tiny_roundtrip(shape):
    rng = np.random.default_rng(82)
    x = rng.normal(size=shape).astype("f")
    limits = rng.choice([.01, .1], size=shape)
    effective, local, _, original, _, _ = bench.prepare(x, .1, limits)
    moments = np.zeros((tiny.KEYS, 5))
    bench.trace(x, effective, local, original, np.zeros(shape, np.uint8),
                np.empty(256*x.size+16, np.uint8), moments)
    for args in (bench.fit(moments, steps=5), (np.ones((tiny.BLOCK_WIDTH+1, 9))*.1, None)):
        rows = list(bench.measure(x, .1, limits, *args, repeats=1))
        assert len(rows) == (5 if args[1] is not None else 3)
        assert all(0 <= r["worst_ratio"] <= 1 for r in rows)


def read(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("file,modes", [
    ("tiny.csv", {"hier2", "equal", "regression", "network", "lookup"}),
    ("tiny_blocks.csv", {"hier2", "block", "student"}),
])
def test_benchmark_control(file, modes):
    def case(r):
        return r["sample"], r["field"], r["target"]

    ref = {case(r): r for f in ("cube.csv", "cube_validation.csv")
           for r in read(f) if r["mode"] == "hier2"}
    rows = read(file)
    assert len(ref) == 24
    assert len(rows) == len(ref)*len(modes)
    for key, base in ref.items():
        group = {r["mode"]: r for r in rows if case(r) == key}
        assert set(group) == modes
        for col in ("nbytes", "stream_sha256", "decoded_sha256"):
            assert group["hier2"][col] == base[col]
            if "lookup" in modes:
                assert group["network"][col] == group["lookup"][col]
        assert float(group["hier2"]["range_replay_ns"]) > 0
        assert all(0 <= float(r["worst_ratio"]) <= 1 for r in group.values())
