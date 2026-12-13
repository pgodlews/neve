"""Causality, coverage and fixed-control checks for the cube experiment."""
import csv
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exp"))
import cube_predictor as cube


def test_shell_weights():
    # Prove each of the 26 offsets enters the fixed candidate exactly once.
    for offset in np.ndindex(3, 3, 3):
        x = np.zeros((3, 3, 3))
        x[offset] = 1
        args = x.ravel(), 13, 9, 3, 1
        f = cube._faces(*args)
        n = sum(abs(v - 1) for v in offset)
        assert f == (1/6 if n == 1 else 0)
        assert f + cube._correction(*args, f) == (0, 0.5, -0.25, 0.125)[n]


@pytest.mark.parametrize("shape", [(1, 1, 9), (4, 3, 1), (2, 4, 5), (3, 3, 3),
                                   (17, 19, 21), (18, 18, 18)])
def test_no_future_reads(shape):
    rng = np.random.default_rng(38)
    x = rng.normal(size=shape)
    mask = np.zeros(shape, np.uint8)
    limits = rng.choice([0.01, 0.04], size=shape)
    buf = np.zeros(256*x.size+16, np.uint8)
    for order in range(3):
        for mode in range(4 if order else 1):
            args = 0.04, limits, order, mode
            encoded = x.copy()
            n = cube._run(encoded, mask, True, buf, *args)
            decoded = np.full_like(x, np.nan)
            assert cube._run(decoded, mask, False, buf[:n], *args) == n
            assert np.array_equal(decoded, encoded)
            assert np.all(np.abs(x-decoded) <= limits)
            if mode == 0:
                baseline = buf[:n].copy()
            if min(shape) < 3:
                assert np.array_equal(buf[:n], baseline)


def test_rejects_noncausal_combination():
    x = np.ones((3, 3, 3))
    with pytest.raises(ValueError, match="future"):
        cube._run(x, np.zeros(x.shape, np.uint8), True, np.zeros(128, np.uint8), 1., x, 0, 1)


@pytest.mark.parametrize("mapped", [False, True])
def test_control_matches_production(mapped):
    pytest.importorskip("h5py")
    pytest.importorskip("numcodecs")
    import cube_bench

    rng = np.random.default_rng(57)
    x = rng.normal(size=(17, 18, 23)).astype("f")
    limits = rng.choice([0.025, 0.05, 0.1], size=x.shape) if mapped else None
    # measure checks the raw payload and decoded digest against compress_array.
    rows = list(cube_bench.measure(x, 0.1, limits, repeats=1))
    assert len(rows) == 9
    assert max(r["worst_ratio"] for r in rows) <= 1
    assert len({r["overhead"] for r in rows}) == 1


def read_rows(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("filename", ["cube.csv", "cube_validation.csv"])
def test_complete_pairs(filename):
    rows = read_rows(filename)
    modes = {"hier2"} | {f"{t}_{p}" for t in cube.TRAVERSALS[1:] for p in cube.PREDICTORS}
    assert len(rows) == 12*len(modes)
    pairs = {(r["field"], r["target"]) for r in rows}
    assert len(pairs) == 12
    for pair in pairs:
        group = [r for r in rows if (r["field"], r["target"]) == pair]
        assert {r["mode"] for r in group} == modes
        assert len({(r["raw_bytes"], r["overhead"]) for r in group}) == 1
        assert all(0 <= float(r["worst_ratio"]) <= 1 for r in group)
    if filename == "cube.csv":
        sizes = {(r["field"], r["mode"]): r["nbytes"] for r in read_rows("volumes.csv")
                 if r["order"] == "zyx"}
        for r in rows:
            if r["mode"] == "hier2":
                target = "stack" if r["target"] == "mapped" else r["target"]
                assert r["nbytes"] == sizes[r["field"], target]
