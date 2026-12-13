"""Integer corrections for a fixed linear decision on decoded spectra."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"exp"))
pytest.importorskip("h5py")
pytest.importorskip("numcodecs")
pytest.importorskip("scipy")
import decision_repair as repair


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("density", [0., .15, 1.])
def test_patch_roundtrip(whole, density):
    rng = np.random.default_rng(98)
    x = rng.integers(-32768, 32768, (600, 28)).astype(float)
    y = x+rng.uniform(-128, 128, x.shape)
    y[0, :4] = x[0, :4]+[128, -128, .5, -.5]
    mask = rng.random(x.shape) < density
    data = repair.pack(x, y, mask, whole)
    out = repair.apply(np.asfortranarray(y), data)
    if whole:
        mask = mask.any(axis=1, keepdims=True)
    np.testing.assert_array_equal(out, np.where(mask, x, y))


def test_changes_of_rival_and_ties():
    # Winner zero needs two restorations. First rival one, then two.
    # Last row has a tie on the original, resolved by first index.
    x = np.array([[5., 3, 2], [3., 1, 0], [5., 5, 4]])
    y = np.array([[5., 7, 6], [3., 2, 1], [5., 6, 4]])
    mask = repair.select(x, y, np.eye(3), np.zeros(3))
    np.testing.assert_array_equal(mask, [[0, 1, 1], [0, 0, 0], [0, 1, 0]])


def test_random_model():
    rng = np.random.default_rng(74)
    x = rng.integers(-40, 41, (401, 24)).astype(float)
    y = x+rng.normal(size=x.shape)*9
    w, b = rng.normal(size=(24, 9)), rng.normal(size=9)
    mask = repair.select(x, y, w, b)
    z = repair.apply(y, repair.pack(x, y, mask, False))
    np.testing.assert_array_equal((x@w+b).argmax(1), (z@w+b).argmax(1))
    assert np.all(np.abs(x-z) <= np.abs(x-y))
    assert mask.any() and mask.sum() < mask.any(axis=1).sum()*x.shape[1]


def test_joint_restores_a_second_decision():
    # Restoring the first band repairs LDA but changes the nearest direction.
    x = np.array([[6., 7.]])
    y = np.array([[4., 5.]])
    w = np.array([[1., 0.], [0., 0.]])
    b = np.array([0., 5.])
    centers = np.eye(2)
    single = repair.select(x, y, w, b)
    np.testing.assert_array_equal(single, [[True, False]])
    both = repair.select(x, y, w, b, centers)
    np.testing.assert_array_equal(both, [[True, True]])


def test_recorded_repairs():
    with (ROOT/"results/decision_repair.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 45
    for scene in repair.SCENES:
        for mode in ("uniform", "map", "map-checked", "hybrid-uniform-checked",
                     "hybrid-relative-checked"):
            g = {r["repair"]: r for r in rows if r["field"] == scene[3] and r["mode"] == mode}
            assert set(g) == {"pixel", "band", "both"}
            assert int(g["both"]["cosine_after"]) == 0
            assert g["pixel"]["flips"] == g["band"]["flips"]
            assert int(g["pixel"]["samples"]) == int(g["pixel"]["flips"])*scene[4][-1]
            assert int(g["band"]["samples"]) <= int(g["pixel"]["samples"])
            assert int(g["pixel"]["cosine_new"]) == 0
            for r in g.values():
                assert int(r["remaining"]) == 0
                assert int(r["total_bytes"]) == int(r["base_bytes"])+int(r["side_bytes"])
                assert float(r["max_deg"]) <= 1 and float(r["max_error"]) <= 128
                assert int(r["held_flips"]) <= int(r["held"]) < int(r["pixels"])
