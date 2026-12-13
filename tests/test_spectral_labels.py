"""Pair the same original training folds with every decoded variant."""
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
import spectral_labels as lab


def test_crop_and_folds():
    y = np.ones((145, 151), dtype=int)
    y[::4, ::3] = 0
    y = lab.center(y)
    assert y.shape == (128, 128)
    assert y[0, 1] == 0
    seen = np.zeros(np.count_nonzero(y), int)
    i, j = np.indices(y.shape)
    for k, (train, test) in enumerate(lab.splits(y)):
        assert train.any() and test.any()
        held = (i//8 + 2*(j//8)) % 5 == k
        near = np.lib.stride_tricks.sliding_window_view(np.pad(held, 1), (3, 3))
        np.testing.assert_array_equal(test, held[y > 0])
        np.testing.assert_array_equal(train, ~near.any(axis=(-1, -2))[y > 0])
        seen += test
    assert np.all(seen == 1)


def test_noncontiguous_classes_and_margins():
    x = np.array([[1., 0], [2., 0], [0, 1.], [0, 2.]])
    y = np.array([1, 1, 14, 14])
    model = lab.fit(x, y)
    predictions, gap = lab.predict(x, [(np.ones(4, bool), model)])
    np.testing.assert_allclose(gap, 90)
    for p in predictions.values():
        np.testing.assert_array_equal(p, y)
    with pytest.raises(ValueError, match="margin"):
        lab.metrics(y, y, y[::-1], gap, 1.)
    with pytest.raises(ValueError, match="invalid spectrum"):
        lab.unit(np.zeros((1, 2)))


def test_paired_counts():
    y = np.array([1, 1, 1, 2])
    r = lab.metrics(y, np.array([1, 2, 1, 1]), np.array([2, 3, 1, 2]), None, 1)
    assert r["flips"] == 3 and r["lost"] == r["gained"] == 1
    assert r["accuracy"] == .5 and r["macro_recall"] == pytest.approx(2/3)


def test_label_records():
    with (ROOT/"results/spectral_labels.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3*2*13
    modes = {"original", "map", "uniform", "map-checked", "uniform-checked",
             "hybrid-relative-checked", "hybrid-uniform-checked"}
    modes.update(f"{codec}-{eb}" for codec in ("auto", "hybrid") for eb in (1, 16, 128))
    for scene, samples in zip(lab.SCENES, (9054, 5348, 7224), strict=True):
        sizes = {}
        for model in ("cosine", "lda"):
            g = {r["mode"]: r for r in rows if r["field"] == scene[3] and r["model"] == model}
            assert set(g) == modes
            base = int(g["original"]["correct"])
            assert float(g["original"]["max_deg"]) == 0
            for mode, r in g.items():
                assert int(r["samples"]) == samples
                assert sizes.setdefault(mode, r["nbytes"]) == r["nbytes"]
                assert int(r["correct"]) == base + int(r["gained"])-int(r["lost"])
                assert int(r["gained"])+int(r["lost"]) <= int(r["flips"]) <= samples
                assert float(r["accuracy"]) == pytest.approx(int(r["correct"])/samples)
                if mode in ("map", "uniform") or mode.endswith("-checked"):
                    assert float(r["max_deg"]) <= 1
                    if model == "cosine":
                        assert int(r["gap_gt2"]) > 0 and int(r["flips_gt2"]) == 0
