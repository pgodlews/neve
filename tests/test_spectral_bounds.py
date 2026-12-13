import csv
from pathlib import Path

import numpy as np
import pytest

import neve


@pytest.mark.parametrize("levels", [2, 4, 16, 255])
@pytest.mark.parametrize("layout", ["stack", "slices", "group4", "balanced"])
def test_spectral_map(levels, layout):
    x = np.random.default_rng(64).normal(size=(13, 17, 23)).astype("f")
    x *= np.geomspace(.1, 1000., x.shape[-1])
    original = x.copy()
    x = x[:, :, ::-1]
    bounds = neve.spectral_bounds(x, degrees=2., cap=10., levels=levels)
    np.testing.assert_array_equal(x[:, :, ::-1], original)
    rms = np.sqrt(np.mean(x.astype(float)**2, axis=0))
    assert bounds.shape == x.shape[1:] and bounds.max() <= 10.
    assert len(np.unique(bounds)) <= levels and np.all(bounds > 0.)
    assert np.all(bounds <= rms*np.sin(np.deg2rad(2.)))
    blob = neve.compress_array(x, eb=bounds.max(), ebmap=bounds, layout=layout)
    y = neve.decompress_array(blob)
    assert np.all(np.abs(x.astype(float)-y) <= bounds)
    # Independent, stable angle calculation via half the chord length.
    def unit(a):
        a = a.astype(float)
        return a / np.linalg.norm(a, axis=0)
    angle = 2*np.arcsin(np.linalg.norm(unit(x)-unit(y), axis=0)/2)
    assert np.max(np.rad2deg(angle)) <= 2.


def test_spectral_extremes():
    x = np.array([[[1e-200, 1e200]]]*3)
    b = neve.spectral_bounds(x, degrees=30, cap=1e210)
    np.testing.assert_allclose(b, x[0]*.5, rtol=1e-10, atol=0)
    ones = np.ones((1, 2, 3), dtype=np.uint16)
    np.testing.assert_array_equal(neve.spectral_bounds(ones, degrees=45, cap=.1), .1)


@pytest.mark.parametrize("bad", [dict(degrees=0), dict(degrees=90), dict(degrees=np.nan),
                                  dict(levels=1), dict(levels=256), dict(levels=3.1),
                                  dict(cap=0), dict(cap=np.inf)])
def test_spectral_parameters(bad):
    with pytest.raises((TypeError, ValueError)):
        neve.spectral_bounds(np.ones((2, 1, 1)), **(dict(cap=2, degrees=1) | bad))


@pytest.mark.parametrize("bad", [np.zeros((3, 2, 1)), np.ones((3, 4)), np.ones((1, 0, 5)),
                                  np.full((3, 2, 4), np.nan), np.full((2, 2, 2), np.inf),
                                  np.ma.masked_all((3, 2, 4))])
def test_invalid_spectra(bad):
    with pytest.raises((TypeError, ValueError)):
        neve.spectral_bounds(bad, cap=1, degrees=1)


def test_angle_trials():
    path = Path(__file__).resolve().parents[1]/"results"/"spectral_angles.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48
    assert len({(r["field"], r["levels"], r["factor"]) for r in rows}) == 48
    for row in rows:
        assert float(row["max_error"]) <= float(row["max_eb"]) <= float(row["cap"])
        if float(row["factor"]) == 1:
            assert row["passed"] == "1"
        assert (row["passed"] == "1") == (float(row["max_deg"]) <= float(row["degrees"]))
