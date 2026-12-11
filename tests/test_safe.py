"""Adversarial cases from the independent review, now permanent tests."""
import sys, pathlib, struct
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import safe

METHODS = ["hier2", "hier", "ctx3", "ctx", "ctx-2d"]
rng = np.random.default_rng(1)


def smooth(shape=(3, 20, 50), scale=0.1, base=0.0):
    return (base + np.cumsum(rng.normal(0, scale, shape), axis=2)).astype(np.float32)


def check(x, y, eb):
    m = np.isfinite(x)
    assert np.array_equal(np.isnan(x), np.isnan(y))
    assert np.abs(y[m].astype(np.float64) - x[m].astype(np.float64)).max(initial=0) <= eb


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bad", [1e20, -3e38, np.inf, -np.inf, 9.96921e36])
def test_extreme_values_are_exceptions(method, bad):
    x = smooth(); x[1, 5, 5] = bad; x[2, 0, 0] = bad
    y = safe.decompress(safe.compress(x, 0.1, method))
    check(x, y, 0.1)
    assert y[1, 5, 5] == np.float32(bad) and y[2, 0, 0] == np.float32(bad)


@pytest.mark.parametrize("method", METHODS)
def test_all_nan_and_constant(method):
    x = np.full((2, 9, 11), np.nan, np.float32)
    assert np.isnan(safe.decompress(safe.compress(x, 0.1, method))).all()
    x = np.full((2, 9, 11), 273.15, np.float32)
    check(x, safe.decompress(safe.compress(x, 0.01, method)), 0.01)


def test_bound_finer_than_float32_is_refused():
    x = smooth(base=1e5)
    with pytest.raises(ValueError, match="finer than float32"):
        safe.compress(x, 5e-6)


@pytest.mark.parametrize("method", ["hier2", "ctx3", "hier"])
def test_out_of_range_input_with_limits(method):
    x = np.abs(smooth(scale=1e-4)); x[0, 3, 3] = -1e-3          # "negative rain"
    y = safe.decompress(safe.compress(x, 1e-5, method, lo=0.0))
    check(x, y, 1e-5)
    c = np.clip(smooth(scale=0.05, base=0.5), 0, 1); c[1, 2, 2] = 1.0004   # cloud slightly above 1
    check(c, safe.decompress(safe.compress(c, 1e-4, method, lo=0.0, hi=1.0)), 1e-4)


def test_value_exactly_on_rule_boundary():
    x = np.full((1, 8, 8), 0.5, np.float32)
    rules = [(0.25, 0.5, 0.01)]
    y = safe.decompress(safe.compress(x, 0.1, rules=rules))
    assert np.abs(y - x).max() <= 0.01


def test_lattice_values_on_round_boundaries():
    x = (rng.integers(0, 40, (4, 30, 40)) * 0.05).astype(np.float32)
    rules = [(0.5, 1.0, 0.01), (1.0, 1.5, 0.001)]
    y = safe.decompress(safe.compress(x, 0.1, rules=rules)).astype(np.float64)
    e = np.abs(y - x.astype(np.float64))
    for a, b, eb in rules:
        m = (x >= np.float32(a)) & (x <= np.float32(b))
        assert e[m].max() <= eb
    assert e.max() <= 0.1


def test_region_map_is_stored_not_rebuilt():
    x = smooth((2, 30, 40), base=280)
    ebmap = np.where(np.arange(40)[None, :] < 10, 0.01, 1.0) * np.ones((30, 1))
    y = safe.decompress(safe.compress(x, 1.0, ebmap=ebmap))
    e = np.abs(y.astype(np.float64) - x)
    assert e[:, :, :10].max() <= 0.01 and e.max() <= 1.0


def test_corruption_is_detected():
    x = smooth()
    b = bytearray(safe.compress(x, 0.1))
    b[len(b) // 2] ^= 0x01
    with pytest.raises(ValueError, match="checksum"):
        safe.decompress(bytes(b))
    with pytest.raises(ValueError, match="not an neve"):
        safe.decompress(b"XXXX" + bytes(b[4:]))


@pytest.mark.parametrize("method", ["hier2", "ctx3", "hier"])
def test_small_excursions_are_clamped_within_bound(method):
    eb = 1e-4
    x = np.abs(smooth(scale=1e-4)); x[0, :5, :5] = -0.9 * eb; x[1, 2, :] = -1e-9   # ERA5-like artefacts
    y = safe.decompress(safe.compress(x, eb, method, lo=0.0))
    check(x, y, eb)
    assert (y >= 0).all()
    c = np.clip(smooth(scale=0.05, base=0.5), 0, 1); c[0, 1, 1] = 1 + 0.5e-3
    yc = safe.decompress(safe.compress(c, 1e-3, method, lo=0.0, hi=1.0))
    check(c, yc, 1e-3)
    assert (yc <= 1).all()
