import pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import wetdry


def rain(seed=0, shape=(24, 45, 90)):
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.3, 2e-4, shape).astype("f4")
    x[rng.random(shape) < 0.4] = 0                       # dry cells
    x[:, :10] = rng.uniform(0, 5e-5, (shape[0], 10, shape[2]))   # a drizzle band
    return x


@pytest.mark.parametrize("eb", [1e-3, 1e-4, 1e-5])
def test_bound_dry_and_mass(eb):
    x = rain()
    b, y_enc = wetdry.compress(x, eb, return_decoded=True)
    y = wetdry.decompress(b)
    assert np.array_equal(y, y_enc)
    assert y.dtype == np.float32
    assert (np.abs(y.astype(np.float64) - x) <= eb).all()
    assert (y[x == 0] == 0).all(), "dry stays exactly dry"
    assert (y >= 0).all()
    assert (y[x > 0] > 0).all(), "wet stays wet: rain occurrence is exact"


def test_mass_kept_better_than_plain():
    from neve import safe
    x = rain(1)
    eb = 1e-4
    plain = safe.decompress(safe.compress(x, eb, "hier2", 0.0))
    y = wetdry.decompress(wetdry.compress(x, eb))
    tot = x.astype(np.float64).sum()
    assert abs(y.sum() / tot - 1) < abs(plain.sum() / tot - 1)


def test_refusals():
    x = rain()
    with pytest.raises(ValueError):
        wetdry.compress(-x - 1, 1e-4)
    with pytest.raises(ValueError):
        wetdry.compress(np.where(x > 0, np.nan, x), 1e-4)
    with pytest.raises(ValueError):
        wetdry.compress(x, 1e-4, dry_below=1e-3)


def test_packing_offset_counts_as_dry():
    x = rain(2)
    x[x == 0] = np.float32(-1.8626451e-09)               # how some ERA5 days store dry
    y = wetdry.decompress(wetdry.compress(x, 1e-4))
    assert (y[x <= 0] == 0).all() and (y[x > 0] > 0).all()
    assert (np.abs(y.astype(np.float64) - x) <= 1e-4).all()


def test_all_dry_and_all_wet():
    z = np.zeros((24, 8, 8), "f4")
    assert (wetdry.decompress(wetdry.compress(z, 1e-4)) == 0).all()
    w = np.full((24, 8, 8), 3e-5, "f4")                  # all drizzle below the bound
    y = wetdry.decompress(wetdry.compress(w, 1e-4))
    assert (y > 0).all() and np.allclose(y.sum(), w.sum(), rtol=1e-5)
