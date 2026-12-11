"""Every codec must keep its bound on awkward shapes: tiles that do not span the
globe, sizes not divisible by the stride, short time chunks, missing values."""
import sys, pathlib
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import codecs, varbound

SHAPES = [(24, 91, 180), (6, 46, 90), (24, 45, 1440), (5, 33, 37), (1, 17, 23)]
OURS = {"ctx", "ctx-2d", "ctx3", "hier", "hier2"}
NAMES = ["ctx", "ctx-2d", "ctx3", "hier", "hier2", "sz3", "zfp", "quant+dt+pcodec"]


def field(shape, seed=0):
    r = np.random.default_rng(seed)
    T, Y, X = shape
    t, y, x = np.meshgrid(np.arange(T), np.arange(Y), np.arange(X), indexing="ij")
    f = 280 + 10 * np.sin(x / 7 + t / 5) * np.cos(y / 9) + r.normal(0, 0.3, shape)
    return f.astype(np.float32)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("eb", [1.0, 0.1, 0.01])
def test_bound(shape, name, eb):
    x = field(shape)
    x[:, : shape[1] // 3, : shape[2] // 4] = np.nan          # a "land" block
    c = codecs.BY_NAME[name]; c.var = "t2m"
    y = np.asarray(c.decode(c.encode(x, eb), x.shape, eb), np.float32)
    m = ~np.isnan(x)
    err = np.abs(y[m].astype(np.float64) - x[m].astype(np.float64)).max()
    if name in OURS:   # strict: the delivered float32 values meet the bound exactly
        assert err <= eb, (name, err / eb)
        assert np.array_equal(np.isnan(y), ~m)
    else:              # third-party codecs: allow float32 rounding
        assert err <= eb * (1 + 1e-6) + np.spacing(np.float32(300))


@pytest.mark.parametrize("shape", SHAPES)
def test_varbound(shape):
    x = field(shape)
    rules = [(278.0, 282.0, 0.05)]
    b, _, _ = varbound.encode(x, 1.0, rules=rules)
    y = varbound.decode(b, x.shape, np.zeros(x.shape, np.uint8), 1.0, rules=rules)
    err = np.abs(y - x)
    inr = (x >= 278) & (x <= 282)
    assert err[inr].max(initial=0) <= 0.05 * (1 + 1e-6) + 1e-4
    assert err.max() <= 1.0 * (1 + 1e-6) + 1e-4


def test_rain_stays_physical():
    x = np.maximum(field((24, 60, 80)) - 285, 0).astype(np.float32) * 1e-4   # mostly exact zeros
    for name in ["ctx3", "hier", "hier2"]:
        c = codecs.BY_NAME[name]; c.var = "tp"
        y = np.asarray(c.decode(c.encode(x, 1e-4), x.shape, 1e-4))
        # documented: a small share of dry points may decode slightly wet (within the bound)
        assert (y >= 0).all() and (y[x == 0] == 0).mean() > 0.95, name
