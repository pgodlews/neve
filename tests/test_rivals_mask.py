"""The card benchmark (exp/rivals.py) must give back missing points for the adapters that
fill them to code a field (SZ3, ZFP, SPERR): their mask travels in the last blob. Without it
every sea-only field (sst, swh) failed the mask check and was wrongly 'not comparable'."""
import importlib.util
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _rivals():
    spec = importlib.util.spec_from_file_location("rivals", ROOT / "exp" / "rivals.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("name,module", [("sz3", "pysz"), ("sz3-2d", "pysz"), ("zfp", "zfpy"),
                                         ("sperr", "hdf5plugin")])
def test_adapter_restores_missing_points(name, module):
    pytest.importorskip(module)
    if not (ROOT / "exp" / "rivals.py").exists():
        pytest.skip("exp/ is not shipped in the sdist")
    rv = _rivals()
    rng = np.random.default_rng(0)
    x = (280 + np.cumsum(rng.normal(0, 0.1, (4, 24, 48)), axis=2)).astype(np.float32)
    x[:, 5:12, 10:30] = np.nan                      # "land"
    x[2, 0, 0] = np.nan
    nbytes, y, _ = rv.CODECS[name](x, 0.01, "sst")
    assert nbytes > 0
    assert np.array_equal(np.isnan(y), np.isnan(x))
    m = ~np.isnan(x)
    assert np.max(np.abs(y[m].astype(np.float64) - x[m])) <= 0.01 * 1.002
    rv.metrics(x, y, 0.01, "sst")                   # no "mask not preserved"
