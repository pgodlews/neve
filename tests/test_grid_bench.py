"""Native image controls used in the cross-domain comparison."""
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("numcodecs")
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "exp"))
import grid_bench


@pytest.mark.parametrize("codec", ["quant-zstd", "delta-zstd", "jpeg-ls"])
@pytest.mark.parametrize("eb", [1, 16, 128])
def test_integer_baseline(codec, eb):
    if codec == "jpeg-ls":
        pytest.importorskip("imagecodecs")
    # Include decreasing runs and both ends of the uint16 range.
    x = np.arange(65536, dtype=np.float32).reshape(2, 128, 256)
    x[:, 1::2] = x[:, 1::2, ::-1].copy()
    nbytes, y = grid_bench.integer_baseline(x, eb, codec)
    assert nbytes > 0
    assert y.shape == x.shape and y.dtype == x.dtype
    assert y.min() >= 0 and y.max() <= 65535
    assert np.max(np.abs(y - x)) <= eb


def test_integer_baseline_rejects_float_data():
    with pytest.raises(ValueError):
        grid_bench.integer_baseline(np.full((2, 3, 4), 0.25), 1, "quant-zstd")
