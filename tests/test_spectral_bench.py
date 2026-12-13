"""Spectral transfer experiments use integer controls and paired comparisons."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"exp"))
pytest.importorskip("h5py")
pytest.importorskip("numcodecs")
import spectral_bench as spectral


@pytest.mark.parametrize("delta", [False, True])
@pytest.mark.parametrize("eb", [1, 16, 128])
def test_integer_differences(delta, eb):
    pytest.importorskip("imagecodecs")
    x = np.random.default_rng(93).integers(0, 65536, (4, 32, 24)).astype("f")
    x[::2, 0] = 65535
    x[1::2, 0] = 0
    n, y = spectral.quantized_jls(x, eb, delta)
    assert n > 0 and y.dtype == np.float32
    expected = np.minimum(65535, (x+eb)//(2*eb+1)*(2*eb+1))
    np.testing.assert_array_equal(y, expected)
    assert np.max(np.abs(y-x)) <= eb
    name = "band-delta-jls" if delta else "quant-jls"
    result = spectral.measure(x-32768., True, eb, name, None)
    assert result["passed"] and result["nbytes"] == n


def test_angles():
    x = np.array([[[1, 1, 1, 1, 0]], [[0, 0, 0, 0, 0]]])
    y = np.array([[[2, 0, -1, 0, 1]], [[0, 2, 0, 0, 0]]])
    np.testing.assert_allclose(spectral.angles(x, y), [0, 90, 180])
    with pytest.raises(ValueError):
        spectral.angles(x, np.zeros_like(x))


def test_complete_spectral_records():
    from hier2_ablation import MODES

    def read(name):
        with (ROOT/"results"/name).open() as f:
            return list(csv.DictReader(f))

    cases = read("spectra.csv")
    ablations = read("spectra_ablation.csv")
    assert len(cases) == 9*len(spectral.METHODS) and len(ablations) == 9*len(MODES)
    for _, _, _, field, shape in spectral.SCENES:
        for bound in ("1", "16", "128"):
            def matched(r):
                return r["field"] == field and r["bound"] == bound

            g = {r["codec"]: r for r in cases if matched(r)}
            a = {r["mode"]: r for r in ablations if matched(r)}
            assert set(g) == set(spectral.METHODS) and set(a) == set(MODES)
            assert a["full"]["nbytes"] == g["hier2-auto"]["nbytes"]
            assert a["full"]["layout"] == g["hier2-auto"]["layout"]
            assert a["level_pass"]["decoded_sha256"] == a["full"]["decoded_sha256"]
            assert all(0 <= float(r["worst_ratio"]) <= 1 for r in a.values())
            for name, row in g.items():
                if name.startswith("hier2-") or name in spectral.INTEGERS:
                    assert row["passed"] == "1"
                if row["passed"] == "1":
                    assert float(row["worst_ratio"]) <= 1
                    assert 0 < int(row["spectra"]) <= min(shape[0], 128)*min(shape[1], 128)
                    assert 0 <= float(row["mean_deg"]) <= 180
