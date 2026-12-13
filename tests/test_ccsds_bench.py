"""Coverage of the specialist comparison and optional external codec."""
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"exp"))
pytest.importorskip("h5py")
pytest.importorskip("numcodecs")
import ccsds_bench as bench
from spectral_bench import SCENES


def test_integer_widths():
    assert bench.bits_needed(np.array([-128, 127]), True) == 8
    assert bench.bits_needed(np.array([-129, 127]), True) == 9
    assert bench.bits_needed(np.array([0, 128]), True) == 9
    assert bench.bits_needed(np.array([0, 255]), False) == 8
    with pytest.raises(ValueError):
        bench.bits_needed(np.array([-1]), False)


@pytest.mark.parametrize("coder", bench.CODERS)
def test_signed_roundtrip(coder):
    pytest.importorskip("ccsds")
    x = np.random.default_rng(8).integers(-3000, 3000, size=(6, 24, 16)).astype("f")
    result = bench.measure(x, True, "absolute", 1., 16, 0, 13, 3, coder)
    assert result["nbytes"] > 0 and result["max_error"] <= 16


def test_ccsds_records():
    with (ROOT/"results/ccsds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 192
    for scene, width in zip(SCENES, (14, 15, 13), strict=True):
        group = [r for r in rows if r["field"] == scene[3]]
        absolute = [r for r in group if r["task"] == "absolute"]
        actual = [(int(r["bound"]), int(r["bits"]), int(r["bands"]), r["coder"])
                  for r in absolute]
        assert actual == list(product((1, 16, 128), (16, width), (3, 8), bench.CODERS))
        angular = [r for r in group if r["task"] != "absolute"]
        assert [(r["coder"], float(r["factor"]), r["task"]) for r in angular] == list(
            product(bench.CODERS[:2], bench.FACTORS, ("uniform", "relative")))
        hashes = {}
        for r in group:
            assert int(r["nbytes"]) > 0 and 0 <= float(r["max_error"]) <= int(r["bound"])
            assert (r["angle_ok"] == "1") == (float(r["max_deg"]) <= 1.)
            assert (int(r["relative"]) > 0) == (r["task"] == "relative")
            key = tuple(r[k] for k in ("bound", "relative", "bits", "bands"))
            assert hashes.setdefault(key, r["decoded_sha256"]) == r["decoded_sha256"]
