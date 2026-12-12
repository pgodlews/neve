"""Controlled hier2 experiments do not change the public bitstream."""
from pathlib import Path

import numpy as np
import pytest

from neve import array, hier2, safe


def test_production_uses_full_model():
    rng = np.random.default_rng(721)
    x = rng.normal(size=(7, 31, 75)).astype(np.float32)
    x[:, 8, -3:] = np.nan
    blob = array.compress_array(x, .05, layout="stack", encoder="numba")
    _, _, [(start, n)] = array._parse(blob)
    h, _, (payload, mb, _, _) = safe._unpack(blob[start:start+n])
    buf = np.zeros(9*x.size+1024, np.uint8)
    mask = safe._mask_dec(mb, x.shape).astype(np.uint8)
    src = np.where(mask, 0.0, x).astype(float)
    size = hier2._run(src, mask, True, buf, h["eb"], -1e308, 1e308, False, 16, True, True, 2)
    assert buf[:size].tobytes() == payload


@pytest.mark.parametrize("layout", ["stack", "slices", "auto"])
def test_controls(layout, monkeypatch):
    pytest.importorskip("h5py")
    pytest.importorskip("numcodecs")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "exp"))
    from hier2_ablation import MODES, run_case

    rng = np.random.default_rng(350)
    x = np.repeat(rng.normal(size=(1, 17, 33)).astype("f4"), 8, axis=0)
    x[0] = np.nan
    x[:, 4:8, 4:9] = np.nan
    ref = array.compress_array(x, .02, layout=layout, encoder="numba")
    rows = run_case(("test", "f", x, .02, layout, True, len(ref)))
    by_mode = {r["mode"]: r for r in rows}
    assert set(by_mode) == set(MODES)
    assert all(r["layout"] == array.array_info(ref)["layout"] for r in rows)
    assert all(0 <= r["worst_ratio"] <= 1 for r in rows)
    assert by_mode["full"]["decoded_sha256"] == by_mode["pooled"]["decoded_sha256"]
    assert by_mode["full"]["payload_sha256"] != by_mode["pooled"]["payload_sha256"]
    identical = by_mode["full"]["payload_sha256"] == by_mode["no_continuity"]["payload_sha256"]
    assert identical == (rows[0]["layout"] == "slices")


@pytest.mark.parametrize("component_csv,grid_csv,n", [
    ("hier2_ablation.csv", "grids.csv", 72),
    ("hier2_validation.csv", "grids_validation.csv", 60),
])
def test_paired_results(component_csv, grid_csv, n, monkeypatch, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("numcodecs")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "exp"))
    from hier2_ablation import summarize

    summarize(root / "results" / component_csv, root / "results" / grid_csv)
    assert f"combined cases {n} " in capsys.readouterr().out
