"""Unit tests for ERA5-WB13 / WeatherNext 2 presets, indexing, packing, and loader."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from neve import cloudpack as cp, wb13


def test_time_indices_2022():
    t0, n = wb13.year_time_range(2022, include_next_00z=True)
    assert t0.isoformat() == "2022-01-01T00:00:00+00:00"
    assert n == 1461
    wb_i = wb13.wb2_time_indices(2022, include_next_00z=True)
    ar_i = wb13.arco_time_indices(2022, include_next_00z=True)
    assert len(wb_i) == 1461
    assert len(ar_i) == 1461
    assert wb_i[0] == 92044
    assert wb_i[-1] == 93504
    assert ar_i[0] == 1069440
    assert ar_i[-1] == 1069440 + 1460 * 6


def test_presets_cover_all_wn2_channels():
    # Every atmospheric var x 13 pressure levels x both tiers
    for var in wb13.ATMOSPHERIC_VARS:
        ebs_std = [wb13.preset_for(var, "standard", lvl)["eb"] for lvl in wb13.PRESSURE_LEVELS]
        ebs_cmp = [wb13.preset_for(var, "compact", lvl)["eb"] for lvl in wb13.PRESSURE_LEVELS]
        assert all(s > 0 and c > s for s, c in zip(ebs_std, ebs_cmp))
    # Specific humidity spans >3 orders of magnitude from 50 hPa to 850 hPa
    q50 = wb13.preset_for("specific_humidity", "standard", 50)["eb"]
    q850 = wb13.preset_for("specific_humidity", "standard", 850)["eb"]
    assert q850 / q50 > 1000.0
    assert wb13.preset_for("specific_humidity", "standard", 50)["lo"] == 0.0

    for var in wb13.SURFACE_VARS:
        s = wb13.preset_for(var, "standard")
        c = wb13.preset_for(var, "compact")
        assert c["eb"] > s["eb"] > 0
    tp_s = wb13.preset_for("total_precipitation_6hr", "standard")
    assert tp_s["exact_zero"] is True
    assert tp_s["mass_correct"] is True

    for var in wb13.STATIC_VARS:
        assert wb13.preset_for(var, "static")["eb"] > 0


def test_pack_channel_and_single_get_2frame_plan(tmp_path: pathlib.Path):
    rng = np.random.default_rng(7)
    # Small synthetic grid matching chunk geometry logic
    t, y, x = 16, 64, 128
    base = 260.0 + 15.0 * np.sin(np.linspace(0, np.pi, y))[None, :, None]
    arr = (base + rng.normal(0.0, 0.5, size=(t, y, x))).astype(np.float32)

    out = tmp_path / "temperature_500hPa_2022.nvpk"
    s = wb13.pack_wb13_channel(
        arr, out, var="temperature", tier="standard", year=2022, level_hpa=500, verify=True,
    )
    assert s["order"] == "axis0-major"
    assert s["progressive_stride"] == 4
    with cp.CloudPack(out) as p:
        assert p.order == "axis0-major"
        assert p.base_order == "axis0-major"
        assert p.attrs["level_hpa"] == 500
        # 2-frame read within a single time chunk -> minimal contiguous reads
        sl = p[0:2, :, :]
        assert sl.shape == (2, y, x)
        err = np.max(np.abs(sl - arr[0:2]))
        assert err <= wb13.preset_for("temperature", "standard", 500)["eb"] * 1.01
        prev = p.read_preview(slice(0, 8))
        assert prev.shape == (2, 16, 32)
