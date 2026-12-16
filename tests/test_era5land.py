"""Tests for ERA5-Land 0.1° presets, de-accumulation, EWD2 exact-zero, static LAI, and physics helpers."""
import numpy as np
import pytest

import neve
from neve import era5land


def test_deaccumulate_hourly():
    # Two 24h days of cumulative precip with ocean NaNs (start_hour=1, 01..24 UTC)
    inc = np.full((48, 4, 4), 0.001, dtype=np.float32)
    inc[:, 0, :] = np.nan
    acc = np.empty_like(inc)
    acc[:24] = np.cumsum(inc[:24], axis=0)
    acc[24:] = np.cumsum(inc[24:], axis=0)

    got = era5land.deaccumulate_hourly(acc)
    assert np.isnan(got[:, 0, :]).all()
    assert np.allclose(got[:, 1:, :], inc[:, 1:, :], atol=1e-6)


def test_deaccumulate_hourly_cds_midnight_and_signed_fluxes():
    # Standard CDS download starting at 00:00 UTC (start_hour=0):
    # t=0 is day 0 step 24 (23:00-00:00 UTC total of day 0); t=1 is day 1 step 1 (01 UTC);
    # t=24 is day 1 step 24 (00 UTC day 2); t=25 is day 2 step 1 (01 UTC day 2).
    rng = np.random.default_rng(11)
    true_inc = rng.uniform(0.0, 0.003, size=(49, 4, 4)).astype(np.float64)
    # Force some dry hours and ocean NaNs
    true_inc[:, 0, :] = np.nan
    true_inc[5, 1:, :] = 0.0
    prev_23 = np.full((4, 4), 0.010, dtype=np.float64)
    prev_23[0, :] = np.nan

    # Build CDS cumulative ramps
    acc = np.empty_like(true_inc)
    acc[0] = prev_23 + true_inc[0]  # day 0 24h total at 00:00 UTC
    for t in range(1, 49):
        if t % 24 == 1:  # 01:00 UTC (step 1)
            acc[t] = true_inc[t]
        else:
            acc[t] = acc[t - 1] + true_inc[t]
    # Inject tiny GRIB packing negative drift on dry step t=5
    acc[5, 1:, :] = acc[4, 1:, :] - 1.86e-9

    got = era5land.deaccumulate_hourly(
        acc, start_hour=0, prev_23utc=prev_23, nonneg=True, clip_threshold=1e-8
    )
    assert np.isnan(got[:, 0, :]).all()
    assert np.all(got[5, 1:, :] == 0.0)
    assert np.allclose(got[:, 1:, :], true_inc[:, 1:, :], atol=1e-6)

    # Without prev_23utc seed, index 0 (00 UTC) must be NaN rather than a raw 24h total
    got_unseeded = era5land.deaccumulate_hourly(acc, start_hour=0, nonneg=True)
    assert np.isnan(got_unseeded[0]).all()
    assert np.allclose(got_unseeded[1:, 1:, :], true_inc[1:, 1:, :], atol=1e-6)

    # Signed flux (evaporation e: negative upward, positive dew): MUST NOT zero-clamp
    e_inc = np.full((25, 3, 3), -0.0002, dtype=np.float64)
    e_inc[3] = +0.00005  # condensation / dew
    e_prev = np.full((3, 3), -0.004, dtype=np.float64)
    e_acc = np.empty_like(e_inc)
    e_acc[0] = e_prev + e_inc[0]
    e_acc[1] = e_inc[1]
    for t in range(2, 25):
        e_acc[t] = e_acc[t - 1] + e_inc[t]

    e_got = era5land.deaccumulate_hourly(e_acc, start_hour=0, prev_23utc=e_prev, nonneg=False)
    assert np.allclose(e_got, e_inc, atol=1e-6)
    assert float(e_got[2, 0, 0]) < 0.0
    assert float(e_got[3, 0, 0]) > 0.0


def test_pack_era5land_sparse_progressive_and_freeze_rules(tmp_path):
    rng = np.random.default_rng(5)
    # 24h x 64 x 64 with 75% all-ocean chunks (3 of 4 spatial tiles empty)
    arr = np.full((24, 64, 64), np.nan, dtype=np.float32)
    t = np.linspace(0, 2 * np.pi, 24)[:, None, None]
    y = np.linspace(0, 1, 32)[None, :, None]
    x = np.linspace(0, 1, 32)[None, None, :]
    land = (273.15 + 4.0 * np.sin(y * 3) + 3.0 * np.cos(t) + 0.05 * rng.standard_normal((24, 32, 32))).astype(np.float32)
    arr[:, 32:, 32:] = land

    # Standard progressive t2m (Rust-encoded)
    p1 = tmp_path / "t2m_std.nvpk"
    m1 = era5land.pack_era5land(
        p1, arr, "temperature_2m", profile="standard",
        chunks=(24, 32, 32), progressive=4, threads=2,
    )
    assert m1["empty_chunks"] == 3
    assert m1["populated_chunks"] == 1
    assert m1["progressive_stride"] == 4

    with neve.open_pack(p1) as pk:
        assert pk.attrs["var"] == "t2m"
        assert pk.attrs["dataset"] == "era5-land"
        assert pk.attrs["tier"] == 1
        assert "quality_caveat" in pk.attrs
        prev = pk.read_preview()
        assert prev.shape == (6, 16, 16)
        assert np.isnan(prev[:, :8, :]).all()
        full = pk[:]
        assert np.max(np.abs(full[:, 32:, 32:].astype(float) - land.astype(float))) <= 0.1

    # Adaptive progressive with freeze-threshold tightening rule around 0 C
    p2 = tmp_path / "t2m_freeze.nvpk"
    m2 = era5land.pack_era5land(
        p2, arr, "t2m", profile="compact",
        chunks=(24, 32, 32), progressive=4, freeze_rules=True,
    )
    assert m2["empty_chunks"] == 3
    with neve.open_pack(p2) as pk:
        full = pk[:]
        in_freeze = (land >= 271.15) & (land <= 275.15)
        err = np.abs(full[:, 32:, 32:].astype(float) - land.astype(float))
        assert np.all(err[in_freeze] <= 0.1)
        assert np.all(err[~in_freeze] <= 0.5)

    # Soil moisture bounded [0, 1]
    swvl = np.full((24, 64, 64), np.nan, dtype=np.float32)
    swvl[:, :32, :32] = np.clip(0.25 + 0.1 * np.sin(y * 2) + 0.01 * np.cos(t), 0.0, 1.0).astype(np.float32)
    p3 = tmp_path / "swvl1.nvpk"
    era5land.pack_era5land(p3, swvl, "soil_moisture_0_to_7cm", profile="standard", chunks=(24, 32, 32), progressive=4)
    with neve.open_pack(p3) as pk:
        out = pk[:, :32, :32]
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0
        assert np.max(np.abs(out.astype(float) - swvl[:, :32, :32].astype(float))) <= 0.002

    # Footprint extrapolation sanity check
    fp = era5land.estimate_archive_footprint(m1, sample_land_fraction=0.25, years=77)
    assert fp["raw_global_tb"] > 15.0
    assert fp["est_archive_gb"] > 0.0
    assert fp["est_month_preview_mb"] < fp["est_month_mb"]


@pytest.mark.parametrize("progressive", [None, 4])
def test_exact_zero_ewd2_coastal_rain_and_rust_parity(tmp_path, progressive):
    rng = np.random.default_rng(77)
    # 24h x 64 x 64 across 4 tiles:
    # (0,0): all ocean (sparse 0B)
    # (0,1): coastal tile with ocean NaNs, dry cells (0.0 + GRIB noise 1e-9), light drizzle & heavy rain
    # (1,0): coastal tile with 100% dry land + ocean NaNs
    # (1,1): inland tile (no NaNs) with dry & wet cells
    tp = np.full((24, 64, 64), np.nan, dtype=np.float32)

    # Coastal wet/dry tile
    coastal = np.zeros((24, 32, 32), dtype=np.float32)
    coastal[:, :10, :] = np.nan  # static ocean strip
    coastal[:, 10:14, :] = np.float32(1e-9)  # GRIB dry noise <= 1e-8 m
    wet_patch = rng.exponential(0.0004, size=(24, 18, 16)).astype(np.float32)
    wet_patch[wet_patch < 5e-5] = 2e-5  # deliberate light drizzle (< eb = 1e-4)
    coastal[:, 14:, 16:] = wet_patch
    tp[:, :32, 32:] = coastal

    # All-dry coastal tile
    dry_tile = np.zeros((24, 32, 32), dtype=np.float32)
    dry_tile[:, :12, :] = np.nan
    tp[:, 32:, :32] = dry_tile

    # Inland tile (no NaNs)
    inland = np.zeros((24, 32, 32), dtype=np.float32)
    inland[:, 8:24, 8:24] = rng.exponential(0.001, size=(24, 16, 16)).astype(np.float32)
    tp[:, 32:, 32:] = inland

    pack_path = tmp_path / f"tp_p{progressive}.nvpk"
    meta = era5land.pack_era5land(
        pack_path, tp, "tp", profile="standard",
        chunks=(24, 32, 32), progressive=progressive, threads=2,
    )
    assert meta["empty_chunks"] == 1
    assert meta["populated_chunks"] == 3

    with neve.open_pack(pack_path, backend="numba") as pk_py, neve.open_pack(pack_path, backend="rust") as pk_rs:
        assert pk_py.bound["exact_zero"]["mass_correct"] is True
        assert pk_py.verify() == 4
        y_py = pk_py[:]
        y_rs = pk_rs[:]
        # Exact bit-identical parity between Python and Rust decoders
        assert np.array_equal(np.isnan(y_py), np.isnan(tp))
        assert np.array_equal(np.isnan(y_rs), np.isnan(tp))
        valid = ~np.isnan(tp)
        assert np.array_equal(y_py[valid], y_rs[valid])
        # Dry cells (<= 1e-8) decode strictly 0.0; wet cells (> 1e-8) decode strictly > 0.0
        dry = valid & (tp.astype(np.float64) <= era5land.DRY_BELOW_M)
        wet = valid & (tp.astype(np.float64) > era5land.DRY_BELOW_M)
        assert np.all(y_rs[dry] == 0.0)
        assert np.all(y_rs[wet] > 0.0)
        assert np.max(np.abs(y_rs[valid].astype(np.float64) - tp[valid].astype(np.float64))) <= 0.0001
        # Total mass error stays tiny thanks to per-chunk mass conservation
        rel_mass_err = abs(float(y_rs[valid].sum()) - float(tp[valid].sum())) / float(tp[valid].sum())
        assert rel_mass_err < 0.01

        if progressive is not None:
            prev_py = pk_py.read_preview()
            prev_rs = pk_rs.read_preview()
            tp_c = tp[::4, ::4, ::4]
            assert np.array_equal(np.isnan(prev_py), np.isnan(tp_c))
            assert np.array_equal(np.isnan(prev_rs), np.isnan(tp_c))
            vc = ~np.isnan(tp_c)
            assert np.array_equal(prev_py[vc], prev_rs[vc])
            assert np.max(np.abs(prev_rs[vc].astype(np.float64) - tp_c[vc].astype(np.float64))) <= 0.0001


def test_energy_flux_deaccumulation_and_exact_night_zeros(tmp_path):
    # CDS ssrd in J m-2 accumulated over 24h (start_hour=1): night = 0, midday = 600 W m-2 * 3600 s
    wm2 = np.zeros((24, 32, 32), dtype=np.float32)
    wm2[:, :8, :] = np.nan
    for h in range(6, 18):
        wm2[h, 8:, :] = 600.0 * np.sin(np.pi * (h - 6) / 12.0)
    j_acc = np.cumsum(wm2 * 3600.0, axis=0)

    p = tmp_path / "ssrd.nvpk"
    era5land.pack_era5land(
        p, j_acc, "ssrd", profile="standard",
        chunks=(24, 32, 32), progressive=4, deaccumulate=True, start_hour=1,
    )
    with neve.open_pack(p, backend="rust") as pk:
        assert pk.attrs["units"] == "W m-2"
        assert pk.attrs["deaccumulated_hourly"] is True
        out = pk[:]
        assert np.isnan(out[:, :8, :]).all()
        # Nighttime hours (0..5, 18..23) decode strictly 0.0 with zero leakage
        assert np.all(out[:6, 8:, :] == 0.0)
        assert np.all(out[18:, 8:, :] == 0.0)
        assert np.max(np.abs(out[:, 8:, :].astype(float) - wm2[:, 8:, :].astype(float))) <= 2.0


def test_presets_and_static_lai(tmp_path):
    assert len(era5land.TIER1_VARS) == 16
    assert len(era5land.TIER2_VARS) == 14
    assert set(era5land.STATIC_VARS) == {"lai_hv", "lai_lv"}
    assert set(era5land.RECOMMENDED_FINE_VARS) == {"t2m", "d2m", "tp", "swvl1", "stl1"}

    # 366-day static LAI pack
    doy = np.linspace(0, 2 * np.pi, 366)[:, None, None]
    lai = np.full((366, 32, 32), np.nan, dtype=np.float32)
    lai[:, 8:, 8:] = (2.5 + 1.5 * np.sin(doy)).astype(np.float32)
    p = tmp_path / "lai_hv_static.nvpk"
    era5land.pack_static_lai(p, lai, "lai_hv", profile="standard", chunks=(366, 32, 32), progressive=4)
    with neve.open_pack(p, backend="rust") as pk:
        assert pk.attrs["static_climatology"] is True
        assert pk.axes == ("dayofyear", "lat", "lon")
        out = pk[:]
        assert np.isnan(out[:, :8, :]).all()
        assert np.max(np.abs(out[:, 8:, 8:].astype(float) - lai[:, 8:, 8:].astype(float))) <= 0.01


def test_physics_helpers():
    # RH & VPD clamp d2m > t2m cleanly
    rh = era5land.relative_humidity(np.array([293.15, 273.15]), np.array([293.15, 273.25]))
    assert np.allclose(rh, [100.0, 100.0], atol=1e-4)
    vpd = era5land.vapor_pressure_deficit(np.array([293.15, 273.15]), np.array([283.15, 273.25]))
    assert vpd[0] > 1000.0 and vpd[1] == 0.0

    # Specific humidity at 10 C dewpoint, 101325 Pa (~7.6 g/kg)
    q = era5land.specific_humidity(np.array([283.15]), np.array([101325.0]))
    assert 0.0070 < float(q[0]) < 0.0082

    # Wind speed & meteorological direction: (u=0, v=-5) = blowing from North (0 deg); calm -> NaN
    spd, deg = era5land.wind_speed_dir(np.array([0.0, -5.0, 0.05]), np.array([-5.0, 0.0, 0.05]))
    assert np.allclose(spd[:2], [5.0, 5.0], atol=1e-5)
    assert np.isclose(deg[0], 0.0, atol=1e-3)
    assert np.isclose(deg[1], 90.0, atol=1e-3)
    assert np.isnan(deg[2])

    # Hourly ASCE/FAO-56 ET0 reference check (28 C, td=15 C, u10=3.6 m/s, ssr=650, str=-100 W/m2, 1013.25 hPa -> ~0.623 mm/h)
    et0 = era5land.fao56_et0_hourly(
        np.array([301.15]), np.array([288.15]),
        np.array([3.6]), np.array([0.0]),
        np.array([101325.0]), np.array([650.0]), np.array([-100.0]),
    )
    assert 0.618 < float(et0[0]) < 0.628

    # Coastal nearest-valid-land lookup (including longitude wrap across antimeridian)
    mask = np.zeros((10, 20), dtype=bool)
    mask[5, 19] = True
    assert era5land.nearest_valid_land(mask, 5, 0, max_radius=3) == (5, 19)
    assert era5land.nearest_valid_land(mask, 0, 0, max_radius=2) is None


def test_runoff_total_is_kept_by_the_retry(tmp_path):
    """`ro` is written with mass_correct: a day of slow seepage just above the bound was
    18 % high in total (every value within the bound); the writer now encodes the chunks
    that are off again with a tighter bound. `mass_retries=0` writes the file of before."""
    from test_wetdry import SURPLUS_EB, surplus_field, total_error
    ro = surplus_field()
    assert era5land.VARIABLES["ro"]["eb"]["standard"] == SURPLUS_EB
    errs, raws = {}, {}
    for name, kw in (("before", dict(mass_retries=0)), ("after", {})):
        p = tmp_path / f"ro-{name}.nvpk"
        era5land.pack_era5land(p, ro, "ro", profile="standard", chunks=(24, 48, 48), threads=2, **kw)
        raws[name] = p.read_bytes()
        with neve.open_pack(p, backend="numba") as pk_py, neve.open_pack(p, backend="rust") as pk_rs:
            assert pk_py.bound["exact_zero"] == {"dry_below": era5land.DRY_BELOW_M, "mass_correct": True}
            assert pk_py.verify() == 6
            y = pk_py[:]
            assert np.array_equal(y, pk_rs[:], equal_nan=True)
            assert np.array_equal(pk_py.read_preview(), pk_rs.read_preview(), equal_nan=True)
        valid = ~np.isnan(ro)
        assert np.array_equal(np.isnan(y), ~valid)
        assert np.all(y[valid & (ro == 0)] == 0.0) and np.all(y[valid] >= 0.0)
        assert np.max(np.abs(y[valid].astype(np.float64) - ro[valid])) <= SURPLUS_EB
        errs[name] = total_error(ro, y)
    assert errs["before"] > 0.15 and abs(errs["after"]) < 0.01, errs
    assert len(raws["before"]) < len(raws["after"]) < 1.35 * len(raws["before"])
    # a variable without mass_correct is not touched by the option
    p = tmp_path / "ssrd.nvpk"
    spec = era5land.VARIABLES["ssrd"]
    assert spec.get("exact_zero") and not spec.get("mass_correct")
    a = era5land.pack_era5land(p, ro * 1e9, "ssrd", chunks=(24, 48, 48), convert_energy_to_wm2=False)["total_bytes"]
    b = era5land.pack_era5land(p, ro * 1e9, "ssrd", chunks=(24, 48, 48), convert_energy_to_wm2=False, mass_retries=0)["total_bytes"]
    assert a == b
