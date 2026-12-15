"""Tests for unified ERA5-Land ingest, canonical grid alignment, planning, and atomic 1-pass packing."""
import numpy as np
import pytest

import neve
from neve import era5land, era5land_ingest as ingest


def test_canonicalize_grid_arco_and_cds():
    # Exact ECMWF ARCO coordinates: lat -90..+90 (1801), lon -179.9..+180.0 (3600, 0.0 at idx 1799)
    lat_arco = np.linspace(-90.0, 90.0, 1801)
    lon_arco = np.round(np.linspace(-179.9, 180.0, 3600), 4)
    assert abs(lon_arco[1799]) < 1e-9

    # Plant unique marker values at known (lat, lon) points:
    # North Pole (90.0, 0.0) -> ARCO idx (-1, 1799); London-ish (51.5, 359.9 ≡ -0.1) -> ARCO idx (1415, 1798)
    arr = np.zeros((2, 1801, 3600), dtype=np.float32)
    arr[:, 1800, 1799] = 111.0  # lat=+90.0, lon=0.0
    arr[:, 0, 1799] = 222.0     # lat=-90.0, lon=0.0
    arr[:, 1415, 1798] = 333.0  # lat=+51.5, lon=-0.1 (== 359.9)
    arr[:, 1415, 3599] = 444.0  # lat=+51.5, lon=+180.0

    canon, lat_c, lon_c = ingest.canonicalize_grid(arr, lat_arco, lon_arco)
    assert np.isclose(lat_c[0], 90.0) and np.isclose(lat_c[-1], -90.0)
    assert np.isclose(lon_c[0], 0.0) and np.isclose(lon_c[-1], 359.9)
    assert canon[0, 0, 0] == 111.0       # (+90.0, 0.0)
    assert canon[0, 1800, 0] == 222.0    # (-90.0, 0.0)
    assert canon[0, 385, 3599] == 333.0  # (+51.5, 359.9)
    assert canon[0, 385, 1800] == 444.0  # (+51.5, 180.0)

    # Already-canonical grid is a no-op
    canon2, lat_c2, lon_c2 = ingest.canonicalize_grid(canon, lat_c, lon_c)
    assert np.array_equal(canon2, canon)
    assert np.array_equal(lat_c2, lat_c)
    assert np.array_equal(lon_c2, lon_c)


def test_source_routing_and_build_plan():
    all30 = list(era5land.TIER1_VARS + era5land.TIER2_VARS)
    plan = ingest.build_plan(all30, "1979-01", "2026-11", profiles=["auto"])
    assert plan["months"] == 575
    assert len(plan["routing"]["arco"]) == 20
    assert len(plan["routing"]["cds"]) == 10
    assert len(plan["routing"]["eodc"]) == 0
    # auto profiles: 30 compact + 30 standard + 5 fine = 65 packs/month
    assert plan["packs_to_build"] == {
        "compact": 30 * 575,
        "standard": 30 * 575,
        "fine": 5 * 575,
    }
    assert plan["cds_bundled_requests"] == 575 * 2

    plan_eodc = ingest.build_plan(all30, "2022-01", "2022-12", profiles=["standard"], prefer_eodc=True)
    assert set(plan_eodc["routing"]["eodc"]) == {"t2m", "stl1", "swvl1", "sde"}
    assert len(plan_eodc["routing"]["arco"]) == 16
    assert len(plan_eodc["routing"]["cds"]) == 10


def test_pack_month_array_atomic_and_resumable(tmp_path):
    rng = np.random.default_rng(19)
    arr = np.full((24, 64, 64), np.nan, dtype=np.float32)
    arr[:, 16:48, 16:48] = (280.0 + 3.0 * rng.standard_normal((24, 32, 32))).astype(np.float32)

    profs = ingest.profiles_for_var("t2m", ["auto"])
    assert profs == ["compact", "standard", "fine"]

    r1 = ingest.pack_month_array(
        arr, "t2m", 2022, 7, tmp_path,
        profiles=profs, source_name="ecmwf-arco", threads=2,
    )
    assert [x["status"] for x in r1] == ["built", "built", "built"]
    for item in r1:
        p = tmp_path / item["profile"] / "t2m" / "t2m_2022-07.nvpk"
        assert p.exists()
        with neve.open_pack(p, backend="rust") as pk:
            assert pk.attrs["year"] == 2022
            assert pk.attrs["month"] == 7
            assert pk.attrs["source_provider"] == "ecmwf-arco"
            assert "Copernicus" in pk.attrs["attribution"]
            assert "Copernicus" in pk.attrs["license"]

    # Second run skips existing packs cleanly
    r2 = ingest.pack_month_array(
        arr, "t2m", 2022, 7, tmp_path,
        profiles=profs, source_name="ecmwf-arco", threads=2,
    )
    assert [x["status"] for x in r2] == ["skipped_exists", "skipped_exists", "skipped_exists"]


def test_manifest_rows_carry_no_local_path(tmp_path):
    """Manifests are published: the builder's absolute path stays out of them."""
    rows = [{"var": "t2m", "profile": "compact", "rel_path": "compact/t2m/t2m_2022-07.nvpk",
             "path": str(tmp_path / "compact/t2m/t2m_2022-07.nvpk"), "status": "built",
             "bytes": 1, "base_bytes": 1, "sha256": "0" * 64, "encode_s": 0.1}]
    out = ingest.manifest_rows(rows)
    assert "path" not in out[0] and str(tmp_path) not in repr(out)
    assert out[0]["rel_path"] == rows[0]["rel_path"] and out[0]["sha256"] == rows[0]["sha256"]
    assert "path" in rows[0]                      # the caller still needs it to upload the file
