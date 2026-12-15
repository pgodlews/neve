"""Tests for unified ERA5-Land ingest, canonical grid alignment, planning, and atomic 1-pass packing."""
import calendar
import datetime as dt
import gc
import hashlib
import json
import pathlib
import weakref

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
    arr = np.full((744, 64, 64), np.nan, dtype=np.float32)       # July: 31 days x 24 hours
    arr[:, 16:48, 16:48] = (280.0 + 3.0 * rng.standard_normal((744, 32, 32))).astype(np.float32)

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
    # ... and still says what each pack is, so it can be uploaded and listed in a manifest
    for built, skipped in zip(r1, r2):
        for key in ("var", "profile", "rel_path", "path", "bytes", "base_bytes", "sha256"):
            assert skipped[key] == built[key], key


def test_manifest_rows_carry_no_local_path(tmp_path):
    """Manifests are published: the builder's absolute path stays out of them."""
    rows = [{"var": "t2m", "profile": "compact", "rel_path": "compact/t2m/t2m_2022-07.nvpk",
             "path": str(tmp_path / "compact/t2m/t2m_2022-07.nvpk"), "status": "built",
             "bytes": 1, "base_bytes": 1, "sha256": "0" * 64, "encode_s": 0.1}]
    out = ingest.manifest_rows(rows)
    assert "path" not in out[0] and str(tmp_path) not in repr(out)
    assert out[0]["rel_path"] == rows[0]["rel_path"] and out[0]["sha256"] == rows[0]["sha256"]
    assert "path" in rows[0]                      # the caller still needs it to upload the file


# ----------------------------------------------------------------------
# Regression tests: the ingest CLI and the CDS GRIB path, offline with fakes
# ----------------------------------------------------------------------

FEB_HOURS = 28 * 24          # 2022-02, the shortest month: the tests' month


def _sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _field(value: float, ny: int = 16, nx: int = 16) -> np.ndarray:
    """A small constant `(FEB_HOURS, ny, nx)` month with an all-NaN 'ocean' edge."""
    arr = np.full((FEB_HOURS, ny, nx), value, dtype=np.float32)
    arr[:, :, :4] = np.nan
    return arr


def _fake_uploader(state: dict):
    """A stand-in for `HFUploader`; `state` is the Hub and outlives one `main()` call."""
    class FakeUploader:
        def __init__(self, repo_id, *, require_private=False):
            self.repo_id, self.private = repo_id, True
            self.existing = set(state["hub"])

        def has_all(self, rel_paths):
            return all(p in self.existing for p in rel_paths)

        def upload_files(self, local_to_repo, *, commit_message, delete_local=False):
            if state.get("fail"):
                raise RuntimeError("simulated Hub error during the commit")
            for local, rel in local_to_repo:
                state["hub"][rel] = pathlib.Path(local).read_bytes()
                self.existing.add(rel)
            state.setdefault("commits", []).append([rel for _, rel in local_to_repo])
            return "c0ffee0000"
    return FakeUploader


def test_pack_month_array_refuses_wrong_length(tmp_path):
    """A truncated (or over-long) month is never written under a full month's name."""
    for hours in (FEB_HOURS - 1, FEB_HOURS + 24, 24):
        with pytest.raises(ValueError, match=rf"T={FEB_HOURS}"):
            ingest.pack_month_array(
                _field(280.0)[:1].repeat(hours, axis=0), "t2m", 2022, 2, tmp_path,
                profiles=["standard"], source_name="x", threads=1,
            )
    assert not list(tmp_path.rglob("*.nvpk"))
    # a leap-year February is 29 days: 672 hours are refused there, 696 are accepted
    with pytest.raises(ValueError, match="T=696"):
        ingest.pack_month_array(_field(280.0), "t2m", 2020, 2, tmp_path,
                                profiles=["standard"], source_name="x", threads=1)
    rows = ingest.pack_month_array(_field(280.0)[:1].repeat(696, axis=0), "t2m", 2020, 2, tmp_path,
                                   profiles=["standard"], source_name="x", threads=1)
    assert rows[0]["status"] == "built"

    # an existing short pack (written by other means) is not passed off as the month either
    short = tmp_path / "compact" / "t2m" / "t2m_2022-02.nvpk"
    short.parent.mkdir(parents=True)
    neve.write_pack(short, _field(280.0)[:48], eb=0.5, chunks=(24, 96, 96), progressive=4)
    with pytest.raises(ValueError, match="existing pack"):
        ingest.local_month_rows("t2m", 2022, 2, tmp_path, ["compact"])


def test_main_cds_holds_one_variable_at_a_time(tmp_path, monkeypatch):
    """`main()` packs the CDS bundle through the iterator: when the source is asked for the
    next variable, the previous array is no longer referenced anywhere."""
    class FakeCDS:
        def __init__(self):
            self.refs, self.alive_on_resume, self.asked = [], [], []

        def iter_month_bundle(self, vars_list, year, month):
            self.asked.append((list(vars_list), year, month))
            for i, v in enumerate(vars_list):
                arr = _field(0.1 * (i + 1))
                self.refs.append(weakref.ref(arr))
                yield v, arr
                del arr
                gc.collect()
                self.alive_on_resume.append(sum(r() is not None for r in self.refs))

    fake = FakeCDS()                    # has no load_month_bundle: only the iterator can be used
    monkeypatch.setattr(ingest, "CDSGribSource", lambda *a, **k: fake)
    ingest.main(["--vars", "sd", "fal", "e", "--start", "2022-02", "--end", "2022-02",
                 "--profiles", "compact", "--out", str(tmp_path), "--threads", "1"])
    assert fake.asked == [(["sd", "fal", "e"], 2022, 2)]
    assert fake.alive_on_resume == [0, 0, 0]
    for v in ("sd", "fal", "e"):
        with neve.open_pack(tmp_path / "compact" / v / f"{v}_2022-02.nvpk", backend="rust") as pk:
            assert pk.shape == (FEB_HOURS, 16, 16)
            assert pk.attrs["source_provider"] == "cds-grib"


def test_main_uploads_local_packs_owed_to_the_hub(tmp_path, monkeypatch):
    """Run 1 packs and then fails at the upload. Run 2 uploads those packs, with a manifest
    of both tiers, without downloading the month again. Run 3 has nothing to do."""
    downloads = []

    class FakeArco:
        def __init__(self, *a, **k):
            pass

        def load_hours(self, var, start_utc, n_hours):
            downloads.append((var, n_hours))
            return _field(280.0)

    state = {"hub": {}, "fail": True}
    monkeypatch.setattr(ingest, "ECMWFArcoSource", FakeArco)
    monkeypatch.setattr(ingest, "HFUploader", _fake_uploader(state))
    argv = ["--vars", "t2m", "--start", "2022-02", "--end", "2022-02", "--profiles", "compact", "standard",
            "--out", str(tmp_path), "--hf-repo", "someone/some-repo", "--threads", "1"]
    rels = ["compact/t2m/t2m_2022-02.nvpk", "standard/t2m/t2m_2022-02.nvpk"]
    man = "manifests/t2m/t2m_2022-02.json"

    with pytest.raises(RuntimeError, match="simulated Hub error"):
        ingest.main(argv)
    assert downloads == [("t2m", FEB_HOURS)] and state["hub"] == {}
    assert all((tmp_path / r).is_file() for r in rels)

    state["fail"] = False
    ingest.main(argv)
    assert downloads == [("t2m", FEB_HOURS)]                       # no second download
    assert state["commits"] == [rels + [man]]
    manifest = json.loads(state["hub"][man])
    assert manifest["source_provider"] == "ecmwf-arco" and manifest["var"] == "t2m"
    assert [f["profile"] for f in manifest["files"]] == ["compact", "standard"]
    for f in manifest["files"]:
        assert f["rel_path"] in rels and "path" not in f
        assert f["sha256"] == hashlib.sha256(state["hub"][f["rel_path"]]).hexdigest() == _sha256(tmp_path / f["rel_path"])
        assert f["bytes"] == len(state["hub"][f["rel_path"]])
    assert str(tmp_path) not in state["hub"][man].decode()

    ingest.main(argv)                                               # the Hub has everything now
    assert downloads == [("t2m", FEB_HOURS)] and len(state["commits"]) == 1


def test_main_uploads_only_the_tier_the_hub_lacks_with_a_full_manifest(tmp_path, monkeypatch):
    """The Hub has one tier of a month, the other is packed locally but was never uploaded:
    only that file goes up, and the manifest still lists both tiers."""
    downloads = []

    class FakeArco:
        def __init__(self, *a, **k):
            pass

        def load_hours(self, var, start_utc, n_hours):
            downloads.append(var)
            return _field(280.0)

    monkeypatch.setattr(ingest, "ECMWFArcoSource", FakeArco)
    base = ["--vars", "t2m", "--start", "2022-02", "--end", "2022-02", "--out", str(tmp_path), "--threads", "1"]
    ingest.main(base + ["--profiles", "compact", "standard"])       # no uploader: packs stay local
    assert downloads == ["t2m"]
    ingest.main(base + ["--profiles", "compact", "standard"])       # done locally: nothing to fetch
    assert downloads == ["t2m"]

    compact, standard = "compact/t2m/t2m_2022-02.nvpk", "standard/t2m/t2m_2022-02.nvpk"
    state = {"hub": {compact: (tmp_path / compact).read_bytes()}}
    monkeypatch.setattr(ingest, "HFUploader", _fake_uploader(state))
    ingest.main(base + ["--profiles", "compact", "standard", "--hf-repo", "someone/some-repo"])
    assert downloads == ["t2m"]
    assert state["commits"] == [[standard, "manifests/t2m/t2m_2022-02.json"]]
    files = json.loads(state["hub"]["manifests/t2m/t2m_2022-02.json"])["files"]
    assert {f["rel_path"]: f["sha256"] for f in files} == {r: _sha256(tmp_path / r) for r in (compact, standard)}

    # With an uploader, local files alone do not make a month done: a tier that is neither
    # on the Hub nor local means the month is fetched and built.
    ingest.main(base + ["--profiles", "compact", "standard", "fine", "--hf-repo", "someone/some-repo"])
    assert downloads == ["t2m", "t2m"]
    assert state["commits"][-1] == ["fine/t2m/t2m_2022-02.nvpk", "manifests/t2m/t2m_2022-02.json"]
    files = json.loads(state["hub"]["manifests/t2m/t2m_2022-02.json"])["files"]
    assert [(f["profile"], f["status"]) for f in files] == [
        ("compact", "skipped_exists"), ("standard", "skipped_exists"), ("fine", "built")]
    assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in files)


def test_check_month_entries_names_the_gap():
    def entries(year, month, drop=(), extra=()):
        n = calendar.monthrange(year, month)[1] * 24
        t0 = dt.datetime(year, month, 1)
        hours = [t0 + dt.timedelta(hours=k) for k in range(n) if k not in drop] + list(extra)
        return [(int(t.strftime("%Y%m%d%H%M")), t.hour or 24, 100 * i) for i, t in enumerate(sorted(hours))]

    for year, month in ((2022, 2), (2020, 2), (2022, 7), (2022, 12)):
        ingest.check_month_entries("ro", entries(year, month), year, month)   # complete: no error

    with pytest.raises(ValueError) as e:                                      # one hour missing
        ingest.check_month_entries("ro", entries(2022, 2, drop=(226,)), 2022, 2)
    msg = str(e.value)
    assert "ro 2022-02" in msg and "expected 672" in msg and "found 671" in msg
    assert "first gap at 2022-02-10 10:00 UTC" in msg

    with pytest.raises(ValueError) as e:                                      # truncated month
        ingest.check_month_entries("slhf", entries(2022, 7, drop=range(500, 744)), 2022, 7)
    msg = str(e.value)
    assert "slhf 2022-07" in msg and "expected 744" in msg and "found 500" in msg
    assert "first gap at 2022-07-21 20:00 UTC" in msg

    with pytest.raises(ValueError, match="found 672.*first gap at 2020-02-29 00:00 UTC"):
        ingest.check_month_entries("e", entries(2020, 2, drop=range(672, 696)), 2020, 2)   # 28 days of a leap February

    with pytest.raises(ValueError, match="found 673.*outside the month at 2022-03-01 00:00 UTC"):
        ingest.check_month_entries("e", entries(2022, 2, extra=[dt.datetime(2022, 3, 1)]), 2022, 2)

    with pytest.raises(ValueError, match="found 0"):
        ingest.check_month_entries("e", [], 2022, 2)


# --- small synthetic GRIB1 months, read by the real indexer, reader and de-accumulation ---

GRIB_NY, GRIB_NX = 9, 16
GRIB_PARAMS = {"t2m": 167, "ro": 205}     # ECMWF table 128: GRIB shortNames `2t` and `ro`


def _grib1_message(eccodes, param: int, date: int, hour: int, step: int, values: np.ndarray) -> bytes:
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
    try:
        for key, val in (
            ("centre", 98), ("table2Version", 128), ("indicatorOfParameter", param),
            ("Ni", GRIB_NX), ("Nj", GRIB_NY),
            ("latitudeOfFirstGridPointInDegrees", 90.0), ("latitudeOfLastGridPointInDegrees", -90.0),
            ("longitudeOfFirstGridPointInDegrees", 0.0),
            ("longitudeOfLastGridPointInDegrees", 360.0 - 360.0 / GRIB_NX),
            ("iDirectionIncrementInDegrees", 360.0 / GRIB_NX),
            ("jDirectionIncrementInDegrees", 180.0 / (GRIB_NY - 1)),
            ("dataDate", date), ("dataTime", hour * 100), ("step", step),
            ("bitsPerValue", 24), ("bitmapPresent", 1), ("missingValue", 9999),
        ):
            eccodes.codes_set(gid, key, val)
        eccodes.codes_set_values(gid, np.where(np.isnan(values), 9999.0, values).ravel())
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def _synthetic_cds_month(year: int, month: int, seed: int = 0):
    """One month of `t2m` (instantaneous) and `ro` (accumulated the way CDS serves ERA5-Land:
    a daily ramp from 00 UTC, whose 24 h total is the message valid at 00 UTC of the next day).

    Returns `(messages, seed_message, truth)`: `messages[var]` is the month's GRIB1 messages in
    time order, `seed_message` is `ro` at 23:00 UTC of the day before the month, and
    `truth[var]` the hourly `(T, ny, nx)` values the ingest must give back.
    """
    eccodes = pytest.importorskip("eccodes")
    rng = np.random.default_rng(seed)
    n = calendar.monthrange(year, month)[1] * 24
    t0 = dt.datetime(year, month, 1)
    ocean = np.zeros((GRIB_NY, GRIB_NX), dtype=bool)
    ocean[:, :3] = True

    t2m = 250.0 + 40.0 * rng.random((n, GRIB_NY, GRIB_NX))
    t2m[:, ocean] = np.nan
    msgs = {"t2m": [], "ro": []}
    for k in range(n):
        t = t0 + dt.timedelta(hours=k)
        msgs["t2m"].append(_grib1_message(eccodes, GRIB_PARAMS["t2m"], int(t.strftime("%Y%m%d")), t.hour, 0, t2m[k]))

    # inc[k] is the runoff of the hour that ENDS at t0 + k hours; `before` is the 23 hours
    # of the previous day that precede inc[0] (the hour 23:00 -> 00:00 across the month start).
    inc = rng.uniform(1e-5, 1e-3, (n, GRIB_NY, GRIB_NX))
    inc[5::17] = 0.0                                   # dry hours
    inc[:, ocean] = np.nan
    before = rng.uniform(1e-5, 1e-3, (23, GRIB_NY, GRIB_NX))
    before[:, ocean] = np.nan
    prev = t0 - dt.timedelta(days=1)
    seed_msg = _grib1_message(eccodes, GRIB_PARAMS["ro"], int(prev.strftime("%Y%m%d")), 0, 23, before.sum(axis=0))
    for k in range(n):
        if k == 0:                                     # 24 h total of the previous day
            base, step, acc = prev, 24, before.sum(axis=0) + inc[0]
        else:
            day0 = ((k - 1) // 24) * 24                # index of 00 UTC of the forecast day
            base, step = t0 + dt.timedelta(hours=day0), k - day0
            acc = inc[day0 + 1:k + 1].sum(axis=0)
        msgs["ro"].append(_grib1_message(eccodes, GRIB_PARAMS["ro"], int(base.strftime("%Y%m%d")), 0, step, acc))
    return msgs, seed_msg, {"t2m": t2m, "ro": inc}


class _FakeCDSSource(ingest.CDSGribSource):
    """The real `CDSGribSource` with the CDS API client replaced: `retrieve()` writes the
    given GRIB bytes (the month for the 24-hour request, the seed for the 23:00 request)."""

    def __init__(self, scratch_dir: pathlib.Path, main_bytes: bytes, seed_bytes: bytes = b""):
        self.scratch_dir = pathlib.Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.main_bytes, self.seed_bytes, self.requests = main_bytes, seed_bytes, []

    def _client(self):
        src = self

        class Client:
            def retrieve(self, name, request, target):
                src.requests.append(request)
                is_seed = request["time"] == ["23:00"]
                pathlib.Path(target).write_bytes(src.seed_bytes if is_seed else src.main_bytes)
        return Client()


def test_cds_month_resolves_grib_names_and_seeds_the_first_hour(tmp_path):
    """`2t` in the GRIB is the catalogue's `t2m`, and the accumulated `ro` comes back as
    hourly increments, including 00 UTC of day 1, which needs the previous day's seed."""
    msgs, seed_msg, truth = _synthetic_cds_month(2022, 2)
    main_bytes = b"".join(m for pair in zip(msgs["ro"], msgs["t2m"]) for m in pair)   # interleaved
    grib = tmp_path / "month.grib"
    grib.write_bytes(main_bytes)
    idx = ingest.CDSGribSource._index_grib_offsets(grib)
    assert sorted(idx) == ["ro", "t2m"] and len(idx["t2m"]) == len(idx["ro"]) == FEB_HOURS
    assert idx["ro"][0][:2] == (202202010000, 24) and idx["ro"][-1][:2] == (202202282300, 23)

    src = _FakeCDSSource(tmp_path / "scratch", main_bytes, seed_msg)
    got = {}
    for name, arr in src.iter_month_bundle(["t2m", "ro"], 2022, 2):
        got[name] = arr.copy()
        del arr
    assert list(got) == ["t2m", "ro"]
    assert [r["time"] == ["23:00"] for r in src.requests] == [False, True]
    assert src.requests[1]["year"] == "2022" and src.requests[1]["month"] == "01" and src.requests[1]["day"] == "31"
    assert src.requests[1]["variable"] == ["runoff"]
    assert not list((tmp_path / "scratch").iterdir())                 # downloads are cleaned up
    for name in ("t2m", "ro"):
        assert got[name].shape == (FEB_HOURS, GRIB_NY, GRIB_NX) and got[name].dtype == np.float32
        assert np.array_equal(np.isnan(got[name]), np.isnan(truth[name]))
    assert np.nanmax(np.abs(got["t2m"] - truth["t2m"])) < 1e-3
    assert np.nanmax(np.abs(got["ro"] - truth["ro"])) < 1e-7          # every hour, hour 0 included
    assert np.nanmax(np.abs(got["ro"][0] - truth["ro"][0])) < 1e-7
    assert np.all(got["ro"][5::17][:, :, 3:] == 0.0)                  # dry hours are exact zeros

    # without the seed message the month is refused, not started with a wrong first hour
    wrong_seed = _FakeCDSSource(tmp_path / "scratch2", main_bytes, msgs["ro"][5])
    with pytest.raises(ValueError, match="seed GRIB for ro has no message valid at 2022-01-31 23:00 UTC"):
        list(wrong_seed.iter_month_bundle(["ro"], 2022, 2))


def test_cds_month_with_a_gap_or_cut_short_is_refused(tmp_path):
    msgs, seed_msg, _ = _synthetic_cds_month(2022, 2, seed=1)
    t2m, ro = msgs["t2m"], msgs["ro"]

    # one accumulated message missing in the middle of the month
    src = _FakeCDSSource(tmp_path / "a", b"".join(t2m + ro[:226] + ro[227:]), seed_msg)
    with pytest.raises(ValueError) as e:
        list(src.iter_month_bundle(["t2m", "ro"], 2022, 2))            # nothing is yielded first
    msg = str(e.value)
    assert "ro 2022-02" in msg and "expected 672" in msg and "found 671" in msg
    assert "first gap at 2022-02-10 10:00 UTC" in msg
    assert not list((tmp_path / "a").iterdir())

    # the month stops on day 20 (a month that is not fully published yet)
    src = _FakeCDSSource(tmp_path / "b", b"".join(t2m[:470] + ro[:470]), seed_msg)
    with pytest.raises(ValueError) as e:
        list(src.iter_month_bundle(["t2m"], 2022, 2))
    msg = str(e.value)
    assert "t2m 2022-02" in msg and "expected 672" in msg and "found 470" in msg
    assert "first gap at 2022-02-20 14:00 UTC" in msg

    # a variable that is not in the file at all is still a KeyError naming it
    src = _FakeCDSSource(tmp_path / "c", b"".join(t2m), seed_msg)
    with pytest.raises(KeyError, match="'sd'"):
        list(src.iter_month_bundle(["sd"], 2022, 2))


def test_main_source_cds_resolves_t2m(tmp_path, monkeypatch):
    """`--source cds --vars t2m`: the month is read from GRIB that calls the variable `2t`."""
    msgs, seed_msg, truth = _synthetic_cds_month(2022, 2, seed=2)
    src = _FakeCDSSource(tmp_path / "scratch", b"".join(msgs["t2m"] + msgs["ro"]), seed_msg)
    monkeypatch.setattr(ingest, "CDSGribSource", lambda *a, **k: src)
    out = tmp_path / "out"
    ingest.main(["--source", "cds", "--vars", "t2m", "--start", "2022-02", "--end", "2022-02",
                 "--profiles", "standard", "--out", str(out), "--threads", "1"])
    assert len(src.requests) == 1 and src.requests[0]["variable"] == ["2m_temperature"]   # no seed: not accumulated
    with neve.open_pack(out / "standard" / "t2m" / "t2m_2022-02.nvpk", backend="rust") as pk:
        assert pk.shape == (FEB_HOURS, GRIB_NY, GRIB_NX)
        assert pk.attrs["var"] == "t2m" and pk.attrs["source_provider"] == "cds-grib"
        got = pk[:]
    assert np.array_equal(np.isnan(got), np.isnan(truth["t2m"]))
    assert np.nanmax(np.abs(got - truth["t2m"])) <= 0.1 + 1e-3        # the standard bound for t2m
