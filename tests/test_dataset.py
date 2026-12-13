"""neve.open_dataset on small local month packs (2 hours a day, no network)."""
import pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import neve
from neve import pack, build, dataset
from neve.tiers import PROFILES, TIERS

H = 2


def field(T, seed, offset):
    r = np.random.default_rng(seed)
    y = np.linspace(0, 3, pack.NY)[:, None]; x = np.linspace(0, 6, pack.NX)[None, :]
    base = offset + 20 * np.cos(y) + 5 * np.sin(x)
    return np.stack([base + t * 0.3 + r.normal(0, 0.2, base.shape) for t in range(T)]).astype(np.float32)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Two months (2 days each) of t2m and msl at their 'standard' tiers; keeps the truth."""
    root = tmp_path_factory.mktemp("neve")
    truth = {}
    for v, off in (("t2m", 270.0), ("msl", 101000.0)):
        tier = PROFILES["standard"][v]
        for k, month in enumerate(("2020-01", "2020-02")):
            dates = [f"{month}-01", f"{month}-02"]
            days, blobs = [], []
            for d in range(2):
                x = field(H, seed=10 * k + d, offset=off)
                if v == "t2m":
                    x[:, 300:310, 100:120] = np.nan
                r = build.encode_day(v, x, (tier,))[tier]
                days.append(x); blobs.append(r["blobs"])
            p = root / f"tier{tier}/{v}/2020/{month}.e5c"
            p.parent.mkdir(parents=True, exist_ok=True)
            pack.write(p, dict(var=v, tier=tier, eb=TIERS[v][tier], hours_per_day=H, dates=dates), blobs)
            truth[(v, month)] = np.concatenate(days)
    return root, truth


def full_truth(truth, v):
    return np.concatenate([truth[(v, "2020-01")], truth[(v, "2020-02")]])


@pytest.mark.parametrize("lazy", [True, False])
def test_open_dataset_names_coords_and_bounds(root, lazy):
    r, truth = root
    ds = neve.open_dataset("era5", profile="standard", variables=["2m_temperature", "msl"],
                           start="2020-01-01", end="2020-02-02", root=r, lazy=lazy)
    assert list(ds.data_vars) == ["2m_temperature", "mean_sea_level_pressure"]
    assert ds.sizes == {"time": 8, "latitude": 721, "longitude": 1440}
    assert ds.latitude[0] == 90 and ds.latitude[-1] == -90 and ds.longitude[-1] == 359.75
    assert str(ds.time.values[0])[:13] == "2020-01-01T00" and str(ds.time.values[-1])[:13] == "2020-02-02T12"
    for name, v in (("2m_temperature", "t2m"), ("mean_sea_level_pressure", "msl")):
        a = ds[name]
        eb = TIERS[v][PROFILES["standard"][v]]
        assert a.attrs["error_bound"] == eb and a.attrs["short_name"] == v
        got = a.values.astype(np.float64)
        want = full_truth(truth, v)
        assert np.array_equal(np.isnan(got), np.isnan(want))
        m = ~np.isnan(want)
        assert np.abs(got[m] - want[m]).max() <= eb


def test_lazy_is_dask_and_box_crosses_greenwich(root):
    r, truth = root
    ds = neve.open_dataset(variables="t2m", start="2020-01-02", end="2020-02-01",
                           lat=(49, 61), lon=(350, 2), root=r)
    a = ds["2m_temperature"]
    assert type(a.data).__module__.startswith("dask")
    assert ds.longitude.values[0] == -10 and ds.longitude.values[-1] == 2
    assert np.all(np.diff(ds.longitude.values) == 0.25)              # sorted: sel/slice work
    pt = a.sel(latitude=51.5, longitude=0.1, method="nearest")
    assert float(pt.longitude) == 0 and pt.sizes["time"] == 4
    assert ds.sel(longitude=slice(-1, 1)).sizes["longitude"] == 9
    assert ds.latitude.values.max() <= 61 and ds.latitude.values.min() >= 49
    assert a.sizes["time"] == 4                                   # Jan 2 + Feb 1, 2 hours each
    yi = np.flatnonzero((pack.LAT >= 49) & (pack.LAT <= 61)); xi = pack.lon_index((350, 2))
    want = full_truth(truth, "t2m")[2:6][:, yi][:, :, xi]
    assert np.abs(a.values.astype(np.float64) - want).max() <= TIERS["t2m"][PROFILES["standard"]["t2m"]]


def test_errors_are_clear(root):
    r, _ = root
    with pytest.raises(FileNotFoundError, match="not published"):
        neve.open_dataset(variables=["t2m"], start="2020-03-01", end="2020-03-02", root=r)
    with pytest.raises(KeyError, match="unknown variable"):
        neve.open_dataset(variables=["temperature"], start="2020-01-01", root=r)
    with pytest.raises(ValueError, match="profile"):
        neve.open_dataset(profile="huge", variables=["t2m"], start="2020-01-01", root=r)
    with pytest.raises(ValueError, match="before start"):
        neve.open_dataset(variables=["t2m"], start="2020-02-01", end="2020-01-01", root=r)


def test_profiles_table():
    p = neve.profiles()
    assert set(p) == {"compact", "standard", "fine"}
    assert p["standard"]["2m_temperature"] == 0.1 and len(p["fine"]) == 18


# ---------------------------------------------------------------- reader: ranges and requests

def test_merge_ranges():
    assert pack.merge_ranges([(0, 10), (10, 20), (100, 110)], gap=0) == [(0, 20), (100, 110)]
    assert pack.merge_ranges([(100, 110), (0, 10), (15, 20)], gap=5) == [(0, 20), (100, 110)]
    assert pack.merge_ranges([(0, 10), (0, 10), (5, 8)], gap=0) == [(0, 10)]
    assert pack.merge_ranges([(0, 10), (10, 20)], gap=0, max_request=15) == [(0, 10), (10, 20)]
    assert pack.merge_ranges([(0, 50)], gap=0, max_request=15) == [(0, 50)]


def _spy_pack(path, remote):
    """A Pack whose range reads are recorded; remote=True routes them through the
    concurrent, lock-free path (as for a URL) with a counter of threads used."""
    P = pack.Pack(str(path), backend="numba")
    log = {"reads": [], "threads": set()}
    import threading
    def ranged(a, b):
        log["threads"].add(threading.get_ident())
        with open(path, "rb") as f:
            f.seek(a)
            return f.read(b - a)
    if remote:
        P._ranged = ranged
    inner = P._read
    def spy(off, n):
        log["reads"].append((off, n))
        return inner(off, n)
    P._read = spy
    return P, log


@pytest.mark.parametrize("remote", [False, True])
def test_reads_fetch_exact_ranges_merged_and_concurrent(root, remote):
    r, truth = root
    path = r / f"tier{PROFILES['standard']['msl']}/msl/2020/2020-01.e5c"
    ref = pack.Pack(str(path), backend="numba")
    P, log = _spy_pack(path, remote)
    blob = lambda t, d: (P.data0 + int(P.index[t, d, 0]), int(P.index[t, d, 1]))
    # one tile-day: one request of exactly its bytes
    P.tile_days(5, [1])
    assert log["reads"] == [blob(5, 1)]
    # one tile, both days: adjacent in the file, so one request
    log["reads"].clear()
    P.tile_days(7, [0, 1])
    assert log["reads"] == [(blob(7, 0)[0], blob(7, 0)[1] + blob(7, 1)[1])]
    # many tiles of one day: separate ranges, each exact, nothing else fetched
    log["reads"].clear()
    pack_gap = pack.MERGE_GAP
    pack.MERGE_GAP = 0
    try:
        yi, xi = np.arange(0, 721), np.arange(0, 1440)
        a = P.read_index([1], yi, xi)
    finally:
        pack.MERGE_GAP = pack_gap
    assert sorted(log["reads"]) == sorted(blob(t, 1) for t in range(256))
    assert np.array_equal(a, ref.read_index([1], yi, xi), equal_nan=True)
    if remote:
        assert len(log["threads"]) > 1                       # fetched concurrently


def test_read_index_same_values_all_paths(root):
    """Python path (numba, merged reads) equals the Rust path, for a box across tiles."""
    r, _ = root
    path = r / f"tier{PROFILES['standard']['t2m']}/t2m/2020/2020-02.e5c"
    yi = np.flatnonzero((pack.LAT >= 30) & (pack.LAT <= 70)); xi = pack.lon_index((340, 40))
    a = pack.Pack(str(path), backend="numba").read_index(None, yi, xi)
    pytest.importorskip("neve_rs")
    b = pack.Pack(str(path), backend="rust").read_index(None, yi, xi)
    P = pack.Pack(str(path), backend="rust")
    P._rs_pack = False                                       # Rust decoding of fetched bytes
    c = P.read_index(None, yi, xi)
    assert np.array_equal(a, b, equal_nan=True) and np.array_equal(a, c, equal_nan=True)


def test_head_read_covers_a_31_day_index():
    # preamble + a ~1 kB header + the index of a 31-day month in one read
    assert pack.HEAD_READ >= 42 + 4096 + len(pack.TILES) * 31 * 3 * 8


def test_observers_see_reads_and_decodes(root):
    r, _ = root
    path = r / f"tier{PROFILES['standard']['msl']}/msl/2020/2020-01.e5c"
    seen = []
    obs = lambda kind, **i: seen.append((kind, i))
    pack.add_observer(obs)
    try:
        P = pack.Pack(str(path), backend="numba")
        P.tile_days(3, [0, 1])
    finally:
        pack.remove_observer(obs)
    reads = [i for k, i in seen if k == "read"]
    dec = [i for k, i in seen if k == "decode"]
    assert all(i["local"] for i in reads) and sum(i["bytes"] for i in reads[1:]) == int(P.index[3, :, 1].sum())
    assert sum(i["blobs"] for i in dec) == 2


# ---------------------------------------------------------------- times

def test_times_with_offsets_are_utc(root):
    r, truth = root
    ds = neve.open_dataset(variables="msl", times=["2020-01-01T14:00+02:00"], lat=(40, 50), lon=(0, 10),
                           root=r, lazy=False)
    assert str(ds.time.values[0])[:13] == "2020-01-01T12"   # 14:00+02:00 is 12 UTC
    ds = neve.open_dataset(variables="msl", start="2020-01-01T13:00+01:00", end="2020-01-02T01:00+01:00",
                           lat=(40, 50), lon=(0, 10), root=r, lazy=False)
    assert [str(t)[:13] for t in ds.time.values] == ["2020-01-01T12", "2020-01-02T00"]
    with pytest.raises(ValueError, match="mix"):
        neve.open_dataset(variables="msl", times=["2020-01-01T12+01:00", "2020-01-01T13"], root=r, lazy=False)
    with pytest.raises(ValueError, match="offset"):
        neve.open_dataset(variables="msl", start="2020-01-01T12+01:00", end="2020-01-02", root=r, lazy=False)
    with pytest.raises(TypeError, match="list"):
        neve.open_dataset(variables="msl", times="2020-01-01T12", root=r, lazy=False)
    with pytest.raises(ValueError, match="NaT"):
        neve.open_dataset(variables="msl", times=[np.datetime64("NaT", "ns")], root=r, lazy=False)
    with pytest.raises(ValueError, match="on the hour"):
        neve.open_dataset(variables="msl", times=["2020-01-01T12:30"], root=r, lazy=False)
    # mixed precision is fine
    ds = neve.open_dataset(variables="msl", times=["2020-01-01T12:00", "2020-01-02"], root=r,
                           lat=(40, 41), lon=(0, 1), lazy=False)
    assert ds.sizes["time"] == 2
    with pytest.warns(dataset.MissingTimesWarning):          # 2 hours a day: 05 is not in the data
        neve.open_dataset(variables="msl", times=["2020-01-01T00", "2020-01-01T05"], root=r,
                          lat=(40, 41), lon=(0, 1), lazy=False)


def test_month_and_year_ends():
    s, e = dataset._time_range("2016-01-05", "2016-02")
    assert str(e) == "2016-02-29 23:00:00"
    s, e = dataset._time_range("2016-01-05", "2016")
    assert str(e) == "2016-12-31 23:00:00"
    s, e = dataset._time_range("2016-01-05", "2016-01-07")
    assert str(e) == "2016-01-07 23:00:00"


def test_times_open_only_the_months_needed(root, tmp_path):
    """times in January and March read fine although February is not there."""
    r, truth = root
    tier = PROFILES["standard"]["msl"]
    for m in ("2020-01", "2020-03"):
        src = r / f"tier{tier}/msl/2020/2020-01.e5c"
        dst = tmp_path / f"tier{tier}/msl/2020/{m}.e5c"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if m == "2020-01":
            dst.write_bytes(src.read_bytes())
        else:                                                # same blobs, March dates
            P = pack.Pack(str(src), backend="numba")
            blobs = [[bytes(P._read(P.data0 + int(P.index[t, d, 0]), int(P.index[t, d, 1])))
                      for t in range(256)] for d in range(2)]
            pack.write(dst, dict(var="msl", tier=tier, eb=TIERS["msl"][tier], hours_per_day=H,
                                 dates=["2020-03-01", "2020-03-02"]), blobs)
    ds = neve.open_dataset(variables="msl", times=["2020-01-02T00", "2020-03-01T12"], root=tmp_path,
                           lat=(40, 41), lon=(0, 1), lazy=False)
    assert [str(t)[:13] for t in ds.time.values] == ["2020-01-02T00", "2020-03-01T12"]
    with pytest.raises(FileNotFoundError, match="2020-02"):
        neve.open_dataset(variables="msl", start="2020-01-02", end="2020-03-01", root=tmp_path, lazy=False)


def test_listing_and_pack_caches(root, tmp_path, monkeypatch):
    r, _ = root
    dataset.clear_caches()
    path = str(r / f"tier{PROFILES['standard']['msl']}/msl/2020/2020-01.e5c")
    assert dataset.open_pack(path) is dataset.open_pack(path)
    # a month published after the first listing shows up once the listing expires
    d = tmp_path / "x"
    d.mkdir()
    assert "a" not in dataset.listdir(str(d))
    (d / "a").write_text("")
    assert "a" not in dataset.listdir(str(d))                 # cached
    monkeypatch.setattr(dataset, "LISTING_TTL", 0.0)
    assert "a" in dataset.listdir(str(d))


def test_one_hugging_face_file_system_for_all_threads():
    pytest.importorskip("huggingface_hub")
    import threading
    got = []
    def f():
        got.append(pack.url_to_fs("hf://datasets/pgodlews/neve-era5/tier3/msl/2005/2005-08.e5c"))
    for _ in range(3):
        t = threading.Thread(target=f); t.start(); t.join()
    assert len({id(fs) for fs, _ in got}) == 1
    assert got[0][1] == "datasets/pgodlews/neve-era5/tier3/msl/2005/2005-08.e5c"


def test_lon_labels_increase_across_greenwich():
    for box, first, last in [((350, 10), -10, 10), ((-1, 1), -1, 1), ((0, 1), 0, 1),
                             ((10, 20), 10, 20), ((-5, -1), 355, 359), ((180, 539.75), -180, 179.75)]:
        v = pack.lon_labels(pack.lon_index(box))
        assert (v[0], v[-1]) == (first, last), box
        assert np.all(np.diff(v) == 0.25), box
        assert np.array_equal(v % 360, pack.LON[pack.lon_index(box)]), box
    assert np.array_equal(pack.lon_labels(pack.lon_index((0, 360))), pack.LON)


def test_lazy_day_reads_only_that_day(root):
    """A lazy read of one day fetches that day's tile-days, as an eager read does, not the
    whole month's (chunks are tile x the days holding a requested hour)."""
    r, _ = root
    got = []
    obs = lambda kind, **i: got.append(i["bytes"]) if kind == "read" else None
    def read_bytes(**kw):
        got.clear()
        from neve import dataset as D
        with D._cache_lock:
            D._pack_cache.clear()                    # each read opens its month file itself
        pack.add_observer(obs)
        try:
            ds = neve.open_dataset(variables="t2m", root=r, **kw).load()
        finally:
            pack.remove_observer(obs)
        return sum(got), ds
    day_lazy, a = read_bytes(start="2020-01-02", end="2020-01-02", lazy=True)
    day_eager, b = read_bytes(start="2020-01-02", end="2020-01-02", lazy=False)
    month_lazy, c = read_bytes(start="2020-01-01", end="2020-01-31", lazy=True)
    assert np.array_equal(a["2m_temperature"].values, b["2m_temperature"].values, equal_nan=True)
    assert np.array_equal(a.time.values, b.time.values)
    assert np.array_equal(c["2m_temperature"].sel(time=a.time).values, a["2m_temperature"].values, equal_nan=True)
    assert day_lazy == day_eager < month_lazy
