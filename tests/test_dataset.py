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
    assert ds.longitude.values[0] == 350 and ds.longitude.values[-1] == 2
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
