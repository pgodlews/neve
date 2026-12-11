"""neve.training on the small synthetic tree from conftest.py (4 days, 2 hours a day)."""
import collections, json, pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import neve
from neve import pack
from neve.training import NeveStream, load_stats
from neve.tiers import PROFILES, TIERS

VARS = ["2m_temperature", "sea_surface_temperature", "total_precipitation", "msl"]
NAMES = ["2m_temperature", "sea_surface_temperature", "total_precipitation", "mean_sea_level_pressure"]
START, END = "2020-01-30", "2020-02-02"
HOURS = 8                                            # 4 days x 2 hours


def stream(root, **kw):
    kw.setdefault("meta", True)
    return NeveStream(VARS, "standard", kw.pop("start", START), kw.pop("end", END), root=root, **kw)


def key(s):
    return (int(s["time"]), int(s["patch"]))


@pytest.fixture(scope="module")
def ref(neve_root):
    """open_dataset over the whole range (the reference the samples must equal)."""
    root, _ = neve_root
    ds = neve.open_dataset(variables=VARS, start=START, end=END, root=root, lazy=False)
    hours = ds.time.values.astype("datetime64[h]").astype(np.int64)
    return {int(h): np.stack([ds[n].values[i] for n in NAMES]) for i, h in enumerate(hours)}


def bits_equal(a, b):
    return a.shape == b.shape and np.array_equal(np.asarray(a, np.float32).view(np.uint32),
                                                 np.asarray(b, np.float32).view(np.uint32))


def test_info_and_error_bounds(neve_root):
    root, _ = neve_root
    s = stream(root)
    assert s.channels == NAMES
    for n, v in zip(NAMES, ["t2m", "sst", "tp", "msl"]):
        assert s.error_bounds[n] == TIERS[v][PROFILES["standard"][v]]
    assert s.units["mean_sea_level_pressure"] == "Pa" and s.units["2m_temperature"] == "K"
    assert s.sample_shape == (4, 721, 1440) and s.num_samples_total == HOURS == len(s)
    assert s.H == 2 and s.describe()["units_per_epoch"] == 4


def test_global_samples_equal_open_dataset(neve_root, ref):
    root, _ = neve_root
    got = list(stream(root, shuffle=False))
    assert [key(s)[0] for s in got] == sorted(ref)
    for s in got:
        assert s["x"].shape == (4, 721, 1440) and s["x"].dtype == np.float32
        assert bits_equal(s["x"], ref[int(s["time"])])
        assert s["row"] == 0 and s["col"] == 0


@pytest.mark.parametrize("box", [dict(), dict(lat=(20, 70), lon=(330, 40)), dict(lat=(-30, 10), lon=(100, 180))])
def test_patches_and_boxes_equal_open_dataset(neve_root, ref, box):
    root, _ = neve_root
    s = stream(root, patch=(64, 96), patches_per_hour=3, seed=5, **box)
    yb, cb = s.coords()
    n = 0
    for smp in s:
        r, c = int(smp["row"]), int(smp["col"])
        rows = np.arange(r, r + 64)
        cols = (c + np.arange(96)) % 1440
        assert bits_equal(smp["x"], ref[int(smp["time"])][:, rows][:, :, cols])
        # inside the box (patches wrap round the globe only when the box is the whole globe)
        assert set(pack.LAT[rows]) <= set(yb) and set(pack.LON[cols]) <= set(cb)
        n += 1
    assert n == HOURS * 3 == len(s)


def test_box_without_patch(neve_root, ref):
    root, _ = neve_root
    s = stream(root, lat=(49.5, 61), lon=(350, 10), shuffle=False)
    yi = np.flatnonzero((pack.LAT >= 49.5) & (pack.LAT <= 61))
    xi = pack.lon_index((350, 10))
    for smp in s:
        assert bits_equal(smp["x"], ref[int(smp["time"])][:, yi][:, :, xi])


def test_windows_cross_days_and_months(neve_root, ref):
    root, _ = neve_root
    s = stream(root, window=3, window_step=1, patch=(32, 32), seed=1)
    got = list(s)
    # 8 steps of 12 h; a window of 3 needs 2 more steps: 6 anchors
    assert len(got) == 6 == len(s)
    for smp in got:
        t = int(smp["time"])
        r, c = int(smp["row"]), int(smp["col"])
        assert smp["x"].shape == (3, 4, 32, 32)
        for k in range(3):
            want = ref[t + 12 * k][:, r:r + 32][:, :, (c + np.arange(32)) % 1440]
            assert bits_equal(smp["x"][k], want)
    assert {int(g["time"]) for g in got} == set(sorted(ref)[:6])


def test_hours_of_day_and_partial_range(neve_root, ref):
    root, _ = neve_root
    s = stream(root, hours_of_day=[12], patch=(16, 16))
    assert sorted(key(x)[0] % 24 for x in s) == [12] * 4
    s = stream(root, start="2020-01-31T12", end="2020-02-01T00", patch=(16, 16))
    assert sorted(key(x)[0] for x in s) == sorted(ref)[3:5]


@pytest.mark.parametrize("world,workers", [(1, 1), (1, 3), (2, 1), (2, 2), (3, 2)])
def test_sharding_covers_every_sample_once(neve_root, world, workers):
    root, _ = neve_root
    seen = collections.Counter()
    lens = 0
    for rank in range(world):
        s = stream(root, patch=(16, 32), patches_per_hour=2, rank=rank, world_size=world, seed=3)
        s.set_epoch(4)
        lens += len(s)
        for w in range(workers):
            for smp in s.iter_samples(w, workers):
                seen[key(smp)] += 1
    full = {(t, j) for t in stream(root).step_time.astype(np.int64).tolist()[:HOURS] for j in range(2)}
    assert set(seen) == full and set(seen.values()) == {1} and lens == len(full)


def test_even_ranks(neve_root):
    root, _ = neve_root
    ns = [len(stream(root, patch=(16, 16), rank=r, world_size=3, even=True)) for r in range(3)]
    assert ns == [2, 2, 2]                         # 4 units of 2 samples: one dropped


def test_determinism_and_epochs(neve_root):
    root, _ = neve_root

    def run(epoch=0, seed=0, prefetch=1, backend=None):
        s = stream(root, patch=(24, 48), patches_per_hour=2, seed=seed, prefetch=prefetch, backend=backend)
        s.set_epoch(epoch)
        return [(key(x), int(x["row"]), int(x["col"]), x["x"]) for x in s]

    a, b = run(), run(prefetch=0)
    assert [x[:3] for x in a] == [x[:3] for x in b]
    assert all(bits_equal(x[3], y[3]) for x, y in zip(a, b))
    c = run(epoch=1)
    assert [x[0] for x in c] != [x[0] for x in a]                    # new order
    assert sorted(x[0] for x in c) == sorted(x[0] for x in a)        # same samples
    assert [x[1:3] for x in c] != [x[1:3] for x in a]                # new patch positions
    d = run(seed=1)
    assert [x[:3] for x in d] != [x[:3] for x in a]


def test_rust_and_numba_streams_identical(neve_root):
    pytest.importorskip("neve_rs")
    root, _ = neve_root
    out = {}
    for be in ("rust", "numba"):
        s = stream(root, patch=(40, 80), lat=(-60, 60), seed=2, backend=be, window=2)
        out[be] = [(key(x), x["x"]) for x in s]
    assert [k for k, _ in out["rust"]] == [k for k, _ in out["numba"]]
    assert all(bits_equal(a, b) for (_, a), (_, b) in zip(out["rust"], out["numba"]))


def test_normalisation_and_stats(neve_root, ref, tmp_path):
    root, _ = neve_root
    p = tmp_path / "stats.json"
    st = stream(root).compute_stats(n_days=2, path=p)
    assert p.exists() and set(st["variables"]) == set(NAMES) and len(st["days"]) == 2
    assert 260 < st["variables"]["2m_temperature"]["mean"] < 300
    stats = load_stats(p, NAMES)
    s = stream(root, normalize=True, stats=p, patch=(32, 64), fill_nan=0.0)
    mean = np.array([stats[n]["mean"] for n in NAMES], np.float32)[:, None, None]
    std = np.array([stats[n]["std"] for n in NAMES], np.float32)[:, None, None]
    for smp in s:
        r, c = int(smp["row"]), int(smp["col"])
        raw = ref[int(smp["time"])][:, r:r + 32][:, :, (c + np.arange(64)) % 1440]
        want = (raw - mean) / std
        want[np.isnan(want)] = 0
        assert bits_equal(smp["x"], want)
    eb = s.error_bounds_normalized
    assert eb["2m_temperature"] == pytest.approx(s.error_bounds["2m_temperature"] / stats["2m_temperature"]["std"])
    # automatic: computed once, saved next to the data, then reused
    a = stream(root, normalize=True, stats_days=2, cache_dir=tmp_path / "c")
    files = list((tmp_path / "c").glob("neve-stats-*.json"))
    assert len(files) == 1
    b = stream(root, normalize=True, stats_days=2, cache_dir=tmp_path / "c")
    assert a.stats == b.stats == load_stats(json.loads(files[0].read_text()))
    with pytest.raises(KeyError):
        load_stats({"t2m": (1, 2)}, NAMES)


def test_numpy_batches(neve_root):
    root, _ = neve_root
    s = stream(root, patch=(8, 8), meta=False)
    bs = list(s.batches(3))
    assert [b.shape for b in bs] == [(3, 4, 8, 8)] * 2 + [(2, 4, 8, 8)]
    s = stream(root, patch=(8, 8))
    b = next(s.batches(4, drop_last=True))
    assert b["x"].shape == (4, 4, 8, 8) and b["time"].shape == (4,)


def test_missing_months(neve_root):
    root, _ = neve_root
    with pytest.raises(FileNotFoundError, match="not published"):
        stream(root, end="2020-03-02")
    s = stream(root, end="2020-03-02", missing="skip", patch=(8, 8))
    assert len(s) == HOURS
    with pytest.raises(FileNotFoundError, match="missing from"):
        stream(root, start="2020-01-29")


def test_pickles_for_worker_processes(neve_root):
    import pickle
    root, _ = neve_root
    s = stream(root, patch=(8, 8))
    next(iter(s))
    t = pickle.loads(pickle.dumps(s))
    assert [key(x) for x in t] == [key(x) for x in s]


# ---------------------------------------------------------------------- PyTorch

def test_torch_dataloader(neve_root):
    torch = pytest.importorskip("torch")
    from neve.training import NeveDataset
    root, _ = neve_root
    ds = NeveDataset(VARS, "standard", START, END, root=root, patch=(16, 32), patches_per_hour=2, meta=True)
    assert isinstance(ds, torch.utils.data.IterableDataset)
    assert ds.channels == NAMES and ds.error_bounds["mean_sea_level_pressure"] == 5.0
    seen = collections.Counter()
    for workers in (0, 2):
        ds.set_epoch(workers)
        dl = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=workers)
        batches = list(dl)
        assert all(b["x"].shape[1:] == (4, 16, 32) and b["x"].dtype == torch.float32 for b in batches)
        keys = [(int(t), int(j)) for b in batches for t, j in zip(b["time"], b["patch"])]
        assert len(keys) == len(set(keys)) == len(ds) == HOURS * 2
        seen[workers] = len(keys)
    plain = NeveDataset(VARS, "standard", START, END, root=root, patch=(8, 8))
    x = next(iter(torch.utils.data.DataLoader(plain, batch_size=2)))
    assert isinstance(x, torch.Tensor) and x.shape == (2, 4, 8, 8)


# ---------------------------------------------------------------------- real data

def test_hugging_face_months_across_a_month_boundary():
    """With NEVE_TEST_HF_CACHE: two real months from Hugging Face (small files only)."""
    import os
    cache = os.environ.get("NEVE_TEST_HF_CACHE")
    if not cache:
        pytest.skip("set NEVE_TEST_HF_CACHE to read real Hugging Face months")
    s = NeveStream(["sst", "significant_height_of_combined_wind_waves_and_swell"], "standard",
                   "1979-01-31", "1979-02-01", cache_dir=cache, patch=(64, 96), window=2, meta=True)
    assert s.revision_sha and len(s) == 47 and s.error_bounds["sea_surface_temperature"] == 0.01
    n = 0
    for smp in s:
        t = np.datetime64(int(smp["time"]), "h")
        r, c = int(smp["row"]), int(smp["col"])
        for k in range(2):
            tk = t + np.timedelta64(k, "h")
            day = str(tk.astype("datetime64[D]"))
            for ch, v in enumerate(["sst", "swh"]):
                P = pack.Pack(s.local_path(v, PROFILES["standard"][v], day[:7]), backend="numba")
                h = int((tk - np.datetime64(day, "h")).astype(int))
                want = P.read_index([P.dates.index(day)], np.arange(r, r + 64), (c + np.arange(96)) % 1440)[h]
                assert bits_equal(smp["x"][k, ch], want)
        n += 1
        if n == 6:
            break
