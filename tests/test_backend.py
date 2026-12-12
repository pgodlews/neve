"""Rust bindings (neve_rs) against the numba reference decoder: bit-identical values,
NaN positions included. Skipped when neve_rs is not installed.

Real data: set NEVE_TEST_HF_CACHE to a cache folder to also compare two real months
from Hugging Face (about 100 MB of small files are downloaded once)."""
import os, pathlib, shutil, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import neve
from neve import backend, pack
from conftest import MONTHS, VARS, H, pack_path

neve_rs = pytest.importorskip("neve_rs")


def bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype == np.float32 and \
        np.array_equal(a.view(np.uint32), b.view(np.uint32))


BOXES = [dict(), dict(lat=(49.5, 61), lon=(350, 10)), dict(lat=(-90, -89.5), lon=(0, 0)),
         dict(lat=(-10, 30), lon=(100, 100.5)), dict(lon=(-180, 180)), dict(lat=(0, 0), lon=(359, 1))]


@pytest.mark.parametrize("v", VARS)
@pytest.mark.parametrize("month", list(MONTHS))
def test_pack_read_parity(neve_root, v, month):
    root, truth = neve_root
    p = pack_path(root, v, month)
    rs, nb = pack.Pack(str(p), backend="rust"), pack.Pack(str(p), backend="numba")
    assert rs.backend == "rust" and nb.backend == "numba" and rs._rs is not None
    for box in BOXES:
        for days in (None, [1], [1, 0]):
            a, la, lo = rs.read(days=days, **box)
            b, lb, lob = nb.read(days=days, **box)
            assert bits_equal(a, b), (box, days)
            assert np.array_equal(la, lb) and np.array_equal(lo, lob)
    full, _, _ = nb.read()
    want = np.concatenate([truth[(v, d)] for d in MONTHS[month]])
    assert np.array_equal(np.isnan(full), np.isnan(want))        # NaN positions are ERA5's


@pytest.mark.parametrize("v", ["sst", "tp"])
def test_tiles_and_remote_bytes_parity(neve_root, v):
    root, _ = neve_root
    p = pack_path(root, v, "2020-01")
    nb = pack.Pack(str(p), backend="numba")
    rs = pack.Pack(str(p), backend="rust")
    url = pack.Pack("file://" + str(p), backend="rust")       # fsspec read, Rust decode of the bytes
    assert url._rs is None
    raw = neve_rs.Pack(str(p))
    for t in (0, 15, 133, 255):
        want = nb.tile_days(t, [0, 1])
        for got in (rs.tile_days(t, [0, 1]), url.tile_days(t, [0, 1], threads=2)):
            assert all(bits_equal(a, b) for a, b in zip(got, want))
        assert bits_equal(raw.tile(t, 1), want[1])
        assert bits_equal(raw.tile_days(t, [1, 0]), np.concatenate([want[1], want[0]]))
    many = raw.read_tiles([3, 200], days=[1])
    assert bits_equal(many[0], nb.tile_days(3, [1])[0]) and bits_equal(many[1], nb.tile_days(200, [1])[0])


def test_rs_hours_and_degrees(neve_root):
    root, _ = neve_root
    p = pack_path(root, "sst", "2020-02")
    raw = neve_rs.Pack(str(p))
    full, _, _ = pack.Pack(str(p), backend="numba").read()
    assert raw.dates == MONTHS["2020-02"] and raw.hours_per_day == H and raw.header["var"] == "sst"
    assert bits_equal(raw.read(), full)
    assert bits_equal(raw.read(hours=(1, 3)), full[1:3])
    assert bits_equal(raw.read(hours=(1, 2), threads=1), full[1:2])
    yi = np.flatnonzero((pack.LAT >= 35) & (pack.LAT <= 72))
    xi = pack.lon_index((350, 40))
    assert bits_equal(raw.read(days=[1], lat=(35, 72), lon=(350, 40)), full[H:][:, yi][:, :, xi])
    la, lo = raw.coords(lat=(35, 72), lon=(350, 40))
    assert np.array_equal(la, pack.LAT[yi]) and np.array_equal(lo, pack.LON[xi])
    assert raw.verify() == 256 * 2


def test_decode_into_many_packs(neve_root):
    root, _ = neve_root
    ps = [neve_rs.Pack(str(pack_path(root, v, "2020-01"))) for v in VARS]
    nb = [pack.Pack(str(pack_path(root, v, "2020-01")), backend="numba") for v in VARS]
    cols = list(range(1430, 1440)) + list(range(0, 50))
    out = np.full((3, len(VARS), 40, len(cols)), -1, np.float32)
    # day 0 hour 1 then day 1 hours 0-1 -> output times 0..2, one channel per variable
    items = [it for c, p in enumerate(ps) for it in ((p, 0, 1, 2, 0, c), (p, 1, 0, 2, 1, c))]
    neve_rs.decode_into(items, (100, 140), cols, out, threads=4)
    for c, P in enumerate(nb):
        want = P.read_index(None, np.arange(100, 140), np.array(cols))[1:]
        assert bits_equal(out[:, c], want)
    with pytest.raises(ValueError, match="two items"):
        neve_rs.decode_into(items + [items[0]], (100, 140), cols, out)
    with pytest.raises(ValueError, match="outside"):
        neve_rs.decode_into([(ps[0], 0, 0, 2, 2, 0)], (100, 140), cols, out)
    with pytest.raises(ValueError, match="C-contiguous"):
        neve_rs.decode_into(items, (100, 140), cols, np.zeros((3, 4, 40, 120), np.float32)[:, :, :, ::2])


def test_decode_into_refuses_non_c_order_and_wrapping_offsets(neve_root):
    """Review (blocker): a Fortran-ordered `out` passed the contiguity check and the
    C-order offsets scattered the values; an output-time offset near 2^64 wrapped the
    bounds check and panicked. Both are refused before any decoding."""
    root, _ = neve_root
    p = neve_rs.Pack(str(pack_path(root, "t2m", "2020-01")))
    cols = list(range(0, 50))
    ref = np.zeros((2, 1, 40, 50), np.float32)
    neve_rs.decode_into([(p, 0, 0, 2, 0, 0)], (100, 140), cols, ref)
    for bad in (np.asfortranarray(np.zeros((2, 1, 40, 50), np.float32)),
                np.zeros((50, 40, 1, 2), np.float32).T):
        with pytest.raises(ValueError, match="C-contiguous"):
            neve_rs.decode_into([(p, 0, 0, 2, 0, 0)], (100, 140), cols, bad)
        assert not bad.any()
    out = np.zeros((2, 1, 40, 50), np.float32)
    for t_off in (2**64 - 1, 2**64 - 2, 2**63):
        with pytest.raises((ValueError, OverflowError)):
            neve_rs.decode_into([(p, 0, 0, 2, t_off, 0)], (100, 140), cols, out)
    neve_rs.decode_into([(p, 0, 0, 2, 0, 0)], (100, 140), cols, out)
    assert bits_equal(out, ref)


def test_corruption_is_refused_by_both(neve_root, tmp_path):
    root, _ = neve_root
    src = pack_path(root, "t2m", "2020-01")
    bad = tmp_path / "bad.e5c"
    shutil.copy(src, bad)
    P = pack.Pack(str(src), backend="numba")
    off = P.data0 + int(P.index[7, 1, 0]) + int(P.index[7, 1, 1]) // 2
    b = bytearray(bad.read_bytes())
    b[off] ^= 0x10
    bad.write_bytes(bytes(b))
    for be in ("numba", "rust"):
        Q = pack.Pack(str(bad), backend=be)
        assert len(Q.tile_days(6, [0, 1])) == 2               # other tiles still read
        with pytest.raises(ValueError, match="digest"):
            Q.tile_days(7, [1])
    with pytest.raises(neve_rs.IntegrityError):
        neve_rs.Pack(str(bad)).tile(7, 1)
    with pytest.raises(IndexError):
        neve_rs.Pack(str(src)).tile(256, 0)


def test_backend_selection(neve_root, monkeypatch):
    root, _ = neve_root
    p = str(pack_path(root, "msl", "2020-01"))
    monkeypatch.setenv("NEVE_BACKEND", "numba")
    assert neve.get_backend() == "numba" and pack.Pack(p).backend == "numba"
    monkeypatch.setenv("NEVE_BACKEND", "rust")
    assert pack.Pack(p).backend == "rust"
    monkeypatch.setenv("NEVE_BACKEND", "auto")
    assert pack.Pack(p).backend == "rust"
    neve.set_backend("numba")
    try:
        assert pack.Pack(p).backend == "numba"
        assert pack.Pack(p, backend="rust").backend == "rust"
    finally:
        neve.set_backend(None)
    monkeypatch.setenv("NEVE_BACKEND", "fortran")
    with pytest.raises(ValueError):
        pack.Pack(p)


def test_rust_required_but_missing(monkeypatch):
    monkeypatch.setattr(backend, "_rs", None)
    monkeypatch.setattr(backend, "_rs_error", ImportError("no module named neve_rs"))
    assert backend.resolve("auto") == "numba"
    with pytest.raises(ImportError, match="neve\\[fast\\]"):
        backend.resolve("rust")


@pytest.mark.parametrize("lazy", [True, False])
def test_open_dataset_same_bits_both_backends(neve_root, monkeypatch, lazy):
    root, _ = neve_root
    out = {}
    for be in ("numba", "rust"):
        monkeypatch.setenv("NEVE_BACKEND", be)
        ds = neve.open_dataset(variables=["t2m", "sst", "tp"], start="2020-01-30", end="2020-02-02",
                               lat=(40, 70), lon=(340, 30), root=root, lazy=lazy)
        out[be] = {k: ds[k].values for k in ds.data_vars}
    for k in out["rust"]:
        assert bits_equal(out["rust"][k], out["numba"][k]), k


# ---------------------------------------------------------------------- real months

REAL = [("sst", 4), ("swh", 3), ("t2m", 2)]


@pytest.fixture(scope="module")
def real_files():
    cache = os.environ.get("NEVE_TEST_HF_CACHE")
    if not cache:
        pytest.skip("set NEVE_TEST_HF_CACHE to compare real Hugging Face months")
    from huggingface_hub import hf_hub_download
    out = []
    for m in ("1979-01", "1979-02"):
        for v, t in REAL:
            out.append(hf_hub_download("pgodlews/neve-era5", f"tier{t}/{v}/{m[:4]}/{m}.e5c",
                                       repo_type="dataset", cache_dir=cache))
    return out


def test_real_months_parity(real_files):
    for f in real_files:
        rs, nb = pack.Pack(f, backend="rust"), pack.Pack(f, backend="numba")
        last = len(nb.dates) - 1
        for days in ([0], [last]):
            a, _, _ = rs.read(days=days)
            b, _, _ = nb.read(days=days)
            assert bits_equal(a, b), (f, days)
        box = dict(days=[3], lat=(-60, -20), lon=(300, 30))
        assert bits_equal(rs.read(**box)[0], nb.read(**box)[0])
