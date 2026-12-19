"""The Rust paths of neve.geo (neve-rs >= 0.5) against the NumPy ones they replace."""
import numpy as np
import pytest

from neve import geo

rs = geo._rs()
pytestmark = pytest.mark.skipif(rs is None, reason="neve_rs with the geo functions (0.5+) is not installed")


@pytest.fixture
def numpy_only(monkeypatch):
    monkeypatch.setattr(geo, "_USE_RUST", False)


def _both(monkeypatch, f):
    fast = f()
    monkeypatch.setattr(geo, "_USE_RUST", False)
    slow = f()
    monkeypatch.setattr(geo, "_USE_RUST", True)
    return fast, slow


RNG = np.random.default_rng(7)
# (crs, x range, y range) of points well inside each projection's area
AREAS = {
    27700: ((1e5, 6.5e5), (1e4, 1.2e6)),
    2157: ((4.2e5, 7.8e5), (5.2e5, 9.6e5)),
    32630: ((2e5, 8e5), (5.4e6, 6.6e6)),
    32733: ((2e5, 8e5), (7e6, 9.5e6)),
    3857: ((-2e6, 2e6), (-8e6, 8e6)),
}


@pytest.mark.parametrize("epsg", sorted(AREAS))
def test_transform_matches_numpy(monkeypatch, epsg):
    (x0, x1), (y0, y1) = AREAS[epsg]
    x, y = RNG.uniform(x0, x1, 5000), RNG.uniform(y0, y1, 5000)
    (lon, lat), (lon_n, lat_n) = _both(monkeypatch, lambda: geo.to_lonlat(x, y, epsg, engine="builtin"))
    assert np.abs(lon - lon_n).max() < 1e-10 and np.abs(lat - lat_n).max() < 1e-10
    (bx, by), (bx_n, by_n) = _both(monkeypatch, lambda: geo.from_lonlat(lon, lat, epsg, engine="builtin"))
    assert np.abs(bx - bx_n).max() < 1e-6 and np.abs(by - by_n).max() < 1e-6  # metres
    # between two projected grids too
    if epsg != 27700:
        (px, py), (px_n, py_n) = _both(monkeypatch, lambda: geo.transform(x, y, epsg, 27700 if epsg == 2157 else 3857,
                                                                          engine="builtin"))
        assert np.nanmax(np.abs(px - px_n)) < 1e-6 and np.nanmax(np.abs(py - py_n)) < 1e-6


def test_os_worked_example():
    # Ordnance Survey guide, C.1 (OSGB36 latitude/longitude to grid, no datum shift): the
    # Rust projection reproduces it through the WGS84 round trip within the Helmert's
    # own consistency, and the eastings/northings path is exact
    e, n = 651409.903, 313177.270
    lon, lat = geo.to_lonlat(e, n, 27700, engine="builtin")
    e2, n2 = geo.from_lonlat(lon, lat, 27700, engine="builtin")
    assert abs(e2 - e) < 0.01 and abs(n2 - n) < 0.01


def test_shapes(monkeypatch):
    a = geo.to_lonlat(530425.0, 180800.0, 27700, engine="builtin")
    b = geo.to_lonlat(np.full((3, 4), 530425.0), np.full((3, 4), 180800.0), 27700, engine="builtin")
    assert np.ndim(a[0]) == 0 and isinstance(float(a[0]), float)
    assert b[0].shape == (3, 4) and np.allclose(b[0], a[0])
    c = geo.to_lonlat([530425.0, 530425.0], 180800.0, 27700, engine="builtin")  # broadcast
    assert c[0].shape == (2,)


def test_unknown_crs_falls_back():
    with pytest.raises(ValueError, match="not built in"):
        geo.transform([1.0], [2.0], "EPSG:2154", "EPSG:4326", engine="builtin")


def test_grid_references_match_python(monkeypatch):
    e, n = RNG.uniform(0, 7e5, 20000), RNG.uniform(0, 1.3e6, 20000)
    e[:5] = [0.0, 699999.999, 530425.0, 530000.0, 5000.0]
    n[:5] = [0.0, 1299999.999, 180800.0, 180000.0, 9999.5]
    for digits, sep in ((10, " "), (6, ""), (0, " "), (2, "-")):
        fast, slow = _both(monkeypatch, lambda: geo.bng_refs(e, n, digits, sep))
        assert fast == slow == [geo.bng_ref(a, b, digits, sep) for a, b in zip(e[:50], n[:50])] + slow[50:]
    for size in (100000, 10000, 5000, 1000, 100, 10, 1):
        fast, slow = _both(monkeypatch, lambda: geo.bng_tiles(e, n, size))
        assert fast == slow
    refs = geo.bng_refs(e, n, 6, " ") + geo.bng_tiles(e, n, 5000) + ["tq 30425 80800", "SE", "tq"]
    (fe, fn, fs), (se, sn, ss) = _both(monkeypatch, lambda: geo.bng_parse_many(refs))
    assert np.array_equal(fe, se) and np.array_equal(fn, sn) and np.array_equal(fs, ss)
    assert (fe[-3], fn[-3], fs[-3]) == geo.bng_parse("TQ 30425 80800")


def test_grid_reference_errors(monkeypatch):
    for use in (True, False):
        monkeypatch.setattr(geo, "_USE_RUST", use)
        with pytest.raises(ValueError, match="point 2"):
            geo.bng_refs([1.0, 2.0, -5.0], [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="point 1"):
            geo.bng_parse_many(["TQ38", "TQ385"])
        with pytest.raises(ValueError, match="digits"):
            geo.bng_refs([1.0], [1.0], digits=3)
        with pytest.raises(ValueError, match="size"):
            geo.bng_tiles([1.0], [1.0], size=7)


def _catalog(tiles):
    return geo.Catalog({"neve_catalog": 1, "crs": "EPSG:27700", "cell": [1.0, -1.0],
                        "tiles": {k: {"bounds": b, "href": f"{k}.nvpk", "geo": {}} for k, b in tiles.items()}})


def _points(n=50000):
    x, y = RNG.uniform(-2e4, 7.2e5, n), RNG.uniform(-2e4, 1.32e6, n)
    x[:4] = [np.nan, 10000.0, 0.0, 700000.0]
    y[:4] = [5.0, np.nan, 0.0, 10000.0]
    return x, y


def test_catalog_lookup_regular(monkeypatch):
    tiles = {f"t{ex}_{ny}": [ex, ny, ex + 10000, ny + 10000]
             for ex in range(0, 700000, 10000) for ny in range(0, 1300000, 10000) if (ex + 3 * ny) % 7}
    c = _catalog(tiles)
    assert c._lookup is not None
    x, y = _points()
    fast, slow = _both(monkeypatch, lambda: c._tile_index(x, y))
    assert np.array_equal(fast, slow)
    assert (fast >= 0).any() and (fast < 0).any()


def test_catalog_lookup_irregular(monkeypatch):
    tiles = {}
    for i, (ex, ny) in enumerate((ex, ny) for ex in range(0, 700000, 20000) for ny in range(0, 1300000, 20000)):
        if i % 5:
            w = 15000 + (i % 11) * 1000     # gaps and overlaps
            tiles[f"t{i:05d}"] = [ex + (i % 3) * 700, ny, ex + w, ny + w]
    tiles["zz_big"] = [100000, 100000, 600000, 900000]    # one tile over many buckets
    c = _catalog(tiles)
    assert c._lookup is None
    x, y = _points()
    fast, slow = _both(monkeypatch, lambda: c._tile_index(x, y))
    assert np.array_equal(fast, slow)


def test_catalog_geojson(monkeypatch):
    c = _catalog({"a": [400000, 400000, 410000, 410000], "b": [410000, 400000, 420000, 410000]})
    fast, slow = _both(monkeypatch, lambda: c.to_geojson(engine="builtin"))
    for f, s in zip(fast["features"], slow["features"]):
        assert f["properties"] == s["properties"]
        ring, ring_s = np.array(f["geometry"]["coordinates"][0]), np.array(s["geometry"]["coordinates"][0])
        assert ring.shape == (45, 2) and np.abs(ring - ring_s).max() <= 1.01e-7
        assert ring[0].tolist() == ring[-1].tolist()


def test_profiler_threads_give_the_same_totals():
    from neve import backend, profile, rust_encode
    if backend.rust_encoder_problem() is not None:
        pytest.skip(backend.rust_encoder_problem())
    y, x = np.mgrid[0:600, 0:600]
    a = (np.sin(x / 40) + np.cos(y / 30) + 0.1 * RNG.standard_normal((600, 600))).astype(np.float32)[None]
    samples, weights = profile._sample_chunks(a, (1, 128, 128), 128 * 128 * 12)
    assert len(samples) > 4
    runs = [profile._measure_recipe("r", "", samples, a.size, weights=weights, eb=0.01,
                                    encode_fn=rust_encode.compress, threads=t) for t in (1, 8)]
    d1, d8 = (r.__dict__.copy() for r in runs)
    d1.pop("encode_ms"), d8.pop("encode_ms")
    assert d1 == d8
