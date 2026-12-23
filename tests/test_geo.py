"""neve.geo: coordinates, grid references, place-based reads, and misses that cost nothing."""
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

import neve
from neve import geo


# ---------------------------------------------------------------- coordinates

def test_bng_projection_matches_ordnance_survey_worked_example():
    # "A guide to coordinate systems in Great Britain", projection worked example (OSGB36)
    lat = 52 + 39 / 60 + 27.2531 / 3600
    lon = 1 + 43 / 60 + 4.5177 / 3600
    e, n = geo._BNG.forward(np.array([lon]), np.array([lat]))
    assert abs(e[0] - 651409.903) < 0.001 and abs(n[0] - 313177.270) < 0.001
    lo, la = geo._BNG.inverse(e, n)
    assert abs(lo[0] - lon) < 1e-9 and abs(la[0] - lat) < 1e-9


def test_builtin_utm_and_web_mercator():
    x, y = geo.from_lonlat(0.0, 0.0, 32631, engine="builtin")
    assert abs(x - 166021.443) < 0.001 and abs(y) < 1e-6
    lon, lat = geo.to_lonlat(x, y, "EPSG:32631", engine="builtin")
    assert abs(lon) < 1e-9 and abs(lat) < 1e-9
    x, y = geo.from_lonlat(180.0, 0.0, 3857, engine="builtin")
    assert abs(x - 20037508.342789) < 1e-3


def test_builtin_round_trips_wgs84_bng():
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(-7, 1.7, 500), rng.uniform(50, 58.6, 500)
    e, n = geo.from_lonlat(lon, lat, "EPSG:27700", engine="builtin")
    lo, la = geo.to_lonlat(e, n, "EPSG:27700", engine="builtin")
    assert np.abs(lo - lon).max() < 1e-7 and np.abs(la - lat).max() < 1e-7  # ~1 cm: heights are dropped
    # Leeds Town Hall, roughly: SE 29 33
    e, n = geo.from_lonlat(-1.5491, 53.8002, "BNG", engine="builtin")
    assert geo.bng_ref(e, n, 4) == "SE 29 33"


def test_matches_pyproj_where_installed():
    pyproj = pytest.importorskip("pyproj")
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(-7, 1.7, 300), rng.uniform(50, 58.6, 300)
    for crs in ("EPSG:2157", "EPSG:32630", "EPSG:3857"):
        x, y = geo.from_lonlat(lon, lat, crs, engine="builtin")
        px, py = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
        assert np.hypot(x - px, y - py).max() < 1e-3


def test_unsupported_crs_needs_pyproj():
    assert geo.supported_crs("EPSG:27700") and geo.supported_crs(32630) and not geo.supported_crs("EPSG:28992")
    with pytest.raises(ValueError, match="pyproj"):
        geo.transform([0], [0], "EPSG:28992", "EPSG:4326", engine="builtin")


def test_transform_bbox_contains_every_edge_point():
    b = geo.transform_bbox((530000, 180000, 532000, 182000), 27700, 4326, engine="builtin")
    lon, lat = geo.to_lonlat([530000, 532000, 531000], [180000, 182000, 181000], 27700, engine="builtin")
    assert (b[0] <= lon.min()) and (lon.max() <= b[2]) and (b[1] <= lat.min()) and (lat.max() <= b[3])


# ---------------------------------------------------------------- grid references

def test_bng_references():
    assert geo.bng_ref(530425, 180800) == "TQ 30425 80800"
    assert geo.bng_ref(530425, 180800, 6) == "TQ 304 808"
    assert geo.bng_ref(530425, 180800, 0) == "TQ"
    assert geo.bng_parse("TQ2979") == (529000, 179000, 1000)
    assert geo.bng_parse("tq 30425 80800") == (530425, 180800, 1)
    assert geo.bng_parse("TQ38SW") == (530000, 180000, 5000)
    assert geo.bng_parse("SE") == (400000, 400000, 100000)
    assert geo.bng_tile(530425, 180800) == "TQ38"
    assert geo.bng_tile(530425, 180800, 5000) == "TQ38SW"
    assert geo.bng_tile(530425, 180800, 1000) == "TQ3080"
    for ref in ("TQ3080", "HU4040", "SV9010", "NN1671", "HP6116", "TV5999"):
        e, n, s = geo.bng_parse(ref)
        assert geo.bng_tile(e + 0.5, n + 0.5, int(s)) == ref
    for e in range(0, 700000, 41000):
        for n in range(0, 1300000, 59000):
            assert geo.bng_parse(geo.bng_ref(e, n, 4, sep=""))[:2] == (e // 1000 * 1000, n // 1000 * 1000)
    for bad in ("IX1234", "SE123", "XX", "SE1234NE", "S3"):
        with pytest.raises(ValueError):
            geo.bng_parse(bad)
    with pytest.raises(ValueError):
        geo.bng_ref(-1, 100)


# ---------------------------------------------------------------- grids and levels

def test_grid_cells_windows_and_attrs():
    g = geo.Grid.from_bounds(530000, 180000, 531000, 181000, (1000, 1000), "EPSG:27700")
    assert g.bounds == (530000, 180000, 531000, 181000)
    r, c = g.cell([530000.0, 530999.9, 530500.5], [180999.9, 180000.1, 180500.5])
    assert r.tolist() == [0, 999, 499] and c.tolist() == [0, 999, 500]
    assert g.contains([531000.0, 530000.0], [180500, 180500]).tolist() == [False, True]
    rows, cols = g.window((530100.5, 180800, 530200, 180900.2))
    assert (rows, cols) == (slice(99, 200), slice(100, 200))
    s = g.sub(rows, cols)
    assert s.bounds == (530100, 180800, 530200, 180901)
    rows, cols = g.window((529990, 180990, 530010, 181010), clip=False)
    assert (rows, cols) == (slice(-10, 10), slice(-10, 10))
    assert geo.Grid.from_attrs(json.loads(json.dumps(g.to_attrs()))) == g
    assert g.bng_ref(0, 0) == "TQ 30000 80999"


def test_levels_uneven():
    lv = geo.Levels((0, 0.25, 0.5, 1, 2, 4))
    assert len(lv) == 5 and lv.index([0.1, 0.25, 1.5, 3.9, 4.0, -0.1]).tolist() == [0, 1, 3, 4, 5, -1]
    assert lv.slice(0.3, 1.5) == slice(1, 4) and lv.slice(None, 0.25) == slice(0, 1)
    assert np.allclose(lv.centres, [0.125, 0.375, 0.75, 1.5, 3])
    with pytest.raises(ValueError):
        geo.Levels((0, 1, 1))


# ---------------------------------------------------------------- packs by place

def _dem(ny=300, nx=400, seed=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:ny, 0:nx]
    return (100 + 0.05 * x + 0.03 * y + np.sin(x / 17) * 3 + rng.normal(0, 0.01, (ny, nx))).astype(np.float32)


def _grid(x0=530000, y1=181000, shape=(300, 400)):
    return geo.Grid("EPSG:27700", x0, y1, 1.0, -1.0, shape)


def test_pack_geo_read_sample_and_xarray(tmp_path):
    a = _dem()
    a[:50, :50] = np.nan  # a void: inside the pack, no value
    p = tmp_path / "dem.nvpk"
    neve.write_pack(p, a, eb=0.01, chunks=(100, 100), geo=_grid())
    pk = neve.open_pack(p)
    assert pk.geo.bounds == (530000, 180700, 530400, 181000)
    w = pk.geo.read((530100, 180800, 530150, 180850))
    assert w.covered == 1.0 and w.data.shape == (50, 50)
    assert np.abs(w.data - a[150:200, 100:150]).max() <= 0.01 + 1e-6
    assert w.grid.bounds == (530100, 180800, 530150, 180850)
    # a box half outside: NaN-padded, clipped, or refused
    w = pk.geo.read((530350, 180900, 530450, 180950))
    assert w.data.shape == (50, 100) and w.covered == 0.5 and np.isnan(w.data[:, 50:]).all()
    assert pk.geo.read((530350, 180900, 530450, 180950), on_missing="clip").data.shape == (50, 50)
    with pytest.raises(geo.NotCovered):
        pk.geo.read((530350, 180900, 530450, 180950), on_missing="raise")
    # by grid reference
    assert pk.geo.read("TQ3080", on_missing="clip").data.shape == (300, 400)
    # points: ok, nodata (void), not covered
    s = pk.geo.sample([530200.5, 530010.0, 532000.0], [180850.5, 180990.0, 180850.0])
    assert s.status.tolist() == [geo.OK, geo.NODATA, geo.NOT_COVERED]
    assert abs(s.values[0] - a[149, 200]) <= 0.01 + 1e-6 and np.isnan(s.values[1:]).all()
    assert s.counts() == {"ok": 1, "nodata": 1, "not_covered": 1}
    # longitude/latitude in, same cells out
    lon, lat = geo.to_lonlat([530200.5], [180850.5], 27700, engine="builtin")
    s2 = pk.geo.sample(lon, lat, crs="EPSG:4326", engine="builtin")
    assert s2.status[0] == geo.OK and abs(s2.values[0] - s.values[0]) < 0.1
    # chunks and plans
    ch = pk.geo.chunks((530000, 180900, 530150, 181000))
    assert [c["chunk"] for c in ch] == [(0, 0), (0, 1)]
    assert pk.geo.plan((532000, 180000, 533000, 181000))["http_requests"] == 0
    da = pk.to_xarray()
    assert float(da.x[0]) == 530000.5 and float(da.y[0]) == 180999.5


def test_pack_geo_levels_and_columns(tmp_path):
    lv = geo.Levels((0, 0.5, 1, 2, 4, 8))
    rng = np.random.default_rng(0)
    v = (rng.random((5, 64, 64)) < 0.1).astype(np.float32)
    p = tmp_path / "vox.nvpk"
    neve.write_pack(p, v, eb=0.49, chunks=(5, 32, 32), exact_zero=True,
                    geo=geo.Grid("EPSG:27700", 530000, 181000, 1, -1, (64, 64), lv))
    pk = neve.open_pack(p)
    assert pk.geo.grid.levels == lv
    s = pk.geo.sample([530010.5], [180990.5])
    assert s.values.shape == (1, 5) and np.array_equal(np.rint(s.values[0]), v[:, 9, 10])
    s = pk.geo.sample([530010.5], [180990.5], z=(1, 4))
    assert s.values.shape == (1, 2)
    w = pk.geo.read((530000, 180990, 530010, 181000), z=0.7)
    assert w.data.shape == (1, 10, 10)
    with pytest.raises(ValueError, match="does not match"):
        neve.write_pack(tmp_path / "bad.nvpk", v, eb=0.49, geo=_grid())


# ---------------------------------------------------------------- misses over HTTP

def _serve(files):
    log = []

    class H(BaseHTTPRequestHandler):
        def _send(self, body):
            data = files.get(self.path)
            if data is None:
                log.append((self.command, self.path, 404))
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, b = rng[6:].split("-", 1)
                a = int(a)
                b = min(len(data) - 1, int(b)) if b else len(data) - 1
                chunk = data[a:b + 1]
                log.append((self.command, self.path, 206))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            else:
                chunk = data
                log.append((self.command, self.path, 200))
                self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            if body:
                self.wfile.write(chunk)

        def do_HEAD(self):
            self._send(False)

        def do_GET(self):
            self._send(True)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, log


def test_catalog_misses_cost_no_requests(tmp_path):
    # two 400 m x 300 m tiles side by side, a gap where a third would be
    packs = {}
    for name, x0 in (("A", 530000), ("B", 530400)):
        p = tmp_path / f"{name}.nvpk"
        neve.write_pack(p, _dem(seed=ord(name)), eb=0.01, chunks=(100, 100), geo=_grid(x0))
        packs[name] = str(p)
    man = tmp_path / "catalog.json"
    geo.write_catalog(man, packs)
    m = json.loads(man.read_text())
    assert m["tiles"]["A"]["href"] == "A.nvpk"
    files = {"/catalog.json": man.read_bytes(), "/A.nvpk": (tmp_path / "A.nvpk").read_bytes(),
             "/B.nvpk": (tmp_path / "B.nvpk").read_bytes()}
    srv, log = _serve(files)
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        cat = geo.open_catalog(f"{base}/catalog.json")
        assert len(log) == 1  # the manifest
        # points with no tile: answered from the manifest
        log.clear()
        s = cat.sample([532000.0, 530500.0, 530100.0], [180500.0, 179000.0, 180900.0][:2] + [180900.0])
        assert s.status.tolist() == [geo.NOT_COVERED, geo.NOT_COVERED, geo.OK]
        assert all(path == "/A.nvpk" for _, path, _ in log) and not any(code == 404 for *_, code in log)
        assert len(log) == 2  # open A (no HEAD: the manifest has its size) + one chunk
        log.clear()
        w = cat.read((533000, 180000, 534000, 181000))
        assert w.covered == 0 and np.isnan(w.data).all() and log == []
        with pytest.raises(geo.NotCovered):
            cat.read((530700, 180800, 531000, 181000), on_missing="raise")
        assert log == []
        # a box across both tiles and the gap: one mosaic
        w = cat.read((530350, 180900, 530900, 180950))
        assert w.tiles == ["A", "B"] and w.data.shape == (50, 550)
        assert abs(w.covered - 450 / 550) < 1e-9
        assert np.isfinite(w.data[:, :450]).all() and np.isnan(w.data[:, 450:]).all()
        assert w.requests >= 2
        assert cat.tiles_at([530001, 530401, 0], [180999, 180999, 0]) == ["A", "B", None]
        gj = cat.to_geojson(engine="builtin")
        assert len(gj["features"]) == 2 and gj["features"][0]["properties"]["tile"] == "A"
        # a stale manifest (tile listed, file gone) is an error, not a coverage gap
        del files["/B.nvpk"]
        cat2 = geo.open_catalog(f"{base}/catalog.json")
        with pytest.raises(FileNotFoundError, match="out of date"):
            cat2.sample([530500.0], [180900.0])
    finally:
        srv.shutdown()


def test_pack_point_outside_costs_no_request(tmp_path):
    p = tmp_path / "dem.nvpk"
    neve.write_pack(p, _dem(), eb=0.01, chunks=(100, 100), geo=_grid())
    srv, log = _serve({"/dem.nvpk": p.read_bytes()})
    try:
        pk = neve.open_pack(f"http://127.0.0.1:{srv.server_address[1]}/dem.nvpk")
        log.clear()
        s = pk.geo.sample([0.0, 500000.0], [0.0, 180900.0])
        assert (s.status == geo.NOT_COVERED).all() and log == [] and s.requests == 0
        s = pk.geo.sample([530050.5, 530060.5, 530350.5], [180950.5, 180960.5, 180750.5])
        assert s.ok.all() and s.requests == len([c for c in log if c[2] == 206]) == 2
    finally:
        srv.shutdown()


def test_read_geotiff(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    a = _dem(30, 40)
    a[0, 0] = -3.4028235e38
    p = tmp_path / "t.tif"
    geokeys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 27700)
    tifffile.imwrite(p, a, extratags=[(33550, 12, 3, (1.0, 1.0, 0.0)), (33922, 12, 6, (0, 0, 0, 530000.0, 181000.0, 0)),
                                       (34735, 3, len(geokeys), geokeys), (42113, 2, 0, "-3.4028235e+38")])
    arr, g = geo.read_geotiff(p)
    assert g == geo.Grid("EPSG:27700", 530000, 181000, 1, -1, (30, 40))
    assert math.isnan(arr[0, 0]) and np.isfinite(arr[1:, 1:]).all()
    # the EA WCS form: a ModelTransformation matrix instead of tie point + scale
    p2 = tmp_path / "t2.tif"
    tifffile.imwrite(p2, a, extratags=[(34264, 12, 16, (1.0, 0, 0, 529000.0, 0, -1.0, 0, 182400.0, 0, 0, 0, 0, 0, 0, 0, 1)),
                                        (34735, 3, len(geokeys), geokeys)])
    assert geo.read_geotiff(p2)[1] == geo.Grid("EPSG:27700", 529000, 182400, 1, -1, (30, 40))


@pytest.mark.parametrize("crs,x0,y0,cell", [("EPSG:27700", 400000.0, 300000.0, 100.0), ("EPSG:4326", -1.05, 52.05, 0.1),
                                            ("ESRI:54052", 1_024_000.0, 6_313_000.0, 250.0)])
@pytest.mark.parametrize("shifted", [False, True])  # aligned tiles, and ones only a scan can find
@pytest.mark.parametrize("rust", [True, False])
def test_catalog_points_on_tile_edges_match_one_pack(tmp_path, monkeypatch, crs, x0, y0, cell, shifted, rust):
    """Every cell corner of a 2 x 2 block of tiles reads the same as from one pack of the area."""
    if not rust:
        monkeypatch.setattr(geo, "_rs", lambda: None)
    elif geo._rs() is None:
        pytest.skip("needs neve_rs")
    n = 8
    a = np.arange(4 * n * n, dtype=np.float32).reshape(2 * n, 2 * n)
    whole = geo.Grid(crs, x0, y0, cell, -cell, a.shape)
    neve.write_pack(tmp_path / "all.nvpk", a, eb=0.01, chunks=(4, 4), geo=whole)
    cut = n + 2 if shifted else n
    packs = {}
    for name, rows, cols in (("nw", slice(0, cut), slice(0, n)), ("ne", slice(0, cut), slice(n, 2 * n)),
                             ("sw", slice(cut, 2 * n), slice(0, n)), ("se", slice(cut, 2 * n), slice(n, 2 * n))):
        packs[name] = str(tmp_path / f"{name}.nvpk")
        neve.write_pack(packs[name], a[rows, cols], eb=0.01, chunks=(4, 4), geo=whole.sub(rows, cols))
    geo.write_catalog(tmp_path / "c.json", packs)
    cat = geo.open_catalog(str(tmp_path / "c.json"))
    assert (cat._lookup is None) == shifted
    k = np.arange(2 * n + 1)
    r, c = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    s = cat.sample(x0 + c * cell, y0 - r * cell)
    inside = (r < 2 * n) & (c < 2 * n)
    if crs == "EPSG:4326":  # x0 + c * cell is not exact in degrees: a corner may round to a neighbour
        assert s.ok[inside].all()
        row, col = np.divmod(np.rint(s.values.ravel()[inside]), 2 * n)
        assert np.abs(row - r[inside]).max() <= 1 and np.abs(col - c[inside]).max() <= 1
        return
    assert np.array_equal(s.ok, inside)
    np.testing.assert_allclose(s.values.ravel()[inside], a[r[inside], c[inside]], atol=0.011)
