"""Tests for NVPK generic cloud packs, HTTP Range retrieval, 3-D voxel ebmaps and neve.profile."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import numpy as np
import pytest

import neve
from neve import cloudpack, precision, profile, safe


def _smooth_3d(shape=(20, 40, 50), seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.5, shape[0])[:, None, None]
    y = np.linspace(0.0, 2.0 * np.pi, shape[1])[None, :, None]
    x = np.linspace(0.0, 2.0 * np.pi, shape[2])[None, None, :]
    field = 280.0 + 12.0 * np.sin(y) * np.cos(x) + 2.0 * np.cos(t) + 0.05 * rng.standard_normal(shape)
    return field.astype(np.float32)


@pytest.mark.parametrize("order", cloudpack.ORDERS)
def test_roundtrip_3d_orders_and_slicing(tmp_path, order):
    arr = _smooth_3d((19, 37, 45), seed=1)
    arr[:, :4, :6] = np.nan  # land mask
    p = tmp_path / f"grid_{order}.nvpk"

    meta = neve.write_pack(
        p, arr, eb=0.05, chunks=(8, 16, 20), order=order,
        axes=("time", "lat", "lon"), attrs={"var": "t2m", "units": "K"},
        threads=2,
    )
    assert meta["order"] == order
    assert meta["grid"] == (3, 3, 3)
    assert meta["n_chunks"] == 27
    assert meta["ratio"] > 1.0

    with neve.open_pack(p) as pk:
        assert pk.shape == arr.shape
        assert pk.chunks == (8, 16, 20)
        assert pk.axes == ("time", "lat", "lon")
        assert pk.attrs == {"var": "t2m", "units": "K"}
        assert pk.verify() == 27

        full = pk[:]
        assert full.shape == arr.shape
        assert full.dtype == np.float32
        assert np.array_equal(np.isnan(full), np.isnan(arr))
        ok = ~np.isnan(arr)
        assert np.max(np.abs(full[ok].astype(float) - arr[ok].astype(float))) <= 0.05

        # Partial slices, negative indices, ellipsis, scalar
        assert np.array_equal(pk[3:14, 10:30, 5:40], full[3:14, 10:30, 5:40], equal_nan=True)
        assert np.array_equal(pk[0], full[0], equal_nan=True)
        assert np.array_equal(pk[-1, :, 12], full[-1, :, 12], equal_nan=True)
        assert np.array_equal(pk[..., -3:], full[..., -3:], equal_nan=True)
        assert np.array_equal(pk[5, 20, 25], full[5, 20, 25], equal_nan=True)
        assert pk[5:5, :, :].shape == (0, 37, 45)


def test_roundtrip_2d_and_limits(tmp_path):
    arr = _smooth_3d((1, 48, 64), seed=2)[0]
    arr = np.clip((arr - arr.min()) / (arr.max() - arr.min()), 0.0, 1.0).astype(np.float32)
    arr[0:5, 0:5] = np.nan
    p = tmp_path / "grid2d.nvpk"

    neve.write_pack(p, arr, eb=0.01, chunks=(24, 32), lo=0.0, hi=1.0)
    with neve.open_pack(p) as pk:
        assert pk.rank == 2
        assert pk.shape == (48, 64)
        out = pk[:]
        assert out.shape == (48, 64)
        valid = ~np.isnan(arr)
        assert np.array_equal(np.isnan(out), np.isnan(arr))
        assert float(out[valid].min()) >= 0.0
        assert float(out[valid].max()) <= 1.0
        assert np.max(np.abs(out[valid].astype(float) - arr[valid].astype(float))) <= 0.01
        assert np.array_equal(pk[10:35, 20:50], out[10:35, 20:50], equal_nan=True)


def test_adaptive_rules_and_3d_voxel_ebmap(tmp_path):
    arr = _smooth_3d((12, 32, 32), seed=3)
    # Add a sharp localized front moving over time
    for t in range(12):
        arr[t, 10 + t // 2:14 + t // 2, 8:24] += 15.0

    ebmap_3d = precision.surface_bounds(arr, coarse=0.2, fine=0.02, quantile=0.85)
    assert ebmap_3d.shape == arr.shape
    rules = [(279.0, 281.0, 0.01)]
    p = tmp_path / "adaptive3d.nvpk"

    neve.write_pack(p, arr, eb=0.2, chunks=(6, 16, 16), rules=rules, ebmap=ebmap_3d)
    with neve.open_pack(p) as pk:
        assert pk.bound["mode"] == "adaptive"
        assert pk.bound["ebmap_ndim"] == 3
        out = pk[:]
        expected_bounds = safe.local_bounds(arr, 0.2, rules=rules, ebmap=ebmap_3d)
        err = np.abs(out.astype(np.float64) - arr.astype(np.float64))
        assert np.all(err <= expected_bounds)
        # Verify partial sub-cube read matches full decode
        assert np.array_equal(pk[2:10, 8:24, 4:28], out[2:10, 8:24, 4:28])


def test_relative_mode_positive_and_signed(tmp_path):
    # 1. Strongly skewed positive field (Nyx-like density spanning 5 orders of magnitude)
    rng = np.random.default_rng(7)
    y = np.linspace(0, 1, 24)[None, :, None]
    x = np.linspace(0, 1, 24)[None, None, :]
    t = np.linspace(0, 1, 8)[:, None, None]
    pos = np.exp(-6.0 + 10.0 * (y * x) + 0.5 * t + 0.1 * rng.standard_normal((8, 24, 24))).astype(np.float32)
    pos[0, 0, 0] = np.nan

    p_pos = tmp_path / "rel_pos.nvpk"
    neve.write_pack(p_pos, pos, rtol=0.005, chunks=(4, 12, 12))
    with neve.open_pack(p_pos) as pk:
        assert pk.bound["mode"] == "rel"
        assert pk.bound["signed"] is False
        out = pk[:]
        valid = ~np.isnan(pos)
        assert np.array_equal(np.isnan(out), np.isnan(pos))
        assert np.all(out[valid] > 0)
        assert np.all(np.abs(out[valid].astype(float) - pos[valid].astype(float)) <= 0.005 * np.abs(pos[valid].astype(float)))

    # 2. Signed field with exact zeros and NaNs
    signed = (np.sin(6 * y) * np.cos(6 * x) * np.exp(4 * t)).astype(np.float32)
    signed[:, :3, :3] = 0.0
    signed[0, -1, -1] = np.nan
    p_sig = tmp_path / "rel_signed.nvpk"
    neve.write_pack(p_sig, signed, rtol=0.01, chunks=(4, 12, 12))
    with neve.open_pack(p_sig) as pk:
        assert pk.bound["signed"] is True
        out = pk[:]
        assert np.all(out[:, :3, :3] == 0.0)
        assert np.isnan(out[0, -1, -1])
        valid = ~np.isnan(signed)
        assert np.all(np.abs(out[valid].astype(float) - signed[valid].astype(float)) <= 0.01 * np.abs(signed[valid].astype(float)))


def test_integrity_and_tamper_detection(tmp_path):
    arr = _smooth_3d((8, 16, 16), seed=4)
    p = tmp_path / "clean.nvpk"
    neve.write_pack(p, arr, eb=0.05, chunks=(4, 8, 8))
    raw = bytearray(p.read_bytes())

    # 1. Tamper a header byte -> open fails on preamble SHA-256
    bad_hdr = tmp_path / "bad_hdr.nvpk"
    b1 = bytearray(raw)
    b1[50] ^= 0x01
    bad_hdr.write_bytes(b1)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        neve.open_pack(bad_hdr)

    # 2. Tamper a payload byte -> verify and read fail on chunk digest
    bad_blob = tmp_path / "bad_blob.nvpk"
    b2 = bytearray(raw)
    b2[-5] ^= 0xFF
    bad_blob.write_bytes(b2)
    with neve.open_pack(bad_blob) as pk:
        with pytest.raises(ValueError, match="digest mismatch"):
            pk.verify()
        with pytest.raises(ValueError, match="digest mismatch"):
            _ = pk[:]


def test_http_range_retrieval_efficiency(tmp_path):
    """Serve NVPK packs over a real local HTTP server supporting Range requests and
    verify that spatial-major point queries and axis0-major slice queries issue 1 GET
    and transfer only the touched chunk bytes."""
    arr = _smooth_3d((32, 64, 64), seed=5)
    p_sp = tmp_path / "spatial.nvpk"
    p_ax = tmp_path / "axis0.nvpk"
    neve.write_pack(p_sp, arr, eb=0.02, chunks=(8, 16, 16), order="spatial-major")
    neve.write_pack(p_ax, arr, eb=0.02, chunks=(8, 16, 16), order="axis0-major")

    files = {"/spatial.nvpk": p_sp.read_bytes(), "/axis0.nvpk": p_ax.read_bytes()}
    log: list[tuple[str, int, int]] = []

    class RangeHandler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            data = files.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()

        def do_GET(self):
            data = files.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[6:].split("-", 1)
                start = int(start_s)
                end = min(len(data) - 1, int(end_s)) if end_s else len(data) - 1
                chunk = data[start:end + 1]
                log.append((self.path, start, end + 1))
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                log.append((self.path, 0, len(data)))
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. spatial-major: point time-series across all 32 steps should be ONE HTTP Range GET!
        log.clear()
        with neve.open_pack(f"http://127.0.0.1:{port}/spatial.nvpk") as pk:
            open_reqs = len(log)
            assert open_reqs == 1
            plan = pk.query_plan((slice(None), 20, 25))
            assert plan["chunks_touched"] == 4
            assert plan["http_requests"] == 1
            log.clear()
            series = pk[:, 20, 25]
            assert len(log) == 1
            fetched = log[0][2] - log[0][1]
            assert fetched == plan["wire_bytes"]
            assert fetched < len(files["/spatial.nvpk"]) // 5  # tiny fraction of total file
            with neve.open_pack(p_sp) as local_pk:
                assert np.array_equal(series, local_pk[:, 20, 25])

        # 2. axis0-major: single full 2-D slice should be ONE HTTP Range GET!
        log.clear()
        with neve.open_pack(f"http://127.0.0.1:{port}/axis0.nvpk") as pk:
            plan = pk.query_plan(10)
            assert plan["chunks_touched"] == 16
            assert plan["http_requests"] == 1
            log.clear()
            plane = pk[10]
            assert len(log) == 1
            fetched = log[0][2] - log[0][1]
            assert fetched == plan["wire_bytes"]
            assert fetched < len(files["/axis0.nvpk"]) // 2
            with neve.open_pack(p_ax) as local_pk:
                assert np.array_equal(plane, local_pk[10])
    finally:
        server.shutdown()
        server.server_close()

def test_profiler_diagnostics_and_cli(tmp_path, capsys):
    # 1. Smooth 3-D field: 3-D continuity should beat 2-D slices, adaptive should be reported
    smooth = _smooth_3d((16, 48, 48), seed=9)
    smooth[:, :4, :4] = np.nan
    rep = neve.profile_array(smooth, eb=0.05, bandwidth_mbps=100, rtt_ms=40)
    names = {r.name for r in rep.recipes}
    assert {"hier2-3d", "hier2-2d-slices", "adaptive-surface", "hier2-5x-coarse"}.issubset(names)
    assert any("NaN" in w for w in rep.warnings)
    md = rep.format()
    assert "spatial-major-tiles" in md
    assert "neve.write_pack" in md

    # 2. Skewed positive field with uniform eb > median -> warns and adds rtol recipe
    rng = np.random.default_rng(11)
    skewed = np.exp(rng.normal(0.0, 2.5, size=(8, 32, 32))).astype(np.float32)
    rep_s = neve.profile_array(skewed, eb=float(np.median(skewed)) * 2.0)
    assert any("rtol" in w for w in rep_s.warnings)
    assert any(r.name.startswith("hier2-rtol-") for r in rep_s.recipes)

    # 3. CLI with .npy and --json
    npy_path = tmp_path / "sample.npy"
    np.save(npy_path, smooth[:8, :32, :32])
    rc = profile.main([str(npy_path), "--eb", "0.05", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["stats"]["shape"] == [8, 32, 32]
    assert len(parsed["layouts"]) >= 4


def test_profiler_exact_zero_recipe():
    # Canopy-like 2-D field: mostly exact zeros, smooth positive patches elsewhere.
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:256, 0:256]
    field = np.zeros((256, 256), np.float32)
    for _ in range(12):
        cy, cx, r = rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(8, 24)
        d = np.hypot(yy - cy, xx - cx)
        field = np.maximum(field, np.where(d < r, 20.0 * (1 - d / r), 0.0).astype(np.float32))
    assert (field == 0).mean() > 0.5
    rep = neve.profile_array(field, eb=0.01)
    by = {r.name: r for r in rep.recipes}
    assert "exact-zero" in by
    ez = by["exact-zero"]
    assert ez.zeros_kept == 1.0 and ez.max_error <= 0.01 * (1 + 1e-6)
    assert by["hier2-2d"].zeros_kept is not None and by["hier2-2d"].zeros_kept < 0.99
    assert any("exact_zero=True" in w for w in rep.warnings)
    assert any("exact_zero=True" in v for v in rep.recommendations.values())
    assert "exact-zero" in rep.format()

    # Signed field or one without zeros: no exact-zero recipe.
    assert "exact-zero" not in {r.name for r in neve.profile_array(field - 1.0, eb=0.01).recipes}
    assert "exact-zero" not in {r.name for r in neve.profile_array(field + 1.0, eb=0.01).recipes}


def test_profiler_samples_every_height_slab():
    # Voxel-like 3-D grid: a dense ground band, sparse canopy, empty air above.
    rng = np.random.default_rng(3)
    vox = np.zeros((48, 256, 256), np.float32)
    vox[:2] = rng.poisson(3.0, size=(2, 256, 256))
    canopy = rng.random((14, 256, 256)) < 0.05
    vox[2:16][canopy] = rng.integers(1, 4, size=int(canopy.sum()))
    samples, weights = profile._sample_chunks(vox, (16, 64, 64), 16 * 16 * 64 * 64)
    assert len(samples) == 16
    # every 16-layer slab is represented, and the weights cover the whole chunk grid
    assert abs(sum(weights) - 3 * 4 * 4) < 1e-6
    # a layer-index field shows which slab each pick came from: all three are there
    marks = np.ascontiguousarray(np.broadcast_to(np.arange(48, dtype=np.float32)[:, None, None], vox.shape))
    picked, _ = profile._sample_chunks(marks, (16, 64, 64), 16 * 16 * 64 * 64)
    assert {int(s3[0, 0, 0]) // 16 for s3 in picked} == {0, 1, 2}
    tops = [s3 for s3 in samples if not s3.any()]
    assert tops and len(tops) < len(samples)  # the empty air is sampled, but does not take every pick

    rep = neve.profile_array(vox, eb=0.49, max_sample_values=16 * 16 * 64 * 64)
    assert rep.sample_chunks == 16 and "spread over the array" in rep.format()
    est = {r.name: r for r in rep.recipes}["hier2-3d"].ratio
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "v.nvpk")
        neve.write_pack(p, vox, eb=0.49, chunks="auto")
        real = vox.nbytes / os.path.getsize(p)
    assert abs(est / real - 1) < 0.25, (est, real)


@pytest.mark.parametrize("stride", [4, 2])
def test_progressive_roundtrip_rust_and_numba_parity(tmp_path, stride):
    """Progressive two-band NVPK: verify coarse preview accuracy, full accuracy,
    and exact bit-identity between Rust (neve_rs) and Python/Numba decoders."""
    arr = _smooth_3d((24, 48, 60), seed=13)
    arr[:, :6, :8] = np.nan
    arr[0, 12, 12] = 1e12  # coarse-lattice outlier exception
    arr[1, 13, 13] = -1e12  # fine-only outlier exception
    p = tmp_path / f"prog_s{stride}.nvpk"

    meta = neve.write_pack(
        p, arr, eb=0.05, chunks=(16, 32, 32), order="spatial-major", progressive=stride,
    )
    assert meta["progressive_stride"] == stride
    assert 0.0 < meta["preview_fraction"] < 0.6

    with neve.open_pack(p, backend="rust") as pk_rs, neve.open_pack(p, backend="numba") as pk_nb:
        assert pk_rs.progressive_stride == stride
        assert pk_rs.verify() == meta["n_chunks"]
        assert pk_rs._rs is not None
        assert pk_rs._rs.verify() == meta["n_chunks"]

        prev_rs = pk_rs.read_preview()
        prev_nb = pk_nb.read_preview()
        prev_direct = pk_rs._rs.read_preview()
        assert np.array_equal(prev_rs, prev_nb, equal_nan=True)
        assert np.array_equal(prev_rs, prev_direct, equal_nan=True)

        # Coarse preview must match exact error bound on the global ::stride lattice
        truth_c = arr[::stride, ::stride, ::stride]
        assert prev_rs.shape == truth_c.shape
        assert np.array_equal(np.isnan(prev_rs), np.isnan(truth_c))
        ok_c = np.isfinite(truth_c) & (np.abs(truth_c) < 1e10)
        assert np.max(np.abs(prev_rs[ok_c].astype(float) - truth_c[ok_c].astype(float))) <= 0.05
        assert prev_rs[0, 12 // stride, 12 // stride] == np.float32(1e12)

        # Full decode (reusing cached base on pk_rs & pk_nb, plus direct Rust CloudPack)
        full_rs = pk_rs[:]
        full_nb = pk_nb[:]
        assert np.array_equal(full_rs, full_nb, equal_nan=True)
        assert np.array_equal(np.isnan(full_rs), np.isnan(arr))
        ok_f = np.isfinite(arr) & (np.abs(arr) < 1e10)
        assert np.max(np.abs(full_rs[ok_f].astype(float) - arr[ok_f].astype(float))) <= 0.05
        assert full_rs[0, 12, 12] == np.float32(1e12)
        assert full_rs[1, 13, 13] == np.float32(-1e12)

        # Sub-cube slice parity between Rust and Numba
        sub_rs = pk_rs[3:19, 10:40, 8:50]
        sub_nb = pk_nb[3:19, 10:40, 8:50]
        assert np.array_equal(sub_rs, sub_nb, equal_nan=True)
        assert np.array_equal(sub_rs, full_rs[3:19, 10:40, 8:50], equal_nan=True)


def test_progressive_http_preview_then_zoom_zero_redownload(tmp_path):
    """Over real HTTP Range: reading the full coarse preview takes 1 HTTP GET
    (base band only), and zooming into a regional sub-cube downloads ONLY the
    touched detail chunks with zero redundant base bytes."""
    arr = _smooth_3d((32, 64, 64), seed=17)
    p = tmp_path / "prog_http.nvpk"
    meta = neve.write_pack(p, arr, eb=0.02, chunks=(16, 32, 32), order="morton", progressive=4)
    raw = p.read_bytes()
    log: list[tuple[int, int]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, b = rng[6:].split("-", 1)
                start = int(a)
                end = min(len(raw) - 1, int(b)) if b else len(raw) - 1
                chunk = raw[start:end + 1]
                log.append((start, end + 1))
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(raw)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                log.append((0, len(raw)))
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with neve.open_pack(f"http://127.0.0.1:{port}/prog.nvpk") as pk:
            # Step 1: full-dataset coarse preview -> 1 contiguous HTTP GET, tiny fraction of archive
            log.clear()
            pplan = pk.preview_plan()
            assert pplan["http_requests"] == 1
            prev = pk.read_preview()
            assert len(log) == 1
            prev_wire = log[0][1] - log[0][0]
            assert prev_wire == meta["base_bytes"]
            assert prev_wire < len(raw) * 0.25
            assert prev.shape == (8, 16, 16)

            # Step 2: zoom into a 1-chunk sub-cube -> base is cached, ONLY detail blob fetched!
            zplan = pk.query_plan((slice(0, 16), slice(0, 32), slice(0, 32)))
            assert zplan["cached_base_chunks"] == 1
            assert zplan["http_requests"] == 1
            log.clear()
            zoom = pk[0:16, 0:32, 0:32]
            assert len(log) == 1
            zoom_wire = log[0][1] - log[0][0]
            assert zoom_wire == zplan["wire_bytes"]
            # Must be strictly inside the detail band (no overlap with base band!)
            base_band_end = pk.data0 + meta["base_bytes"]
            assert log[0][0] >= base_band_end
            assert np.max(np.abs(zoom.astype(float) - arr[0:16, 0:32, 0:32].astype(float))) <= 0.02
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("stride", [4, 2])
def test_rust_progressive_encoder_byte_identical_to_python(stride):
    """Native Rust encode_progressive must produce byte-identical NVB1 and NVD1
    blobs to Python/Numba progressive.compress_progressive."""
    from neve import progressive as py_prog, rust_encode

    arr = _smooth_3d((16, 32, 32), seed=21)
    arr[:, :5, :7] = np.nan
    arr[0, 8, 8] = 1e12     # coarse outlier
    arr[1, 9, 9] = -1e12    # fine outlier

    bb_py, db_py, yc_py, yf_py = py_prog.compress_progressive(
        arr, 0.05, coarse_stride=stride, lo=260.0, hi=310.0, return_decoded=True,
    )
    bb_rs, db_rs, yc_rs, yf_rs = rust_encode.compress_progressive(
        arr, 0.05, coarse_stride=stride, lo=260.0, hi=310.0, return_decoded=True,
    )
    assert bb_rs == bb_py
    assert db_rs == db_py
    assert np.array_equal(yc_rs, yc_py, equal_nan=True)
    assert np.array_equal(yf_rs, yf_py, equal_nan=True)

    # Constant & all-NaN chunks too
    for special in (np.full((8, 16, 16), 5.0, np.float32), np.full((8, 16, 16), np.nan, np.float32)):
        b1, d1 = py_prog.compress_progressive(special, 0.1, coarse_stride=stride)
        b2, d2 = rust_encode.compress_progressive(special, 0.1, coarse_stride=stride)
        assert b1 == b2
        assert d1 == d2


def test_adaptive_progressive_varbound_rust_and_numba_parity(tmp_path):
    """Adaptive progressive NVPK (NVB1 v2 varbound with rules + 3-D surface_bounds):
    verify local bounds on BOTH coarse preview and full resolution, and exact
    bit-identity between Rust and Python/Numba decoders."""
    arr = _smooth_3d((16, 32, 32), seed=23)
    for t in range(16):
        arr[t, 8 + t // 4:12 + t // 4, 6:24] += 12.0
    arr[:, :4, :4] = np.nan

    ebmap = precision.surface_bounds(arr, coarse=0.25, fine=0.02, quantile=0.85)
    rules = [(279.0, 281.0, 0.015)]
    p = tmp_path / "adaptive_prog.nvpk"

    meta = neve.write_pack(
        p, arr, eb=0.25, ebmap=ebmap, rules=rules, chunks=(16, 16, 16),
        order="spatial-major", progressive=4,
    )
    assert meta["progressive_stride"] == 4
    assert 0.0 < meta["preview_fraction"] < 0.7

    expected_bounds = safe.local_bounds(arr, 0.25, rules=rules, ebmap=ebmap)
    expected_bounds_c = expected_bounds[::4, ::4, ::4]

    with neve.open_pack(p, backend="rust") as pk_rs, neve.open_pack(p, backend="numba") as pk_nb:
        assert pk_rs.bound["mode"] == "adaptive"
        assert pk_rs.verify() == meta["n_chunks"]
        assert pk_rs._rs.verify() == meta["n_chunks"]

        prev_rs = pk_rs.read_preview()
        prev_nb = pk_nb.read_preview()
        prev_direct = pk_rs._rs.read_preview()
        assert np.array_equal(prev_rs, prev_nb, equal_nan=True)
        assert np.array_equal(prev_rs, prev_direct, equal_nan=True)

        truth_c = arr[::4, ::4, ::4]
        valid_c = ~np.isnan(truth_c)
        assert np.array_equal(np.isnan(prev_rs), np.isnan(truth_c))
        assert np.all(np.abs(prev_rs[valid_c].astype(float) - truth_c[valid_c].astype(float)) <= expected_bounds_c[valid_c])

        full_rs = pk_rs[:]
        full_nb = pk_nb[:]
        assert np.array_equal(full_rs, full_nb, equal_nan=True)
        valid_f = ~np.isnan(arr)
        assert np.array_equal(np.isnan(full_rs), np.isnan(arr))
        assert np.all(np.abs(full_rs[valid_f].astype(float) - arr[valid_f].astype(float)) <= expected_bounds[valid_f])


def test_xarray_preview_and_lazy_zoom(tmp_path):
    arr = _smooth_3d((16, 32, 32), seed=29)
    p = tmp_path / "xr_prog.nvpk"
    neve.write_pack(
        p, arr, eb=0.05, chunks=(16, 16, 16), progressive=4, threads=4,
        axes=("time", "lat", "lon"), attrs={"var": "sst", "units": "K"},
    )
    coords = {
        "time": np.arange(16),
        "lat": np.linspace(60.0, 45.0, 32),
        "lon": np.linspace(-10.0, 10.0, 32),
    }
    with neve.open_pack(p) as pk:
        prev_da = pk.to_xarray(preview=True, coords=coords)
        assert prev_da.dims == ("time", "lat", "lon")
        assert prev_da.shape == (4, 8, 8)
        assert prev_da.name == "sst"
        assert np.array_equal(prev_da.coords["lat"].values, coords["lat"][::4])

        full_da = pk.to_xarray(preview=False, coords=coords)
        assert full_da.chunks == ((16,), (16, 16), (16, 16))
        sub = full_da.isel(time=slice(2, 10), lat=slice(4, 20), lon=slice(8, 24)).compute()
        assert sub.shape == (8, 16, 16)
        assert np.max(np.abs(sub.values.astype(float) - arr[2:10, 4:20, 8:24].astype(float))) <= 0.05

    da_direct = neve.open_pack_xarray(p, preview=True, coords=coords)
    assert da_direct.shape == (4, 8, 8)


def test_zarr_v3_neve_hier2_codec(tmp_path):
    import zarr
    from neve.zarr_codec import NeveHier2Codec

    arr = _smooth_3d((16, 32, 40), seed=31)
    arr[:, :4, :6] = np.nan
    zpath = tmp_path / "grid.zarr"

    z = zarr.create_array(
        str(zpath), shape=arr.shape, chunks=(8, 16, 20), dtype="float32",
        serializer=NeveHier2Codec(eb=0.05, lo=250.0, hi=320.0), compressors=[], overwrite=True,
    )
    z[:] = arr

    # Reopen from disk to verify JSON codec registry serialization / deserialization
    z2 = zarr.open_array(str(zpath), mode="r")
    got = z2[:]
    assert got.shape == arr.shape
    assert got.dtype == np.float32
    assert np.array_equal(np.isnan(got), np.isnan(arr))
    ok = ~np.isnan(arr)
    assert np.max(np.abs(got[ok].astype(float) - arr[ok].astype(float))) <= 0.05

    # Also test 2-D array + value rules
    arr2d = arr[0]
    z2d_path = tmp_path / "grid2d.zarr"
    z2d = zarr.create_array(
        str(z2d_path), shape=arr2d.shape, chunks=(16, 20), dtype="float32",
        serializer=NeveHier2Codec(eb=0.1, rules=((279.0, 281.0, 0.01),)), compressors=[], overwrite=True,
    )
    z2d[:] = arr2d
    got2d = zarr.open_array(str(z2d_path), mode="r")[:]
    ok2d = ~np.isnan(arr2d)
    bounds2d = safe.local_bounds(arr2d[None], 0.1, rules=[(279.0, 281.0, 0.01)])[0]
    assert np.all(np.abs(got2d[ok2d].astype(float) - arr2d[ok2d].astype(float)) <= bounds2d[ok2d])


@pytest.mark.parametrize("progressive", [None, 4])
def test_sparse_all_nan_chunks_zero_bytes_and_zero_http_gets(tmp_path, progressive):
    """ERA5-Land style sparse ocean mask: all-NaN chunks store 0 bytes in NVPK,
    verify cleanly in Python and Rust, decode to exact NaN, and issue 0 HTTP
    requests when querying an all-ocean region."""
    arr = np.full((16, 64, 64), np.nan, dtype=np.float32)
    # Only the bottom-right quadrant (1 of 4 spatial tiles) is land
    arr[:, 32:64, 32:64] = _smooth_3d((16, 32, 32), seed=37)
    p = tmp_path / f"sparse_p{progressive}.nvpk"

    meta = neve.write_pack(
        p, arr, eb=0.05, chunks=(16, 32, 32), order="spatial-major",
        progressive=progressive, threads=2,
    )
    assert meta["n_chunks"] == 4
    assert meta["empty_chunks"] == 3
    assert meta["populated_chunks"] == 1

    # Compare against non-sparse pack: sparse pack must be strictly smaller
    p_dense = tmp_path / f"dense_p{progressive}.nvpk"
    meta_dense = neve.write_pack(
        p_dense, arr, eb=0.05, chunks=(16, 32, 32), order="spatial-major",
        progressive=progressive, sparse_nan=False,
    )
    assert meta_dense["empty_chunks"] == 0
    assert meta["total_bytes"] < meta_dense["total_bytes"]

    # Local Python/Numba & Rust parity + verify()
    with neve.open_pack(p, backend="rust") as pk_rs, neve.open_pack(p, backend="numba") as pk_nb:
        assert pk_rs.verify() == 4
        assert pk_rs._rs.verify() == 4
        full_rs = pk_rs[:]
        full_nb = pk_nb[:]
        assert np.array_equal(full_rs, full_nb, equal_nan=True)
        assert np.isnan(full_rs[:, :32, :]).all()
        assert np.isnan(full_rs[:, :, :32]).all()
        assert np.max(np.abs(full_rs[:, 32:, 32:].astype(float) - arr[:, 32:, 32:].astype(float))) <= 0.05

        if progressive is not None:
            prev_rs = pk_rs.read_preview()
            prev_nb = pk_nb.read_preview()
            prev_direct = pk_rs._rs.read_preview()
            assert np.array_equal(prev_rs, prev_nb, equal_nan=True)
            assert np.array_equal(prev_rs, prev_direct, equal_nan=True)
            assert np.isnan(prev_rs[:, :8, :]).all()

    # Over real HTTP Range: reading an all-ocean box issues ZERO HTTP requests!
    raw = p.read_bytes()
    reqs: list[tuple[int, int]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range")
            a, b = rng[6:].split("-", 1)
            start = int(a)
            end = min(len(raw) - 1, int(b)) if b else len(raw) - 1
            chunk = raw[start:end + 1]
            reqs.append((start, end + 1))
            self.send_response(206)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(raw)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with neve.open_pack(f"http://127.0.0.1:{port}/sparse.nvpk") as pk:
            plan_ocean = pk.query_plan((slice(None), slice(0, 32), slice(0, 32)))
            assert plan_ocean["chunks_touched"] == 0
            assert plan_ocean["empty_chunks_skipped"] == 1
            assert plan_ocean["http_requests"] == 0
            assert plan_ocean["wire_bytes"] == 0

            reqs.clear()
            ocean = pk[:, 0:32, 0:32]
            assert len(reqs) == 0
            assert np.isnan(ocean).all()

            if progressive is not None:
                reqs.clear()
                ocean_prev = pk.read_preview((slice(None), slice(0, 32), slice(0, 32)))
                assert len(reqs) == 0
                assert np.isnan(ocean_prev).all()
    finally:
        server.shutdown()
        server.server_close()


def test_progressive_split_base_order_1get_day_preview_and_spatial_zoom(tmp_path):
    """Dual-order progressive NVPK: base band in axis0-major (1-GET 1-day global preview)
    + detail band in spatial-major (1-GET full-time regional zoom)."""
    arr = _smooth_3d((48, 64, 64), seed=91)
    p = tmp_path / "dual_order.nvpk"
    meta = neve.write_pack(
        p, arr, eb=0.05, chunks=(16, 32, 32),
        order="spatial-major", base_order="axis0-major", progressive=4, threads=2,
    )
    assert meta["n_chunks"] == 12
    with neve.open_pack(p, backend="rust") as pk_rs, neve.open_pack(p, backend="numba") as pk_nb:
        assert pk_rs.base_order == "axis0-major"
        assert pk_rs.order == "spatial-major"
        assert pk_rs.verify() == 12
        assert pk_rs._rs.verify() == 12

        # 1-chunk time-slice global preview (all spatial tiles at it=0) -> EXACTLY 1 contiguous GET!
        p_day = pk_rs.preview_plan(slice(0, 16), merge_gap=0)
        assert p_day["http_requests"] == 1
        assert p_day["wire_bytes"] == p_day["chunk_bytes"]

        # Full-volume preview -> ALSO 1 contiguous GET!
        p_all = pk_rs.preview_plan(slice(None), merge_gap=0)
        assert p_all["http_requests"] == 1

        # After caching preview, full-time regional zoom on one tile -> 1 contiguous detail GET!
        prev_rs = pk_rs.read_preview(cache_base=True)
        prev_nb = pk_nb.read_preview()
        assert np.array_equal(prev_rs, prev_nb)
        q_reg = pk_rs.query_plan((slice(None), slice(0, 32), slice(0, 32)), merge_gap=0)
        assert q_reg["cached_base_chunks"] == 3
        assert q_reg["http_requests"] == 1
        assert q_reg["wire_bytes"] == q_reg["chunk_bytes"]

        full_rs = pk_rs[:]
        full_nb = pk_nb[:]
        assert np.array_equal(full_rs, full_nb)
        assert np.max(np.abs(full_rs.astype(float) - arr.astype(float))) <= 0.05


# ---------------------------------------------------------------- review 2026-12-15

def _reseal(raw, header=None, index=None, hl=None, il=None, drop=()):
    """A copy of pack bytes `raw` with header keys replaced, another index, or other
    preamble lengths; the preamble SHA-256 is recomputed so the reader gets past it."""
    import hashlib
    _, _, hl0, il0, _ = cloudpack.PREAMBLE.unpack_from(raw, 0)
    h = json.loads(raw[46:46 + hl0])
    h.update(header or {})
    for k in drop:
        h.pop(k)
    hb = json.dumps(h, separators=(",", ":"), sort_keys=True).encode()
    ib = raw[46 + hl0:46 + hl0 + il0] if index is None else index
    pre = cloudpack.PREAMBLE.pack(
        b"NVPK", 1, len(hb) if hl is None else hl, len(ib) if il is None else il,
        hashlib.sha256(hb + ib).digest(),
    )
    return pre + hb + ib + raw[46 + hl0 + il0:]


def _index_with(raw, **fields):
    _, _, hl0, il0, _ = cloudpack.PREAMBLE.unpack_from(raw, 0)
    idx = np.frombuffer(raw[46 + hl0:46 + hl0 + il0], cloudpack.INDEX_DTYPE).copy()
    for k, v in fields.items():
        idx[k][0] = v
    return idx.tobytes()


def test_relative_pack_refused_by_native_reader_read_by_python(tmp_path):
    """neve_rs.CloudPack decoded a relative-bound pack as if it held plain values and
    returned the stored logarithms (4.08 for 59.25) without an error. It now refuses the
    pack; neve.cloudpack.CloudPack never hands such a pack to it and applies the inverse
    transform itself, on every backend."""
    neve_rs = pytest.importorskip("neve_rs")
    rng = np.random.default_rng(11)
    arr = np.exp(rng.normal(0.0, 2.0, (8, 32, 32))).astype(np.float32)
    arr[0, 0, :2] = np.nan
    valid = ~np.isnan(arr)
    for progressive in (None, 4):
        p = tmp_path / f"rel_{progressive}.nvpk"
        neve.write_pack(p, arr, rtol=0.01, chunks=(8, 16, 16), progressive=progressive)
        with pytest.raises(ValueError, match="relative-bound"):
            neve_rs.CloudPack(str(p))
        outs = []
        for backend in (None, "rust", "numba"):
            with neve.open_pack(p, backend=backend) as pk:
                assert pk.bound["mode"] == "rel"
                assert pk._rs is None
                out = pk[:]
                assert np.array_equal(np.isnan(out), ~valid)
                err = np.abs(out[valid].astype(float) - arr[valid].astype(float))
                assert np.all(err <= 0.01 * np.abs(arr[valid].astype(float)))
                assert np.array_equal(pk[2:5, 3:20, 10:31], out[2:5, 3:20, 10:31], equal_nan=True)
                if progressive:
                    prev = pk.read_preview()
                    assert np.array_equal(prev, out[::4, ::4, ::4], equal_nan=True)
                outs.append(out)
        assert np.array_equal(outs[0], outs[1], equal_nan=True)
        assert np.array_equal(outs[0], outs[2], equal_nan=True)


@pytest.mark.parametrize("header,drop,match", [
    ({"bound": {"mode": "log2", "eb": 0.05}}, (), "bound.mode"),
    ({"bound": {"eb": 0.05}}, (), "bound.mode"),
    ({"dtype": "float64"}, (), "dtype"),
    ({"dtype": "int16"}, (), "dtype"),
    ({}, ("dtype",), "dtype"),
])
def test_unknown_bound_mode_or_dtype_is_refused(tmp_path, header, drop, match):
    """A reader that does not know a bound mode or dtype cannot tell what the chunks
    hold (a relative-bound pack stores logarithms): both readers refuse instead of
    decoding it as an absolute-bound float32 pack."""
    p = tmp_path / "ok.nvpk"
    neve.write_pack(p, _smooth_3d((4, 16, 16), seed=2), eb=0.05, chunks=(4, 8, 8))
    bad = tmp_path / "bad.nvpk"
    bad.write_bytes(_reseal(p.read_bytes(), header=header, drop=drop))
    with pytest.raises(ValueError, match=match):
        neve.open_pack(bad, backend="numba")
    neve_rs = pytest.importorskip("neve_rs")
    with pytest.raises(ValueError, match=match):
        neve_rs.CloudPack(str(bad))


@pytest.mark.parametrize("progressive", [None, 4])
def test_exact_zero_float64_source_keeps_bound(tmp_path, progressive):
    """exact_zero=True rounded float64 input to float32 before encoding and verified
    against the rounded copy: with eb within a few float32 spacings of the data the
    error against the array passed in reached 1.2 eb (the plain path never did)."""
    rng = np.random.default_rng(3)
    arr = 3000.0 + rng.uniform(0.0, 1.0, (8, 32, 32))
    arr[rng.random(arr.shape) < 0.3] = 0.0
    arr[:, :5, :7] = np.nan
    eb = 3e-4
    p = tmp_path / "ez64.nvpk"
    for encoder in ("numba", "rust"):
        neve.write_pack(p, arr, eb=eb, exact_zero=True, chunks=(8, 16, 16), progressive=progressive, encoder=encoder)
        outs = []
        for backend in ("rust", "numba"):
            with neve.open_pack(p, backend=backend) as pk:
                out = pk[:]
                outs.append(out)
                valid = ~np.isnan(arr)
                assert np.array_equal(np.isnan(out), ~valid)
                assert np.max(np.abs(out[valid].astype(np.float64) - arr[valid])) <= eb
                assert np.all(out[valid & (arr == 0.0)] == 0.0)
                if progressive:
                    prev = pk.read_preview()
                    coarse = arr[::progressive, ::progressive, ::progressive]
                    vc = ~np.isnan(coarse)
                    assert np.array_equal(np.isnan(prev), ~vc)
                    assert np.max(np.abs(prev[vc].astype(np.float64) - coarse[vc])) <= eb
        assert np.array_equal(outs[0], outs[1], equal_nan=True)


def test_exact_zero_refuses_hi_and_keeps_float32_bytes(tmp_path):
    """`hi` was written to the header of an exact_zero pack but never applied to the
    values (the EWD2 wrapper has no upper limit): it is refused now. The bytes of a
    float32 exact_zero pack are those the writer at commit 4db814b produced."""
    import hashlib
    rng = np.random.default_rng(3)
    shape = (24, 45, 90)
    arr = rng.gamma(0.3, 2e-4, shape).astype("f4")
    arr[rng.random(shape) < 0.4] = 0
    arr[:, :10] = rng.uniform(0, 5e-5, (shape[0], 10, shape[2]))
    arr[:, 30:, :20] = np.nan
    arr[5, 20, 40:44] = np.nan
    p = tmp_path / "ez32.nvpk"
    with pytest.raises(ValueError, match="hi"):
        neve.write_pack(p, arr, eb=1e-4, exact_zero=True, hi=0.004, chunks=(24, 16, 32))
    assert not p.exists()
    recorded = {
        None: "75cc142a87e081f186cf0f6d33e9a41839cbc35f1738e50245f83ee73240a7ab",
        4: "6d525c7a1991fae09abaae52be5ab2843e5d95c2db992b6b73891598cdf7bd4a",
    }
    for progressive, sha in recorded.items():
        for encoder in ("numba", "rust"):
            neve.write_pack(p, arr, eb=1e-4, exact_zero=True, dry_below=1e-8, chunks=(24, 16, 32),
                            progressive=progressive, encoder=encoder)
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, (progressive, encoder)
            with neve.open_pack(p) as pk:
                assert pk.bound["hi"] is None and pk.bound["lo"] == 0.0


_BIG = (1 << 63) + 5
CRAFTED = {
    "chunks with 0": lambda raw: _reseal(raw, header={"chunks": [4, 0, 8]}),
    "chunks all 0": lambda raw: _reseal(raw, header={"chunks": [0, 0, 0], "grid": [0, 0, 0]}),
    "shape with 0": lambda raw: _reseal(raw, header={"shape": [4, 0, 16]}),
    "negative chunk": lambda raw: _reseal(raw, header={"chunks": [4, -8, 8]}),
    "float chunk": lambda raw: _reseal(raw, header={"chunks": [4, 8.5, 8]}),
    "chunks not a list": lambda raw: _reseal(raw, header={"chunks": "4,8,8"}),
    "shape missing": lambda raw: _reseal(raw, drop=("shape",)),
    "rank missing": lambda raw: _reseal(raw, drop=("rank",)),
    "bound missing": lambda raw: _reseal(raw, drop=("bound",)),
    "order a number": lambda raw: _reseal(raw, header={"order": 7}),
    "progressive a number": lambda raw: _reseal(raw, header={"progressive": 4}),
    "huge shape": lambda raw: _reseal(
        raw, header={"shape": [2**32 - 1] * 3, "chunks": [1, 1, 1], "grid": [2**32 - 1] * 3}),
    "dimension above u32": lambda raw: _reseal(raw, header={"shape": [4, 16, 2**40], "grid": [1, 2, 2**37]}),
    "misaligned progressive chunks": lambda raw: _reseal(
        raw, header={"progressive": {"stride": 4}, "chunks": [4, 6, 8], "grid": [1, 3, 2]}, index=bytes(6 * 48)),
    "index length 2^63+5": lambda raw: _reseal(raw, index=_index_with(raw, length=_BIG)),
    "index length 2^40": lambda raw: _reseal(raw, index=_index_with(raw, length=1 << 40)),
    "index offset 2^64-8": lambda raw: _reseal(raw, index=_index_with(raw, offset=(1 << 64) - 8)),
    "index offset and length 2^64-1": lambda raw: _reseal(
        raw, index=_index_with(raw, offset=(1 << 64) - 1, length=(1 << 64) - 1)),
    "preamble lengths 4 GiB": lambda raw: _reseal(raw, hl=2**32 - 1, il=2**32 - 1),
    "preamble index length 200 MiB": lambda raw: _reseal(raw, il=200 << 20),
    "preamble above the limit": lambda raw: _reseal(raw, hl=200 << 20, il=200 << 20),
}


@pytest.mark.parametrize("case", sorted(CRAFTED))
def test_crafted_header_or_index_is_valueerror_not_a_crash(tmp_path, case):
    """Malformed header content (a SHA-256 over a hostile header still matches) raised
    ZeroDivisionError, TypeError, KeyError or OverflowError in Python and panicked in
    Rust (PanicException is not an Exception); preamble lengths, which no checksum
    covers, could ask for 8 GiB. All of it is ValueError now, before any large read."""
    arr = _smooth_3d((4, 16, 16), seed=5)
    p = tmp_path / "ok.nvpk"
    neve.write_pack(p, arr, eb=0.05, chunks=(4, 8, 8))
    bad = tmp_path / "bad.nvpk"
    bad.write_bytes(CRAFTED[case](p.read_bytes()))

    def read_python(src, backend):
        with neve.open_pack(src, backend=backend) as pk:
            pk.verify()
            return pk[:]

    for src in (bad, bad.as_uri()):               # plain path, and through fsspec
        for backend in ("numba", "rust"):
            with pytest.raises(ValueError):
                read_python(src, backend)

    neve_rs = pytest.importorskip("neve_rs")

    def read_native():
        pk = neve_rs.CloudPack(str(bad))
        pk.verify()
        return pk.read_slice((0, 4), (0, 16), (0, 16))

    with pytest.raises(Exception) as info:        # a Rust panic is a BaseException: not caught here
        read_native()
    assert isinstance(info.value, (ValueError, OSError)), type(info.value)


def test_preamble_limit_is_checked_before_reading(tmp_path):
    """header_len + index_len above the limit is refused from the first read alone."""
    from neve import pack as e5pack
    arr = _smooth_3d((4, 16, 16), seed=5)
    p = tmp_path / "ok.nvpk"
    neve.write_pack(p, arr, eb=0.05, chunks=(4, 8, 8))
    raw = p.read_bytes()
    bad = tmp_path / "bad.nvpk"
    bad.write_bytes(_reseal(raw, hl=cloudpack.MAX_HEAD_INDEX, il=1))
    reads = []

    def note(kind, **info):
        if kind == "read":
            reads.append(info["bytes"])

    e5pack.add_observer(note)
    try:
        with pytest.raises(ValueError, match="limit"):
            neve.open_pack(bad, backend="numba")
    finally:
        e5pack.remove_observer(note)
    assert reads == [len(raw)]                    # the one HEAD_READ, nothing after it
    # at the limit the lengths are accepted, and then found to exceed the file
    bad.write_bytes(_reseal(raw, hl=cloudpack.MAX_HEAD_INDEX - 1, il=1))
    with pytest.raises(ValueError, match="truncated"):
        neve.open_pack(bad, backend="numba")


# ---------------------------------------------------------------- exact_zero: the total-preserving retry

# sha256 of the packs the writer before the retry existed (commit 0e2842f) wrote for
# test_wetdry.surplus_field(): standard, then progressive=4
SURPLUS_PACK_SHA = {
    None: "54b538fcc388a32ff524611c876f037fe321b8e9377ba4fc001dccafb743efc2",
    4: "db6ae933b92aada5f40481e99a2637fc9993d683880369073702c30527945de8",
}


def _stored_bounds(path):
    """{chunk: the bound its stored blob states} for the non-empty chunks of a pack
    (the base blob's in a progressive pack: it holds for the detail blob too)."""
    from neve import wetdry
    raw = open(path, "rb").read()
    off_f, len_f = ("offset", "length")
    with neve.open_pack(path) as pk:
        if pk.progressive_stride is not None:
            off_f, len_f = "base_offset", "base_length"
        out = {}
        for coord in np.ndindex(*pk.grid):
            e = pk.index[coord]
            if int(e[len_f]):
                o = pk.data0 + int(e[off_f])
                out[coord] = wetdry.stored_bound(raw[o:o + int(e[len_f])])
    return out


def _check_exact_zero(arr, out, eb, dry_below):
    """The guarantees of CLOUD_PACK.md section 7, against the source."""
    valid = ~np.isnan(arr)
    assert out.dtype == np.float32
    assert np.array_equal(np.isnan(out), ~valid), "missing exactly as the source"
    assert np.all(out[valid & (arr <= dry_below)] == 0.0), "dry decodes to exactly 0"
    assert np.all(out[valid] >= 0.0)
    assert np.max(np.abs(out[valid].astype(np.float64) - arr[valid])) <= eb


@pytest.mark.parametrize("progressive", [None, 4])
def test_exact_zero_retry_keeps_totals_and_readers_need_nothing_new(tmp_path, progressive):
    """A field whose total the per-chunk value c cannot keep (test_wetdry.surplus_field)
    was 18 % high with every value within the bound. The writer now encodes the
    chunks that are off again with a tighter bound. The header and the layout are what
    they were, so `verify()`, the Python decoder and the Rust reader take the pack as
    it is; with the retry off the file is byte for byte the one written before."""
    import hashlib
    from test_wetdry import SURPLUS_EB, surplus_field, total_error
    arr, eb, dry_below = surplus_field(), SURPLUS_EB, 1e-8
    kw = dict(eb=eb, exact_zero=True, dry_below=dry_below, chunks=(24, 48, 48), progressive=progressive)
    paths, sizes = {}, {}
    for name, extra in (("before", dict(mass_retries=0)), ("after", {})):
        raws = []
        for encoder in ("numba", "rust"):
            p = tmp_path / f"{name}-{encoder}.nvpk"
            sizes[name] = neve.write_pack(p, arr, encoder=encoder, **kw, **extra)["total_bytes"]
            raws.append(p.read_bytes())
        assert raws[0] == raws[1], "the two encoders agree on every attempt"
        paths[name] = p
    assert hashlib.sha256(paths["before"].read_bytes()).hexdigest() == SURPLUS_PACK_SHA[progressive]

    decoded, headers = {}, {}
    for name, p in paths.items():
        outs = []
        for backend in ("rust", "numba"):
            with neve.open_pack(p, backend=backend) as pk:
                assert pk.verify() == 6
                headers[name] = (pk.header["codec"], pk.bound, pk.header["sparse_nan_chunks"])
                out = pk[:]
                _check_exact_zero(arr, out, eb, dry_below)
                sub = pk[5:17, 40:70, 30:120]                       # across chunks coded with different bounds
                assert np.array_equal(sub, out[5:17, 40:70, 30:120], equal_nan=True)
                if progressive:
                    prev = pk.read_preview()
                    _check_exact_zero(arr[::progressive, ::progressive, ::progressive], prev, eb, dry_below)
                    outs.append(prev)
                outs.append(out)
        half = len(outs) // 2
        for a, b in zip(outs[:half], outs[half:]):
            assert np.array_equal(a, b, equal_nan=True), "Rust and Python readers agree"
        decoded[name] = outs[:half]
    assert headers["before"] == headers["after"]
    assert headers["after"][1]["eb"] == eb and headers["after"][1]["exact_zero"] == {
        "dry_below": dry_below, "mass_correct": True}

    before, after = total_error(arr, decoded["before"][-1]), total_error(arr, decoded["after"][-1])
    assert before > 0.15, before
    assert abs(after) < 0.01, after
    if progressive:
        coarse = arr[::progressive, ::progressive, ::progressive]
        assert total_error(coarse, decoded["before"][0]) > 0.15
        assert abs(total_error(coarse, decoded["after"][0])) < 0.02
    # per chunk: the worst total, among chunks that hold something
    def worst(out):
        errs = []
        for iy in range(2):
            for ix in range(3):
                a = arr[:, 48 * iy:48 * iy + 48, 48 * ix:48 * ix + 48]
                if np.nansum(a) > 0:
                    errs.append(abs(total_error(a, out[:, 48 * iy:48 * iy + 48, 48 * ix:48 * ix + 48])))
        return max(errs)
    assert worst(decoded["before"][-1]) > 0.5 and worst(decoded["after"][-1]) < 0.03

    # which chunks were encoded again, read from the blobs themselves
    b0, b1 = _stored_bounds(paths["before"]), _stored_bounds(paths["after"])
    assert sorted(b0) == sorted(b1) and len(b0) == 5                # one chunk is all sea: no blob
    assert all(v == pytest.approx(eb, rel=1e-3) for v in b0.values())
    tighter = sorted(c for c, v in b1.items() if v < 0.9 * eb)
    # the three chunks that hold seepage, and one with showers that was 0.13 % high
    assert tighter == [(0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1)]
    assert all(b1[c] >= 0.24 * eb for c in tighter)                 # at most two halvings
    assert all(b1[c] == pytest.approx(eb, rel=1e-3) for c in b1 if c not in tighter)
    assert sizes["before"] < sizes["after"] < 1.35 * sizes["before"]

    # the options reach the writer: one halving, and a tolerance loose enough for none
    p1 = tmp_path / "one.nvpk"
    neve.write_pack(p1, arr, mass_retries=1, **kw)
    assert min(_stored_bounds(p1).values()) == pytest.approx(eb / 2, rel=1e-3)
    neve.write_pack(p1, arr, mass_rtol=0.7, **kw)                   # the worst chunk is 61 % high
    assert p1.read_bytes() == paths["before"].read_bytes()
    with pytest.raises(ValueError, match="mass_retries"):
        neve.write_pack(p1, arr, mass_retries=-1, **kw)
    # without mass_correct nothing is encoded again
    neve.write_pack(p1, arr, mass_correct=False, **kw)
    assert all(v == pytest.approx(eb, rel=1e-3) for v in _stored_bounds(p1).values())


def test_exact_zero_retry_chunks_decode_in_the_webassembly_reader(tmp_path):
    """The WebAssembly decoder committed under web/globe/wasm (built before the retry
    existed) decodes a chunk that was encoded again, standard and progressive, to the
    values the Python decoder gives."""
    import pathlib, shutil, subprocess
    from neve import wetdry
    from test_wetdry import SURPLUS_EB, seepage_chunk
    node = shutil.which("node")
    wasm = pathlib.Path(__file__).parents[1] / "web" / "globe" / "wasm"
    if node is None or not (wasm / "neve_wasm_bg.wasm").exists():
        pytest.skip("needs node and web/globe/wasm")
    x, eb = seepage_chunk(), SURPLUS_EB
    b, y = wetdry.compress_v2(x, eb, return_decoded=True)
    bb, db, yc, yf = wetdry.compress_progressive_v2(x, eb, coarse_stride=4, return_decoded=True)
    assert wetdry.stored_bound(b) < 0.6 * eb and wetdry.stored_bound(bb) < 0.6 * eb
    for name, data in (("std.blob", b), ("base.blob", bb), ("detail.blob", db),
                       ("std.f32", y.astype("<f4").tobytes()), ("base.f32", yc.astype("<f4").tobytes()),
                       ("full.f32", yf.astype("<f4").tobytes())):
        (tmp_path / name).write_bytes(data)
    script = tmp_path / "decode.mjs"
    script.write_text("""
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { join } from "node:path";
const [wasmDir, dir] = process.argv.slice(2);
const wasm = await import(pathToFileURL(join(wasmDir, "neve_wasm.js")).href);
wasm.initSync({ module: readFileSync(join(wasmDir, "neve_wasm_bg.wasm")) });
const rd = (n) => new Uint8Array(readFileSync(join(dir, n)));
const same = (f32, n) => {
  const want = rd(n), got = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  return want.length === got.length && want.every((v, i) => v === got[i]);
};
const shape = new Uint32Array([24, 48, 48]);
const res = [
  same(wasm.nvpk_decode_chunk(rd("std.blob"), shape, true), "std.f32"),
  same(wasm.nvpk_decode_base(rd("base.blob"), shape, 4, true), "base.f32"),
  same(wasm.nvpk_decode_full(rd("base.blob"), rd("detail.blob"), shape, true), "full.f32"),
];
console.log(res.join(","));
process.exit(res.every(Boolean) ? 0 : 1);
""")
    r = subprocess.run([node, str(script), str(wasm), str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "true,true,true", (r.stdout, r.stderr)
