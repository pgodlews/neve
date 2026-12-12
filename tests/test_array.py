"""The generic grid interface preserves rank and verifies every valid value."""
import struct
import zlib

import numpy as np
import pytest

import neve
from neve import backend, safe


def grid(shape, dtype=np.float32):
    return np.random.default_rng(711).normal(size=shape).astype(dtype)


@pytest.mark.parametrize("shape", [(3, 1), (21, 27), (1, 21, 27), (7, 35, 65)])
@pytest.mark.parametrize("layout", ["stack", "slices", "auto"])
def test_round_trip(shape, layout):
    x = grid(shape)[..., ::-1]
    x.flat[:3] = np.nan, -np.inf, np.inf
    original = x.copy()
    b = neve.compress_array(x, 0.03, layout=layout)
    info = neve.array_info(b)
    assert info["shape"] == shape
    if layout != "auto":
        assert info["layout"] == layout
    y = neve.decompress_array(b)
    assert y.shape == shape and y.dtype == np.float32
    np.testing.assert_array_equal(x, original)
    valid = np.isfinite(x)
    np.testing.assert_array_equal(y[~valid], x[~valid])
    assert np.all(np.abs(x[valid].astype(float) - y[valid]) <= 0.03)


@pytest.mark.parametrize("layout", ["auto", "slices", "stack"])
def test_tolerances(layout):
    x = grid((12, 120, 104), np.float64)
    x[0] = np.nan
    x[1, 0, :3] = -0.2, 0, 0.2
    limits = np.full(x.shape[1:], 0.1)
    limits[10:35] = 0.002
    rules = [(-0.2, 0.2, 0.01)]
    b = neve.compress_array(x, 0.1, rules=rules, ebmap=limits, layout=layout)
    y = neve.decompress_array(b)
    assert np.isnan(y[0]).all()
    assert np.all(np.abs(y[1:]-x[1:]) <= safe.local_bounds(x, 0.1, rules, limits)[1:])


def test_small_auto_selects_shorter_stream():
    for x in (grid((5, 24, 40)), np.full((3, 17, 19), np.nan, np.float32)):
        a, b = (neve.compress_array(x, 0.01, layout=k) for k in ("stack", "slices"))
        assert neve.compress_array(x, 0.01) == min((a, b), key=len)


@pytest.mark.parametrize("layout", ["stack", "slices", "auto"])
def test_backends(layout):
    if backend.rust_encoder_problem():
        pytest.skip("requires compatible neve-rs")
    x = grid((16, 160, 112))
    x[:, :3, :4] = np.nan
    b = neve.compress_array(x, 0.01, layout=layout, encoder="rust")
    assert b == neve.compress_array(x, 0.01, layout=layout, encoder="numba")
    np.testing.assert_array_equal(neve.decompress_array(b, backend="rust"),
                                  neve.decompress_array(b, backend="numba"))


@pytest.mark.parametrize("x", [grid((2,)), grid((1, 2, 1, 3)), np.ones((2, 2), int),
                                np.ones((2, 2), complex), np.ma.array(grid((2, 3)))])
def test_unsupported_input(x):
    with pytest.raises(TypeError):
        neve.compress_array(x, 0.01)


def test_invalid_options():
    for kw in (dict(layout="flat"), dict(lo=1, hi=1), dict(ebmap=np.ones((1, 2))),
               dict(rules=[(1, 2, 0.1)]*256)):
        with pytest.raises(ValueError):
            neve.compress_array(grid((3, 4)), 1, **kw)
    for x in (np.empty((1, 0)), np.zeros((65536, 1))):
        with pytest.raises(ValueError):
            neve.compress_array(x, 1)


def test_damaged_data():
    b = neve.compress_array(grid((4, 10, 12)), 0.01, layout="slices")
    for broken in (b[:5], b[:-1], b + b"x", b"BAD!" + b[4:]):
        with pytest.raises(ValueError):
            neve.decompress_array(broken)
    for offset in (5, 6, 12, 28, 28 + 11):
        bad = bytearray(b)
        bad[offset] ^= 128
        struct.pack_into("<I", bad, len(bad)-4, zlib.crc32(bad[:-4]))
        with pytest.raises(ValueError):
            neve.decompress_array(bad)


@pytest.mark.parametrize("layout", ["stack", "slices"])
def test_plane(layout):
    x = grid((6, 30, 80))
    b = neve.compress_array(x, 0.02, layout=layout)
    y = neve.decompress_array(b)
    for index in (0, 3, -1):
        np.testing.assert_array_equal(y[index], neve.decompress_array(b, index=index))
    for index in (-7, 6):
        with pytest.raises(IndexError):
            neve.decompress_array(b, index=index)
    with pytest.raises(IndexError):
        neve.decompress_array(neve.compress_array(x[0], 0.02), index=0)


def test_read_one_slice(monkeypatch):
    b = neve.compress_array(grid((7, 8, 12)), 0.01, layout="slices")
    seen = []
    original = safe.decompress

    def record(blob):
        seen.append(blob)
        return original(blob)

    monkeypatch.setattr(safe, "decompress", record)
    neve.decompress_array(b, index=3, backend="numba")
    assert len(seen) == 1


@pytest.mark.parametrize("threads, error", [(0, ValueError), (-1, ValueError), (1.5, TypeError),
                                            (True, TypeError), (np.bool_(False), TypeError)])
def test_invalid_threads(threads, error):
    x = grid((3, 4))
    with pytest.raises(error):
        neve.compress_array(x, 1, threads=threads)
    with pytest.raises(error):
        neve.decompress_array(neve.compress_array(x, 1), threads=threads)


@pytest.mark.parametrize("layout", ["stack", "slices", "auto"])
def test_parallel_same_bytes_and_planes(layout):
    if backend.rust_encoder_problem():
        pytest.skip("requires compatible neve-rs")
    x = grid((12, 128, 128))[:, :, ::-1]
    x[0] = np.nan
    x[2] = 0
    x[4, 2, 1] = np.inf
    b = neve.compress_array(x, 0.02, layout=layout, encoder="rust")
    assert b == neve.compress_array(x, 0.02, layout=layout, encoder="rust", threads=np.int64(4))
    y = neve.decompress_array(b, backend="rust")
    assert y.tobytes() == neve.decompress_array(b, backend="rust", threads=4).tobytes()
    assert y[-2].tobytes() == neve.decompress_array(b, backend="rust", threads=4, index=-2).tobytes()


def test_threads_reference_fallback():
    x = grid((4, 35, 65), np.float64)
    options = dict(layout="slices", rules=[(-0.1, 0.1, 0.01)])
    b = neve.compress_array(x, 0.1, encoder="numba", **options)
    assert b == neve.compress_array(x, 0.1, encoder="numba", threads=4, **options)
    y = neve.decompress_array(b, backend="numba", threads=4)
    if not backend.rust_encoder_problem():
        assert b == neve.compress_array(x, 0.1, encoder="rust", threads=4, **options)
        np.testing.assert_array_equal(y, neve.decompress_array(b, backend="rust", threads=4))


def test_decode_worker_limit(monkeypatch):
    import os

    if backend.neve_rs() is None:
        pytest.skip("requires neve-rs")
    original = backend.neve_rs().decode_blobs
    workers = []

    def record(data, spans, *, threads):
        workers.append(threads)
        return original(data, spans, threads=threads)

    x = grid((5, 8, 12))
    b = neve.compress_array(x, 0.01, layout="slices")
    short = neve.compress_array(x[:2], 0.01, layout="slices")
    monkeypatch.setattr(os, "process_cpu_count", lambda: 4, raising=False)
    monkeypatch.setattr(backend.neve_rs(), "decode_blobs", record)
    neve.decompress_array(b, backend="rust")
    neve.decompress_array(b, backend="rust", threads=8)
    neve.decompress_array(b, backend="rust", threads=8, index=1)
    neve.decompress_array(short, backend="rust", threads=4)
    assert workers == [1, 4, 1, 2]
