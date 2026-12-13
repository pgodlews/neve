"""Voxel precision, native decoder parity and compatibility with shared maps."""
import struct

import numpy as np
import pytest

import neve
from neve import backend, safe


def volume(shape):
    x = np.random.default_rng(31).normal(size=shape)
    x[0, 1, 2] = np.nan
    x[-1, 2, 3] = np.inf
    limits = np.full(x.shape, 0.25)
    limits[1::2, ::2, 1::2] = 0.015
    limits[::16, ::16, ::16] = 0.001
    return x, limits


def test_surface_spacing_and_neighbours():
    x = np.zeros((4, 4, 5))
    x[2:] = 2
    x[0, 0, 0] = np.nan
    x[-1, -1, -1] = np.inf
    change = neve.surface_change(x, spacing=(4, 1, 1))
    np.testing.assert_array_equal(change[1:3], 0.5)
    np.testing.assert_array_equal(change[[0, 3]], 0)
    for threshold in (None, 0, 0.5, 0.51):
        m = neve.surface_bounds(x, coarse=1, fine=0.01, threshold=threshold, spacing=(4, 1, 1))
        expected = np.full(x.shape, 1.)
        if threshold != 0.51:
            expected[1:3] = 0.01
        np.testing.assert_array_equal(m, expected)


def test_surface_singleton_flat_and_missing():
    x = np.array([[0, 2, 2, np.nan, 0, 0]])
    np.testing.assert_array_equal(neve.surface_change(x), [[2, 2, 0, 0, 0, 0]])
    for value in [4, np.nan, np.inf]:
        a = np.full((1, 1, 2), value)
        np.testing.assert_array_equal(neve.surface_bounds(a, coarse=2, fine=1), 2)


@pytest.mark.parametrize("opts", [dict(fine=0), dict(fine=3), dict(coarse=np.inf),
                                  dict(threshold=-1), dict(threshold=np.nan),
                                  dict(spacing=[1, 1]), dict(spacing=[1, 0, 1])])
def test_surface_invalid(opts):
    with pytest.raises(ValueError):
        neve.surface_bounds(np.ones((2, 2, 2)), **(dict(fine=1, coarse=2) | opts))


@pytest.mark.parametrize("layout", ["stack", "slices", "auto"])
@pytest.mark.parametrize("shape", [(19, 21, 23), (13, 116, 101)])
def test_bound_map(layout, shape):
    x, limits = volume(shape)
    x, limits = x[..., ::-1], limits[..., ::-1]
    rules = [(-0.1, 0.2, 0.003)]
    blob = neve.compress_array(x, 0.1, layout=layout, rules=rules, ebmap=limits)
    y = neve.decompress_array(blob, backend="numba")
    if getattr(backend.neve_rs(), "HAS_VOXEL_BOUNDS", False):
        assert y.tobytes() == neve.decompress_array(blob, backend="rust", threads=4).tobytes()
    np.testing.assert_array_equal(y[-1], neve.decompress_array(blob, index=-1))
    finite = np.isfinite(x)
    np.testing.assert_array_equal(x[~finite], y[~finite])
    expected = np.minimum(limits, 0.1)
    selected = (x >= -0.1) & (x <= 0.2)
    expected[selected] = np.minimum(expected[selected], 0.003)
    assert np.all(np.abs(x[finite] - y[finite]) <= expected[finite])
    np.testing.assert_array_equal(safe.local_bounds(x, 0.1, rules, limits), expected)
    _, actual, spans = neve.array._parse(blob)
    for start, length in spans:
        assert blob[start+4] == (4 if actual == "stack" else 3)


def test_repeated_map_uses_legacy_stream():
    x, m = volume((5, 12, 17))
    shared = m[1]
    for layout in ("stack", "slices", "auto"):
        b = neve.compress_array(x, 0.25, ebmap=shared, layout=layout)
        assert b == neve.compress_array(x, 0.25, ebmap=np.broadcast_to(shared, x.shape), layout=layout)
    with pytest.raises(ValueError):
        neve.compress_array(x[0], 0.25, ebmap=m[:1])
    with pytest.raises(ValueError):
        neve.compress_array(x, 0.25, ebmap=m[:-1])


def test_older_rust_fallback(monkeypatch):
    rs = backend.neve_rs()
    if rs is None:
        pytest.skip("requires neve-rs")
    monkeypatch.setattr(rs, "HAS_VOXEL_BOUNDS", False, raising=False)
    x, m = volume((4, 13, 20))
    b = neve.compress_array(x, 0.25, ebmap=m, layout="stack")
    np.testing.assert_array_equal(neve.decompress_array(b), neve.decompress_array(b, backend="numba"))
    with pytest.raises(ImportError):
        neve.decompress_array(b, backend="rust")


def test_invalid_volume_directory():
    x, m = volume((4, 13, 20))
    b = safe.compress(x, 0.25, ebmap=m)
    header, digest, sections = safe._unpack(b)
    assert b[4:6] == b"\x04\0"
    e = sections[-1]
    bad = [b[:4] + b"\x03\0" + b[6:]]
    for changed in [e[:6], e[:2]+b"\x03\0"+e[4:], e[:8]+b"\0"+e[9:],
                    e[:9]+struct.pack("<d", np.nan)+e[17:], e[:-2]]:
        bad.append(safe._pack(header, digest, sections[:-1]+[changed]))
    for blob in bad:
        with pytest.raises(ValueError):
            safe.decompress(blob, check=False)
        rs = backend.neve_rs()
        if getattr(rs, "HAS_VOXEL_BOUNDS", False):
            with pytest.raises(ValueError):
                rs.decode_blobs(blob, [(0, len(blob))], check_digest=False)


def test_custom_surface_region_and_flat_volume():
    z, y, x = np.ogrid[:23, :31, :35]
    field = np.sqrt((z - 11.)**2 + (y - 15.)**2 + (x - 17.)**2)
    bounds = neve.surface_bounds(field, coarse=0.1, fine=0.02)
    bounds[7:10, 5:15, :8] = 0.001
    b = neve.compress_array(field, 0.1, ebmap=bounds)
    assert np.all(np.abs(neve.decompress_array(b) - field) <= bounds)
    constant = neve.compress_array(np.zeros_like(field), 0.1, ebmap=bounds, layout="stack")
    assert constant[20] == 3
    np.testing.assert_array_equal(neve.decompress_array(constant), 0)


def test_voxel_map_input_errors():
    x, m = volume((4, 13, 20))
    with pytest.raises(TypeError):
        neve.compress_array(x, 0.25, ebmap=np.ma.array(m))
    for value in [0, -1, np.nan, np.inf]:
        m[2, 4, 3] = value
        with pytest.raises(ValueError):
            neve.compress_array(x, 0.25, ebmap=m)
    with pytest.raises(ValueError, match="255"):
        neve.compress_array(x, 0.25, ebmap=np.linspace(0.01, 0.2, x.size).reshape(x.shape),
                            layout="stack")


def test_smallest_charges_map_and_header():
    x, m = volume((6, 29, 33))
    opts = dict(rules=[(-0.1, 0.05, 0.0005)])
    candidates = [
        neve.compress_array(x, 0.25, ebmap=m, layout=layout, **opts)
        for layout in ("stack", "slices")
    ]
    candidates.append(neve.compress_array(x, 0.25, ebmap=m.min(axis=0), layout="stack", **opts))
    candidates.append(neve.compress_array(x, m.min(), layout="stack", **opts))
    b = neve.compress_array(x, 0.25, ebmap=m, layout="smallest", **opts)
    assert b == min(candidates, key=len)
    valid = np.isfinite(x)
    err = abs(neve.decompress_array(b)[valid] - x[valid])
    assert np.all(err <= safe.local_bounds(x, 0.25, ebmap=m, **opts)[valid])


def test_c_decoder_volume(tmp_path):
    import os
    import subprocess

    cli = os.getenv("NEVE_C_DECODER")
    if not cli:
        pytest.skip("set NEVE_C_DECODER to the built neve-decode-c executable")
    x, m = volume((19, 25, 33))
    blob = safe.compress(x, 0.1, ebmap=m, rules=[(-0.5, 0.1, 0.002)])
    src = tmp_path / "volume.blob"
    dst = tmp_path / "decoded.f32"
    src.write_bytes(blob)
    command = [cli, "decode", src, "-o", dst]
    subprocess.run(command, check=True)
    assert dst.read_bytes() == safe.decompress(blob).astype("<f4").tobytes()
    header, digest, sections = safe._unpack(blob)
    e = sections[-1]
    for invalid in (e[:5], e[:2]+b"\x01\0"+e[4:], e[:-2]):
        src.write_bytes(safe._pack(header, digest, sections[:-1]+[invalid]))
        proc = subprocess.run(command, capture_output=True)
        assert proc.returncode > 0


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 5), (1, 4, 2)])
def test_all_neighbours_against_direct_search(shape):
    x = np.random.default_rng(55).normal(size=shape)
    x.flat[1] = np.nan
    spacing = np.arange(1, x.ndim + 1)
    expected = np.zeros_like(x)
    for i in np.ndindex(shape):
        for j in np.ndindex(shape):
            diff = np.subtract(i, j)
            if max(abs(diff)) != 1 or not np.isfinite([x[i], x[j]]).all():
                continue
            slope = abs(x[i] - x[j]) / np.linalg.norm(diff * spacing)
            expected[i] = max(expected[i], slope)
    actual = neve.surface_change(x, spacing=spacing, neighbours=3**x.ndim-1)
    np.testing.assert_allclose(actual, expected)
    assert np.all(actual >= neve.surface_change(x, spacing=spacing))


def test_diagonal_normalisation_and_threshold():
    z, y, x = np.indices((3, 3, 3))
    field = z + y + x
    assert neve.surface_change(field)[1, 1, 1] == 1
    assert neve.surface_change(field, neighbours=26)[1, 1, 1] == pytest.approx(np.sqrt(3))
    m = neve.surface_bounds(field, coarse=1, fine=0.01, threshold=1.6, neighbours=26)
    assert m[1, 1, 1] == 0.01
    with pytest.raises(ValueError):
        neve.surface_change(field, neighbours=8)


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 3, 9), (4, 1, 1), (5, 2, 1),
                                   (2, 3, 4), (13, 33, 65)])
@pytest.mark.parametrize("neighbours", [6, 26])
def test_native_surface_equivalence(shape, neighbours, monkeypatch):
    rs = backend.neve_rs()
    if not hasattr(rs, "_surface_change"):
        pytest.skip("requires Rust volume scoring")
    x = np.random.default_rng(9).normal(size=shape).astype("f")
    x.flat[::23] = np.nan
    x.flat[2::17] = np.inf
    x.flat[3::15] = -np.inf
    if x.size > 2:
        x.flat[:2] = [np.finfo("f").max, -np.finfo("f").max]
    x.setflags(write=False)
    opts = dict(neighbours=neighbours, spacing=(0.29, 0.26, 1.0))
    original = rs._surface_change
    calls = []

    def tracked(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(rs, "_surface_change", tracked)
    score = neve.surface_change(x, **opts)
    bounds = neve.surface_bounds(x, coarse=0.1, fine=0.01, **opts)
    assert calls == [True, True]
    monkeypatch.delattr(rs, "_surface_change")
    assert score.tobytes() == neve.surface_change(x, **opts).tobytes()
    assert bounds.tobytes() == neve.surface_bounds(x, coarse=0.1, fine=0.01, **opts).tobytes()


def test_surface_fallback(monkeypatch):
    def unexpected():
        pytest.fail("only aligned C-order float32 volumes can use the native path")

    monkeypatch.setattr(backend, "neve_rs", unexpected)
    x = np.arange(24, dtype="f").reshape(2, 3, 4)
    unaligned = np.ndarray(x.shape, dtype="f", buffer=bytearray(x.nbytes + 1), offset=1)
    unaligned[:] = x
    for field in (x[::-1], x.transpose(), unaligned, x.astype(x.dtype.newbyteorder("S")), x[0]):
        np.testing.assert_array_equal(neve.surface_change(field), neve.surface_change(field.astype(float)))


def test_native_surface_validation():
    rs = backend.neve_rs()
    if not hasattr(rs, "_surface_change"):
        pytest.skip("requires Rust volume scoring")
    x = np.ones((2, 3, 4), np.float32)
    for offset in [(2, 0, 0, 1.), (1, -2, 0, 1.), (1, 1, 2, 1.), (1, 0, 0, np.nan)]:
        with pytest.raises(ValueError):
            rs._surface_change(x, [offset])
    with pytest.raises(ValueError):
        rs._surface_change(x.transpose(), [])
    with pytest.raises(ValueError):
        rs._surface_change(x[:0], [])
