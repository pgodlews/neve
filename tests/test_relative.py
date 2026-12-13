"""Pointwise limits apply to the final float32 output, including indexed reads."""
import csv
from pathlib import Path
import struct
import zlib

import numpy as np
import pytest

import neve
from neve import backend


def check(x, y, limit):
    assert y.shape == x.shape and y.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
    valid = ~np.isnan(x)
    a = x[valid].astype(float)
    assert np.all(np.abs(y[valid]-a) <= limit*np.abs(a))
    np.testing.assert_array_equal(np.sign(a), np.sign(y[valid]))


@pytest.mark.parametrize("layout", ["stack", "slices", "group2", "group8", "split4", "auto", "smallest"])
@pytest.mark.parametrize("limit", [1e-4, .9999])
def test_signed_volume(layout, limit):
    rng = np.random.default_rng(152)
    x = np.exp(rng.uniform(-60, 60, size=(7, 11, 13)))[:, ::-1]
    x[:, ::2] *= -1
    x[0, 3] = np.nan
    x[3, 5] = 0.
    opts = dict(rtol=limit, layout=layout)
    data = neve.compress_array(x, encoder="numba", **opts)
    assert data[:4] == b"NVR1"
    assert neve.array_info(data)["rtol"] == limit
    y = neve.decompress_array(data, backend="numba")
    check(x, y, limit)
    for i in range(-len(x), len(x)):
        assert neve.decompress_array(data, index=i, backend="numba").tobytes() == y[i].tobytes()
    for i in (-8, 7):
        with pytest.raises(IndexError):
            neve.decompress_array(data, index=i)
    if not backend.rust_encoder_problem():
        assert data == neve.compress_array(x, encoder="rust", threads=4, **opts)
        assert neve.decompress_array(data, backend="rust", threads=4).tobytes() == y.tobytes()
        assert neve.decompress_array(data, backend="rust", index=-2).tobytes() == y[-2].tobytes()


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
@pytest.mark.parametrize("value", [0., np.nan, -2., .25])
def test_2d_constants(dtype, value):
    x = np.full((3, 7), value, dtype=dtype)
    data = neve.compress_array(x, rtol=np.float32(.001))
    assert neve.array_info(data)["shape"] == x.shape
    check(x, neve.decompress_array(data), .001)
    with pytest.raises(IndexError):
        neve.decompress_array(data, index=0)


def test_endpoints():
    f = np.finfo("f")
    x = np.array([[f.smallest_subnormal, f.max, 0., -f.max, -f.smallest_subnormal]], "f")
    check(x, neve.decompress_array(neve.compress_array(x, rtol=.001)), .001)
    with pytest.raises(ValueError, match="cannot meet"):
        neve.compress_array(np.array([[1.5*float(f.smallest_subnormal)]]), rtol=.01)


@pytest.mark.parametrize("limit", [False, True, 0, -.1, 1., 2., np.nan, np.inf,
                                   1e-10, [.1], ".1", .1j])
def test_reject_limit(limit):
    with pytest.raises(ValueError, match="rtol"):
        neve.compress_array(np.ones((3, 3)), rtol=limit)


@pytest.mark.parametrize("options", [dict(eb=.1), dict(rules=[(0, 1, .001)]),
                                    dict(ebmap=np.ones((3, 3))), dict(lo=0), dict(hi=10)])
def test_incompatible(options):
    with pytest.raises(ValueError, match="rtol"):
        neve.compress_array(np.ones((3, 3)), rtol=.1, **options)


@pytest.mark.parametrize("value", [np.inf, -np.inf, 1e-80, -1e80])
def test_reject_range(value):
    with pytest.raises(ValueError, match="float32 range"):
        neve.compress_array(np.full((3, 3), value), rtol=.1)


def test_relative_integrity():
    x = np.ones((2, 3, 7))
    data = neve.compress_array(x, rtol=.01, layout="slices")
    end = 23 + 2*8
    for bad in (data[:4], data[:end], data[:-1], data+b"x", data[:end+4]+data):
        with pytest.raises(ValueError):
            neve.decompress_array(bad)
    for offset, fmt, value in [(4, "B", 2), (5, "d", np.nan), (13, "d", 1.), (21, "H", 1)]:
        bad = bytearray(data)
        struct.pack_into("<"+fmt, bad, offset, value)
        struct.pack_into("<I", bad, end, zlib.crc32(bad[:end]))
        with pytest.raises(ValueError, match="header"):
            neve.array_info(bad)
    bad = bytearray(data)
    bad[23] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        neve.decompress_array(bad, index=-1)
    struct.pack_into("<I", bad, end, zlib.crc32(bad[:end]))
    for i in (None, 0, -2):
        with pytest.raises(ValueError, match="digest"):
            neve.decompress_array(bad, index=i)
    check(x[1], neve.decompress_array(bad, index=-1), .01)


def test_absolute_api():
    x = np.ones((3, 3))
    with pytest.raises(TypeError, match="eb or rtol"):
        neve.compress_array(x)
    data = neve.compress_array(x, .1)
    assert data.startswith(b"NVA1") and "rtol" not in neve.array_info(data)
    assert data == neve.compress_array(x, eb=.1, rtol=None)


def test_relative_records():
    def read(stem):
        with (Path(__file__).resolve().parents[1]/"results"/(stem+".csv")).open() as f:
            return list(csv.DictReader(f))

    rows = read("relative")
    old = read("nyx_relative")
    assert len(rows) == len({(r["source"], r["sample"], r["field"], r["rtol"]) for r in rows}) == 14
    assert all(0 <= float(r["max_relative"]) <= float(r["rtol"]) for r in rows)
    nyx = [r for r in rows if r["source"] == "nyx"]
    assert len(nyx) == 6
    for row in nyx:
        assert row["negative"] == row["zeros"] == row["missing"] == "0"
        cases = {v["codec"]: v for v in old if v["passed"] == "1" and
                 (v["field"], v["relative_limit"]) == (row["field"], row["rtol"])}
        assert int(row["nbytes"]) == int(cases["hier2-auto"]["nbytes"])+27+8*16
        assert row["max_relative"] == cases["hier2-auto"]["max_relative"]
        assert int(row["nbytes"]) < min(int(v["nbytes"]) for k, v in cases.items()
                                        if not k.startswith("hier2-"))
