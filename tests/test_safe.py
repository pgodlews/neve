"""Adversarial cases from the independent review, now permanent tests."""
import sys, pathlib, struct
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import safe

METHODS = ["hier2", "hier", "ctx3", "ctx", "ctx-2d"]
rng = np.random.default_rng(1)


def smooth(shape=(3, 20, 50), scale=0.1, base=0.0):
    return (base + np.cumsum(rng.normal(0, scale, shape), axis=2)).astype(np.float32)


def check(x, y, eb):
    m = np.isfinite(x)
    assert np.array_equal(np.isnan(x), np.isnan(y))
    assert np.abs(y[m].astype(np.float64) - x[m].astype(np.float64)).max(initial=0) <= eb


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bad", [1e20, -3e38, np.inf, -np.inf, 9.96921e36])
def test_extreme_values_are_exceptions(method, bad):
    x = smooth(); x[1, 5, 5] = bad; x[2, 0, 0] = bad
    y = safe.decompress(safe.compress(x, 0.1, method))
    check(x, y, 0.1)
    assert y[1, 5, 5] == np.float32(bad) and y[2, 0, 0] == np.float32(bad)


@pytest.mark.parametrize("method", METHODS)
def test_all_nan_and_constant(method):
    x = np.full((2, 9, 11), np.nan, np.float32)
    assert np.isnan(safe.decompress(safe.compress(x, 0.1, method))).all()
    x = np.full((2, 9, 11), 273.15, np.float32)
    check(x, safe.decompress(safe.compress(x, 0.01, method)), 0.01)


def test_bound_finer_than_float32_is_refused():
    x = smooth(base=1e5)
    with pytest.raises(ValueError, match="finer than float32"):
        safe.compress(x, 5e-6)


@pytest.mark.parametrize("method", ["hier2", "ctx3", "hier"])
def test_out_of_range_input_with_limits(method):
    x = np.abs(smooth(scale=1e-4)); x[0, 3, 3] = -1e-3          # "negative rain"
    y = safe.decompress(safe.compress(x, 1e-5, method, lo=0.0))
    check(x, y, 1e-5)
    c = np.clip(smooth(scale=0.05, base=0.5), 0, 1); c[1, 2, 2] = 1.0004   # cloud slightly above 1
    check(c, safe.decompress(safe.compress(c, 1e-4, method, lo=0.0, hi=1.0)), 1e-4)


def test_value_exactly_on_rule_boundary():
    x = np.full((1, 8, 8), 0.5, np.float32)
    rules = [(0.25, 0.5, 0.01)]
    y = safe.decompress(safe.compress(x, 0.1, rules=rules))
    assert np.abs(y - x).max() <= 0.01


def test_lattice_values_on_round_boundaries():
    x = (rng.integers(0, 40, (4, 30, 40)) * 0.05).astype(np.float32)
    rules = [(0.5, 1.0, 0.01), (1.0, 1.5, 0.001)]
    y = safe.decompress(safe.compress(x, 0.1, rules=rules)).astype(np.float64)
    e = np.abs(y - x.astype(np.float64))
    for a, b, eb in rules:
        m = (x >= np.float32(a)) & (x <= np.float32(b))
        assert e[m].max() <= eb
    assert e.max() <= 0.1


def test_region_map_is_stored_not_rebuilt():
    x = smooth((2, 30, 40), base=280)
    ebmap = np.where(np.arange(40)[None, :] < 10, 0.01, 1.0) * np.ones((30, 1))
    y = safe.decompress(safe.compress(x, 1.0, ebmap=ebmap))
    e = np.abs(y.astype(np.float64) - x)
    assert e[:, :, :10].max() <= 0.01 and e.max() <= 1.0


def test_corruption_is_detected():
    x = smooth()
    b = bytearray(safe.compress(x, 0.1))
    b[len(b) // 2] ^= 0x01
    with pytest.raises(ValueError, match="checksum"):
        safe.decompress(bytes(b))
    with pytest.raises(ValueError, match="not an neve"):
        safe.decompress(b"XXXX" + bytes(b[4:]))


@pytest.mark.parametrize("method", ["hier2", "ctx3", "hier"])
def test_small_excursions_are_clamped_within_bound(method):
    eb = 1e-4
    x = np.abs(smooth(scale=1e-4)); x[0, :5, :5] = -0.9 * eb; x[1, 2, :] = -1e-9   # ERA5-like artefacts
    y = safe.decompress(safe.compress(x, eb, method, lo=0.0))
    check(x, y, eb)
    assert (y >= 0).all()
    c = np.clip(smooth(scale=0.05, base=0.5), 0, 1); c[0, 1, 1] = 1 + 0.5e-3
    yc = safe.decompress(safe.compress(c, 1e-3, method, lo=0.0, hi=1.0))
    check(c, yc, 1e-3)
    assert (yc <= 1).all()


# ---------------------------------------------------------------- review 2026-12-12

@pytest.mark.parametrize("eb", [0.1, 0.05, 0.001])
def test_float32_limits_classify_like_float_limits(eb):
    """A point one float32 step inside -eb from lo = 0: NumPy float32 limits made the
    exception thresholds float32 arithmetic (NEP 50) and stored the point as 0.0;
    Python-float limits (and the Rust encoder) code it. Same blob for every limit type."""
    x = np.nextafter(np.float32(-eb), np.float32(0)).reshape(1, 1, 1)
    ref = safe.compress(x, eb, lo=0.0, hi=1.0)
    for t in (np.float32, np.float64, int):
        assert safe.compress(x, eb, lo=t(0), hi=t(1)) == ref, t


def _seal(h, secs, dig=b"\0" * 8):
    return safe._pack(h, dig, secs)


HEAD = dict(m="hier2", s=[1, 1, 1], eb=0.1, lo=-np.inf, hi=np.inf, r=[])


@pytest.mark.parametrize("method", ["hier2", "hier", "varbound", "ctx", "ctx3"])
@pytest.mark.parametrize("n", range(5))
def test_short_range_coded_payload_is_refused(method, n):
    """Fewer than the 5 priming bytes: numba read past the end, Rust read zeros; every
    decoder now refuses (FORMAT.md section 16)."""
    b = _seal(dict(HEAD, m=method), [b"\0" * n, b"", b"", b""])
    with pytest.raises(ValueError, match="priming"):
        safe.decompress(b, check=False)


def test_malformed_containers_are_refused():
    ok = safe.compress(np.ones((1, 2, 2), np.float32), 0.1)
    h, dig, secs = safe._unpack(ok)
    assert safe.decompress(ok).shape == (1, 2, 2)
    body = ok[10:]
    # a final section declaring more bytes than the body holds (was silently truncated)
    bad = body[:-4 - len(secs[3])] + struct.pack("<I", 0xFFFFFFFF) + secs[3]
    with pytest.raises(ValueError, match="section"):
        safe.decompress(ok[:6] + struct.pack("<I", __import__("zlib").crc32(bad)) + bad)
    # three sections, an empty shape, an unknown method, a truncated header
    with pytest.raises(ValueError, match="sections"):
        safe.decompress(_seal(h, secs[:3]))
    with pytest.raises(ValueError, match="empty"):
        safe.decompress(_seal(dict(h, s=[0, 2, 2]), secs))
    with pytest.raises(ValueError):
        safe.decompress(ok[:20])
    # exceptions: a length that is not a multiple of 12, an index out of range
    import pyzstd
    for raw, msg in ((b"\0" * 13, "multiple of 12"),
                     (struct.pack("<qf", 4, 1.0), "out of range"),
                     (struct.pack("<qf", -1, 1.0), "out of range")):
        with pytest.raises(ValueError, match=msg):
            safe.decompress(_seal(h, [secs[0], secs[1], pyzstd.compress(raw), secs[3]]), check=False)


def test_zstd_bombs_are_capped():
    import pyzstd
    bomb = pyzstd.compress(b"\0" * (1 << 20), 3)
    h = dict(HEAD, m="const", s=[2, 2, 2])
    for secs in ([struct.pack("<d", 1.0), bomb, b"", b""], [struct.pack("<d", 1.0), b"", bomb, b""]):
        with pytest.raises(ValueError, match="exceeds"):
            safe.decompress(_seal(h, secs), check=False)


def test_bound_map_of_another_shape_is_refused():
    """Python broadcast a (1, X) bound map over a (Y, X) blob; Rust and C refuse it."""
    x = smooth((2, 6, 8), base=280.0)
    b = safe.compress(x, 0.1, ebmap=np.full((6, 8), 0.05))
    assert safe.decompress(b).shape == x.shape
    h, dig, (p, m, o, e) = safe._unpack(b)
    e2 = struct.pack("<HH", 1, 8) + e[4:]
    with pytest.raises(ValueError, match="bound map shape"):
        safe.decompress(_seal(h, [p, m, o, e2], dig), check=False)


def _reseal(b):
    import zlib
    o = 12 if b[:4] == b"EWD1" else 0
    if len(b) < o + 10:
        return b
    return b[:o + 6] + struct.pack("<I", zlib.crc32(b[o + 10:])) + b[o + 10:]


def test_fuzz_truncated_and_corrupted_blobs():
    """Truncated and corrupted blobs (fixtures and tiles from real packs, CRC re-sealed
    so corruption reaches the payload decoders): the reference decoder raises
    ValueError (or decodes, digest off), nothing else: no IndexError, no zstd error
    type, no crash. The Rust and C decoders run the same fuzz (tests/malformed.rs,
    nd_selftest)."""
    from neve import wetdry
    fx = pathlib.Path(__file__).parents[1] / "rust/neve-decode/tests/fixtures"
    if not fx.is_dir():                      # an installed sdist: the fixtures live in the repository
        pytest.skip("decoder fixtures are in the repository, not the sdist")
    blobs = sorted(fx.glob("*.blob")) + sorted((fx / "real").glob("*.blob"))
    assert len(blobs) >= 60
    r = np.random.default_rng(12)
    tried = refused = 0
    for p in blobs:
        b = p.read_bytes()
        o = 12 if b[:4] == b"EWD1" else 0
        muts = [b[:n] for n in sorted(set(r.integers(0, len(b), 8)) | {0, 3, 11, 12, 30, 60})]
        for _ in range(10):
            q = bytearray(b)
            i = int(r.integers(o + 10, len(b)))
            q[i] ^= 1 << int(r.integers(8))
            muts.append(_reseal(bytes(q)))
        muts += [_reseal(m) for m in muts[:6]]
        for m in muts:
            for check in (True, False):
                tried += 1
                try:
                    if m[:4] == wetdry.MAGIC:
                        wetdry._correction(m)
                        safe.decompress(m[12:], check=check)
                    else:
                        safe.decompress(m, check=check)
                except ValueError:
                    refused += 1
    assert refused > tried // 2, (refused, tried)
