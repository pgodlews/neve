"""The Rust encoder (neve_rs, rust/neve-encode) against the Python/numba reference.

Byte identity is the requirement: every blob the Rust encoder writes must equal the
Python encoder's, so month manifests hash the same whichever encoder built them.
Tests that need the Rust encoder are skipped when it cannot be used (no neve_rs, no
encoder, or a zstd that writes other bytes than pyzstd's); with
NEVE_REQUIRE_RUST_ENCODER=1 (CI parity jobs) they fail instead, so a broken build
cannot pass as a skip.
"""
import hashlib, json, os, pathlib, struct

import numpy as np
import pyzstd
import pytest

from neve import backend, build, pack, rust_encode, safe, wetdry
from neve.tiers import TIERS


def _need_rust_encoder():
    p = backend.rust_encoder_problem()
    if p is None:
        return
    if os.environ.get("NEVE_REQUIRE_RUST_ENCODER", "").strip() in ("1", "true", "yes"):
        pytest.fail(f"NEVE_REQUIRE_RUST_ENCODER is set but the Rust encoder is unavailable: {p}")
    pytest.skip(f"Rust encoder unavailable: {p}")


NO_ENCODER_NEEDED = {"test_rust_encoder_required_in_ci", "test_pyzstd_writes_the_golden_bytes"}


@pytest.fixture(autouse=True)
def rust_encoder(request):
    if request.node.originalname not in NO_ENCODER_NEEDED:
        _need_rust_encoder()

FIX = pathlib.Path(__file__).parents[1] / "rust/neve-encode/tests/fixtures"


def _cases():
    doc = json.loads((FIX / "cases.json").read_text())
    return doc["cases"]


@pytest.fixture(scope="module")
def inputs():
    return np.frombuffer(pyzstd.decompress((FIX / "inputs.f32.zst").read_bytes()), "<f4")


@pytest.fixture
def numba_decoder():
    """The pure Python reference: numba encoder and numba decoder for its self-check."""
    backend.set_backend("numba")
    yield
    backend.set_backend(None)


def _num(v):
    return float(v) if v in ("inf", "-inf") else v


def _encode_both(x, kind, p):
    p = {k: _num(v) for k, v in p.items()}
    eb = p.pop("eb")
    if kind == "wetdry":
        a = dict(method=p.get("method", "hier2"), dry_below=p.get("dry_below", 0.0),
                 mask_coder=p.get("mask_coder", "ctx"))
        py = lambda: wetdry.compress(x, eb, return_decoded=True, **a)          # noqa: E731
        rs = lambda: rust_encode.wetdry_compress(x, eb, return_decoded=True, **a)   # noqa: E731
    else:
        a = dict(method=p.get("method", "hier2"), lo=p.get("lo", -np.inf), hi=p.get("hi", np.inf),
                 strict=p.get("strict", True), allow_const=p.get("allow_const", True),
                 mask_coder=p.get("mask_coder", "zstd"))
        py = lambda: safe.compress(x, eb, return_decoded=True, **a)            # noqa: E731
        rs = lambda: rust_encode.compress(x, eb, return_decoded=True, **a)     # noqa: E731
    return py, rs


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["name"])
def test_fixture_case_byte_identical(case, inputs, numba_decoder):
    """Synthetic edge cases and a real crop of all 18 variables at every tier."""
    x = inputs[case["offset"]:case["offset"] + int(np.prod(case["shape"]))].reshape(case["shape"]).copy()
    py, rs = _encode_both(x, case["kind"], case["params"])
    if "error" in case:
        with pytest.raises(ValueError):
            py()
        with pytest.raises(ValueError):
            rs()
        return
    bp, yp = py()
    br, yr = rs()
    assert br == bp
    assert np.array_equal(yr.view(np.uint32), yp.view(np.uint32))
    # and both equal what the fixture file recorded for the Python encoder
    assert hashlib.sha256(bp).hexdigest() == case["blob_sha256"]
    # the blob decodes (digest checked) to those values with the Python decoder too
    assert np.array_equal(wetdry.decode_any(br).view(np.uint32), yr.view(np.uint32))


def test_fixtures_cover_the_blob_features(inputs, numba_decoder):
    """The fixture set exercises what it claims: methods, every mask tag, exceptions,
    rain corrections (c > 0), the wrapping globe and all 18 variables x 5 tiers."""
    seen = set()
    for c in _cases():
        if "error" in c:
            continue
        x = inputs[c["offset"]:c["offset"] + int(np.prod(c["shape"]))].reshape(c["shape"]).copy()
        b, _ = _encode_both(x, c["kind"], c["params"])[1]()
        h = wetdry.peek_any(b)
        seen.add(("method", h["m"]))
        inner = b[12:] if b[:4] == wetdry.MAGIC else b
        _, _, (payload, mb, outl, _) = safe._unpack(inner)
        seen.add(("mask", "none" if not mb else "all" if mb == b"\x01" else "ctx" if mb[:1] == b"\x02" else "zstd"))
        if outl:
            seen.add(("outliers",))
        if b[:4] == wetdry.MAGIC and struct.unpack("<f", b[4:8])[0] > 0:
            seen.add(("rain-c",))
        if c["shape"][2] == 1440:
            seen.add(("globe",))
    want = {("method", "hier2"), ("method", "hier"), ("method", "const"), ("mask", "none"),
            ("mask", "all"), ("mask", "ctx"), ("mask", "zstd"), ("outliers",), ("rain-c",), ("globe",)}
    assert want <= seen, want - seen
    real = {c["name"] for c in _cases() if c["name"].startswith("real-")}
    assert len(real) == 18 * 5


def test_encode_day_identical_on_the_grid(numba_decoder):
    """build.encode_day on whole (T, 721, 1440) fields: synthetic t2m with missing
    values, sst with land, and rain; all tiers; Rust with 1 and 4 threads."""
    from conftest import synthetic
    backend.set_encoder("numba")
    try:
        for v in ("t2m", "sst", "tp"):
            x = synthetic(v, 2, seed=7)
            ref = build.encode_day(v, x, range(5))
            for th in (1, 4):
                got = rust_encode.encode_day(v, x, range(5), threads=th)
                for t in range(5):
                    assert [hashlib.sha256(b).digest() for b in got[t]["blobs"]] == \
                           [hashlib.sha256(b).digest() for b in ref[t]["blobs"]], (v, t, th)
                    for k in ("encoded_sha256", "decoded_sha256", "max_err_over_eb", "bytes"):
                        assert got[t][k] == ref[t][k], (v, t, k)
    finally:
        backend.set_encoder(None)


@pytest.mark.parametrize("dry", [0.0, -1.862645149230957e-09, 1.862645149230957e-09,
                                 9.313225746154785e-10, 3.725290298461914e-09])
def test_rain_dry_packing_offsets_decode_dry(dry, numba_decoder):
    """ERA5 stores dry rain as 0 or a tiny packing offset (+-1.86e-9 m and others) by day.
    Every offset decodes exactly 0 (build.DRY_BELOW), wet stays wet, the bound holds, and
    Python and Rust write the same bytes. With dry at 0 the blobs differ from those of
    threshold 0 (neve <= 0.3.x) only in the stored threshold (header bytes 8-12, not used
    by the decoder), so unaffected days decode identically."""
    from conftest import synthetic
    x = synthetic("tp", 2, seed=11)
    wet = x > 0
    assert 0.2 < wet.mean() < 0.9
    x = np.where(wet, np.maximum(x, np.float32(5e-7)), np.float32(dry)).astype(np.float32)
    backend.set_encoder("numba")
    try:
        ref = build.encode_day("tp", x, [2, 4])
        got = rust_encode.encode_day("tp", x, [2, 4], threads=2)
    finally:
        backend.set_encoder(None)
    for t in (2, 4):
        assert [hashlib.sha256(b).digest() for b in got[t]["blobs"]] == \
               [hashlib.sha256(b).digest() for b in ref[t]["blobs"]], t
        assert got[t]["encoded_sha256"] == ref[t]["encoded_sha256"]
        y = np.empty_like(x)
        for b, ((y0, y1), (x0, x1)) in zip(ref[t]["blobs"], pack.TILES):
            y[:, y0:y1, x0:x1] = wetdry.decode_any(b)
        assert np.all(y[~wet] == 0), "a dry point decoded as rain"
        assert np.all(y[wet] > 0), "a wet point decoded dry"
        assert np.abs(y.astype(np.float64) - x).max() <= TIERS["tp"][t]
        if dry == 0.0:
            old = [wetdry.compress(np.ascontiguousarray(x[:, y0:y1, x0:x1]), TIERS["tp"][t], build.CODEC, dry_below=0.0)
                   for (y0, y1), (x0, x1) in pack.TILES]
            for a, b in zip(old, ref[t]["blobs"]):
                assert a[:8] == b[:8] and a[12:] == b[12:]
                assert struct.unpack("<f", a[8:12])[0] == 0 and struct.unpack("<f", b[8:12])[0] == np.float32(build.DRY_BELOW)


def test_old_neve_rs_refused_for_encoding(monkeypatch):
    """A neve_rs before 0.3.0 cannot set the rain dry threshold: not used to encode."""
    m = backend.neve_rs()
    if m is None:
        pytest.skip("neve_rs not installed")
    monkeypatch.setattr(m, "__version__", "0.2.0")
    p = backend.rust_encoder_problem()
    assert p and "0.3.0" in p


def test_encoder_switch(monkeypatch, numba_decoder):
    """NEVE_ENCODER=rust routes build.encode_day to Rust; default stays numba."""
    from conftest import synthetic
    calls = []
    real = rust_encode.encode_day
    monkeypatch.setattr(rust_encode, "encode_day", lambda *a, **k: calls.append(1) or real(*a, **k))
    x = synthetic("msl", 1, seed=3)
    monkeypatch.delenv("NEVE_ENCODER", raising=False)
    assert backend.encoder() == "numba"
    a = build.encode_day("msl", x, [2])
    assert calls == []
    monkeypatch.setenv("NEVE_ENCODER", "rust")
    b = build.encode_day("msl", x, [2])
    assert calls == [1]
    assert a[2]["blobs"] == b[2]["blobs"]
    monkeypatch.setenv("NEVE_ENCODER", "fortran")
    with pytest.raises(ValueError):
        backend.encoder()


def test_zstd_mismatch_refuses_rust(monkeypatch):
    """A zstd writing other level-19 bytes would change mask and exception bytes: the
    golden-payload comparison refuses Rust. A different version string alone does not
    (zstd 1.5.7 and 1.6.0 write the same bytes; Python 3.11-3.13 use 1.6.0)."""
    monkeypatch.setattr(pyzstd, "zstd_version", "1.4.0")         # a new cache key
    assert backend.rust_encoder_problem() is None
    real = pyzstd.compress
    monkeypatch.setattr(pyzstd, "zstd_version", "0.0-other")
    monkeypatch.setattr(pyzstd, "compress", lambda b, level: real(b, level - 1))
    p = backend.rust_encoder_problem()
    assert p is not None and "different level-19 bytes" in p
    with pytest.raises(ImportError):
        backend.set_encoder("rust")


def test_pyzstd_writes_the_golden_bytes():
    """The installed pyzstd (compression.zstd on 3.14, backports.zstd before) writes the
    level-19 bytes the published data were written with: a zstd that does not would
    change the Python encoder's masks and exception lists too."""
    assert backend.zstd_golden_digest(lambda p: pyzstd.compress(p, 19)) == backend.ZSTD_GOLDEN_SHA256


def test_zstd_golden_bytes_match_pyzstd():
    """neve_rs.zstd_compress19 gives the recorded golden digest, as pyzstd does."""
    assert backend.zstd_golden_digest(backend.neve_rs().zstd_compress19) == backend.ZSTD_GOLDEN_SHA256


def test_rust_encoder_required_in_ci():
    """CI sets NEVE_REQUIRE_RUST_ENCODER=1 for the parity jobs: the encoder must then be
    enabled, so parity tests cannot be skipped silently."""
    if os.environ.get("NEVE_REQUIRE_RUST_ENCODER", "").strip() in ("1", "true", "yes"):
        assert backend.rust_encoder_problem() is None, backend.rust_encoder_problem()
        assert backend.neve_rs().HAS_ENCODER


def _layouts(x):
    """The same logical array as C order, Fortran order, a transposed view and a
    strided view: every layout must encode to the C-order bytes."""
    f = np.asfortranarray(x)
    t = np.ascontiguousarray(np.transpose(x, (2, 1, 0))).transpose(2, 1, 0)
    s = np.repeat(x, 2, axis=2)[:, :, ::2]
    for a in (f, t, s):
        assert np.array_equal(a, x, equal_nan=True) and not a.flags.c_contiguous
    return {"fortran": f, "transposed": t, "strided": s}


def test_non_c_order_inputs_encode_in_logical_order(numba_decoder):
    """Review (blocker): as_slice accepted Fortran-ordered arrays and encoded their
    memory order, a transposed field under a valid digest. Every entry point now
    copies such input in logical order."""
    rs = backend.neve_rs()
    rng = np.random.default_rng(5)
    x = (280 + np.cumsum(rng.normal(0, 0.3, (3, 8, 11)), axis=2)).astype(np.float32)
    x[1, 2, 3] = np.nan
    ref, yref = rs.encode_safe(x, 0.1, "hier2", -np.inf, np.inf, True, True, "zstd")
    assert ref == safe.compress(x, 0.1)
    rain = np.abs(x - 280).astype(np.float32) * 1e-4
    rain[np.isnan(rain)] = 0
    wref, _ = rs.encode_wetdry(rain, 1e-4, "hier2", 0.0, "ctx")
    for name, a in _layouts(x).items():
        b, y = rs.encode_safe(a, 0.1, "hier2", -np.inf, np.inf, True, True, "zstd")
        assert b == ref, name
        assert np.array_equal(y.view(np.uint32), yref.view(np.uint32)), name
        assert rust_encode.compress(a, 0.1) == ref, name
    for name, a in _layouts(rain).items():
        assert rs.encode_wetdry(a, 1e-4, "hier2", 0.0, "ctx")[0] == wref, name
        assert rust_encode.wetdry_compress(a, 1e-4) == wref, name


def test_encode_day_non_c_order_and_iterators(numba_decoder):
    """encode_day: Fortran-ordered input gives the C-order bytes; tiers may be any
    iterable (it was consumed twice: a generator gave an empty result)."""
    from conftest import synthetic
    x = synthetic("t2m", 2, seed=11)
    ref = rust_encode.encode_day("t2m", x, [1, 3])
    got = rust_encode.encode_day("t2m", np.asfortranarray(x), (t for t in [1, 3]))
    assert sorted(got) == [1, 3]
    for t in (1, 3):
        assert got[t]["blobs"] == ref[t]["blobs"] and got[t]["encoded_sha256"] == ref[t]["encoded_sha256"]
    raw = backend.neve_rs().encode_day(np.asfortranarray(x), [(1, float(TIERS["t2m"][1]))], wetdry=False,
                                       lo=-np.inf, hi=np.inf, method="hier2", verify=True, threads=1)
    assert raw[1]["blobs"] == ref[1]["blobs"]


def test_encode_day_refuses_float64(numba_decoder):
    """Review: encode_day converted float64 input to float32, while the Python encoder
    encodes float64 as float64 (other bytes). It now refuses; build sends such input to
    the Python encoder."""
    from conftest import synthetic
    x = synthetic("msl", 1, seed=2).astype(np.float64)
    with pytest.raises(TypeError, match="float32"):
        rust_encode.encode_day("msl", x, [2])


def test_float32_limits_match_python(numba_decoder):
    """Review: NumPy float32 limits made the Python thresholds float32 arithmetic and
    the blob differed from Rust's. Both now treat limits as float64."""
    for eb in (0.1, 0.05):
        x = np.nextafter(np.float32(-eb), np.float32(0)).reshape(1, 1, 1)
        for t in (float, np.float32):
            assert rust_encode.compress(x, eb, lo=t(0), hi=t(1)) == safe.compress(x, eb, lo=t(0), hi=t(1)), (eb, t)


def test_dry_threshold_matches_python_and_keeps_the_bound(numba_decoder):
    """Review: Python compared x > dry_below in float32 (NEP 50), Rust in float32 too,
    but a value just above eb was then dry and decoded 0, beyond eb. Both compare the
    float32 value with the float64 threshold now, and check the result against x."""
    for eb in (5e-4, 1e-3):
        v = np.float32(eb)
        x = np.array([[[v, np.nextafter(v, np.float32(0)), np.nextafter(v, np.float32(1)), 0.0, 2e-4]]], np.float32)
        bp, yp = wetdry.compress(x, eb, dry_below=eb, return_decoded=True)
        br, yr = rust_encode.wetdry_compress(x, eb, dry_below=eb, return_decoded=True)
        assert br == bp and np.array_equal(yr, yp)
        assert (np.abs(yr.astype(np.float64) - x) <= eb).all()
        assert np.array_equal(wetdry.decompress(br), yr)


def test_nonfinite_values_do_not_hide_the_finite_error(numba_decoder):
    """Review: an infinity in a tile made the reported error NaN or dropped the finite
    error. The Rust day encoder reports the finite error and keeps infinities exact."""
    from conftest import synthetic
    x = synthetic("t2m", 1, seed=4)
    x[0, 10, 10] = np.inf
    x[0, 500, 700] = -np.inf
    eb = float(TIERS["t2m"][3])
    got = rust_encode.encode_day("t2m", x, [3])[3]
    assert np.isfinite(got["max_err_over_eb"]) and 0 < got["max_err_over_eb"] <= 1
    y = np.empty_like(x)
    for t, b in enumerate(got["blobs"]):
        (y0, y1), (x0, x1) = pack.TILES[t]
        y[:, y0:y1, x0:x1] = wetdry.decode_any(b)
    assert y[0, 10, 10] == np.inf and y[0, 500, 700] == -np.inf
    fin = np.isfinite(x)
    err = np.abs(y[fin].astype(np.float64) - x[fin]).max() / eb
    assert got["max_err_over_eb"] == pytest.approx(err, rel=0, abs=1e-12)


def test_unsupported_cases_fall_back_to_python(numba_decoder):
    """Value rules, bound maps, float64 input and the ctx codecs go to Python."""
    x = np.linspace(270, 290, 4 * 9 * 10).reshape(4, 9, 10)
    rules = [(275.0, 280.0, 0.01)]
    assert rust_encode.compress(x, 0.1, rules=rules) == safe.compress(x, 0.1, rules=rules)
    assert rust_encode.compress(x, 0.1) == safe.compress(x, 0.1)
    x32 = x.astype(np.float32)
    assert rust_encode.compress(x32, 0.1, "ctx3") == safe.compress(x32, 0.1, "ctx3")


def test_real_tiles_identical(numba_decoder):
    """Whole real tiles (a local ERA5 day, if present): every variable and tier."""
    import os
    day = os.environ.get("NEVE_DAY")
    if not day or not pathlib.Path(day, "t2m.npy").exists():
        pytest.skip("set NEVE_DAY to a directory of <var>.npy (24, 721, 1440) files")
    for v in build.ARCO:
        a = np.load(pathlib.Path(day, f"{v}.npy"), mmap_mode="r")
        lo, hi = build.limits(v)
        for t in (0, 133, 200):
            (y0, y1), (x0, x1) = pack.TILES[t]
            x = np.ascontiguousarray(a[:, y0:y1, x0:x1], np.float32)
            for ti, eb in enumerate(TIERS[v]):
                if v in build.WETDRY:
                    assert rust_encode.wetdry_compress(x, eb) == wetdry.compress(x, eb), (v, t, ti)
                else:
                    assert rust_encode.compress(x, eb, "hier2", lo, hi) == safe.compress(x, eb, "hier2", lo, hi), (v, t, ti)
