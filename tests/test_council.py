"""Regressions for the failures the final model-council review reproduced (Codex,
2026-12-11). Each test is the reviewer's own case or a direct generalisation."""
import pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import safe

METHODS = ("ctx", "ctx-2d", "ctx3", "hier", "hier2", "varbound")


def check(x, eb, method="hier2", **kw):
    """Round trip and the independent oracle: every finite source value within its
    local bound (tightest of default, map cell and every rule holding the value),
    NaN where NaN, infinities exact."""
    x = np.asarray(x)
    kw.setdefault("allow_const", x.size > 8)     # tiny arrays: exercise the codec itself
    y = safe.decompress(safe.compress(x, eb, method, **kw))
    xf = x.astype(np.float64)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert np.array_equal(np.isnan(y), np.isnan(xf))
    inf = np.isinf(xf)
    assert np.array_equal(y[inf], xf[inf])
    fin = np.isfinite(xf)
    kw.pop("allow_const")
    b = safe.local_bounds(xf, eb, kw.get("rules", ()),
                          None if kw.get("ebmap") is None else np.minimum(kw["ebmap"], eb))
    err = np.abs(y.astype(np.float64) - xf)
    assert (err[fin] <= b[fin]).all(), f"worst {(err[fin] / b[fin]).max():.9f} x local bound"
    return y


def scalar(v, dt=np.float32):
    return np.array([[[v]]], dt)


def test_power_of_two_crossing_all_methods():
    x = np.nextafter(np.float32(1), np.float32(0))
    for n in range(1, 60):
        eff = np.nextafter(float(x) / (2 * n + 1), 0.0)
        eb = eff + float(np.spacing(x)) * 0.5005
        if float(np.float32(2 * (n + 1) * eff)) - float(x) > eb:
            break
    for m in METHODS:
        check(scalar(x), eb, m)


@pytest.mark.parametrize("eb", [0.1, 0.05, 0.01, 1e-3, 1e-4, 1e-5])
def test_tier_bounds_below_powers_of_two(eb):
    for e in range(-15, 20):
        p = 2.0 ** e
        xp = np.nextafter(np.float32(p), np.float32(0))
        if float(np.spacing(xp)) >= eb or eb >= p * 0.5:
            continue
        xs = np.float32(p) - np.float32(eb) * np.arange(1, 6, dtype=np.float32) * np.float32(0.37)
        for v in [v for v in xs if v < np.float32(p)] + [xp]:
            check(scalar(v), eb)


def test_kelvin_tile_just_below_256():
    x = np.random.default_rng(123).uniform(255.8, 255.99999, (24, 45, 90)).astype("f4")
    for eb in (0.1, 0.05, 0.01):
        check(x, eb)


def test_rule_edges_and_maps_at_power_of_two():
    x = np.array([[[np.nextafter(np.float32(1), np.float32(0))]]])
    b = 0.043478288110183623
    e = x.item()
    for kw in (dict(rules=[(e, e, b)]), dict(rules=[(0.0, e, b)]), dict(ebmap=np.array([[b]])),
               dict(rules=[(0.0, 1.0, b)], ebmap=np.array([[0.05]]))):
        check(x, 0.1, **kw)


def test_cloud_stays_in_unit_interval_every_method():
    for m in METHODS:
        y = check(scalar(1.0), 0.09, m, lo=0.0, hi=1.0)
        assert y.item() <= 1.0
    r = np.random.default_rng(0).uniform(0, 1, (6, 20, 30)).astype("f4")
    r[r > 0.9] = 1.0
    r[r < 0.1] = 0.0
    for m in METHODS:
        y = check(r, 0.09, m, lo=0.0, hi=1.0)
        assert y.min() >= 0.0 and y.max() <= 1.0


def test_one_outlier_does_not_unclamp_its_neighbours():
    x = np.array([[[-0.25, 0.0, 0.0, 0.0]]], "f4")
    for m in ("hier", "hier2", "ctx3", "varbound"):
        y = check(x, 0.1, m, lo=0.0)
        assert y[0, 0, 0] == np.float32(-0.25)          # the outlier is kept exactly
        assert (y[0, 0, 1:] >= 0).all()                   # dry stays non-negative


def test_many_large_excursions_stay_exact_and_limit_holds():
    x = np.zeros((4, 30, 30), "f4")
    x[:, ::2, ::2] = -0.5                                 # a quarter of points far below 0
    y = check(x, 0.1, lo=0.0)
    assert (y[x == -0.5] == np.float32(-0.5)).all()       # kept exactly
    assert (y[x == 0] >= 0).all()                         # every dry point stays >= 0


def test_const_tiles_keep_limits():
    rng = np.random.default_rng(4)
    drizzle = rng.uniform(0, 1e-4, (24, 45, 90)).astype("f4"); drizzle[:, :20] = 0
    for eb in (1e-4, 1e-3):                               # tile spans < 2 bounds, touches 0
        y = check(drizzle, eb, lo=0.0)
        assert (y[drizzle == 0] == 0).all(), "dry cells must decode exactly dry"
    night = np.zeros((24, 45, 90), "f4")                  # sunlight at night
    assert (check(night, 36000.0, lo=0.0) == 0).all()
    overcast = np.ones((24, 45, 90), "f4"); overcast[0, 0, :5] = 0.97
    y = check(overcast, 0.05, lo=0.0, hi=1.0)
    assert y.max() <= 1.0 and (y[overcast == 1] == 1).all()


def test_far_limit_does_not_swallow_values():
    for m in ("hier", "hier2", "ctx3", "varbound"):
        check(scalar(1.0), 0.1, m, lo=-1e17)
        check(scalar(-1.0), 0.1, m, hi=1e17)


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        safe.compress(scalar(1.0), 0.1, "varbound", ebmap=np.array([[np.nan]]))
    with pytest.raises(ValueError):
        safe.compress(scalar(1.0), 0.1, "varbound", ebmap=np.array([[0.0]]))
    with pytest.raises(ValueError):
        safe.compress(np.zeros((1, 2, 3)), 0.1, ebmap=np.ones((3, 2)))
    with pytest.raises(ValueError):
        safe.compress(scalar(1.0), np.inf)
    with pytest.raises(ValueError):
        safe.compress(scalar(1.0), 0.1, rules=[(1.0, 0.0, 0.01)])
    with pytest.raises(ValueError):
        safe.compress(scalar(1.0), 0.1, rules=[(0.0, 1.0, np.inf)])
    for m in METHODS:
        with pytest.raises(ValueError):
            safe.compress(np.zeros((0, 2, 3), np.float32), 0.1, m)


def test_float64_exception_must_fit_float32():
    with pytest.raises(ValueError, match="float32"):
        safe.compress(np.array([[[1e20]]]), 0.1)
    check(np.array([[[1e20]]], np.float32), 0.1)          # float32 source: exact


def test_return_decoded_matches_decompress():
    x = np.random.default_rng(5).normal(280, 5, (3, 20, 40)).astype("f4")
    blob, y = safe.compress(x, 0.1, return_decoded=True)
    assert np.array_equal(y, safe.decompress(blob), equal_nan=True)
    assert safe.peek(blob)["s"] == [3, 20, 40]


def test_constant_and_empty_tiles_are_tiny():
    dry = np.zeros((24, 45, 90), "f4"); dry[3, 4, 5] = -2e-9         # ERA5 packing artefact
    b = safe.compress(dry, 1e-4, lo=0.0)
    assert safe.peek(b)["m"] == "const" and len(b) < 100
    y = check(dry, 1e-4, lo=0.0)
    assert (y >= 0).all()
    land = np.full((24, 45, 90), np.nan, "f4")                       # sst over land
    b = safe.compress(land, 0.1)
    assert safe.peek(b)["m"] == "const" and len(b) < 100
    assert np.isnan(safe.decompress(b)).all()
    flat = np.full((24, 45, 90), 271.46, "f4"); flat[0, 0, 0] = 271.5  # sea ice, within 2 bounds
    check(flat, 0.05)


def test_decoder_mismatch_is_detected(monkeypatch):
    from neve import hier2
    x = np.random.default_rng(9).normal(280, 3, (4, 20, 40)).astype("f4")
    b = safe.compress(x, 0.1)
    real = hier2.decode
    monkeypatch.setattr(hier2, "decode", lambda *a, **k: real(*a, **k) + 1e-6)   # a one-ulp-ish drift
    with pytest.raises(ValueError, match="decoder mismatch"):
        safe.decompress(b)
    safe.decompress(b, check=False)                                    # opt-out still decodes


def test_blob_overhead():
    x = np.random.default_rng(1).normal(280, 3, (24, 45, 90)).astype("f4")
    b = safe.compress(x, 0.1)
    h, dig, secs = safe._unpack(b)
    assert len(b) - len(secs[0]) < 80                                  # header + framing
