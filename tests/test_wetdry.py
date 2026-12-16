import pathlib, struct, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import wetdry


def rain(seed=0, shape=(24, 45, 90)):
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.3, 2e-4, shape).astype("f4")
    x[rng.random(shape) < 0.4] = 0                       # dry cells
    x[:, :10] = rng.uniform(0, 5e-5, (shape[0], 10, shape[2]))   # a drizzle band
    return x


@pytest.mark.parametrize("eb", [1e-3, 1e-4, 1e-5])
def test_bound_dry_and_mass(eb):
    x = rain()
    b, y_enc = wetdry.compress(x, eb, return_decoded=True)
    y = wetdry.decompress(b)
    assert np.array_equal(y, y_enc)
    assert y.dtype == np.float32
    assert (np.abs(y.astype(np.float64) - x) <= eb).all()
    assert (y[x == 0] == 0).all(), "dry stays exactly dry"
    assert (y >= 0).all()
    assert (y[x > 0] > 0).all(), "wet stays wet: rain occurrence is exact"


def test_mass_kept_better_than_plain():
    from neve import safe
    x = rain(1)
    eb = 1e-4
    plain = safe.decompress(safe.compress(x, eb, "hier2", 0.0))
    y = wetdry.decompress(wetdry.compress(x, eb))
    tot = x.astype(np.float64).sum()
    assert abs(y.sum() / tot - 1) < abs(plain.sum() / tot - 1)


def test_refusals():
    x = rain()
    with pytest.raises(ValueError):
        wetdry.compress(-x - 1, 1e-4)
    with pytest.raises(ValueError):
        wetdry.compress(np.where(x > 0, np.nan, x), 1e-4)
    with pytest.raises(ValueError):
        wetdry.compress(x, 1e-4, dry_below=1e-3)


def test_packing_offset_counts_as_dry():
    x = rain(2)
    x[x == 0] = np.float32(-1.8626451e-09)               # how some ERA5 days store dry
    y = wetdry.decompress(wetdry.compress(x, 1e-4))
    assert (y[x <= 0] == 0).all() and (y[x > 0] > 0).all()
    assert (np.abs(y.astype(np.float64) - x) <= 1e-4).all()


def test_all_dry_and_all_wet():
    z = np.zeros((24, 8, 8), "f4")
    assert (wetdry.decompress(wetdry.compress(z, 1e-4)) == 0).all()
    w = np.full((24, 8, 8), 3e-5, "f4")                  # all drizzle below the bound
    y = wetdry.decompress(wetdry.compress(w, 1e-4))
    assert (y > 0).all() and np.allclose(y.sum(), w.sum(), rtol=1e-5)


# ---------------------------------------------------------------- review 2026-12-12

@pytest.mark.parametrize("eb", [5e-4, 1e-3])
def test_threshold_compares_in_float64(eb):
    """dry_below = eb: float32(eb) is just above eb (5e-4 -> 5.0000002e-4). Compared in
    float32 it counted as dry and decoded 0, more than eb away. Every threshold type
    now gives the same blob, and every value keeps the bound."""
    v = np.float32(eb)
    x = np.array([[[v, np.nextafter(v, np.float32(0)), np.nextafter(v, np.float32(1)), 0.0]]], np.float32)
    blobs = set()
    with pytest.raises(ValueError, match="dry_below"):
        wetdry.compress(x, eb, dry_below=np.float32(eb))   # float32(eb) > eb
    for t in (float, np.float64):
        db = t(eb)
        b, y = wetdry.compress(x, eb, dry_below=db, return_decoded=True)
        assert (np.abs(y.astype(np.float64) - x) <= eb).all(), t
        assert np.array_equal(wetdry.decompress(b), y)
        blobs.add(b)
    assert len(blobs) == 1


def test_negative_or_nonfinite_correction_is_refused():
    """The EWD1 correction c is outside the inner blob's checks: a flipped sign bit gave
    negative rain. The encoder writes c >= 0, finite; decoders refuse anything else."""
    b = wetdry.compress(np.array([[[5e-5]]], np.float32), 1e-4)
    assert wetdry.decompress(b)[0, 0, 0] > 0
    for c in (-5e-5, -0.0, np.nan, np.inf):
        q = b[:4] + struct.pack("<f", c) + b[8:]
        with pytest.raises(ValueError, match="correction"):
            wetdry.decompress(q)


# wetdry.compress(rain(seed=3), 1e-4) before the float64 threshold change
WETDRY_SHA = "cb60c74c2dbdf3947583d63980a832f0cfa5ef23d89d3b141f4801cc3cd2eb2d"


def test_production_threshold_bytes_unchanged():
    """dry_below = 0: float32 and float64 comparisons agree; the blob is the one the
    previous encoder wrote (recorded hash)."""
    import hashlib
    b = wetdry.compress(rain(seed=3), 1e-4)
    assert hashlib.sha256(b).hexdigest() == WETDRY_SHA


# ---------------------------------------------------------------- EWD2 (exact_zero), review 2026-12-15

def coastal_rain(seed=3, shape=(24, 45, 90)):
    x = rain(seed, shape)
    x[:, 30:, :20] = np.nan                               # sea: the same cells every hour
    x[5, 20, 40:44] = np.nan                               # and a few missing values
    return x


def _check_ewd2(x, y, eb, dry_below=0.0):
    x = np.asarray(x, np.float64)
    assert y.dtype == np.float32
    assert np.array_equal(np.isnan(y), np.isnan(x))
    v = ~np.isnan(x)
    assert (np.abs(y[v].astype(np.float64) - x[v]) <= eb).all(), "bound against the source as given"
    assert (y[v] >= 0).all()
    assert (y[v & (x <= dry_below)] == 0).all(), "dry stays exactly dry"


@pytest.mark.parametrize("scale,eb", [(3000.0, 3e-4), (100.0, 1e-5), (1000.0, 1e-4)])
def test_ewd2_float64_source_keeps_bound(scale, eb):
    """compress_v2 and compress_progressive_v2 converted float64 input to float32 and
    checked the result against the converted copy, so the error against the values
    passed in reached 1.2 eb where eb is within a few float32 spacings of the data
    (3000 +- 3e-4: 233 of 8192 values). float64 now stays float64 to the end."""
    rng = np.random.default_rng(3)
    x = scale + rng.uniform(0, 1, (8, 32, 32))
    x[rng.random(x.shape) < 0.3] = 0.0
    x[:, :4, :4] = np.nan
    x[0, 5, :3] = [eb * 0.999999999, 1e-300, -eb * 0.5]    # wet below the bound, tiny, packing offset
    assert x.dtype == np.float64
    b, y = wetdry.compress_v2(x, eb, return_decoded=True)
    assert np.array_equal(wetdry.decompress_v2(b), y, equal_nan=True)
    _check_ewd2(x, y, eb)
    for stride in (2, 4):
        bb, db, yc, yf = wetdry.compress_progressive_v2(x, eb, coarse_stride=stride, return_decoded=True)
        assert np.array_equal(wetdry.decode_progressive_base(bb), yc, equal_nan=True)
        assert np.array_equal(wetdry.decode_progressive_full(bb, db), yf, equal_nan=True)
        _check_ewd2(x, yf, eb)
        _check_ewd2(x[::stride, ::stride, ::stride], yc, eb)


def test_ewd2_float64_equal_to_float32_values_gives_float32_result():
    """A float64 array whose values are all float32 values decodes within the bound of
    both; float16 and float32 input still go through float32 (same blob)."""
    x32 = coastal_rain()
    b32, y32 = wetdry.compress_v2(x32, 1e-4, dry_below=1e-8, return_decoded=True)
    b64, y64 = wetdry.compress_v2(x32.astype(np.float64), 1e-4, dry_below=1e-8, return_decoded=True)
    _check_ewd2(x32, y32, 1e-4, 1e-8)
    _check_ewd2(x32, y64, 1e-4, 1e-8)
    x16 = np.abs(x32 * 1e4).astype(np.float16)
    assert wetdry.compress_v2(x16, 0.01) == wetdry.compress_v2(x16.astype(np.float32), 0.01)


# sha256 of the blobs the encoder at commit 4db814b (before float64 sources were kept)
# wrote for coastal_rain(): compress_v2, then compress_progressive_v2 base and detail
EWD2_SHA = "e2621d339bf3390b917d5fca699e4c411039d1e0cc52b490244d5a99fe4406d8"
EWD2_BASE_SHA = "d547fa163c990f9fc59f905b5c43a37e23b426395f1b26897bc9aff48e62c524"
EWD2_DETAIL_SHA = "9c267dbb741da114827260793bb98af3a31a9f0ebd64f1c426e8a9e8fdf3ed0c"


def test_ewd2_float32_bytes_unchanged():
    """Published exact_zero packs are float32: their bytes must not move."""
    import hashlib
    x = coastal_rain()
    b, y = wetdry.compress_v2(x, 1e-4, dry_below=1e-8, return_decoded=True)
    _check_ewd2(x, y, 1e-4, 1e-8)
    assert hashlib.sha256(b).hexdigest() == EWD2_SHA
    bb, db = wetdry.compress_progressive_v2(x, 1e-4, coarse_stride=4, dry_below=1e-8)
    assert hashlib.sha256(bb).hexdigest() == EWD2_BASE_SHA
    assert hashlib.sha256(db).hexdigest() == EWD2_DETAIL_SHA


# ---------------------------------------------------------------- EWD2: the total-preserving retry

def surplus_field(seed=7, shape=(24, 96, 144), eb=1e-5):
    """A mostly dry field with a sea mask whose total the per-chunk value c cannot keep:
    a broad area of slow seepage just above the bound (1 to 2 eb, steady from hour to
    hour, differing from cell to cell), ordinary showers elsewhere and a few heavy
    cells. float32, NaN = sea. With chunks of (24, 48, 48): one chunk is all sea, three
    hold seepage, two hold showers.

    Why its total drifts: a wet value that decodes non-zero leans upward (hier2 snaps a
    prediction below the bound to 0 and the residual then rounds up, so 1.2 eb tends to
    decode as 2 eb), and c, which is only for wet values that decoded to 0, can add but
    never remove."""
    rng = np.random.default_rng(seed)
    t, ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x = np.zeros(shape, np.float32)
    showers = rng.gamma(0.3, 2e-4, shape).astype(np.float32)
    showers[rng.random(shape) < 0.85] = 0
    x[:, :, 100:] = showers[:, :, 100:]
    seep = (yy > 20) & (yy < 80) & (xx > 30) & (xx < 96)
    pattern = 1.15 + 0.9 * (0.5 + 0.5 * np.sin(yy / 7.0) * np.cos(xx / 11.0)) ** 2
    scatter = rng.lognormal(0.0, 0.12, (ny, nx))
    for h in range(t):
        f = pattern * scatter * np.exp(-h / 60.0) * rng.lognormal(0.0, 0.02, (ny, nx))
        x[h][seep] = (np.maximum(f, 1.02) * eb)[seep]
    heavy = rng.integers(0, [t, ny, nx], (12, 3))
    x[heavy[:, 0], heavy[:, 1], heavy[:, 2]] = rng.uniform(2e-4, 8e-4, 12)
    x[:, :, :24] = np.nan                                 # sea, the same cells every hour
    x[:, :48, :48] = np.nan                               # one (24, 48, 48) chunk is all sea
    x[:, 85:, 60:90] = np.nan
    return x


def seepage_chunk():
    """The (24, 48, 48) chunk of surplus_field() that holds only seepage and sea."""
    return np.ascontiguousarray(surplus_field()[:, 48:, 48:96])


def total_error(x, y):
    """(decoded total - source total) / source total over the points that are not missing."""
    v = ~np.isnan(x)
    tot = x[v].astype(np.float64).sum()
    return float(y[v].astype(np.float64).sum() - tot) / float(tot)


SURPLUS_EB = 1e-5
# sha256 of what the encoder before the retry existed (commit 0e2842f) wrote for
# seepage_chunk() at eb = 1e-5: compress_v2, then compress_progressive_v2 base and detail
SEEP_SHA = "1aebf834197555132d7b98b70e6573463ec612d88f95acdc18210ead4742dd9a"
SEEP_BASE_SHA = "86c3ce26b8dc127056135b9a3d5c1e450aff4d04df65d77334a70715c407dff4"
SEEP_DETAIL_SHA = "4ad024c7927248d2c2ccbdfe734f9b3751ab3d00e2d52ed08a3167f9c73d1cc1"


def _sha(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


def test_ewd2_retry_restores_the_total_of_a_surplus_chunk():
    """Every value was within the bound before, and the chunk's total 17 % high: nothing
    decodes to 0 here, so c has nowhere to act, and it could not take anything away if
    it had. Encoding the chunk again with a tighter bound brings the total back."""
    x, eb = seepage_chunk(), SURPLUS_EB
    b0, y0 = wetdry.compress_v2(x, eb, mass_retries=0, return_decoded=True)
    b1, y1 = wetdry.compress_v2(x, eb, mass_retries=1, return_decoded=True)
    b2, y2 = wetdry.compress_v2(x, eb, return_decoded=True)
    assert wetdry.MASS_RETRIES == 2
    for b, y in ((b0, y0), (b1, y1), (b2, y2)):
        assert np.array_equal(wetdry.decompress_v2(b), y, equal_nan=True)
        _check_ewd2(x, y, eb)
    e0, e1, e2 = total_error(x, y0), total_error(x, y1), total_error(x, y2)
    assert e0 > 0.15, e0
    assert abs(e1) < 0.05 and abs(e2) < 0.01 and abs(e2) < abs(e1), (e1, e2)
    # the blob says which bound it was coded with; nothing else in it is new
    assert wetdry.stored_bound(b0) == pytest.approx(eb, rel=1e-3)
    assert wetdry.stored_bound(b1) == pytest.approx(eb / 2, rel=1e-3)
    assert wetdry.stored_bound(b2) == pytest.approx(eb / 4, rel=1e-3)
    _check_ewd2(x, y2, eb / 4)                                  # and the values keep that bound
    assert wetdry.peek_any(b2)["wetdry"] == wetdry.peek_any(b0)["wetdry"] | {"c": wetdry.peek_any(b2)["wetdry"]["c"]}
    assert len(b0) < len(b1) < len(b2)
    # the retry stops at the first attempt that is good enough
    loose = wetdry.compress_v2(x, eb, mass_rtol=0.05, mass_retries=8)
    assert loose == b1


@pytest.mark.parametrize("stride", [4, 2])
def test_ewd2_retry_progressive_preview_and_full(stride):
    """Base and detail are coded with the same tighter bound; the guarantees hold for the
    preview lattice and for the full chunk, and both totals come back."""
    x, eb = seepage_chunk(), SURPLUS_EB
    xc = x[::stride, ::stride, ::stride]
    bb0, db0, yc0, yf0 = wetdry.compress_progressive_v2(x, eb, coarse_stride=stride, mass_retries=0, return_decoded=True)
    bb, db, yc, yf = wetdry.compress_progressive_v2(x, eb, coarse_stride=stride, return_decoded=True)
    assert np.array_equal(wetdry.decode_progressive_base(bb), yc, equal_nan=True)
    assert np.array_equal(wetdry.decode_progressive_full(bb, db), yf, equal_nan=True)
    for yc_, yf_ in ((yc0, yf0), (yc, yf)):
        _check_ewd2(x, yf_, eb)
        _check_ewd2(xc, yc_, eb)
    assert wetdry.stored_bound(bb0) == pytest.approx(eb, rel=1e-3)
    assert wetdry.stored_bound(bb) == pytest.approx(eb / 4, rel=1e-3)
    _check_ewd2(x, yf, eb / 4)
    _check_ewd2(xc, yc, eb / 4)
    with pytest.raises(ValueError, match="NVD1"):
        wetdry.stored_bound(db)
    assert total_error(x, yf0) > 0.15 and total_error(xc, yc0) > 0.15
    assert abs(total_error(x, yf)) < 0.01
    assert abs(total_error(xc, yc)) < 0.02                       # a by-product: it is not judged
    # the full-resolution values are those of the standard blob coded with the same bound
    assert np.array_equal(yf, wetdry.compress_v2(x, eb, return_decoded=True)[1], equal_nan=True)


def test_ewd2_retry_disabled_writes_the_bytes_of_before():
    x, eb = seepage_chunk(), SURPLUS_EB
    assert _sha(wetdry.compress_v2(x, eb, mass_retries=0)) == SEEP_SHA
    bb, db = wetdry.compress_progressive_v2(x, eb, coarse_stride=4, mass_retries=0)
    assert (_sha(bb), _sha(db)) == (SEEP_BASE_SHA, SEEP_DETAIL_SHA)
    # without mass_correct there is no total to keep: the retry never runs
    plain = wetdry.compress_v2(x, eb, mass_correct=False)
    assert plain == wetdry.compress_v2(x, eb, mass_correct=False, mass_retries=0)
    assert wetdry.stored_bound(plain) == pytest.approx(eb, rel=1e-3)
    assert wetdry.compress_progressive_v2(x, eb, mass_correct=False) == \
        wetdry.compress_progressive_v2(x, eb, mass_correct=False, mass_retries=0)


def test_ewd2_retry_leaves_ordinary_and_near_empty_chunks_alone():
    """c already restores the total where some wet values decode to 0 and the rest lie
    well above the bound (ordinary rain): the default changes nothing there. A chunk
    with a handful of wet points is judged against eb * sqrt(n_wet), not against a
    fraction of its tiny total, and is not encoded again either."""
    x = coastal_rain()
    assert wetdry.compress_v2(x, 1e-4, dry_below=1e-8) == wetdry.compress_v2(x, 1e-4, dry_below=1e-8, mass_retries=0)
    assert wetdry.compress_progressive_v2(x, 1e-4, dry_below=1e-8) == \
        wetdry.compress_progressive_v2(x, 1e-4, dry_below=1e-8, mass_retries=0)
    eb = SURPLUS_EB
    few = np.zeros((24, 48, 48), np.float32)
    few[:, :8] = np.nan
    few[3, 20, 5:9] = np.float32(eb) * np.array([1.1, 1.2, 1.15, 1.3], np.float32)
    few[9, 30, 30] = np.float32(4.4 * eb)
    few[15, 40, 12] = np.float32(1.05 * eb)                # six wet points: total 9 % high, by 1 eb
    b, y = wetdry.compress_v2(few, eb, return_decoded=True)
    _check_ewd2(few, y, eb)
    assert total_error(few, y) > 0.05
    assert b == wetdry.compress_v2(few, eb, mass_retries=0)
    # asked to hold the relative error alone, the same chunk is encoded again
    strict, ys = wetdry.compress_v2(few, eb, mass_noise=0.0, return_decoded=True)
    assert wetdry.stored_bound(strict) < 0.6 * eb and abs(total_error(few, ys)) < abs(total_error(few, y))
    _check_ewd2(few, ys, eb)
    # all dry, all missing: nothing to judge
    for empty in (np.zeros((4, 8, 8), np.float32), np.full((4, 8, 8), np.nan, np.float32)):
        assert wetdry.compress_v2(empty, eb) == wetdry.compress_v2(empty, eb, mass_retries=0)


def test_ewd2_retry_limits_and_refusals():
    x, eb = seepage_chunk(), SURPLUS_EB
    # a halved bound is never below dry_below (a dry value decodes to 0, within the bound
    # the blob states): with dry_below above eb / 2 the chunk stays as it was
    db = 0.6 * eb
    b, y = wetdry.compress_v2(x, eb, dry_below=db, return_decoded=True)
    assert b == wetdry.compress_v2(x, eb, dry_below=db, mass_retries=0)
    _check_ewd2(x, y, eb, db)
    b, y = wetdry.compress_v2(x, eb, dry_below=0.3 * eb, mass_retries=4, return_decoded=True)
    assert wetdry.stored_bound(b) == pytest.approx(eb / 2, rel=1e-3)
    _check_ewd2(x, y, eb / 2, 0.3 * eb)
    for bad in (dict(mass_retries=-1), dict(mass_retries=17), dict(mass_rtol=-1e-4), dict(mass_rtol=np.nan),
                dict(mass_noise=-1.0), dict(mass_noise=np.inf)):
        with pytest.raises(ValueError, match="mass_"):
            wetdry.compress_v2(x, eb, **bad)
        with pytest.raises(ValueError, match="mass_"):
            wetdry.compress_progressive_v2(x, eb, **bad)


def test_ewd2_retry_float64_source():
    """The bound of a chunk that was encoded again holds against float64 values as given."""
    x32, eb = seepage_chunk(), SURPLUS_EB
    x = x32.astype(np.float64) * (1.0 + 1e-9)
    b, y = wetdry.compress_v2(x, eb, return_decoded=True)
    assert wetdry.stored_bound(b) < 0.6 * eb
    _check_ewd2(x, y, wetdry.stored_bound(b) * (1 + 1e-3))
    assert total_error(x, wetdry.compress_v2(x, eb, mass_retries=0, return_decoded=True)[1]) > 0.15
    assert abs(total_error(x, y)) < 0.01
