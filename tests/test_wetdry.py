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
