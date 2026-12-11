import pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import ctxmask, safe, wetdry


def blobs(seed):
    """Rain-like maps: smooth blobs that drift from frame to frame."""
    rng = np.random.default_rng(seed)
    T, H, W = 24, 46, 90
    f = rng.normal(size=(H + 8, W + 8))
    k = np.ones((5, 5)) / 25
    from numpy.lib.stride_tricks import sliding_window_view as sw
    f = (sw(f, (5, 5)) * k).sum(axis=(2, 3))[:H, :W]
    return np.stack([np.roll(f, t // 3, axis=1) > 0.15 for t in range(T)])


@pytest.mark.parametrize("shape,p", [((1, 1, 1), 0.5), ((1, 7, 1), 0.3), ((3, 1, 9), 0.7),
                                     ((24, 46, 90), 0.01), ((24, 46, 90), 0.5), ((24, 46, 90), 0.99),
                                     ((2, 300, 2), 0.2)])
def test_round_trip_random(shape, p):
    m = np.random.default_rng(1).random(shape) < p
    assert np.array_equal(ctxmask.decode(ctxmask.encode(m), shape), m)


def test_round_trip_constant_and_structured():
    for m in (np.zeros((4, 10, 12), bool), np.ones((4, 10, 12), bool), blobs(0), blobs(1)):
        assert np.array_equal(ctxmask.decode(ctxmask.encode(m), m.shape), m)


def test_structured_maps_are_much_smaller_than_zstd():
    m = blobs(2)
    assert len(ctxmask.encode(m)) < 0.8 * len(safe._mask_enc(m))


def test_shape_mismatch_refused():
    b = ctxmask.encode(np.zeros((2, 3, 4), bool))
    with pytest.raises(ValueError):
        ctxmask.decode(b, (2, 3, 5))


def test_mask_tags_old_and_new_both_decode():
    m = blobs(3)
    old = safe._mask_enc(m)                      # zstd frame, as in files built so far
    new = safe._mask_enc(m, "ctx")
    assert old[:1] == b"\x28" and new[:1] == b"\x02" and len(new) < len(old)
    for b in (old, new):
        assert np.array_equal(safe._mask_dec(b, m.shape), m)
    # ctx falls back to zstd when that is smaller (noise has no structure to exploit)
    noise = np.random.default_rng(4).random((2, 8, 8)) < 0.5
    assert safe._mask_dec(safe._mask_enc(noise, "ctx"), noise.shape).tolist() == noise.tolist()


def test_rain_with_ctx_mask_is_smaller_and_identical():
    rng = np.random.default_rng(5)
    wet = blobs(6)
    x = np.where(wet, rng.gamma(0.6, 1e-3, wet.shape), 0).astype(np.float32)
    eb = 1e-4
    a, ya = wetdry.compress(x, eb, mask_coder="zstd", return_decoded=True)
    b, yb = wetdry.compress(x, eb, return_decoded=True)
    assert len(b) < len(a)
    assert np.array_equal(ya, yb)                               # same values either way
    assert np.array_equal(wetdry.decompress(a), ya) and np.array_equal(wetdry.decompress(b), yb)
    assert np.array_equal(wetdry.decompress(b) > 0, x > 0)      # wet/dry exact
