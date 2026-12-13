# Pointwise relative error in the array API

An absolute tolerance based on a field's range can exceed the value
of most samples. On a Nyx baryon density slab this allowed over half
the reconstructed densities to reach zero or become negative.
With `neve.compress_array(x, rtol=0.001)`, each nonzero sample instead
gets an error allowance of one part per thousand of its own magnitude.
The final float32 value must satisfy this limit. Zero stays zero and
missing values stay NaN.

## Nyx density and temperature

All six reconstructions preserved positivity and met their limits.
The [earlier log experiment](transfer.md) applied the same transformation
to every method outside the codec. Here the hier2 byte counts include
the [NVR1 wrapper](../FORMAT.md#18-experimental-relative-array-envelope-nvr1)
with the tolerance, transform, checksum and final plane digests.
This adds 155 bytes per 16-plane volume. The control column retains
the earlier smallest passing non-hier2 byte count with no additional
charge for transform metadata.

| Field | Limit | hier2 bytes | Best passing control | Control bytes |
|---|---:|---:|---|---:|
| Density | 1% | 1,009,169 | HPEZ | 1,112,828 |
| Density | 0.1% | 2,620,441 | HPEZ | 2,776,433 |
| Density | 0.01% | 4,467,729 | HPEZ | 4,588,580 |
| Temperature | 1% | 758,205 | HPEZ | 873,112 |
| Temperature | 0.1% | 2,249,547 | HPEZ | 2,421,863 |
| Temperature | 0.01% | 4,110,431 | SZ3 Lorenzo/regression | 4,303,056 |
| Total | | 15,215,522 | | 16,075,872 |

The aggregate saving is **5.35%**. These are two fields from one slab
at three limits. We chose this error measure after observing the
absolute-error results. The comparison covers common log preprocessing.
It does not establish performance against specialised relative codecs.

## Signed and masked inputs

At 0.1%, all six Athena velocity components across two snapshots and
both ROMS salinity volumes passed. The velocity reconstructions kept
all 6,323,528 negative values negative, with maximum relative error
0.09991% rounded up. Both salinity masks were unchanged, including
1,081,560 missing samples in total. These are correctness checks.
No competing codec was timed or ranked for the signed transform.

The Python implementation uses Rust or Numba for the inner log grid
and NumPy for the transforms. It performs an additional decode when
encoding to verify the final values. Very tight bounds, subnormals
and extreme inputs can be rejected. Platform differences in the
inverse transform that change the final float32 bytes will cause a
digest failure. A [cross-platform verification](array_portability.md)
matched all 14 streams on arm64 macOS and x86-64 Linux with NumPy
2.5.5. Other library versions may differ.

## Reproduction

Use the [independent study environment](independent_reproduction.md)
with the updated Python array API and the [transfer inputs](transfer.md).

```sh
python exp/relative_bench.py "$HOME/.cache/neve/grids" relative.csv
```

The [runner](../exp/relative_bench.py) checks every sample and three
indexed reads per case. [Results](relative.csv) include stream hashes.
The [original controls](nyx_relative.csv) and [regression tests](../tests/test_relative.py)
allow the byte counts and error maxima to be checked separately.
