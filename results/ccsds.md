# Imaging spectroscopy against a dedicated codec

A fixed hybrid configuration of [this CCSDS 123 implementation](https://github.com/joshuadarecullen/CCSDS-HSI-Compression/tree/813e52364a3f094a44bbf543c9365ba5dcdb4de2)
used **13.6% fewer bytes than hier2 auto** on the [same three crops](spectra.md#sources-and-reproduction).
It won all nine comparisons. The earlier 8.5% saving for hier2 applies
only to the general-purpose and integer controls in that experiment.

## Fixed absolute limits

Each sum counts the complete streams for Indian Pines, Salinas A and
Pavia University once. The two fixed columns use native 16-bit inputs
and three prediction bands. Only entropy coding changes between them.
Sample-adaptive is the implementation default. The last column selects
the smallest CCSDS stream separately for each scene and tolerance.

| Limit | hier2 auto | Sample-adaptive | Hybrid | Best of 12 |
|---:|---:|---:|---:|---:|
| 1 | 4,329,311 | 3,754,254 | 3,724,234 | 3,692,482 |
| 16 | 1,482,777 | 1,551,178 | 1,344,007 | 1,300,904 |
| 128 | 428,618 | 904,017 | 322,624 | 312,931 |
| Total | 6,240,706 | 6,209,449 | 5,390,865 | 5,306,317 |

Coding choice matters especially at 128. At identical prediction settings
all three entropy coders reconstructed identical integers. The sweep used
sample-adaptive, hybrid and block-adaptive coding, three or eight prediction
bands and either 16 bits or the smallest width containing each input
(14, 15 and 13 bits respectively). We preserved the source signedness.
Selection among 12 configurations costs extra encodes.

The source samples are integers represented exactly in float32. Hier2
reconstructs floating-point values and CCSDS reconstructs integers.
At a limit of one, hier2 had RMSE around 0.577 versus 0.816–0.817 for
fixed hybrid. Equal worst-case budgets allow different average distortion.

## One degree and at most 128 units per band

For each row we kept the smallest passing stream per method after
decoding. The [hier2 map](spectral_angles.md) has 16 levels. Both
CCSDS columns use fixed hybrid coding with three prediction bands.

| Scene | hier2 uniform | hier2 map | CCSDS uniform | CCSDS relative with cap |
|---|---:|---:|---:|---:|
| Indian Pines | 407,983 | 353,108 | 387,939 | **291,472** |
| Salinas A | 140,013 | 114,338 | **77,835** | 178,126 |
| Pavia University | 801,758 | **324,545** | 739,668 | 355,544 |
| Total | 1,349,754 | 791,991 | 1,205,442 | 825,142 |

Using the map on every scene saved 4.0% against always using the
relative mode. Selecting between the two CCSDS modes per scene used
724,851 bytes, 8.5% less than the map. Both families have two strategies
and seven factors per strategy here. These are in-sample searches.
The best mode for a new scene is unknown.

We tested factors 1, 1.25, 1.5, 1.75, 2, 2.5 and 3. Uniform CCSDS
limits round the corresponding uniform hier2 limit down to an integer.
Some yield the same stream. Relative trials set the 16-bit parameter to
floor(65536 × sin(1°) × factor). The [implementation](https://github.com/joshuadarecullen/CCSDS-HSI-Compression/blob/813e52364a3f094a44bbf543c9365ba5dcdb4de2/src/ccsds/core/reference_codec.py#L592-L605)
uses the predicted sample magnitude, so even factor one needs an
angular check for relative coding. The conservative hier2 map instead
derives the limit from each original spectrum. Across both sample-adaptive
and hybrid trials, 36 of 84 attempts met the angle target. Every intensity
limit held.

The [classification test](spectral_labels.md) compares these streams
with the original spectra using two fixed classifiers.

## Reproduction

Use the [spectroscopy environment and data](spectra.md#sources-and-reproduction)
with Numba enabled. Only the external Python source is needed in addition.

```sh
git clone --filter=blob:none --sparse https://github.com/joshuadarecullen/CCSDS-HSI-Compression.git ccsds
git -C ccsds sparse-checkout set src
git -C ccsds checkout --detach 813e52364a3f094a44bbf543c9365ba5dcdb4de2
export PYTHONPATH="$PWD/ccsds/src:$PWD/src"
python exp/ccsds_bench.py "$HOME/.cache/neve/grids" ccsds.csv
python -m pytest -q tests/test_ccsds_bench.py
```

The [runner](../exp/ccsds_bench.py) checks a fresh decode from the
bitstream against the encoder reconstruction, then verifies every
absolute error against the original. The [192 rows](ccsds.csv) include
108 absolute and 84 angular trials, stream hashes and SHA-256 of
band-first little-endian int32 reconstructions. This checks round trips
within one implementation. Interoperability, standards conformance and
relative speed were outside the experiment.
