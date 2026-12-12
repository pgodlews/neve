# hier2 on three 16-bit imaging datasets

The automatic layout produced the smallest valid stream in **6 of 12**
cases. It used **8.7% more bytes** overall than choosing the best valid
competitor for each case. The tightest tolerance accounted for every
dataset's largest loss. These results narrow the scope of the
[earlier findings on ocean and fluid grids](grids.md).

| Absolute error in intensity units | Cases won | Aggregate saving against best competitor |
|---|---:|---:|
| 1 | 0/4 | −22.1% |
| 16 | 3/4 | +3.0% |
| 128 | 3/4 | +4.1% |
| Combined | 6/12 | −8.7% |

Each entry below gives the percentage of the smallest competing payload
saved by hier2. A negative value means the competitor was smaller.

| Field | 1 | 16 | 128 |
|---|---:|---:|---:|
| UNC brain | −67.6% | −1.3% | +13.6% |
| Cell membranes | −6.2% | +3.2% | +9.6% |
| Cell nuclei | −35.7% | +0.3% | −0.9% |
| Nickel alloy radiographs | −20.5% | +10.2% | +10.4% |

The tightest brain case illustrates why the choice of controls matters.
At a bound of 1, hier2 used 453,979 bytes and beat every floating-point
competitor. Direct integer quantisation followed by Zstandard used just
270,940 bytes. Over all fields and tolerances, restricting the competitors
to the original floating-point set gives hier2 9 wins in 12 cases, with
5.5% more total bytes. The two largest losses by byte count in that
comparison were the nuclei and nickel fields at a bound of 1.

## Measurement

We used the full volumes, separating the two microscopy channels. Conversion
from uint16 to float32 is exact. We applied the [grid protocol](grids.md)
without changing the predictor or selector. Each target is an absolute
error in the stored units. These tolerances test compression behaviour.
No assessment of scientific or clinical suitability was performed.

- Compare against five SZ3 configurations, two HPEZ configurations, ZFP,
  SPERR and three additional integer controls. Count payloads in bytes,
  including the Névé envelope. For JPEG-LS sum the sizes of independently
  encoded frames at the specified near-lossless tolerance.
- The two Zstandard controls use the nearest integer bin with width
  `2 * bound + 1`. One codes the uint16 bin indices directly. The other
  stores the first index in each row followed by differences modulo 65536.
  Both use little-endian words and Zstandard level 19. Clip the last
  reconstructed bin to 65535. Shape and tolerance are supplied externally.
- Check the full decoded array against the original in float64. All 36
  hier2 runs passed, including both fixed layouts. The automatic layout
  selected the smaller stream in 10 of 12 cases. Two per-plane HPEZ runs
  exited with SIGTRAP on the microscopy channels at bound 1. Both attempts
  remain in the [raw results](imaging.csv) and are excluded from the minima.
- Automatic hier2 used 24,106,192 bytes against 22,172,160 for the sum of
  per-case competitor minima. The 12 cases reuse four fields from only
  three sources. The table does not establish a universal crossover point.

## Data and reproduction

The [scikit-image examples](https://scikit-image.org/docs/stable/api/skimage.data.html)
and [source notes](https://gitlab.com/scikit-image/data/-/blob/2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/README.md)
describe the three TIFF files. Only measurements are included here.

- [University of North Carolina Volume Rendering Test Data Set](https://graphics.stanford.edu/data/voldata/),
  brain subset, 10 × 256 × 256.
- Allen Institute for Cell Science, fluorescence microscopy, two channels
  of 60 × 256 × 256. The source provides spatially downsampled images.
- C. Gus Becker and colleagues, Colorado School of Mines and University of
  California, Santa Barbara, Advanced Photon Source at Argonne National
  Laboratory, nickel solidification, 11 × 384 × 512.

Use the [same HPEZ build and Python environment](grids.md#reproduction).
The run used tifffile 2026.11.26 and imagecodecs 2026.11.11 with CharLS
2.4.5. The script checks the three source hashes and caches about 16 MiB.

```sh
uv run --extra encode --extra fast --with tifffile --with imagecodecs \
    python exp/grid_bench.py "$HOME/.cache/neve/grids" "$work/imaging.csv" \
    --data imaging --qoz "$work/build/test/qoz"
```
