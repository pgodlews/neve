# Can all 26 neighbours help predict a voxel?

Keep the existing hier2 predictor. Delaying cube centres and using an
adaptive 26-neighbour estimate saved 0.24% across nine brain and microscopy
cases, but cost 0.73% across twelve additional CT and simulation cases.
The main obstacle was the order needed to make the neighbours available.
The production codec and file format are unchanged.

## Why order matters

An interior voxel touches six faces, twelve edges and eight corners.
The encoder can inspect them all when [choosing precision](volumes.md#six-or-26-neighbours-for-precision-selection).
During decoding each prediction must use only reconstructed values.
At each refinement level, hier2 halves the grid stride and fills the
new positions in Z, Y, X order. Only one in seven new positions on a large
regular grid is a cube centre, odd in all three coordinates at that level.
The remaining positions lie on edges or faces. Even for a centre, the
standard X pass can still be missing neighbours in later rows and planes.

We tested two orders that make the whole neighbourhood available at
interior centres. **Edges first** fills the three edge classes, then the
three face classes, then centres. **Late centres** preserves the first two
hier2 passes and postpones only centres in the X pass. Where the preceding
Z plane is incomplete at the required position, the continuity predictor
uses the previous completed plane two strides back if available.

For each order, the axis control measures the cost of reordering alone.
The other three versions add one candidate to the existing error-weighted
blend at complete centres. Let F, E and C be the means of the six face,
twelve edge and eight corner neighbours at the current stride.

- **Six** uses F.
- **Fixed 26** uses 3F − 3E + C. The negative edge weights can amplify noise.
- **Adaptive 26** uses F + αD, where D = 2F − 3E + C. The decoder estimates
  α from earlier reconstructed centres at the same level. It takes the ratio
  of accumulated (value − F)D to accumulated D², clipped to [0, 1], starting
  at zero. Both accumulators decay by 0.98 per centre. No coefficient is sent.

## Measurements

Each cell gives the percentage change in total bytes relative to stock
hier2 for that column. Negative means smaller. The first row gives the
baseline byte counts across three precision settings per field.

| Order and candidate | Brain and cells | Sphere | CT | Simulations |
|---|---:|---:|---:|---:|
| Stock hier2, bytes | 13,326,656 | 54,353 | 1,734,432 | 73,784 |
| Edges first, axis | +0.44% | +7.74% | +7.61% | +4.49% |
| Edges first, six | +0.05% | +7.90% | +6.72% | +4.09% |
| Edges first, fixed 26 | +0.34% | +5.64% | +5.42% | +4.50% |
| Edges first, adaptive 26 | +0.04% | +5.56% | +5.27% | +3.80% |
| Late centres, axis | +0.16% | +3.05% | +3.14% | +1.75% |
| Late centres, six | −0.23% | +2.86% | +2.24% | +1.46% |
| Late centres, fixed 26 | +0.07% | +0.91% | +0.91% | +1.48% |
| Late centres, adaptive 26 | −0.24% | +1.30% | +0.72% | +0.96% |

Late centres with adaptive weighting improved all nine brain and cell
cases. Six faces alone captured 30,386 of the 32,098 bytes saved. Only
1,712 bytes of additional savings came from the diagonal correction.
On the four additional volumes, delaying centres alone cost 55,832 bytes.
The adaptive prediction recovered 42,608 bytes, leaving a net cost of
13,224 bytes. Only the coarse engine and fuel cases beat stock hier2.
All 216 runs met their requested pointwise limits.

| Sum of median kernel times | Stock | Late, six | Late, adaptive 26 |
|---|---:|---:|---:|
| Brain and cells | 1,232.0 ms | 1,235.7 ms | 1,242.3 ms |
| CT and simulations | 418.3 ms | 424.1 ms | 425.9 ms |

The adaptive version took 0.8% and 1.8% longer, respectively. It only
evaluates the extra candidate at complete cube centres. These measurements
say little about the cost of using 26 neighbours at every voxel.

## Checks and reproduction

The [prototype](../exp/cube_predictor.py) and [runner](../exp/cube_bench.py)
use nonperiodic finite float32 volumes and the same range coder, quantiser
and roughness contexts as hier2. The control must match the production
Numba stack payload byte for byte and its reconstructed float32 digest.
For every variant the decoder starts with unknown voxels filled with NaNs,
consumes the whole payload, reproduces the encoder's reconstruction exactly
and checks each delivered float32 value against its requested bound.
Sizes add the same production wrapper, digest and map cost to each raw
payload, assuming a fixed choice of decoder. No variant selector is charged.
Experimental payloads exist only in memory and have no public format.

Timings cover one CPU thread in the warmed Numba kernel on Apple M5 Max.
Each case rotates the nine methods over nine repetitions. Each repeated
decode is checked outside the timer. The timer excludes allocation of the
output, container parsing, map expansion, float32 conversion and verification.
Small differences may reflect system load. These times cannot be used as
end-to-end Rust throughput estimates.

The [initial cases](cube.csv) use the [volume study](volumes.md) settings,
including its synthetic sphere and excluding the time sequence. For each
field we test uniform coarse, uniform fine and the same six-face precision
map across all methods. The map tightens the bound at or above the 90th
percentile of positive slopes, including ties. Two microscopy channels
share an acquisition. The tolerances repeat the same data.

The [separate cases](cube_validation.csv) use four unsigned 8-bit volumes
from the [IAPR TC18 collection](https://tc18.org/3D_images.html), converted
exactly to float32. We use unit spacing and bounds of 4 and 1 intensity
units. These choices and predictors were fixed before running these cases.

- Engine block CT from General Electric and bonsai CT from S. Roettger,
  University of Stuttgart. Each contributes its central 128 × 128 × 128 crop.
- Fuel injection from SFB 382, German Research Council, and Neghip electron
  probability from the SUNY Stony Brook VolVis distribution. Each contributes
  the full 64 × 64 × 64 simulation.

Use the [imaging Python environment](imaging.md#data-and-reproduction).
The runner verifies cached downloads by SHA-256. The four additional
compressed inputs total about 6.6 MB.

```sh
python exp/cube_bench.py "$HOME/.cache/neve/grids" cube.csv
python exp/cube_bench.py "$HOME/.cache/neve/grids" cube_validation.csv --validation
```
