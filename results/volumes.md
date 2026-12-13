# Adaptive precision in three spatial dimensions

On the three spatial imaging fields, protecting steep changes used
**36.4% fewer bytes than enforcing the fine bound everywhere**. This trades
accuracy in flatter regions for space. The adaptive streams used 24.1%
more bytes than coarse precision everywhere. Coarse precision alone missed
the desired edge tolerance at 734,212 voxels.

| Spatial field | Fine voxels | Uniform fine bytes | Voxel map, joint bytes | Voxel map, slices bytes | Saved vs uniform fine |
|---|---:|---:|---:|---:|---:|
| UNC brain | 7.7% | 207,552 | 124,367 | 143,180 | 40.1% |
| Cell membranes | 10.0% | 2,362,968 | 1,287,307 | 1,369,612 | 45.5% |
| Cell nuclei | 10.1% | 3,630,763 | 2,534,610 | 2,578,496 | 30.2% |
| Combined | | 6,201,283 | 3,946,284 | 4,091,288 | 36.4% |

The fine limit was 16 intensity units and the coarse limit 128. On the
protected voxels the root mean square error ranged from 9.23 to 9.26
with joint adaptive coding, compared with 73.72 to 73.93 at uniform
coarse precision. Every adaptive run met its local bounds. These tests
measure intensity error. They give no guarantee about segmentation,
surface position, topology or clinical suitability.

## What helped

- Joint coding saved 3.5% over independently coding the same mapped
  planes. Each spatial pass uses reconstructed neighbours on one axis
  at offsets of one and three strides on each side where available.
  A continuity estimate can also use the preceding plane at that stride.
- A shared two-dimensional map must take the smallest tolerance along
  depth at each position to protect the same voxels. This overprotects
  entire columns. The full voxel maps saved 30.7% against that alternative,
  including 289,803 bytes for the maps themselves.
- We measured all six axis orders for joint voxel coding, transposing
  the map with the field. The supplied order was best for both microscopy
  channels. An alternative order saved 1.1% on the brain. The API leaves
  axis order to the caller.
- The smooth synthetic sphere illustrates map overhead. The voxel stream
  used 23,726 bytes against 23,367 for uniform fine precision. With
  `layout="smallest"` the encoder selected a conservative shared map
  at 23,316 bytes. The nickel time sequence also favoured a shared map
  by 338 bytes. Both controls are excluded from the spatial imaging totals.

## Decoding the three spatial fields

| Precision | Joint, 1 worker | Slices, 1 worker | Slices, 8 workers |
|---|---:|---:|---:|
| Uniform fine | 101.3 | 101.9 | 691.0 |
| Adaptive | 119.1 | 126.4 | 848.2 |

The [timings](volume_speed.csv) are decimal MB/s on Apple M5 Max. With
one worker the adaptive joint decode took 6.2% longer than slices, and
the uniform joint decode took 0.6% longer. The larger cost of joint coding
here is the inability to decode planes concurrently. Eight workers on
independent adaptive slices delivered 7.1 times the joint throughput at
3.7% more bytes. The adaptive streams have fewer bits to decode, which
can offset the cost of reading the map.

Each configuration used one warm-up and 12 timed repetitions in rotating
order. Rates divide total float32 output bytes by the sum of per-field
median times. The Rust array call includes verification and worker setup.
Additional checks against the source are outside the timer. These are
in-memory CPU measurements with uncontrolled system load.

## Reproduction

Use the [imaging data and attributions](imaging.md#data-and-reproduction),
the Python dependencies from that experiment and this branch's Rust
extension. Run the [benchmark](../exp/volume_bench.py) from the checkout.

```sh
python exp/volume_bench.py "$HOME/.cache/neve/grids" volumes.csv
python exp/volume_bench.py "$HOME/.cache/neve/grids" volume_speed.csv --speed
```

The [size and accuracy measurements](volumes.csv) include all 55 cases.
Each score is the largest absolute difference to a face neighbour divided
by the corresponding spacing. Microscopy spacing in micrometres is
(0.29, 0.26, 0.26) in Z, Y, X order. The other fields use unit spacing.
The fine threshold is the 90th percentile of positive scores rounded up to
an observed score, including ties. The sphere uses absolute limits 0.005
and 0.04. All other inputs use 16 and 128. The mixed time and space axes
of the nickel sequence use index distances only.

The reported worst ratio uses the bound supplied to each encoding.
The target miss count always uses the original adaptive map, including
for the coarse baseline. All stream sizes include headers, checksums,
map payloads and plane lengths. The two microscopy channels come from
one acquisition, limiting conclusions about transfer to other volumes.

## Six or 26 neighbours for precision selection?

We repeated the joint voxel experiment with the full 3 × 3 × 3 neighbourhood.
Each comparison divides the absolute difference by the Euclidean distance
between voxel centres, including physical spacing. For a unit grid the
distances are 1 at faces, √2 across edges and √3 across corners. The
encoder visits 13 distinct offsets and assigns each pair's score to both
ends. The decoder reads the stored map and does no neighbourhood search
for precision selection. The hier2 prediction algorithm stays unchanged.

Across the three real volumes, 26 neighbours reduced the combined stream
from 3,946,284 to 3,902,100 bytes (1.1%). Preparing the maps on the M5
took 273 ms against 90 ms for six neighbours. These times sum three
per-field medians, each from three measurements following one warm-up.

To check *which* regions received fine precision, we used a common reference
region for both methods. For the real volumes this was the top decile of
gradient magnitude from NumPy's three axis derivatives. On the synthetic
sphere it was the shell within one voxel of the known radius.

| Reference region | Coverage, 6 | Coverage, 26 | RMSE, 6 | RMSE, 26 |
|---|---:|---:|---:|---:|
| Brain | 74.0% | 72.5% | 38.35 | 39.33 |
| Membranes | 83.4% | 78.7% | 31.24 | 35.06 |
| Nuclei | 73.3% | 72.1% | 39.02 | 39.81 |
| Sphere | 100% | 100% | 0.00277 | 0.00274 |

Coverage is the fraction of the reference region assigned the fine bound.
The gradient reference uses axis differences, so it can favour the face
criterion. The percentile threshold was recomputed for each neighbourhood.
A voxel that qualifies with six neighbours can therefore be displaced by
a larger diagonal score elsewhere. With the same fixed positive threshold,
adding diagonals can only expand the fine region. All eight encodings
passed their own pointwise checks. The six-neighbour default is retained.

Reproduce the [measurements](neighbours.csv) with the
[comparison script](../exp/neighbour_bench.py).

```sh
python exp/neighbour_bench.py "$HOME/.cache/neve/grids" neighbours.csv
```

## Six or 26 neighbours for prediction?

Using diagonals to decide where to spend precision leaves the decoder
unchanged. A [second experiment](cube.md) changes the decoding order so
all 26 surrounding voxels can contribute to predicting a cube centre.
It isolates the cost of that order from the benefit of a wider predictor.

## Faster precision maps

The optional [Rust scan](../rust/neve-py/src/precision.rs) updates both
ends of a pair in one loop, keeping adjacent planes together. It reads
float32 directly and computes differences in float64. It needs the output
grid and a short list of offsets, avoiding a full-volume float64 input
copy and separate grids of differences and validity flags. The percentile
and final map assignment still use NumPy.

| Operation | Neighbours | NumPy | Rust scan | Speedup |
|---|---:|---:|---:|---:|
| Scores | 6 | 42.5 ms | 15.5 ms | 2.75× |
| Scores | 26 | 226.3 ms | 56.3 ms | 4.02× |
| Complete map | 6 | 82.9 ms | 55.6 ms | 1.49× |
| Complete map | 26 | 267.6 ms | 99.7 ms | 2.69× |

These [measurements](neighbour_speed.csv) sum per-field medians for the
brain and two microscopy channels on Apple M5 Max. Each function ran once
to warm up, then ten times per implementation in alternating order. The
complete map includes the scan, threshold selection and assignment of
bounds. The comparison checks every score and every bound for bitwise
equality outside the timer, including on the sphere. It excludes encoding
and decoding the field. The original timing above used the NumPy path.

The extension accelerates aligned C-contiguous float32 volumes on one
thread. Older builds and other input layouts use the NumPy implementation.
After [building this branch's extension](../rust/neve-py/README.md#build),
run the comparison from the checkout.

```sh
python exp/neighbour_bench.py "$HOME/.cache/neve/grids" neighbour_speed.csv --speed
```
