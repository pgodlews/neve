# Can a small neural predictor speed up hier2 decoding?

Keep the existing decoder. The first network reduced throughput on all
twelve separate CT and simulation cases. A precomputed version improved
throughput by 5.3% overall but increased storage by 8.1%. A second network
that tracked changing errors came within 1% of stock throughput. Neither
approach accelerates reading existing files.

## A network at every voxel

The standard decoder blends cubic interpolation, linear interpolation and
an estimate from the previous plane. It tracks their recent absolute errors
and recomputes inverse-square weights for each point. A replacement must
make the same predictions at both ends using only reconstructed history.
Changing those predictions requires re-encoding the data.

We trained a network on the sphere, brain and two microscopy channels at
both uniform tolerances from the [volume study](volumes.md). We then
evaluated on the four separate [TC18 volumes](cube.md#checks-and-reproduction)
at three precision settings apiece. No TC18 fields entered the training
moments. The network had six inputs, four hidden ReLUs and two outputs
(38 parameters). It saw the refinement level, roughness bucket, two axis
indicators, availability of continuity and availability of a right neighbour.
These inputs identify at most 480 keys. We also tested storing both outputs
for every key in a 7,680-byte table of doubles. The table and live network
produced identical payloads and reconstructions in all 24 cases.

| Variant | TC18 bytes | TC18 MB/s | Imaging bytes | Imaging MB/s |
|---|---:|---:|---:|---:|
| hier2 | 1,808,216 | 133.6 | 13,326,656 | 81.4 |
| Equal weights | 1,873,207 | 142.3 | 13,389,779 | 85.4 |
| Per-key regression | 1,959,152 | 139.6 | 13,302,104 | 84.4 |
| Live network | 1,955,293 | 129.0 | 13,306,331 | 78.7 |
| Network lookup | 1,955,293 | 140.7 | 13,306,331 | 84.4 |

Imaging here means the nine brain and cell cases, including reused training
fields. On those fields the lookup reduced bytes by 0.15% while increasing
throughput by 3.7%. Per-key regression did slightly better on both measures.
The network generalised poorly. On the separate TC18 cases even equal
weights were faster and smaller than the lookup in aggregate. The sphere,
reported separately in the [measurements](tiny.csv), was particularly
sensitive to losing adaptation. Its total increased from 54,353 to 88,047
bytes with the network despite its inclusion in training.

### Training objective

Let L and T be the differences between the linear and continuity candidates
and the cubic estimate. T is zero when unavailable. R is the original value
minus the cubic estimate. From stock encoder traces we accumulated the
five weighted products L², LT, T², LR and TR per key. Each point has weight
1 / ((2e)² + L² + T² + R²) at local absolute tolerance e. Both the regression
and network minimise weighted squared error for bL + cT against R, with a
unit ridge on b and c per key. The network fits the grouped moments with
1,500 full-batch Adam steps. The objective is a proxy for compressed size.
The model changes its own prediction history during encoding and decoding,
so a good fit to stock traces alone need not save bytes.

## Updating once per eight points

The [second experiment](tiny_blocks.csv) keeps the decaying error estimates
for all three predictors. It updates the blend every eight points, restarting
the count on each Z plane of each pass. The arithmetic control uses the
original inverse-square rule at those updates. The neural version learns
that rule from 2,048 synthetic error triples drawn uniformly from the
simplex, using 2,500 Adam steps. Two relative errors determine the third.
Eight hidden ReLUs output the linear and continuity weights, clipped to
keep all weights nonnegative and summing to one. With no continuity
candidate both versions use the two-candidate arithmetic rule.

| Weight refresh | TC18 bytes | TC18 MB/s | Imaging bytes | Imaging MB/s |
|---|---:|---:|---:|---:|
| hier2, every point | 1,808,216 | 134.7 | 13,326,656 | 81.6 |
| Arithmetic, every eight | 1,813,692 | 136.9 | 13,330,006 | 82.8 |
| Network, every eight | 1,811,520 | 135.3 | 13,330,903 | 81.4 |

On TC18, refreshing the arithmetic weights less often improved throughput
by 1.65% at a cost of 0.30% more bytes. The neural version improved
throughput by 0.48% at a cost of 0.18% more bytes. On the sphere the
arithmetic control saved 1.05% and the neural version cost 4.84%.
The TC18 data informed the decision to try this second design, so those
results are exploratory. Compare each variant to the control timed in
its own run.

## Where the time goes

To isolate the range coder we recorded the exact sequence of contexts from
the stock encoder and replayed only the binary decoding of residuals. We
verified every decoded residual against the encoder trace. With contexts
supplied for free, this replay still took 56% of the full stock kernel time
on TC18 and 62% on the imaging fields in the first experiment. Replay reads
a context array and writes integers, whereas normal decoding computes the
contexts and writes a reconstructed volume. These times are diagnostic
and cannot be subtracted to isolate predictor cost.

## Protocol and reproduction

The [kernels](../exp/tiny_predictor.py) use finite nonperiodic volumes and
the same traversal, range coder, roughness buckets and requested pointwise
limits. Each stack control must match the production Numba payload and
float32 reconstruction digest. A separate decode starts with NaNs, must
consume the entire payload and agree exactly with the encoder. The runner
checks the delivered float32 error against every requested limit.
All 192 measured streams passed, counting the repeated stock controls. Sizes
include the original headers and precision maps, assuming fixed models
known to both ends. They omit any model transmission or selection cost.
These are in-memory research variants without a public format identifier.

The [runner](../exp/tiny_bench.py) rotates the jobs on one CPU thread on
Apple M5 Max. After warm-up it takes 12 measurements of each kernel per
case. Throughput divides the total float32 output by the sum of the case
medians. Timing excludes compilation, training, table construction,
container parsing, map expansion, output conversion and verification.
The kernels operate on float64 work arrays. This does not measure
end-to-end Rust performance. System load was uncontrolled. Small timing
differences may be noise, and the same fields recur across tolerances.
Training uses seeded NumPy operations. Floating-point differences across
builds could change fitted weights and hence the experimental streams.

Use the [cube experiment environment and cache](cube.md#checks-and-reproduction).

```sh
python exp/tiny_bench.py "$HOME/.cache/neve/grids" tiny.csv
python exp/tiny_bench.py "$HOME/.cache/neve/grids" tiny_blocks.csv --blocks
```
