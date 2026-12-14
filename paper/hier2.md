# hier2 for error-bounded compression of scientific grids

*Working draft · 13 December 2026*

## Abstract

Successive planes of a scientific grid can share spatial detail even
when their values change. We study hier2, a hierarchical predictive
compressor implemented in Névé. At each scale it blends spatial
estimates with a prediction of the interpolation residual from an
earlier plane. A range coder conditions on local roughness and predictor
disagreement. Trial encodings of a small block determine whether to
compress the planes jointly or independently.

On 72 exploratory ocean and fluid simulation cases, sampled selection
used 0.46% more bytes than exhaustive layout selection. We then froze
the algorithm and tested 16 fields from four additional sources at
three absolute error limits. The algorithm met all limits and used 7.59% fewer
bytes in total than choosing the smallest passing competitor for each
case. A fixed joint layout used 0.05% fewer bytes than sampled selection
on these fields. At the middle limit, default SZ3 decoded 5.54 times
faster with one worker. In a separate experiment, four independent
groups of planes improved hier2 read throughput by 3.60 times for
3.58% more bytes. A dedicated spectral codec outperformed hier2 on
three imaging spectroscopy scenes. These results support using hier2
for storage-sensitive grids with persistent spatial detail, particularly
when parallel reads are available.

## 1. Research question

Consider a time sequence of ocean temperatures. A front may appear in
the same place on successive days even when temperatures change. The
departure of a point from a local interpolant can persist across planes.
In a simulation saved at long intervals that departure may become
unpredictable. Can a compressor recognise when a third dimension is useful
by inspecting a small block of the actual field?

We ask three related questions. How much does continuity of interpolation
residuals contribute to compression? How often does a local encoding
trial recover the better layout? How much storage does it cost to decode
several groups concurrently? Sections 3–6 describe exploratory and
component studies. Section 7 reports the frozen comparison. Sections
7.1–7.3 describe further experiments on the error metric, grouped
reads and portability. The [reproduction guide](README.md) links the
measurements to their inputs and analysis code.

### 1.1. Related prediction strategies

[Liang et al.](https://sc18.supercomputing.org/proceedings/workshops/workshop_files/ws_drbsd108s1-file1.pdf)
studied combinations of spatial and temporal prediction and decimation
with SZ. [SZ3](https://arxiv.org/abs/2111.02925) provides a modular framework
for adaptive predictive compression. [HPEZ](https://arxiv.org/abs/2311.12133)
tunes interpolation order, spline choice and which dimensions participate.
[CliZ](https://sci.utah.edu/~beiwang/topocompression/publications-ext/Liang_IPDPS_2024.pdf)
adapts prediction to climate fields.

A related construction appears in multispectral image coding.
[CCSDS 123.0-B-2, sections 4.3–4.7](https://ccsds.org/Pubs/123x0b2e2c3.pdf)
uses local differences from preceding spectral bands to predict the
current band's local difference. The spatial reference there is a local
sum of already available neighbours. In hier2, the reference varies
with refinement level and axis. One candidate carries the residual of
the corresponding coarse-to-fine interpolant forward by one level stride.
The algorithm then blends that candidate with two spatial estimates.

We study how this combination behaves with adaptive residual coding
and a sampled choice between independent planes and joint prediction.
The component experiments test contributions within hier2. We make no
priority claim for cross-plane residual prediction. Section 6.4 compares
against a dedicated multispectral codec.

## 2. Algorithm

Let the input be a scalar grid over indices $(t,y,x)$ with maximum
absolute error $e>0$. A single plane has $T=1$. The encoder and decoder
traverse a lattice with initial stride 16 on each axis and refine it at
strides $h=8,4,2,1$. Each level fills the first axis, then rows, then
columns. Previously reconstructed values are the only observations
available to the predictor.

### 2.1. Continuity of interpolation residuals

At spatial location $p$, let $C_t(p)$ and $L_t(p)$ be cubic and linear
estimates from reconstructed neighbours on the active axis. Interior cubic
interpolation uses weights $(-1,9,9,-1)/16$ at offsets $(-3h,-h,h,3h)$.
Near boundaries the algorithm reduces the order or extrapolates. In a
spatial pass with a previous plane at distance $h$, define

$$
P_t(p) = C_t(p) + [v_{t-h}(p)-C_{t-h}(p)].
$$

Here $v$ is the reconstruction. This identity describes the predictor
in exact arithmetic. For bitwise reproducibility both the
[reference implementation](../src/neve/hier2.py) and the
[Rust implementation](../rust/neve-decode/src/hier.rs) first compute
$C_t(p)-C_{t-h}(p)$ in float64 and then add the result to $v_{t-h}(p)$.
Regrouping these operations can change the rounded prediction.

The term in brackets carries forward
the earlier local interpolation residual. For example, if the earlier
point is 0.3 units warmer than its neighbours predict, the continuity
candidate adds 0.3 units to today's interpolant.

Each level and axis maintains a running error for each available
candidate $j$, initialised to $10^{-3}$. The predictor is the weighted
mean of the candidates with weights $E_j^{-2}$. After reconstruction at
a valid point the update is

$$
E_j \leftarrow 0.98 E_j + 0.02 |v-\hat v_j| + 10^{-12}.
$$

This update uses the reconstructed value. The decoder therefore reproduces
the weights without a transmitted predictor index. The initial error and
offset are fixed in field units. Sensitivity to units deserves separate
evaluation.

### 2.2. Coding and verification

For an interior point with prediction $p$ and adjusted tolerance $e'$,
the encoder computes

$$
q=\left\lfloor (x-p)/(2e') + 1/2 \right\rfloor,\qquad v=p+2e'q.
$$

Rounding to the nearest multiple gives $|v-x|\leq e'$ in exact arithmetic.
The binary range coder models zero occurrence, sign and magnitude using
contexts that depend on scale, pass and a ten-bin roughness estimate.
That estimate uses neighbour differences and disagreement between the
candidates in units of the quantisation step. Missing points are restored
from a separate mask.

Névé reserves a rounding margin and checks the delivered float32 values.
It stores exceptional values separately when representable within the
bound, rejecting inputs it cannot represent at the requested tolerance.
The [format specification](../FORMAT.md) records the boundary formulas
and bitstream. The separate varbound extension supports local and
value-dependent tolerances. [Multi-range constraints](https://doi.org/10.1109/TPDS.2022.3194695)
and [reconstruction safeguards](https://gmd.copernicus.org/articles/19/11265/2026/)
have prior literature. The main grid comparisons use uniform absolute bounds.

### 2.3. Selecting a layout

Névé compares one joint encoding with independent plane encodings on a
central block of at most $8\times96\times96$ values. The byte count
includes four bytes per stream for indexing. The selected layout is
recorded in the file. If the block contains no finite data, the encoder
uses a stack. For inputs of at most 131,072 values the trials cover the
entire input and the encoder reuses the shorter output. A single plane
requires no trial. This procedure is deterministic and needs no training
data. A central patch can miss coastlines, boundaries and local turbulence.

## 3. Exploratory evaluation

The [reproduction protocol and sources](../results/grids.md) describe
the GLORYS12 subsets, turbulent radiative mixing and Rayleigh–Bénard
convection samples, error tolerances, competing configurations and failed
runs. We count bytes at the same requested maximum absolute error, checking
each reconstruction in float64 against the supplied float32 field. A result
with any violation is ineligible for the size comparison.

| Sample | Cases | hier2 smaller | Aggregate saving |
|---|---:|---:|---:|
| Native GLORYS12 temperature | 6 | 6 | 23.8% |
| Regridded GLORYS12 fields | 18 | 18 | 29.2% |
| Turbulent radiative mixing | 36 | 34 | 11.4% |
| Rayleigh–Bénard convection | 12 | 10 | 2.5% |
| Total | 72 | 68 | 6.9% |

The sampled selector chose the smaller hier2 layout in 63 of 72 cases.
It used 0.46% more bytes than choosing the smaller complete output
after encoding both layouts for every case.

The reference for each case is the smallest passing stream among the
tested SZ3, HPEZ, ZFP and SPERR configurations. Default SZ3 achieved about
1,066 MB/s decoding on the test CPU, compared with 157 MB/s for hier2 in
Névé. The timing includes verification of the decoded Névé stream.
It describes a single run under concurrent load. All four size losses were
on one velocity component. The [case data](../results/grids.csv) retain
these losses and the results for both fixed layouts.

## 4. Component experiments and follow-up

We crossed three binary choices. We included or omitted the continuity
estimate in prediction, used adaptive or equal weights, and either
conditioned the residual model on the full context or pooled its probability
estimates across locations, scales and passes. With prediction held fixed,
pooling must leave every reconstructed value unchanged. Two additional
controls isolated the effect of removing the roughness classes and of
removing the continuity estimate from both prediction and roughness.
In all comparisons the layout was fixed to the one chosen by full hier2.

We repeated the measurements on two different ocean regions and depth
levels, a separate year of the native ocean subset, and later frames from
the same radiative mixing trajectories. These data were selected after the
original evaluation. The 60 additional cases contain no convection fields.
Full hier2 was smaller than the best valid competing output in 58 cases,
using 6,124,839 bytes versus 7,159,743, a 14.5% saving. Eleven SPERR outputs exceeded their
bounds and one HPEZ plane-wise run failed. Requiring every competitor to
succeed leaves 47 wins in 48 cases.

| Change relative to full hier2 | Ocean, original | Ocean, follow-up | Mixing, original | Mixing, follow-up |
|---|---:|---:|---:|---:|
| Omit continuity in prediction and coding | +18.0% | +22.7% | −0.6% | −0.7% |
| Use equal weights | +5.2% | +6.5% | +4.5% | +4.5% |
| Omit roughness classes | +3.5% | +4.2% | +18.6% | +18.7% |

Each entry is the change in aggregate bytes for that group. In the
follow-up, removing continuity from prediction alone increased ocean
bytes by 14.1%. The larger effect from removing both uses suggests the
disagreement between the continuity and cubic estimates helps the coder
as well as the predictor. For mixing, the selector chose independent
planes in 30 of 36 follow-up cases, making continuity unavailable in those
cases. The benefit from roughness classes remained substantial even with
equal predictor weights and no continuity contribution to the prediction.
Changing only the contexts left decoded values bit-identical.

The [experimental record](../results/hier2_ablation.md) includes the
control definitions, sources, sample windows and all measurements. The
two CPU architectures produced identical result files, including payload
and reconstruction hashes, for all 2,040 component measurements.

## 5. Parallel execution

We repeated the middle tolerance for each of the 24 original fields
on two CPUs. Independent planes permit concurrent encoding and decoding
with the same bitstream. For each field we took the median of five warm
measurements, including worker setup and verification. The 11 stacks
chosen by automatic selection remained serial. We reused their serial
times when calculating aggregate rates for multiple workers.

With eight workers, automatic-layout decoding rose from 167 to 343 MB/s
on Apple M5 Max and from 117 to 234 MB/s on Intel Core i9-11900K.
Forcing independent planes raised these rates to 1,113 and 628 MB/s,
respectively. Default single-worker SZ3 achieved 1,113 and 848 MB/s.
The difference in worker counts precludes a claim of equal CPU efficiency.
Independent planes cost 2.0% more bytes overall than automatic selection
at these tolerances, including a 37.5% penalty on the regridded ocean
fields. The [scaling measurements](../results/grid_speed.md) include
encoding speeds, the independent-plane SZ3 control and all per-field times.

A [subsequent serial experiment](../results/serial_decode.md) bounded
the decoder's range rescaling to at most two bytes per bit. On 36 streams,
including the imaging fields below, throughput increased by 5.4% on the M5
and 1.4% on the i9. On 20 separate ocean and mixing windows the M5 gained
3.0% and the i9 was effectively unchanged. This modest implementation
gain leaves a substantial serial throughput gap to SZ3. In a further
paired trial, changing how the decoder selected the range and updated
probabilities improved development throughput by 2.90% on the M5.
The change was only 0.14% on the 16 fields from section 7, so we
retained the existing decoder.

### 5.1. A layout policy for parallel reads

A [paired study](../results/layout.md) tested a wider sample with the
same maximum number of values. The optional balanced policy uses two
adjacent planes up to 192 × 192 and selects slices when their trial size
is at most 101% of the joint trial. On the original 24 middle-tolerance
fields it changed three choices and raised eight-worker decode throughput
from 380 to 900 MB/s on the M5 and from 230 to 502 MB/s on the i9. The
aggregate size fell by 0.37%. We selected the sample shape after inspecting
these fields. On 20 further windows the corresponding rates rose from
476 to 895 and 306 to 519 MB/s, with 3.45% fewer bytes.

The balanced policy put every ocean field in a stack and every simulation
in slices on these samples. A rule using the data source alone would
therefore replicate those decisions. This limits the evidence for
generalisation. A separate test of independent groups of four planes
on the original regridded ocean fields nearly halved the cost of a
single-plane read at 6.4% additional storage.

### 5.2. Replacing the binary range coder

A [subsequent experiment](../results/entropy.md) held the predictions,
quantisation and layouts fixed. The prototype uses range asymmetric
numeral systems (rANS) to code signed residuals with static frequency
tables. The encoder combines contexts with similar histograms to
reduce table overhead. A separate control codes variable-length
residuals with Zstandard. Both reproduced the original float32 bytes
on 122 cases. In warm, single-worker Rust measurements on the M5,
throughput rose from 166.5 MB/s for the range coder to 231.6 MB/s
for rANS and 227.9 MB/s for Zstandard. Storage increased by 1.50%
and 19.88%, respectively.

The 36 development cases include the imaging data in section 6.
On the 48 cases from section 7, rANS improved read throughput by
23.8% for 2.25% more bytes. The speed ratio ranged from 1.01 at the
loosest tolerance to 1.56 at the tightest. Only four case medians
were slower, all at the loosest tolerance. The frozen evaluation
retains the original coder.

On the same 48 cases we encoded the original float32 values at fixed
layouts and effective bounds. The timer included a full verification
decode. At the tightest limit, rANS reduced write time by 18.34% and
added 2.06% to storage. At the loosest, it increased write time by
15.52%. The first prototype buffered a context index and a signed
residual in 16 bytes per value for reverse encoding.

### 5.3. Compact event storage and cross-platform replication

A [follow-up](../results/entropy_scaling.md) stored the context and
residual in two bytes, with an escape for full-width residuals. On
the 48 independent cases the average capacity was 2.021 bytes per
value including overflow slots, a reduction of 87.37%. The two
representations produced identical compressed bytes. On a 128³
turbulence field, median peak process memory for a verified rANS
write fell from 71.7 to 42.3 MiB on Apple M5 Max, from 67.5 to
41.1 MiB on Intel Core i9-11900K and from 67.9 to 41.6 MiB on AMD
Ryzen 7 H 255. On all 122 serial read cases, the rANS throughput
ratio relative to the range coder was 1.39, 1.41 and 1.44 respectively.

We then crossed the coder with the first-axis partitions described in
section 7.2. For this experiment the reference was a fixed joint
stack with one worker. Each rate below aggregates the same 16 fields
at three absolute tolerances, including thread creation, reconstruction,
checksums and output assembly.

| Layout | Extra storage | Apple MB/s | Intel MB/s | AMD MB/s |
|---|---:|---:|---:|---:|
| Joint range | — | 175.6 | 109.6 | 130.6 |
| Joint rANS | 2.25% | 219.5 | 137.5 | 168.6 |
| Four groups, range | 2.79% | 633.6 | 390.5 | 443.5 |
| Four groups, rANS | 5.64% | 786.1 | 471.1 | 564.2 |
| Up to eight groups, range | 6.14% | 1,105.6 | 436.8 | 667.7 |
| Up to eight groups, rANS | 9.90% | 1,450.0 | 541.1 | 826.6 |

With four groups and four workers, rANS improved throughput by
21–27% over range coding at the same partitioning. At 0.01% of range
the gain rose to 48–56%. At 1% the corresponding change ranged
from a 3.3% loss on Intel to a 2.1% gain on Apple. Precision therefore
matters when choosing the residual coder. These tests use shared
machines and warm in-memory data. They do not measure cold reads,
GPU throughput or parallel encoding.

### 5.4. Joint selection of partitions and residual coder

We tested two [selection policies](../results/adaptive.md) on 20 finite
fields from mixing, convection, imaging, cosmology, seismic and volume
datasets, distinct from the 16 fields in the preceding parallel study.
Each field used absolute tolerances of 1%, 0.1% and 0.01% of its range.
The same eight configurations were timed on each CPU. They combined
targets of one, two, four or eight groups with range coding or rANS.

The first policy sampled 4,096 spatial midpoint errors before writing.
If at least a quarter of them exceeded the tolerance, it chose rANS with up
to eight groups. Otherwise it chose range coding with up to four
groups. This gave 5.51–6.87 times the joint range throughput, but
21 of 60 arrays grew by more than 8%. Always requesting eight groups
with rANS read faster on all three CPUs and exceeded 8% on 25 arrays.

The second policy imposed an 8% limit on each array relative to its
joint range stream. It tried larger group counts first, testing
rANS before range only when the reference occupied at least 1.5 bits
per value. Both policies required at least 65,536 values per group on
average for a split. The capped search stopped at the first eligible
stream. Total storage grew by 1.97% and the worst increase was 7.85%.

![Per-case storage growth and aggregate read throughput](adaptive.svg)

The capped search improved throughput by factors of 3.98, 3.47 and
3.75 on Apple, Intel and AMD respectively. At the same cap it improved
on range-only partition search by 16.8–20.9%. The policy achieved
95.6–96.8% of the aggregate throughput obtained by picking the fastest
eligible median for each case in hindsight. It required 161 encodings
for 60 arrays, increasing verified write time by 58–71%. Timed writes
reused prepared headers and included a serial verification decode.
The additional write time was recovered after two to three full reads
in this in-memory experiment.

### 5.5. Reducing the work of enforcing the storage cap

Two [encoder changes](../results/selection.md) addressed the extra
write cost. First, the range coder can replay the same residual trace
for a partition whose rANS stream exceeds the byte cap. Across three
sets of 60 cases this removed 32 prediction passes and reproduced
all original streams. Verified write time fell by 2.42–3.69% overall
and by 16.49–18.90% on the 23 cases that needed this fallback.

Second, we estimated the cost of resetting prediction at group
boundaries from a sample of 4,096 spatial midpoint residuals and their
changes between planes. Skipping splits estimated to exceed the
allowance reduced write time by 16.17–18.41% on the development set.
On a second set the rule skipped four useful splits and reduced
read throughput by 4.23–5.82%. We therefore required the estimate
to exceed twice the available extra bytes before skipping a split.
The final acceptance threshold remained 8%.

On 60 further cases from different fields or windows of the weather,
seismic and volume datasets, this conservative rule with trace reuse
reduced verified write time by 10.95–11.43% across the three CPUs.
All 60 streams were byte-identical to the earlier capped search.
The heuristic may still reject useful choices on other data.

### 5.6. Persistent workers and parallel encoding

Using the conservative screen for all 180 cases, we [compared](../results/pool.md)
a serial writer with an eight-worker pool. The joint reference remained
serial. Each subsequent split distributed prediction, residual coding
and digest generation across its groups. The writer checked the total
array size before deciding whether to replay the traces through the
range coder. All parallel streams matched the serial and earlier
unscreened streams byte for byte.

| CPU | Encode speedup | Verified write speedup | Read gain with pool and direct placement |
|---|---:|---:|---:|
| Apple M5 Max | 1.73× | 1.92× | 0.95% |
| Intel Core i9-11900K | 1.58× | 1.76× | 9.00% |
| AMD Ryzen 7 H 255 | 1.61× | 1.78× | 2.15% |

The verified ratio includes parallelising the verification decode.
The read comparison starts from an already parallel reader that
creates threads per call. Reusing workers with the original buffer
assembly changed read throughput by −0.12%, 8.16% and 0.97%
respectively. Direct placement wrote each decoded group into its
final slice. Timings exclude pool startup. On one 128³ CT crop the
median process peak for a verified write increased by 12–19 MiB
across hosts, including pool startup.

### 5.7. Reusing memory and overlapping reference coding

In a [paired trial](../results/fast.md) on the same 180 cases we
reused the prediction and mask buffers across layouts and verification.
We also overlapped prediction with range coding in the reference pass,
retaining a single probability state across batches of 8,192 events.
Every selected stream remained byte-identical to the previous writer.

| CPU | Encoding gain | Verified write gain | Peak RSS reduction on one 128³ CT crop |
|---|---:|---:|---:|
| Apple | 11.38% | 9.58% | 25.84% |
| Intel | 21.95% | 18.81% | 10.99% |
| AMD | 16.88% | 14.80% | 12.71% |

At the same first-axis boundaries and eight-worker limit, hier2 used
11.56% fewer bytes in aggregate than SZ3 and 68.18% fewer than ZFP.
All 180 cases passed the error check for all three codecs. Both
controls ran substantially faster. On Apple, for example, reads reached
646 MB/s for hier2, 3,930 MB/s for SZ3 and 3,167 MB/s for ZFP.
Hier2 paid for partition selection when writing and checked digests
when reading. The controls used separate buffers with native headers
and received the chosen boundaries directly. This experiment measures
a fixed partition policy on previously studied fields. Section 7
reports the separate frozen evaluation.

### 5.8. Raw-input encoding and reader compatibility

We then [generated headers directly from the source fields](../results/plain.md),
including the per-group allowance for float32 rounding. We compared
a range-only option with the adaptive range and rANS option. Their
layouts and decoded values agreed on all 180 cases. The existing
reader decoded every range-only array and its final plane separately.

The adaptive writer chose rANS on 69 arrays. It used 0.77% more
bytes in aggregate and raised read throughput by 19.27% on Apple,
19.81% on Intel and 18.63% on AMD. Within the 69 cases that used
rANS, the gains were 81.85%, 72.52% and 67.85%, respectively. The
rANS payload remains experimental. Only the range-only path guarantees
an existing NVA1 representation for every selected layout.

## 6. Transfer to integer imaging data

We tested the unchanged method on a brain volume, two fluorescence
microscopy channels and a time sequence of nickel alloy radiographs.
The uint16 intensities were converted exactly to float32. We added
near-lossless JPEG-LS and two integer quantisation controls with Zstandard
to the original comparisons. At an absolute tolerance of one intensity
unit hier2 used 22.1% more bytes than the sum of the four smallest valid
competing streams. It saved 3.0% at 16 units and 4.1% at 128 units.
Combined, it used 8.7% more bytes. The [imaging study](../results/imaging.md)
reports the 12 cases and sources. These results support evaluating
tolerance and native data type together when choosing a codec.

### 6.1. Voxel-dependent bounds

A separate [volume experiment](../results/volumes.md) tested local
precision on the three spatial imaging fields. We tightened the bound
from 128 to 16 at strong local changes. The maximum absolute slope to
a face neighbour determined the protected voxels. Relative to a uniform
bound of 16, this choice saved 36.4% across the three fields, including
the cost of the maps. It permits greater error elsewhere. At identical
local bounds joint prediction saved 3.5% against independent slices.
The latter support parallel reads and are preferable for some workloads.

### 6.2. Predicting with 26 neighbours

We [tested two alternative orders](../results/cube.md) that reconstruct
all 26 neighbours before predicting an interior cube centre. Delaying
only the centres and learning the weight of a diagonal correction saved
0.24% across nine brain and microscopy cases. A six-face candidate alone
saved 0.23% with the same order. Across twelve further cases on two CT
volumes and two simulations, delaying centres alone increased size by
3.09%. Adaptive prediction reduced that penalty to 0.73%. We retained
the original order. The comparison fixes the error map for each case
and changes only the prediction process.

### 6.3. Small neural predictors and decode speed

Two [predictor experiments](../results/tiny.md) examined whether replacing
the running weight calculation could speed up a single-threaded Numba
decoder. A four-unit network trained on stock traces reduced throughput by
3.4% on the separate CT and simulation cases. Precomputing all its answers
increased throughput by 5.3% over hier2, at a cost of 8.1% more bytes.
Equal weights gave higher throughput and smaller streams than the lookup
in aggregate. An eight-unit network updating once per eight points from
recent errors was within 1% of stock throughput. These tests changed the
encoding and decoding rules together. We found no compelling speed benefit
from either network.

### 6.4. Transfer across spectral bands

A [spectral comparison](../results/spectra.md) kept every supplied band
of three spatial subsets and applied the imaging tolerances unchanged.
Auto selected joint coding in all nine cases. Removing continuity from
both prediction and coding increased bytes by 25.9% overall. Hier2 saved
28.5% at 16 intensity units and 24.6% at 128 against the smallest passing
competitor per case. At one unit, lossless JPEG-LS on differences between
quantised bands beat hier2 on all three scenes. We added this control after
the first comparison. The aggregate penalty at one unit was 3.6%.
Plane-wise HPEZ failed at this tolerance on each scene.

At 128 units the balanced policy chose slices for two of the three scenes.
The resulting streams were 51.4% and 101.5% larger than their joint
counterparts. The fast policy therefore remains optional. The largest
95th percentile spectral angle for auto was 4.90° at this tolerance.

In a [separate comparison](../results/ccsds.md), a fixed CCSDS 123
configuration with three prediction bands and hybrid entropy coding
beat auto in all nine cases, using 5,390,865 bytes against 6,240,706.
Sample-adaptive coding with the same prediction settings used 6,209,449
bytes. At the tightest bound, the integer reconstructions had higher
root mean square error than the floating-point output from hier2.

### 6.5. Local precision for spectral angle

On the same three scenes, we [tested a shared map](../results/spectral_angles.md)
for a maximum spectral angle of 1° and a per-band absolute limit of 128
units. Each pixel received at most the RMS of its spectrum times the sine
of the angle, capped at 128. This bounds the Euclidean perturbation by the
spectral norm times the same sine. Rounding down to 16 logarithmic levels
saved 40.3% in aggregate against using the smallest conservative tolerance
everywhere in each scene. A separate search with seven settings per method
and explicit verification saved 41.3% on the same scenes. Pavia University
accounted for most of the reduction and its mean angular error increased.
The smallest verified 16-level maps used 791,991 bytes together.
Choosing between verified uniform and capped relative settings for
CCSDS per scene used 724,851 bytes. Hier2 won on Pavia University.

### 6.6. Classification sensitivity

A [spatially blocked evaluation](../results/spectral_labels.md) trained
two classifiers on original spectra and held their parameters fixed
for the decoded test data. The conservative map reduced pooled linear
discriminant accuracy from 79.76% to 79.51%. It changed 838 predictions
out of 21,626, compared with 470 for the conservative uniform bound.
Indian Pines accounted for 741 of the 838 changes. A nearest-direction
classifier changed 271 decisions. All 5,319 pixels with an original
angular margin above 2° retained their nearest direction under the 1°
constraint, as expected by the triangle inequality. These within-scene
tests illustrate how aggregate accuracy can conceal disagreements.

### 6.7. Restoring individual decisions

A [follow-up](../results/decision_repair.md) froze one pair of models
per scene using the first training split. We restored selected original
band values at pixels where either model disagreed with its original
decision. At each step we chose the band giving the largest improvement
in the original winner's margin over its current rival, prioritising
the linear discriminant when both disagreed. On the conservative map,
7,692 restored samples and their locations took 20,670 additional bytes
(2.09%). Both decisions matched on all 39,906 pixels, including training
and unlabelled pixels. All angular and absolute limits held. The same
approach worked with CCSDS streams. The encoder needs the fixed models,
and the result makes no prediction about agreement for other models.

## 7. Independent evaluation under a frozen protocol

We fixed the algorithm, source windows and metrics [before running the
study](../results/independent_protocol.md). The four new sources were
NOAA OI surface temperature, NCEP daily air temperature, two WRF examples
and two 128³ outputs from a driven 3D turbulence simulation. We tested
absolute limits of 1%, 0.1% and 0.01% of each field's range. The
[comparison](../results/independent.md) added MGARD-X and CliZ v2.
Auto won 36 of 48 cases, saving 7.59% in total. On the 20 cases where
all primary methods passed, it won 14 and saved 8.02%. Additional
controls reserving a float32 rounding margin for CliZ and SPERR and
changing the lossless stage in MGARD-X left every minimum unchanged.

The primary saving is one minus the ratio of total hier2 bytes to
the sum of the smallest passing control sizes. The two Athena snapshots
contributed 69% of those control bytes. In a subsequent sensitivity
analysis, omitting one source family at a time yielded savings between
6.47% and 9.81%. Giving each family's saving equal weight yielded
9.36%. These checks describe the influence of the sampled families.
They cannot quantify uncertainty on a new simulation.

The joint layout was smaller in all 48 cases. Auto selected it 47 times,
using 0.05% more bytes than a fixed stack in total. Balanced selected it
only 11 times. On a separate spacing experiment with eight atmospheric
planes, joint coding narrowly won at one-day spacing and lost at every
larger tested spacing in both windows. At two days the adjacent-plane
correlations still exceeded 0.96. Raw correlation alone is an unreliable
guide to the value of joint coding.

At the middle tolerance, auto used 17.1% fewer bytes than default SZ3
and decoded at 196 versus 1,084 MB/s with a single worker on the M5.
With four processes decoding separate fields, throughput was 577 versus
3,006 MB/s. Across the two turbulence snapshots the RMSE of derived
speed magnitude was higher for auto than for default SZ3 and 3D HPEZ.
The same maximum component error can lead to different errors in derived
quantities.

### 7.1. Secondary volumes and relative limits

A [separately specified extension](../results/transfer.md) covered two
ROMS salinity volumes, two processed F3 seismic crops and two fields
from a Nyx simulation slab. Auto saved 32.07% on ROMS and 7.97% on F3
against the best passing control per case. Both snapshots or crops
within each family share a source.

On Nyx, even an absolute limit of 0.01% of the baryon density range
exceeded the median density. Although auto met that bound, more than
half the reconstructed values were zero or negative. A subsequent
diagnostic applied the same logarithmic transform to every method on
the positive density and temperature fields. We checked pointwise
relative limits of 1%, 0.1% and 0.01% after exponentiation and float32
conversion. Auto saved 5.36% in total over the six comparisons. The
choice of error metric was critical to the usefulness of the result.

The [relative array mode](../results/relative.md) stores the transform,
requested fraction $r$ and final plane digests. For positive input,
an additive error of at most $\ln(1+r)$ in log space bounds the
reconstructed-to-original ratio between $1/(1+r)$ and $1+r$ in exact
arithmetic. We reserve room for casting and verify the actual float32
output against $|y-x| \le r|x|$. With mixed signs we shift log magnitudes
away from zero before applying the original signs, leaving a separate
interval for exact zeros. The encoder refuses a stream if verification
fails. This adds a full decode to encoding.

With 155 additional bytes per Nyx volume, the saving against the
earlier controls was 5.35%. No additional transform metadata was
charged to those controls. All six velocity fields from Athena and
both masked ROMS fields also met a 0.1% pointwise limit. We used these
eight cases to check correctness only.

### 7.2. Parallel reads within a volume

Splitting a field into individual planes discards all cross-plane
prediction. To retain part of that information, we partitioned $T$
planes into consecutive groups of depth $\lceil T/K\rceil$, shortening
the last group as needed. Each group has an independent model and
can be decoded by one worker. We explored group sizes on the 16
fields in section 7 and repeated the comparison on four ROMS and
F3 volumes. These experiments followed the frozen evaluation.

At 0.1% of range on Apple M5 Max, the [whole-array measurements](../results/split.md)
gave the following results. Auto could use up to eight workers and
chose a single stack on 15 of the 16 fields. The grouped runs used
up to one worker per group. We timed warm in-memory calls including
verification and output assembly.

| Layout | Extra storage vs auto | Read MB/s | Middle-plane speedup |
|---|---:|---:|---:|
| Auto | — | 202.8 | 1.00× |
| Up to two groups | 1.12% | 385.8 | 1.96× |
| Up to four groups | 3.58% | 731.0 | 3.78× |
| Up to eight groups | 8.23% | 1,258.4 | 7.39× |
| Individual planes, eight workers | 50.03% | 1,279.8 | 53.65× |

![Full reads with four groups reached 3.60 times the auto rate on 16 fields and 3.58 times on the four other volumes.](grouped-reads.svg)

Four groups increased throughput by 3.60 times on the first set and
3.58 times on the four additional volumes. The latter required 7.05%
more storage. With a single worker on the first set, four groups
reduced throughput from 200.1 to 194.3 MB/s.

A separate [matched comparison](../results/split.md#identical-partitions-with-default-sz3)
assigned one group per process to both hier2 and default 3-D SZ3.
Across the 16 fields and three limits, hier2 was smaller in all 48
pairs and used 20.41% fewer bytes in total. SZ3 decoded the payloads
6.0–8.2 times faster. These batch timings exclude setup, array assembly
and transfer between processes. The 20.41% saving compares against a
single grouped control. Using the full set of original per-case minima
as the denominator, grouped hier2 saved 5.06%.

### 7.3. Portability of reconstructed values

The [reader verification](../results/array_portability.md) covered
100 absolute and 14 relative cases encoded on arm64 macOS. One auto
decision repeated a forced layout, yielding 113 distinct streams.
Both Rust and Numba on the original machine and on x86-64 Linux
reproduced all float32 bytes. Indexed reads of the middle and last
planes agreed with the corresponding full decodes. Both machines
used NumPy 2.5.5 for the inverse relative transform. A different
math library could cause a digest failure.

## 8. Interpretation and limits

On the original samples the automatic layout saved 8.5% against always
using a stack and 1.7% against always using independent planes. Its
worst individual selection cost was 20.4%. In this sample, the practical value of selection is that a
single configuration handled both persistent ocean fields and rapidly
changing fluid simulations. The advantage over the better fixed layout
in the aggregate was modest.

Both rounds reuse fields at several tolerances. The native ocean subset
spans just 12 × 12 cells. A broader study should hold out entire regions,
seasons and simulation families, measure variability by independent
trajectory, and compare with domain-specific compressors on identical
chunks. The component experiments test which choices help within
hier2. Testing the same coding model with unrelated predictors would
clarify whether these benefits transfer.

The independent evaluation matched CPU budgets for in-memory calls
and measured peak process memory, plane reads and speed magnitude
error. Cold range reads, kinetic energy budgets and threshold exceedances
remain open. The new families use few windows per source and share
tolerances on the same values. The 3D turbulence samples are from one
trajectory.
