# hier2 for error-bounded compression of scientific grids

*Working draft · 13 December 2026*

## Abstract

A stack of spatial fields can be compressed jointly or as independent
planes. Joint prediction can exploit persistent detail, but the same
traversal can increase the cost of encoding rapidly evolving fields. We
study this choice for hier2, a hierarchical predictive algorithm implemented
in the Névé library. At each scale, hier2 combines spatial interpolation with
an estimate of how a point changed relative to its neighbours. A binary
range coder models the resulting residuals using local roughness and
predictor disagreement. To select a layout, we compare trial encodings on
a contiguous sample. Across 72 combinations of field, sample and absolute
error tolerance from ocean reanalysis and fluid simulations, this procedure
chose the smaller layout in 63 cases and used 0.46% more bytes in aggregate
than an exhaustive choice. It used 6.9% fewer bytes in aggregate than
selecting the smallest valid competitor for each case. A follow-up on
60 cases from separate windows of the ocean and mixing data found a 14.5%
aggregate reduction. On four new source families, a frozen evaluation
including MGARD-X and CliZ v2 found 7.59% savings across 48 cases.
A fixed joint layout was slightly smaller on that set. Removing continuity increased
ocean bytes by 22.7% in that follow-up. Removing local roughness from
the coding model increased mixing bytes by 18.7% with identical
reconstructions. On four 16-bit imaging fields, hier2 lost all four
comparisons at a one-unit error bound and won six of eight at looser
bounds. On three imaging spectroscopy scenes it saved 8.5% overall
against the smallest passing general-purpose controls, with a similar
dependence on tolerance. A dedicated CCSDS 123 implementation with
hybrid entropy coding used 13.6% fewer bytes than hier2 on those scenes.
All hier2 reconstructions met their bounds. Serial
decoding was slower than default SZ3. On a 24-field subset, eight
CPU workers roughly doubled decode throughput with automatic selection
and increased it 5.3–6.6 times with independent planes.

## 1. Research question

Consider a time sequence of ocean temperatures. A front may appear in
the same place on successive days even when temperatures change. The
departure of a point from a local interpolant can persist across planes.
In a simulation saved at long intervals that departure may become
unpredictable. Can a compressor recognise when a third dimension is useful
by inspecting a small block of the actual field?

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
using 6,124,839 bytes versus 7,159,743. Eleven SPERR outputs exceeded their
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
gain leaves a substantial serial throughput gap to SZ3.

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

## 8. Interpretation and limits

On the original samples the automatic layout saved 8.5% against always
using a stack and 1.7% against always using independent planes. Its worst individual selection
cost was 20.4%. In this sample, the practical value of selection is that a
single configuration handled both persistent ocean fields and rapidly
changing fluid simulations. The advantage over the better fixed layout
in the aggregate was modest.

Both rounds reuse fields at several tolerances. The native ocean subset
spans just 12 × 12 cells. A broader study should hold out entire regions,
seasons and simulation families, measure variability by independent
trajectory, and compare with domain-specific compressors on identical
chunks. The component experiments test which choices help within
hier2. Testing the same coding model with unrelated predictors would
clarify whether these benefits transfer. The independent evaluation matched CPU budgets for in-memory
calls and measured peak process memory, plane reads and speed magnitude
error. Cold range reads, kinetic energy budgets and threshold exceedances
remain open. The new families use few windows per source and share
tolerances on the same values. The 3D turbulence samples are from one
trajectory.
