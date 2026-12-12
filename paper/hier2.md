# hier2 for error-bounded compression of scientific grids

*Working draft · 12 December 2026*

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
selecting the smallest valid competitor for each case. All finite
reconstructions met their bounds. In a preliminary CPU measurement the
decoder was 6.8 times slower than default SZ3. The strongest evidence for
use is therefore in storage-sensitive applications with persistent grids.

## 1. Research question

Consider a time sequence of ocean temperatures. A front may appear in
the same place on successive days even when temperatures change. The
departure of a point from a local interpolant can persist across planes.
In a simulation saved at long intervals that departure may become
unpredictable. Can a compressor recognise when a third dimension is useful
by inspecting a small block of the actual field?

[SZ3](https://arxiv.org/abs/2111.02925) established a modular framework for
adaptive predictive compression. [HPEZ](https://arxiv.org/abs/2311.12133)
explores choices of interpolation order, dimension and spline, and
[CliZ](https://sci.utah.edu/~beiwang/topocompression/publications-ext/Liang_IPDPS_2024.pdf)
adapts prediction to climate fields. The question here concerns the
interaction of a specific continuity estimate, adaptive residual coding
and the choice between independent planes and joint prediction. The
experiments isolate the layout decision. They do not establish priority
for individual predictor components.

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

Here $v$ is the reconstruction. The term in brackets carries forward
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
have prior literature. The experiments below use uniform absolute bounds.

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

## 4. Interpretation and limits

The automatic layout saved 8.5% against always using a stack and 1.7%
against always using independent planes. Its worst individual selection
cost was 20.4%. In this sample, the practical value of selection is that a
single configuration handled both persistent ocean fields and rapidly
changing fluid simulations. The advantage over the better fixed layout
in the aggregate was modest.

The 72 cases reuse fields at several tolerances. The native ocean subset
spans just 12 × 12 cells. A broader study should hold out entire regions,
seasons and simulation families, measure variability by independent
trajectory, and compare with domain-specific compressors on identical
chunks. Independent ablations of the continuity estimate, blending and
residual contexts are needed to identify which components account for
the savings. Repeated measurements of speed, peak memory and partial reads,
and tests of derived quantities such as gradients, kinetic energy and
threshold exceedances, would establish the practical trade-offs.
