# hier2 on ocean reanalysis and fluid simulations

The Névé library's automatic layout for **hier2** used fewer bytes than the
smallest competing stream that met the error bound in **68 of 72 cases**.
Across the cases combined it used **6.9% fewer bytes**. The difference was
largest on the ocean grids. Default SZ3 decoded about 6.8 times faster.

These are exploratory results from selected subsets. Each case is one
sample, field and tolerance. Several cases share the same source values.
The counts do not estimate a probability of winning on new datasets.

The [working paper](../paper/hier2.md) describes the algorithm and research question.
The [component experiments](hier2_ablation.md) test which parts of hier2
account for these results and report 60 additional cases.

A [frozen follow-up on four new source families](independent.md)
adds CliZ and MGARD-X, a plane-spacing experiment, matched CPU budgets,
memory measurements and derived speed errors.

## Size and accuracy

| Sample | Smaller than best valid competitor | Total bytes saved | Median saving per case | Smaller layout chosen |
|---|---:|---:|---:|---:|
| GLORYS12, native Grand Bank subset | 6/6 | 23.8% | 26.7% | 6/6 |
| GLORYS12, quarter-degree regridding | 18/18 | 29.2% | 28.1% | 18/18 |
| Turbulent radiative mixing | 34/36 | 11.4% | 15.1% | 31/36 |
| Rayleigh–Bénard convection | 10/12 | 2.5% | 4.0% | 8/12 |
| **Total** | **68/72** | **6.9%** | **19.2%** | **63/72** |

For each case, take the smallest passing output from the five SZ3 settings,
two HPEZ layouts, ZFP and SPERR. Total saving is one minus the sum of hier2
bytes divided by the sum of these minima (17,949,534 versus 19,279,199 bytes).
The median treats every case equally. Convection accounts for 67% of hier2
bytes, which explains the gap between these summaries. Compared with just the
best passing SZ3 per case the total saving was 9.2% (71 wins). Against HPEZ
it was 8.7% (68 wins).

**All four losses were on the first velocity component.** HPEZ beat the
automatic layout by 1.7% and 3.4% of its own size in convection, and 5.0%
and 7.7% in turbulent mixing. The [raw CSV](grids.csv) contains every attempt,
including the failures, timings and per-case quality metrics.

- Every hier2 layout passed the strict pointwise check in all 72 cases.
  The maximum error divided by the requested bound for automatic layout was
  0.999999717. Across its 72 runs, 71,898,312 finite values were checked,
  counting each tolerance separately.
- The 3-D HPEZ runs all passed. The 2-D HPEZ executable exited with SIGTRAP
  on the finest buoyancy run and on the finest deep Grand Bank temperature
  run. Those two configurations have no recorded size. All other HPEZ runs
  passed. ZFP and all SZ3 configurations passed. SPERR exceeded the bound
  in 14 cases, with a worst ratio of 1.00257 rounded up.
- Keeping only cases where **every** competing configuration passed leaves
  54 wins in 56 cases. Accuracy here refers to absolute error. The CSV also
  records RMSE, signed mean error and error in first differences along the
  last axis. Physical budgets and downstream modelling skill remain untested.

## Why layout matters

hier2 interpolates a grid from coarse to fine. For a spatial point it can
also carry forward the value from an earlier plane and adjust it by the
change in spatial interpolation. Recent reconstruction errors determine
the weights of this candidate and the linear and cubic estimates. A range
coder models quantised prediction errors using the scale, axis and local
roughness. Independent planes remove cross-plane prediction and reset the
coding state.

Névé tries both layouts on the whole input up to 131,072 values. For
larger inputs it samples a central block up to 8 × 96 × 96, choosing a stack
on a tie or when the block has no finite values. The choice includes the
length table. On the small inputs the chosen bytes are reused. No dataset
name, field label or manual per-case choice enters the selector.

It picked a stack on every ocean case and separate planes on 31 of 36
turbulent mixing cases. Convection split evenly. Total bytes were 8.5%
below always stacking and 1.7% below always slicing. The selector used
0.46% more bytes than taking the better layout after encoding both fully.
The worst individual penalty was 20.4%. The central block can be
unrepresentative. The comparison covers all layout changes together and
cannot isolate the effect of the continuity predictor alone.

## Throughput and scope

| Implementation | Encode MB/s | Decode MB/s |
|---|---:|---:|
| hier2 automatic, Rust | 59 | 157 |
| hier2 stack, Rust | 64 | 147 |
| hier2 slices, Rust | 67 | 157 |
| SZ3 default | 541 | 1,066 |
| SZ3 independent planes | 422 | 1,234 |
| ZFP | 540 | 777 |

Rates divide total float32 bytes by summed elapsed seconds, using decimal MB.
This was a single warm run on an Apple M5 Max with other tests running. The
in-memory Python calls include mask handling and, for Névé, selection,
encoder verification, array headers, checksums and the decoded-value digest.
The Rust decoder used one thread. HPEZ runs in subprocesses with file I/O
and is excluded from speed comparisons. Repeat in isolation before using
the timings to size a deployment.
The [CPU scaling experiment](grid_speed.md) repeats the middle tolerance
on two architectures with up to eight workers for independent planes.

SZ3 used its default, reversed axes, Lorenzo/regression, interpolation and
independent 2-D configurations. [HPEZ (QoZ 2.0)](https://github.com/szcompressor/QoZ)
used full tuning (`-q 4`) in 3-D and per plane. ZFP used fixed accuracy and
SPERR used the HDF5 filter with an absolute bound. SPERR sizes include its
HDF5 container. All baselines used the same interpolated fill and compressed
missing mask. The comparison charges standalone baseline payloads and mask
bytes, with no extra plane index. hier2 sizes include the full NVA1 envelope.
No outer archive or coordinates are counted. Each comparison checks the
reconstructed mask and finite float32 values against the same float32 input.

## Data and attribution

Generated using E.U. Copernicus Marine Service Information.
[Global Ocean Physics Reanalysis, GLORYS12V1](https://doi.org/10.48670/moi-00021).

- **Native grid.** Gabriel Santiago Gutiérrez-Cárdenas,
  [xrMHW example data](https://doi.org/10.5281/zenodo.22909109). Grand Bank
  slope, 64 daily 12 × 12 planes from 1 September 2023 at approximately
  0.49 and 155.85 m. Temperatures were unpacked from int16 then cast to
  float32. This is a very small spatial sample.
- **Regridded ocean.** [Njord global reanalysis](https://huggingface.co/datasets/deinal/njord-global-reanalysis)
  at 0.25°, 1–8 September 2023, two 128 × 256 regions. The western North
  Atlantic region uses the surface level and the Pacific region uses the
  541 m level. Region and depth vary together. No independent attribution
  to depth is possible. Temperature bounds are 0.1, 0.05 and 0.01 °C on
  both ocean sources. Salinity and eastward velocity use 0.05, 0.01
  and 0.005 in the corresponding field units.
- **The Well, Polymathic AI.** [Turbulent radiative layer](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D)
  test trajectories with cooling times 0.10, 0.56 and 1.00, frames 40–63,
  128 × 384, density, pressure and two velocity components. These differ
  from the initial 0.03 pilot. [Rayleigh–Bénard convection](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard)
  test trajectory 0, Rayleigh number 10¹⁰ and Prandtl number 1, frames
  84–115, 512 × 128, buoyancy, pressure and two velocity components.
  Frame indices start at zero. Bounds were 1%, 0.1% and 0.01% of each
  sampled field's range, applied as absolute tolerances at every point.
  These are engineering test settings. Both datasets are under CC BY 4.0.

## Reproduction

From the Névé repository, with CMake, a C++17 compiler, pkg-config and
libzstd installed, use a fresh working directory for the optional HPEZ build.

```sh
work=$(mktemp -d)
git clone https://github.com/szcompressor/QoZ "$work/QoZ"
git -C "$work/QoZ" checkout a506cb0b1599f810c6f56e75edfdc418f9fd226f
cmake -S "$work/QoZ" -B "$work/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build" --target qoz
uv run --extra encode --extra fast python exp/grid_bench.py \
    "$HOME/.cache/neve/grids" "$work/measurements.csv" \
    --qoz "$work/build/test/qoz" --data convection native ocean physics
```

To recalculate the summary from the checked-in measurements without downloading data, run

```sh
uv run --extra encode python -c 'from exp.grid_bench import summarize; summarize("results/grids.csv")'
```

Omit `--qoz` from the benchmark command to run without HPEZ. The [script](../exp/grid_bench.py)
checks SHA-256 for all inputs, caches roughly 700 MB and reads only the
requested ranges from the convection file. The measurement environment used
Python 3.14.3, NumPy 2.5.5, neve-rs 0.2.0, pysz 1.1.0, zfpy 1.0.1,
hdf5plugin 7.1.0, h5py 3.16.0 and numcodecs 0.17.1.
