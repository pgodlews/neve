# neve

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25108407.svg)](https://doi.org/10.5281/zenodo.25108407)

Névé is a library for error-bounded compression of scientific grids and a
dataset of ERA5 weather fields. Its main algorithm, **hier2**, predicts values
from surrounding points at multiple scales and from changes between planes.
The [array API](#compressing-scientific-arrays) works on local NumPy data.

For ERA5, choose the largest error you can live with for each variable, or a
precision that changes with the value, such as 0.1 K near freezing and 1 K
elsewhere. The benchmark tells you which codec stores it smallest.

Every result is verified by decoding and checking every value against its bound.

The dataset built with it, [`pgodlews/neve-era5`](https://huggingface.co/datasets/pgodlews/neve-era5)
on Hugging Face, holds hourly ERA5 surface weather from 1979 on the full 0.25° grid. In
this repository:

* `neve` (Python): `open_dataset` (xarray), `neve.training` (PyTorch), the reference
  encoder and decoder, and the production pipeline that built the dataset.
* `neve-rs` (Rust, [`rust/`](https://github.com/pgodlews/neve/tree/main/rust)): an encoder and a multi-threaded decoder, byte- and
  bit-identical to the Python ones; `pip install "neve[fast]"`.
* A clean-room C decoder ([`c/neve-decode`](https://github.com/pgodlews/neve/tree/main/c/neve-decode)), and a WebAssembly decoder
  behind the [browser map](https://pgodlews.github.io/neve/map/).
* `neve-mcp`: an MCP server that lets AI assistants answer weather questions from the
  data ([below](#asking-an-ai-assistant-mcp)).
* The file format, byte by byte: [`FORMAT.md`](https://github.com/pgodlews/neve/blob/main/FORMAT.md); what changed: [`CHANGELOG.md`](https://github.com/pgodlews/neve/blob/main/CHANGELOG.md).

## Install

```bash
pip install neve            # reading: open_dataset, neve.training and the decoder
pip install "neve[fast]"    # adds the Rust decoder: same values, multi-threaded
pip install "neve[encode]"  # also the encoder, benchmarks and production tools
```

On PyPI: [`neve`](https://pypi.org/project/neve/) and [`neve-rs`](https://pypi.org/project/neve-rs/).
Python 3.11 to 3.14. On Intel Macs `neve` installs `neve-rs` instead of numba (numba has
no Intel macOS wheels after 0.62.1); `pip install "neve[reference]"` adds numba where it
still installs. Free-threaded CPython builds are not supported by `neve-rs`.

Without the Rust decoder the first read compiles the Python decoders (about a minute,
once); after that they load from cache. With it (`neve-rs`, built from `rust/neve-py`),
`neve` uses it automatically; both give bit-identical values. `NEVE_BACKEND=numba` or
`neve.set_backend("numba")` forces the Python one, `NEVE_BACKEND=rust` requires Rust.

Encoding: the Python encoder (numba kernels) is the reference and the default where
numba is installed. `NEVE_ENCODER=rust` (or `neve.backend.set_encoder("rust")`) encodes
with the Rust encoder in `neve-rs` 0.2 instead; it is the default where numba is missing.
Its blobs are byte-identical, so month manifests hash the same. Before using it, neve
checks that its zstd and Python's produce the same bytes on a fixed set of payloads
(zstd 1.5.7 and 1.6.0 both pass), so it works on Python 3.11 to 3.14.
`NEVE_ENCODE_VERIFY=0` skips the full verifying decode but still decodes one tile in 17
again. Speed and checks are in [`rust/neve-encode`](https://github.com/pgodlews/neve/blob/main/rust/neve-encode/README.md).

## Compressing scientific arrays

See the [hier2 research draft](paper/hier2.md) and
[reproduction guide](paper/README.md) for the compression results,
speed comparisons and limitations.

The experimental array API is available from this checkout. It accepts a
floating-point grid shaped `(Y, X)` or `(T, Y, X)`. The first axis of a stack
can represent time, depth or another ordered dimension. The following example
runs with the local package and needs no dataset downloads.

```python
import numpy as np
import neve

t, y, x = np.ogrid[:12, :128, :256]
field = (np.sin(x / 30 + t / 50) + np.cos(y / 25)).astype("float32")
blob = neve.compress_array(field, eb=0.01)
print(neve.array_info(blob))  # shape, layout, number of blobs
decoded = neve.decompress_array(blob)
assert np.max(np.abs(decoded.astype(float) - field)) <= 0.01
plane = neve.decompress_array(blob, index=3)
```

- The default `layout="auto"` compares hier2 on a stack with hier2 on separate
  slices. Above 131,072 values it samples a central block of up to 8 × 96 × 96
  points. The sample can miss local structure. Use `layout="stack"` to force
  joint prediction or `layout="slices"` to decode individual planes independently.
  The checksum still reads the entire buffer. The [cross-domain benchmark](results/grids.md)
  measures size and speed including selection costs. On [16-bit imaging
  data](results/imaging.md) integer codecs can be smaller at tight bounds.
- For parallel reading, try `layout="balanced"`. This compares a wider
  pair of planes and favours slices within 1% of the sampled stack size.
  The final size can differ by more. The output uses the existing stack
  or slices layout. Both selectors use full trials up to 131,072 values.
  For [spectral cubes](results/spectra.md) start with the default. Two
  adjacent bands can underestimate the value of coding the full stack.
- For 3-D data, `layout="group2"`, `"group4"` and `"group8"` split the
  first axis into independent stacks of that many planes. An indexed read
  decodes one group. These optional formats require an updated array reader.
  To choose the number of groups, use `layout="split2"`, `"split4"` or
  `"split8"`. For example, `"split4"` uses up to four groups of depth
  `ceil(T/4)`. Try it with four Rust workers when you read large volumes
  in full. See [group sizes](results/layout.md) and [group counts](results/split.md)
  for size and read costs.
- Input can be float16, float32 or float64. Output is float32. NaNs stay
  missing. Unachievable tolerances raise an error. To tighten the bound near
  a threshold, use e.g. `eb=0.1, rules=[(25.9, 26.1, 0.01)]`. A `(Y, X)`
  `ebmap` can further tighten the bound by location. A full volume map
  can vary by depth as well. Both options use the
  `varbound` extension of hier2. Values may still cross a threshold.
- The NumPy interface uses the existing encoder and decoder settings. Pass
  `encoder="rust"` to use the optional Rust encoder for float32 input.
  Float64 encoding, rules and maps require the numba implementation.
- For parallel reads and writes, use slices or groups with the Rust backend.
  Both calls accept a positive integer `threads` (default 1), capped by the
  CPU count and number of blobs. Automatic layout can also use these workers
  when it chooses independent planes. Layout trials, stacks, single-plane
  reads and numba calls stay serial. On small grids the extra workers can
  cost more than they save. See the [CPU benchmarks](results/grid_speed.md)
  for the size and speed trade-off.

  ```python
  blob = neve.compress_array(field, eb=0.01, layout="slices", encoder="rust", threads=8)
  decoded = neve.decompress_array(blob, backend="rust", threads=8)
  ```

- Absolute mode stores one array in an experimental [NVA1 envelope](FORMAT.md#17-experimental-array-envelope-nva1).
  Keep coordinates and units separately. Split large arrays into chunks before
  calling. The format supports up to 65,535 points per axis and 2²⁸ total values.
  The underlying predictor assumes periodic columns at width 1440.

### Pointwise relative error

For densities and other quantities spanning several orders of magnitude,
`rtol=0.001` limits each finite value's error to 0.1% of its own
magnitude. Zeros stay zero, nonzero signs are preserved and NaNs stay
missing. The encoder checks the final float32 result against the input.

```python
blob = neve.compress_array(density, rtol=0.001)
decoded = neve.decompress_array(blob)
```

Use a fraction strictly between 0 and 1. This mode rejects infinities,
unattainable precision, and combinations with `eb`, `rules`, `ebmap`,
`lo` or `hi`. It includes a log transform and a verification decode,
so allow extra encoding time and memory. The experimental
[NVR1 envelope](FORMAT.md#18-experimental-relative-array-envelope-nvr1)
requires the updated Python array reader. See [relative results](results/relative.md)
for the Nyx, Athena and ROMS checks.

### Spectral angle limits

For a finite cube shaped `(bands, rows, columns)` with a nonzero spectrum
at each pixel, choose a tolerance in degrees and an absolute cap in band
units. This example uses one 2-D precision map for all bands.

```python
import numpy as np
import neve

cube = np.random.default_rng(0).uniform(10, 1000, (20, 32, 32)).astype("f")
limits = neve.spectral_bounds(cube, degrees=1, cap=128, levels=16)
blob = neve.compress_array(cube, eb=float(limits.max()), ebmap=limits, layout="stack")
restored = neve.decompress_array(blob)
assert np.all(np.abs(restored.astype(float) - cube) <= limits)
```

The tolerance scales with each spectrum's root mean square and is rounded
down to one of 2–255 levels. Apply any calibration before computing the
map and compressing. See the [derivation and three-scene test](results/spectral_angles.md)
for angular and average errors, map sizes and limitations.

A small angular error can still [change a classification](results/spectral_labels.md).
A [separate experiment](results/decision_repair.md) restored selected
bands to preserve two fixed classifiers. The public API enforces the
requested intensity tolerances only.

### Adaptive precision for volumes

For a scalar volume shaped `(Z, Y, X)`, use `layout="stack"` to predict
jointly across all three axes. Set `eb` to the largest permitted absolute
error anywhere. A map can tighten that limit at any voxel. The smallest
applicable bound wins where the global limit, map and value rules overlap.

```python
import numpy as np
import neve

z, y, x = np.ogrid[:32, :64, :64]
volume = np.tanh((np.sqrt((z-16)**2 + (y-32)**2 + (x-32)**2) - 12) / 2)
bounds = neve.surface_bounds(volume, coarse=0.04, fine=0.005, spacing=(1, 1, 1))
bounds[12:20, 26:38, 26:38] = 0.001  # user-defined region
blob = neve.compress_array(volume, eb=0.04, ebmap=bounds, layout="stack")
restored = neve.decompress_array(blob)
assert np.all(np.abs(restored.astype(float) - volume) <= bounds)
```

`surface_change` scores each voxel by the largest absolute difference to
a face neighbour divided by axis spacing. Pass `neighbours=26` to
`surface_change` or `surface_bounds` for all surrounding voxels, including
diagonals weighted by inverse distance. In 2-D, use `neighbours=8`.
The [comparison](results/volumes.md#six-or-26-neighbours-for-precision-selection)
measures the effect on storage and accuracy. This option changes the
precision map only. A [separate experiment](results/cube.md) tests all
26 neighbours for prediction. Both scoring modes ignore pairs
with missing or infinite values. `surface_bounds` applies the fine limit to both sides
of strong changes. Its default threshold is the 90th percentile of positive
scores, rounded up to an observed score, including ties. Set `threshold=`
explicitly for a fixed physical cutoff. For more levels, pass your own
map, for example `np.select([score > 1, score > 0.2], [0.001, 0.005], 0.04)`
with `score = neve.surface_change(volume)`. Each blob supports up to 255
distinct map bounds. Use the full field or include neighbour cells when
scoring chunk boundaries. Noise can also produce large differences.

With this branch's [Rust extension](rust/neve-py/README.md#build), aligned
C-contiguous float32 volumes automatically use a [faster scan](results/volumes.md#faster-precision-maps).
Other arrays and installations without the extension use NumPy.
The scan runs only when choosing precision.

`layout="smallest"` compares full stacks and slices, excluding groups. For mapped data it
also tries a stack with the tightest limit in each column and a stack with
the tightest map limit everywhere. It keeps the shortest complete stream,
at the cost of extra encoding work. The map you supplied may therefore
be replaced by stricter bounds. Keep a separate copy for auditing.

Map encoding needs Numba. Joint voxel maps use experimental E5C1 version 4
inside NVA1. Use this checkout's Python decoder or rebuild the native decoder.
The default Python API falls back to Numba with older Rust wheels.
`layout="slices"` writes version 3 plane blobs. The stored choices suffice
for decompression. They guarantee pointwise error only. See the
[volume experiment](results/volumes.md) for the measured trade-offs.

## Reading the data

The dataset is on Hugging Face as [`pgodlews/neve-era5`](https://huggingface.co/datasets/pgodlews/neve-era5).
`neve.open_dataset` returns an xarray Dataset with ARCO-ERA5's variable names and
coordinates, so code written for ARCO-ERA5 needs only its opening line changed:

```python
import neve

ds = neve.open_dataset(
    "era5",
    profile="standard",                      # compact | standard | fine
    variables=["2m_temperature", "mean_sea_level_pressure"],
    start="2020-01-01",
    end="2020-01-31",                        # inclusive; a date means the whole day
)
warsaw = ds["2m_temperature"].sel(latitude=52.25, longitude=21.0)
ds["2m_temperature"].attrs["error_bound"]    # 0.1: every value is within 0.1 K of ERA5
```

Loading is lazy (dask): only what you compute is downloaded and decoded, one tile
(about 45 x 90 grid points) per variable-month. Optional `lat=(south, north)` and
`lon=(west, east)` boxes (longitude 0-360; may cross 0), `revision=` to pin a version,
`root=` to read a local copy. `neve.profiles()` lists each profile's error bounds.

Final ERA5 runs about 2-3 months behind real time. The months after it are published
from ECMWF's provisional ERA5T (about 5 days behind) under `era5t/`, and replaced by
final ERA5 when it arrives. They are read only when asked for:

```python
ds = neve.open_dataset("era5", variables=["t2m"], start="2026-11-01", end="2026-12-05",
                       provisional=True)
ds["product"]                                # "era5" or "era5t" for every hour
ds.attrs["era5t_time_range"]                 # e.g. "2026-09-01T00 .. 2026-12-05T23"
```

To look at the data without installing anything, the [map](https://pgodlews.github.io/neve/map/)
shows any published day on OpenStreetMap, decoded in the browser straight from Hugging Face
(source in `web/map/`).

## Asking an AI assistant (MCP)

`neve-mcp` is an [MCP](https://modelcontextprotocol.io) server (stdio) that lets an assistant
such as Claude answer weather questions from the dataset: time series at a place, maps,
animations, storm tracks, climatologies and anomalies. Every result says what it cost:
bytes and requests to Hugging Face, wall time and decode time.

```bash
pip install "neve[mcp]"                        # includes the Rust decoder
claude mcp add neve-era5 -- uvx --from "neve[mcp]" neve-mcp      # Claude Code
```

or in a project's `.mcp.json` (Claude Code) or `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "neve-era5": {
      "command": "uvx",
      "args": ["--from", "neve[mcp]", "neve-mcp"],
      "env": {"NEVE_MCP_OUT": "/path/for/pictures"}
    }
  }
}
```

From a checkout, use `"command": "uv", "args": ["run", "--project", "/path/to/neve",
"--extra", "mcp", "neve-mcp"]`.

| Tool | What it returns |
|---|---|
| `list_coverage` | published months, variables per profile, units, error bounds |
| `timeseries(var, lat, lon, start, end, profile, step)` | values at the nearest grid point, ± bound, chart, CSV |
| `field_map(var, time, bbox, profile)` | PNG of one hour over a box |
| `animate(var, start, end, bbox, profile, step)` | GIF (or MP4) and a 6-frame strip; step hourly, 3h, daily, daily_mean or monthly |
| `storm_track(start, end, bbox)` | hourly `msl` minimum and nearby max `i10fg`: table, pressure curve, track map |
| `climatology` / `anomaly(var, period, reference_years, bbox or point)` | same calendar window over reference years, and how unusual the period was; cached on disk |

`timeseries`, `field_map`, `animate`, `storm_track` and `anomaly` take `provisional=true` to
read recent months that exist only as provisional ERA5T; such results are labelled, and
`list_coverage` gives the provisional range.

`bbox` is `[west, south, east, north]`. Pictures, animations and CSVs go to `NEVE_MCP_OUT`
(default `~/.cache/neve-mcp/out`), climatologies to `NEVE_MCP_CACHE`; `NEVE_ROOT` reads a
local copy instead of Hugging Face. The limits (ERA5 is a 0.25° reanalysis: hurricane cores
too weak, no tornadoes; SST is a daily analysis) are in the tool descriptions and results.

The agent skill in [`skills/neve-era5/`](https://github.com/pgodlews/neve/blob/main/skills/neve-era5/SKILL.md) tells an assistant
how to use the tools; copy it to `~/.claude/skills/` (or a project's `.claude/skills/`).
Worked examples with their measured costs (Katrina, the Gulf Stream, the 2003 heatwave, the
1987 Great Storm, an atmospheric river, a North Sea calm, a tornado outbreak, El Niño
1997-98) are in [`examples/README.md`](https://github.com/pgodlews/neve/blob/main/examples/README.md).

## Training

`neve.training` serves the dataset as shuffled training samples, for PyTorch or for
NumPy and JAX:

```python
import torch
from neve.training import NeveDataset

ds = NeveDataset(
    variables=["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
               "mean_sea_level_pressure"],
    profile="standard",
    start="1979-01-01", end="1989-12-31",
    patch=(128, 256),             # random 128 x 256 patches; leave out for the whole globe
    normalize=True,               # (x - mean) / std; the stats are computed once and saved
    cache_dir="/data/neve-cache", # month files are downloaded here when first needed
)
loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4)
for epoch in range(10):
    ds.set_epoch(epoch)           # a new shuffle and new patch positions
    for x in loader:              # x: (8, 4, 128, 256) float32
        ...
```

* A sample is one hour, shaped (variables, latitude, longitude), channels in the order
  given. `window=W` gives W consecutive hours instead: (time, variables, lat, lon).
* A stored blob holds one tile for a whole day, so decoding one hour costs as much as
  decoding 24. The loader therefore decodes whole days, only the tiles a patch or box
  needs, and uses every hour it decoded. Days are shuffled each epoch; hours are mixed
  in a shuffle buffer; the next day is decoded in the background.
* Every sample appears exactly once per epoch, across DataLoader workers and
  distributed ranks (`rank`, `world_size`; by default from `torch.distributed`).
* Precision: `ds.error_bounds` and `ds.units` say how close to ERA5 each variable is
  (0.1 K for temperature in "standard"); with `normalize=True`,
  `ds.error_bounds_normalized` gives the same in normalised units.
* Other options: `lat=`/`lon=` boxes, `hours_of_day=[0, 6, 12, 18]`, `fill_nan=0.0`
  (sea surface temperature and waves are NaN over land), `stats=` your own mean/std,
  `meta=True` for each sample's time and position, `root=` a local copy.
* Without PyTorch, `NeveStream` takes the same arguments and yields NumPy arrays:
  `for x in NeveStream(...).batches(8): ...` (pass `x` to `jax.numpy.asarray`).

Measured speed, in samples per second (`exp/bench_training.py`): Apple M5 Max, 18 cores,
standard profile, the 15 variables published so far, January-February 1979, files on
local disk and already in memory, shuffling on, while other jobs used 1-3 cores:

| Samples | Rust, 1 process | Rust, 4 workers | numba, 1 process | numba, 4 workers | numba, 16 workers |
|---|---|---|---|---|---|
| whole globe, 15 x 721 x 1440 | 42 (2.6 GB/s) | 34 | 2.2 | 8.7 | not run |
| 128 x 256 patches | 730 | 680 | 37 | 107 | 390 |

"Workers" are DataLoader worker processes (batches of 8). The Rust decoder already uses
every core from one process, so extra workers do not help it; the numba decoder needs
them. Reading files that are not yet in memory is slower: a first pass from an external
SSD gave about 130 patches per second. At about 40 whole-globe hours a second, an epoch
over 30 years takes about two hours; if that is too slow for your model, decode once to
local float16 files and train from those.

### Google Colab training recipes

Self-contained notebooks in [`notebooks/`](https://github.com/pgodlews/neve/tree/main/notebooks)
run out of the box on free Google Colab runtimes (CPU micro recipes in ~3–5 min on `compact`
with no GPU needed; T4 GPU recipes in ~2–17 min, with knobs to scale up to L4/A100),
autosave checkpoints and plots to Google Drive, and automatically release the Colab runtime when
finished:

| Recipe | Runtime | Model & task | Open in Colab |
|---|---|---|---|
| [00 — CPU micro forecaster](https://github.com/pgodlews/neve/blob/main/notebooks/00_cpu_micro_forecaster.ipynb) | **CPU** (~5 min) | Tiny 2D U-Net on `compact` ERA5 (~200 MB), 6 h forecast over UK & Central Europe | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/00_cpu_micro_forecaster.ipynb) |
| [01 — Weather forecasting](https://github.com/pgodlews/neve/blob/main/notebooks/01_weather_forecasting.ipynb) | T4 GPU | 2D Residual U-Net, 6 h forecast & 48 h autoregressive rollout (`window=2`, `lon` wraparound) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/01_weather_forecasting.ipynb) |
| [02 — Spatial super-resolution](https://github.com/pgodlews/neve/blob/main/notebooks/02_super_resolution.ipynb) | T4 GPU | EDSR PixelShuffle CNN, 1.0° → 0.25° global random patches (`patch=(128, 256)`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/02_super_resolution.ipynb) |
| [03 — Renewable energy forecasting](https://github.com/pgodlews/neve/blob/main/notebooks/03_renewable_energy_forecasting.ipynb) | T4 GPU | Multi-horizon U-Net for 100 m wind power & solar (`ssrd >= 0`) over the North Sea | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/03_renewable_energy_forecasting.ipynb) |
| [04 — Extreme weather nowcasting](https://github.com/pgodlews/neve/blob/main/notebooks/04_extreme_weather_nowcasting.ipynb) | T4 GPU | Tail-weighted U-Net for 3 h wind gusts & pressure (`tiers={"msl": 4}`, `fill_nan=0.0`, Storm Ciarán) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/04_extreme_weather_nowcasting.ipynb) |
| [05 — PyTorch & JAX/Optax quickstart](https://github.com/pgodlews/neve/blob/main/notebooks/05_pytorch_jax_quickstart.ipynb) | T4 GPU | Data slicing cookbook, Colab throughput benchmark, minimal PyTorch & JAX/Optax loops | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/05_pytorch_jax_quickstart.ipynb) |
| [06 — CPU city weather & rain](https://github.com/pgodlews/neve/blob/main/notebooks/06_cpu_city_rain_forecaster.ipynb) | **CPU** (~3 min) | 1D-CNN on 18 months of Warsaw weather & wet/dry rain (`open_dataset` range reads, `compact`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/06_cpu_city_rain_forecaster.ipynb) |

## Layout

| Path | What it is |
|---|---|
| `src/fetch_week.py` | Downloads a run of consecutive hours of 18 global surface variables from Google's public ARCO-ERA5 store (anonymous, no account), one float32 `.npy` per variable. |
| `src/neve/tiers.py` | The menu: five error tiers per variable (e.g. temperature 1, 0.5, 0.1, 0.05, 0.01 K), and physical limits (rain ≥ 0, cloud 0–1). |
| `src/neve/codecs.py` | Wrappers giving every codec the same interface, plus shared missing-value masks. Existing codecs: zstd, pcodec, bit rounding, SZ3, ZFP, SPERR. |
| `src/neve/ctx.py` | Our first codec: quantise, blend several predictors (previous hour, neighbours, how neighbours changed) by their recent errors, adaptive range coder. |
| `src/neve/ctx3.py` | Same predictors, but quantises the prediction error (SZ-style) and keeps physical limits. Best at the finest tier. |
| `src/neve/hier.py` | Hierarchical interpolation over hour, latitude and longitude (coarse grid first, then fill in between) with our context-modelled coder. |
| `src/neve/hier2.py` | `hier` plus a continuity candidate: each new point is also predicted from the same point an hour (or level-step) earlier, moved by how its neighbours changed. The best codec overall. |
| `src/neve/varbound.py` | `hier2` with a value-dependent bound: rules like "0.1 K between 269.15 and 277.15 K, 1 K elsewhere", guaranteed point by point. |
| `src/neve/safe.py` | **Use this.** The container for our codecs: input checks, exact storage of extreme values, float32 margin, stored masks and bound maps, header with checksum. The raw codec modules assume clean input. |
| `src/neve/wetdry.py` | Rain encoding that keeps the rain total: a wet/dry map plus one correction value per tile (see "Rain totals" below). |
| `src/neve/regions.py` | Box, circle/ellipse and polygon masks on the grid, for precision by place. |
| `src/neve/bench.py` | Runs codecs × tiers over 24-hour chunks in parallel, verifies, writes one CSV per (variable, day). |
| `src/neve/report.py` | Turns the CSVs into the pick-and-mix tables in `REPORT.md`. |
| `src/neve/dataset.py`, `pack.py` | Reading: `open_dataset` and month packs. |
| `src/neve/training.py` | Training data: `NeveDataset` (PyTorch) and `NeveStream` (NumPy). |
| `notebooks/` | Google Colab training recipes (PyTorch & JAX/Optax, with Google Drive autosave and auto-shutdown). |
| `src/neve/backend.py` | Chooses the decoder (Rust when installed, else numba) and the encoder (numba unless `NEVE_ENCODER=rust`). |
| `src/neve/rust_encode.py` | The Rust encoder behind the Python encoder's calls; byte-identical blobs. |
| `src/neve/mcp/` | The MCP server `neve-mcp`: tools, cost meter, pictures (`neve[mcp]`). |
| `src/neve/era5t.py`, `refresh.py` | Provisional ERA5T: upstream's dates, and the hourly job that keeps `era5t/` current and promotes months to final (`cloud/neve-refresh.*`). |
| `skills/neve-era5/` | Agent skill for the MCP tools; `examples/` has measured example runs. |
| `rust/neve-decode` | Independent Rust decoder, bit-exact with Python (see its README). |
| `rust/neve-encode` | Rust encoder, byte-identical with the Python/numba encoder; shares the decoder's traversal (see its README). |
| `rust/neve-py` | Python bindings to both (`neve_rs`, the `fast` extra). |
| `rust/neve-wasm` | The same decoder compiled to WebAssembly for browsers. |
| `web/map/` | The browser map: range reads from Hugging Face, decoding in Web Workers. |
| `exp/` | Experiments: A/B scripts, EOF ("vectors") test, banded-precision test. |

## Running

Data goes in `$NEVE_DATA` (default `./data`); a week of 18 variables is 12.6 GB.

```bash
export NEVE_DATA=$PWD/data
D=$NEVE_DATA/week-2025-01-20
uv run python src/fetch_week.py $D 2025-01-20T00 168
cd src && uv run --project .. python -m neve.bench $D ../results/run --workers 14
uv run --project .. python -m neve.report ../REPORT.md ../results/run
```

Keeping the published dataset current (on the build host; see DESIGN.md, "Provisional
ERA5T"):

```bash
uv run --extra encode python -m neve.refresh --work /data/refresh --dry-run      # what it would do
uv run --extra encode python -m neve.refresh --work /data/refresh --backfill     # first run
# then hourly: cloud/neve-refresh.timer, or cron:
# 17 * * * * cd /opt/neve && uv run --extra encode python -m neve.refresh --work /data/refresh --token-file /etc/neve/hf-token >> /data/refresh/refresh.log 2>&1
```

## Why chunks of 24 hours

Each day is coded on its own, so one day can be downloaded and decoded without
the rest. Codecs that use continuity (`ctx`, `hier2`, 3-D SZ3) use it only
within the day.

## Guarantees

Through `safe.compress` / `safe.decompress`:

* Error bound: `|decoded float32 - original| <= bound` at every valid point,
  exactly (`strict=True`, the default). With `strict=False` float32 rounding may
  add up to half a float32 step; it saves nothing measurable.
* `compress` decodes its own output and stores any point that misses its bound
  exactly, so the bound holds by construction (the float32 margin makes this
  rare: reconstructions just above a power of two, where the float32 step doubles).
* A bound finer than float32 can represent at the data's magnitude is refused
  with an error rather than silently missed. So are non-finite or non-positive
  bounds, NaN in a bound map, unordered rules, empty arrays and exceptional values
  float32 cannot carry within their bound.
* Missing values are restored exactly; infinities, fill values and anything
  beyond 2^40 × the bound are stored exactly as exceptions.
* Rain, snow, radiation, CAPE, gusts and waves never decode below 0 and cloud
  cover never above 1, with every method. Source values outside a limit by less
  than the bound are clamped to it; larger excursions are stored exactly, so every
  other point keeps the limit. A tile that fits one value near a limit stores the
  limit itself (a dry tile decodes as exactly 0, not as drizzle).
* Documented trade-off: dry points nearly always decode as exactly zero, but a
  small share (0.001 % at 1 mm, 0.4 % at 0.01 mm) decode as a trace of rain,
  within the bound.
* Documented trade-off: rain totals. See "Rain totals" below; the published
  profiles store rain with the wet/dry map for this reason.
* ERA5 itself holds tiny negatives from its own packing: dry rain stored as
  -1.9e-9 m on some days, night-time sunlight down to -0.25 J/m2, CAPE down to
  -0.00024 J/kg. They are far inside every bound and decode as exactly 0. A
  negative larger than the bound would be kept exactly; none was seen.
* Corruption or a mismatched blob raises an error (CRC32), never decodes
  silently wrong.

Cross-machine determinism, measured: a full month (January 1979, 18 variables,
tier 2) built on x86-64 (Python 3.13) and on Apple arm64 (Python 3.14), both numba
0.68.1, gave byte-identical files; so did January 2025 in the final blob format. Other numba/LLVM versions are untested, so the
production build pins them and cross-checks 5 % of months on a second machine.
Sizes so far come from one January week plus two trial months.

## Rain totals, and the wet/dry option

Every decoded rain value is within the bound, but the errors do not cancel. In any
hour ERA5 has light drizzle over huge areas; under a bound of 0.1 mm a cell with
0.04 mm may decode as exactly 0, and nothing can balance it from below, because rain
never decodes negative. Summed over the globe, coarse tiers lose rain:

| Rain encoding | Bits per value | Global rain total (4 days) | Cells that flip wet/dry |
|---|---|---|---|
| plain, tier 0 (1 mm) | 0.06 | -36 to -41 % | 64 M |
| plain, tier 2 (0.1 mm) | 0.36 | -5.4 to -6.0 % | 48 M |
| plain, tier 4 (0.01 mm) | 1.27 | -0.19 to -0.27 % | 21 M |
| wet/dry, tier 0 | 0.31 | -0.07 to -0.19 % | 0 |
| wet/dry, tier 2 | 0.61 | -0.007 to -0.016 % | 0 |
| wet/dry, tier 4 | 1.51 | -0.0002 to +0.002 % | 0 |

Measured on 1980-01-15, 2000-04-15, 2015-07-15 and 2024-10-15, whole globe, 24
hours each, production 16 x 16 tiles (`exp/wetdry_measure.py`). Totals are
area-weighted. Every row kept its bound at every point, and no row decoded a
negative value.

* **Plain coarse tiers** are fine when you do not add rain up: "is it raining hard
  here now", rain/no-rain classes, maps. They are not for water budgets, catchment or
  climate totals, or training on rain climatology.
* **The published profiles store rain with the wet/dry map**: tier 2 in compact
  and standard, tier 4 in fine.
* **`wetdry.py`** stores which cells are wet, so dry cells decode
  exactly dry and wet cells never decode dry: rain occurrence matches ERA5 exactly.
  Wet cells that still decode as 0 get one per-tile value that gives back the tile's
  missing rain, kept within the bound. The map costs about 0.13 bits per value with the context coder
  production uses (`ctxmask.py`; 0.25 with packbits and zstd). ERA5
  stores dry as 0 on some days and as -1.9e-9 m (a packing offset) on others; both
  count as dry.

## Citing

Cite the software through its Zenodo DOI,
[10.5281/zenodo.25108407](https://doi.org/10.5281/zenodo.25108407), which always
resolves to the latest version (each release also has its own DOI on Zenodo).
`CITATION.cff` has the full entry; GitHub shows it under "Cite this repository".
If you use the Névé ERA5 dataset, please also cite ERA5 (Hersbach et al., 2020).
