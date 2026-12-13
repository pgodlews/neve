---
license: cc-by-4.0
pretty_name: "Névé ERA5: hourly global surface weather, 1979-present, error-bounded"
tags:
  - era5
  - reanalysis
  - weather
  - climate
  - copernicus
  - ecmwf
  - geospatial
  - compression
  - error-bounded
viewer: false
---

# Névé ERA5

**Hourly global surface weather from ERA5, 1979 to the present, on the full 0.25° grid,
compressed with a guaranteed error bound at every point and hour.** 18 surface variables,
three precision profiles (compact, standard, fine), from about 0.25 TB to 2.5 TB for the
whole record instead of tens of terabytes.

> **Status (12 December 2026): version 1, upload in progress.** Published so far: 15 of the
> 18 variables in the standard and fine profiles, month by month from January 1979 (1979 to
> 2014 complete and most of 2015 to 2017 at the time of writing; the rest of the record, to August 2026,
> follows over the next days). Still to come: rain (`tp`), surface pressure (`sp`) and cloud cover (`tcc`),
> and the compact profile. A month appears only once every one of its files has been built,
> decoded and checked; published files do not change within version 1 (see "Provenance and
> versioning").

A *névé* is snow that has been compressed but has not yet turned to ice: smaller, still
recognisably snow, not the original. That is what this dataset is: not lossless, but never
further from ERA5 than it says.

- **Code, decoders and format:** [github.com/pgodlews/neve](https://github.com/pgodlews/neve)
  (MIT). Install from PyPI: [`neve`](https://pypi.org/project/neve/) (`pip install "neve[fast]"`,
  which adds the Rust decoder [`neve-rs`](https://pypi.org/project/neve-rs/)). The repository also
  has a clean-room C decoder and the file format specification.
- **See it first:** the [map](https://pgodlews.github.io/neve/map/) shows any published day,
  decoded in your browser straight from this repository.
- **Software DOI:** [10.5281/zenodo.25108407](https://doi.org/10.5281/zenodo.25108407). The
  dataset gets its own DOI when version 1 is complete.

## What is in it

| | |
|---|---|
| Source | ERA5 hourly single levels (ECMWF / Copernicus Climate Change Service), read from Google's ARCO-ERA5 store |
| Grid | 0.25° regular latitude-longitude, 721 x 1440, 90° N to 90° S, 0° to 359.75° E |
| Time | hourly, from 1979-01-01; the record runs to August 2026, later months will be added as ERA5 is released |
| Variables | 18 surface variables, listed below |
| Format | month files (one variable, one precision, one month), read tile by tile; see "Reading" |

Why 1979: it is the start of the modern satellite era, when ERA5 assimilates enough
observations to be consistent over time. ERA5 from 1940 exists but is less constrained;
it may be added later as a separate, flagged set.

## Profiles and error bounds

Every decoded value is within the stated bound of the ERA5 value, at every grid point and
every hour, exactly (no extra allowance for float32 rounding). Each profile picks one
precision tier per variable; files are shared between profiles, and you can also mix
tiers yourself (say, temperature from fine and wind from compact).

| Variable | ERA5 name | compact | standard | fine |
|---|---|---|---|---|
| `t2m` | 2m_temperature | ±1 K | ±0.1 K | ±0.01 K |
| `d2m` | 2m_dewpoint_temperature | ±1 K | ±0.1 K | ±0.01 K |
| `skt` | skin_temperature | ±1 K | ±0.1 K | ±0.01 K |
| `sst` | sea_surface_temperature | ±0.1 K | ±0.01 K | ±0.01 K |
| `u10` | 10m_u_component_of_wind | ±1 m/s | ±0.1 m/s | ±0.01 m/s |
| `v10` | 10m_v_component_of_wind | ±1 m/s | ±0.1 m/s | ±0.01 m/s |
| `u100` | 100m_u_component_of_wind | ±1 m/s | ±0.1 m/s | ±0.01 m/s |
| `v100` | 100m_v_component_of_wind | ±1 m/s | ±0.1 m/s | ±0.01 m/s |
| `i10fg` | instantaneous_10m_wind_gust | ±1 m/s | ±0.1 m/s | ±0.01 m/s |
| `msl` | mean_sea_level_pressure | ±1 hPa | ±0.05 hPa | ±0.01 hPa |
| `sp` | surface_pressure | ±1 hPa | ±0.05 hPa | ±0.01 hPa |
| `tcc` | total_cloud_cover | ±0.1 | ±0.01 | ±0.001 |
| `tp` | total_precipitation (hourly) | ±0.1 mm | ±0.1 mm | ±0.01 mm |
| `sd` | snow_depth | ±1 mm w.e. | ±0.1 mm w.e. | ±0.01 mm w.e. |
| `tcwv` | total_column_water_vapour | ±1 kg/m² | ±0.1 kg/m² | ±0.01 kg/m² |
| `ssrd` | surface_solar_radiation_downwards (hourly mean) | ±10 W/m² | ±1 W/m² | ±0.1 W/m² |
| `cape` | convective_available_potential_energy | ±50 J/kg | ±10 J/kg | ±1 J/kg |
| `swh` | significant_height_of_combined_wind_waves_and_swell | ±0.1 m | ±0.05 m | ±0.01 m |

| Profile | Per year, 15 variables (measured) | Per year, all 18 (estimated) | 1979-2026, all 18 | Good for |
|---|---|---|---|---|
| compact | not built yet | about 5 GB | about 0.25 TB | maps, dashboards, small devices, quick-look climatology, ML prototyping |
| standard | 16.5 GB | about 21 GB | about 1.0 TB | most research and ML training |
| fine | 44.4 GB | about 54 GB | about 2.5 TB | when you need values close to ERA5 as distributed |

Measured sizes are the published files for 1980 and 1990 (they agree within 1 %). Estimates
for all 18 variables, and for compact, scale up January 2025. For scale,
ERA5's own ensemble spread for 2 m temperature is typically about 0.3 K: the standard
bound (0.1 K) is well inside the uncertainty of ERA5 itself.

## Guarantees and honest trade-offs

* **Bound.** `|decoded - ERA5| <= bound` at every point and hour. The encoder decodes its
  own output and stores any value that would miss exactly, so this holds by construction,
  and every value in this repository was checked when it was built.
* **Physical limits.** Rain, snow, sunlight, CAPE, gusts and waves never decode below 0,
  and cloud cover never above 1. ERA5 itself contains tiny negative values from its own
  packing (dry rain stored as -1.9e-9 m on some days, night-time sunlight down to
  -0.25 J/m², CAPE down to -0.00024 J/kg); they are far inside every bound and decode as
  exactly 0.
* **Rain keeps its totals and its wet/dry pattern.** Plain error-bounded coding loses rain:
  drizzle below the bound rounds to 0 and nothing balances it from below (about 6 % of the
  global total at ±0.1 mm). Névé stores rain with a wet/dry map: dry cells decode exactly
  dry, wet cells never decode dry, and the global rain total stays within about 0.02 % of
  ERA5 at ±0.1 mm (four test days, 1980 to 2024).
* **Same bits everywhere.** Decoding gives bit-identical values on every machine we
  tested (Apple arm64, Intel and AMD x86-64, NVIDIA Jetson arm64), and each tile carries
  a checksum of its decoded values: a mismatch is an error, never silently different data.
* **Decoding speed.** Files are small because the decoder works hard: a whole-globe day
  of one variable takes about 1 s on one Apple M5 Max core and 4-5 s on a Jetson Orin, while
  regional reads take a fraction of a second. The Rust decoder (`neve[fast]`) uses every
  core: about 40 whole-globe hours of 15 variables per second on an 18-core Apple M5
  Max (2.6 GB/s of float32), or 700 random 128 x 256 patches. See "Training" below.
* **Recent days are provisional.** ERA5's first release of recent days (ERA5T) is
  replaced by final ERA5 about two to three months later; those files will change once.

## Compared with other options

One day of 2 m temperature (2024-10-15), bits per value, at the standard bound (±0.1 K)
unless lossless:

| Storage | Bits per value | Keeps a per-point bound |
|---|---|---|
| float32 (as in ARCO-ERA5 before compression) | 32 | lossless |
| Blosc-LZ4 (ARCO-ERA5's codec) | 18.0 | lossless |
| pcodec | 12.2 | lossless |
| ZFP, fixed accuracy | 6.4 | yes |
| Open-Meteo format | 2.4 | yes |
| SZ3 (best of five settings) | 1.4 | yes, but rain and cloud leave their physical range |
| **Névé (standard)** | **1.1** | **yes, and physical limits hold** |

Neural compression (CRA5, on Hugging Face) is about 0.07 bits per value for 268 channels,
but has no per-point bound: on four test hours (1980-2024) its 2 m temperature error
reached 12.6 to 17.0 K, with a root-mean-square error of about 1.1 K.

### What you download: hourly vs 6-hourly

The smallest piece you can fetch is one tile (1/256 of the globe) for one day. The 24 hours
of a tile-day are compressed together, each hour predicted from the others, and that is
much of where the compression comes from. So reading every 6th hour downloads the same as
reading every hour, while GRIB and ARCO-ERA5 can fetch single hours. One variable for one
year (2 m temperature, 1980):

| Source | Every hour | Every 6 hours |
|---|---|---|
| ERA5 as GRIB (16 bits per value, as the Copernicus download service delivers it) | about 18 GB | about 3.0 GB |
| ARCO-ERA5 (Blosc-LZ4, about 18 bits per value) | about 20 GB | about 3.4 GB |
| **Névé standard** | **1.2 GB** | **1.2 GB** |
| Névé fine | 3.7 GB | 3.7 GB |

Névé sizes are the published files; GRIB and ARCO-ERA5 sizes are computed from their bits
per value. For hourly training, standard downloads about 15 times less than GRIB and fine
about 5 times less. For 6-hourly training standard still downloads about 2.5 times less,
but fine downloads slightly more than GRIB: pick fine for its precision, not for size.

## Reading

```python
import neve                     # pip install "neve[fast]"

ds = neve.open_dataset(
    "era5",
    profile="standard",         # standard | fine (compact: coming)
    variables=["2m_temperature", "mean_sea_level_pressure"],
    start="2020-01-01",
    end="2020-01-31",           # inclusive; a date means the whole day
)
warsaw = ds["2m_temperature"].sel(latitude=52.25, longitude=21.0)
```

You get an xarray Dataset with ARCO-ERA5's variable names and coordinates (`time`,
`latitude` 90 to -90, `longitude` 0 to 359.75), units, and each variable's guarantee in
`attrs["error_bound"]`. Loading is lazy: only the tiles your computation touches are
downloaded and decoded, so a 40-year point series or a regional box stays quick.
Options: `lat=(south, north)`, `lon=(west, east)` (may cross 0), `revision=` to pin a
version.

Files: `tier{N}/{variable}/{YYYY}/{YYYY-MM}.e5c`, one per variable, precision tier and
month, plus `manifests/{YYYY}/{YYYY-MM}.json`. Tier numbers are 0 (coarsest) to 4
(finest); the profile table above says which tier each profile uses. The byte layout
is specified in FORMAT.md in the code repository.

## Training

```python
import torch
from neve.training import NeveDataset    # pip install "neve[fast]" torch

ds = NeveDataset(
    variables=["2m_temperature", "10m_u_component_of_wind", "mean_sea_level_pressure"],
    profile="standard",
    start="1979-01-01", end="1989-12-31",
    patch=(128, 256),                     # random patches; leave out for the whole globe
    normalize=True,                       # (x - mean) / std, stats computed once and saved
    cache_dir="/data/neve-cache",         # month files are downloaded here when needed
)
loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4)
for epoch in range(10):
    ds.set_epoch(epoch)
    for x in loader:                      # (8, 3, 128, 256) float32
        ...
```

Each sample is one hour, (variables, latitude, longitude); `window=W` gives W hours. A
stored file block holds one tile for a whole day, so the loader decodes whole days (only
the tiles it needs) and uses every hour of them, shuffling days per epoch and hours in a
buffer. Every sample appears once per epoch across workers and GPUs.
`ds.error_bounds` says how close each variable is to ERA5. Without PyTorch,
`neve.training.NeveStream` gives the same samples as NumPy arrays (for JAX and others).

### Google Colab training recipes

Ready-to-run notebooks (CPU micro recipes on `compact` + T4 GPU recipes, all with Google
Drive autosave and automatic runtime shutdown):

| Recipe | Runtime | Model & task | Open in Colab |
|---|---|---|---|
| [00 — CPU micro forecaster](https://github.com/pgodlews/neve/blob/main/notebooks/00_cpu_micro_forecaster.ipynb) | **CPU** (~5 min) | Tiny 2D U-Net on `compact` ERA5 (~200 MB), 6 h forecast over UK & Central Europe | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/00_cpu_micro_forecaster.ipynb) |
| [01 — Weather forecasting](https://github.com/pgodlews/neve/blob/main/notebooks/01_weather_forecasting.ipynb) | T4 GPU | 2D Residual U-Net, 6 h forecast & 48 h autoregressive rollout | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/01_weather_forecasting.ipynb) |
| [02 — Spatial super-resolution](https://github.com/pgodlews/neve/blob/main/notebooks/02_super_resolution.ipynb) | T4 GPU | EDSR PixelShuffle CNN, 1.0° → 0.25° global random patches | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/02_super_resolution.ipynb) |
| [03 — Renewable energy forecasting](https://github.com/pgodlews/neve/blob/main/notebooks/03_renewable_energy_forecasting.ipynb) | T4 GPU | Multi-horizon U-Net for 100 m wind power & solar (`ssrd >= 0`) over the North Sea | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/03_renewable_energy_forecasting.ipynb) |
| [04 — Extreme weather nowcasting](https://github.com/pgodlews/neve/blob/main/notebooks/04_extreme_weather_nowcasting.ipynb) | T4 GPU | Tail-weighted U-Net for 3 h wind gusts & pressure (pick-and-mix `tiers`, Storm Ciarán) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/04_extreme_weather_nowcasting.ipynb) |
| [05 — PyTorch & JAX/Optax quickstart](https://github.com/pgodlews/neve/blob/main/notebooks/05_pytorch_jax_quickstart.ipynb) | T4 GPU | Data slicing cookbook, Colab throughput benchmark, minimal PyTorch & JAX/Optax loops | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/05_pytorch_jax_quickstart.ipynb) |
| [06 — CPU city weather & rain](https://github.com/pgodlews/neve/blob/main/notebooks/06_cpu_city_rain_forecaster.ipynb) | **CPU** (~3 min) | 1D-CNN on 18 months of Warsaw weather & wet/dry rain (`open_dataset` range reads, `compact`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/06_cpu_city_rain_forecaster.ipynb) |
| [07 — Global 1.0° 5-day forecaster](https://github.com/pgodlews/neve/blob/main/notebooks/07_a100_global_weather_forecaster.ipynb) | **A100 GPU** (~80 min) | 10.5M-param Circular-ConvNeXt + 2D Spectral Mixer, 2-stage rollout fine-tuning, 5-day global eval & GIF | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/07_a100_global_weather_forecaster.ipynb) |
| [08 — High-res 0.25° city forecaster (Leeds / UK)](https://github.com/pgodlews/neve/blob/main/notebooks/08_leeds_uk_highres_forecaster.ipynb) | **Auto** (CPU / T4 / L4 / A100) | 18-var 0.25° ConvNeXt-ResUNet + FlashAttention (`90 × 270`, 6-tile range reads, rain-prob head, Storm Éowyn 48 h meteogram) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pgodlews/neve/blob/main/notebooks/08_leeds_uk_highres_forecaster.ipynb) |

### Which profile to train on

Standard. In a small test, a forecaster trained on standard scored the same as one
trained on ERA5 itself: 2 m temperature at 1°, trained on 1980, tested on 1981, three
seeds each, errors in K (root-mean-square):

| Trained on | 6 h ahead | 24 h ahead | 72 h ahead |
|---|---|---|---|
| Névé standard (±0.1 K) | 0.930 ± 0.006 | 1.695 ± 0.010 | 2.839 ± 0.019 |
| Névé fine (±0.01 K) | 0.930 ± 0.009 | 1.695 ± 0.009 | 2.835 ± 0.015 |
| ERA5 (from ARCO-ERA5) | 0.929 ± 0.006 | 1.695 ± 0.004 | 2.843 ± 0.007 |
| Persistence (no model) | 2.630 | 2.055 | 2.935 |

The bounds are small next to the other errors in training: this model's 6-hour error is
0.93 K and ERA5's own uncertainty is about 0.3 K, against ±0.1 K for standard. The test
is a modest one (one variable, a small model, and averaging to 1° smooths part of the
compression error), so take fine instead of standard when:

* your model's error gets close to the bound (short-range errors of 0.1 to 0.2 K);
* the model learns hour-to-hour changes: a 1-hour difference can be off by twice the
  bound (±0.2 K at standard);
* you report scores against ERA5: compare with fine, or with ERA5 itself, so the
  compression error does not end up in your score.

## Provenance and versioning

Each month's manifest records, for every variable, precision and day: the SHA-256 of the
source values as read from ARCO-ERA5, of the encoded bytes and of the decoded values; the
code commit, library versions and machine that built it; and whether the day was ERA5 or
ERA5T. A share of months is built twice on different machines and must match exactly.

**Versioning promise: within a major version, decoded values never change.** A paper can
cite "Névé ERA5 v1, standard profile" and anyone can check that their copy decodes to the
same values using the manifests.

| Change | Version |
|---|---|
| New days and months | none (the manifests record them) |
| New variables, tiers or profiles; smaller files with bit-identical decoded values | minor (v1.1, ...) |
| Anything that changes decoded values, even within the bound | major (v2), with v1 kept available for a stated period |

Readers keep every past format: an old file always stays readable.

## Licence and attribution

Névé ERA5 © 2026 Piotr Godlewski, licensed under CC BY 4.0, the same licence as ERA5.
The copyright covers the compressed encoding, its organisation and this documentation; the
underlying ERA5 values remain Copernicus data, attributed below.

If you use this dataset, please credit it as:

> Godlewski, P. (2026). Névé ERA5: hourly global surface weather, 1979-present,
> error-bounded. https://huggingface.co/datasets/pgodlews/neve-era5

Contains modified Copernicus Climate Change Service information (1979-2026). Neither the
European Commission nor ECMWF is responsible for any use that may be made of the
Copernicus information or data it contains. This dataset is not produced, endorsed or
supported by ECMWF or the Copernicus programme.

Please cite ERA5:

> Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis.
> *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999-2049.
> https://doi.org/10.1002/qj.3803

and ARCO-ERA5, the cloud copy the values were read from:

> Carver, R. W., and Merose, A. (2023). ARCO-ERA5: An Analysis-Ready Cloud-Optimized
> Reanalysis Dataset. 22nd Conference on AI for Environmental Science, AMS.
