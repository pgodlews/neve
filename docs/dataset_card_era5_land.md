---
license: cc-by-4.0
pretty_name: "Névé ERA5-Land: hourly global 0.1° land-surface reanalysis, error-bounded & cloud-progressive"
tags:
  - era5
  - era5-land
  - reanalysis
  - hydrology
  - agriculture
  - climate
  - weather
  - copernicus
  - earth-observation
  - compression
  - geospatial
task_categories:
  - time-series-forecasting
  - tabular-regression
size_categories:
  - 1T<n<10T
viewer: false
---

# Névé ERA5-Land

[![2 m temperature over Europe, Africa and western Asia on a globe, drawn from this dataset](https://huggingface.co/datasets/pgodlews/neve-era5-land/resolve/main/assets/hero.jpg)](https://pgodlews.github.io/neve/globe/?source=era5-land&var=t2m&date=2026-01-15&hour=13&sun=lighting&shade=0.6&orbit=0&lines=0.4&detail=400#23/20/2.6)

*2 m temperature on 15 January 2026, 13:00 UTC, at the full `0.1°` grid (compact profile), drawn from this repository by the [Névé globe viewer](https://pgodlews.github.io/neve/globe/). Click the image to open the same view.*

**Hourly global `0.1°` (`~9 km`, `1801 × 3600` including Antarctica) land-surface reanalysis from ERA5-Land**, stored in error-bounded, cloud-native **dual-order progressive `NVPK` v1** packs with sparse zero-byte ocean chunks and native HTTP Range streaming.

Designed so independent researchers, hydrologists, agronomists, and ML practitioners can iterate on global `0.1°` land data **over ordinary home broadband with zero local petabyte storage**.

**See it in your browser:** the [globe viewer](https://pgodlews.github.io/neve/globe/) replays any published month hour by hour on a 3-D globe, with the soil profile under any point, decoded in the page straight from this repository with HTTP Range requests (needs WebGPU: current Chrome, Edge or Safari). Nothing to install.

> **Staging & Backfill Status:** Currently backfilling **newest-first** (starting from `2026-11` backwards) across 30 curated hourly variables + 2 static 366-day Leaf Area Index (LAI) tables. Check `manifests/` for currently available months.

---

## Key Highlights

- **Guaranteed point-by-point error bounds:** Every voxel is bounded within `±eb` using Névé's 3-D hierarchical `hier2` codec with unbiased centered rounding (no systematic multi-year drift).
- **NaN-aware exact-zero preservation (`EWD2` + `ctxmask`):** Dry hours (`tp`, `sf`, `ro`, `sro`, `smlt`), snow-free pixels (`sde`, `sd`), and nighttime solar fluxes (`ssrd`, `ssr`) remain **exact `0.0`** while preserving exact land/ocean `NaN` masks and mass conservation.
- **Zero-byte ocean sparsity:** All `~8,220` all-ocean chunks per month occupy **0 bytes** on disk — ocean queries take **`0 HTTP GETs` / `0 B` / `~8 ms`**.
- **Dual-order progressive (`stride=4`):**
  - The coarse `0.4°` base band is stored `axis0-major` (`(t, y, x)`) → **1 single HTTP Range GET** fetches a full global 1-day (`~0.4 MB`, `~0.17 s`) or 1-month (`~12.5 MB`, `~0.63 s`) preview.
  - The full `0.1°` detail band is stored `spatial-major` (`(y, x, t)`) → zooming into any full-month regional bounding box after a preview takes just **2–4 HTTP Range GETs** with **zero base redownload**.
- **Analysis-ready canonical units & grid:** Already de-accumulated from CDS `00 UTC` forecast ramps into true hourly increments (`m` for water fluxes) and hourly means (`W m⁻²` for energy fluxes), normalized to canonical `+90.0° → -90.0°` latitude and `0.0° → 359.9°` longitude with Antarctica included.

---

## Live Hugging Face HTTP Range-Read Benchmarks

Measured directly over live Hugging Face HTTPS (`hf://datasets/pgodlews/neve-era5-land/standard/{var}/{var}_2022-07.nvpk`, `744h × 1801 × 3600` = `19.3 GB` raw float32 per variable-month, zero local cache):

| Query (live HF HTTPS) | `standard/t2m` (`228 MB` pack) | `standard/tp` (`57.4 MB` pack) |
|---|---|---|
| **Open pack** (`header + index`) | `2 GETs`, `1.21 MB`, `0.77 s` | `2 GETs`, `1.21 MB`, `1.55 s` |
| **1-day global `0.4°` preview** (`24h`) | **`1 GET`**, **`0.40 MB`**, **`0.17 s`** | **`1 GET`**, **`0.67 MB`**, **`0.43 s`** |
| **31-day global `0.4°` preview** (`744h`) | **`1 GET`**, `12.49 MB`, **`0.63 s`** | **`2 GETs`**, `18.12 MB`, **`1.58 s`** |
| **24h Central Europe `0.1°` zoom** *(cached base)* | `6 GETs`, **`162 KB`**, **`0.36 s`** | `6 GETs`, **`39 KB`**, **`0.56 s`** |
| **744h Central Europe `0.1°` zoom** *(cached base)* | **`2 GETs`**, **`4.80 MB`**, **`0.37 s`** | **`2 GETs`**, **`0.81 MB`**, **`0.47 s`** |
| **744h 1-point time series** *(Warsaw, cold)* | `32 GETs`, **`670 KB`**, **`0.57 s`** | `32 GETs`, **`256 KB`**, **`0.67 s`** |
| **744h South Pacific Ocean** *(all-NaN)* | **`0 GETs`**, **`0 B`**, **`8 ms`** | **`0 GETs`**, **`0 B`**, **`8 ms`** |

---

## Precision Profiles

| Profile | Purpose | Coverage | Est. 48-yr (`1979–2026`) Size |
|---|---|---|---:|
| **`compact`** | Fast ML training, exploratory screening, low-bandwidth bulk downloads | All 30 hourly variables | `~1.0 TB` |
| **`standard`** | Research-grade default (well inside ERA5-Land station/reanalysis uncertainty) | All 30 hourly variables + 2 static LAI | `~1.8 TB` |
| **`fine`** | High-precision threshold & gradient studies (freeze/thaw, VPD, soil moisture, light rain) | 5 selective variables (`t2m`, `d2m`, `tp`, `swvl1`, `stl1`) | `~0.9 TB` |

*Measured rate across all 30 hourly variables × all 3 tiers: **`~78.7 GB/year`** (`61.9 GB/yr` ARCO-20 + `16.8 GB/yr` CDS-10). Total projected 48-year (`1979–2026`) 3-tier archive: **~3.78 TB** (vs `~280 TB` raw float32 for the same 30 variables — **~70×–150×** smaller per tier).*

---

## Variable Catalog (30 Hourly + 2 Static)

All 20 ECMWF ARCO variables are ingested losslessly from ECMWF's official ARCO ERA5-Land store (`filters=None`, full `1801×3600` globe with Antarctica); the remaining 10 hourly variables and 2 static LAI climatology tables are ingested from ECMWF CDS native GRIB with exact preceding-day `23:00 UTC` boundary seeding (`0.0` cross-source diff verified on `53.1M` land voxels).

### Tier 1 — Core Land-Surface & Meteorology (16 variables)

| Short | Long Name | Units | Source | Codec | `compact` `±eb` | `standard` `±eb` | `fine` `±eb` |
|---|---|---|---|---|---:|---:|---:|
| `t2m` | 2m temperature | `K` | ARCO | `hier2` | `0.5` | `0.1` | `0.01` |
| `tp` | Total precipitation *(hourly increment)* | `m` | ARCO | `ewd2+hier2` | `0.0005` | `0.0001` | `0.00001` |
| `d2m` | 2m dewpoint temperature | `K` | ARCO | `hier2` | `0.5` | `0.1` | `0.01` |
| `u10` | 10m u-component of wind | `m s⁻¹` | ARCO | `hier2` | `0.5` | `0.1` | — |
| `v10` | 10m v-component of wind | `m s⁻¹` | ARCO | `hier2` | `0.5` | `0.1` | — |
| `ssrd` | Surface solar radiation downwards *(hourly mean)* | `W m⁻²` | ARCO | `ewd2+hier2` | `10.0` | `2.0` | — |
| `sp` | Surface pressure | `Pa` | ARCO | `hier2` | `200.0` | `50.0` | — |
| `strd` | Surface thermal radiation downwards *(hourly mean)* | `W m⁻²` | ARCO | `hier2` | `10.0` | `2.0` | — |
| `swvl1` | Volumetric soil water layer 1 (`0–7 cm`) | `m³ m⁻³` | ARCO | `hier2` | `0.01` | `0.002` | `0.0005` |
| `ssr` | Surface net solar radiation *(hourly mean)* | `W m⁻²` | CDS | `ewd2+hier2` | `10.0` | `2.0` | — |
| `str` | Surface net thermal radiation *(hourly mean)* | `W m⁻²` | CDS | `hier2` | `10.0` | `2.0` | — |
| `skt` | Skin temperature | `K` | ARCO | `hier2` | `0.5` | `0.1` | — |
| `stl1` | Soil temperature level 1 (`0–7 cm`) | `K` | ARCO | `hier2` | `0.5` | `0.1` | `0.01` |
| `e` | Total evaporation *(hourly increment, signed)* | `m` | CDS | `hier2` | `0.0001` | `0.00001` | — |
| `sd` | Snow depth water equivalent (SWE) | `m` | CDS | `ewd2+hier2` | `0.002` | `0.001` | — |
| `swvl2` | Volumetric soil water layer 2 (`7–28 cm`) | `m³ m⁻³` | ARCO | `hier2` | `0.01` | `0.002` | — |

### Tier 2 — Extended Hydrology, Energy, Root-Zone Soil & Snow (14 variables)

| Short | Long Name | Units | Source | Codec | `compact` `±eb` | `standard` `±eb` |
|---|---|---|---|---|---:|---:|
| `ro` | Runoff *(hourly increment)* | `m` | CDS | `ewd2+hier2` | `0.0001` | `0.00001` |
| `sro` | Surface runoff *(hourly increment)* | `m` | CDS | `ewd2+hier2` | `0.0001` | `0.00001` |
| `slhf` | Surface latent heat flux *(hourly mean, signed)* | `W m⁻²` | CDS | `hier2` | `10.0` | `2.0` |
| `sshf` | Surface sensible heat flux *(hourly mean, signed)* | `W m⁻²` | CDS | `hier2` | `10.0` | `2.0` |
| `swvl3` | Volumetric soil water layer 3 (`28–100 cm`) | `m³ m⁻³` | ARCO | `hier2` | `0.01` | `0.002` |
| `swvl4` | Volumetric soil water layer 4 (`100–289 cm`) | `m³ m⁻³` | ARCO | `hier2` | `0.01` | `0.002` |
| `stl2` | Soil temperature level 2 (`7–28 cm`) | `K` | ARCO | `hier2` | `0.5` | `0.1` |
| `stl3` | Soil temperature level 3 (`28–100 cm`) | `K` | ARCO | `hier2` | `0.5` | `0.1` |
| `stl4` | Soil temperature level 4 (`100–289 cm`) | `K` | ARCO | `hier2` | `0.5` | `0.1` |
| `snowc` | Snow cover | `%` | ARCO | `hier2` | `2.0` | `0.5` |
| `sde` | Snow depth *(physical depth)* | `m` | ARCO | `ewd2+hier2` | `0.02` | `0.005` |
| `sf` | Snowfall *(hourly increment, water equiv.)* | `m` | ARCO | `ewd2+hier2` | `0.0005` | `0.0001` |
| `smlt` | Snowmelt *(hourly increment, water equiv.)* | `m` | CDS | `ewd2+hier2` | `0.0001` | `0.00002` |
| `fal` | Forecast albedo | `1` | CDS | `hier2` | `0.02` | `0.005` |

### Static Climatology (2 variables, 366-day lookup)

ERA5-Land leaf area index (`lai_hv`, `lai_lv`) is a fixed seasonal MODIS climatology identical across years; storing one 366-day leap-year table eliminates 99.9% redundant storage:

| Short | Long Name | Units | Path | `standard` `±eb` |
|---|---|---|---|---:|
| `lai_hv` | Leaf area index, high vegetation (`366 × 1801 × 3600`) | `m² m⁻²` | `static/standard/lai_hv_366d.nvpk` | `0.01` |
| `lai_lv` | Leaf area index, low vegetation (`366 × 1801 × 3600`) | `m² m⁻²` | `static/standard/lai_lv_366d.nvpk` | `0.01` |

### Omitted ERA5-Land Variables (18 vars, by design)
- **`pev` (Potential evaporation):** Known ECMWF IFS forest-conductance overestimation in arid/forested regimes; compute FAO-56 / ASCE hourly `ET₀` directly via `neve.era5land.fao56_et0_hourly(t2m, d2m, u10, v10, sp, ssr, str)` (net radiation `ssr` and `str`, not the downward `ssrd` and `strd`).
- **5 ET sub-components (`evabs`, `evaow`, `evavt`, `evatc`, `es`):** Known ECMWF sign/swap caveats and redundant with `e` + `slhf`.
- **7 FLake lake variables (`lblt`, `licd`, `lict`, `lmld`, `lmlt`, `lshf`, `ltlt`):** Specialized inland-lake model outputs rarely used in general land/hydrology benchmarks.
- **5 low-usage/derivable fields (`rsn`, `asn`, `tsn`, `src`, `ssro`):** `ssro = ro - sro` is derivable directly from `ro` and `sro`.

---

## Repository Structure

```text
compact/<var>/<var>_YYYY-MM.nvpk        # all 30 hourly variables
standard/<var>/<var>_YYYY-MM.nvpk       # all 30 hourly variables
fine/<var>/<var>_YYYY-MM.nvpk           # t2m, d2m, tp, swvl1, stl1
static/standard/lai_{hv,lv}_366d.nvpk   # 366-day static LAI tables
manifests/<var>/<var>_YYYY-MM.json      # per-unit SHA-256, sizes, provenance
manifests/static_lai.json
assets/hero.jpg                         # the picture at the top of this page (not data)
```

---

## Quickstart (Python)

Requires **`neve >= 0.6.0`** ([github.com/pgodlews/neve](https://github.com/pgodlews/neve)):

```bash
pip install "neve[fast]>=0.6.0"
```

```python
from neve.cloudpack import CloudPack
from neve import era5land

uri = "hf://datasets/pgodlews/neve-era5-land/standard/t2m/t2m_2026-11.nvpk"

with CloudPack(uri) as pack:
    # 1. Instant 1-GET 0.4° global preview for day 1 (24h -> 6 coarse steps, ~0.4 MB)
    preview = pack.read_preview(slice(0, 24))

    # 2. Zoom into Central Europe at full 0.1° (lat 56..42°N, lon 5..25°E)
    #    Reuses cached base blobs from preview -> fetches ONLY detail bytes!
    europe = pack[:, 340:480, 50:250]

    # 3. Single-point full-month hourly time series (Warsaw ~52.2°N, 21.0°E)
    warsaw_t2m_k = pack[:, 378, 210]
```

### Derived Physics Helpers (`neve.era5land`)

```python
from neve import era5land

rh = era5land.relative_humidity(t2m, d2m)                  # % (clamps d2m <= t2m)
vpd = era5land.vapor_pressure_deficit(t2m, d2m)            # Pa
q = era5land.specific_humidity(d2m, sp)                    # kg kg^-1
wspd, wdir = era5land.wind_speed_dir(u10, v10)             # m s^-1, meteorological deg
# sp in Pa; ssr and str are the NET solar and thermal radiation (W m^-2), not ssrd / strd
et0 = era5land.fao56_et0_hourly(t2m, d2m, u10, v10, sp, ssr, str_net)  # mm h^-1 (ASCE Cd=0.24/0.96)
```

---

## Scientific Caveats & Best Practices

1. **Uncertainty:** ERA5-Land does not ship a dedicated uncertainty ensemble (use 62 km ERA5 EDA as a second-order proxy).
2. **Precipitation (`tp`):** ERA5-Land is not gauge-calibrated; it exhibits excess light drizzle and underestimates extreme convective return periods (~30–35%). Exact dry hours (`<= 1e-8 m`) are preserved identically as `0.0` via `EWD2`.
3. **Humidity / VPD from `compact`:** `compact` (`±0.5 K`) can perturb derived RH/VPD beyond station RMSE; use **`standard`** (`±0.1 K`) or **`fine`** (`±0.01 K`) for humidity, VPD, or freeze/thaw thresholds, and always clamp `d2m <= t2m`.
4. **Sign conventions:** In ECMWF convention, downward fluxes are positive; `e`, `slhf`, `sshf`, and `str` are signed and preserved without zero-clamping.
5. **Coastal pixels:** Ocean cells are exact `NaN`; use `neve.era5land.nearest_valid_land()` when snapping coastal gauges to the `0.1°` land mask.

---

## License & Attribution

Névé ERA5-Land © 2026 Piotr Godlewski, licensed under **CC BY 4.0** (matching the Copernicus C3S License). The copyright covers the `NVPK` compressed encoding, progressive organization, manifests, and documentation; the underlying ERA5-Land values remain Copernicus Climate Change Service (C3S) data.

> Contains modified Copernicus Climate Change Service information [1979–2026]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. This dataset is not produced, endorsed, or supported by ECMWF or the Copernicus programme.

### Citation

```bibtex
@misc{godlewski2026neve_era5_land,
  author       = {Piotr Godlewski},
  title        = {N{\'e}v{\'e} ERA5-Land: Error-Bounded, Cloud-Progressive Hourly Global 0.1\textdegree{} Land-Surface Reanalysis},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/pgodlews/neve-era5-land}}
}
```
