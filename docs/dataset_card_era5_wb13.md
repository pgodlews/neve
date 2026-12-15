---
license: cc-by-4.0
pretty_name: "Névé ERA5-WB13: 13-level 0.25° global atmospheric & surface ERA5 for WeatherNext 2 / WeatherBench 2"
tags:
  - era5
  - weatherbench2
  - weathernext2
  - weather-forecasting
  - reanalysis
  - climate
  - copernicus
  - compression
  - transformers
task_categories:
  - time-series-forecasting
size_categories:
  - 10G<n<100G
viewer: false
---

# Névé ERA5-WB13

**Error-bounded, cloud-streaming 13-pressure-level `0.25°` (`721 × 1440`, 6-hourly) global atmospheric + surface ERA5** — drop-in ready for **Google DeepMind WeatherNext 2** (Hugging Face `transformers`), **GraphCast-13**, **GenCast**, **Aurora**, and **WeatherBench 2**.

Built so independent researchers can stream full 86-channel global weather states **directly over consumer home broadband onto a single RTX 3090 or Colab GPU with `0 GB` local dataset storage**.

> **PoC Scope:** Currently contains the complete **2022** year (`1,461` 6-hourly frames, `2022-01-01T00:00Z → 2023-01-01T00:00Z`, all 86 dynamic channels + 2 static fields = `174` verified `NVPK` packs) in both **`compact`** and **`standard`** tiers.

---

## Archive Footprint (2022 Full Year, 86 Channels + 2 Static)

| Format / Tier | Error Calibration | Files | Size (2022) | vs Raw Float32 | vs Lossless Zarr |
|---|---|---:|---:|---:|---:|
| Raw uncompressed float32 | — | — | `521.80 GB` | `1.0×` | — |
| Lossless Zarr (`blosc+lz4`, WB2 / ARCO) | lossless | — | `~260–340 GB` | `~1.5–2.0×` | `1.0×` |
| **Névé `standard`** | `4%` of WeatherNext 2 6h σ | 86 | **`21.69 GB`** | **`24.1×` smaller** | **~12–16× smaller** |
| **Névé `compact`** | `12%` of WeatherNext 2 6h σ | 86 | **`12.47 GB`** | **`41.8×` smaller** | **~21–27× smaller** |
| **Static fields** (`z_sfc`, `lsm`) | `1.0 m² s⁻²` / `1e-4` | 2 | **`0.93 MB`** | `8.9×` smaller | — |

---

## Live Consumer Home Broadband + RTX 3090 Benchmark (WeatherNext 2 `0.25°`)

Streaming live from `hf://datasets/pgodlews/neve-era5-wb13` over ordinary home broadband into Google DeepMind's full `0.25°` **`weathernext-community/weathernext2`** (`183.8M` params, `bfloat16`, `16.3 GB / 24 GB` VRAM, **`0.0 GB` dataset on disk**), 40-step autoregressive 10-day rollout (`2022-07-12 06Z → 2022-07-22 06Z`, European 40 °C heatwave):

| Metric / Lead Time | **`compact`** (`12.5 GB/yr`, **42×**) | **`standard`** (`21.7 GB/yr`, **24×**) |
|---|---:|---:|
| **Open all 88 remote HF packs** (`header + index` + static) | `1.57 s`, `90 GETs`, `18.2 MB` | `3.17 s`, `90 GETs`, `18.2 MB` |
| **Stream initial 86-ch atmosphere** *(8-frame / 2-day slab)* | **`3.45 s`**, **`69.5 MB`** (`172 GETs`) | **`9.05 s`**, **`120.8 MB`** (`172 GETs`) |
| **Day +1 (`+24h`) global RMSE** (`T2M` / `Z500`) | **`0.97 K`** / `52 m² s⁻²` | **`0.97 K`** / `51 m² s⁻²` |
| **Day +3 (`+72h`) global RMSE** (`T2M` / `Z500`) | **`1.28 K`** / `159 m² s⁻²` | **`1.29 K`** / `154 m² s⁻²` |
| **Day +5 (`+120h`) global RMSE** (`T2M` / `Z500`) | **`1.65 K`** / `284 m² s⁻²` | **`1.64 K`** / `274 m² s⁻²` |
| **Day +7 (`+168h`) global RMSE** (`T2M` / `Z500`) | **`2.08 K`** / `440 m² s⁻²` | **`2.06 K`** / `430 m² s⁻²` |
| **Day +10 (`+240h`) global RMSE** (`T2M` / `Z500`) | **`2.41 K`** / `604 m² s⁻²` | **`2.64 K`** / `622 m² s⁻²` |
| **Total 10-day HF wire** *(init + 40 live truth frames)* | **`93.6 MB`** (`286 GETs`, **~35× less wire**) | **`149.8 MB`** (`286 GETs`, **~22× less wire**) |

**Takeaway:** `compact` (`12.47 GB/yr`, 42× smaller than raw) reproduces **`standard` forecast skill within `0.00–0.02 K` across Days 1–7** on real Google DeepMind WeatherNext 2 weights.

### Single-Channel Remote HTTP Range Latency (`temperature@500hPa`)

| Query (live HF HTTPS, zero local cache) | `compact` | `standard` |
|---|---|---|
| **Open yearly pack** (`154 KiB` index < `192 KiB` `HEAD_READ`) | **`1 GET`**, `188 KB` | **`1 GET`**, `188 KB` |
| **2-day global `1.0°` preview** (`progressive stride=4`) | **`1 GET`**, **`31 KB`**, **`0.16 s`** | **`1 GET`**, **`51 KB`**, **`0.20 s`** |
| **2-frame global `0.25°` slice** *(cold)* | **`2 GETs`**, **`0.60 MB`**, **`0.68 s`** | **`2 GETs`**, **`1.07 MB`**, **`0.53 s`** |

---

## Model-Calibrated Variable & Pressure-Level Spec

Every `(variable, pressure_level)` error bound is calibrated directly to WeatherNext 2's own `diffs_stddev_by_level` (6-hour step standard deviation from `weathernext-community/weathernext2/preprocessor_config.json`), ensuring uniform normalized precision across all 86 channels — including `specific_humidity` which spans **4+ orders of magnitude** from `50 hPa` to `850 hPa`.

**13 Pressure Levels (hPa):** `[50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]`

### Atmospheric Variables (6 vars × 13 levels = 78 channels, from WeatherBench 2)

| Variable | Units | `standard` `±eb` range (`500 hPa`) | `compact` `±eb` range (`500 hPa`) | Notes |
|---|---|---|---|---|
| `temperature` | `K` | `0.043–0.074` (`0.056`) | `0.13–0.22` (`0.17`) | `hier2` |
| `geopotential` | `m² s⁻²` | `7.6–13` (`9.6`) | `23–39` (`29`) | `<1 m` height error in `standard` |
| `u_component_of_wind` | `m s⁻¹` | `0.098–0.23` (`0.16`) | `0.29–0.69` (`0.48`) | `hier2` |
| `v_component_of_wind` | `m s⁻¹` | `0.11–0.28` (`0.19`) | `0.33–0.83` (`0.57`) | `hier2` |
| `vertical_velocity` | `Pa s⁻¹` | `0.00066–0.011` (`0.01`) | `0.002–0.033` (`0.031`) | Scales with altitude |
| `specific_humidity` | `kg kg⁻¹` | `1.9e-9–4.6e-5` (`1.7e-5`) | `5.6e-9–1.4e-4` (`5.1e-5`) | Hard `>= 0.0` clamp |

### Surface Variables (8 channels — 100% drop-in complete for `weathernext2`)

*Note: `100m_u_component_of_wind` and `100m_v_component_of_wind` are required by `weathernext-community/weathernext2/config.json` but absent from WeatherBench 2 Zarr; they are ingested directly from Google ARCO-ERA5 (`0.0 K` cross-source alignment verified on `2m_temperature`).*

| Variable | Units | Source | Codec | `standard` `±eb` | `compact` `±eb` |
|---|---|---|---|---:|---:|
| `2m_temperature` | `K` | WB2 | `hier2` | `0.05` | `0.15` |
| `mean_sea_level_pressure` | `Pa` | WB2 | `hier2` | `10` | `30` |
| `10m_u_component_of_wind` | `m s⁻¹` | WB2 | `hier2` | `0.1` | `0.25` |
| `10m_v_component_of_wind` | `m s⁻¹` | WB2 | `hier2` | `0.1` | `0.25` |
| `100m_u_component_of_wind` | `m s⁻¹` | ARCO-ERA5 | `hier2` | `0.12` | `0.35` |
| `100m_v_component_of_wind` | `m s⁻¹` | ARCO-ERA5 | `hier2` | `0.12` | `0.35` |
| `sea_surface_temperature` | `K` | WB2 | `hier2` | `0.02` | `0.05` *(land `NaN`s intact)* |
| `total_precipitation_6hr` | `m` | WB2 | `ewd2+hier2` | `5e-5` | `2e-4` *(exact dry `0.0` + mass conservation)* |

### Static Fields (2 channels, 2-D `721 × 1440`)
- `static/geopotential_at_surface.nvpk` (`±1.0 m² s⁻²`, `655 KB`)
- `static/land_sea_mask.nvpk` (`±1e-4`, `[0, 1]`, `276 KB`)

---

## Chunk Geometry & Storage Layout

Every yearly 3-D pack (`shape = (1461, 721, 1440)`) uses:
- **`chunks = (8, 256, 256)`** (`183 × 18 = 3,294` chunks → `154 KiB` index → fits inside ONE `192 KiB` `HEAD_READ`!)
- **`order = "axis0-major"`**, **`base_order = "axis0-major"`**, **`progressive = 4`** (`1.0°` coarse preview band)
- Reading any 2 consecutive WeatherNext 2 conditioning frames `(t-6h, t)` fetches **1 contiguous 8-frame (2-day) slab** (`0.55%` of the yearly pack) in **1–2 HTTP Range GETs** per channel.

```text
compact/<var>/<var>_<level>hPa_2022.nvpk   # 78 atmospheric channels
compact/<var>/<var>_2022.nvpk              # 8 surface channels
standard/...                               # same layout
static/{geopotential_at_surface,land_sea_mask}.nvpk
manifests/wb13_2022_summary.json           # per-file SHA-256, sizes, bounds
```

---

## Quickstart: Stream Directly into WeatherNext 2 (0 GB Local Dataset)

```python
import numpy as np
import torch
from transformers import WeatherNext2FeatureExtractor, WeatherNext2ForWeatherForecasting
from neve import wb13

# 1. Load WeatherNext 2 in bfloat16
repo = "weathernext-community/weathernext2"
processor = WeatherNext2FeatureExtractor.from_pretrained(repo)
model = WeatherNext2ForWeatherForecasting.from_pretrained(repo, dtype=torch.bfloat16).cuda().eval()

# 2. Stream a 2-frame (t-6h, t) initial condition live from Hugging Face (~3.5s, ~69 MB)
with wb13.StreamingWB13Reader("hf://datasets/pgodlews/neve-era5-wb13", tier="compact", year=2022) as reader:
    raw_state, valid_epoch, stats = reader.read_state(769)  # 2022-07-12 06Z

input_vars = set(model.config.input_variables) - set(model.config.forcing_variables)
static_vars = set(model.config.static_variables)
state = {k: (v if k in static_vars else v[None, ...]) for k, v in raw_state.items() if k in input_vars}

with torch.inference_mode():
    inputs = processor(
        state,
        seconds_since_epoch=np.array([valid_epoch], dtype=np.int64),
        generator=torch.Generator().manual_seed(0),
    ).to(device="cuda", dtype=torch.bfloat16)
    outputs = model(**inputs)

forecast = processor.postprocess_forecasts(outputs.prediction.float().cpu(), state)
print("Predicted 2m_temperature shape:", forecast["2m_temperature"].shape)
```

> **24 GB GPU Tip (RTX 3090 / 4090):** Chunking `model.model.mesh_to_grid`'s `3.1M` edges into 8 slices (mathematically identical) cuts peak `bfloat16` VRAM from `23.3 GB` down to **`16.3 GB`** with zero CUDA allocator stalls.

---

## License & Attribution

Névé ERA5-WB13 © 2026 Piotr Godlewski, licensed under **CC BY 4.0** (matching ERA5 / WeatherBench 2 / ARCO-ERA5). The copyright covers the `NVPK` compressed encoding, model-calibrated per-level presets, manifests, and documentation; the underlying atmospheric fields remain Copernicus ERA5 reanalysis distributed via Google Research WeatherBench 2 and ARCO-ERA5.

> Contains modified Copernicus Climate Change Service information [2022]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. This dataset is not produced, endorsed or supported by ECMWF, the Copernicus programme, or Google DeepMind.
