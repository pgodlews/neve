# neve

Error-bounded compression for ERA5 weather grids, "pick and mix": for each
variable you choose the largest error you can live with (or a precision that
changes with the value, such as 0.1 K near freezing and 1 K elsewhere), and the
benchmark tells you which codec stores it smallest.

Every result is verified by decoding and checking every value against its bound.

## Install

```bash
pip install neve            # reading: open_dataset and the decoder
pip install "neve[encode]"  # also the encoder, benchmarks and production tools
```

The first read compiles the decoders (about a minute, once); after that they load
from cache.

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
| `src/neve/wetdry.py` | Experimental rain encoding that keeps the rain total: a wet/dry map plus one correction value per tile (see "Rain totals" below). |
| `src/neve/regions.py` | Box, circle/ellipse and polygon masks on the grid, for precision by place. |
| `src/neve/bench.py` | Runs codecs × tiers over 24-hour chunks in parallel, verifies, writes one CSV per (variable, day). |
| `src/neve/report.py` | Turns the CSVs into the pick-and-mix tables in `REPORT.md`. |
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
* **`wetdry.py`** (experimental) stores which cells are wet, so dry cells decode
  exactly dry and wet cells never decode dry: rain occurrence matches ERA5 exactly.
  Wet cells that still decode as 0 get one per-tile value that gives back the tile's
  missing rain, kept within the bound. The map costs about 0.25 bits per value. ERA5
  stores dry as 0 on some days and as -1.9e-9 m (a packing offset) on others; both
  count as dry.
