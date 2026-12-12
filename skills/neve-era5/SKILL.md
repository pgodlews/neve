---
name: neve-era5
description: Answer questions about past weather and climate (1979 onward, anywhere on Earth) with ERA5 reanalysis from the Névé dataset on Hugging Face, through the neve-mcp tools - time series at a place or over a region, maps, animations, storm tracks, climatologies and anomalies - and report what each answer cost to download. Use for questions like "show how Hurricane Katrina evolved", "how warm was France in August 2003", "how unusual was August 2003 in Paris", "animate the Gulf Stream", "find a calm, dark winter week in the North Sea", or any request for historical hourly temperature, wind, gusts, pressure, sea-surface temperature, water vapour, solar radiation, CAPE, snow depth or wave height.
---

# Névé ERA5

ERA5 is ECMWF's hourly global reanalysis on a 0.25° grid (about 28 km). Névé stores
surface variables of it from 1979 with a guaranteed error bound on every value, split into
16x16 tiles (11.25° lat x 22.5° lon) and days; a tile-day holds all 24 hours. The
`neve-mcp` server reads only the tile-days a question needs from Hugging Face
(`pgodlews/neve-era5`) and returns numbers, pictures and the measured cost.

## Before answering

1. Call `list_coverage` once. It reads what is published from the dataset itself (months,
   and per profile the variables published, missing and still uploading). The upload is
   still in progress, so trust this call over the snapshot below: a request for a month
   or variable that is not there yet fails before downloading anything, and the message
   says what is missing. As of 12 December 2026 the final months run 1979-01 to 2026-08.
   Standard and fine list all 18 variables; `sp` year-folders run 1979-1992, `tcc` and
   `tp` 1979-1993, and the other variables of those profiles cover the full month range.
   Compact lists all 18 variables and so far only 1979-1992 (`tp` through 1993). No
   provisional ERA5T range was published at that check (`provisional` was null). Months
   after final ERA5 (about 2-3 months behind real time, to about 5 days ago) exist only
   as provisional ERA5T once they are uploaded: `list_coverage` gives that range under
   `provisional`. Pass `provisional=true` to timeseries, region_series, field_map,
   animate, storm_track or anomaly to read them, and tell the user that values marked
   `provisional` in the result are preliminary.
2. Pick the variable, a box or point, a period and a step (below).
3. Report the answer with its units and error bound, the limits that apply, and the cost
   line (`cost_text`: MB from Hugging Face, requests, wall time, decode time).

## Variables and units

| var | what | units (shown as) | standard bound | fine bound |
|---|---|---|---|---|
| t2m, d2m, skt | 2 m temperature, dew point, skin temp. | K (°C) | 0.1 K | 0.01 K |
| sst | sea-surface temperature (NaN on land) | K (°C) | 0.01 K | 0.01 K |
| u10, v10, u100, v100 | wind components at 10 m / 100 m | m/s | 0.1 | 0.01 |
| ws10, ws100 | wind speed, derived from u and v | m/s | 0.14 | 0.014 |
| i10fg | instantaneous 10 m wind gust | m/s | 0.1 | 0.01 |
| msl | mean sea-level pressure | Pa (hPa) | 5 Pa | 1 Pa |
| tcwv | total column water vapour | kg/m² | 0.1 | 0.01 |
| ssrd | surface solar radiation down, per hour | J/m² (W/m²) | 3600 J/m² = 1 W/m² | 0.1 W/m² |
| cape | convective available potential energy | J/kg | 10 | 1 |
| sd | snow depth | m water equivalent | 0.1 mm | 0.01 mm |
| swh | significant wave height | m | 0.05 | 0.01 |
| tp | total precipitation, per hour (uploading; early years so far) | m (mm) | 0.1 mm | 0.01 mm |
| sp | surface pressure (uploading; early years so far) | Pa (hPa) | 5 Pa | 1 Pa |
| tcc | total cloud cover (uploading; early years so far) | 0-1 | 0.01 | 0.001 |

Use **standard** (default): its bounds are far below ERA5's own uncertainty. Use **fine**
only to compare with ERA5 at its stored precision or for hourly differences; it costs
2-3x the bytes. **compact** (coarser bounds, smallest) is uploading and so far covers the
early years only. `list_coverage` gives every variable's bound and years in every profile.

## Box, point and step

- `bbox` is `[west, south, east, north]` in degrees, longitude -180..180 (west > east
  crosses the dateline, e.g. `[140, -20, -80, 20]` for the tropical Pacific;
  `[-180, s, 180, n]` is the whole circle). At least 0.5° each way. Cost grows with the
  number of tiles it touches: keep it to the region of interest. Box means are
  area-weighted (cos latitude).
- A point uses the nearest grid point (`timeseries`, reported back). A region's mean
  over time is `region_series`: area-weighted mean plus the minimum and maximum grid
  point at each step, with a chart and no animation. `field_map` is one map: one hour,
  or with `end` the mean, minimum or maximum at each grid point over the period
  (`reduce`: `mean`, `min` or `max`).
- `step`: `hourly` (storms, a few days), `3h`/`6h`, `daily` (one hour a day, `hour` UTC),
  `daily_mean`, `monthly` (monthly mean, for years). A day costs the same whatever hours of it
  are used, so `daily_mean` costs the same as `daily`. `day_stride` N reads every Nth day
  for `monthly` and for `climatology`/`anomaly`; other steps ignore it.
- Each month read also costs a ~192 kB index per variable, so long point series cost more
  per value than short ones (opened months are reused for 10 minutes).
- Times are UTC (`YYYY-MM-DDTHH`); a time with a UTC offset is converted to UTC. A date-only
  `end` includes that day.
- Every tool estimates its cost before reading (`estimate` in the result) and refuses
  requests over its caps (about 50,000 tile-days, 1 GB downloaded, 1 GB of memory, 500
  animation frames) with a message saying how to narrow them: a smaller box, a shorter
  period, a coarser step, `day_stride` or fewer reference years.

## Tools

| tool | for | typical cost |
|---|---|---|
| `list_coverage` | what is published, units, bounds | ~0.2 MB, ~35 listing requests; cached 10 min |
| `timeseries` | values at a point, chart and CSV | ~0.5-0.9 MB per variable-month |
| `region_series` | area-weighted mean, min and max of a box over time; chart and CSV, no animation | same days and tiles as `animate`, without drawing every frame |
| `field_map` | one hour over a box, or with `end` and `reduce` (`mean`, `min`, `max`) one map of the period | one hour ~0.3-1 MB; a period costs the days it touches |
| `animate` | GIF/MP4 + 6-frame strip | ~0.2-0.5 MB per box-day |
| `storm_track` | hourly msl minimum, nearby max gust, track map | two variables x box-days |
| `climatology` | mean of the same calendar window over reference years | one window per year; cached |
| `anomaly` | period minus climatology: "how unusual" | period + reference years; cached |

Say which reference years you used (default 1981-2010) and that climatologies cost more
bytes; repeated calls reuse the on-disk cache (`cached_years` in the result).

## Limits (say them when they matter)

- Values are ERA5 within the stated bound, not observations, and not forecasts.
- 0.25° under-resolves intense small features: hurricane minimum pressure is too high and peak
  gusts too low (Katrina: ERA5 933 hPa vs about 902 hPa observed at peak); tornadoes and single
  thunderstorms are not there at all (show their environment, e.g. `cape`, instead).
- ERA5 SST is a daily analysis: hourly SST barely changes; use `daily` or `monthly` steps.
- ERA5 has its own artefacts and Névé keeps them: e.g. SST off Cape Hatteras (36.25 N, 71.5 W)
  jumps from 22.8 °C on 5 May 2010 to 40.5 °C on 6 May and decays over a week; ARCO-ERA5 has
  the same values. Treat implausible extremes as possible ERA5 errors, not weather.
- `ssrd` is accumulated over the hour ending at the time stamp.
- Times are UTC. Rain (`tp`), surface pressure (`sp`), cloud cover (`tcc`) and the compact
  profile are only partly uploaded. `list_coverage` says which years exist; do not assume
  a later year is there.

## Examples

- "How did Hurricane Katrina evolve?" → `storm_track(2005-08-24, 2005-08-30, [-98, 18, -72, 38])`
  then `animate(i10fg, same, step="hourly")`; state that ERA5's 933 hPa minimum is weaker than
  observed.
- "Show the Gulf Stream" → `animate(sst, 2010-01-01, 2010-12-31, [-82, 25, -55, 45], step="daily")`
  or `step="monthly"` over several years.
- "How warm was France in the first half of August 2003?" → `region_series(t2m, [-5, 42, 8, 51], 2003-08-01, 2003-08-15, step="daily_mean")`. That is the area-weighted mean and the warmest and coldest grid point each day. A point series is one city.
- "Where was it hottest over France then?" → `field_map(t2m, 2003-08-01, [-5, 42, 8, 51], end=2003-08-15, reduce="max")`: one map, each grid point the highest temperature there in the period. `reduce="mean"` is the average map. To watch the days change, `animate` writes the GIF.
- "How unusual was August 2003 in Paris?" → `timeseries(t2m, 48.86, 2.35, ...)`, then
  `anomaly(t2m, 2003-08-01, 2003-08-31, "1979-2002", lat=48.86, lon=2.35)` and the same with a
  Europe `bbox`.
- "A calm, dark North Sea week" → `timeseries(ws100, ..., step="daily_mean")` and
  `timeseries(ssrd, ...)` at a wind-farm point, then `animate(ws100, ...)` over the week.
- Tornado outbreak → `field_map(cape, ...)`: the fuel, not the tornadoes.

Measured costs of these and more: `examples/README.md` in the neve repository.
