# neve-mcp examples, with measured costs

Each example is a prompt an assistant might get and the `neve-mcp` tool calls that answer
it, run end to end over MCP (stdio) against the live Hugging Face dataset
[`pgodlews/neve-era5`](https://huggingface.co/datasets/pgodlews/neve-era5), profile
`standard`, on 12 December 2026 over a home broadband connection (one Mac, Rust decoder).
Reproduce with:

```bash
pip install "neve[mcp]"
NEVE_MCP_CACHE=$(mktemp -d) python examples/run_mcp_examples.py   # all; cold climatology cache
python examples/run_mcp_examples.py --only katrina                 # one
python examples/run_mcp_examples.py --table                        # cost table of results.json
```

All numbers are measured, not estimated, and are in [`results.json`](results.json). Bytes
and requests are counted as they arrive on `huggingface_hub`'s HTTP client (response
bodies; headers and TLS are not counted), so redirects, folder listings and the ~192 kB
index read per variable-month are included. "Tool wall" is the time inside the tool
(fetch + decode + statistics); "client" adds drawing the pictures and animations and the
MCP round trip. A tile-day is one of the 16x16 tiles (11.25° x 22.5°) for one day, all 24
hours.

The `katrina` and `greatstorm1987` rows were measured again on 12 December 2026 after the
reader started fetching tile-days concurrently and sharing opened packs between calls: the
storm tracks cost 8-50 % fewer bytes (the larger saving because the earlier calls had
opened the same months) and a third of the time or less. The other rows are from the first
run. Since that run box means are area-weighted (cos latitude); the box means quoted
in sections 3 and 8 below are the earlier plain grid-point means. Pictures of every call go to `NEVE_MCP_OUT`; a few are kept in
[`img/`](img/).

## Costs

| example | call | MB fetched | requests | tile-days | tool wall s | client s |
|---|---|--:|--:|--:|--:|--:|
| katrina | `list_coverage` | 0.18 | 35 | 0 | 1.2 | 1.2 |
| katrina | `storm_track` | 2.39 | 30 | 84 | 1.5 | 2.6 |
| katrina | `animate` i10fg hourly (168 frames) | 1.23 | 12 | 42 | 0.2 | 17.3 |
| gulfstream | `animate` sst daily, 2010 (365 frames) | 9.98 | 128 | 1460 | 7.1 | 44.0 |
| gulfstream | `animate` sst monthly, 2008-2014 (84 frames) | 67.92 | 872 | 10228 | 50.5 | 59.2 |
| heatwave2003 | `timeseries` t2m hourly, Paris | 1.19 | 10 | 27 | 1.6 | 1.7 |
| heatwave2003 | `anomaly` t2m, Paris, vs 1979-2002 | 24.39 | 128 | 775 | 6.7 | 6.8 |
| heatwave2003 | `anomaly` t2m, Europe box, vs 1979-2002 | 99.26 | 373 | 4650 | 21.6 | 21.7 |
| heatwave2003 | same again (reference years cached) | 4.13 | 14 | 186 | 2.3 | 2.4 |
| greatstorm1987 | `field_map` msl | 0.29 | 15 | 6 | 1.0 | 1.1 |
| greatstorm1987 | `animate` i10fg hourly (25 frames) | 0.56 | 15 | 12 | 0.6 | 3.5 |
| greatstorm1987 | `storm_track` | 0.54 | 24 | 24 | 0.4 | 0.6 |
| atmospheric_river | `animate` tcwv 3-hourly (56 frames) | 2.60 | 43 | 140 | 10.7 | 16.6 |
| northsea_energy | `timeseries` ws100 daily mean, 4 months | 7.42 | 44 | 242 | 2.3 | 3.5 |
| northsea_energy | `timeseries` ssrd daily mean, 4 months | 2.42 | 20 | 121 | 0.4 | 0.8 |
| northsea_energy | `animate` ws100 daily mean (7 frames) | 1.56 | 22 | 56 | 3.8 | 4.5 |
| tornado2011 | `field_map` cape | 0.36 | 11 | 4 | 1.0 | 1.1 |
| tornado2011 | `animate` cape hourly (25 frames) | 0.42 | 10 | 8 | 0.7 | 3.5 |
| elnino1997 | `anomaly` sst, tropical Pacific, vs 1979-1996 | 59.55 | 1125 | 5852 | 34.3 | 34.3 |
| elnino1997 | `anomaly` sst, Niño 3.4 box, vs 1979-1996 | 16.16 | 279 | 1254 | 6.9 | 7.0 |

What the numbers say:

- A storm-sized question (a region, a week, hourly) costs 0.4-3 MB and a few seconds. Drawing
  a long GIF takes longer than fetching its data.
- Climatologies are the expensive part: one window per reference year. 24 Augusts over
  Western Europe is 99 MB; the same call again reads only the period (4 MB), because the
  reference years are cached on disk.
- Long monthly series pay the month index (~256 kB per variable-month in that run, ~192 kB
  now) on top of the data: about a third of the 68 MB Gulf Stream run.
- SST is cheap: about 9 kB per open-ocean tile-day and nothing over land, so the El Niño
  maps cost 16-60 MB even with 18 reference years (read every third day, `day_stride=3`).

## 1. Hurricane Katrina, 24-30 August 2005

> Show me how Hurricane Katrina evolved, 24-30 August 2005.

`list_coverage`, then `storm_track(2005-08-24, 2005-08-30, [-98, 18, -72, 38])` and
`animate(i10fg, same period and box, step="hourly")`.

The track starts in the Bahamas (23.75° N, 75.5° W, 1009.7 hPa), crosses south Florida on
the 25th-26th, deepens over the Gulf and reaches its ERA5 minimum of **933.2 hPa** at 10 UTC
on 29 August at 29.0° N, 89.5° W, at landfall; the strongest gust near the centre is
**56.4 m/s** at 06 UTC. ERA5 is too weak in the core, as the tools say: the observed
minimum was about 902 hPa on 28 August. Use ERA5 for the track, the timing and the size of
the wind field, not for peak intensity.

![Katrina track over the period's maximum gust](img/katrina-track.png)
![Katrina pressure and gust](img/katrina-pressure.png)
![Katrina gusts, 6 of 168 frames](img/katrina-gust-strip.png)

## 2. The Gulf Stream

> Show the Gulf Stream off the US east coast: day by day through 2010, and month by month
> over several years.

`animate(sst, 2010-01-01, 2010-12-31, [-82, 25, -55, 45], step="daily", hour=12)` and
`animate(sst, 2008-01-01, 2014-12-31, same box, step="monthly")`. ERA5 SST is a daily
analysis, so hourly steps would add bytes and nothing else.

The daily run shows an **ERA5 artefact**: at 36.25° N, 71.5° W the SST jumps from 22.8 °C
on 5 May 2010 to **40.5 °C** on 6 May and decays over a week. ARCO-ERA5 has the same values
(checked), so it is in ERA5, not in the compression; Névé reproduces it within its 0.01 K
bound. A reminder that these are reanalysis values, not observations.

![Gulf Stream, monthly means 2008-2014](img/gulfstream-monthly-strip.png)

## 3. The 2003 European heatwave

> How hot was the 2003 European heatwave in Paris, and how unusual was August 2003
> compared with 1979-2002?

`timeseries(t2m, 48.86, 2.35, 2003-07-25, 2003-08-20)`, then `anomaly(t2m, 2003-08-01,
2003-08-31, "1979-2002")` at the point and over `[-10, 36, 25, 56]`.

At the grid point 48.75° N, 2.25° E ERA5 peaks at **38.2 °C** on 12 August at 15 UTC.
August 2003 averaged **22.8 °C** against 18.6 °C in 1979-2002: **+4.2 °C**, warmer than every
reference August (+3.2 standard deviations of the yearly means). Over the box the anomaly is
+2.4 °C (plain grid-point mean, measured before box means were area-weighted), centred on
France at about +5 °C.

![t2m anomaly, August 2003 vs 1979-2002](img/europe-t2m-anomaly-aug2003.png)

## 4. The Great Storm, 15-16 October 1987

> Show the Great Storm of 15-16 October 1987 over southern England and the Channel.

`field_map(msl, 1987-10-16T03, [-12, 43, 10, 58])`, `animate(i10fg, 1987-10-15T12 ..
1987-10-16T12, hourly)`, `storm_track(1987-10-15T12, 1987-10-16T18, [-15, 40, 15, 62])`.

At 03 UTC the centre is **956 hPa** over southern England (51.25° N, 2.5° W); ERA5's deepest
point is 951.4 hPa at 22 UTC on the 15th off Brittany. Gusts peak at **41.3 m/s** at 03 UTC
over the eastern Channel (50.25° N, 0.75° W); observed gusts exceeded 50 m/s locally.

![msl, 16 October 1987 03 UTC](img/greatstorm-msl.png)

## 5. Atmospheric river, California, February 2017

> Show the atmospheric river that hit California around 7-10 February 2017.

`animate(tcwv, 2017-02-05, 2017-02-11, [-175, 10, -110, 50], step="3h")`: 56 frames,
2.6 MB. A narrow band of moist air (total column water vapour 30-40 kg/m², against 5-15
kg/m² either side) runs from near Hawaii to northern California from 6 to 10 February.

![Total column water vapour, 6 of 56 frames](img/ar-tcwv-strip.png)

## 6. A calm, dark North Sea week (energy)

> Find a low-wind, low-sun winter week in the North Sea before 2017 (wind at 100 m and
> solar radiation).

`timeseries(ws100, 54.75, 2.0, 2015-11-01, 2016-02-29, step="daily_mean")` (wind speed from
`u100`/`v100`, bound ±0.14 m/s) and the same for `ssrd`; then, among 7-day windows with
below-average sun, the one with the lowest wind, animated over `[-5, 50, 12, 62]`.

At Dogger Bank the winter averaged 13.2 m/s at 100 m and 34.5 W/m² of sunshine. The week
**15-21 January 2016** averaged 8.8 m/s (66 %) with 32.2 W/m²; the calmest single day was
27 February (3.1 m/s), but by then the sun is three times stronger than in December.

## 7. US tornado outbreak, 27 April 2011

> What did the atmosphere look like over the US Plains during the 27 April 2011 tornado
> outbreak?

`field_map(cape, 2011-04-27T21, [-105, 25, -78, 45])` and an hourly `animate`. CAPE reaches
**3,566 J/kg** at 21 UTC over Mississippi (32.25° N, 90.25° W), the fuel the storms fed on.
ERA5 cannot show the tornadoes or the storms themselves, only their environment.

## 8. El Niño 1997-98

> How strong was the 1997-98 El Niño in sea-surface temperature, against 1979-1996?

`anomaly(sst, 1997-12-01, 1997-12-31, "1979-1996", bbox, day_stride=3)` over the tropical
Pacific `[140, -20, -80, 20]` (crossing the dateline) and over the Niño 3.4 box
`[-170, -5, -120, 5]`.

December 1997 in Niño 3.4 averaged **29.4 °C** against 26.6 °C: **+2.8 °C**, above all 18
reference Decembers. The map shows the warm tongue along the equator, over +5 °C off Peru.

![SST anomaly, December 1997 vs 1979-1996](img/elnino-sst-anomaly-dec1997.png)

## Not run yet

As of 12 December 2026, 1979-01 to 2026-08 is published for the standard and fine profiles of
15 variables; `tp` (rain), `sp` (surface pressure), `tcc` (cloud cover) and the compact
profile are being built. `list_coverage` always says what is published, and the tools
refuse unpublished months before downloading anything.

- Pacific Northwest heat dome, June 2021 (`t2m`), and the Texas freeze, February 2021:
  published, not run for this page yet.
- Storm Ciarán, November 2023, waves (`swh`): same.
- Warming 1979-2026 (`t2m` yearly anomalies): the whole record is published; not run yet.
- Anything with rain (`tp`), surface pressure (`sp`) or cloud cover (`tcc`), or the compact
  profile: once published.
