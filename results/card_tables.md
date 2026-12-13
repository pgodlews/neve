# Névé against other codecs: 1 % stratified sample of ERA5 days

* valid: the codec ran, kept the missing-value mask, and every error is within the
  bound (max |error| / bound <= 1).
* did not meet the bound: ran, but some error exceeded the bound. Not compared on size.
* not comparable: the codec cannot code the field as given (changes the missing-value
  mask, or refuses missing values). Not compared on size.
* EBCC ran on every 5th sampled variable-day (sample index % 5 == 0); its rows outside
  that subset are dropped so its counts refer to one even subset.
* size ratio = competitor bytes / Névé bytes on the same case, over the cases where both
  are valid; > 1 means Névé is smaller.

3078 variable-days, 2835 dates from 1979-01-13 to 2026-08-31; bounds: tiers [0, 2, 4] of each variable (tier 0 is the loosest).

## Outcome per codec (all variables and bounds)

| Codec | Cases | Valid | Did not meet the bound | Worst error / bound | Not comparable |
|---|---:|---:|---:|---:|---:|
| Névé | 9234 | 100 % | 0 | - | 0 |
| SZ3 | 9234 | 100 % | 0 | - | 0 |
| SZ3 2-D | 9234 | 100 % | 0 | - | 0 |
| SZ3 Lorenzo/regression | 9234 | 100 % | 0 | - | 0 |
| SZ3 interpolation | 9234 | 100 % | 0 | - | 0 |
| SZ3 x-y-t order | 9234 | 100 % | 0 | - | 0 |
| ZFP | 9234 | 100 % | 0 | - | 0 |
| SPERR | 9234 | 62 % | 3475 | 1.001x | 0 |
| EBCC | 1848 | 88 % | 30 | 15.26x | 192 |
| Open-Meteo | 9234 | 66 % | 3144 | 1.049x | 0 |

## Smallest valid codec per case

| Bound | Cases | Névé smallest | Next most often smallest |
|---|---:|---:|---|
| tier 0 | 3078 | 61 % | SZ3 x-y-t order (19 %) |
| tier 2 | 3078 | 94 % | SZ3 (5 %) |
| tier 4 | 3078 | 100 % | SZ3 Lorenzo/regression (0 %) |
| all | 9234 | 85 % | |
| published bounds only | 8208 | 88 % | |

Cases where no other codec met the bound, so Névé is smallest by default: 0 of 9234.

Overshoots (EBCC median 15.3x the bound, worst 15.3x the bound; Open-Meteo median 0.006 % over, worst 4.904 % over; SPERR median 0.006 % over, worst 0.136 % over). Counting every case within 1.002x the bound as valid changes the smallest codec in 0 of 9234 cases (Névé smallest: 85 %).

## Per variable

Bits per value for Névé (median over sampled days; 32 = uncompressed float32), and the median size of the smallest valid competitor on the same case relative to Névé (> 1: Névé smaller), with the share of cases where Névé is smaller.

Each bound is followed by the profiles that publish it (C compact, S standard, F fine); a bound without letters is benchmarked but not published. Standard publishes msl and sp at 5 Pa, sd at 0.1 mm w.e. and swh at 5 cm (tier 3), which the sample did not cover.

| Variable | tier 0 bound | Névé bits/value | best other / Névé | tier 2 bound | Névé bits/value | best other / Névé | tier 4 bound | Névé bits/value | best other / Névé |
|---|---|---:|---:|---|---:|---:|---|---:|---:|
| cape | 50 J/kg (C) | 0.29 | 1.12 (100 %) | 10 J/kg (S) | 0.77 | 1.22 (100 %) | 1 J/kg (F) | 2.03 | 1.27 (100 %) |
| d2m | 1 K (C) | 0.21 | 1.01 (88 %) | 0.1 K (S) | 1.26 | 1.29 (100 %) | 0.01 K (F) | 3.68 | 1.13 (100 %) |
| i10fg | 1 m/s (C) | 0.30 | 1.02 (99 %) | 0.1 m/s (S) | 1.64 | 1.20 (100 %) | 0.01 m/s (F) | 4.25 | 1.10 (100 %) |
| msl | 100 Pa (C) | 0.12 | 0.68 (0 %) | 10 Pa | 0.66 | 1.15 (100 %) | 1 Pa (F) | 2.14 | 1.15 (100 %) |
| sd | 0.01 m w.e. | 0.04 | 1.20 (60 %) | 0.001 m w.e. (C) | 0.08 | 1.31 (81 %) | 1e-05 m w.e. (F) | 0.34 | 1.06 (98 %) |
| skt | 1 K (C) | 0.20 | 1.19 (100 %) | 0.1 K (S) | 0.88 | 1.46 (100 %) | 0.01 K (F) | 2.51 | 1.28 (100 %) |
| sp | 100 Pa (C) | 0.34 | 1.28 (100 %) | 10 Pa | 1.07 | 1.63 (100 %) | 1 Pa (F) | 2.51 | 1.06 (100 %) |
| ssrd | 36000 J/m2 per hour (C) | 0.45 | 0.93 (0 %) | 3600 J/m2 per hour (S) | 1.40 | 1.05 (100 %) | 360 J/m2 per hour (F) | 2.87 | 1.13 (100 %) |
| sst | 1 K | 0.03 | 1.08 (63 %) | 0.1 K (C) | 0.08 | 3.15 (100 %) | 0.01 K (SF) | 0.20 | 4.13 (100 %) |
| swh | 0.5 m | 0.04 | 0.83 (19 %) | 0.1 m (C) | 0.08 | 1.98 (100 %) | 0.01 m (F) | 0.37 | 2.05 (100 %) |
| t2m | 1 K (C) | 0.20 | 1.03 (100 %) | 0.1 K (S) | 1.07 | 1.34 (100 %) | 0.01 K (F) | 3.22 | 1.15 (100 %) |
| tcc | 0.1 (fraction) (C) | 0.55 | 1.05 (100 %) | 0.01 (fraction) (S) | 2.10 | 1.16 (100 %) | 0.001 (fraction) (F) | 4.42 | 1.15 (100 %) |
| tcwv | 1 kg/m2 (C) | 0.21 | 1.00 (42 %) | 0.1 kg/m2 (S) | 1.10 | 1.24 (100 %) | 0.01 kg/m2 (F) | 3.15 | 1.18 (100 %) |
| tp | 0.001 m | 0.18 | 0.26 (0 %) | 0.0001 m (CS) | 0.47 | 0.80 (16 %) | 1e-05 m (F) | 1.36 | 1.10 (100 %) |
| u10 | 1 m/s (C) | 0.18 | 0.95 (16 %) | 0.1 m/s (S) | 1.20 | 1.20 (100 %) | 0.01 m/s (F) | 3.54 | 1.10 (100 %) |
| u100 | 1 m/s (C) | 0.21 | 1.04 (94 %) | 0.1 m/s (S) | 1.28 | 1.21 (100 %) | 0.01 m/s (F) | 3.65 | 1.10 (100 %) |
| v10 | 1 m/s (C) | 0.18 | 0.95 (14 %) | 0.1 m/s (S) | 1.18 | 1.20 (100 %) | 0.01 m/s (F) | 3.47 | 1.11 (100 %) |
| v100 | 1 m/s (C) | 0.21 | 1.04 (95 %) | 0.1 m/s (S) | 1.26 | 1.21 (100 %) | 0.01 m/s (F) | 3.60 | 1.11 (100 %) |

## Where competitors were not compared

Counts of cases per variable (all bounds) that a codec could not be compared on. SZ3 counts the five SZ3 configurations together.

| Variable | SZ3: over bound / not comparable | ZFP: over bound / not comparable | SPERR: over bound / not comparable | EBCC: over bound / not comparable | Open-Meteo: over bound / not comparable |
|---|---:|---:|---:|---:|---:|
| cape | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| d2m | 0 / 0 | 0 / 0 | 342 / 0 | 0 / 0 | 337 / 0 |
| i10fg | 0 / 0 | 0 / 0 | 283 / 0 | 0 / 0 | 214 / 0 |
| msl | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 |
| sd | 0 / 0 | 0 / 0 | 511 / 0 | 28 / 0 | 249 / 0 |
| skt | 0 / 0 | 0 / 0 | 342 / 0 | 0 / 0 | 338 / 0 |
| sp | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| ssrd | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 185 / 0 |
| sst | 0 / 0 | 0 / 0 | 342 / 0 | 0 / 108 | 331 / 0 |
| swh | 0 / 0 | 0 / 0 | 11 / 0 | 0 / 84 | 90 / 0 |
| t2m | 0 / 0 | 0 / 0 | 342 / 0 | 0 / 0 | 338 / 0 |
| tcc | 0 / 0 | 0 / 0 | 171 / 0 | 0 / 0 | 0 / 0 |
| tcwv | 0 / 0 | 0 / 0 | 334 / 0 | 0 / 0 | 248 / 0 |
| tp | 0 / 0 | 0 / 0 | 7 / 0 | 0 / 0 | 43 / 0 |
| u10 | 0 / 0 | 0 / 0 | 184 / 0 | 0 / 0 | 186 / 0 |
| u100 | 0 / 0 | 0 / 0 | 222 / 0 | 1 / 0 | 202 / 0 |
| v10 | 0 / 0 | 0 / 0 | 176 / 0 | 0 / 0 | 184 / 0 |
| v100 | 0 / 0 | 0 / 0 | 208 / 0 | 0 / 0 | 199 / 0 |

## Values outside physical limits (valid cases only)

Share of valid cases with any value below 0 for a variable that cannot be negative, or any cloud cover above 1. ERA5 itself holds a few tiny negatives on some days (rain stored as -1.9e-9 m for dry, night-time sunlight just below 0), which a codec that keeps them within the bound also counts here; Névé clamps to the physical range. Rain's dry/wet pattern is measured separately below, with a definition of dry that covers ERA5's packing offsets.

| Codec | below 0 (cape, sd, ssrd, tp, tcwv, swh, i10fg) | tcc above 1 |
|---|---:|---:|
| Névé | 0 % | 0 % |
| SZ3 | 78 % | 100 % |
| SZ3 2-D | 78 % | 100 % |
| SZ3 Lorenzo/regression | 78 % | 100 % |
| SZ3 interpolation | 78 % | 100 % |
| SZ3 x-y-t order | 78 % | 100 % |
| ZFP | 61 % | 100 % |
| SPERR | 91 % | 100 % |
| EBCC | 62 % | 100 % |
| Open-Meteo | 0 % | 0 % |

## Lossless reference

Median bits per value over all sampled variable-days (exact, no error).

| Codec | bits/value | ratio to float32 |
|---|---:|---:|
| Blosc LZ4 | 18.11 | 1.8x |
| pcodec | 11.97 | 2.7x |
| float32 + zstd | 15.83 | 2.0x |
| Névé tier 0 (for comparison) | 0.21 | 155.8x |
| Névé tier 2 (for comparison) | 1.08 | 29.6x |
| Névé tier 4 (for comparison) | 2.95 | 10.9x |

## Rain: daily totals and the dry/wet pattern

Every rain (tp) day of the sample (171 days, 1979-03-08 to 2026-07-09), whole globe, 24 hours. Total: the area-weighted global rain of the day against ERA5's. A point-hour changed from dry (at most 1e-8 m) to wet, or wet to dry, counts once; values below 0 are negative rain. Névé is the published coding; 'Névé without the wet/dry map' is the same coder with the map turned off. Failed runs: 0.

| Bound | Codec | bits/value | total off by (median / worst) | days with dry→wet | dry→wet points per day (median) | wet→dry (median) | days with negative rain |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.1 mm | Névé | 0.47 | 0.009 % / 0.041 % | 0 % | 0 | 252 | 0 % |
| 0.1 mm | Névé without the wet/dry map | 0.35 | 5.629 % / 6.339 % | 100 % | 5,269 | 12,005,780 | 0 % |
| 0.1 mm | SZ3 | 0.38 | 3.663 % / 5.547 % | 100 % | 5,022,723 | 1,546,820 | 100 % |
| 0.01 mm | Névé | 1.37 | 0.001 % / 0.006 % | 0 % | 0 | 716 | 0 % |
| 0.01 mm | Névé without the wet/dry map | 1.26 | 0.230 % / 0.313 % | 100 % | 42,165 | 5,050,140 | 0 % |
| 0.01 mm | SZ3 | 1.52 | 0.301 % / 0.424 % | 100 % | 4,643,804 | 745,588 | 100 % |

A day has 24 x 721 x 1440 = 24,917,760 point-hours.

### By how ERA5 stores dry on the day

ERA5 stores dry as 0, -1.86e-9 m or +1.86e-9 m depending on the day (rarely +-0.93e-9 or +-3.73e-9 m), a packing offset; the smallest real rain is about 5e-7 m. Névé's wet/dry map treats values at or below 1e-8 m as dry, so dry decodes as exactly 0 on every kind of day. Rain published before neve 0.4.0 used 0 as the threshold, so on the days stored above 0 its dry points decoded as drizzle up to the bound; all rain was re-encoded with the threshold, and results/rain_dry_changes.csv.gz lists the 2,847 of 17,410 days that changed.

| ERA5 dry stored as | Days | Bound | Codec | days with dry→wet | largest value on a dry point (median / worst) | total off by (median) |
|---|---:|---|---|---:|---:|---:|
| -3.73e-09 | 1 | 0.1 mm | Névé | 0 % | 0 / 0 mm | 0.011 % |
| -3.73e-09 | 1 | 0.1 mm | Névé without the wet/dry map | 100 % | 0.1 / 0.1 mm | 5.438 % |
| -3.73e-09 | 1 | 0.1 mm | SZ3 | 100 % | 0.1 / 0.1 mm | 3.820 % |
| -3.73e-09 | 1 | 0.01 mm | Névé | 0 % | 0 / 0 mm | 0.003 % |
| -3.73e-09 | 1 | 0.01 mm | Névé without the wet/dry map | 100 % | 0.01 / 0.01 mm | 0.230 % |
| -3.73e-09 | 1 | 0.01 mm | SZ3 | 100 % | 0.01 / 0.01 mm | 0.281 % |
| -1.86e-09 | 21 | 0.1 mm | Névé | 0 % | 0 / 0 mm | 0.007 % |
| -1.86e-09 | 21 | 0.1 mm | Névé without the wet/dry map | 100 % | 0.1 / 0.1 mm | 5.643 % |
| -1.86e-09 | 21 | 0.1 mm | SZ3 | 100 % | 0.1 / 0.1 mm | 3.546 % |
| -1.86e-09 | 21 | 0.01 mm | Névé | 0 % | 0 / 0 mm | 0.002 % |
| -1.86e-09 | 21 | 0.01 mm | Névé without the wet/dry map | 100 % | 0.01 / 0.01 mm | 0.223 % |
| -1.86e-09 | 21 | 0.01 mm | SZ3 | 100 % | 0.01 / 0.01 mm | 0.292 % |
| -9.31e-10 | 2 | 0.1 mm | Névé | 0 % | 0 / 0 mm | 0.010 % |
| -9.31e-10 | 2 | 0.1 mm | Névé without the wet/dry map | 100 % | 0.1 / 0.1 mm | 5.716 % |
| -9.31e-10 | 2 | 0.1 mm | SZ3 | 100 % | 0.1 / 0.1 mm | 3.697 % |
| -9.31e-10 | 2 | 0.01 mm | Névé | 0 % | 0 / 0 mm | 0.001 % |
| -9.31e-10 | 2 | 0.01 mm | Névé without the wet/dry map | 100 % | 0.01 / 0.01 mm | 0.197 % |
| -9.31e-10 | 2 | 0.01 mm | SZ3 | 100 % | 0.01 / 0.01 mm | 0.369 % |
| 0.0 | 120 | 0.1 mm | Névé | 0 % | 0 / 0 mm | 0.009 % |
| 0.0 | 120 | 0.1 mm | Névé without the wet/dry map | 100 % | 0.1 / 0.1 mm | 5.576 % |
| 0.0 | 120 | 0.1 mm | SZ3 | 100 % | 0.1 / 0.1 mm | 3.681 % |
| 0.0 | 120 | 0.01 mm | Névé | 0 % | 0 / 0 mm | 0.001 % |
| 0.0 | 120 | 0.01 mm | Névé without the wet/dry map | 100 % | 0.01 / 0.01 mm | 0.230 % |
| 0.0 | 120 | 0.01 mm | SZ3 | 100 % | 0.01 / 0.01 mm | 0.299 % |
| 9.31e-10 | 3 | 0.1 mm | Névé | 0 % | 0 / 0 mm | 0.011 % |
| 9.31e-10 | 3 | 0.1 mm | Névé without the wet/dry map | 100 % | 0.1 / 0.1 mm | 5.725 % |
| 9.31e-10 | 3 | 0.1 mm | SZ3 | 100 % | 0.1 / 0.1 mm | 3.558 % |
| 9.31e-10 | 3 | 0.01 mm | Névé | 0 % | 0 / 0 mm | 0.001 % |
| 9.31e-10 | 3 | 0.01 mm | Névé without the wet/dry map | 100 % | 0.01 / 0.01 mm | 0.247 % |
| 9.31e-10 | 3 | 0.01 mm | SZ3 | 100 % | 0.01 / 0.01 mm | 0.334 % |
| 1.86e-09 | 23 | 0.1 mm | Névé | 0 % | 0 / 0 mm | 0.015 % |
| 1.86e-09 | 23 | 0.1 mm | Névé without the wet/dry map | 100 % | 0.1 / 0.1 mm | 5.699 % |
| 1.86e-09 | 23 | 0.1 mm | SZ3 | 100 % | 0.1 / 0.1 mm | 3.644 % |
| 1.86e-09 | 23 | 0.01 mm | Névé | 0 % | 0 / 0 mm | 0.001 % |
| 1.86e-09 | 23 | 0.01 mm | Névé without the wet/dry map | 100 % | 0.01 / 0.01 mm | 0.238 % |
| 1.86e-09 | 23 | 0.01 mm | SZ3 | 100 % | 0.01 / 0.01 mm | 0.314 % |
| 3.73e-09 | 1 | 0.1 mm | Névé | 0 % | 0 / 0 mm | 0.021 % |
| 3.73e-09 | 1 | 0.1 mm | Névé without the wet/dry map | 100 % | 0.1 / 0.1 mm | 5.670 % |
| 3.73e-09 | 1 | 0.1 mm | SZ3 | 100 % | 0.1 / 0.1 mm | 3.812 % |
| 3.73e-09 | 1 | 0.01 mm | Névé | 0 % | 0 / 0 mm | 0.001 % |
| 3.73e-09 | 1 | 0.01 mm | Névé without the wet/dry map | 100 % | 0.01 / 0.01 mm | 0.192 % |
| 3.73e-09 | 1 | 0.01 mm | SZ3 | 100 % | 0.01 / 0.01 mm | 0.287 % |

