# ERA5 compression benchmark: pick and mix

Global 0.25° grid (721 × 1440), hourly, 7 days from 20 January 2025, coded in 24-hour chunks so any single day can be decoded alone. Sizes are bits per value (per grid point per hour). For comparison: float32 is 32, ERA5's own 16-bit packing is 16, and CEDA's files work out at about 14.

Every number below comes from decoding and checking every value. A codec is listed only if it kept the bound at every point on every day, allowing for float32 rounding (at most half a float32 step on top of the bound). Our codecs go further: they keep the bound exactly, with no rounding allowance (see 'Strict bound' below).

## Best codec per variable and tier

Each cell: bits per value, codec. Physical limits (rain >= 0, cloud <= 1) are not used to rule a codec out: for third-party codecs, clamping at read time fixes them for free (see below).

| var | tier 0 | tier 1 | tier 2 | tier 3 | tier 4 |
|---|---|---|---|---|---|
| t2m | 1 K: **0.176** hier2 | 0.5 K: **0.332** hier2 | 0.1 K: **1.059** hier2 | 0.05 K: **1.572** hier2 | 0.01 K: **3.046** ctx |
| d2m | 1 K: **0.185** hier2 | 0.5 K: **0.366** hier2 | 0.1 K: **1.244** hier2 | 0.05 K: **1.840** hier2 | 0.01 K: **3.489** ctx |
| skt | 1 K: **0.188** hier2 | 0.5 K: **0.332** hier2 | 0.1 K: **0.941** hier2 | 0.05 K: **1.343** hier2 | 0.01 K: **2.338** ctx3 |
| sst | 1 K: **0.011** hier2 | 0.5 K: **0.019** hier2 | 0.1 K: **0.070** ctx | 0.05 K: **0.092** ctx | 0.01 K: **0.170** ctx |
| u10 | 1 m/s: **0.153** hier2 | 0.5 m/s: **0.327** hier2 | 0.1 m/s: **1.174** hier2 | 0.05 m/s: **1.743** hier2 | 0.01 m/s: **3.321** ctx |
| v10 | 1 m/s: **0.152** hier2 | 0.5 m/s: **0.321** hier2 | 0.1 m/s: **1.146** hier2 | 0.05 m/s: **1.701** hier2 | 0.01 m/s: **3.301** ctx |
| u100 | 1 m/s: **0.183** hier2 | 0.5 m/s: **0.372** hier2 | 0.1 m/s: **1.244** hier2 | 0.05 m/s: **1.818** hier2 | 0.01 m/s: **3.403** ctx |
| v100 | 1 m/s: **0.179** hier2 | 0.5 m/s: **0.363** hier2 | 0.1 m/s: **1.216** hier2 | 0.05 m/s: **1.778** hier2 | 0.01 m/s: **3.392** ctx |
| i10fg | 1 m/s: **0.265** hier2 | 0.5 m/s: **0.518** hier2 | 0.1 m/s: **1.604** hier2 | 0.05 m/s: **2.276** hier2 | 0.01 m/s: **3.967** ctx |
| msl | 1 hPa: **0.080** sz3-xyt | 0.5 hPa: **0.193** sz3 | 0.1 hPa: **0.652** hier2 | 0.05 hPa: **0.970** hier2 | 0.01 hPa: **2.041** ctx3 |
| sp | 1 hPa: **0.331** hier2 | 0.5 hPa: **0.513** hier2 | 0.1 hPa: **1.114** hier2 | 0.05 hPa: **1.395** ctx3 | 0.01 hPa: **2.302** ctx3 |
| tcc | 0.1 (fraction): **0.540** hier2 | 0.05 (fraction): **0.878** hier2 | 0.01 (fraction): **2.105** hier2 | 0.005 (fraction): **2.752** ctx | 0.001 (fraction): **4.432** ctx |
| tp | 1 mm: **0.043** hier2 | 0.5 mm: **0.080** hier2 | 0.1 mm: **0.310** hier2 | 0.05 mm: **0.491** hier2 | 0.01 mm: **1.157** hier2 |
| sd | 10 mm w.e.: **0.020** ctx | 5 mm w.e.: **0.029** ctx | 1 mm w.e.: **0.065** ctx | 0.1 mm w.e.: **0.166** ctx | 0.01 mm w.e.: **0.397** ctx |
| tcwv | 1 kg/m2: **0.184** hier2 | 0.5 kg/m2: **0.325** hier2 | 0.1 kg/m2: **1.044** hier2 | 0.05 kg/m2: **1.525** hier2 | 0.01 kg/m2: **3.069** hier2 |
| ssrd | 10 W/m2: **0.435** hier2 | 5 W/m2: **0.649** hier2 | 1 W/m2: **1.372** hier2 | 0.5 W/m2: **1.767** hier2 | 0.1 W/m2: **2.770** ctx |
| cape | 50 J/kg: **0.220** hier2 | 20 J/kg: **0.417** hier2 | 10 J/kg: **0.623** hier2 | 5 J/kg: **0.884** hier2 | 1 J/kg: **1.771** hier2 |
| swh | 0.5 m: **0.021** hier2 | 0.2 m: **0.034** hier2 | 0.1 m: **0.057** hier2 | 0.05 m: **0.101** hier2 | 0.01 m: **0.333** hier2 |

## Our best codec (hier2) against SZ3

SZ3 is run four ways (its default predictor, LORENZO_REG, INTERP, and with the hour axis last) and the best of the four is taken for each variable and tier: a lightly tuned SZ3. Land points in sea-only fields are filled smoothly before SZ3, ZFP and SPERR see them. Ratios below 1 mean hier2 is smaller.

| tier | geometric mean, all vars | median var | byte-weighted | without sst, swh, sd | against default SZ3 (geo. mean) |
|---|---|---|---|---|---|
| 0 | 0.77 | 0.84 | 0.83 | 0.86 | 0.72 |
| 1 | 0.71 | 0.81 | 0.80 | 0.82 | 0.67 |
| 2 | 0.69 | 0.80 | 0.77 | 0.78 | 0.64 |
| 3 | 0.69 | 0.77 | 0.76 | 0.77 | 0.63 |
| 4 | 0.77 | 0.87 | 0.85 | 0.86 | 0.65 |

Per variable (mean over tiers of hier2 / best SZ3):

| sst | swh | sd | skt | sp | ssrd | t2m | cape | d2m | v100 | u100 | tcwv | v10 | u10 | i10fg | tcc | tp | msl |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.24 | 0.41 | 0.66 | 0.73 | 0.75 | 0.78 | 0.79 | 0.81 | 0.82 | 0.82 | 0.83 | 0.83 | 0.83 | 0.84 | 0.84 | 0.86 | 0.88 | 0.92 |

The big wins are on fields that barely change hour to hour or are masked (sea temperature, snow, waves, surface pressure). On ordinary moving fields hier2 is about 10–25 % smaller than the best SZ3 setting. Not yet compared: QoZ, HPEZ, CliZ, EBCC, MGARD, which report gains of the same order over SZ3; whether hier2 beats them is unknown.

## All codecs, per tier

Size relative to the best SZ3 setting (geometric mean over variables).

| codec | tier 0 | tier 1 | tier 2 | tier 3 | tier 4 | ours |
|---|---|---|---|---|---|---|
| quant+dt+pcodec | 2.53 | 2.08 | 1.23 | 1.18 | 1.16 |  |
| zfp | 14.12 | 9.26 | 5.15 | 4.07 | 2.91 |  |
| sperr | 7.90 | 5.68 | 3.60 | 3.74 | 2.70 |  |
| sz3 | 1.07 | 1.07 | 1.08 | 1.09 | 1.18 |  |
| sz3-lr | 1.72 | 1.67 | 1.32 | 1.16 | 1.07 |  |
| sz3-interp | 1.22 | 1.17 | 1.15 | 1.15 | 1.25 |  |
| sz3-xyt | 1.01 | 1.02 | 1.02 | 1.05 | 1.16 |  |
| ctx | 1.74 | 1.37 | 0.90 | 0.80 | 0.77 | yes |
| ctx3 | 1.78 | 1.36 | 0.92 | 0.82 | 0.81 | yes |
| hier2 | 0.77 | 0.71 | 0.69 | 0.69 | 0.77 | yes |

## Strict bound

Share of (variable, day, tier) jobs in which every decoded float32 value was within the bound with no rounding allowance at all. Our codecs (through `safe.py`) aim the codec at bound − ½ float32 step so this holds exactly; turning that off (`strict=False`) saves 0–0.2 % (exp/strict_cost.py), so strict is the default.

| codec | jobs strictly within bound |
|---|---|
| sperr | 66% |
| quant+dt+pcodec | 78% |
| ctx | 100% |
| ctx3 | 100% |
| hier2 | 100% |
| sz3 | 100% |
| sz3-interp | 100% |
| sz3-lr | 100% |
| sz3-xyt | 100% |
| zfp | 100% |

## Physically impossible values (all within the error bound)

Share of points at tier 2 (the middle tier) decoded below zero for variables that cannot be negative, or above 1 for cloud cover. Clamping the decoded values to the physical range at read time removes all of them without breaking the bound (moving a value toward a range the truth lies in can only reduce its error), so this is a cheap fix, not a reason to avoid a codec. Our codecs clamp inside the predictor, so they never produce them. Note that ERA5's own files hold tiny negative values from its 16-bit packing (5 % of rain values, down to −2e-9 m; night sunlight down to −0.25 J/m²); our codecs turn those into 0, which is within every bound.

| codec | below zero | cloud above 1 |
|---|---|---|
| sperr | 6.56% | 0.70% |
| sz3 | 2.67% | 0.55% |
| sz3-2d | 4.02% | 0.60% |
| sz3-interp | 5.13% | 0.76% |
| sz3-lr | 7.02% | 0.90% |
| sz3-xyt | 3.10% | 0.58% |
| zfp | 1.09% | 0.44% |

Shares are of all points of all variables at that tier. A related, smaller effect: our codecs keep most dry points exactly dry, but not all. Within the bound, a few dry points decode as a trace of rain (see exp/RESULTS.md).

## What a global archive would weigh

Per variable, one year of hourly global data, using the physics-safe pick at each tier (GB per year). 1940–2026 is 87 years.

| var | float32 | ERA5 16-bit | tier 0 | tier 1 | tier 2 | tier 3 | tier 4 |
|---|---|---|---|---|---|---|---|
| t2m | 36 | 18 | 0.2 | 0.4 | 1.2 | 1.8 | 3.5 |
| d2m | 36 | 18 | 0.2 | 0.4 | 1.4 | 2.1 | 4.0 |
| skt | 36 | 18 | 0.2 | 0.4 | 1.1 | 1.5 | 2.7 |
| sst | 36 | 18 | 0.0 | 0.0 | 0.1 | 0.1 | 0.2 |
| u10 | 36 | 18 | 0.2 | 0.4 | 1.3 | 2.0 | 3.8 |
| v10 | 36 | 18 | 0.2 | 0.4 | 1.3 | 1.9 | 3.8 |
| u100 | 36 | 18 | 0.2 | 0.4 | 1.4 | 2.1 | 3.9 |
| v100 | 36 | 18 | 0.2 | 0.4 | 1.4 | 2.0 | 3.9 |
| i10fg | 36 | 18 | 0.3 | 0.6 | 1.8 | 2.6 | 4.5 |
| msl | 36 | 18 | 0.1 | 0.2 | 0.7 | 1.1 | 2.3 |
| sp | 36 | 18 | 0.4 | 0.6 | 1.3 | 1.6 | 2.6 |
| tcc | 36 | 18 | 0.6 | 1.0 | 2.4 | 3.1 | 5.0 |
| tp | 36 | 18 | 0.0 | 0.1 | 0.4 | 0.6 | 1.3 |
| sd | 36 | 18 | 0.0 | 0.0 | 0.1 | 0.2 | 0.5 |
| tcwv | 36 | 18 | 0.2 | 0.4 | 1.2 | 1.7 | 3.5 |
| ssrd | 36 | 18 | 0.5 | 0.7 | 1.6 | 2.0 | 3.2 |
| cape | 36 | 18 | 0.2 | 0.5 | 0.7 | 1.0 | 2.0 |
| swh | 36 | 18 | 0.0 | 0.0 | 0.1 | 0.1 | 0.4 |
| **all 18** | 655 | 328 | **4** | **7** | **19** | **28** | **51** |

All 18 variables, 1979–2025 (47 years, the satellite era): tier 0 ≈ 0.2 TB, tier 2 ≈ 0.9 TB, tier 4 ≈ 2.4 TB; a 16-bit repacking proxy + zstd (what a 16-bit distribution costs; not lossless against the input) ≈ 8.3 TB. Whole record 1940–2026 (87 years): tier 0 ≈ 0.3 TB, tier 2 ≈ 1.7 TB, tier 4 ≈ 4.4 TB.

These multiply up one January week. Other seasons (summer convection, tropical storms) will differ, so read them as ± 30 % or so until more weeks are measured.

## Speed (one 24-hour global chunk, one core, seconds)

Timed while 18 benchmark workers shared the CPU, so absolute times are pessimistic; the ranking holds. See the retrieval section for clean timings of real reads.

| codec | encode | decode |
|---|---|---|
| sz3 | 0.22 | 0.10 |
| zfp | 0.22 | 0.13 |
| sz3-interp | 0.23 | 0.12 |
| sz3-xyt | 0.25 | 0.10 |
| quant+dt+pcodec | 0.31 | 0.12 |
| sz3-lr | 0.40 | 0.15 |
| hier2 | 1.29 | 0.92 |
| ctx | 1.48 | 1.14 |
| ctx3 | 1.73 | 1.35 |
| sperr | 1.77 | 0.89 |

## Read times: t2m at 0.1 K (seconds, one core, local NVMe)

Each chunk is a separate file; a read decodes every chunk it touches. All reads verified against the bound: yes.

| layout | codec | point, 1 week (Leeds) | UK region, 1 day | globe, 1 hour | globe, 1 day | bits/value |
|---|---|---|---|---|---|---|
| day x globe | hier2 | 4.935 | 0.709 | 0.711 | 0.824 | 1.058 |
| day x globe | sz3 | 0.578 | 0.083 | 0.087 | 0.182 | 1.496 |
| day x globe | zfp | 0.837 | 0.120 | 0.124 | 0.226 | 6.388 |
| day x globe | quant+dt+pcodec | 0.603 | 0.084 | 0.088 | 0.196 | 1.710 |
| day x globe | ctx3 | 7.921 | 1.135 | 1.147 | 1.253 | 1.291 |
| day x 8x8 tiles | hier2 | 0.074 | 0.022 | 0.678 | 0.791 | 1.052 |
| day x 8x8 tiles | sz3 | 0.009 | 0.003 | 0.081 | 0.192 | 1.543 |
| day x 8x8 tiles | zfp | 0.015 | 0.004 | 0.134 | 0.243 | 6.499 |
| day x 8x8 tiles | quant+dt+pcodec | 0.009 | 0.003 | 0.086 | 0.196 | 1.727 |
| day x 8x8 tiles | ctx3 | 0.124 | 0.036 | 1.158 | 1.271 | 1.292 |
| day x 16x16 tiles | hier2 | 0.020 | 0.011 | 0.694 | 0.829 | 1.064 |
| day x 16x16 tiles | sz3 | 0.003 | 0.002 | 0.088 | 0.208 | 1.559 |
| day x 16x16 tiles | zfp | 0.004 | 0.003 | 0.145 | 0.264 | 6.804 |
| day x 16x16 tiles | quant+dt+pcodec | 0.003 | 0.002 | 0.088 | 0.210 | 1.754 |
| day x 16x16 tiles | ctx3 | 0.033 | 0.019 | 1.171 | 1.286 | 1.311 |
| 6h x 16x16 tiles | hier2 | 0.021 | 0.012 | 0.183 | 0.843 | 1.186 |
| 6h x 16x16 tiles | sz3 | 0.004 | 0.002 | 0.036 | 0.250 | 1.677 |
| 6h x 16x16 tiles | zfp | 0.006 | 0.004 | 0.055 | 0.344 | 8.566 |
| 6h x 16x16 tiles | quant+dt+pcodec | 0.004 | 0.002 | 0.034 | 0.252 | 1.941 |
| 6h x 16x16 tiles | ctx3 | 0.033 | 0.019 | 0.297 | 1.308 | 1.386 |

## Read times: tp at 0.1 mm (seconds, one core, local NVMe)

Each chunk is a separate file; a read decodes every chunk it touches. All reads verified against the bound: yes.

| layout | codec | point, 1 week (Leeds) | UK region, 1 day | globe, 1 hour | globe, 1 day | bits/value |
|---|---|---|---|---|---|---|
| day x globe | hier2 | 3.998 | 0.573 | 0.576 | 0.690 | 0.310 |
| day x globe | sz3 | 0.291 | 0.042 | 0.046 | 0.154 | 0.353 |
| day x globe | zfp | 0.451 | 0.065 | 0.069 | 0.177 | 2.584 |
| day x globe | quant+dt+pcodec | 0.611 | 0.085 | 0.090 | 0.193 | 0.713 |
| day x globe | ctx3 | 5.180 | 0.740 | 0.744 | 0.842 | 0.353 |
| day x 8x8 tiles | hier2 | 0.068 | 0.018 | 0.559 | 0.669 | 0.318 |
| day x 8x8 tiles | sz3 | 0.006 | 0.002 | 0.050 | 0.158 | 0.363 |
| day x 8x8 tiles | zfp | 0.012 | 0.003 | 0.072 | 0.180 | 2.627 |
| day x 8x8 tiles | quant+dt+pcodec | 0.009 | 0.003 | 0.080 | 0.187 | 0.674 |
| day x 8x8 tiles | ctx3 | 0.103 | 0.025 | 0.787 | 0.910 | 0.356 |
| day x 16x16 tiles | hier2 | 0.018 | 0.009 | 0.560 | 0.693 | 0.329 |
| day x 16x16 tiles | sz3 | 0.002 | 0.001 | 0.056 | 0.188 | 0.381 |
| day x 16x16 tiles | zfp | 0.004 | 0.002 | 0.081 | 0.212 | 2.751 |
| day x 16x16 tiles | quant+dt+pcodec | 0.002 | 0.002 | 0.079 | 0.210 | 0.648 |
| day x 16x16 tiles | ctx3 | 0.026 | 0.013 | 0.760 | 0.886 | 0.365 |
| 6h x 16x16 tiles | hier2 | 0.019 | 0.010 | 0.149 | 0.711 | 0.369 |
| 6h x 16x16 tiles | sz3 | 0.004 | 0.002 | 0.029 | 0.227 | 0.465 |
| 6h x 16x16 tiles | zfp | 0.005 | 0.003 | 0.034 | 0.243 | 3.460 |
| 6h x 16x16 tiles | quant+dt+pcodec | 0.004 | 0.002 | 0.030 | 0.233 | 0.684 |
| 6h x 16x16 tiles | ctx3 | 0.026 | 0.013 | 0.197 | 0.896 | 0.382 |

## Reference sizes (bits per value)

float32+zstd is lossless. The 16-bit column re-packs each hour from its own min/max, as ERA5's files do; it rounds our float32 input again (t2m: up to 0.00076 K), so it is a size proxy for a 16-bit distribution, not a lossless copy.

| var | float32+zstd | 16-bit repack proxy + zstd |
|---|---|---|
| cape | 10.69 | 5.38 |
| d2m | 16.11 | 10.31 |
| i10fg | 21.88 | 11.81 |
| msl | 13.19 | 9.24 |
| sd | 2.00 | 1.16 |
| skt | 16.08 | 9.92 |
| sp | 15.82 | 9.34 |
| ssrd | 11.22 | 6.18 |
| sst | 9.13 | 6.31 |
| swh | 11.17 | 5.76 |
| t2m | 16.02 | 10.01 |
| tcc | 16.37 | 10.48 |
| tcwv | 19.01 | 10.11 |
| tp | 9.41 | 4.77 |
| u10 | 23.11 | 11.14 |
| u100 | 23.01 | 10.96 |
| v10 | 23.36 | 11.17 |
| v100 | 23.41 | 11.02 |
