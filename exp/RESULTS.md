# Experiment results (week of 20 January 2025, global, hourly)

## Developing our codec (t2m, day 1, bits per value)

| Step | 1 K | 0.1 K | 0.01 K |
|---|---|---|---|
| SZ3 (3-D), reference | 0.237 | 1.492 | 4.331 |
| ctx: lattice quantisation, blended predictors, range coder | 0.445 | 1.427 | 3.032 |
| ctx2: + distance-to-rounding-boundary context | 0.401 | 1.328 | 3.000 |
| ctx3: quantise the prediction error instead (SZ-style), physical limits | 0.387 | 1.288 | 3.037 |
| hier: hierarchical interpolation (coarse grid first, both-sided) | 0.236 | 1.328 | 3.834 |
| **hier2: hier + continuity candidate (earlier hour moved by neighbours' change)** | **0.177** | **1.051** | 3.173 |

Lessons:
* Snapping values to a fixed lattice before predicting wastes bits: a perfect
  prediction near a rounding boundary still costs a non-zero symbol. Quantising
  the prediction error fixes it.
* One-sided (raster) prediction compounds quantisation noise at coarse tiers;
  interpolating between already-decoded points on both sides averages it out.
* Continuity is worth 20–30 % at every tier for t2m (the variable this was
  developed on). Across variables (review, full week): winds 13–18 %, CAPE
  5–8 %, cloud and radiation about 0, rain 0 to −10 % (it hurts slightly).
  Alone (raster, ctx3) it wins only at the finest tier.

## "Vectors": EOF / SVD patterns (t2m, the whole week, 168 hours)

RMS error left after k patterns, versus predicting each hour from the previous one:

| | k=1 | 5 | 10 | 20 | 40 | previous hour |
|---|---|---|---|---|---|---|
| t2m (K) | 2.45 | 1.30 | 0.79 | 0.42 | 0.24 | 0.63 |
| u10 (m/s) | 2.90 | 1.70 | 1.14 | 0.63 | 0.32 | 0.59 |
| msl (Pa) | 498 | 197 | 109 | 37 | 18 | 61 |

Patterns + residual coded by hier2, error bound kept (bits per value):

| bound | hier2 alone | k=5 | k=20 |
|---|---|---|---|
| 1 K | 0.165 | **0.154** (patterns 0.024 + residual 0.131) | 0.200 |
| 0.1 K | **1.033** | 1.044 | 1.237 |

Patterns help a little (7 %) at coarse tiers and not at all at fine ones, in
this test: the maps cost about as much as they save. Caveats from the review:
the patterns were fitted on the same week and charged in full, the pattern maps
were stored at an arbitrarily tight precision, only t2m was tried, and the
residual alone was 21 % smaller at 1 K (0.131 against 0.165). Patterns fitted
once on climatology (e.g. the average daily cycle) and shared by every chunk
would cost nothing per chunk, so "vectors" are not ruled out; that test is
still to do.

## Value-dependent precision (varbound), verified point by point

| Rule | day | uniform coarse | uniform fine | banded |
|---|---|---|---|---|
| t2m: 0.1 K between −4 and +4 °C (14 % of points), 1 K elsewhere | 20 Jan | 0.177 | 1.051 | **0.326** |
| | 24 Jan | 0.174 | 1.059 | **0.324** |
| i10fg: 0.1 m/s above 20 m/s (1.7 %), 1 m/s elsewhere | 20 Jan | 0.257 | 1.588 | **0.316** |
| | 24 Jan | 0.264 | 1.601 | **0.320** |
| 10 m wind speed: 0.1 m/s where speed > 20 m/s, 1 m/s per component elsewhere | 20 Jan | 0.150 | 1.418 | **0.154** |
| | 24 Jan | 0.151 | 1.422 | **0.157** |

In every case the worst error was exactly at its bound (ratio 1.000), never over.
Correction after review: a value lying exactly on a rule edge could miss its
rule through floating-point rounding (synthetic data: 3 of 7,354 points, up to
100 × the rule bound; none found in real data). The refinement test now pads
the interval by a hair; tests/test_safe.py covers it.
Only 0.03 % of points needed the after-the-fact refinement symbol.

## Precision by place (regions.py + varbound ebmap), t2m, 20 Jan, verified per point

Uniform: 1 K = 0.177, 0.1 K = 1.051 bits/value for the globe.

| Area (0.1 K inside, 1 K outside) | share of globe | whole globe, bits/value | area only at 0.1 K, per day |
|---|---|---|---|
| Great Britain, hand-drawn polygon | 0.06 % | 0.179 | 3.6 kB |
| circle, 300 km around Leeds | 0.06 % | 0.178 | 2.8 kB |
| ellipse 1500 × 600 km over the Alps, tilted 20° | 0.13 % | 0.181 | 9.6 kB |
| box, Europe 35–72°N, 25°W–45°E | 4.03 % | 0.239 | 171 kB |

Worst error / bound was 1.000 inside and outside in every case. The whole globe
at 0.1 K is 3.27 MB per day, so "Great Britain only" is about 900× smaller.

## Contour ("SVG") mode: sized, not built

Isoline crossings per grid point at the coarse tier: t2m 1 K 0.29, msl 1 hPa 0.21,
u10 1 m/s 0.29, tcc 0.1 0.40; 30–58 % of crossings are in the same place an hour
later. hier2 already spends only ~0.6 bits per crossing, below what chain/curve
coders typically need (1–1.5 bits per step), and a contour representation gives up
hier2's freedom to pick the most predictable value inside the bound (the lattice
codec ctx, which has the same restriction, is 2.5× larger at 1 K). Not pursued.

## Codec choice per tile and surface (exp/tile_mix.py), 20 Jan, 16 × 16 tiles

Surface per tile from ERA5's land–sea mask and terrain height: sea, coast, flat
land, mountains (terrain std > 300 m), polar (|lat| > 66°).

| var | tier | best single codec | per-tile pick of 6 codecs | per-tile pick of hier2 / ctx3 |
|---|---|---|---|---|
| t2m | 0 / 2 / 4 | hier2 / hier2 / ctx3 | 1.3 / 1.9 / 1.1 % smaller | 0.0 / 1.9 / 0.8 % |
| u10 | 0 / 2 / 4 | hier2 / hier2 / ctx | 0.4 / 0.3 / 0.5 % | 0.0 / 0.3 / −0.4 % |
| msl | 0 / 2 / 4 | hier2 / hier2 / ctx3 | 10.6 / 0.3 / 3.0 % | −0.1 / 0.1 / 2.9 % |
| tcc | 0 / 2 / 4 | hier2 / hier2 / ctx3 | 1.3 / 1.5 / 0.9 % | 0.1 / 1.3 / 0.5 % |
| tp | 0 / 2 / 4 | hier / hier / hier2 | **12.7** / 3.7 / 1.2 % | 3.9 / −1.2 / 0.8 % |
| ssrd | 0 / 2 / 4 | hier2 / hier2 / ctx | 1.1 / 1.7 / 1.3 % | 0.2 / 1.2 / 0.6 % |

Patterns: sea and polar tiles go to hier2; coasts and mountains often to ctx3 at
medium/fine tiers (terrain-driven detail persists hour to hour but interpolates
badly); dry polar rain (mostly exact zeros) to plain quant+pcodec. Mixing per tile
costs one byte per tile and gains 0.3–2 % typically, 10–13 % for coarse rain and
pressure: worth having as an automatic option, not a breakthrough.

## Independent review and corrections (11 Dec 2026)

A second model reviewed the code and claims read-only and tried to break the
guarantees. What it found, and what changed:

| Finding | Status |
|---|---|
| Huge or non-finite values (1e20, inf, netCDF fill values) or a bound far finer than float32 at that magnitude silently corrupted a chunk: the coder's encoder and decoder disagreed above 2^32 steps | Fixed: coder tables widened to 2^63; `safe.py` stores such values exactly as exceptions and refuses bounds float32 cannot hold |
| Input outside the physical limits (e.g. rain −0.001) decoded with up to 100 × the bound | Fixed: limits widen to the data's own range |
| A value exactly on a rule edge could miss its rule | Fixed (padding), tested |
| Bound exceeded by float32 rounding (max 1.0014 × bound) | Fixed: codec aims at bound − ½ float32 step; optional `strict=False` |
| No header or checksum; a flipped mask bit or a rebuilt region map that differs by one cell ruins a chunk silently | Fixed: header, version, CRC32; masks and bound maps stored, not rebuilt |
| "30–35 % smaller than SZ3" inflated: default SZ3, crude land fill, four slow/masked fields drive the mean | Re-measured against the best of four SZ3 settings with smooth land fill: see REPORT.md |
| Physics table summed over tiers; a read-time clamp fixes SZ3 for free | Table now per tier as a share; clamp documented (below) |
| "Zero rain stays exactly zero" not quite true | Measured below |

### What strict float32 costs (exp/strict_cost.py, day 1, hier2)

Aiming at bound − ½ float32 step instead of the bound changes size by −0.5 % to
+0.2 %, noise level. Without it, up to 0.04 % of points (t2m at 0.01 K) exceed
the bound by at most 0.1 %. Strict is the default; `strict=False` exists for
anyone who wants it, but there is nothing to gain.

### Dry stays dry? (exp/dry_points.py, tp, 20 Jan)

| tier | hier2: dry decoded wet | SZ3: dry decoded non-zero | SZ3 below zero | SZ3 + clamp: below zero, worst error / bound |
|---|---|---|---|---|
| 1 mm | 0.001% | 78.7% | 7.0% | 0%, 1.0000 |
| 0.5 mm | 0.004% | 79.1% | 9.9% | 0%, 1.0000 |
| 0.1 mm | 0.040% | 80.5% | 11.7% | 0%, 1.0000 |
| 0.05 mm | 0.087% | 81.1% | 12.6% | 0%, 1.0000 |
| 0.01 mm | 0.383% | 85.0% | 13.2% | 0%, 1.0000 |

Our codec keeps dry points dry except for a trace (0.001–0.4 %, always within
the bound). SZ3 turns about 80 % of dry points into tiny non-zero values and
7–13 % of all points negative; clamping at read time removes every negative
value and keeps the bound.

### Each variable's quirks (exp/quirks.py, 20 Jan, 24 h)

Change from one hour to the next and difference between neighbouring points,
as median absolute values, relative to the tier-2 bound; and how heavy the
tail of hourly changes is.

| var | missing | exactly zero | at upper limit | hour-to-hour change (median abs) | neighbour difference (median abs) | change / neighbour | tail: 99.9th pct of change / median |
|---|---|---|---|---|---|---|---|
| t2m | 0% | 0% |  | 1.3 × tier-2 bound | 0.74 × tier-2 bound | 1.79 | 41× |
| d2m | 0% | 0% |  | 1.6 × tier-2 bound | 0.98 × tier-2 bound | 1.66 | 24× |
| skt | 0% | 0% |  | 0.41 × tier-2 bound | 0.78 × tier-2 bound | 0.53 | 180× |
| sst | 34% | 0% |  | 0 × tier-2 bound | 0.46 × tier-2 bound | 0.00 | 541992187500× |
| u10 | 0% | 0% |  | 2.4 × tier-2 bound | 1.2 × tier-2 bound | 2.02 | 18× |
| v10 | 0% | 0% |  | 2.5 × tier-2 bound | 1.3 × tier-2 bound | 1.98 | 20× |
| u100 | 0% | 0% |  | 3.2 × tier-2 bound | 1.4 × tier-2 bound | 2.24 | 18× |
| v100 | 0% | 0% |  | 3.3 × tier-2 bound | 1.6 × tier-2 bound | 2.10 | 19× |
| i10fg | 0% | 0% |  | 3.1 × tier-2 bound | 1.6 × tier-2 bound | 1.90 | 15× |
| msl | 0% | 0% |  | 3.9 × tier-2 bound | 0.75 × tier-2 bound | 5.25 | 7× |
| sp | 0% | 0% |  | 3.6 × tier-2 bound | 1.7 × tier-2 bound | 2.10 | 7× |
| tcc | 0% | 9% | 24% | 2 × tier-2 bound | 0.74 × tier-2 bound | 2.70 | 40× |
| tp | 0% | 37% |  | 0.016 × tier-2 bound | 0.0081 × tier-2 bound | 2.00 | 1719× |
| sd | 0% | 77% |  | 0 × tier-2 bound | 0 × tier-2 bound | 0.00 | 1220703125× |
| tcwv | 0% | 0% |  | 1.6 × tier-2 bound | 1.1 × tier-2 bound | 1.54 | 31× |
| ssrd | 0% | 0% |  | 7 × tier-2 bound | 0.094 × tier-2 bound | 74.76 | 45× |
| cape | 0% | 30% |  | 0.034 × tier-2 bound | 0.011 × tier-2 bound | 3.00 | 1982× |
| swh | 45% | 0% |  | 0.18 × tier-2 bound | 0.13 × tier-2 bound | 1.44 | 27× |

What they mean for coding:

* **sst**: a third of the globe is land (missing), and the field hardly moves
  within a day. Masking plus continuity give the 2–3× gain over SZ3.
* **sd (snow)**: 77 % exactly zero, and only 3 % of points change from one hour
  to the next. Almost free with continuity.
* **tp, cape**: 30–40 % exactly zero, rare huge spikes (tail 1,700–2,000 × the
  median change). Rain is intermittent, so continuity does not help it.
* **tcc (cloud)**: piles up at the limits: 9 % exactly 0, 24 % exactly 1.
  Clamping to 0–1 keeps those exact.
* **ssrd (sunlight)**: changes 75 × more from hour to hour than between
  neighbours, because the sun moves; 47 % of values are night (< 1 J/m²). The
  daily cycle is known from geometry, so predicting top-of-atmosphere sunlight
  × yesterday's cloudiness is an obvious quirk still to exploit.
* **msl**: very smooth in space but moves steadily in time (5 × more change
  than neighbour difference): the "moved by the neighbours' change" candidate
  suits it.
* **winds, gusts, temperature, humidity**: moderate change, moderate tails;
  the ordinary case.

## How precise is ERA5 itself? Ensemble spread (exp/spread.py)

ERA5 runs a 10-member ensemble; the spread between members (standard
deviation, every 3 hours, from CEDA `enda/es_sfc`) is ECMWF's own estimate of
how uncertain each value is. Same week, 20–26 January, in three eras.
Area-weighted median (10th–90th percentile); pressure spread in Pa.

| var | tiers (0 … 4) | 2025: median (10–90 %) | 2000: median (10–90 %) | 1980: median (10–90 %) | 1980 / 2025 |
|---|---|---|---|---|---|
| t2m | 1 K … 0.01 K | 0.297 (0.16–0.63) | 0.354 (0.2–0.72) | 0.416 (0.24–0.78) | 1.40× |
| d2m | 1 K … 0.01 K | 0.363 (0.18–0.93) | 0.43 (0.22–1) | 0.541 (0.28–1.1) | 1.49× |
| skt | 1 K … 0.01 K | 0.287 (0.16–0.6) | 0.349 (0.2–0.73) | 0.403 (0.24–0.8) | 1.40× |
| sst | 1 K … 0.01 K | 0.272 (0.15–0.43) | 0.329 (0.19–0.52) | 0.379 (0.22–0.6) | 1.39× |
| u10 | 1 m/s … 0.01 m/s | 0.284 (0.13–0.58) | 0.385 (0.16–0.75) | 0.507 (0.18–1) | 1.78× |
| v10 | 1 m/s … 0.01 m/s | 0.296 (0.13–0.61) | 0.402 (0.16–0.78) | 0.536 (0.18–1) | 1.81× |
| msl | 1 hPa … 0.01 hPa | 14.5 (8.7–27) | 21.2 (13–36) | 26.8 (15–53) | 1.85× |
| tcc | 0.1 (fraction) … 0.001 (fraction) | 0.0873 (2.8e-17–0.22) | 0.105 (2.8e-17–0.25) | 0.131 (0.0016–0.27) | 1.50× |
| tcwv | 1 kg/m2 … 0.01 kg/m2 | 0.477 (0.082–1.3) | 0.644 (0.088–1.6) | 1.16 (0.11–2.9) | 2.43× |

* The typical uncertainty of 2 m temperature today is about **0.3 K**; winds
  about 0.3 m/s; pressure about 15 Pa (0.15 hPa). Tiers 3–4 (0.05 and 0.01 K,
  0.05 and 0.01 m/s) store digits that are well below ERA5's own uncertainty:
  noise, for most uses. Tier 2 (0.1 K) is already finer than the spread almost
  everywhere.
* 1980 is 1.4–2.4 × as uncertain as 2025 (water vapour most, temperature
  least): the satellite record improved most for moisture and wind.
  2000 sits in between.
* Caveat: ERA5's ensemble is known to under-state the true error (it is run at
  half resolution and under-dispersive), so real uncertainty is larger still.
  The pre-1979 spread is only on the Copernicus Climate Data Store.

### Precision tied to the spread (bound = ½ × the day's smallest spread at each point)

The bound changes from place to place: tight where ERA5 is sure, loose where it
is not, floored at the finest tier and capped at the coarsest. Day 20 January
of each year; uniform tiers for comparison.

| var | year | uniform tier 2 | uniform tier 4 | bound = 0.5 × spread | median bound | worst error / local bound |
|---|---|---|---|---|---|---|
| t2m | 2025 | 1.051 | 3.174 | **1.084** | 0.0951366 K | 1.0000 |
| t2m | 2000 | 1.042 | 3.137 | **0.958** | 0.134543 K | 1.0000 |
| t2m | 1980 | 1.062 | 3.201 | **0.901** | 0.134543 K | 1.0000 |
| u10 | 2025 | 1.166 | 3.477 | **1.533** | 0.08 m/s | 1.0000 |
| u10 | 2000 | 1.131 | 3.403 | **1.308** | 0.0951366 m/s | 1.0000 |
| u10 | 1980 | 1.164 | 3.477 | **1.177** | 0.134543 m/s | 1.0000 |
| msl | 2025 | 0.644 | 2.122 | **1.076** | 0.0475683 hPa | 0.9999 |
| msl | 2000 | 0.645 | 2.090 | **0.890** | 0.0672717 hPa | 0.9999 |
| msl | 1980 | 0.673 | 2.154 | **0.838** | 0.08 hPa | 0.9999 |
| tcc | 2025 | 2.098 | 4.478 | **2.968** | 0.00282843 (fraction) | 1.0000 |
| tcc | 2000 | 2.029 | 4.347 | **2.721** | 0.00336359 (fraction) | 1.0000 |
| tcc | 1980 | 2.146 | 4.553 | **2.475** | 0.0113137 (fraction) | 1.0000 |

* Every value kept its local bound (worst ratio ≤ 1.0000).
* For temperature, a spread-tied bound costs about the same as a uniform 0.1 K
  (median local bound 0.1 K today, 0.13 K in 1980) and older years come out
  smaller, without anyone choosing a number per era: 1980 is 17 % smaller than
  2025 for t2m, 23 % for u10, 22 % for msl, 17 % for cloud.
* Cloud and pressure cost more than tier 2, because in places all members
  agree almost exactly (clear sky, calm high pressure), which pulls the bound
  down to the finest tier. A floor at a sensible tier (e.g. tier 2) instead of
  the finest would fix that; not yet run.
* So "spread-tied" is a principled way to choose precision per place and era,
  not a big size win on its own.
