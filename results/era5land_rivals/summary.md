# ERA5-Land against other codecs

240 variable-days, 540 cases (a variable-day at one published bound). Bits are per land value. Névé's size is its chunk bytes for the day plus 34,656 bytes for that day's share of the month file's index; the others' size includes the missing-value mask where they need one. Code: 88012e4 (fix branch).

## Bound

| Codec | Cases | Within the bound | Worst error / bound | Failed to run |
|---|---:|---:|---:|---:|
| neve | 540 | 540 | 1.0000 | 0 |
| sz3 | 1620 | 1620 | 1.0000 | 0 |
| sz3-lr | 1620 | 1620 | 1.0000 | 0 |
| sz3-interp | 1620 | 1620 | 1.0000 | 0 |
| sz3-xyt | 1620 | 1620 | 1.0000 | 0 |
| sz3-2d | 1620 | 1620 | 1.0000 | 0 |
| zfp | 1620 | 1080 | 128000.1221 | 0 |
| sperr | 540 | 540 | 1.0010 | 0 |

A case of SZ3 or ZFP is counted once per input (as is, smooth fill, constant fill). Where SPERR's output as float32 is over the bound by at most 1 %, the case is still counted for it in the size tables.

All of ZFP's failures are on one input: given the field with its missing values, ZFP was over the bound on land in 540 of 540 cases (median 81,244 of 53,108,712 land values in a case, by 1,472 times the bound at the median). With the sea filled it was within the bound in 1080 of 1080. ZFP's documentation does not support missing values in its lossy modes, and what it does with them depends on the machine: the same package on the same array kept the bound on an Apple arm64 laptop and broke it on this x86-64 machine (README).

## Size: the best other codec within the bound, relative to Névé

Above 1 means Névé is smaller.

| Variable | Profile | Cases | Névé smallest | Median ratio | Lowest | Highest | Best other codec (most often) |
|---|---|---:|---:|---:|---:|---:|---|
| d2m | compact | 12 | 12 | 1.26 | 1.22 | 1.28 | sperr |
| d2m | standard | 12 | 12 | 1.32 | 1.29 | 1.34 | sperr |
| d2m | fine | 12 | 12 | 1.39 | 1.29 | 1.41 | sperr |
| sde | compact | 12 | 11 | 1.62 | 0.86 | 1.74 | sz3-xyt |
| sde | standard | 12 | 12 | 1.75 | 1.02 | 1.86 | sz3-xyt |
| sf | compact | 12 | 0 | 0.18 | 0.16 | 0.20 | sz3 |
| sf | standard | 12 | 0 | 0.34 | 0.29 | 0.38 | sz3 |
| skt | compact | 12 | 12 | 1.22 | 1.20 | 1.26 | sperr |
| skt | standard | 12 | 12 | 1.29 | 1.27 | 1.32 | sperr |
| snowc | compact | 12 | 12 | 1.34 | 1.21 | 1.46 | sz3-xyt |
| snowc | standard | 12 | 12 | 1.81 | 1.66 | 2.08 | sz3-xyt |
| sp | compact | 12 | 12 | 1.28 | 1.27 | 1.29 | sz3-xyt |
| sp | standard | 12 | 12 | 1.45 | 1.44 | 1.48 | sperr |
| ssrd | compact | 12 | 0 | 0.55 | 0.33 | 0.59 | sz3-2d |
| ssrd | standard | 12 | 0 | 0.88 | 0.63 | 0.95 | sz3-2d |
| stl1 | compact | 12 | 12 | 1.41 | 1.29 | 1.54 | sperr |
| stl1 | standard | 12 | 12 | 1.46 | 1.34 | 1.58 | sperr |
| stl1 | fine | 12 | 12 | 1.51 | 1.42 | 1.62 | sperr |
| stl2 | compact | 12 | 12 | 1.07 | 1.04 | 1.25 | sz3-xyt |
| stl2 | standard | 12 | 12 | 1.61 | 1.58 | 1.63 | sz3-xyt |
| stl3 | compact | 12 | 5 | 0.96 | 0.88 | 1.09 | sz3-xyt |
| stl3 | standard | 12 | 12 | 1.34 | 1.30 | 1.44 | sz3-xyt |
| stl4 | compact | 12 | 12 | 1.17 | 1.08 | 1.21 | sz3-xyt |
| stl4 | standard | 12 | 12 | 1.44 | 1.34 | 1.57 | sz3-xyt |
| strd | compact | 12 | 0 | 0.64 | 0.62 | 0.68 | sz3-2d |
| strd | standard | 12 | 0 | 0.90 | 0.86 | 0.93 | sperr |
| swvl1 | compact | 12 | 12 | 1.34 | 1.29 | 1.39 | sz3-xyt |
| swvl1 | standard | 12 | 12 | 1.66 | 1.64 | 1.70 | sz3-xyt |
| swvl1 | fine | 12 | 12 | 1.76 | 1.70 | 1.90 | sz3-lr |
| swvl2 | compact | 12 | 12 | 1.37 | 1.34 | 1.43 | sz3-xyt |
| swvl2 | standard | 12 | 12 | 1.62 | 1.58 | 1.67 | sz3-xyt |
| swvl3 | compact | 12 | 12 | 1.48 | 1.43 | 1.54 | sz3-xyt |
| swvl3 | standard | 12 | 12 | 1.70 | 1.66 | 1.74 | sz3-xyt |
| swvl4 | compact | 12 | 12 | 1.62 | 1.59 | 1.65 | sz3-xyt |
| swvl4 | standard | 12 | 12 | 1.76 | 1.67 | 1.79 | sz3-lr |
| t2m | compact | 12 | 12 | 1.22 | 1.18 | 1.25 | sperr |
| t2m | standard | 12 | 12 | 1.30 | 1.26 | 1.32 | sperr |
| t2m | fine | 12 | 12 | 1.39 | 1.37 | 1.39 | sperr |
| tp | compact | 12 | 0 | 0.43 | 0.34 | 0.48 | sz3 |
| tp | standard | 12 | 0 | 0.82 | 0.71 | 0.85 | sz3-2d |
| tp | fine | 12 | 12 | 1.26 | 1.17 | 1.28 | sz3-xyt |
| u10 | compact | 12 | 12 | 1.11 | 1.09 | 1.15 | sz3 |
| u10 | standard | 12 | 12 | 1.21 | 1.18 | 1.23 | sperr |
| v10 | compact | 12 | 12 | 1.08 | 1.05 | 1.11 | sz3 |
| v10 | standard | 12 | 12 | 1.21 | 1.18 | 1.24 | sperr |

All cases: Névé is the smallest in 436 of 540 (0 with no other codec within the bound); median ratio 1.30.

## As shipped, and after our work on the others

What someone gets who hands each codec the array as it is, missing values included, with its default settings and the bound, against what the others reach after the work described in the README (filling the sea, storing a mask, five SZ3 settings, three inputs, the smallest result kept). As shipped, SZ3 is the only one of the three that returns a usable field: ZFP returns numbers where values are missing and, given the field with its missing values, ZFP was over the bound on land in 540 of 540 cases (median 81,244 of 53,108,712 land values in a case, by 1,472 times the bound at the median), and SPERR refuses the array. Névé is the same in both columns: one call, no preparation.

| Variable | Profile | Cases | SZ3 as shipped / Névé | Névé smaller | Best other after our work / Névé | Névé smaller |
|---|---|---:|---:|---:|---:|---:|
| d2m | compact | 12 | 2.42 | 12 | 1.26 | 12 |
| d2m | standard | 12 | 2.20 | 12 | 1.32 | 12 |
| d2m | fine | 12 | 1.84 | 12 | 1.39 | 12 |
| sde | compact | 12 | 3.49 | 12 | 1.62 | 11 |
| sde | standard | 12 | 3.09 | 12 | 1.75 | 12 |
| sf | compact | 12 | 5.19 | 12 | 0.18 | 0 |
| sf | standard | 12 | 4.12 | 12 | 0.34 | 0 |
| skt | compact | 12 | 2.39 | 12 | 1.22 | 12 |
| skt | standard | 12 | 2.33 | 12 | 1.29 | 12 |
| snowc | compact | 12 | 4.21 | 12 | 1.34 | 12 |
| snowc | standard | 12 | 3.83 | 12 | 1.81 | 12 |
| sp | compact | 12 | 2.61 | 12 | 1.28 | 12 |
| sp | standard | 12 | 2.52 | 12 | 1.45 | 12 |
| ssrd | compact | 12 | 2.63 | 12 | 0.55 | 0 |
| ssrd | standard | 12 | 2.10 | 12 | 0.88 | 0 |
| stl1 | compact | 12 | 2.60 | 12 | 1.41 | 12 |
| stl1 | standard | 12 | 2.25 | 12 | 1.46 | 12 |
| stl1 | fine | 12 | 2.09 | 12 | 1.51 | 12 |
| stl2 | compact | 12 | 2.83 | 12 | 1.07 | 12 |
| stl2 | standard | 12 | 2.59 | 12 | 1.61 | 12 |
| stl3 | compact | 12 | 3.39 | 12 | 0.96 | 5 |
| stl3 | standard | 12 | 2.85 | 12 | 1.34 | 12 |
| stl4 | compact | 12 | 4.27 | 12 | 1.17 | 12 |
| stl4 | standard | 12 | 3.23 | 12 | 1.44 | 12 |
| strd | compact | 12 | 4.32 | 12 | 0.64 | 0 |
| strd | standard | 12 | 2.38 | 12 | 0.90 | 0 |
| swvl1 | compact | 12 | 2.79 | 12 | 1.34 | 12 |
| swvl1 | standard | 12 | 2.69 | 12 | 1.66 | 12 |
| swvl1 | fine | 12 | 2.67 | 12 | 1.76 | 12 |
| swvl2 | compact | 12 | 3.31 | 12 | 1.37 | 12 |
| swvl2 | standard | 12 | 2.97 | 12 | 1.62 | 12 |
| swvl3 | compact | 12 | 3.86 | 12 | 1.48 | 12 |
| swvl3 | standard | 12 | 3.35 | 12 | 1.70 | 12 |
| swvl4 | compact | 12 | 4.80 | 12 | 1.62 | 12 |
| swvl4 | standard | 12 | 3.87 | 12 | 1.76 | 12 |
| t2m | compact | 12 | 2.50 | 12 | 1.22 | 12 |
| t2m | standard | 12 | 2.28 | 12 | 1.30 | 12 |
| t2m | fine | 12 | 1.94 | 12 | 1.39 | 12 |
| tp | compact | 12 | 3.15 | 12 | 0.43 | 0 |
| tp | standard | 12 | 3.03 | 12 | 0.82 | 0 |
| tp | fine | 12 | 2.07 | 12 | 1.26 | 12 |
| u10 | compact | 12 | 3.54 | 12 | 1.11 | 12 |
| u10 | standard | 12 | 2.46 | 12 | 1.21 | 12 |
| v10 | compact | 12 | 3.51 | 12 | 1.08 | 12 |
| v10 | standard | 12 | 2.41 | 12 | 1.21 | 12 |

All 540 cases: as shipped, Névé is smaller than SZ3 in 540 (median ratio 2.78); after our work on the others, in 436 (median 1.30). The work makes the best other file 52 % smaller than SZ3 as shipped (median).

## Which input gave SZ3 and ZFP their smallest file

Cases won by each input, per codec, among results within the bound. `asis` is the field as it is, with missing values; the other two are the sea filled by us, with the mask stored beside it.

| Codec | asis | smooth | const | Median size as is / best fill |
|---|---:|---:|---:|---:|
| sz3 | 2 | 336 | 202 | 1.49 |
| sz3-lr | 35 | 55 | 450 | 1.65 |
| sz3-interp | 4 | 439 | 97 | 1.76 |
| sz3-xyt | 16 | 191 | 333 | 1.46 |
| sz3-2d | 0 | 378 | 162 | 1.65 |
| zfp | 0 | 103 | 437 | n/a |

## Median bits per land value

| Codec | compact | standard | fine |
|---|---:|---:|---:|
| neve | 0.195 | 0.507 | 2.143 |
| sz3 | 0.336 | 1.024 | 4.400 |
| sz3-lr | 0.501 | 1.166 | 3.940 |
| sz3-interp | 0.491 | 1.323 | 5.223 |
| sz3-xyt | 0.256 | 0.840 | 4.351 |
| sz3-2d | 0.825 | 2.333 | 5.365 |
| zfp | 4.539 | 6.591 | 10.298 |
| sperr | 0.437 | 0.967 | 3.243 |
| blosc-lz4 (lossless) | 16.04 | | |
| pcodec (lossless) | 12.49 | | |

## SPERR, case by case

240 variable-days, 540 cases. Sizes relative to Névé; above 1 means Névé is smaller.

| Variable | Profile | Date | SPERR / Névé | Best of the rest / Névé | Rest: codec | SPERR worst error / bound | Points over |
|---|---|---|---:|---:|---|---:|---:|
| d2m | compact | 1996-02-09 | 1.26 | 1.37 | sz3 | 1.00000 | 0 |
| d2m | compact | 1998-08-20 | 1.23 | 1.31 | sz3 | 1.00000 | 0 |
| d2m | compact | 2002-06-07 | 1.23 | 1.31 | sz3 | 1.00000 | 0 |
| d2m | compact | 2004-04-29 | 1.23 | 1.33 | sz3 | 1.00000 | 0 |
| d2m | compact | 2006-11-24 | 1.28 | 1.39 | sz3 | 1.00000 | 0 |
| d2m | compact | 2009-07-22 | 1.22 | 1.31 | sz3 | 1.00000 | 0 |
| d2m | compact | 2012-11-29 | 1.28 | 1.39 | sz3 | 1.00000 | 0 |
| d2m | compact | 2016-01-20 | 1.27 | 1.37 | sz3 | 1.00000 | 0 |
| d2m | compact | 2019-03-30 | 1.25 | 1.34 | sz3 | 1.00000 | 0 |
| d2m | compact | 2020-12-01 | 1.27 | 1.38 | sz3 | 1.00000 | 0 |
| d2m | compact | 2024-03-01 | 1.26 | 1.35 | sz3 | 1.00000 | 0 |
| d2m | compact | 2026-11-20 | 1.27 | 1.37 | sz3 | 1.00000 | 0 |
| d2m | standard | 1996-02-09 | 1.32 | 1.59 | sz3-xyt | 1.00006 | 118 |
| d2m | standard | 1998-08-20 | 1.29 | 1.57 | sz3-xyt | 1.00006 | 148 |
| d2m | standard | 2002-06-07 | 1.29 | 1.56 | sz3-xyt | 1.00006 | 155 |
| d2m | standard | 2004-04-29 | 1.30 | 1.54 | sz3-xyt | 1.00006 | 131 |
| d2m | standard | 2006-11-24 | 1.33 | 1.57 | sz3-xyt | 1.00006 | 123 |
| d2m | standard | 2009-07-22 | 1.29 | 1.56 | sz3-xyt | 1.00006 | 143 |
| d2m | standard | 2012-11-29 | 1.34 | 1.69 | sz3-xyt | 1.00006 | 98 |
| d2m | standard | 2016-01-20 | 1.33 | 1.57 | sz3-xyt | 1.00006 | 85 |
| d2m | standard | 2019-03-30 | 1.30 | 1.54 | sz3-xyt | 1.00006 | 146 |
| d2m | standard | 2020-12-01 | 1.34 | 1.59 | sz3-xyt | 1.00006 | 152 |
| d2m | standard | 2024-03-01 | 1.32 | 1.71 | sz3-xyt | 1.00006 | 118 |
| d2m | standard | 2026-11-20 | 1.34 | 1.58 | sz3-xyt | 1.00006 | 128 |
| d2m | fine | 1996-02-09 | 1.39 | 1.54 | sz3-lr | 1.00098 | 1695 |
| d2m | fine | 1998-08-20 | 1.39 | 1.50 | sz3-lr | 1.00098 | 2230 |
| d2m | fine | 2002-06-07 | 1.38 | 1.50 | sz3-lr | 1.00098 | 2227 |
| d2m | fine | 2004-04-29 | 1.38 | 1.49 | sz3-lr | 1.00098 | 2172 |
| d2m | fine | 2006-11-24 | 1.40 | 1.29 | sz3-lr | 1.00098 | 1704 |
| d2m | fine | 2009-07-22 | 1.38 | 1.50 | sz3-lr | 1.00098 | 2315 |
| d2m | fine | 2012-11-29 | 1.41 | 1.56 | sz3-lr | 1.00098 | 1567 |
| d2m | fine | 2016-01-20 | 1.40 | 1.55 | sz3-lr | 1.00098 | 1633 |
| d2m | fine | 2019-03-30 | 1.38 | 1.50 | sz3-lr | 1.00098 | 1951 |
| d2m | fine | 2020-12-01 | 1.41 | 1.52 | sz3-lr | 1.00098 | 1883 |
| d2m | fine | 2024-03-01 | 1.40 | 1.49 | sz3-lr | 1.00098 | 1862 |
| d2m | fine | 2026-11-20 | 1.41 | 1.53 | sz3-lr | 1.00098 | 2091 |
| sde | compact | 1996-03-25 | 3.40 | 1.61 | sz3-xyt | 0.99922 | 0 |
| sde | compact | 1998-04-08 | 3.50 | 1.71 | sz3-xyt | 0.99942 | 0 |
| sde | compact | 2001-09-01 | 5.40 | 1.06 | sz3-lr | 0.97011 | 0 |
| sde | compact | 2003-11-04 | 4.41 | 1.47 | sz3-lr | 0.99825 | 0 |
| sde | compact | 2006-04-25 | 3.65 | 1.66 | sz3-lr | 0.99904 | 0 |
| sde | compact | 2009-12-19 | 3.81 | 1.63 | sz3-xyt | 0.99545 | 0 |
| sde | compact | 2012-02-05 | 3.75 | 1.66 | sz3-xyt | 0.99792 | 0 |
| sde | compact | 2013-07-28 | 6.29 | 0.86 | sz3-lr | 0.99343 | 0 |
| sde | compact | 2018-04-26 | 3.52 | 1.74 | sz3-xyt | 0.99307 | 0 |
| sde | compact | 2021-03-12 | 3.41 | 1.60 | sz3-xyt | 0.99873 | 0 |
| sde | compact | 2024-01-16 | 3.61 | 1.68 | sz3-xyt | 0.99883 | 0 |
| sde | compact | 2026-09-11 | 5.24 | 1.05 | sz3-lr | 0.97828 | 0 |
| sde | standard | 1996-03-25 | 3.04 | 1.76 | sz3-xyt | 0.99987 | 0 |
| sde | standard | 1998-04-08 | 3.16 | 1.75 | sz3-xyt | 0.99992 | 0 |
| sde | standard | 2001-09-01 | 6.24 | 1.05 | sz3-lr | 0.99955 | 0 |
| sde | standard | 2003-11-04 | 4.10 | 1.83 | sz3-xyt | 0.99974 | 0 |
| sde | standard | 2006-04-25 | 3.46 | 1.85 | sz3-xyt | 0.99998 | 0 |
| sde | standard | 2009-12-19 | 3.44 | 1.82 | sz3-xyt | 0.99944 | 0 |
| sde | standard | 2012-02-05 | 3.29 | 1.75 | sz3-xyt | 0.99957 | 0 |
| sde | standard | 2013-07-28 | 7.64 | 1.02 | sz3-lr | 0.99936 | 0 |
| sde | standard | 2018-04-26 | 3.34 | 1.86 | sz3-xyt | 0.99999 | 0 |
| sde | standard | 2021-03-12 | 3.08 | 1.71 | sz3-xyt | 0.99992 | 0 |
| sde | standard | 2024-01-16 | 3.12 | 1.71 | sz3-xyt | 0.99996 | 0 |
| sde | standard | 2026-09-11 | 5.92 | 1.17 | sz3-lr | 0.99976 | 0 |
| sf | compact | 1996-02-26 | 0.24 | 0.16 | sz3 | 0.99939 | 0 |
| sf | compact | 1997-12-16 | 0.24 | 0.17 | sz3 | 0.99828 | 0 |
| sf | compact | 2001-02-08 | 0.21 | 0.16 | sz3 | 0.99757 | 0 |
| sf | compact | 2003-09-14 | 0.26 | 0.19 | sz3 | 0.99307 | 0 |
| sf | compact | 2006-04-08 | 0.26 | 0.18 | sz3 | 0.99474 | 0 |
| sf | compact | 2009-11-30 | 0.25 | 0.17 | sz3 | 0.99923 | 0 |
| sf | compact | 2012-01-21 | 0.25 | 0.18 | sz3 | 0.99984 | 0 |
| sf | compact | 2014-10-09 | 0.24 | 0.17 | sz3 | 0.99352 | 0 |
| sf | compact | 2018-03-09 | 0.23 | 0.17 | sz3 | 0.99965 | 0 |
| sf | compact | 2021-07-23 | 0.24 | 0.19 | sz3-xyt | 0.95248 | 0 |
| sf | compact | 2023-11-04 | 0.26 | 0.19 | sz3 | 0.99567 | 0 |
| sf | compact | 2026-07-18 | 0.25 | 0.20 | sz3 | 0.99190 | 0 |
| sf | standard | 1996-02-26 | 0.47 | 0.33 | sz3 | 0.99970 | 0 |
| sf | standard | 1997-12-16 | 0.47 | 0.35 | sz3 | 0.99993 | 0 |
| sf | standard | 2001-02-08 | 0.44 | 0.32 | sz3 | 0.99984 | 0 |
| sf | standard | 2003-09-14 | 0.52 | 0.36 | sz3 | 0.99998 | 0 |
| sf | standard | 2006-04-08 | 0.50 | 0.35 | sz3 | 0.99970 | 0 |
| sf | standard | 2009-11-30 | 0.51 | 0.38 | sz3 | 0.99996 | 0 |
| sf | standard | 2012-01-21 | 0.50 | 0.38 | sz3 | 0.99979 | 0 |
| sf | standard | 2014-10-09 | 0.49 | 0.33 | sz3 | 0.99987 | 0 |
| sf | standard | 2018-03-09 | 0.46 | 0.33 | sz3 | 0.99950 | 0 |
| sf | standard | 2021-07-23 | 0.41 | 0.29 | sz3-xyt | 0.99891 | 0 |
| sf | standard | 2023-11-04 | 0.50 | 0.37 | sz3 | 0.99989 | 0 |
| sf | standard | 2026-07-18 | 0.42 | 0.34 | sz3 | 0.99956 | 0 |
| skt | compact | 1996-02-17 | 1.24 | 1.62 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 1997-10-13 | 1.24 | 1.62 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2001-11-30 | 1.25 | 1.61 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2005-03-02 | 1.24 | 1.64 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2007-09-26 | 1.22 | 1.63 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2009-07-01 | 1.20 | 1.58 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2012-12-23 | 1.26 | 1.63 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2014-08-15 | 1.22 | 1.61 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2018-05-03 | 1.21 | 1.59 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2020-10-18 | 1.23 | 1.63 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2023-08-21 | 1.21 | 1.62 | sz3-xyt | 1.00000 | 0 |
| skt | compact | 2026-07-09 | 1.21 | 1.60 | sz3-xyt | 1.00000 | 0 |
| skt | standard | 1996-02-17 | 1.30 | 1.86 | sz3-lr | 1.00006 | 132 |
| skt | standard | 1997-10-13 | 1.30 | 1.86 | sz3-xyt | 1.00006 | 123 |
| skt | standard | 2001-11-30 | 1.31 | 1.74 | sz3-lr | 1.00006 | 132 |
| skt | standard | 2005-03-02 | 1.31 | 1.89 | sz3-xyt | 1.00006 | 122 |
| skt | standard | 2007-09-26 | 1.28 | 1.85 | sz3-xyt | 1.00006 | 135 |
| skt | standard | 2009-07-01 | 1.27 | 1.73 | sz3-lr | 1.00006 | 155 |
| skt | standard | 2012-12-23 | 1.32 | 1.74 | sz3-lr | 1.00006 | 110 |
| skt | standard | 2014-08-15 | 1.28 | 1.87 | sz3-xyt | 1.00006 | 142 |
| skt | standard | 2018-05-03 | 1.28 | 1.84 | sz3-xyt | 1.00006 | 159 |
| skt | standard | 2020-10-18 | 1.30 | 1.87 | sz3-xyt | 1.00006 | 150 |
| skt | standard | 2023-08-21 | 1.28 | 1.90 | sz3 | 1.00006 | 164 |
| skt | standard | 2026-07-09 | 1.28 | 1.77 | sz3-lr | 1.00006 | 157 |
| snowc | compact | 1996-03-10 | 3.31 | 1.41 | sz3-xyt | 0.99989 | 0 |
| snowc | compact | 1998-10-11 | 2.19 | 1.21 | sz3-xyt | 0.99994 | 0 |
| snowc | compact | 2000-11-21 | 2.85 | 1.37 | sz3-xyt | 0.99964 | 0 |
| snowc | compact | 2003-03-02 | 3.26 | 1.43 | sz3-xyt | 1.00000 | 0 |
| snowc | compact | 2007-01-15 | 3.03 | 1.31 | sz3-xyt | 0.99985 | 0 |
| snowc | compact | 2009-10-20 | 2.14 | 1.22 | sz3-xyt | 0.99940 | 0 |
| snowc | compact | 2012-07-24 | 3.02 | 1.32 | sz3-xyt | 0.99940 | 0 |
| snowc | compact | 2016-05-05 | 2.74 | 1.46 | sz3-xyt | 1.00000 | 0 |
| snowc | compact | 2018-08-02 | 2.93 | 1.23 | sz3-xyt | 0.99963 | 0 |
| snowc | compact | 2020-11-24 | 2.67 | 1.27 | sz3-xyt | 0.99994 | 0 |
| snowc | compact | 2023-03-17 | 3.24 | 1.44 | sz3-xyt | 0.99997 | 0 |
| snowc | compact | 2026-03-09 | 3.23 | 1.40 | sz3-xyt | 0.99966 | 0 |
| snowc | standard | 1996-03-10 | 3.70 | 1.88 | sz3-xyt | 0.99999 | 0 |
| snowc | standard | 1998-10-11 | 2.43 | 1.73 | sz3-xyt | 0.99997 | 0 |
| snowc | standard | 2000-11-21 | 3.06 | 1.78 | sz3-xyt | 0.99998 | 0 |
| snowc | standard | 2003-03-02 | 3.62 | 1.87 | sz3-xyt | 0.99998 | 0 |
| snowc | standard | 2007-01-15 | 3.39 | 1.80 | sz3-xyt | 0.99998 | 0 |
| snowc | standard | 2009-10-20 | 2.28 | 1.67 | sz3-xyt | 0.99999 | 0 |
| snowc | standard | 2012-07-24 | 3.72 | 2.08 | sz3-xyt | 0.99994 | 0 |
| snowc | standard | 2016-05-05 | 3.04 | 1.81 | sz3-lr | 0.99995 | 0 |
| snowc | standard | 2018-08-02 | 3.66 | 1.66 | sz3-lr | 0.99985 | 0 |
| snowc | standard | 2020-11-24 | 2.87 | 1.74 | sz3-xyt | 0.99998 | 0 |
| snowc | standard | 2023-03-17 | 3.68 | 1.91 | sz3-xyt | 0.99998 | 0 |
| snowc | standard | 2026-03-09 | 3.66 | 1.86 | sz3-xyt | 0.99995 | 0 |
| sp | compact | 1997-10-07 | 1.55 | 1.28 | sz3-xyt | 0.99914 | 0 |
| sp | compact | 1999-06-24 | 1.57 | 1.27 | sz3-xyt | 0.99939 | 0 |
| sp | compact | 2001-07-21 | 1.56 | 1.28 | sz3-xyt | 0.99969 | 0 |
| sp | compact | 2004-01-12 | 1.57 | 1.28 | sz3-xyt | 0.99996 | 0 |
| sp | compact | 2006-02-04 | 1.56 | 1.29 | sz3-xyt | 0.99996 | 0 |
| sp | compact | 2009-09-30 | 1.56 | 1.29 | sz3-xyt | 0.99977 | 0 |
| sp | compact | 2012-10-23 | 1.56 | 1.28 | sz3-xyt | 0.99844 | 0 |
| sp | compact | 2015-07-14 | 1.56 | 1.28 | sz3-xyt | 0.99992 | 0 |
| sp | compact | 2017-06-03 | 1.57 | 1.27 | sz3-xyt | 0.99953 | 0 |
| sp | compact | 2021-07-18 | 1.56 | 1.27 | sz3-xyt | 1.00000 | 0 |
| sp | compact | 2024-06-17 | 1.57 | 1.28 | sz3-xyt | 0.99973 | 0 |
| sp | compact | 2026-09-02 | 1.57 | 1.28 | sz3-xyt | 0.99930 | 0 |
| sp | standard | 1997-10-07 | 1.44 | 1.67 | sz3-xyt | 0.99984 | 0 |
| sp | standard | 1999-06-24 | 1.44 | 1.65 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2001-07-21 | 1.45 | 1.65 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2004-01-12 | 1.48 | 1.66 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2006-02-04 | 1.47 | 1.67 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2009-09-30 | 1.46 | 1.67 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2012-10-23 | 1.46 | 1.66 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2015-07-14 | 1.45 | 1.66 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2017-06-03 | 1.46 | 1.65 | sz3-xyt | 0.99984 | 0 |
| sp | standard | 2021-07-18 | 1.45 | 1.65 | sz3-xyt | 0.99984 | 0 |
| sp | standard | 2024-06-17 | 1.45 | 1.67 | sz3-xyt | 1.00000 | 0 |
| sp | standard | 2026-09-02 | 1.46 | 1.66 | sz3-xyt | 0.99984 | 0 |
| ssrd | compact | 1996-09-28 | 0.48 | 0.33 | sz3-2d | 0.99994 | 0 |
| ssrd | compact | 1999-03-10 | 0.55 | 0.39 | sz3-2d | 1.00000 | 0 |
| ssrd | compact | 2000-12-12 | 0.75 | 0.55 | sz3-2d | 0.99996 | 0 |
| ssrd | compact | 2004-08-15 | 0.75 | 0.55 | sz3-2d | 1.00000 | 0 |
| ssrd | compact | 2008-06-19 | 0.73 | 0.57 | sz3-2d | 0.99998 | 0 |
| ssrd | compact | 2009-12-03 | 0.74 | 0.54 | sz3-2d | 0.99999 | 0 |
| ssrd | compact | 2013-05-24 | 0.74 | 0.56 | sz3-2d | 0.99998 | 0 |
| ssrd | compact | 2015-08-18 | 0.75 | 0.55 | sz3-2d | 0.99998 | 0 |
| ssrd | compact | 2017-08-08 | 0.75 | 0.55 | sz3-2d | 0.99997 | 0 |
| ssrd | compact | 2020-08-04 | 0.79 | 0.59 | sz3-2d | 0.99998 | 0 |
| ssrd | compact | 2024-10-29 | 0.70 | 0.49 | sz3-2d | 0.99997 | 0 |
| ssrd | compact | 2026-10-23 | 0.69 | 0.48 | sz3-2d | 0.99997 | 0 |
| ssrd | standard | 1996-09-28 | 0.78 | 0.63 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 1999-03-10 | 0.84 | 0.70 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2000-12-12 | 1.06 | 0.88 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2004-08-15 | 1.07 | 0.88 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2008-06-19 | 1.04 | 0.90 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2009-12-03 | 1.03 | 0.85 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2013-05-24 | 1.05 | 0.89 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2015-08-18 | 1.07 | 0.88 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2017-08-08 | 1.07 | 0.89 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2020-08-04 | 1.15 | 0.95 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2024-10-29 | 1.04 | 0.83 | sz3-2d | 1.00000 | 0 |
| ssrd | standard | 2026-10-23 | 1.02 | 0.79 | sz3-2d | 1.00000 | 0 |
| stl1 | compact | 1996-04-26 | 1.43 | 1.55 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 1998-10-21 | 1.39 | 1.53 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2001-07-25 | 1.30 | 1.50 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2004-01-14 | 1.54 | 1.56 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2006-12-20 | 1.51 | 1.58 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2009-09-22 | 1.31 | 1.52 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2013-07-28 | 1.29 | 1.52 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2015-12-14 | 1.51 | 1.55 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2018-06-19 | 1.29 | 1.49 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2021-01-21 | 1.51 | 1.57 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2023-01-08 | 1.52 | 1.56 | sz3-xyt | 1.00000 | 0 |
| stl1 | compact | 2026-10-21 | 1.37 | 1.53 | sz3-xyt | 1.00000 | 0 |
| stl1 | standard | 1996-04-26 | 1.47 | 1.83 | sz3-xyt | 1.00006 | 87 |
| stl1 | standard | 1998-10-21 | 1.45 | 1.87 | sz3-lr | 1.00006 | 75 |
| stl1 | standard | 2001-07-25 | 1.34 | 1.77 | sz3-lr | 1.00006 | 81 |
| stl1 | standard | 2004-01-14 | 1.58 | 1.93 | sz3-lr | 1.00006 | 55 |
| stl1 | standard | 2006-12-20 | 1.56 | 1.91 | sz3-lr | 1.00006 | 66 |
| stl1 | standard | 2009-09-22 | 1.37 | 1.80 | sz3-lr | 1.00006 | 84 |
| stl1 | standard | 2013-07-28 | 1.34 | 1.78 | sz3-lr | 1.00006 | 82 |
| stl1 | standard | 2015-12-14 | 1.55 | 1.90 | sz3-lr | 1.00006 | 66 |
| stl1 | standard | 2018-06-19 | 1.34 | 1.76 | sz3-lr | 1.00006 | 76 |
| stl1 | standard | 2021-01-21 | 1.56 | 1.89 | sz3-lr | 1.00006 | 75 |
| stl1 | standard | 2023-01-08 | 1.56 | 1.90 | sz3-lr | 1.00006 | 73 |
| stl1 | standard | 2026-10-21 | 1.44 | 1.84 | sz3-lr | 1.00006 | 85 |
| stl1 | fine | 1996-04-26 | 1.52 | 1.89 | sz3-lr | 1.00098 | 1466 |
| stl1 | fine | 1998-10-21 | 1.50 | 1.87 | sz3-lr | 1.00098 | 1685 |
| stl1 | fine | 2001-07-25 | 1.43 | 1.73 | sz3-lr | 1.00098 | 2013 |
| stl1 | fine | 2004-01-14 | 1.62 | 1.99 | sz3-xyt | 1.00098 | 1350 |
| stl1 | fine | 2006-12-20 | 1.59 | 1.97 | sz3-xyt | 1.00098 | 1440 |
| stl1 | fine | 2009-09-22 | 1.44 | 1.77 | sz3-lr | 1.00098 | 1905 |
| stl1 | fine | 2013-07-28 | 1.42 | 1.72 | sz3-lr | 1.00098 | 2047 |
| stl1 | fine | 2015-12-14 | 1.59 | 1.97 | sz3-xyt | 1.00098 | 1442 |
| stl1 | fine | 2018-06-19 | 1.42 | 1.72 | sz3-lr | 1.00098 | 1990 |
| stl1 | fine | 2021-01-21 | 1.60 | 1.97 | sz3-xyt | 1.00098 | 1355 |
| stl1 | fine | 2023-01-08 | 1.60 | 1.99 | sz3-lr | 1.00098 | 1339 |
| stl1 | fine | 2026-10-21 | 1.49 | 1.84 | sz3-lr | 1.00098 | 1647 |
| stl2 | compact | 1996-02-17 | 1.86 | 1.07 | sz3-xyt | 0.99988 | 0 |
| stl2 | compact | 1998-03-20 | 1.84 | 1.24 | sz3-xyt | 0.99982 | 0 |
| stl2 | compact | 2001-09-25 | 1.60 | 1.05 | sz3-xyt | 0.99994 | 0 |
| stl2 | compact | 2004-06-18 | 1.60 | 1.25 | sz3-xyt | 0.99988 | 0 |
| stl2 | compact | 2007-02-23 | 1.85 | 1.07 | sz3-xyt | 0.99994 | 0 |
| stl2 | compact | 2009-08-30 | 1.57 | 1.06 | sz3-xyt | 0.99982 | 0 |
| stl2 | compact | 2014-02-11 | 1.85 | 1.06 | sz3-xyt | 0.99994 | 0 |
| stl2 | compact | 2016-01-11 | 1.86 | 1.06 | sz3-xyt | 0.99976 | 0 |
| stl2 | compact | 2017-06-13 | 1.60 | 1.10 | sz3-xyt | 0.99969 | 0 |
| stl2 | compact | 2020-10-04 | 1.60 | 1.04 | sz3-xyt | 0.99976 | 0 |
| stl2 | compact | 2024-04-10 | 1.75 | 1.22 | sz3-xyt | 1.00000 | 0 |
| stl2 | compact | 2026-11-07 | 1.71 | 1.18 | sz3-xyt | 0.99988 | 0 |
| stl2 | standard | 1996-02-17 | 1.85 | 1.61 | sz3-xyt | 1.00006 | 2 |
| stl2 | standard | 1998-03-20 | 1.84 | 1.63 | sz3-xyt | 1.00006 | 12 |
| stl2 | standard | 2001-09-25 | 1.60 | 1.63 | sz3-xyt | 1.00006 | 13 |
| stl2 | standard | 2004-06-18 | 1.61 | 1.67 | sz3-xyt | 1.00006 | 12 |
| stl2 | standard | 2007-02-23 | 1.84 | 1.61 | sz3-xyt | 1.00006 | 2 |
| stl2 | standard | 2009-08-30 | 1.58 | 1.66 | sz3-xyt | 1.00006 | 11 |
| stl2 | standard | 2014-02-11 | 1.86 | 1.61 | sz3-xyt | 1.00006 | 5 |
| stl2 | standard | 2016-01-11 | 1.85 | 1.59 | sz3-xyt | 1.00006 | 5 |
| stl2 | standard | 2017-06-13 | 1.61 | 1.67 | sz3-xyt | 1.00006 | 14 |
| stl2 | standard | 2020-10-04 | 1.62 | 1.61 | sz3-xyt | 1.00006 | 11 |
| stl2 | standard | 2024-04-10 | 1.76 | 1.63 | sz3-xyt | 1.00006 | 11 |
| stl2 | standard | 2026-11-07 | 1.73 | 1.59 | sz3-xyt | 1.00006 | 8 |
| stl3 | compact | 1996-08-15 | 2.37 | 1.06 | sz3-xyt | 0.99994 | 0 |
| stl3 | compact | 1998-06-07 | 2.27 | 0.96 | sz3-xyt | 0.99957 | 0 |
| stl3 | compact | 2001-04-06 | 2.62 | 1.06 | sz3-xyt | 0.99915 | 0 |
| stl3 | compact | 2003-03-05 | 2.75 | 1.09 | sz3-xyt | 0.99994 | 0 |
| stl3 | compact | 2005-09-10 | 2.32 | 0.95 | sz3-xyt | 0.99982 | 0 |
| stl3 | compact | 2009-09-06 | 2.28 | 1.05 | sz3-xyt | 0.99988 | 0 |
| stl3 | compact | 2012-10-15 | 2.25 | 0.88 | sz3-xyt | 0.99951 | 0 |
| stl3 | compact | 2016-06-10 | 2.25 | 0.97 | sz3-xyt | 0.99957 | 0 |
| stl3 | compact | 2017-11-27 | 2.40 | 0.93 | sz3-xyt | 0.99982 | 0 |
| stl3 | compact | 2020-09-19 | 2.25 | 0.93 | sz3-xyt | 0.99933 | 0 |
| stl3 | compact | 2022-12-05 | 2.34 | 1.02 | sz3-xyt | 0.99908 | 0 |
| stl3 | compact | 2024-12-10 | 2.35 | 0.92 | sz3-xyt | 0.99982 | 0 |
| stl3 | standard | 1996-08-15 | 2.25 | 1.36 | sz3-xyt | 0.99976 | 0 |
| stl3 | standard | 1998-06-07 | 2.24 | 1.35 | sz3-xyt | 1.00006 | 2 |
| stl3 | standard | 2001-04-06 | 2.53 | 1.40 | sz3-xyt | 1.00006 | 1 |
| stl3 | standard | 2003-03-05 | 2.55 | 1.44 | sz3-xyt | 1.00006 | 1 |
| stl3 | standard | 2005-09-10 | 2.24 | 1.34 | sz3-xyt | 1.00006 | 2 |
| stl3 | standard | 2009-09-06 | 2.23 | 1.34 | sz3-xyt | 1.00006 | 1 |
| stl3 | standard | 2012-10-15 | 2.24 | 1.30 | sz3-xyt | 1.00006 | 2 |
| stl3 | standard | 2016-06-10 | 2.22 | 1.35 | sz3-xyt | 1.00006 | 1 |
| stl3 | standard | 2017-11-27 | 2.35 | 1.33 | sz3-xyt | 1.00006 | 1 |
| stl3 | standard | 2020-09-19 | 2.22 | 1.33 | sz3-xyt | 1.00006 | 2 |
| stl3 | standard | 2022-12-05 | 2.36 | 1.34 | sz3-xyt | 1.00006 | 3 |
| stl3 | standard | 2024-12-10 | 2.34 | 1.33 | sz3-xyt | 0.99976 | 0 |
| stl4 | compact | 1996-01-20 | 3.04 | 1.14 | sz3-xyt | 0.99762 | 0 |
| stl4 | compact | 1998-09-25 | 3.59 | 1.21 | sz3-xyt | 0.99994 | 0 |
| stl4 | compact | 2001-08-20 | 2.95 | 1.18 | sz3-xyt | 0.99933 | 0 |
| stl4 | compact | 2005-03-12 | 3.54 | 1.16 | sz3-xyt | 0.99969 | 0 |
| stl4 | compact | 2008-02-07 | 3.13 | 1.13 | sz3-xyt | 0.99994 | 0 |
| stl4 | compact | 2009-11-29 | 2.94 | 1.08 | sz3-xyt | 0.99939 | 0 |
| stl4 | compact | 2012-03-09 | 3.58 | 1.18 | sz3-xyt | 0.99963 | 0 |
| stl4 | compact | 2014-10-21 | 3.22 | 1.12 | sz3-xyt | 0.99628 | 0 |
| stl4 | compact | 2016-10-04 | 3.55 | 1.19 | sz3-xyt | 0.99982 | 0 |
| stl4 | compact | 2020-09-16 | 3.49 | 1.21 | sz3-xyt | 0.99957 | 0 |
| stl4 | compact | 2024-05-16 | 3.22 | 1.12 | sz3-xyt | 0.99896 | 0 |
| stl4 | compact | 2026-09-06 | 3.26 | 1.21 | sz3-xyt | 0.99982 | 0 |
| stl4 | standard | 1996-01-20 | 2.69 | 1.38 | sz3-xyt | 0.99976 | 0 |
| stl4 | standard | 1998-09-25 | 2.98 | 1.57 | sz3-xyt | 1.00006 | 1 |
| stl4 | standard | 2001-08-20 | 2.61 | 1.42 | sz3-xyt | 1.00006 | 2 |
| stl4 | standard | 2005-03-12 | 2.99 | 1.47 | sz3-xyt | 1.00006 | 2 |
| stl4 | standard | 2008-02-07 | 2.72 | 1.39 | sz3-xyt | 1.00006 | 2 |
| stl4 | standard | 2009-11-29 | 2.60 | 1.34 | sz3-xyt | 1.00006 | 1 |
| stl4 | standard | 2012-03-09 | 3.01 | 1.47 | sz3-xyt | 0.99976 | 0 |
| stl4 | standard | 2014-10-21 | 2.80 | 1.43 | sz3-xyt | 0.99976 | 0 |
| stl4 | standard | 2016-10-04 | 2.99 | 1.56 | sz3-xyt | 0.99976 | 0 |
| stl4 | standard | 2020-09-16 | 2.92 | 1.52 | sz3-xyt | 1.00006 | 1 |
| stl4 | standard | 2024-05-16 | 2.84 | 1.43 | sz3-xyt | 1.00006 | 4 |
| stl4 | standard | 2026-09-06 | 2.74 | 1.46 | sz3-xyt | 1.00006 | 2 |
| strd | compact | 1996-01-11 | 0.86 | 0.66 | sz3-2d | 0.99959 | 0 |
| strd | compact | 1998-02-21 | 0.85 | 0.63 | sz3-2d | 0.99907 | 0 |
| strd | compact | 2001-05-12 | 0.82 | 0.62 | sz3-2d | 0.99983 | 0 |
| strd | compact | 2005-04-28 | 0.83 | 0.62 | sz3-2d | 0.99974 | 0 |
| strd | compact | 2006-12-09 | 0.88 | 0.66 | sz3-2d | 0.99965 | 0 |
| strd | compact | 2009-10-24 | 0.87 | 0.68 | sz3-2d | 0.99987 | 0 |
| strd | compact | 2013-05-09 | 0.83 | 0.62 | sz3-2d | 0.99682 | 0 |
| strd | compact | 2016-01-06 | 0.87 | 0.66 | sz3-2d | 0.99944 | 0 |
| strd | compact | 2018-09-16 | 0.83 | 0.62 | sz3-2d | 0.99984 | 0 |
| strd | compact | 2021-05-03 | 0.83 | 0.63 | sz3-2d | 0.99931 | 0 |
| strd | compact | 2023-11-26 | 0.85 | 0.65 | sz3-2d | 0.99877 | 0 |
| strd | compact | 2026-01-21 | 0.87 | 0.66 | sz3-2d | 0.99899 | 0 |
| strd | standard | 1996-01-11 | 0.91 | 0.89 | sz3-2d | 0.99995 | 0 |
| strd | standard | 1998-02-21 | 0.89 | 0.87 | sz3-2d | 0.99995 | 0 |
| strd | standard | 2001-05-12 | 0.89 | 0.89 | sz3-2d | 0.99995 | 0 |
| strd | standard | 2005-04-28 | 0.87 | 0.86 | sz3-2d | 0.99998 | 0 |
| strd | standard | 2006-12-09 | 0.94 | 0.92 | sz3-2d | 0.99997 | 0 |
| strd | standard | 2009-10-24 | 0.92 | 0.93 | sz3-2d | 0.99998 | 0 |
| strd | standard | 2013-05-09 | 0.89 | 0.90 | sz3-2d | 0.99999 | 0 |
| strd | standard | 2016-01-06 | 0.92 | 0.91 | sz3-2d | 0.99997 | 0 |
| strd | standard | 2018-09-16 | 0.88 | 0.87 | sz3-2d | 1.00000 | 0 |
| strd | standard | 2021-05-03 | 0.90 | 0.92 | sz3-2d | 1.00000 | 0 |
| strd | standard | 2023-11-26 | 0.91 | 0.93 | sz3-2d | 0.99999 | 0 |
| strd | standard | 2026-01-21 | 0.93 | 0.95 | sz3-2d | 1.00000 | 0 |
| swvl1 | compact | 1996-02-18 | 2.78 | 1.39 | sz3-xyt | 1.00000 | 0 |
| swvl1 | compact | 1998-01-30 | 2.80 | 1.38 | sz3-xyt | 1.00000 | 0 |
| swvl1 | compact | 2000-10-11 | 2.38 | 1.30 | sz3-xyt | 0.99998 | 0 |
| swvl1 | compact | 2003-04-20 | 2.27 | 1.29 | sz3-xyt | 0.99999 | 0 |
| swvl1 | compact | 2006-02-06 | 2.78 | 1.39 | sz3-xyt | 1.00000 | 0 |
| swvl1 | compact | 2009-04-16 | 2.41 | 1.33 | sz3-xyt | 0.99998 | 0 |
| swvl1 | compact | 2012-11-16 | 2.65 | 1.36 | sz3-xyt | 1.00000 | 0 |
| swvl1 | compact | 2016-04-27 | 2.28 | 1.35 | sz3-xyt | 0.99996 | 0 |
| swvl1 | compact | 2018-10-10 | 2.34 | 1.33 | sz3-xyt | 1.00000 | 0 |
| swvl1 | compact | 2020-09-10 | 2.30 | 1.32 | sz3-xyt | 1.00000 | 0 |
| swvl1 | compact | 2023-12-28 | 2.77 | 1.37 | sz3-xyt | 1.00000 | 0 |
| swvl1 | compact | 2026-05-04 | 2.23 | 1.31 | sz3-xyt | 0.99999 | 0 |
| swvl1 | standard | 1996-02-18 | 2.70 | 1.70 | sz3-xyt | 1.00000 | 1 |
| swvl1 | standard | 1998-01-30 | 2.70 | 1.66 | sz3-xyt | 1.00000 | 3 |
| swvl1 | standard | 2000-10-11 | 2.40 | 1.65 | sz3-xyt | 1.00000 | 1 |
| swvl1 | standard | 2003-04-20 | 2.31 | 1.66 | sz3-xyt | 0.99999 | 0 |
| swvl1 | standard | 2006-02-06 | 2.73 | 1.70 | sz3-xyt | 0.99999 | 0 |
| swvl1 | standard | 2009-04-16 | 2.44 | 1.67 | sz3-xyt | 1.00000 | 1 |
| swvl1 | standard | 2012-11-16 | 2.63 | 1.66 | sz3-xyt | 1.00000 | 1 |
| swvl1 | standard | 2016-04-27 | 2.31 | 1.69 | sz3-xyt | 1.00000 | 1 |
| swvl1 | standard | 2018-10-10 | 2.36 | 1.64 | sz3-xyt | 1.00000 | 2 |
| swvl1 | standard | 2020-09-10 | 2.29 | 1.66 | sz3-xyt | 1.00000 | 2 |
| swvl1 | standard | 2023-12-28 | 2.70 | 1.66 | sz3-xyt | 1.00000 | 1 |
| swvl1 | standard | 2026-05-04 | 2.28 | 1.69 | sz3-xyt | 1.00000 | 3 |
| swvl1 | fine | 1996-02-18 | 2.56 | 1.78 | sz3-lr | 0.99999 | 0 |
| swvl1 | fine | 1998-01-30 | 2.56 | 1.70 | sz3-lr | 0.99999 | 0 |
| swvl1 | fine | 2000-10-11 | 2.36 | 1.82 | sz3-lr | 0.99999 | 0 |
| swvl1 | fine | 2003-04-20 | 2.26 | 1.70 | sz3-lr | 1.00005 | 2 |
| swvl1 | fine | 2006-02-06 | 2.60 | 1.74 | sz3-lr | 1.00000 | 1 |
| swvl1 | fine | 2009-04-16 | 2.38 | 1.90 | sz3-lr | 0.99999 | 0 |
| swvl1 | fine | 2012-11-16 | 2.55 | 1.73 | sz3-lr | 1.00005 | 2 |
| swvl1 | fine | 2016-04-27 | 2.26 | 1.82 | sz3-lr | 1.00005 | 1 |
| swvl1 | fine | 2018-10-10 | 2.31 | 1.71 | sz3-lr | 0.99999 | 0 |
| swvl1 | fine | 2020-09-10 | 2.24 | 1.73 | sz3-lr | 0.99999 | 0 |
| swvl1 | fine | 2023-12-28 | 2.59 | 1.80 | sz3-lr | 0.99999 | 0 |
| swvl1 | fine | 2026-05-04 | 2.24 | 1.80 | sz3-lr | 1.00005 | 1 |
| swvl2 | compact | 1996-04-23 | 2.94 | 1.34 | sz3-xyt | 0.99998 | 0 |
| swvl2 | compact | 1998-02-03 | 3.51 | 1.43 | sz3-xyt | 0.99996 | 0 |
| swvl2 | compact | 2000-09-09 | 2.91 | 1.35 | sz3-xyt | 0.99999 | 0 |
| swvl2 | compact | 2003-07-31 | 2.86 | 1.36 | sz3-xyt | 0.99995 | 0 |
| swvl2 | compact | 2007-01-15 | 3.44 | 1.42 | sz3-xyt | 1.00000 | 0 |
| swvl2 | compact | 2009-09-04 | 2.93 | 1.37 | sz3-xyt | 1.00000 | 0 |
| swvl2 | compact | 2011-08-09 | 2.80 | 1.35 | sz3-xyt | 1.00000 | 0 |
| swvl2 | compact | 2014-10-19 | 3.08 | 1.37 | sz3-xyt | 1.00000 | 0 |
| swvl2 | compact | 2017-11-10 | 3.24 | 1.41 | sz3-xyt | 0.99998 | 0 |
| swvl2 | compact | 2020-03-20 | 3.14 | 1.38 | sz3-xyt | 0.99995 | 0 |
| swvl2 | compact | 2023-09-04 | 2.95 | 1.36 | sz3-xyt | 0.99999 | 0 |
| swvl2 | compact | 2026-08-22 | 2.93 | 1.37 | sz3-xyt | 0.99995 | 0 |
| swvl2 | standard | 1996-04-23 | 2.87 | 1.63 | sz3-xyt | 1.00000 | 2 |
| swvl2 | standard | 1998-02-03 | 3.27 | 1.67 | sz3-xyt | 0.99999 | 0 |
| swvl2 | standard | 2000-09-09 | 2.80 | 1.58 | sz3-xyt | 1.00000 | 1 |
| swvl2 | standard | 2003-07-31 | 2.75 | 1.60 | sz3-xyt | 0.99999 | 0 |
| swvl2 | standard | 2007-01-15 | 3.20 | 1.65 | sz3-xyt | 0.99997 | 0 |
| swvl2 | standard | 2009-09-04 | 2.81 | 1.62 | sz3-xyt | 0.99999 | 0 |
| swvl2 | standard | 2011-08-09 | 2.72 | 1.62 | sz3-xyt | 0.99999 | 0 |
| swvl2 | standard | 2014-10-19 | 2.93 | 1.60 | sz3-xyt | 1.00000 | 3 |
| swvl2 | standard | 2017-11-10 | 3.03 | 1.61 | sz3-xyt | 1.00000 | 1 |
| swvl2 | standard | 2020-03-20 | 3.02 | 1.65 | sz3-xyt | 0.99999 | 0 |
| swvl2 | standard | 2023-09-04 | 2.83 | 1.59 | sz3-xyt | 1.00000 | 1 |
| swvl2 | standard | 2026-08-22 | 2.81 | 1.63 | sz3-xyt | 1.00000 | 1 |
| swvl3 | compact | 1996-02-27 | 4.43 | 1.54 | sz3-xyt | 0.99989 | 0 |
| swvl3 | compact | 1998-05-12 | 3.69 | 1.43 | sz3-xyt | 0.99981 | 0 |
| swvl3 | compact | 2001-04-24 | 3.84 | 1.44 | sz3-xyt | 0.99985 | 0 |
| swvl3 | compact | 2003-12-23 | 4.31 | 1.54 | sz3-xyt | 0.99995 | 0 |
| swvl3 | compact | 2007-01-20 | 4.20 | 1.51 | sz3-xyt | 0.99992 | 0 |
| swvl3 | compact | 2009-06-11 | 3.65 | 1.44 | sz3-xyt | 0.99995 | 0 |
| swvl3 | compact | 2012-06-05 | 3.68 | 1.45 | sz3-xyt | 0.99976 | 0 |
| swvl3 | compact | 2014-10-31 | 4.22 | 1.54 | sz3-xyt | 0.99907 | 0 |
| swvl3 | compact | 2017-06-16 | 3.56 | 1.44 | sz3-xyt | 0.99981 | 0 |
| swvl3 | compact | 2021-04-12 | 3.92 | 1.46 | sz3-xyt | 0.99974 | 0 |
| swvl3 | compact | 2023-01-17 | 4.30 | 1.52 | sz3-xyt | 0.99996 | 0 |
| swvl3 | compact | 2026-09-22 | 4.21 | 1.54 | sz3-xyt | 0.99990 | 0 |
| swvl3 | standard | 1996-02-27 | 3.80 | 1.73 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 1998-05-12 | 3.32 | 1.67 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 2001-04-24 | 3.44 | 1.68 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 2003-12-23 | 3.70 | 1.72 | sz3-xyt | 0.99997 | 0 |
| swvl3 | standard | 2007-01-20 | 3.65 | 1.70 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 2009-06-11 | 3.23 | 1.67 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 2012-06-05 | 3.26 | 1.68 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 2014-10-31 | 3.62 | 1.74 | sz3-xyt | 0.99997 | 0 |
| swvl3 | standard | 2017-06-16 | 3.15 | 1.66 | sz3-xyt | 1.00000 | 2 |
| swvl3 | standard | 2021-04-12 | 3.53 | 1.72 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 2023-01-17 | 3.67 | 1.70 | sz3-xyt | 0.99999 | 0 |
| swvl3 | standard | 2026-09-22 | 3.54 | 1.72 | sz3-xyt | 0.99999 | 0 |
| swvl4 | compact | 1996-03-19 | 5.42 | 1.63 | sz3-xyt | 0.99972 | 0 |
| swvl4 | compact | 1998-07-25 | 5.09 | 1.60 | sz3-xyt | 0.99924 | 0 |
| swvl4 | compact | 2000-12-10 | 5.48 | 1.65 | sz3-xyt | 0.99925 | 0 |
| swvl4 | compact | 2004-09-09 | 5.32 | 1.62 | sz3-xyt | 0.99477 | 0 |
| swvl4 | compact | 2006-10-24 | 5.33 | 1.60 | sz3-xyt | 0.99965 | 0 |
| swvl4 | compact | 2009-06-20 | 5.18 | 1.60 | sz3-xyt | 0.99941 | 0 |
| swvl4 | compact | 2012-07-31 | 5.20 | 1.62 | sz3-xyt | 0.99382 | 0 |
| swvl4 | compact | 2015-08-03 | 5.14 | 1.60 | sz3-xyt | 0.99834 | 0 |
| swvl4 | compact | 2018-05-03 | 5.18 | 1.59 | sz3-xyt | 0.99849 | 0 |
| swvl4 | compact | 2020-10-26 | 5.44 | 1.64 | sz3-xyt | 0.97977 | 0 |
| swvl4 | compact | 2023-03-05 | 5.37 | 1.61 | sz3-xyt | 0.99427 | 0 |
| swvl4 | compact | 2026-11-20 | 5.53 | 1.65 | sz3-xyt | 0.99964 | 0 |
| swvl4 | standard | 1996-03-19 | 4.57 | 1.73 | sz3-lr | 0.99999 | 0 |
| swvl4 | standard | 1998-07-25 | 4.11 | 1.67 | sz3-lr | 0.99972 | 0 |
| swvl4 | standard | 2000-12-10 | 4.56 | 1.78 | sz3-lr | 0.99990 | 0 |
| swvl4 | standard | 2004-09-09 | 4.36 | 1.78 | sz3-xyt | 0.99984 | 0 |
| swvl4 | standard | 2006-10-24 | 4.53 | 1.76 | sz3-lr | 0.99960 | 0 |
| swvl4 | standard | 2009-06-20 | 4.23 | 1.74 | sz3-xyt | 0.99972 | 0 |
| swvl4 | standard | 2012-07-31 | 4.22 | 1.72 | sz3-lr | 0.99978 | 0 |
| swvl4 | standard | 2015-08-03 | 4.23 | 1.73 | sz3-lr | 0.99954 | 0 |
| swvl4 | standard | 2018-05-03 | 4.40 | 1.78 | sz3-xyt | 0.99987 | 0 |
| swvl4 | standard | 2020-10-26 | 4.49 | 1.79 | sz3-xyt | 0.99969 | 0 |
| swvl4 | standard | 2023-03-05 | 4.59 | 1.79 | sz3-lr | 0.99999 | 0 |
| swvl4 | standard | 2026-11-20 | 4.67 | 1.76 | sz3-lr | 0.99957 | 0 |
| t2m | compact | 1996-02-06 | 1.24 | 1.46 | sz3-xyt | 1.00000 | 0 |
| t2m | compact | 1997-12-21 | 1.25 | 1.44 | sz3 | 1.00000 | 0 |
| t2m | compact | 2001-06-22 | 1.20 | 1.43 | sz3-xyt | 1.00000 | 0 |
| t2m | compact | 2004-01-04 | 1.25 | 1.45 | sz3 | 1.00000 | 0 |
| t2m | compact | 2006-09-20 | 1.19 | 1.39 | sz3 | 1.00000 | 0 |
| t2m | compact | 2009-11-29 | 1.25 | 1.43 | sz3-xyt | 1.00000 | 0 |
| t2m | compact | 2012-11-03 | 1.23 | 1.43 | sz3-xyt | 1.00000 | 0 |
| t2m | compact | 2014-08-23 | 1.18 | 1.44 | sz3 | 1.00000 | 0 |
| t2m | compact | 2016-12-15 | 1.24 | 1.43 | sz3 | 1.00000 | 0 |
| t2m | compact | 2020-07-28 | 1.19 | 1.40 | sz3 | 1.00000 | 0 |
| t2m | compact | 2023-09-29 | 1.21 | 1.41 | sz3 | 1.00000 | 0 |
| t2m | compact | 2026-09-11 | 1.19 | 1.39 | sz3 | 1.00000 | 0 |
| t2m | standard | 1996-02-06 | 1.32 | 1.75 | sz3-lr | 1.00006 | 124 |
| t2m | standard | 1997-12-21 | 1.32 | 1.76 | sz3-xyt | 1.00006 | 115 |
| t2m | standard | 2001-06-22 | 1.27 | 1.76 | sz3-xyt | 1.00006 | 140 |
| t2m | standard | 2004-01-04 | 1.32 | 1.64 | sz3-xyt | 1.00006 | 113 |
| t2m | standard | 2006-09-20 | 1.27 | 1.75 | sz3-xyt | 1.00006 | 103 |
| t2m | standard | 2009-11-29 | 1.32 | 1.64 | sz3-xyt | 1.00006 | 109 |
| t2m | standard | 2012-11-03 | 1.31 | 1.75 | sz3-xyt | 1.00006 | 115 |
| t2m | standard | 2014-08-23 | 1.26 | 1.74 | sz3-xyt | 1.00006 | 119 |
| t2m | standard | 2016-12-15 | 1.31 | 1.74 | sz3-xyt | 1.00006 | 116 |
| t2m | standard | 2020-07-28 | 1.27 | 1.76 | sz3-xyt | 1.00006 | 119 |
| t2m | standard | 2023-09-29 | 1.30 | 1.75 | sz3-xyt | 1.00006 | 133 |
| t2m | standard | 2026-09-11 | 1.27 | 1.75 | sz3-xyt | 1.00006 | 129 |
| t2m | fine | 1996-02-06 | 1.39 | 1.54 | sz3-lr | 1.00098 | 1692 |
| t2m | fine | 1997-12-21 | 1.39 | 1.55 | sz3-lr | 1.00098 | 1806 |
| t2m | fine | 2001-06-22 | 1.38 | 1.53 | sz3-lr | 1.00098 | 2242 |
| t2m | fine | 2004-01-04 | 1.39 | 1.54 | sz3-lr | 1.00098 | 1807 |
| t2m | fine | 2006-09-20 | 1.38 | 1.54 | sz3-lr | 1.00098 | 2125 |
| t2m | fine | 2009-11-29 | 1.39 | 1.59 | sz3-lr | 1.00098 | 1889 |
| t2m | fine | 2012-11-03 | 1.39 | 1.56 | sz3-lr | 1.00098 | 2006 |
| t2m | fine | 2014-08-23 | 1.37 | 1.52 | sz3-lr | 1.00098 | 2219 |
| t2m | fine | 2016-12-15 | 1.38 | 1.54 | sz3-lr | 1.00098 | 1773 |
| t2m | fine | 2020-07-28 | 1.39 | 1.50 | sz3-lr | 1.00098 | 2305 |
| t2m | fine | 2023-09-29 | 1.39 | 1.54 | sz3-lr | 1.00098 | 2152 |
| t2m | fine | 2026-09-11 | 1.38 | 1.51 | sz3-lr | 1.00098 | 2299 |
| tp | compact | 1996-04-16 | 0.60 | 0.45 | sz3 | 0.99985 | 0 |
| tp | compact | 1998-03-01 | 0.50 | 0.36 | sz3 | 0.99999 | 0 |
| tp | compact | 2001-01-31 | 0.62 | 0.48 | sz3 | 0.99995 | 0 |
| tp | compact | 2004-05-11 | 0.50 | 0.36 | sz3 | 0.99997 | 0 |
| tp | compact | 2006-10-28 | 0.60 | 0.44 | sz3 | 1.00000 | 0 |
| tp | compact | 2008-10-07 | 0.62 | 0.46 | sz3 | 0.99996 | 0 |
| tp | compact | 2012-04-08 | 0.58 | 0.42 | sz3 | 0.99999 | 0 |
| tp | compact | 2014-11-05 | 0.60 | 0.44 | sz3 | 0.99997 | 0 |
| tp | compact | 2017-05-26 | 0.47 | 0.34 | sz3 | 0.99999 | 0 |
| tp | compact | 2020-03-20 | 0.60 | 0.45 | sz3 | 0.99999 | 0 |
| tp | compact | 2022-10-12 | 0.54 | 0.39 | sz3 | 0.99997 | 0 |
| tp | compact | 2024-09-29 | 0.59 | 0.42 | sz3 | 0.99998 | 0 |
| tp | standard | 1996-04-16 | 1.06 | 0.83 | sz3-2d | 1.00000 | 0 |
| tp | standard | 1998-03-01 | 0.95 | 0.72 | sz3-xyt | 1.00000 | 0 |
| tp | standard | 2001-01-31 | 1.11 | 0.84 | sz3-xyt | 1.00000 | 0 |
| tp | standard | 2004-05-11 | 0.97 | 0.74 | sz3-2d | 0.99999 | 0 |
| tp | standard | 2006-10-28 | 1.10 | 0.82 | sz3-2d | 1.00000 | 0 |
| tp | standard | 2008-10-07 | 1.09 | 0.85 | sz3-2d | 1.00000 | 0 |
| tp | standard | 2012-04-08 | 1.07 | 0.81 | sz3-2d | 1.00000 | 0 |
| tp | standard | 2014-11-05 | 1.08 | 0.83 | sz3-2d | 0.99999 | 0 |
| tp | standard | 2017-05-26 | 0.94 | 0.71 | sz3 | 1.00000 | 0 |
| tp | standard | 2020-03-20 | 1.11 | 0.84 | sz3 | 0.99999 | 0 |
| tp | standard | 2022-10-12 | 1.06 | 0.78 | sz3 | 0.99999 | 0 |
| tp | standard | 2024-09-29 | 1.10 | 0.82 | sz3-2d | 1.00000 | 0 |
| tp | fine | 1996-04-16 | 1.51 | 1.24 | sz3-2d | 1.00000 | 0 |
| tp | fine | 1998-03-01 | 1.45 | 1.17 | sz3-xyt | 1.00000 | 3 |
| tp | fine | 2001-01-31 | 1.58 | 1.25 | sz3-xyt | 1.00000 | 0 |
| tp | fine | 2004-05-11 | 1.49 | 1.22 | sz3-2d | 1.00000 | 0 |
| tp | fine | 2006-10-28 | 1.59 | 1.28 | sz3-xyt | 1.00000 | 0 |
| tp | fine | 2008-10-07 | 1.57 | 1.28 | sz3-xyt | 1.00001 | 1 |
| tp | fine | 2012-04-08 | 1.55 | 1.26 | sz3-xyt | 1.00000 | 0 |
| tp | fine | 2014-11-05 | 1.56 | 1.27 | sz3-xyt | 1.00000 | 0 |
| tp | fine | 2017-05-26 | 1.50 | 1.21 | sz3-2d | 1.00000 | 0 |
| tp | fine | 2020-03-20 | 1.58 | 1.24 | sz3-xyt | 1.00000 | 0 |
| tp | fine | 2022-10-12 | 1.61 | 1.26 | sz3-xyt | 1.00000 | 0 |
| tp | fine | 2024-09-29 | 1.61 | 1.27 | sz3-2d | 1.00000 | 0 |
| u10 | compact | 1996-01-08 | 1.33 | 1.13 | sz3 | 0.99997 | 0 |
| u10 | compact | 1999-04-04 | 1.28 | 1.09 | sz3 | 0.99994 | 0 |
| u10 | compact | 2001-09-24 | 1.26 | 1.10 | sz3 | 0.99997 | 0 |
| u10 | compact | 2004-12-17 | 1.28 | 1.09 | sz3-xyt | 0.99998 | 0 |
| u10 | compact | 2007-02-09 | 1.32 | 1.14 | sz3 | 0.99984 | 0 |
| u10 | compact | 2009-02-20 | 1.30 | 1.15 | sz3 | 0.99998 | 0 |
| u10 | compact | 2012-12-01 | 1.30 | 1.12 | sz3-xyt | 0.99998 | 0 |
| u10 | compact | 2014-11-01 | 1.27 | 1.10 | sz3 | 0.99998 | 0 |
| u10 | compact | 2017-01-19 | 1.31 | 1.14 | sz3 | 0.99981 | 0 |
| u10 | compact | 2020-12-25 | 1.32 | 1.13 | sz3 | 0.99996 | 0 |
| u10 | compact | 2023-01-15 | 1.30 | 1.09 | sz3-xyt | 0.99998 | 0 |
| u10 | compact | 2026-08-20 | 1.22 | 1.09 | sz3 | 1.00000 | 0 |
| u10 | standard | 1996-01-08 | 1.23 | 1.66 | sz3-xyt | 0.99999 | 0 |
| u10 | standard | 1999-04-04 | 1.21 | 1.68 | sz3-xyt | 1.00000 | 0 |
| u10 | standard | 2001-09-24 | 1.20 | 1.63 | sz3 | 0.99999 | 0 |
| u10 | standard | 2004-12-17 | 1.21 | 1.66 | sz3 | 1.00000 | 0 |
| u10 | standard | 2007-02-09 | 1.23 | 1.66 | sz3-xyt | 1.00000 | 0 |
| u10 | standard | 2009-02-20 | 1.22 | 1.70 | sz3-xyt | 0.99997 | 0 |
| u10 | standard | 2012-12-01 | 1.21 | 1.66 | sz3-xyt | 1.00000 | 0 |
| u10 | standard | 2014-11-01 | 1.19 | 1.63 | sz3 | 1.00000 | 0 |
| u10 | standard | 2017-01-19 | 1.23 | 1.66 | sz3-xyt | 1.00000 | 0 |
| u10 | standard | 2020-12-25 | 1.23 | 1.67 | sz3-xyt | 1.00000 | 0 |
| u10 | standard | 2023-01-15 | 1.22 | 1.66 | sz3 | 0.99999 | 0 |
| u10 | standard | 2026-08-20 | 1.18 | 1.59 | sz3 | 1.00000 | 0 |
| v10 | compact | 1996-01-11 | 1.28 | 1.08 | sz3 | 0.99970 | 0 |
| v10 | compact | 1999-03-01 | 1.28 | 1.08 | sz3 | 0.99998 | 0 |
| v10 | compact | 2001-01-28 | 1.31 | 1.10 | sz3 | 0.99998 | 0 |
| v10 | compact | 2004-04-05 | 1.25 | 1.08 | sz3 | 0.99991 | 0 |
| v10 | compact | 2006-07-13 | 1.25 | 1.08 | sz3 | 0.99998 | 0 |
| v10 | compact | 2009-08-14 | 1.23 | 1.05 | sz3 | 0.99995 | 0 |
| v10 | compact | 2012-09-27 | 1.26 | 1.10 | sz3 | 0.99997 | 0 |
| v10 | compact | 2014-10-14 | 1.27 | 1.08 | sz3 | 0.99996 | 0 |
| v10 | compact | 2016-05-06 | 1.22 | 1.06 | sz3 | 0.99995 | 0 |
| v10 | compact | 2021-01-07 | 1.30 | 1.11 | sz3 | 0.99997 | 0 |
| v10 | compact | 2023-12-25 | 1.26 | 1.10 | sz3 | 0.99999 | 0 |
| v10 | compact | 2025-08-26 | 1.22 | 1.08 | sz3 | 0.99993 | 0 |
| v10 | standard | 1996-01-11 | 1.21 | 1.62 | sz3 | 1.00000 | 1 |
| v10 | standard | 1999-03-01 | 1.22 | 1.61 | sz3 | 0.99998 | 0 |
| v10 | standard | 2001-01-28 | 1.24 | 1.65 | sz3 | 1.00000 | 0 |
| v10 | standard | 2004-04-05 | 1.20 | 1.59 | sz3 | 1.00000 | 1 |
| v10 | standard | 2006-07-13 | 1.21 | 1.58 | sz3 | 1.00000 | 0 |
| v10 | standard | 2009-08-14 | 1.19 | 1.55 | sz3 | 1.00000 | 0 |
| v10 | standard | 2012-09-27 | 1.21 | 1.59 | sz3 | 1.00000 | 0 |
| v10 | standard | 2014-10-14 | 1.22 | 1.61 | sz3 | 1.00000 | 0 |
| v10 | standard | 2016-05-06 | 1.18 | 1.55 | sz3 | 1.00000 | 0 |
| v10 | standard | 2021-01-07 | 1.23 | 1.65 | sz3 | 1.00000 | 0 |
| v10 | standard | 2023-12-25 | 1.20 | 1.62 | sz3 | 1.00000 | 0 |
| v10 | standard | 2025-08-26 | 1.19 | 1.57 | sz3 | 1.00000 | 0 |

SPERR is smaller than Névé in 77 of 540 cases and smaller than every other codec but Névé in 177; median SPERR / Névé 1.48. Over the bound as float32 in 140 cases, by at most 0.10 %.

## Speed

Seconds for one variable-day at one bound (24 hours of the 1801 x 3600 grid, 622 MB as float32), and the throughput that is. Measured while the machine's eight cores were all busy with other cases, so every figure is lower than on an idle machine; the order between codecs is what to read. Névé's time is the dataset's writer on two threads, with its checks, and its reader. The others run as their packages do by default, and their time leaves out filling the sea and coding the mask. SPERR is a WebAssembly build on one thread, coding the day as one volume, and its speed depends heavily on the machine (README).

There are two SPERR builds in common use and they are far apart. This run uses `numcodecs-wasm-sperr` 0.2.0, the one ClimateBenchPress ships: the slowest codec here, and the one that gives small files. The HDF5 filter in `hdf5plugin` is an older SPERR that runs natively and faster but gave files 1.9 to 3.3 times larger at the same bound on the benchmark's fields (`paper-access/sperr_builds.csv`); it is not used here.

| Codec | Cases | Encode, median s | Decode, median s | Encode MB/s | Decode MB/s |
|---|---:|---:|---:|---:|---:|
| neve | 540 | 6.9 | 1.6 | 90 | 394 |
| sz3 | 1620 | 4.2 | 2.1 | 146 | 290 |
| sz3-lr | 1620 | 6.5 | 3.6 | 96 | 173 |
| sz3-interp | 1620 | 4.7 | 2.4 | 132 | 259 |
| sz3-xyt | 1620 | 4.8 | 1.9 | 129 | 335 |
| sz3-2d | 1620 | 3.8 | 1.7 | 166 | 361 |
| zfp | 1620 | 2.2 | 1.2 | 284 | 498 |
| sperr | 540 | 26 | 13 | 24 | 47 |
| blosc-lz4 | 240 | 0.4 | n/a | 1729 | n/a |
| pcodec | 240 | 6.1 | n/a | 103 | n/a |

## Rain and snowfall: totals and dry points

| Variable | Profile | Codec | Days | Global total, mean error | worst | Dry points made wet |
|---|---|---|---:|---:|---:|---:|
| sf | compact | neve | 12 | -0.997 % | -4.335 % | 0.00 % |
| sf | compact | sperr | 12 | +0.043 % | +0.575 % | 85.70 % |
| sf | compact | sz3 | 36 | +7.783 % | +26.762 % | 31.89 % |
| sf | compact | sz3-2d | 36 | +2.683 % | +12.963 % | 55.68 % |
| sf | compact | sz3-interp | 36 | +1.705 % | +15.545 % | 60.65 % |
| sf | compact | sz3-lr | 36 | -15.707 % | -28.533 % | 98.59 % |
| sf | compact | sz3-xyt | 36 | +7.372 % | +19.124 % | 31.90 % |
| sf | compact | zfp | 36 | -0.334 % | -0.664 % | 1.50 % |
| sf | standard | neve | 12 | -0.198 % | -1.028 % | 0.00 % |
| sf | standard | sperr | 12 | -0.020 % | -0.189 % | 85.70 % |
| sf | standard | sz3 | 36 | +4.436 % | +6.296 % | 32.38 % |
| sf | standard | sz3-2d | 36 | +4.693 % | +12.601 % | 58.32 % |
| sf | standard | sz3-interp | 36 | +0.783 % | +2.271 % | 60.86 % |
| sf | standard | sz3-lr | 36 | -2.519 % | -6.196 % | 98.71 % |
| sf | standard | sz3-xyt | 36 | +2.802 % | +6.296 % | 47.22 % |
| sf | standard | zfp | 36 | -0.053 % | -0.126 % | 2.80 % |
| tp | compact | neve | 12 | -0.114 % | -0.193 % | 0.00 % |
| tp | compact | sperr | 12 | -0.083 % | -0.150 % | 100.00 % |
| tp | compact | sz3 | 36 | +6.408 % | +9.669 % | 60.82 % |
| tp | compact | sz3-2d | 36 | +6.020 % | +8.991 % | 84.58 % |
| tp | compact | sz3-interp | 36 | -0.308 % | -1.441 % | 92.38 % |
| tp | compact | sz3-lr | 36 | -1.237 % | -3.044 % | 99.08 % |
| tp | compact | sz3-xyt | 36 | +5.801 % | +9.222 % | 63.77 % |
| tp | compact | zfp | 36 | -0.126 % | -0.283 % | 6.11 % |
| tp | fine | neve | 12 | +0.001 % | +0.004 % | 0.00 % |
| tp | fine | sperr | 12 | -0.000 % | -0.003 % | 100.00 % |
| tp | fine | sz3 | 36 | +0.173 % | +0.304 % | 67.25 % |
| tp | fine | sz3-2d | 36 | +0.132 % | +0.293 % | 86.98 % |
| tp | fine | sz3-interp | 36 | -0.045 % | -0.095 % | 93.76 % |
| tp | fine | sz3-lr | 36 | +0.001 % | -0.034 % | 99.31 % |
| tp | fine | sz3-xyt | 36 | +0.123 % | +0.228 % | 73.08 % |
| tp | fine | zfp | 36 | -0.002 % | -0.008 % | 27.63 % |
| tp | standard | neve | 12 | -0.004 % | +0.045 % | 0.00 % |
| tp | standard | sperr | 12 | -0.008 % | -0.027 % | 100.00 % |
| tp | standard | sz3 | 36 | +2.297 % | +3.362 % | 63.32 % |
| tp | standard | sz3-2d | 36 | +2.192 % | +4.781 % | 85.86 % |
| tp | standard | sz3-interp | 36 | +0.108 % | +0.874 % | 93.07 % |
| tp | standard | sz3-lr | 36 | +0.289 % | +1.551 % | 99.26 % |
| tp | standard | sz3-xyt | 36 | +2.120 % | +3.362 % | 66.07 % |
| tp | standard | zfp | 36 | -0.028 % | -0.089 % | 12.70 % |
