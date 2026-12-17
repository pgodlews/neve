# ERA5-Land: a 1 % sample of the published files checked against the source

Run on 2026-12-16 with `exp/era5land_validate.py`, on a rented 8-core machine in Azure's
Italy North region (1.6 ms from ECMWF's ARCO store), in 4 h 40 min of wall time.

**What was checked.** The Hugging Face dataset `pgodlews/neve-era5-land` as published on
2026-12-16: the 20 variables that come from ECMWF's ARCO store, months 1996-01 to 2026-11.
A day was drawn for every variable in every decade and season, 1 % of the published
variable-days in all (seed 2026): 2,231 variable-days, 5,020 day-profiles. For each one
the 24 hours were read from the ARCO store and from every published profile, and compared
value by value. The ten variables that come from the Climate Data Store (runoff among
them) are not in the sample: fetching them takes a queued request per month.

**Then encoded again.** The same source hours were encoded with the code of neve 0.6.1
(commit `88012e4`, whose files are those of the public commit `46f0d80`) and compared with
the published chunks. For rain and snowfall they were also encoded with `mass_retries=0`,
which must reproduce the published values.

## Files

| File | What |
|---|---|
| `sample.csv` | the 2,231 variable-days and the profiles each has |
| `published.json` | which months and profiles the dataset held when the sample was drawn |
| `rows.csv` | one row per day and profile: every figure the summary is built from |
| `summary.md` | the three tables below, per variable and profile |

## Result

* **Bound.** Every value of every variable and profile is within its bound: 0 points over
  in 5,020 day-profiles. No difference in the missing-value mask, no value outside a
  physical limit, and no dry point made wet in rain or snowfall.
* **Small values made zero.** In snow depth and downward solar radiation, values within
  the bound of zero decode as exactly 0 (213 million points of compact snow depth on 111
  days). The bound allows it. Rain and snowfall have none: their small amounts are kept.
* **Encoding again.** For 18 of the 20 variables every chunk of every day comes out with
  the published values: nothing to redo. For rain and snowfall only the chunks the 0.6.1
  writer codes again differ: 60 (compact), 264 (standard) and 1,513 (fine) of 49,976 rain
  chunks, 19 and 133 of 29,337 snowfall chunks, for at most 0.45 % more bytes. With
  `mass_retries=0` all 223 rain and snowfall days reproduce the published values.
* **Totals.** The plain sum over grid points, which the writer keeps per chunk, is within
  0.02 % of the source's on average in every profile. The area-weighted global total is
  not: compact snowfall is 0.95 % low on average and 4.3 % low on its worst day, standard
  snowfall 0.07 % low, compact rain 0.10 % low. The cause is displacement inside a chunk
  (96 grid rows, 9.6 degrees of latitude): at a coarse bound an amount can decode a few
  rows from where it fell, the chunk's sum is unchanged, and its cos(latitude) weight is
  not. The Bands column of the totals table measures it: summed over 10 degree
  bands, 5.2 % of compact snowfall and 1.4 % of compact rain sits in another band than in
  the source. The 0.6.1 writer does not change this; a tolerance test
  (`exp/era5land_total_tolerance.py`) showed no setting of it does.

## Running it again

    python exp/era5land_validate.py run OUT      # reads sample.csv if OUT holds it
    python exp/era5land_validate.py summary OUT

It needs a Climate Data Store API token (the ARCO store answers 401 without one) and
about 100 MB of download and 4 GB of memory per variable-day. Copy `sample.csv` and
`published.json` into `OUT` first to check the same days. Hugging Face needs no token.
