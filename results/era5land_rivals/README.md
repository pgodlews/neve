# ERA5-Land: Névé against other codecs

Run on 2026-12-16 and 17 with `exp/era5land_rivals.py`, on the days of the validation
sample (`results/era5land_sample/sample.csv`): every tenth day of each of the 20 variables
that come from ECMWF's ARCO store, 240 variable-days, each at the two or three bounds the
dataset publishes: 540 cases. Every codec ran on all of them. The machine was a rented
8-core x86-64 Linux box (AMD EPYC 9V74, 64 GB) next to ECMWF's store.

In short: Névé is the smallest in 436 of the 540 cases after the work on the others
described below (the best other file is 1.30 times larger in the median case), and
smaller than SZ3 as shipped in all 540 (2.8 times in the median case). It is behind on
downward thermal and solar radiation, and on rain and snowfall at the compact and
standard bounds, where the smaller files turn dry points wet.

The results are in `summary.md` and `rows.csv`. This file says how each codec was run:
what was changed around the other codecs, and what works as shipped.

## Nothing in the other codecs was modified

They are the released packages, installed from PyPI:

| Codec | Package | Mode used |
|---|---|---|
| SZ3 | `pysz` 1.1.0 | absolute error bound = the profile's bound |
| ZFP | `zfpy` 1.0.1 | fixed accuracy, tolerance = the profile's bound |
| SPERR | `numcodecs-wasm-sperr` 0.2.0 | point-wise error, `pwe` = the profile's bound |
| Blosc-LZ4 | `numcodecs` 0.16.6 | lossless, level 5, byte shuffle, one block per hour |
| pcodec | `pcodec` 1.1.0 | lossless, default configuration |

All other settings are the packages' defaults. What we changed is what they are given
and how often they were tried.

## What works as shipped

"As shipped" means: hand the codec one day of one variable as it is (24 hours of the
1801 x 3600 grid as float32, with NaN over sea, which is two thirds of the grid), ask for
the bound, use default settings.

| Codec | Runs | Keeps the bound on land | Returns the missing values | So, as shipped |
|---|---|---|---|---|
| Névé | yes | yes | yes | works: one call |
| SZ3 | yes | yes | yes | works, but its file is larger than it need be (below) |
| ZFP | yes | **no** on this machine, in all 540 cases; yes on an arm64 Mac (below) | no: it returns numbers over sea | not usable: its documentation does not support NaN in lossy modes, and what happens depends on the machine |
| SPERR | no: it raises an error on NaN | | | needs the sea filled and a mask stored |
| Blosc-LZ4, pcodec | yes | lossless | yes | work |
| EBCC | not run | | | it does not take missing values |

### ZFP and missing values

Given a day with its NaN, `zfpy` 1.0.1 on the x86-64 machine of this run broke the bound
at land points in every one of the 540 cases: 81,244 of 53.1 million land values in the
median case, by a median of 1,472 times the bound (at its worst an error of
1,280 K in 2 m temperature). Before the run, the same package on the same two days had
kept the bound on an Apple arm64 laptop, and gave a file of a different size.
`exp/zfp_missing_values.py` shows it on a 5 MB piece of one rain day (Iberia and the
western Mediterranean, 1996-04-16, 448,536 land values):

| Tolerance | arm64 macOS: bytes, values over | x86-64 Linux: bytes, values over, worst error |
|---|---|---|
| 0.5 mm | 28,080, none | 38,888, 38 over, 8.9 times the tolerance |
| 0.1 mm | 61,112, none | 77,960, 36 over, 3.7 times |
| 0.01 mm | 115,192, none | 135,952, 159 over, 7.6 times |

We did not find the cause, and two synthetic fields with a block of NaN did not show it
on either machine. ZFP makes no promise here, so neither result is a defect; it means the
field cannot be handed over as it is. With the sea filled, ZFP kept the bound in all
1,080 runs on both fills.

### What Névé needs

Névé has presets for this dataset (`neve.era5land`: bound per profile, physical limits,
exact zeros for the accumulated variables), and for an array of one's own
`neve.profile_array` reports size against bound before anything is written. None of the
other codecs has an equivalent: the steps below are what a user of them would have to
work out and do.

## What we did for the other codecs

1. **Filled the sea.** SPERR cannot run without it, and SZ3 and ZFP are sensitive to it.
   Two fills, both ours: `smooth` (the mean of the nearest land, coarse to fine, then 100
   rounds of 4-neighbour averaging over the sea points) and `const` (the hour's land
   mean). A row-wise interpolation and a nearest-land fill were tried on three days and
   were never the smaller.
2. **Stored the missing-value mask** beside the filled field (bit-packed, zstd level 19,
   33.5 kB a day) and counted it in their size. After decoding, the mask is put back.
3. **Tried SZ3 five ways**: its default predictor on the day as a 3-D block, the
   Lorenzo-regression predictor, the interpolation predictor, the block transposed to
   longitude-latitude-hour, and each hour as its own 2-D field.
4. **Tried three inputs** for every SZ3 setting and for ZFP: as it is, `smooth`, `const`.
5. **Kept the smallest result** within the bound for each case. So "SZ3" in the size
   tables is the best of fifteen runs, and "ZFP" the best of the two filled runs (its
   third, on the field as it is, broke the bound). SPERR ran once per case, on the
   `smooth` input, which was the better one for it in every trial.
6. **Counted SPERR when it was over the bound by rounding.** Its output read as float32
   can pass the bound by up to 0.1 %; those cases still count for it.
7. **Gave every codec the whole day as one stream** (SZ3 2-D: one per hour). That is their
   best case for size, and it means the day can only be read whole. Névé's size is for
   the layout the dataset uses, 24 x 96 x 96 chunks in two bands that can be fetched
   separately, and includes the day's share of the file index (34,656 bytes).

How much this matters, on two days of the run:

| Day | Codec | As it is | Best of our fills, mask included |
|---|---|---:|---:|
| 2 m temperature, 1996-02-06, standard | Névé | 7.39 MB | |
| | SZ3 (default) | 16.5 MB | 13.7 MB |
| | ZFP | 50.3 MB, over the bound at 18,714 land values | 71.9 MB |
| | SPERR | error | 9.75 MB |
| rain, 1996-04-16, standard | Névé | 1.50 MB | |
| | SZ3 (default) | 4.58 MB | 1.28 MB |
| | ZFP | 11.6 MB, over the bound at 9,295 land values | 19.7 MB |
| | SPERR | error | 1.60 MB |

Over all 540 cases the work makes the best other file 52 % smaller than SZ3 as shipped
(median). `summary.md` has the comparison per variable, in the section "As shipped, and
after our work on the others", and a table of which input won for each codec.

## What we did not do for them

* **No tuning of ZFP's tolerance.** In fixed-accuracy mode ZFP's actual error was 0.15 to
  0.30 of the tolerance. Raising the tolerance until the error met the bound would make
  its files smaller, but then the bound would rest on a check after the fact, not on
  the codec's guarantee.
* **No chunked or multi-threaded SPERR.** The WebAssembly build runs on one thread and the
  day went in as one volume.
* **No post-processing.** Their output is not clamped to physical limits, and small
  values are not set to zero. The "dry points made wet" and total figures for rain and
  snowfall in `summary.md` are what the codecs return.
* **No comparison at equal mean error.** Every codec is held to the same maximum error.
  SPERR's mean error at a given maximum is lower than Névé's or SZ3's.

## SPERR: two builds, and a speed that depends on the machine

This run uses `numcodecs-wasm-sperr` 0.2.0, the build ClimateBenchPress ships: the
slowest codec here, and the one that gives small files. The HDF5 filter in `hdf5plugin`
is an older SPERR that runs natively and faster, but on the benchmark's fields its files
were 1.9 to 3.3 times larger at the same bound (`paper-access/sperr_builds.csv`). It is
not used here.

On the machine of this run SPERR encoded a variable-day in 26 s and decoded it in 13 s
(median; Névé 6.9 s and 1.6 s). On an Apple arm64 laptop, which was doing other work at
the time, the same day took 258 to 287 s to encode and 116 to 151 s to decode, for the
same bytes. We had planned SPERR for a third of the days on the laptop's figure; on this
machine it ran on all of them in about 2.5 hours.

## Running it again

    python exp/era5land_rivals.py run OUT --sample results/era5land_sample/sample.csv \
        --codecs neve,sz3,sz3-lr,sz3-interp,sz3-xyt,sz3-2d,zfp,blosc-lz4,pcodec
    python exp/era5land_rivals.py run OUT --sample results/era5land_sample/sample.csv \
        --codecs sz3,sz3-lr,sz3-interp,sz3-xyt,sz3-2d,zfp --fills asis --tag asis
    python exp/era5land_rivals.py run OUT --sample results/era5land_sample/sample.csv \
        --codecs sperr --tag sperr
    python exp/era5land_rivals.py summary OUT
    python exp/zfp_missing_values.py            # ZFP on a piece with missing values

It needs a Climate Data Store API token for the ARCO store and about 8 GB of memory per
worker (5 GB for SPERR). On eight x86-64 cores the first pass took 3 h 40 min, the second
1 h 10 min and SPERR 2 h 30 min.
