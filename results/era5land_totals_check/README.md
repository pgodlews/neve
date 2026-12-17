# Why the ERA5-Land pilot's fine rain total was 0.7 % high

`results/era5land_pilot_eodc.csv` reports the land total of decoded precipitation against
its source: within 0.004 % (compact), 0.013 % (standard) and 0.68 % (fine). These files
are the working of an investigation into the last figure (16 December 2026). The scripts
were written for a scratch directory and are kept as a record: their paths to source
arrays point at a temporary drive and will not run as they are.

## Findings

1. **The pilot's source is quantised at the fine bound.** The EODC copy stores `tp` as
   `uint16 x 1e-5 m`. With a bound of 1e-5 m no wet value decodes to zero, so the
   restoring constant `c` is never used, and wet values equal to the bound decode high on
   average (`decompose_eodc_2022-01-01.txt`, `fine_detail_eodc.txt`, `more_runs.txt`).
2. **The published precipitation files are not affected at that level.** They are built
   from ECMWF's ARCO copy, which is not rounded this way. Their three profiles agree on
   the global land total within 0.005 % on two days (`compare_published_*.txt`, and
   independently `paper-access/land_totals.csv`).
3. **The mechanism is general and shows in runoff.** Wet values that decode non-zero are
   biased upward, and `c` can only add. Where a chunk's values sit just above the bound
   there is a surplus that nothing removes. On a CDS source day (2023-05-01) `ro` is
   +0.31 % (standard) and +0.27 % (compact) (`more_runs.txt`, `ro_dig_standard.txt`). In
   the published files the two `ro` profiles differ by 0.13 % and 0.22 % in the global
   total on two days (`paper-access/land_totals.csv`).
4. **A tested fix.** Re-encoding a chunk with half the bound when its decoded total is
   off brings `ro` standard to +0.002 % for 5 % more bytes (`retry_test.txt`). It needs
   no change to the format or to readers. It is not implemented in `src/`.

## Not established

* No ARCO `tp` source was at hand: finding 2 rests on the profiles agreeing with each
  other, not on a comparison with the source.
* For published `ro` the files alone do not say which profile is off in a given chunk.
* One day per case.
