# Independent grid evaluation · frozen plan

The reference is commit `2e4b1eab2c87269c8b3f1488704eeed8b4f368dc`.
Freeze the array format, algorithms, selector settings, error margins and
Rust extension sources at this revision. Use the release build. Record any
deviation separately. No parameter tuning on these sources. This is a
prospective extension of the [original comparison](grids.md). The earlier
windows informed both the hypotheses and the choice of these new tests.

## Primary question and inputs

Does unmodified hier2 auto save total bytes over the smallest valid
competing stream per field and tolerance on previously untested sources?
Use float32 in native axis order, whole chunks, and absolute error limits
of 1%, 0.1% and 0.01% of the finite range of each chunk. Exclude constant
fields and report them separately. No normalisation. Three tolerances on
one field count as related observations.

* [NOAA OI SST V2](https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2/sst.mnmean.nc.html)
  monthly global temperature, 16 consecutive time steps starting at
  zero-based indices 120 and 360, all latitudes and longitudes. Use the
  provided grid and missing sentinel. Unpack hundredths of a degree.
* [NCEP/NCAR Reanalysis 1](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)
  daily 500 hPa air temperature in 2021, global, 16 days starting at
  indices 0 and 180.
* [NCAR WRF examples](https://www.ncl.ucar.edu/Applications/Data/),
  domains d01 for 2003-07-15 and 2005-08-28 at 00 UTC. First record,
  full vertical and horizontal extent of T and staggered U.
* [Athena++ driven turbulence](https://huggingface.co/datasets/pedrota2000/NS_simulation/tree/fc78213176fc8096ee4ac8527edecec7e1f999e4),
  snapshots 18903 and 19403. Use all 128 cubed cells of density and
  each velocity component, x fastest.

The four families are new to this study. Two windows or snapshots
within one source do not imply independent trajectories. Report pooled
and family totals, median paired savings, wins, failures and worst cases.
Do not interpret the win count as a generalisation probability.

## Controls and measurements

* Primary hier2 policy auto. Also measure balanced, stack and slices.
  Compare with the five SZ3 configurations, both HPEZ layouts, ZFP and
  SPERR in the previous grid study, plus serial MGARD-X 1.6.0 at absolute
  tolerance and infinity norm. Include CliZ if a runnable public release
  can be identified. Retain all failed attempts. Report the common set
  with every method passing separately. Count whole streams and mask
  payloads under the [previous accounting rules](grids.md).
* Require correct shape, identical missing pattern, finite reconstruction
  elsewhere and every absolute error measured in float64 at or below the
  requested limit with no slack. Record RMSE, bias and error of first
  differences. Check derived speed or kinetic energy on the vector data.
* Secondary performance test at the middle tolerance. Compare auto,
  balanced, slices, default SZ3, independent-plane SZ3 and ZFP in memory
  with a single CPU worker per chunk. Measure both one and four concurrent
  independent chunks with matched process budgets. Limit native thread
  pools, warm up, take at least five measurements and report medians.
  Include verification intrinsic to each codec, exclude our external
  checks. Record peak resident memory in fresh processes and middle-plane
  access, distinguishing whole-field fallback from indexed reads.
  Exclude subprocess and file-based codecs from throughput claims.

## Controlled plane separation

Use steps 1, 2, 4, 8, 16 and 32. Hold count, extent, dtype and absolute
tolerance fixed within each series. NCEP 500 hPa uses eight planes
starting at days 0 and 120 with 0.1 K tolerance. As a contrasting
simulation use the previous [mixing data](grids.md) with cooling time
0.56, density and x velocity, four planes starting at frames 0 and 4
and 0.1% of each full 101-frame field range. This part reuses sources
and overlaps the size study. Exclude it from primary counts.

Record adjacent-plane correlation, joint versus independent bytes,
both selectors and the change from removing continuity in both
prediction and coding at fixed joint layout. A coarser stride changes
the sampled frames as well as their spacing. Report reversals and avoid
inferring a universal threshold.
