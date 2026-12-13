# Independent grid comparison

With the [algorithm and protocol frozen](independent_protocol.md), hier2
auto used **7.59% fewer bytes** than selecting the smallest passing
competitor separately on each of 48 cases. It won 36. At the middle error
tolerance, default SZ3 decoded **5.54 times faster** with one worker.
These findings support hier2 for storage-sensitive grids. Speed remains
a substantial cost.

## Matched absolute limits

Each of 16 fields contributes three limits based on its own range.
The comparator can change by field and tolerance. All four hier2 policies
passed every pointwise check. Positive savings indicate smaller storage.

| Family | Auto wins | Auto bytes | Best valid competitor bytes | Saving | Median case saving |
|---|---:|---:|---:|---:|---:|
| OI sea surface temperature | 4/6 | 1,612,102 | 1,678,864 | 3.98% | 11.84% |
| NCEP daily air temperature | 6/6 | 397,492 | 457,427 | 13.10% | 13.79% |
| WRF simulations | 12/12 | 1,801,541 | 2,089,477 | 13.78% | 15.32% |
| Athena++ 3D turbulence | 14/24 | 8,805,364 | 9,426,740 | 6.59% | 2.30% |
| Total | 36/48 | 12,616,499 | 13,652,508 | 7.59% | 10.21% |

The comparator was an SZ3 variant 27 times, HPEZ 20 times and CliZ once.
The worst loss was 10.77% on z velocity at output 18903 at the loosest
bound. Both OI SST losses were at the tightest bound. Keeping only the 20
cases where every primary method passed gives 14 wins and 8.02% savings.
The restricted subset excludes many tight bounds. These are paired
observations within four sources and only two snapshots of one turbulence
simulation. They do not establish a population win rate. NOAA OI SST is
an analysis, providing a different test from the previous ocean reanalysis.
We used all cells in the supplied field, including interpolated values.

In this study the joint stack was the smaller hier2 layout **48/48** times.
Auto selected it 47 times. Always encoding a stack cost 12,610,018 bytes,
0.05% below auto. Balanced selected it 11 times, cost 14,603,056 bytes
and used up to 3.55 times the smaller layout's bytes. Always using slices
cost 17,733,715. The [older simulation results](layout.md) favoured
slices on rapidly evolving fields. Keep auto as the default.

## Sensitivity to weighting

In a subsequent analysis, omitting each family in turn gave aggregate
savings of 8.09% without OI SST, 7.40% without NCEP, 6.47% without WRF
and 9.81% without Athena. The unweighted mean of the four family
savings was 9.36%. The registered 7.59% result gives more weight to
cases with larger competing streams. Savings within the three tolerance
levels were 10.34%, 6.31% and 7.84% from loosest to tightest.
These are descriptive recalculations of the same measurements.
They supply no confidence interval for new simulations.

The [four-group comparison](split.md) subsequently measured throughput
against one fixed SZ3 control with identical group boundaries.
It is separate from this frozen evaluation. To reproduce the weighting
checks from the committed results run `python exp/independent_summary.py`.

## Passing streams and failed controls

The [672 primary measurements](independent.csv) and [48 CliZ measurements](independent_cliz.csv)
include configuration and map bytes for CliZ, masks and all complete
streams. We compare the frozen Rust array interface to five SZ3 settings,
two HPEZ layouts, ZFP, SPERR, serial MGARD-X and CliZ v2. See the
[original accounting rules](grids.md). CliZ uses time for the first axis
of NOAA and NCEP and height for the other grids, with lat/lng horizontal
axis tags as in its example. Those tags denote grid axes on Athena++.
An initial CliZ integration failed because it expects a result directory
for diagnostic logging. Creating that directory allowed every run to
finish. Repeating the 48 trials gave identical CSV data.

* CliZ missed 27 absolute bounds and SPERR missed 12. The largest ratio
  to the requested bound was 1.00933 for each. In a separate [rounding
  test](independent_guard.csv), we deducted 0.5005 times the float32
  spacing at maximum absolute input plus tolerance from each encoder's
  internal limit. All 96 streams passed the original external bounds.
* MGARD-X 1.6.0 with Huffman and Zstandard passed 45 cases. The standalone
  decoder produced large errors at the finest bound on both NCEP chunks
  and 2003 WRF U. In a diagnostic run on NCEP, the command's internal
  check reported success while a fresh process decoding the file failed.
  The root cause is unresolved. [Huffman alone](mgard_huffman.csv) passed
  48/48. This observation is specific to this build and these options.
* Plane-wise HPEZ terminated with SIGTRAP on 2005 WRF U at the finest
  bound. We kept the failure and excluded that stream from selection.

Adding all 144 secondary trials to the candidate pool left every minimum
unchanged. The rounding test and alternate MGARD stage were added after
inspecting failures. The protocol specified the MGARD norm and mode but
left the lossless stage open. CliZ was located and run after the other
controls, with the frozen hier2 results unchanged.

## Physical quantities

On the two turbulence snapshots the speed magnitude RMSE at the middle
limit was 0.000769 and 0.000867 in simulation units for auto, 0.000703
and 0.000794 for default SZ3, and 0.000599 and 0.000669 for 3D HPEZ.
Each velocity component used its own absolute bound. The CSV records speed
error on the z row only when all three component reconstructions passed.
It also records bias and RMSE of first differences along the final axis.
The byte winner can have higher average error at equal worst-case limits.

## When is an earlier plane useful?

Across the [36 spacing trials](continuity.csv), joint coding beat slices
only on the two daily air sequences at step one. At two days, pooled
adjacent-plane correlations were still 0.972 and 0.967. The joint layout
already cost more in both. The table pools the two starts per field.
Positive percentages mean joint coding took more space than slices.

| Step | Air temperature | Mixing density | Mixing x velocity |
|---:|---:|---:|---:|
| 1 | −0.73% | +19.43% | +33.02% |
| 2 | +4.98% | +25.41% | +45.49% |
| 4 | +6.99% | +30.55% | +52.35% |
| 8 | +8.07% | +34.49% | +61.08% |
| 16 | +8.34% | +40.67% | +70.34% |
| 32 | +8.76% | +36.18% | +77.12% |

Within joint coding, removing continuity from both prediction and coding
increased daily air bytes by 1.63% at one day and 0.47% at two. The
effect stayed within 0.1% at longer spacings. On mixing density,
removing continuity saved 6.80% at step 16. The much larger layout
penalties also involve traversal and probability state. These are short
series with fixed counts and differing frames. The eight-plane air chunks
fit entirely within the selector's full-trial cutoff. The primary study
used sixteen planes and different tolerances. The two comparisons address
different questions.

## Matched CPU budgets

[Five repetitions per configuration](independent_speed.csv) on Apple M5
Max, with one warm-up. Each column uses the median time for all 16 fields,
86,136,868 float32 bytes, at the middle bound. Both budgets process the
same fields. Four spawned processes take every fourth field, with one
codec worker per process. This measures throughput across independent
chunks. A single joint stream still decodes serially.

| Method | Stored bytes | Write MB/s 1 / 4 | Read MB/s 1 / 4 | Middle planes ms 1 / 4 | Peak MiB 1 / 4¹ |
|---|---:|---:|---:|---:|---:|
| hier2 auto | 3,064,541 | 71 / 210 | 196 / 577 | 437.16 / 147.80 | 253 / 191 |
| hier2 balanced | 4,231,999 | 73 / 218 | 187 / 573 | 96.04 / 50.90 | 257 / 193 |
| hier2 slices | 4,597,866 | 76 / 228 | 186 / 560 | 8.32 / 3.20 | 256 / 190 |
| SZ3 default | 3,697,108 | 735 / 2,185 | 1,084 / 3,006 | 75.71 / 28.34 | 224 / 167 |
| SZ3 slices | 5,564,881 | 388 / 1,170 | 1,027 / 3,388 | 1.32 / 0.56 | 209 / 143 |
| ZFP | 16,452,536 | 515 / 1,882 | 639 / 2,399 | 131.52 / 36.21 | 217 / 137 |

¹ Maximum peak RSS of any one worker in a fresh process group, including
Python, libraries, resident inputs and encoded streams. At four workers,
the sum of individual peaks was 749 MiB for auto and 617 MiB for SZ3
default. Peaks can occur at different times and include shared pages.
The CSV includes initial peaks. These are whole-process measurements.

The timed interval runs from the first worker start to the last finish
after a barrier. Operation order rotates. Import, initial encoding, disk
I/O, process launch and external numerical checks are excluded. Native
verification remains enabled. Workers verify full and plane output
after the timer. Decoded hashes and byte counts matched across budgets.
A preliminary timing overlapped other work. We repeated the complete
timing series separately and report the latter. Background system load
was uncontrolled.

Auto indexed one field directly and balanced indexed 14. Both slice
methods indexed all 16. Other reads decoded whole fields. SZ3 slice
streams were already separated in memory. Névé verifies the entire
array checksum even for a single plane. These timings exclude physical
range requests and do not measure cold storage latency.

## Additional volumes and repeat checks

A [separate extension](transfer.md) covers 3D ocean salinity, seismic
amplitudes and cosmology, including failures of range-based tolerances
to preserve positive density. It leaves the 48 primary cases unchanged.
Repeating NCEP and F3 measurements revealed small size differences in
plane-wise HPEZ, up to 35 bytes. The recorded error metrics and winners
were unchanged.

## Reproduction

See [build and run instructions](independent_reproduction.md). Run
`python exp/independent_summary.py` to recalculate the tables from the
checked-in CSV files with the standard library alone.
