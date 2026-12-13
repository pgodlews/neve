# Choosing a layout for parallel reads

The optional `layout="balanced"` more than doubled whole-array decode
throughput on the original 24 grids on both CPUs, with slightly fewer
bytes. The gain came from changing three decisions. On a second set of
20 windows it improved throughput by 88% on the M5 and 70% on the i9.
The default `auto` policy is unchanged.

## Whole-array calls

Rates are decimal MB/s with a budget of eight CPU workers. The last two
columns give the sum of median times to read one middle plane per field.
Each read verifies the checksum of the entire in-memory buffer.

| Original 24 fields | Bytes | M5 write | M5 read | i9 write | i9 read | M5 plane ms | i9 plane ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Auto | 5,316,723 | 126 | 380 | 80 | 230 | 217 | 340 |
| Balanced | 5,297,282 | 255 | 900 | 156 | 502 | 52 | 83 |
| Stack | 5,910,014 | 71 | 167 | 47 | 108 | 577 | 885 |
| 2 planes | 6,145,309 | 411 | 998 | 242 | 527 | 47 | 76 |
| 4 planes | 6,077,869 | 373 | 880 | 200 | 394 | 98 | 153 |
| 8 planes | 5,974,799 | 200 | 476 | 134 | 288 | 196 | 296 |
| Slices | 5,423,602 | 492 | 1,170 | 272 | 626 | 23 | 38 |

| New 20 fields | Bytes | M5 write | M5 read | i9 write | i9 read | M5 plane ms | i9 plane ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Auto | 1,608,521 | 133 | 476 | 92 | 306 | 113 | 165 |
| Balanced | 1,553,060 | 230 | 895 | 152 | 519 | 43 | 68 |
| Slices | 1,702,371 | 539 | 1,399 | 303 | 736 | 15 | 25 |

The original changes were mixing density at cooling time 1.00, convection
buoyancy and convection velocity X. The two convection streams dominate
the time saved. Balanced retained stacks on all ocean data. Forcing slices
increased bytes on the six original regridded ocean fields by 37.5%.
Groups of four raised that total by 6.4%, reducing single-plane read
time from 32.6 to 16.6 ms on the M5 and 51.1 to 27.0 ms on the i9.
On the original mixing fields those groups cost 49.3% more than auto.
Grouping is an explicit option for partial access. Neither selector chooses
groups. They require an [updated NVA1 reader](../FORMAT.md#17-experimental-array-envelope-nva1).

## Selecting between stacks and slices

For more than 131,072 values, auto tests a central 8 × 96 × 96 block.
Balanced uses 2 × 192 × 192. Each dimension is capped at its input extent.
Both sample at most 73,728 values. More area per plane reduces the relative
cost of slice headers and probability initialisation. Two planes can miss
changes over longer distances. An all-missing sample defaults to a stack.
For smaller inputs both policies reuse full trial encodings. Auto prefers
a stack on ties. Balanced chooses slices when their complete trial size,
including index and header, is at most 101% of the stack trial size.

We explored several sample shapes and margins on the original grids.
The earlier follow-up results also informed the decision to revisit
selection. We froze the policy before testing the new windows. The
[all-tolerance results](layout_cases.csv) count matches to the smaller
complete stack or slice encoding. Excess is measured against the sum
of those minima.

| Set | Auto matches | Balanced matches | Auto excess | Balanced excess | Worst balanced excess |
|---|---:|---:|---:|---:|---:|
| Original | 63/72 | 70/72 | 0.457% | 0.126% | 0.64% |
| Follow-up | 54/60 | 60/60 | 1.703% | 0% | 0% |
| New windows | 52/60 | 58/60 | 2.569% | 0.007% | 0.99% |
| Imaging | 10/12 | 11/12 | 0.075% | 0.054% | 6.29% |

The two new misses cost 442 bytes combined. Auto's worst new miss cost
120.6% extra on one mixing velocity field. The imaging miss at tolerance
16 on the brain illustrates that the 1% sample preference does **not**
bound final size. Across the 192 ocean and simulation cases balanced always
chose stacks for ocean and slices for simulation, so these results cannot
distinguish the policy from a simple rule based on source. No intermediate
group beat both extremes on those 192 cases. Each of the 204 cases passed
its error and missing-value checks under all seven policies.

A subsequent [spectral test](spectra.md) found larger misses on two
long band sequences. The two-plane preference should be evaluated on
representative inputs before enabling it for other data families.

## Reproduction

Use the [timing environment](grid_speed.md#measurement-and-reproduction)
and [grid sources](grids.md), plus [imaging inputs](imaging.md) and the
[follow-up windows](hier2_ablation.md). The new samples use the same
files. Regridded windows use (level, row, column) starts (2, 150, 780)
and (4, 320, 90), with 8 × 128 × 256 values each. Native ocean uses
64 frames starting at 8430 and mixing uses 24 starting at 8. These
windows are separate by depth or time and reuse the source families.
The timing subsets use the middle tolerance. Input preparation writes
only to local working directories.

```sh
cache="$HOME/.cache/neve/grids"
python exp/layout_cases.py "$cache" layout_cases.csv
python exp/grid_speed.py inputs --prepare-from "$cache"
python exp/layout_cases.py "$cache" new --prepare-new
python exp/layout_speed.py inputs layout.csv
python exp/layout_speed.py new layout_new.csv
```

The [timing script](../exp/layout_speed.py) checks each forced layout
against the corresponding selector output. Each job uses one warm-up and
seven timed repetitions in rotating order. The complete Rust-backed calls
include trial encodings, verification and worker setup. Input loading,
extra output comparisons and SHA-256 hashing are outside the timer.
Divide total raw float32 bytes by the sum of per-field median times.
Stacks use one worker. These are in-memory measurements under uncontrolled
system load. The i9 ran at reduced scheduling priority with a cached
neve-rs 0.2.0 build. The M5 used a local release build. All 308 paired
stream and reconstruction hashes matched between the two systems.

The original [M5](layout_m5.csv) and [i9](layout_i9.csv) timings and
the new [M5](layout_new_m5.csv) and [i9](layout_new_i9.csv) timings
contain every median and hash. Compare policies within these runs.
