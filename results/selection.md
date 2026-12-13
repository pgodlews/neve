# Reducing the cost of capped hier2 writes

The [original capped writer](adaptive.md) encodes one joint range
stream, then looks for a faster layout within 8% of its size. We
tested two ways to reduce the work on the write side.

* **Reuse** retains the compact residual trace of each rANS trial.
  If the trial is too large, the range coder uses the same trace.
  This preserves the search order and the selected compressed bytes.
* **Screening** estimates the cost of breaking continuity between
  planes. It can skip entire partitions before prediction. This saves
  additional work but may change the selected layout.

Both retain the original 1.5 bits per value threshold for trying rANS,
the exact final size check and pointwise error checks. These
experiments only affect the [Rust research harness](../rust/neve-decode/src/hier/entropy/write/adaptive/selection.rs).
There is no change to the public writer or file format.

## Results

**Use trace reuse whenever an rANS trial needs a range fallback.**
It avoided 32 of 455 prediction passes and preserved the compressed
bytes on all 180 cases. Across the full corpus, verified write time
fell by 3.69% on Apple, 2.42% on Intel and 3.65% on AMD. On the 23
cases that used a fallback, the reductions were 18.90%, 16.49%
and 17.07% respectively.

**For faster selection, the conservative screen is the better
candidate for further testing.** On 60 additional confirmation cases
it reduced verified write time by 10.95–11.43% and reproduced every
original stream. The table gives percentage reductions in total
verified write time relative to the same capped search without either
optimisation. The last two methods include trace reuse.

| Cases | Method | Apple M5 Max | Intel Core i9 | AMD Ryzen 7 | Changed streams |
|---|---|---:|---:|---:|---:|
| Development | Reuse only | 2.18% | 0.78% | 2.22% | 0/60 |
| Development | First screen | 18.41% | 16.17% | 16.29% | 0/60 |
| Transfer | Reuse only | 5.23% | 3.95% | 5.16% | 0/60 |
| Transfer | First screen | 10.53% | 9.22% | 9.70% | 4/60 |
| Confirmation | Reuse only | 6.62% | 6.17% | 6.63% | 0/60 |
| Confirmation | Conservative screen | 11.43% | 11.38% | 10.95% | 0/60 |

The first screen skipped feasible splits on the 2003 WRF rain and
water vapour fields at 1% and 0.1% of range. The smaller group counts
reduced read throughput across the transfer set by 5.82% on Apple,
4.40% on Intel and 4.23% on AMD. That result motivated the more
conservative threshold. With all variants on all three machines, every
array met the pointwise error bound and the 8% storage cap. The largest
measured increase relative to the joint range stack was 7.85%.

On the confirmation set the original capped search wrote 37.20,
26.86 and 30.12 MB/s on Apple, Intel and AMD respectively. The
conservative version reached 42.00, 30.31 and 33.82 MB/s. It still
requires the joint reference encoding. Its speedup is relative to
the previous capped writer, which already pays for that reference.

A [parallel follow-up](pool.md) uses the conservative screen on all
three sets and measures verified writes, reads and peak memory.

## Which work disappears?

Count one prediction pass for traversing all the values of an array
at one layout, even if that layout consists of multiple groups.
Replaying a trace takes entropy coding work but no prediction pass.

| 60 cases per set | Original passes | Reuse only | First screen | Conservative screen |
|---|---:|---:|---:|---:|
| Development | 161 | 151 | 123 | 133 |
| Transfer | 143 | 134 | 121 | 128 |
| Confirmation | 151 | 138 | 116 | 129 |

The development and transfer timings use the first screen. The
confirmation timings use the conservative screen. Counts for the
other threshold in each row come from replaying the decisions using
all eight measured candidate sizes. No unmeasured write times are
inferred. The conservative rule matched the original choices on all
180 recorded cases, including 120 in this offline comparison. Future
inputs can give different choices.

### Reuse within a layout

The [compact trace](entropy_scaling.md) holds each residual and its
model context in prediction order. rANS reads backwards. If the total
including headers, checksums and the length table exceeds the exact
cap, discard the trial payloads and replay the same events forwards
through the range coder with a fresh probability model per group.
The reconstruction digest is also reused. Only the preferred or fallback payload is packed into an envelope. A candidate still has to pass the exact length
test after assembly. Changing the partition changes the prediction
history, so the next layout starts a new traversal. Low-rate trials
go directly to range coding. The initial joint range stream remains
available as the fallback.

### Estimating the cost of a split

Let *B* be the joint range stream length, *N* the number of values,
*r* = 8*B* / *N* the bits per value and *A* the area of one plane.
Use a deterministic sample of 4,096 interior row positions with
replacement, excluding the first plane. At each point subtract the
mean of its left and right neighbours to obtain the spatial residual
*d*. Repeat at the same position on the previous plane to obtain *p*.
For absolute bound *e*, define

    class(v) = floor(log2(1 + abs(v) / e))
    gain = mean(class(d) - class(d - p))

Positive gain suggests that resetting prediction may be costly.
The estimate starts at 256 bytes per additional group. If *r* is below
1/16 or gain exceeds *r* / 20, add the following estimate of the cost
of restarting a plane.

    ceil(A * clamp(r / 2, 1/8, 7/8) / 8) bytes

Multiply by the number of additional groups actually generated, which
can differ from the requested target. The first screen skips a target
when the estimate exceeds the available extra bytes, floor(0.08 *B*).
The conservative screen requires an estimate above twice that allowance.
These are empirical parameters. Both versions still require the final
stream to satisfy `100 * size <= 108 * B`. The probe does not use dataset
identifiers, measured decode times or candidate lengths.

## Evaluation protocol

Each set has 20 finite float32 fields with absolute bounds of 1%, 0.1%
and 0.01% of each field's range. The [driver](../exp/selection_trial.py)
uses checksum-pinned public sources. All 60 input arrays have distinct
SHA-256 hashes. There is source overlap between sets. The results
test generalisation to additional fields and windows within these data
families.

* **Development** uses the [earlier 60 cases](adaptive_cases.csv).
  These informed the probe design and thresholds.
* **Transfer** uses the last time step of the [2003 and 2005 WRF files](../exp/independent.py)
  for V, W, P, QCLOUD, QRAIN and QVAPOR, three [spectral cubes](spectra.md),
  NCEP air indices 250–265 and four mixing variables at cooling time
  0.10, indices 64–87. We chose the more conservative threshold after
  seeing the four changed decisions on this set.
* **Confirmation** uses time indices 1 and 2 of the 2005 WRF fields above,
  2003 WRF PH and WW, two [F3](transfer.md) windows outside the central
  crop, and four TC18 engine and bonsai edge windows. The conservative
  threshold was fixed before measuring these cases.

We used the [previous CPU and compiler setup](entropy_scaling.md#reproduction-and-records).
Each case has one warm-up and three timed writes per policy in rotating
order. Timers include sampling, the initial joint stream, all attempted
encodes, checksums, a full serial verification decode and pointwise
checks. Source loading and preparing headers with effective bounds are
outside the timer. Every timed write must reproduce its warm-up bytes.
All eight fixed candidates are encoded separately outside the timer to
audit sizes and compare selected streams. We compare the decoded
SHA-256 with the reference for the chosen layout and require identical
stream hashes across machines.

Write times sum per-case medians. Read comparisons use six alternating
in-memory decodes each for original and screened streams. For identical
streams we use the same baseline time on both sides to isolate the effect
of the changed choices. Timings on shared hosts can fluctuate. These are
CPU experiments with no file I/O in the timed regions.

## Records and reproduction

| Set | Input manifest | Apple M5 Max | Intel Core i9-11900K | AMD Ryzen 7 H 255 |
|---|---|---|---|---|
| Development | [CSV](adaptive_cases.csv) | [CSV](selection_dev_m5.csv) | [CSV](selection_dev_i9.csv) | [CSV](selection_dev_ryzen.csv) |
| Transfer | [CSV](selection_transfer_cases.csv) | [CSV](selection_transfer_m5.csv) | [CSV](selection_transfer_i9.csv) | [CSV](selection_transfer_ryzen.csv) |
| Confirmation | [CSV](selection_confirm_cases.csv) | [CSV](selection_confirm_m5.csv) | [CSV](selection_confirm_i9.csv) | [CSV](selection_confirm_ryzen.csv) |

Run `python exp/selection_summary.py` for the [offline audit](../exp/selection_summary.py)
with Python 3.11 or newer. The CSV column `gain` records the **sum**
of the 4,096 differences. Reuse has blank read times because its output
must equal the original bytes.

To regenerate the inputs, use the [adaptive study environment](adaptive.md#reproduction)
with SciPy for the WRF and spectral inputs. From the repository root run

```sh
python exp/selection_trial.py --work .venv/selection --prepare-from "$HOME/.cache/neve/grids"
```

Copy the resulting `dev`, `transfer` and `confirm` folders to the test
machines under the same work directory. Build the release test executable
as in the adaptive study. Set `binary` to its path and `chip` to `m5`,
`i9` or `ryzen`. Run once per machine.

```sh
python exp/selection_trial.py --work .venv/selection --measure "$binary" --chip "$chip"
```

Gather the three output folders beside the input folders. The collector
recomputes the spatial probe directly from the source floats.

```sh
python exp/selection_summary.py --collect .venv/selection --results .venv/selection/audit
```

The first two sets used the implementation in `99f87b7`. Revision
`68b7ce5` adds the conservative threshold and confirmation set and
can run all three.
