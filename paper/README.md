# Reproducing the hier2 study

Read the [working draft](hier2.md) for the method and results.
Start with the frozen comparison for the evidence on new sources.
The later grouped and relative experiments answer separate questions.

## Check the reported numbers offline

From the checkout root, use Python 3.11 or newer. All eight commands
use the standard library and the committed CSV files.

```sh
python paper/check.py
python exp/independent_summary.py
python exp/entropy_scaling.py
python exp/adaptive_summary.py
python exp/selection_summary.py
python exp/pool_trial.py
python exp/fast_trial.py
python exp/plain_trial.py
```

The [first script](check.py) checks 105 rounded results, including the
exploratory and frozen savings, source weighting, throughput ratios, residual coding,
relative precision and the dedicated spectral control. A mismatch
raises an error. The second prints per-source totals, failures and
timings. The third checks cross-platform hashes and reports memory
and throughput on Apple, Intel and AMD. The fourth checks adaptive
choices, byte caps and matched timings. The fifth checks trace reuse
and partition screening on three sets of fields. The sixth checks pooled
reads, parallel writes and peak memory. The seventh checks pipelining
and matched native controls. The eighth verifies the raw-input trials,
NVA1 compatibility records and paired read timings. Reproducing
the codec runs requires the original input data and software described below.

Run `python paper/figure.py` to regenerate the
[read throughput figure](grouped-reads.svg) from
[per-field records](../results/split.csv). It uses the ratio of sums
of median call times and the ratio of total stored bytes.

Run `python paper/adaptive_figure.py` to regenerate the
[adaptive policy comparison](adaptive.svg) from the
[three-CPU measurements](../results/adaptive.md).

## Experiments and scope

| Draft section | Question | Sources, methods and measurements |
|---|---|---|
| 2 | How are predictions and errors represented? | [Format](../FORMAT.md) and [array interface](../src/neve/array.py) |
| 3–4 | Which components help on ocean and simulation data? | [Original 72 cases](../results/grids.md) and [ablation and follow-up](../results/hier2_ablation.md) |
| 5 | What changes throughput? | [Parallel scaling](../results/grid_speed.md), [layout policy](../results/layout.md), [paired serial trials](../results/serial_decode.md), [residual coding](../results/entropy.md), [three-CPU replication](../results/entropy_scaling.md), [adaptive choices](../results/adaptive.md), [write cost](../results/selection.md), [persistent workers](../results/pool.md), [matched native controls](../results/fast.md) and [raw-input compatibility](../results/plain.md) |
| 6 | Does the method transfer to imaging? | [Integer volumes](../results/imaging.md), [26 neighbours](../results/cube.md), [neural prediction](../results/tiny.md), [spectral cubes](../results/spectra.md) and [CCSDS control](../results/ccsds.md) |
| 7 | How does frozen hier2 perform on new sources? | [Protocol](../results/independent_protocol.md), [build and run](../results/independent_reproduction.md) and [48 paired cases](../results/independent.md) |
| 7.1 | What happens on volumes with a wide dynamic range? | [Secondary protocol](../results/transfer_protocol.md), [absolute and log trials](../results/transfer.md) and [relative API](../results/relative.md) |
| 7.2 | What does concurrency within a field cost? | [Whole-array reads and matched SZ3 groups](../results/split.md) |
| 7.3 | Are the decoded bytes reproducible? | [Arm and Intel verification](../results/array_portability.md) |

The frozen algorithm is at `2e4b1ea`. The additional grouped layouts
and relative array mode first appear in `af68f9d` and `b418edd`.
Use the current research branch for the analysis scripts. Use the
revisions recorded in each protocol when rebuilding its codecs.

## Interpreting the comparisons

- The primary 7.59% saving compares total hier2 auto bytes with the sum
  of the smallest valid control sizes across 48 field–tolerance pairs.
  The 16 fields come from four sources. Three limits reuse each field.
- The 20.41% saving compares two codecs using identical four-way
  partitions against a single default SZ3 configuration. SZ3 read
  the grouped payloads 6.0–8.2 times faster.
- The 5.35% relative saving concerns two positive Nyx fields and
  common log preprocessing. We chose this test after inspecting the
  absolute-error results. It is exploratory.
