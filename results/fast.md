# Memory, reference encoding and matched native controls

On 180 finite float32 cases, the new hier2 writer produced the same
bytes as the [previous pooled writer](pool.md) on Apple, Intel and AMD.
It kept the exact per-array limit of 108% of the joint range stream.
The combined change increased verified write throughput by 9.58–18.81%.
The [raw-input follow-up](plain.md) checks a path for existing readers.

## What changed

The pooled baseline allocates prediction and mask storage per group.
The second version, labelled `slab`, reuses one float64 buffer and
one mask for the field, including verification. Each parallel task
borrows a disjoint slice of the prediction buffer. The mask is read
only. A 4 KiB buffer feeds float32 reconstruction bytes to the digest
without allocating a second copy of the complete output. The trial
reader also checks reconstruction digests. Poisoning the scratch with
NaNs before decoding checks that old values cannot supply predictions.

The `pipe` version adds a second thread during the initial joint range
encoding for arrays of at least 32,768 values. Prediction fills batches
of 8,192 residuals while the consumer updates the probabilities and
emits range-coded bytes in order. Three reusable batches bound the
queue. The two stages finish before any parallel group encoding starts.
The probability state spans batches and the cap still uses the exact
reference length. Grouped work uses up to eight workers. The pipeline
and slab use the same reader.

## Paired measurements

Rates are decimal MB/s. Each triple gives baseline, slab and pipeline,
in that order. The two read columns compare the baseline and slab.
All writes include selection, digests and assembly. Verified writes
also include a read and a pointwise check.

| CPU | Encode | Verified write | Baseline read | Slab read | Pipeline encode gain | Verified gain |
|---|---:|---:|---:|---:|---:|---:|
| Apple M5 Max | 99.57 / 99.98 / 110.90 | 85.73 / 86.02 / 93.94 | 645.38 | 646.34 | 11.38% | 9.58% |
| Intel Core i9-11900K | 64.76 / 66.40 / 78.97 | 54.80 / 56.25 / 65.11 | 384.45 | 399.59 | 21.95% | 18.81% |
| AMD Ryzen 7 H 255 | 72.51 / 74.18 / 84.75 | 61.09 / 62.75 / 70.13 | 418.71 | 445.11 | 16.88% | 14.80% |

To assess sensitivity to the field mix, we drew 20 fields with
replacement within each of the three sets, keeping the three bounds
of each field together. Across 4,000 paired draws the middle 95% of
verified throughput gains were 5.59–13.57% on Apple, 15.08–22.30%
on Intel and 12.08–17.60% on AMD. These intervals describe the
observed field mix. They exclude variation across runs and machines.

The pipeline beat baseline verified time in 128, 171 and 154 cases
respectively. Thread creation and queue handoff can cost more than the
overlap saves. The measurements support offering this path when two
cores are available. They give no estimate of energy or total CPU time.

For the 128³ TC18 engine crop at 0.01% of range, the lowest median peak
RSS came from the slab alone. We rotated the order of six fresh
processes per mode on each CPU. Each process measured one verified
write with eight rANS groups, including the input, prepared layouts,
pool startup and allocator overhead. The reductions in the last column
apply to this one crop.

| CPU | Baseline MiB | Slab MiB | Pipeline MiB | Pipeline reduction |
|---|---:|---:|---:|---:|
| Apple | 78.41 | 57.89 | 58.15 | 25.84% |
| Intel | 62.32 | 51.72 | 55.47 | 10.99% |
| AMD | 62.67 | 52.01 | 54.70 | 12.71% |

## Matched native controls

We used 60 fields at three absolute tolerances each from the
[selection experiment](selection.md), totalling 804,546,720 input
bytes. For each case we fixed the first-axis boundaries at the layout
selected by hier2. Each codec used at most eight workers, each handling
one complete group. A single group ran on the calling thread. SZ3 used
its default algorithm in absolute mode and zfp used fixed accuracy
with a full header. Both ran without internal OpenMP. Every output
passed a finite, pointwise comparison at the requested tolerance on
every CPU. Achieved errors can differ at the same bound.

| Codec | Total bytes | Cases smaller with hier2 | Aggregate saving with hier2 |
|---|---:|---:|---:|
| Guarded hier2 | 62,367,520 | — | — |
| SZ3 | 70,521,647 | 174 / 180 | 11.56% |
| zfp | 196,011,800 | 180 / 180 | 68.18% |

The same field resampling gave 95% intervals of 8.67–14.82% for
storage savings against SZ3 and 63.99–72.58% against zfp.
The byte savings against SZ3 were 6.90% on development fields, 19.07%
on transfer fields and 18.49% on confirmation fields. These fields
were reused for engineering. The [frozen comparison](independent.md)
remains the independent test of generalisation.

| CPU | hier2 encode / read | SZ3 encode / read | zfp encode / read |
|---|---:|---:|---:|
| Apple | 110.90 / 646.34 | 2,632.10 / 3,929.79 | 2,547.15 / 3,166.79 |
| Intel | 78.97 / 399.59 | 1,059.04 / 2,623.49 | 910.18 / 1,632.01 |
| AMD | 84.75 / 445.11 | 1,167.90 / 2,546.00 | 1,169.61 / 1,862.51 |

Both controls were much faster. This comparison answers what the same
group boundaries cost with each codec. The controls receive those
boundaries for free. They store separate buffers, including each native
header, with no external index, concatenation or extra checksums.
Hier2 uses cached header templates, runs its full search and emits a
single indexed stream with checksums and reconstruction digests.
Its reader verifies the digests. External pointwise comparisons are
outside the encode and read timers. Each codec could prefer different
partitions. These results cannot rank optimally tuned implementations
or whole application performance.

## Timing and records

The Rust runs used revision `cd71b75`. One warm-up per mode precedes
three rotated writes and six alternating reads per case. The controls
ran separately, alternating order with one warm-up, four writes and six
reads. Each group is compressed independently. The controls verify
every reconstruction and check that repeated encodes have stable
lengths. Timing includes output allocation. All rates divide total
raw bytes by the sum of per-case median times. Pool startup, fixture
preparation and file I/O are excluded. Linux runs used reduced
priority on shared hosts. The controls used Apple Clang 21 on macOS
and GCC 13.3 on Linux with the same Linux binary on both CPUs.

| Records | Apple | Intel | AMD |
|---|---|---|---|
| Rust | [CSV](fast_m5.csv) | [CSV](fast_i9.csv) | [CSV](fast_ryzen.csv) |
| Native controls | [CSV](matched_m5.csv) | [CSV](matched_i9.csv) | [CSV](matched_ryzen.csv) |

The [RSS records](fast_rss.csv) include six samples per mode and host.
Run `python exp/fast_trial.py` for the [offline audit](../exp/fast_trial.py).
It reports failed bounds and limits native comparisons to cases that
pass on every host. All 180 qualified.

## Reproduction

Use the [same inputs, chip labels and release binary build](pool.md#records-and-reproduction).
To build the [control driver](../exp/matched.cpp) use clean source trees
in a scratch directory under `.venv/fast`. The versions were
[SZ3 v3.4.0](https://github.com/szcompressor/SZ3/tree/592df793eb596d952242aa9fec9cbe5e68782aae),
[zfp 1.0.1](https://github.com/LLNL/zfp/tree/f40868a6a1c190c802e7d8b5987064f044bf7812)
and [Zstandard 1.5.7](https://github.com/facebook/zstd/tree/f8745da6ff1ad1e7bab384bd1f9d742439278e99).
Name the checkouts `SZ3`, `zfp` and `zstd`.

```sh
(
  cd .venv/fast || exit 1
  cmake -S zfp -B zb -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DZFP_WITH_OPENMP=OFF -DBUILD_UTILITIES=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build zb -j4 --target zfp
  cmake -S SZ3 -B sb -DBUILD_SZ3_BINARY=OFF -DSZ3_INSTALL=OFF
  make -C zstd/lib -j4 libzstd.a
  c++ -O3 -DNDEBUG -std=c++17 -pthread -I SZ3/include -I sb/include -I zstd/lib -I zfp/include ../../exp/matched.cpp zb/lib/libzfp.a zstd/lib/libzstd.a -lm -o rivals
)
python exp/fast_trial.py --inputs .venv/selection --work .venv/fast --chip "$chip" --measure "$binary" .venv/fast/rivals
```

Collect all three chip directories under one work directory and run
`python exp/fast_trial.py --work .venv/fast --collect --results .venv/fast/reports`.
