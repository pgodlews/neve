# Parallel decoding within one volume

For large 3-D volumes that are read in full, try `layout="split4"`
and `backend="rust", threads=4` on decode. On the 16 fields in the
[independent evaluation](independent.md) this increased throughput
from 203 to 731 MB/s for 3.58% more bytes. The largest individual size
increase was 17.24% on WRF. The default remains `auto`.

Each group is a complete stack, so prediction can use neighbouring
planes inside a group. At each boundary the model starts again.
Unlike a fixed group depth, a fixed upper limit K on group count
lets depth grow with the volume. Depth is ceil(T/K), with a possibly
shorter final group. For example, `split4` on 128 planes uses four
32-plane stacks. Reading one plane verifies the whole buffer and
decodes just its group. Readers predating these optional codes
reject them. The inner decoder is unchanged.

## Results on Apple M5 Max

All comparisons below use the same maximum absolute error, 0.1% of
each field's finite range. The first set was used to screen partition
sizes. The second set contains additional [ROMS and F3 volumes](transfer.md).
The timed baseline allows eight workers. Auto selected a single stack
on 19 of 20 fields and slices on one WRF field. Actual concurrency
is limited to the number of blobs. Times include Python overhead,
checksums, Rust decoding and output assembly. Plane speedup compares
one middle-plane call per field with the corresponding auto call.

| Set | Layout | Worker limit | Bytes | Change | MB/s | Full speedup | Plane speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 fields | auto | 8 | 3,064,541 | — | 202.8 | 1.00× | 1.00× |
| | split2 | 2 | 3,098,953 | +1.12% | 385.8 | 1.90× | 1.96× |
| | split4 | 4 | 3,174,126 | +3.58% | 731.0 | 3.60× | 3.78× |
| | split8 | 8 | 3,316,891 | +8.23% | 1,258.4 | 6.20× | 7.39× |
| | slices | 8 | 4,597,866 | +50.03% | 1,279.8 | 6.31× | 53.65× |
| 4 volumes | auto | 8 | 1,506,280 | — | 174.8 | 1.00× | 1.00× |
| | split2 | 2 | 1,538,781 | +2.16% | 336.5 | 1.92× | 1.97× |
| | split4 | 4 | 1,612,504 | +7.05% | 625.2 | 3.58× | 3.69× |
| | split8 | 8 | 1,751,629 | +16.29% | 1,049.0 | 6.00× | 7.16× |
| | slices | 8 | 2,226,851 | +47.84% | 998.6 | 5.71× | 19.20× |

With one worker on the 16 fields, auto reached 200.1 MB/s and split4
194.3 MB/s. The gain comes from concurrent work. These warm in-memory
results measure latency and throughput within a single array. They
do not establish a speed advantage over other codecs at equal CPU
budgets. Network reads, cold storage and smaller arrays may behave
differently.

## Reproduction

Use the independent and transfer datasets, Python dependencies and
release Rust extension described in the linked studies.

```sh
python exp/split_bench.py "$HOME/.cache/neve/grids" split.csv
```

[Per-case results](split.csv) contain SHA-256 hashes, byte counts,
maximum errors and medians over ten repetitions after a warm-up.
The first configuration rotates. Each run checks whole and indexed
output against the serial decode of that layout outside the timer.
Across layouts reconstructions can differ within the limit. Divide
total raw bytes by the sum of per-case median seconds for decimal
throughput, and divide sums of median times for speedups.

## Identical partitions with default SZ3

For a direct control we gave both codecs the same four consecutive
groups, the same limit from the original whole field and the same
four-process budget. This follow-up reuses the 16 independent fields
at all three tolerances. Each method passed every maximum-error check.
hier2 produced a smaller stream in all 48 pairs and saved **20.41%**
overall. SZ3 decoded the group payloads **6.0–8.2 times faster**.

| Limit as % of range | hier2 bytes | SZ3 bytes | Saving | hier2 MB/s | SZ3 MB/s |
|---|---:|---:|---:|---:|---:|
| 1% | 611,276 | 738,614 | 17.24% | 844.3 | 6,915.5 |
| 0.1% | 3,174,126 | 4,002,972 | 20.71% | 751.8 | 4,515.0 |
| 0.01% | 9,176,493 | 11,544,018 | 20.51% | 526.0 | 3,232.2 |
| Total | 12,961,895 | 16,285,604 | 20.41% | | |

**Scope.** The control is the default 3-D SZ3 predictor on each group.
The [frozen comparison](independent.md) instead selected the smallest
passing competitor per case with the original chunking rules. Across
its 48 cases these controls used 13,652,508 bytes. Using that baseline,
grouped hier2 saved 5.06%.
The two studies answer different questions. Four-way partitioning
adds 2.74% to the size of hier2 auto in aggregate. It adds 11.26% at
the loosest limit and 1.93% at the tightest.

**Accounting.** The [cases](group_control.csv) count the full hier2 NVA1
envelope and four complete SZ3 payloads per field. Shape and indexing
are provided externally to SZ3. There are no missing samples. All
three tolerances reuse the same values. No result here describes a
population of independent trajectories.

**Timing.** Each persistent process reads its assigned group from each
of the 16 arrays using a single-threaded decoder. The first process
handles the first group of every field, and so on. Each holds its bytes
in memory. A barrier starts each timed batch. Elapsed time runs from
the earliest worker start to the last finish. We alternate codec order,
warm each once and use the median of [ten trials](group_times.csv).
The Rust decoder checks each E5C1 blob. We exclude outer array parsing,
disk I/O, process setup, interprocess return and output concatenation
for both codecs. Final worker reconstructions must hash to the same
bytes as the corresponding untimed full reconstructions. This measures
batch throughput of the group decoders. Use the first table for
end-to-end Python array calls on individual volumes.

Use the same environment as above with pysz 1.1.0 and set other thread
pools to one worker. The [runner](../exp/group_control.py) writes two
CSV files to an existing directory. The [summary](../exp/independent_summary.py)
recomputes the comparison from the committed CSV files with Python
alone.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python exp/group_control.py "$HOME/.cache/neve/grids" .
python exp/independent_summary.py
```
