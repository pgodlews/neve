# Compact rANS buffers and parallel 3-D reads

For the **0.01% of range** limit, four independent groups with rANS
reached **5.32–5.61×** the read throughput of a single range-coded
stack at **4.35%** extra storage. Compared with four range-coded groups,
rANS alone provided **1.48–1.56×** at **2.37%** extra storage. At the
loosest limit the additional coder had little benefit.

This is a research prototype. The public array reader and default range
coder are unchanged. All timings are warm, in-memory Rust calls.
The machines were shared and the Linux jobs ran at reduced priority.
Small differences can reflect scheduling. Compare methods within each
machine before comparing absolute rates between CPUs.

A [subsequent study](adaptive.md) selects the coder and group count
together and measures the write cost of limiting storage growth.

## Event storage and peak resident memory

The [original rANS experiment](entropy.md) buffered a context index
and a signed 64-bit residual for each value. The [compact buffer](../rust/neve-decode/src/hier/entropy/events.rs)
stores a one-byte context and a one-byte residual for −127 through 127.
The reserved −128 code takes the next signed 64-bit value from an
overflow buffer. Forward and reverse iterators consume the overflow
values in the corresponding order. This changes only the encoder's
temporary storage.

Across 48 verified writes, buffer capacity fell from 16 to **2.021
bytes per value** on average, an **87.37% reduction**. The largest
allocation fell from 32 to 4.0625 MiB. These figures count vector
capacity including unused overflow slots. They exclude allocator
metadata and temporary allocations during growth. A field in which
every event escapes can need ten bytes per event.

| CPU | Range peak MiB | Original rANS peak MiB | Compact rANS peak MiB | Original write MB/s | Compact write MB/s |
|---|---:|---:|---:|---:|---:|
| Apple M5 Max | 38.05 | 71.66 | 42.27 | 76.9 | 82.3 |
| Intel Core i9-11900K | 38.03 | 67.50 | 41.14 | 54.0 | 56.4 |
| AMD Ryzen 7 H 255 | 38.46 | 67.86 | 41.56 | 61.6 | 66.0 |

Peak resident set size is the median of six fresh processes per mode
on one 128³ Athena x-velocity field (snapshot 18903, 0.01% of range).
The [probe](../exp/entropy_rss.py) rotates order and includes the input,
model, output, verification decode and runtime. The operating system
counter fell by **39–41%** between the two rANS implementations on this
field. Other workloads may have a different memory profile.

Write rates use all 16 independent fields at three tolerances and the
[verified write procedure](entropy.md#verified-writes-from-the-source-fields).
Each group of three runs rotates the order of the range, compact rANS
and original rANS implementations. Both rANS buffers reproduced the
same compressed bytes on every field. Each method also reproduced the
corresponding original range or rANS stream hash.

## Single-worker replication

The [122-case experiment](entropy.md) gave identical stream and
reconstruction hashes on all three CPUs, including the Zstandard
control. Zstandard was fastest on both Linux hosts and used 19.88%
more bytes than the range coder. rANS used 1.50% more.

| CPU | Range MB/s | rANS MB/s | Zstd MB/s | rANS speed ratio | Faster rANS medians |
|---|---:|---:|---:|---:|---:|
| M5 Max | 166.5 | 231.6 | 227.9 | 1.39× | 118/122 |
| Core i9 | 98.5 | 139.1 | 147.0 | 1.41× | 112/122 |
| Ryzen 7 | 115.1 | 165.1 | 177.5 | 1.44× | 109/122 |

## Parallel reads of individual arrays

Use the 16 [independent fields](independent.md) with absolute error
limits of 1%, 0.1% and 0.01% of each field's range. A joint stack
serves as the fixed reference. The grouped layouts use consecutive
first-axis groups of depth ceil(T/K), where K is four or eight.
All four-group trials have four groups. For 34 planes the eight-group
request produces seven groups. The parallel reader uses one worker
per group including the caller. The one-worker four-group runs decode
the same groups serially.

| Layout and coder | Worker limit | Extra bytes | Apple MB/s | Intel MB/s | AMD MB/s |
|---|---:|---:|---:|---:|---:|
| Joint range | 1 | — | 175.6 | 109.6 | 130.6 |
| Joint rANS | 1 | 2.25% | 219.5 | 137.5 | 168.6 |
| Four groups, range | 1 | 2.79% | 171.1 | 110.6 | 132.5 |
| Four groups, rANS | 1 | 5.64% | 211.4 | 138.3 | 169.6 |
| Four groups, range | 4 | 2.79% | 633.6 | 390.5 | 443.5 |
| Four groups, rANS | 4 | 5.64% | 786.1 | 471.1 | 564.2 |
| Up to eight groups, range | 8 | 6.14% | 1,105.6 | 436.8 | 667.7 |
| Up to eight groups, rANS | 8 | 9.90% | 1,450.0 | 541.1 | 826.6 |

All 48 cases contribute to these totals. Four-group rANS delivered
4.30–4.48× the reference throughput. Eight-group rANS delivered
4.94–8.26×. On the 128³ Athena volumes alone the four-group ratios
were 4.35×, 4.22× and 4.33× respectively at 5.09% extra storage.
The time series and other volumes are excluded from that subset.

### Effect of tolerance at four workers

| Limit | Extra bytes vs joint range | Apple speed ratio | Intel speed ratio | AMD speed ratio |
|---|---:|---:|---:|---:|
| 1% | 15.80% | 3.68× | 3.41× | 3.38× |
| 0.1% | 7.63% | 4.07× | 4.05× | 4.02× |
| 0.01% | 4.35% | 5.61× | 5.32× | 5.41× |

At 1% on Intel, four-group range coding reached 506.9 MB/s while
four-group rANS reached 490.1 MB/s. Most of the gain at that limit
came from grouping. At 0.01%, four-group rANS reached 758.2, 442.2
and 518.2 MB/s on Apple, Intel and AMD, respectively. For workloads
that prioritise throughput at this limit, eight-group rANS reached
1,364.5, 507.2 and 745.5 MB/s at 7.35% additional storage.

The [reader harness](../rust/neve-decode/src/hier/entropy/parallel.rs)
measures eight configurations per field. Each position in the order
occurs once per configuration over eight timed repetitions. It includes
thread creation, table construction, CRCs, reconstruction, digest
checks and joining the planes in order. Before timing, each configuration
must match the ordinary decode of its own layout byte-for-byte.
Reconstructions may differ across layouts. We checked all 144 reference
arrays against the original float32 inputs and their pointwise bounds.
Four-group hashes also match the [previous control](group_control.csv).
The throughput denominator is the sum of per-case median seconds.
These are directly measured combinations. Speedups use different
worker counts and do not imply equivalent gains in CPU efficiency.

## Reproduction and records

The [driver](../exp/entropy_scaling.py) checks the recorded hashes,
event allocations, worker counts and per-case records. To reproduce
the summaries offline, run `python exp/entropy_scaling.py` with Python
3.11 or newer. To regenerate the inputs use the [earlier dependencies
and data](entropy.md#reproduction). Run the following from the repository
root on the preparation machine.

```sh
python exp/entropy_scaling.py --work .venv/scaling --prepare-from "$HOME/.cache/neve/grids"
```

Use the same prepared `inputs` directory on each test machine. Build
the release test binary and pass its path to the driver. Change the
output label to `i9` or `ryzen` for the other hosts. The measurement
step requires the test executable, Python and the system time utility.
Keep the fixtures private to the test machines.

```sh
binary=$(cargo test --locked --release --lib --manifest-path rust/neve-decode/Cargo.toml --no-run --message-format=json | python -c '
import json, sys
print(next(r["executable"] for r in map(json.loads, sys.stdin)
           if r.get("executable") and r["target"]["name"] == "neve_decode"))
')
python exp/entropy_scaling.py --work .venv/scaling --measure "$binary" --collect m5 --results .venv/scaling/reports
```

The runs used Rust 1.96.0. The Apple build was native arm64. We
cross-compiled for x86_64-unknown-linux-gnu with Zig 0.14.1 as the C
compiler and linker and executed the same Linux binary on both hosts
for each experiment. The serial replication used the earlier harness
at `71dfa72`. The subsequent runs used the compact buffer and grouped
reader developed here. These experimental readers accept trusted
fixtures only. The public API does not expose these rANS streams.

| CPU | Serial | Verified writes | Process memory | Grouped reads |
|---|---|---|---|---|
| Apple | [CSV](entropy.csv) | [CSV](entropy_m5_buffers.csv) | [CSV](entropy_m5_rss.csv) | [CSV](entropy_m5_parallel.csv) |
| Intel | [CSV](entropy_i9_serial.csv) | [CSV](entropy_i9_buffers.csv) | [CSV](entropy_i9_rss.csv) | [CSV](entropy_i9_parallel.csv) |
| AMD | [CSV](entropy_ryzen_serial.csv) | [CSV](entropy_ryzen_buffers.csv) | [CSV](entropy_ryzen_rss.csv) | [CSV](entropy_ryzen_parallel.csv) |
