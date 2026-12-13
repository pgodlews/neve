# Choosing the residual coder and partition count together

For a per-array storage allowance of **8%**, an adaptive search gave
**3.47–3.98×** the read throughput of a single range-coded stack.
Total storage grew **1.97%** and the largest increase was **7.85%**.
The price was 58–71% more verified write time. The faster sampled
selector sometimes spent far more than 8%.

![Storage growth for every case and read speedups on three CPUs](../paper/adaptive.svg)

These are [research encoders](../rust/neve-decode/src/hier/entropy/write/adaptive.rs)
for trusted fixtures. The public format, writer, default layout and reader are unchanged.

The [follow-up write study](selection.md) tests how much work can be
saved by sharing predictions and screening partitions.

## Results across 60 cases

All size and speed ratios below use the same single-worker range-coded
stack as their denominator. The three rightmost columns are read speedups.
“Over 8%” counts complete arrays, including all headers and checksums.

| Policy | Total growth | Worst growth | Over 8% | Apple M5 Max | Core i9-11900K | Ryzen 7 H 255 |
|---|---:|---:|---:|---:|---:|---:|
| Joint range | 0 | 0 | 0 | 1.00× | 1.00× | 1.00× |
| Joint rANS | 1.18% | 22.72% | 2 | 1.49× | 1.49× | 1.52× |
| Four-group range | 1.60% | 33.39% | 15 | 3.58× | 3.48× | 3.57× |
| Four-group rANS | 2.69% | 59.70% | 17 | 5.40× | 4.95× | 5.31× |
| Up to eight groups, range | 2.94% | 63.19% | 20 | 6.17× | 4.20× | 5.56× |
| Up to eight groups, rANS | 3.98% | 82.78% | 25 | 9.64× | 6.06× | 7.92× |
| Sampled | 3.62% | 33.39% | 21 | 6.87× | 5.51× | 6.45× |
| Capped | 1.97% | 7.85% | 0 | 3.98× | 3.47× | 3.75× |

The worst fixed eight-group rANS increase came from a particularly
small stream. On Nyx baryon density at 1% of range, 2,236 bytes became
4,087. The capped writer kept the original stack. Such cases have little
weight in a total byte count. At 0.01% of range the same field went
from 19,816 to 26,433 bytes under sampling. These are absolute
tolerances. See the [Nyx analysis](transfer.md) for the risks of
using a range fraction on strongly skewed fields.

### What each decision contributes

The following comparisons replay alternative choices using the eight
measured read configurations per case. Each respects the same per-array
8% cap. The last row takes the fastest measured eligible median on
each CPU separately. It is an optimistic reference that needs timings
for the actual data.

| Choice under the cap | Total growth | Apple MB/s | Intel MB/s | AMD MB/s |
|---|---:|---:|---:|---:|
| Try eight-group rANS, otherwise joint range | 1.11% | 377.4 | 213.4 | 255.5 |
| Search partitions with range coding only | 1.55% | 490.5 | 257.8 | 330.0 |
| Search partitions and coders | 1.97% | 583.3 | 311.7 | 385.5 |
| Fastest eligible in hindsight | 2.13–2.14% | 604.5 | 326.1 | 398.4 |

Adding the coder choice to partition search increased read throughput by
18.9%, 20.9% and 16.8%, respectively. The combined policy reached
95.6–96.8% of the hindsight reference. It selected rANS on 27 arrays
and range coding on 33. It requested eight groups 38 times, four groups
seven times, two groups eight times and one stack seven times.
On the sampled partitions, always using rANS gave 7.14×, 5.49× and
6.64×. Sampling therefore provided little evidence of a speed advantage
for its entropy decision over always using rANS at those same partitions.

### Write cost and reuse

| CPU | Joint range MB/s | Eight-group rANS MB/s | Sampled MB/s | Capped MB/s | Capped write time / joint | Reads to break even |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 66.34 | 79.83 | 81.42 | 38.77 | 1.71× | 2.10 |
| Intel | 41.01 | 54.59 | 55.28 | 25.72 | 1.59× | 1.83 |
| AMD | 47.39 | 64.21 | 64.81 | 30.01 | 1.58× | 1.71 |

The break-even count divides the additional verified write time by
the time saved per full read relative to joint range. It assumes one
write and equal reuse across this entire corpus. File I/O, network
transfer and resource contention could change that point. Fixed
eight-group rANS had the highest aggregate read throughput on all
three hosts. The case for capped selection is strongest when individual
size increases matter and reads are frequent.

### Sensitivity to the storage allowance

Only the 8% search was timed as a writer. Other rows replay its decision
rule from measured lengths and decode times. Each cap is enforced on
each array separately.

| Allowed increase | Actual total growth | Apple speedup | Intel speedup | AMD speedup |
|---|---:|---:|---:|---:|
| 0% | −0.23% | 1.27× | 1.26× | 1.26× |
| 4% | 1.35% | 3.58× | 3.22× | 3.42× |
| 8% | 1.97% | 3.98× | 3.47× | 3.75× |
| 12% | 2.63% | 4.87× | 4.05× | 4.58× |
| 16% | 2.86% | 6.02× | 4.73× | 5.72× |

## How the selectors work

Both policies use contiguous first-axis partitions with depth
ceil(planes / target). Targets are 8, 4, 2 and 1. Skip a split if
it exceeds the worker budget, gives no additional groups over the
next smaller target or averages fewer than 65,536 values per group.
The single stack is always available. Workers include the caller.
For instance, ten planes with target eight use five groups.

* **Sampled** makes one full encoding. A deterministic probe draws
  4,096 interior positions along rows with replacement. Count how
  often the centre differs from the mean of its two neighbours by
  more than the absolute bound. At 25% or more, choose rANS and up
  to eight workers. Otherwise use range coding and up to four.
  Take the largest eligible target. There is no byte guarantee.
* **Capped** starts by encoding the full joint range reference. At
  1.5 bits per value or above, try rANS before range for each target.
  Below this rate, try range only. Search from the largest eligible
  target downwards. Stop at the first complete stream satisfying
  `100 * bytes <= 108 * joint_bytes`. Reuse the baseline on fallback.
  This took 161 full encodings for 60 arrays, including the initial
  references. The policy never sees any measured timings.

The [previous 48 cases](entropy_scaling.md) informed the rules.
These 20 evaluation fields are separate from those 16 fields.
Several appeared in earlier codec studies. This component study
evaluates the new policies on existing datasets.

## Inputs and timing

The [manifest](adaptive_cases.csv) lists dimensions, sample counts,
bounds, input hashes, four reference stream hashes and four output hashes.
We used [mixing and convection](grids.md) (four fields each, mixing
time indices 0–23 at cooling time 0.56), four [imaging](imaging.md)
fields, two Nyx and two F3 [fields](transfer.md), and the TC18 engine,
bonsai, fuel and neghip [volumes](../exp/cube_bench.py). All are
finite float32 inputs. Each was tested at 1%, 0.1% and 0.01% of range.
The benchmark disables the constant shortcut so every partition uses hier2.

Preparation builds ordinary Rust range streams for all four partitions.
Their headers supply the shapes and effective precision, including
float32 rounding margins. Timed writers use only the source, bound and
prepared headers. They regenerate predictions, residuals, digests, lengths,
payloads and CRCs, then decode the chosen result serially and check
every point. Preparing the input, computing header parameters and
initialising the benchmark are outside the timer. Each profile runs
once to warm up and four times in rotating order. Every timed output
must match its corresponding fixed stream byte for byte.

All 240 reference reconstructions passed the pointwise checks. For each
of the 480 coder/layout combinations, parallel output matched the
reference digest for that layout on every CPU. Layouts may differ from
one another. Eight rotated reads per combination include thread launch,
verification and assembly. Adaptive read times use these same measured
streams, with no selection work at decode time. Rates divide total raw
bytes by the sum of per-case medians. All CPU tests used warm in-memory
data on shared machines, with reduced priority on Linux and the same
[build setup](entropy_scaling.md#reproduction-and-records) as before.

## Reproduction

With Python 3.11 or newer, run `python exp/adaptive_summary.py` for
the offline [audit and summary](../exp/adaptive_summary.py).
Run `python paper/adaptive_figure.py` to rebuild the chart. The audit
checks record coverage, reference digests, matching streams across
architectures, decisions, attempt counts and timing validity.

For fresh measurements use the [earlier environment](entropy.md#reproduction)
and [driver](../exp/entropy_adaptive.py). Prepare inputs once. Copy the
prepared `inputs` directory unchanged to the benchmark machines.

```sh
python exp/entropy_adaptive.py --work .venv/adaptive --prepare-from "$HOME/.cache/neve/grids"
```

On each host set `chip` to `m5`, `i9` or `ryzen`. Use a native test
binary there or provide a matching cross-compiled binary.

```sh
binary=$(cargo test --locked --release --lib --manifest-path rust/neve-decode/Cargo.toml --no-run --message-format=json | python -c '
import json, sys
print(next(r["executable"] for r in map(json.loads, sys.stdin)
           if r.get("executable") and r["target"]["name"] == "neve_decode"))
')
python exp/entropy_adaptive.py --work .venv/adaptive --measure "$binary" --chip "$chip"
```

Gather the three output directories next to `inputs`. Run
`python exp/adaptive_summary.py --collect .venv/adaptive --results .venv/adaptive/reports`.
This also recomputes the sampled decisions from the original floats.

| CPU | Reads | Verified writes |
|---|---|---|
| Apple | [CSV](adaptive_m5_reads.csv) | [CSV](adaptive_m5_writes.csv) |
| Intel | [CSV](adaptive_i9_reads.csv) | [CSV](adaptive_i9_writes.csv) |
| AMD | [CSV](adaptive_ryzen_reads.csv) | [CSV](adaptive_ryzen_writes.csv) |
