# Replacing the hier2 residual coder

On Apple M5 Max, a prototype of range asymmetric numeral systems
(rANS) increased single-worker read throughput from 166.5 to 231.6 MB/s
across 122 cases. It cost **1.50% more bytes** and improved 118 case
medians. The improvement was largest for imaging and tightly bounded
fields. A Zstandard control reached 227.9 MB/s for 19.88% more bytes.
Every reconstruction matched the original float32 bytes, including
missing values.

Both alternatives are isolated in a [Rust test module](../rust/neve-decode/src/hier/entropy.rs).
The installed decoder, default coder, file format and selection rules
remain unchanged. The trial reader expects trusted benchmark data.

A [follow-up on three CPUs](entropy_scaling.md) reduced the event
buffer to 2.021 bytes per value on average and directly measured
rANS with parallel groups. The figures below describe the original
single-worker prototype.

## One worker, fixed predictions

| Set | Cases | Range MB/s | rANS MB/s | Speed ratio | Extra bytes | Zstd MB/s | Zstd extra bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development grids | 24 | 186.1 | 246.5 | 1.32× | 0.84% | 237.1 | 21.09% |
| Development imaging | 12 | 105.2 | 218.2 | 2.07× | 1.00% | 218.7 | 12.54% |
| Additional ocean and mixing windows | 20 | 224.5 | 255.5 | 1.14× | 1.60% | 242.8 | 43.52% |
| Independent, 1% of range | 16 | 228.2 | 230.3 | 1.01× | 2.77% | 226.9 | 85.24% |
| Independent, 0.1% | 16 | 201.5 | 227.2 | 1.13× | 2.69% | 220.8 | 46.18% |
| Independent, 0.01% | 16 | 139.5 | 217.6 | 1.56× | 2.06% | 215.7 | 15.95% |
| ROMS, Nyx and F3 | 18 | 197.1 | 236.9 | 1.20× | 2.49% | 235.9 | 28.13% |

The first 36 cases informed development. The [additional windows](serial_decode.md),
[16 independent fields](independent.md) and [six transfer volumes](transfer.md)
were evaluated after choosing the model. The last two sets reuse fields
at three absolute limits. The independent cases alone gained **23.8%**
in throughput at **2.25%** extra storage. The four slower medians all
occurred at the loosest limit. The largest size increase was 22.72%
on a very small Nyx density stream (2,236 to 2,744 bytes). Matching
the original output also preserves the known physical limitations of
absolute error on that field.

## Experiment

We recovered the ordered pairs of context and signed residual from
each original stream. Replaying those events through the production
encoder had to reproduce the payload exactly. We kept the predictor,
traversal, quantisation, masks, stack or slices, and float32 digest
fixed. The original and two trial streams each carry a four-byte
array identifier, the same index structure and their own checksums.
All table and frequency metadata is counted. Each blob is independent.

- Range uses the existing adaptive binary coder.
- rANS codes zero, signed magnitudes up to three, then signed base-two
  exponents. Lower magnitude bits use uniform coding. For each blob
  the encoder builds histograms for the existing roughness, level and
  pass contexts plus anchors. It visits contexts in decreasing sample
  count, merging each into the cheapest existing model when that saves
  estimated entropy plus histogram bytes. It transmits a context map
  and frequencies normalised to 1,024 slots. The decoder builds one
  lookup table per shared model and consumes 16-bit words as required
  to keep a 32-bit state normalised. A single table entry supplies the
  symbol, frequency and offset within its interval.
- Zstandard compresses zigzag-coded variable-length integers at level 3.
  It omits the context model and decompresses an intermediate byte
  buffer before prediction.

We timed complete in-memory reads in a common serial Rust harness,
including array and blob CRCs, mask decoding, table construction,
reconstruction, float32 conversion, output assembly and per-blob
digest verification. We compared every output bit to the ordinary
decoder outside the timer. After one warm-up per method we rotated
the starting method over nine runs per case. Throughput divides total
uncompressed bytes by the sum of per-case median times in decimal MB/s.
The [measurements](entropy.csv) contain all 3,294 timed calls and SHA-256
digests. The Rust harness omits Python and disk I/O. The [combined measurement](entropy_scaling.md)
compares against the same layout with the original coder.

## Limiting storage growth

After inspecting the first 104 cases, we fixed a rule for the remaining
18. Retain the original when it needs less than one compressed bit per
float32 value, counting headers and missing cells. Otherwise use rANS
only if the complete stream costs at most 3% more. This rule uses
sizes alone. It selected rANS for eight of the 18 additional cases,
including all six F3 cases. Using the selected per-case medians gives
an estimated **11.7% gain for 0.53% more bytes** on this set. It kept
the original for the 22.72% outlier. Over all 122 cases the figures
were 30.7% and 0.81%. These are projections from the measured streams.
Selecting by size can require building both encodings.

## Verified writes from the source fields

For the 48 independent cases, a second harness starts from the
[original float32 fields](independent_reproduction.md). It uses each
baseline layout and effective error budget, computes predictions and
quantised residuals afresh and builds new payloads, digests, length
indices and checksums. The 144 resulting arrays matched the earlier
read experiment byte-for-byte, including the 48 selections under the
size rule. The encoder checks the returned values against the original
field on every repetition.

| Absolute limit | Range MB/s | rANS MB/s | rANS change in write time | Size rule MB/s |
|---|---:|---:|---:|---:|
| 1% of range | 95.6 | 82.8 | +15.52% | 85.1 |
| 0.1% | 83.9 | 81.2 | +3.29% | 75.5 |
| 0.01% | 63.2 | 77.5 | −18.34% | 62.7 |
| All 48 cases | 78.6 | 80.4 | −2.31% | 73.2 |

The strongest case for rANS is tight precision. At 0.01% of range,
reads were 1.56× as fast and verified writes took 18.34% less time,
with 2.06% more storage. At 1% of range, the existing coder gave
nearly the same read speed while writing smaller streams in less time.
The size rule reduced aggregate growth to 1.35% and retained an
estimated 18.7% read gain, but added 7.25% to measured write time.

The [write experiment](../rust/neve-decode/src/hier/entropy/write.rs)
includes conversion to float64, mask allocation, prediction, residual
coding, container assembly, a full verification decode and a pointwise
bound check. It excludes layout trials, initial input inspection,
setting the error budget, disk I/O and Python. It reuses the fixed
header fields for these finite, unmasked inputs. The reported rates
divide raw bytes by the sum of per-case medians across [six timed
runs](entropy_writes.csv), rotating order after one warm-up. Exact
stream comparisons run outside the timer. These timings cover
verified writes at fixed settings. Public API timings may differ.

The first prototype stored context and signed residual pairs for reverse
encoding. This used 16 additional bytes per value on the measured
64-bit host, up to 32 MiB for a 128³ volume, excluding allocator and
table costs. The range baseline emits bits directly. The size rule
buffers events for both coders and can build two payloads without
repeating prediction. The [compact implementation](entropy_scaling.md#event-storage-and-peak-resident-memory)
subsequently reduced the largest event allocation to 4.0625 MiB.
Use revision `71dfa72` for the original write measurements.

## Reproduction

Use the [independent environment](independent_reproduction.md),
[imaging inputs](imaging.md) and [transfer inputs](transfer.md) with
Rust 1.96.0 and a compatible release extension. From the repository root
run the [driver](../exp/entropy_trial.py) in an activated environment.

```sh
python exp/entropy_trial.py --work .venv/entropy --prepare-from "$HOME/.cache/neve/grids" --output trial.csv --writes writes.csv
```

For an offline summary of the checked-in results, Python 3.11 or newer
with no third-party packages suffices.

```sh
python exp/entropy_trial.py
```

The summary cross-checks 72 existing stream and output digests and the
baseline sizes and bounds of all 66 independent and transfer cases.
The 16 middle-limit cases occur in both checks. The prototype does
not cover variable bounds, exception lists, physical clamps or the
relative wrapper. A new public reader would need a versioned format,
bounded parsing, corruption tests and compatibility work.
