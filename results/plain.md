# Encoding hier2 directly from float32 volumes

**Start integration with the range-only writer.** Its output already
works with the public NVA1 reader, including indexed plane reads.
Keep the adaptive rANS choice available for research. On these arrays
it provided 18.63–19.81% more read throughput for 0.77% more storage.
It still needs a versioned format and a checked decoder.

The [earlier experiment](fast.md) reused the fixed part of prepared
headers to isolate the coding work. Here the writer takes a finite
rank-three float32 field, shape and absolute tolerance. It constructs
every header, determines the layout and entropy coder, encodes the
data, decodes the result and checks the error. Both versions use
the same reusable scratch, pipeline, conservative split screen and
108% byte limit relative to joint range encoding.

## Results

Across all three CPUs, the mixed writer reproduced every previously
selected stream byte for byte. It chose rANS in 69 of 180 cases and
range coding in the remaining 111. The range-only version selected
the same partitions and produced exactly the same decoded float32
values on all 180 cases. Every range-only stream matched the earlier
NVA1 bytes for its layout. The totals were 61,889,348 bytes for
range only and 62,367,520 bytes for mixed coding.

| CPU | Range verified | Mixed verified | Range read | Mixed read | Read gain | Gain on 69 rANS cases |
|---|---:|---:|---:|---:|---:|---:|
| Apple M5 Max | 89.71 | 92.43 | 538.65 | 642.47 | 19.27% | 81.85% |
| Intel Core i9-11900K | 60.20 | 63.26 | 333.79 | 399.92 | 19.81% | 72.52% |
| AMD Ryzen 7 H 255 | 66.32 | 69.09 | 374.57 | 444.36 | 18.63% | 67.85% |

Rates are decimal MB/s. Verified write throughput rose by 3.04% on
Apple, 5.08% on Intel and 4.18% on AMD. On each host, the median
read was faster in all 69 cases using rANS. The remaining 111 cases
used identical streams and their aggregate read rates differed by
less than 0.6%. The subset is defined by the selector, so its results
describe where the selector spent the extra bytes. They do not
forecast gains on unseen fields.

Using the same [field resampling](fast.md#paired-measurements),
the middle 95% of aggregate mixed read gains were 10.41–33.67%
on Apple, 11.41–32.09% on Intel and 10.43–30.69% on AMD.

The test harness ran one warm-up and four alternating verified writes,
then six alternating reads per case. Each mode kept its own workspace
between fields in a set. Each set used one warm pool of eight workers.
We divided raw input bytes by the sum of per-case median times. Timed
reads verify digests. Their extra pointwise check runs outside the
timer. Writes include the pointwise check. File I/O and pool startup
are excluded. These are in-memory Rust timings. The separate public
reader checks below are untimed.

## Compatibility and limits

The writer applies the strict [float32 rounding allowance](../src/neve/safe.py)
separately to every group. A reconstruction can cross a power of two,
where float32 spacing doubles. Using the requested bound directly
failed the pointwise check on a tight field during development.
The corrected implementation uses the step at the largest reachable
magnitude with the same near-threshold fallback as the existing writer.
The requested tolerance remains the final acceptance criterion.

All three machines produced identical stream hashes for both modes.
On Apple the public Python interface with the Rust backend decoded
every NVA1 array and separately read its final plane by index. We
checked the full reconstruction digest against the earlier reference,
the maximum error against source values and the indexed plane against
the corresponding full decode. Unit tests cover uneven groups,
scratch reuse across shapes, invalid input, power-of-two rounding,
a damaged digest with repaired CRCs and a successful subsequent read.

This is a test-only implementation for trusted finite fields. It still
uses assertions and infallible allocations. The public API and format
are unchanged. Before exposing a writer, return recoverable errors,
respect caller thread and allocation limits, and fall back to the
existing safe writer for unsupported inputs or failed verification.
Those inputs include masks, physical limits, exceptions, rules and
spatially varying tolerances. Benchmark the fallback and small arrays
before choosing a default. The NVX1 trial streams must stay private
until a versioned decoder validates lengths, model tables, residuals
and terminal state under malformed input.

## Records and reproduction

The [stream records](plain.csv) and timings for [Apple](plain_m5.csv),
[Intel](plain_i9.csv) and [AMD](plain_ryzen.csv) can be audited offline
with `python exp/plain_trial.py` using Python 3.11 or newer.

Use the [pool build instructions](pool.md#records-and-reproduction)
with revision `6f83da2`. Only the original float files and `cases.csv`
from each input set are needed for these runs. On each machine run

```sh
python exp/plain_trial.py --measure "$binary" --inputs .venv/selection --work .venv/raw --chip "$chip"
```

Copy the three chip directories into one work directory. Only `hashes`
and `raw.csv` are needed from the Linux runs. Retain the Apple
`.nva` files. With the Python package, NumPy and Rust extension
installed, run

```sh
mkdir -p .venv/raw/reports
python exp/plain_trial.py --collect --inputs .venv/selection --work .venv/raw --output .venv/raw/reports/plain.csv
```
