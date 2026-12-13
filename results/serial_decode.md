# Serial range decoding on two CPUs

The revised Rust decoder increased whole-array throughput by **5.4% on
Apple M5 Max** and **1.4% on Intel Core i9-11900K** in a paired comparison.
All 36 streams decoded to identical float32 bytes in both builds on both
architectures. The smaller Intel differences may be sensitive to load.

| Input | Streams | M5 original | M5 revised | i9 original | i9 revised |
|---|---:|---:|---:|---:|---:|
| Native ocean | 2 | 196.9 | 184.5 | 81.2 | 80.0 |
| Regridded ocean | 6 | 175.6 | 181.6 | 118.5 | 118.7 |
| Turbulent mixing | 12 | 219.0 | 221.1 | 146.8 | 147.4 |
| Convection | 4 | 124.9 | 132.9 | 87.6 | 88.4 |
| Imaging | 12 | 91.3 | 96.9 | 61.0 | 62.1 |
| Combined | 36 | 114.2 | 120.4 | 76.9 | 78.0 |

Rates are decimal MB/s of decoded float32 data. The 24 grid cases alone
rose from 171.4 to 177.6 MB/s on the M5 and from 117.3 to 118.1 MB/s on
the i9. The two small native ocean fields slowed down on both machines.
For those fields the combined medians rose by about 25 microseconds
on the M5 and 13 microseconds on the i9.

## Separate windows

After selecting the change, we repeated the comparison on 20 different
windows of the same ocean and mixing datasets from the
[follow-up study](hier2_ablation.md). The [M5 run](serial_validation_m5.csv)
rose from 182.85 to 188.29 MB/s (+3.0%, 17 of 20 medians improved).
The [i9 run](serial_validation_i9.csv) was essentially flat at 140.86
versus 140.74 MB/s (5 of 20 improved). All 20 output hashes again agreed
across builds and machines. The M5 had a separate single-threaded test
running during this check. These windows provide a check on sensitivity
to the sample, with no evidence of a consistent Intel speedup.

## Change

The range decoder rescales its interval after each binary decision.
The previous implementation looped until the range reached 2²⁴. The format
already bounds the number of incoming bytes. At entry the range is at
least 2²⁴. Shifting it right by 15 yields at least 512. Each side of the
split has a probability weight of at least 48, so even the smaller side
has width at least 24,576. Two byte shifts suffice. The revised decoder
computes the shift count directly whenever the range falls below 2²⁴.
The bitstream, predictor, integrity checks and zero padding beyond the
end of input are unchanged.

## Paired comparison

The [benchmark](../exp/serial_decode.py) uses the 24 middle-tolerance
[grid cases](grid_speed.md) and all 12 [imaging cases](imaging.md).
It compresses each input once with automatic layout and compares two
Rust extensions in a single process. Both builds use one thread. After
one warm-up per build and input, ten paired repetitions alternate which
build runs first. Timing includes the complete array call and its usual
verification. SHA-256 equality checks run outside the timer. Divide the
sum of input bytes by the sum of per-stream medians for each group.

Single-machine observations include scheduler and clock variation. We
evaluated alternatives on these inputs before the paired runs. The
results estimate performance on this workload, with no claim about
unseen data. The [M5 timings](serial_m5.csv) and [i9 timings](serial_i9.csv)
include all repetitions and hashes. These timings are separate from the
[parallel scaling study](grid_speed.md), which used the earlier decoder.

## Reproduction

Use Rust 1.96.0 and the Python environments from the grid and imaging
experiments. Build the original source at `c8d1d4d` and the revised
source with the same Cargo release profile. Retain both extension files
under separate directories with the basename `_neve_rs.so`. On Linux,
build with `cargo build --locked --release --manifest-path rust/neve-py/Cargo.toml`
and copy `rust/neve-py/target/release/lib_neve_rs.so`. On macOS use
`cargo rustc --locked --release --manifest-path rust/neve-py/Cargo.toml -- -C link-arg=-undefined -C link-arg=dynamic_lookup`
and copy `lib_neve_rs.dylib` from that release directory. Set
`PYO3_PYTHON` to the Python interpreter used for testing.

```sh
python exp/serial_decode.py .venv/fixtures --prepare-from "$HOME/.cache/neve/grids"
python exp/serial_decode.py .venv/fixtures --original original/_neve_rs.so \
    --candidate revised/_neve_rs.so --output timings.csv
```

The preparation step requires a compatible installed Rust encoder.
Copy the prepared directory to repeat the measurements on a second
architecture. The Linux run used reduced scheduling priority.

For the additional windows, add `--validation` to the preparation command
and specify a different directory for both preparation and timing.

## Follow-up on range and probability updates

A second experiment on Apple M5 Max tested explicit conditional selection
for the range, code and two probability updates. All 72 streams decoded
identically across both builds and all repetitions. The development
improvement was concentrated in imaging (+3.68%). The follow-up windows
and independent fields showed little gain, with a small decrease on
Athena (−0.33%). We kept the decoder at `b0685f0` unchanged.

| Corpus | Streams | Existing MB/s | Candidate MB/s | Change |
|---|---:|---:|---:|---:|
| Development including imaging | 36 | 126.83 | 130.51 | +2.90% |
| Additional ocean and mixing windows | 20 | 223.96 | 225.37 | +0.63% |
| OISST, NCEP, WRF and Athena | 16 | 201.06 | 201.33 | +0.14% |

Each rate divides total decoded bytes by the sum of the per-stream
median times. These are separate sessions from the earlier CPU study.
Treat sub-percent differences as inconclusive. The candidate was
selected after exploratory trials on development data.

For reproduction, build the existing extension at `b0685f0` as above.
In a separate source copy apply the [candidate patch](../exp/rc_select.patch)
with `git apply` and rebuild using identical flags. Run the current
[paired driver](../exp/serial_decode.py) with `--repeats 8` for each
corpus. Prepare the three directories using the default, `--validation`
and `--independent` respectively. The last corpus uses 0.1% of each
field's range. [All 576 paired measurements](rc_select.csv) include
input and output SHA-256 digests. Each pair alternates call order after
one warm-up, with digest comparisons outside the timer.
