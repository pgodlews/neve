# How much do independent planes speed up hier2?

With eight CPU workers, decoding independent planes was **6.6× faster on
Apple M5 Max** and **5.3× faster on Intel Core i9-11900K** than with one.
Changing the worker count preserved every compressed byte. Changing the
layout can affect both size and reconstruction.

## Whole-array throughput

The workload covers the middle error tolerance for each of the 24 fields
in the [grid comparison](grids.md), totalling 96,542,720 uncompressed bytes.
Rates are decimal MB/s. A worker count is an upper limit per call.

| Mode | Workers | M5 encode | M5 decode | i9 encode | i9 decode |
|---|---:|---:|---:|---:|---:|
| hier2 auto | 1 | 62 | 167 | 45 | 117 |
| hier2 auto | 2 | 85 | 237 | 61 | 167 |
| hier2 auto | 4 | 105 | 301 | 74 | 202 |
| hier2 auto | 8 | 117 | 343 | 80 | 234 |
| hier2 slices | 1 | 70 | 168 | 51 | 119 |
| hier2 slices | 2 | 137 | 331 | 100 | 232 |
| hier2 slices | 4 | 261 | 623 | 186 | 386 |
| hier2 slices | 8 | 460 | 1,113 | 274 | 628 |
| SZ3 default | 1 | 592 | 1,113 | 287 | 848 |
| SZ3 independent planes | 1 | 459 | 1,320 | 284 | 1,010 |

The automatic selector chose stacks for 11 fields and independent planes
for 13. A stack has one prediction and coding state. Its serial time is
included unchanged at every worker count. This limits the overall decode
speedup to about 2× with automatic selection. The selector's trials also
run serially during encoding.

Eight-worker hier2 slices reached roughly the throughput of default
single-worker SZ3 on the M5 for decoding. Independent-plane SZ3 decoded
faster on both machines. These comparisons use different CPU budgets.
We did not test parallel SZ3, GPU implementations, disk I/O or cold starts.

## When to force slices

| Sample | Auto bytes | Slices bytes | Change |
|---|---:|---:|---:|
| Native ocean | 6,064 | 19,642 | +223.9% |
| Regridded ocean | 301,035 | 413,777 | +37.5% |
| Turbulent mixing | 1,231,901 | 1,210,608 | −1.7% |
| Convection | 3,777,723 | 3,779,575 | +0.05% |
| Total | 5,316,723 | 5,423,602 | +2.0% |

For these fluid simulations, forcing slices made the full array available
for parallel work with little aggregate size cost. For persistent ocean
grids, keep automatic selection when storage matters. The 12 × 12 native
planes were also too small to amortise eight encoding workers. Across
both native fields, encoding slices rose from 1.45 to 2.24 ms on the M5
and from 2.74 to 3.28 ms on the i9. The public API defaults to one worker.

## Measurement and reproduction

Run [grid_speed.py](../exp/grid_speed.py) from the checkout using the
[data sources and attribution](grids.md#data-and-attribution) of the grid
comparison. Preparation uses the same pinned inputs and requires h5py.
The resulting directory contains the 24 float32 arrays and their checksums.
Copy that directory to reuse the inputs on another machine.

```sh
python exp/grid_speed.py .venv/speed --prepare-from ~/.cache/neve/grids
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python exp/grid_speed.py .venv/speed --output timings.csv
```

Both runs used neve-rs 0.2.0, NumPy 2.5.5, pyzstd 0.20.1, numcodecs 0.17.1,
Numba 0.68.1 and pysz 1.1.0. The [M5 run](grid_speed_m5.csv) used Python
3.14.3 on macOS and the [i9 run](grid_speed_i9.csv) used Python 3.13.12
on Linux at reduced scheduling priority. CPU frequency and affinity were
uncontrolled. Each configuration had a warm-up and five timed repetitions
with rotating worker order. For each operation divide total float32 input
bytes by the sum of per-field median wall times.

The timings include in-memory Python calls, worker setup, mask handling,
and all normal hier2 verification and selection costs. SZ3 uses the same
fill and mask handling as in the grid comparison. Outside the timer the
script checks the missing values and absolute error of a serial reference
and verifies every repetition against its stream and reconstruction.
All 159 hier2 rows per CPU matched across architectures in size and both
SHA-256 hashes. The SZ3 stream hashes cover concatenated payloads and mask.
The CSV files omit input data.

A [subsequent paired experiment](serial_decode.md) isolates a change to
single-threaded range decoding on these fields and 12 imaging cases.
