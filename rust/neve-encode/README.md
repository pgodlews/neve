# neve-encode

A Rust encoder for the Névé compressed ERA5 format whose output is **byte-identical**
to the Python/numba reference encoder (`neve.safe.compress`, `neve.wetdry.compress`,
`neve.build.encode_day`). Byte identity is the point: month manifests carry content
hashes of every encoded day, and those must match whichever machine and whichever
encoder built the month. The Python encoder stays the reference and the default.

From Python (`neve_rs`, built from [`../neve-py`](../neve-py)):

```sh
NEVE_ENCODER=rust python -m neve.build 2016-01 out/ --profiles standard,fine
```

`NEVE_ENCODER=rust` makes `neve.build.encode_day` call this encoder (one line in
`build.py`); `NEVE_ENCODE_THREADS` (default 1, since the build already runs a process
per variable) sets the threads per variable-day; `NEVE_ENCODE_VERIFY=0` skips the
verifying decode (see below). `neve.backend` refuses the Rust encoder if `neve_rs` was
built without it or if its zstd writes other level-19 bytes than `pyzstd`'s (a
golden-bytes check, see below). `encode_day` takes float32 input only (it raises
`TypeError` otherwise; the Python encoder handles float64).

## Design

**One traversal for both directions.** The hierarchical predictor in
[`neve-decode`](../neve-decode) (`hier.rs`) is generic over the range coder's direction
(`rc::Coder`, implemented by `rc::Decoder` and the new `rc::Encoder`). `hier::decode`
and `hier::encode` are the same monomorphised code apart from the coder, so the
encoder cannot predict anything the decoder does not. The encoder leaves its
reconstruction in the working array; that is exactly what the decoder will compute.

**Same arithmetic as numba.** Every float64 expression keeps the Python order (no
fused multiply-add, no reassociation); the residual is `floor((x - pred) / step + 0.5)`
as numba computes it. Branch-free rewrites are used only where they give the same
result for every input, NaN included (the roughness bucket, the encoder's bit
update).

**This crate** (`src/`):

| file | Python | what |
|---|---|---|
| `safe.rs` | `safe.compress` | float32 margin, physical limits, exceptions, constant tiles, payload, mask, exception list, self-check patch list, digest, CRC, header |
| `wetdry.rs` | `wetdry.compress` | rain: wet/dry map as the mask, per-tile correction `c` |
| `ctxmask.rs` | `ctxmask._encode` | context-coded masks (contexts shared with the decoder) |
| `zstd19.rs` | `pyzstd.compress(.., 19)` | zstd 1.5.7, level 19, one `ZSTD_e_end` call |
| `day.rs` | `build.encode_day` | 256 tiles x tiers, mask and bound checks, `encoded_sha256`, `decoded_sha256`, threads |

**What had to match exactly**, beyond the codec itself:

* zstd: the bytes of a zstd frame depend on the library version. CPython 3.14's
  `compression.zstd` (which `pyzstd` 0.20 uses) bundles zstd 1.5.7, so this crate pins
  `zstd-sys` 2.0.16 (zstd 1.5.7). Masks of `sst`/`swh` and rain, and exception lists,
  are zstd frames; for rain the encoder also keeps whichever of the zstd and context
  coded mask is shorter, so a different zstd could even change the mask kind. The
  guard is by bytes, not version: `neve.backend.zstd_problem` compresses fixed payloads
  shaped like masks, exception lists and bound maps (`zstd_golden_payloads`, 13 of
  them, 3 B to 600 KB) with `neve_rs.zstd_compress19` and `pyzstd` and compares. zstd
  1.6.0 (`backports.zstd` 1.8.1, used by `pyzstd` on Python 3.11-3.13) writes the
  same bytes as 1.5.7 on all of them, and on a full real day, so the Rust encoder is
  usable there; the recorded digest (`ZSTD_GOLDEN_SHA256`) is tested on every run.
* Rain's correction `c` divides the rain deficit `x[wet].sum() - y[wet].sum()`: numpy
  sums float64 pairwise (blocks of 128, eight accumulators), and `wetdry::np_sum`
  does the same, so `c` is the same float32.
* NumPy 2 compares a float32 array with a Python float in float32 (NEP 50):
  `x > dry_below` is a float32 comparison here too.
* `pk[1:] ^= pk[:-1]` (the zstd mask rows) XORs each row with the *original* row
  before it, because numpy copies the overlapping operand first.
* `np.spacing(np.float32(v))` for the margin, the order of the limit and exception
  tests, the constant-tile rules and the self-check that stores points float32
  rounding pushed outside the bound (next to a power of two) are all reproduced step
  by step.

**Verification while encoding.** The digest stored in each blob is computed from the
encoder's own reconstruction (rounded to float32, clipped, NaN mask, exceptions: the
decoder's steps). By default every finished blob is then decoded again by
`neve-decode`, digest checked, and must give the same float32 bits: the same
assurance as the Python encoder's self-check decode. `verify=False`
(`NEVE_ENCODE_VERIFY=0`) skips that second decode and trusts the shared traversal;
the bound and the missing-value mask are still checked on the reconstruction, and any
reader checks the digest. Even then one tile in 17 (`t % 17 == 0`: one in every tile
row and column, about 6 % of the verify cost) is still decoded again, so a fault in the
shared range coder or traversal cannot pass a whole day unseen. What `verify=False`
gives up: a bug that hits only the other 240 tiles and leaves the encoder's
reconstruction and the decoder's output different would be written, and found only by
the next reader (who refuses the blob). `build.encode_day`'s checks (mask unchanged,
worst error within the bound, over finite values; infinities must come back exactly)
run in either case.

**Scope.** Everything `neve.build` writes: methods `hier2` and `const`, missing
values (zstd and context-coded masks), exceptions, the patch list, the `EWD1` rain
wrapper; also `hier`. Not implemented: value rules and bound maps (`varbound`), the
`ctx`/`ctx-2d`/`ctx3` codecs, float64 input. `neve.rust_encode.compress` sends those
to the Python encoder. `hier::encode` refuses `VARBOUND` at compile time (a
`const` assertion, with a `compile_fail` doctest): bound maps are not implemented.

## Verification

Python is the reference; every check compares against bytes the Python encoder wrote.

* **Fixtures** (`tests/fixtures/`, made by `parity/gen_fixtures.py` with the Python
  encoder): 154 cases. They include synthetic tiles of five shapes (one with a single
  point, one 1440 wide), `hier2`/`hier`, loose and tight bounds, missing values,
  `lo`/`hi` limits, outliers (inf, huge, out of limits, next to powers of two), constant
  tiles, tiny bounds, refusals, and rain (wet/dry, all dry, all wet, drizzle, negative
  values, both mask coders). There are also 90 real tiles: all 18 variables x tiers 0-4
  from a 24 h, 12 x 24 crop of 2016-01-01 over the Alps and the Gulf of Lion (sst 79 %
  missing, snow, rain). `cargo test` checks that every case gives the recorded blob
  SHA-256 and decoded SHA-256, that it decodes independently to the same bits, that the
  bound holds, and that refused inputs are refused. `tests/test_rust_encoder.py` reruns
  the Python encoder live on every case and compares the bytes, then tests `encode_day`
  on the synthetic grid (1 and 4 threads), the backend switch, the zstd golden-bytes
  guard, non-C-order input (Fortran, transposed, strided), float32 limits, the dry
  threshold and the Python fallback. With `NEVE_REQUIRE_RUST_ENCODER=1` (CI) these
  tests fail instead of skipping when the encoder is unavailable.
* **One full real day**, 2016-01-01 (ARCO-ERA5), all 18 variables x tiers 0-4 =
  23,040 tile blobs (`bench/fullday.py compare`): **all 23,040 blobs have the same
  SHA-256 from both encoders, and so do the manifest content hash
  (`949acf4d555937be...`), each tier's `encoded_sha256` and `decoded_sha256`.** The
  pool runs below give the same hashes again (numba, Rust, Rust without verify).
* The refactored decoder (`neve-decode`, generic traversal) passes its own parity
  fixtures. Decoding speed matches `main` within noise, 1 thread: 0.35/0.35 s (sst t4),
  0.53/0.51 s (t2m t2), 0.48/0.47 s (tp t2), 0.80/0.81 s (u100 t4) per day,
  main/branch.

Not verified: other days beyond 2016-01-01; zstd builds other than 1.5.7 and 1.6.0
(the golden check decides; a zstd writing other bytes is refused).

## Speed

All numbers are **measured** on 2026-12-12 on an Apple M5 Max (18 cores: 6
"super" + 12 performance, 128 GB) under macOS 27.2, Python 3.14.3, numba 0.68.1, NumPy 2.5.5, using
2016-01-01 (24 h, 721 x 1440, 256 tiles per tier-day). "Python" means the numba
reference encoder (`NEVE_BACKEND=numba`). Nothing here is estimated.

**Where the Python encoder's time goes** (one tier-day, 1 thread, `encode_day`, sum
over t2m, tp, sst, msl x tiers 0/2/4 = 21.7 s): the hier2 kernel 40 %, the
verifying decode 34 %, the masks (rain's context coder + zstd) 9 %, the blake2b
digest 4 %, Python glue 13 %. Doing only the verifying decode in Rust
(`safe._decode_unchecked`, now on whenever the decoder backend is Rust) cuts that
part 1.3-1.6x and the total 7-12 % (21.7 s to 19.3 s).

**Per tile-day**, 1 thread, ms (`bench/fullday.py tiles`):

| variable, tier | Python | Rust | Rust, no verify |
|---|---:|---:|---:|
| t2m 0 | 5.28 | 4.38 (1.2x) | 2.58 (2.0x) |
| t2m 2 | 6.60 | 4.98 (1.3x) | 2.90 (2.3x) |
| t2m 4 | 9.87 | 6.37 (1.5x) | 3.48 (2.8x) |
| msl 0 | 5.15 | 4.34 (1.2x) | 2.57 (2.0x) |
| msl 4 | 8.03 | 5.54 (1.4x) | 3.13 (2.6x) |
| u100 4 | 10.27 | 6.47 (1.6x) | 3.51 (2.9x) |
| tcc 4 | 13.15 | 7.41 (1.8x) | 3.81 (3.5x) |
| sst 2 | 3.64 | 2.94 (1.2x) | 1.73 (2.1x) |
| swh 2 | 3.20 | 2.51 (1.3x) | 1.46 (2.2x) |
| tp 0 | 6.84 | 5.88 (1.2x) | 4.44 (1.5x) |
| tp 2 | 8.80 | 7.08 (1.2x) | 5.07 (1.7x) |
| tp 4 | 10.18 | 7.66 (1.3x) | 5.33 (1.9x) |
| ssrd 4 | 8.59 | 5.32 (1.6x) | 2.83 (3.0x) |

**Full day**, 18 variables x tiers 0-4, wall time:

| how | Python | Rust | Rust, no verify |
|---|---:|---:|---:|
| 1 process, 1 thread, variables in turn (`compare`) | 158.5 s | 115.7 s (1.4x) | 70.1 s (2.3x) |
| the build's pool: 18 processes, one per variable, 1 thread each (`pool`) | 14.1 s | 10.8 s (1.3x) | 7.6 s (1.9x) |
| 1 process, variables in turn, 18 threads over tiles (`compare`, `threads`) | - | 8.1-9.0 s (18-20x) | 5.8 s (27x) |

In the pool, the day takes as long as its slowest variable (tp, rain, in all three
cases), so 18 processes cannot use 18 cores fully. Per-variable totals are listed in
the `compare` output.

**Why one thread gains only 1.2-1.8x.** numba already compiles the hier2 kernel with
LLVM, as rustc does. The kernel is a serial chain of float64 operations from one point
to the next (local error, weights, prediction, residual, reconstruction), so it is
bound by latency, not throughput, and must keep Python's exact operation order. The
range coder adds a serial dependency of its own. Single-thread gains come from cutting
work, not from a faster kernel:
* the second decode is optional (the decoder shares the code, and the digest is taken
  from the reconstruction);
* no Python glue between steps, one classify pass;
* hardware SHA-256 (`sha2`);
* branch-free bit coding and roughness buckets.

With threads over the 256 tiles (or the 1,280 tiles of a five-tier day) the encoder
scales to the whole machine in one process.

## Reproduce

```sh
# fixtures (needs one ARCO-ERA5 day as <var>.npy files; the Python encoder is the reference)
python rust/neve-encode/parity/gen_fixtures.py DAY_DIR
cargo test --release --manifest-path rust/neve-encode/Cargo.toml
NEVE_DAY=DAY_DIR pytest -q tests/test_rust_encoder.py
# full day: identity and timing; pool / one-process throughput; per tile
python rust/neve-encode/bench/fullday.py compare DAY_DIR
python rust/neve-encode/bench/fullday.py pool DAY_DIR --encoder numba   # or rust [--no-verify]
python rust/neve-encode/bench/fullday.py threads DAY_DIR
python rust/neve-encode/bench/fullday.py tiles DAY_DIR --tiers 0,2,4
# one tile, by part
cargo run --release --example tile_bench -- TILE.f32 24 45 90 0.1
```
