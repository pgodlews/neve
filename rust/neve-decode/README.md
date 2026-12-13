# neve-decode

An independent decoder for the Névé compressed ERA5 format, in Rust: month packs
(`.e5c`, `E5CM` v2), tile blobs (`E5C1` v3, every payload method: `hier2`, `hier`,
`varbound`, `ctx`, `ctx-2d`, `ctx3`, `const`), the rain wrapper (`EWD1`) and the
context-coded masks. Written from [`FORMAT.md`](../../FORMAT.md) and the
Python reference (`src/neve`); its float32 output is bit-identical to the Python
decoder's, and every blob's decoded-value digest is checked by default.
The decoder also supports experimental E5C1 version 4 voxel maps (FORMAT.md, section 7).

The range coder (`rc.rs`) and the hierarchical traversal (`hier.rs`) are generic over
the coding direction (`rc::Coder`): `hier::decode` runs the traversal with the decoder,
`hier::encode` with `rc::Encoder`. The encoder, [`../neve-encode`](../neve-encode),
builds on that, so encoder and decoder share one implementation of the predictor.

Dependencies: `zstd`, `serde_json` (pack headers, manifests), `clap` (CLI). CRC-32,
SHA-256 and BLAKE2b are implemented in `src/hash.rs` with test vectors. No `unsafe`.

Cargo features: `zstd-c` (default: the C zstd library through `zstd-sys`), `cli`
(default: the `neve-decode` binary, pulls in `clap`) and `zstd-pure` (a pure-Rust zstd
decoder, `ruzstd`). The WebAssembly build ([`../neve-wasm`](../neve-wasm)) uses
`default-features = false, features = ["zstd-pure"]`: no C toolchain, no `clap`. The
fixture test passes with either backend:
`cargo test --release --no-default-features --features zstd-pure`.

## Build

```sh
cd rust/neve-decode
cargo build --release          # binary: target/release/neve-decode
cargo test --release
```

## CLI

```sh
# header (with the per-day products: era5, or era5t for provisional ERA5T days) and a
# census of the blobs (methods, mask kinds, exceptions); `Pack::products` in the library
neve-decode info tier2/t2m/1979/1979-01.e5c

# whole month, whole globe -> (744, 721, 1440) float32
neve-decode decode tier2/t2m/1979/1979-01.e5c -o t2m.npy
# days 3..4 (end exclusive), or month-hour indexes 30..53, raw little-endian float32
neve-decode decode tier2/t2m/1979/1979-01.e5c --days 3:5 -o t2m.f32
neve-decode decode tier2/t2m/1979/1979-01.e5c --hours 30:54 -o t2m.f32

# one tile of one day: (24, 45, 90)
neve-decode tile tier2/t2m/1979/1979-01.e5c --tile 133 --day 0 -o tile.npy

# one variable over an hour range from a dataset tree (crosses month files)
neve-decode range /data/neve-era5 t2m 2 1979-01-31T18 1979-02-01T05 -o t2m.npy

# a single blob file (E5C1 or EWD1) -> (T, Y, X)
neve-decode decode tile.blob -o tile.f32

# structure + index digests; with a manifest also the file sha256 and every decoded day
neve-decode verify tier2/t2m/1979/1979-01.e5c --manifest manifests/1979/1979-01.json

# timing (decoded values discarded)
neve-decode bench tier2/t2m/1979/1979-01.e5c --threads 1 --days 0:2
```

Global options: `--threads N` (default: all cores; tiles are independent and decoded in
parallel), `--no-digest` (skip the per-blob check of decoded values, about 15 % faster).
Output format follows the extension (`.npy` gives NumPy, anything else raw float32) or
`--format f32|npy`. Shapes are (hours, latitude, longitude), latitude from 90 N
southwards, longitude from 0 E eastwards, NaN where ERA5 has no value (land in `sst`,
`swh`).

## Library

```rust
use neve_decode::{blob, pack::Pack};
let p = Pack::open("tier2/t2m/1979/1979-01.e5c")?;
let tile = p.tile(133, 0, blob::Options::default())?;            // Vec<f32>, (24, 46, 90)
let mut day = vec![0f32; 24 * 721 * 1440];
p.decode_day_into(0, 0, 24, 8, blob::Options::default(), &mut day)?;
let (header, values) = blob::decode_any(&std::fs::read("x.blob")?, blob::Options::default())?;
```

## Parity harness

`parity/parity.py` (run from the repository root with `PYTHONPATH=src`):

```sh
python rust/neve-decode/parity/parity.py gen   CASES_DIR          # Python encoder -> cases
python rust/neve-decode/parity/parity.py check CASES_DIR --bin target/release/neve-decode
python rust/neve-decode/parity/parity.py real  some.e5c ... --bin target/release/neve-decode
```

`gen` encodes synthetic fields (every method, shape edge cases, rules, bound maps,
exceptions, const tiles, every mask kind, wet/dry variants) and real ERA5 tiles (all 18
variables x 5 tiers x 5 tiles, encoded exactly as `neve.build` does), and builds month
packs the way the builder does. `check` decodes every case with the Rust CLI and compares
float32 bit patterns with the Python decoder's output, and checks that corrupted blobs are
refused by both. `real` compares Python `Pack.read` and Rust on published month files.

`bench.py` times the Python decoder against the Rust one on the same files.
`cargo test` also runs 47 small Python-encoded blobs (`tests/fixtures`) against the
SHA-256 of the Python decoder's output.

## Parity results (2026-12-11)

* 643 blobs bit-exact (float32 bit patterns, NaN included): 450 real ERA5 tiles (18
  variables x 5 tiers x 5 tiles, 2025-01-21, encoded as `neve.build` does) and 193
  synthetic ones. Methods: hier2 454, const 71, varbound 33, hier 27, ctx3 27, ctx 16,
  ctx-2d 15. Masks: none 518, zstd 69, ctxmask 37, all-missing 19. 39 wet/dry blobs, 6
  with exceptions, 5 with a bound map, 4 with value rules.
* 7 month packs built like the builder (t2m t2, tp t2 and t4, sst t4, tcc t0, swh t3,
  ssrd t1; 2 days each): every day bit-exact, `verify` passes.
* Real files, Python `Pack.read` vs Rust, first and last day: t2m t2, sst t4, swh t3
  (Hugging Face, 1979-01), sd t3, ssrd t2, t2m t2 (a 1987-03 build): all bit-exact.
* Against the manifests' `decoded_sha256` (every day of the month): t2m t2, sst t4,
  swh t3 (1979-01, Hugging Face), swh t3, sd t3, sst t4, ssrd t2 (1987-03), u100 t4
  (1985-01): 8 files x 31 days, all match, and the file SHA-256s match.
* Corrupted blobs (bit flip, payload change with a fixed CRC, wrong version, wrong
  magic) are refused by both decoders.

## Speed (Apple M5 Max, 6 + 12 cores, 2026-12-11)

All checks on (index digest, CRC, decoded-value digest), values discarded. Python is
the shipped numba decoder with a warm cache; its multi-core figure uses 18 processes
(numba holds the GIL). MB/s are of decoded float32.

| file | Python 1 core | Rust 1 thread | Python 18 procs | Rust 18 threads | Rust, whole month, 18 threads |
|---|---|---|---|---|---|
| t2m tier 2 (101 MB/month) | 134 MB/s | 186 MB/s | 1838 MB/s | 2354 MB/s | 1.16 s (2674 MB/s) |
| u100 tier 4 (346 MB) | 80 | 123 | 963 | 1857 | 2.58 s (1197 MB/s) |
| ssrd tier 2 (135 MB) | 126 | 164 | 1776 | 2121 | 1.41 s (2188 MB/s) |
| sst tier 4 (18 MB, 34 % land) | 173 | 289 | 2159 | 4531 | 0.76 s (4079 MB/s) |
| swh tier 3 (11 MB, 45 % land) | 215 | 306 | 2852 | 4746 | 0.73 s (4258 MB/s) |
| tp tier 2 (wet/dry) | 134 | 205 | 1739 | 2461 | - |
| tp tier 4 (wet/dry) | 89 | 151 | 924 | 2215 | - |

Single-threaded, Rust is 1.3-1.7x the numba decoder: both are compiled by LLVM and the
hier2 decoder is bound by a serial floating-point dependency chain (two divisions per
point through the running error estimates) that bit-exactness forbids reordering. One
variable-month single-threaded: Python 14-39 s, Rust 10-25 s. The large gain is from
decoding the 256 x days independent blobs on all cores in one process: a whole month in
0.7-2.6 s. The first four columns decode 3 days (2 for tp); the 18-thread runs that
short include thread start-up.
