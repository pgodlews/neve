# neve-decode-c

A clean-room decoder for the Névé compressed ERA5 format in portable C99, written from
[`FORMAT.md`](../../FORMAT.md) alone. It is the independent test of that
specification: the Python reference (`src/neve`) and the Rust decoder
(`rust/neve-decode`, written while looking at the Python) were used only as black
boxes, to produce reference outputs. No source file of either was read.

It decodes month packs (`E5CM` v2: whole globe, a range of days or hours, or a single
tile), single tile blobs (`E5C1` v3) and rain blobs (`EWD1`): every payload method
(`hier2`, `hier`, `varbound`, `ctx`, `ctx-2d`, `ctx3`, `const`), every mask form (none,
all-missing, zstd, context-coded), exceptions, value rules and the bound map. It checks
the pack header SHA-256, every blob's index BLAKE2b, CRC-32 and decoded-value digest,
and with a manifest the file SHA-256, `content_sha256` and every day's `encoded_sha256`
and `decoded_sha256`.

Its float32 output is bit-identical to both other decoders on everything tested (see
"Parity" below).

Dependencies: libzstd, the C standard library and libm. SHA-256, BLAKE2b and CRC-32 are
implemented in `src/nd_hash.c` and tested against known vectors; the JSON reader for
headers and manifests is `src/nd_json.c`. Reading packs from files uses POSIX
`open`/`pread`; packs can also be decoded from memory. Threads (optional) use pthreads.

## Build

```sh
cd c/neve-decode
make BUILD=/path/to/build              # libnevedecode.a, neve-decode-c, nd_selftest
make BUILD=/path/to/build test         # hash vectors, JSON, tile edges, the 47 fixture blobs
make BUILD=/path/to/build asan         # builds all of it with -fsanitize=address,undefined in BUILD/asan
```

`BUILD` (or `O`) defaults to `./build` (ignored by git). Options: `CC=gcc`, `THREADS=0`
(no pthreads), `ZSTD_PREFIX=...` (default: `brew --prefix zstd` when Homebrew is
present, else the system paths). Built and tested with Apple clang 21 on macOS arm64; the
code is plain C99 + POSIX and should build with gcc on Linux, which was not tested here.

**Floating point.** Bit-exact output needs IEEE binary64 evaluated exactly in the order
the spec gives. The Makefile passes `-ffp-contract=off` (clang and gcc may otherwise
fuse `a*b + c` into an FMA, which changes results) and the code must never be built
with `-ffast-math`. The float32 running sums in `ctx`/`ctx3` assume `FLT_EVAL_METHOD == 0`
(true on arm64 and x86-64 with SSE; not on x87).

## CLI

```sh
neve-decode-c info tier2/t2m/1979/1979-01.e5c       # header + census (methods, masks, exceptions)
neve-decode-c info tile.blob                        # one blob's header

neve-decode-c decode tier2/t2m/1979/1979-01.e5c -o t2m.npy                 # (744, 721, 1440)
neve-decode-c decode tier2/t2m/1979/1979-01.e5c --days 3:5 -o t2m.f32      # end exclusive
neve-decode-c decode tier2/t2m/1979/1979-01.e5c --hours 30:54 -o t2m.f32
neve-decode-c decode tile.blob -o tile.f32                                 # (T, Y, X)
neve-decode-c tile tier2/t2m/1979/1979-01.e5c --tile 133 --day 0 -o tile.npy

neve-decode-c verify tier2/t2m/1979/1979-01.e5c --manifest manifests/1979/1979-01.json
neve-decode-c bench tier2/t2m/1979/1979-01.e5c --days 0:3 --threads 1
```

Options: `--threads N` (default: online CPUs), `--no-digest` (skip the decoded-value
check), `--format f32|npy` (default from the extension). Output is float32 little-endian,
C order (hours, latitude from 90 N southwards, longitude from 0 E eastwards), NaN
(`0x7FC00000`) where ERA5 has no value. The `.npy` header is byte-identical to the Rust
CLI's. A whole-month decode is done four days at a time, so memory stays at about 400 MB
whatever the range.

## Library

```c
#include "neve_decode.h"

nd_pack *p; nd_error e;
if (nd_pack_open("tier2/t2m/1979/1979-01.e5c", &p, &e)) { fprintf(stderr, "%s\n", e.msg); ... }
float *day = malloc(sizeof(float) * 24 * 721 * 1440);
nd_pack_decode_hours(p, 0, 24, NULL, 8 /* threads */, day, &e);   /* day 0, whole globe */
float tile[24 * 46 * 90];
nd_pack_decode_tile(p, 133, 0, NULL, tile, &e);                     /* (24, 45, 90) */
nd_pack_product(p, 0);              /* "era5", or "era5t" for a provisional ERA5T day */
nd_pack_close(p);

float *v; nd_blob_header h;
nd_blob_decode(buf, len, NULL, &v, &h, &e);                         /* E5C1 or EWD1 -> (T, Y, X) */
```

Source layout: `src/neve_decode.h` (public API), `nd_pack.c` (E5CM, threads),
`nd_blob.c` (E5C1/EWD1 container, masks, exceptions, bound map, post-processing),
`nd_hier.c` (`hier`, `hier2`, `varbound`), `nd_ctx.c` (`ctx`, `ctx-2d`, `ctx3`),
`nd_internal.h` (range decoder), `nd_hash.c`, `nd_json.c`, `nd_cli.c`.

**Safety.** Every length, offset, section and index is bounds-checked; zstd output is
capped (masks at 8x their exact size, exceptions at 12 bytes per value, the bound map at
`Y*X`); standalone blobs above 2^28 values are refused (`nd_options.max_values`); pack
blobs must have the tile's shape, checked before decoding. Integer arithmetic that
corrupt streams could overflow wraps explicitly, and float-to-integer conversions are
range-checked. Corrupt input gives an error code and message, never a crash (see
"Parity", corrupted inputs).

## Parity

`parity.py` reruns everything below. It uses only the standard library and calls the
three decoders as black boxes (the Python one through `neve.pack.Pack(path).read(days=[d])`
in a subprocess); data paths come from its arguments:

```sh
python3 parity.py --c BUILD/neve-decode-c --rust CARGO_TARGET/release/neve-decode \
    --selftest BUILD/asan/nd_selftest --fixtures ../../rust/neve-decode/tests/fixtures \
    --cases CASES/blobs --packs DATA_ROOT [--packs DATA_ROOT ...] \
    --python VENV/bin/python --py-src ../../src --py-pack PACK [--py-pack PACK ...] \
    --work SCRATCH --corrupt 40 --asan-bin BUILD/asan/neve-decode-c
```

`tests/spec_probe.py WORK --c ... --rust ... --python ... --py-src ...` reruns the
probes behind the spec findings.

### Results (2026-12-11, final build, `parity.py`: 0 failures)

| check | result |
|---|---|
| Self-test (normal and ASan/UBSan builds) | 89 of 89: SHA-256, BLAKE2b (digest length 8, 32, 64; block boundaries), CRC-32, JSON, tile edges, 47 fixtures; 96 of 96 with a pack argument (a pack decoded from memory = from the file) |
| Fixture blobs (`rust/neve-decode/tests/fixtures`) | 47 of 47: SHA-256 of the C output = `expected.txt` (Python), and C = Rust byte for byte |
| Generated cases (Python-encoded blobs with the Python decoder's output) | 643 of 643 C = Python, 643 of 643 C = Rust; the 4 corrupted ones refused by both |
| Real packs against their manifests | 25 packs, **764 of 764 days** match `decoded_sha256` (and `encoded_sha256`); file SHA-256 and `content_sha256` match for all 25 |
| Generated month packs (Python builder, 2 days each, no manifest) | 7 packs, 14 of 14 days match the recorded day SHA-256s |
| C vs Rust on packs | 32 of 32 whole months byte-identical, 32 of 32 `--hours 20:30` ranges, 192 of 192 tiles (`.npy` files byte-identical, including the 46-row tile row 8) |
| C vs Python `Pack.read` | 8 of 8 days (first and last day of sd t3 1979-06, cape t2 1979-06, sst t4 1979-01, tp t2 2025-01 wet/dry) |
| Older packs (pack version 1, e5cm-1) | 2 refused by C and Rust alike (section 15) |
| Corrupted inputs, C normal + ASan/UBSan builds | 1880 mutated blobs and 20 mutated packs: no crash, no sanitizer report; 1740 blobs / 18 packs refused by C and Rust alike, 140 / 2 accepted by both with identical output, **0 disagreements** |

The 25 real packs: 19 published files from Hugging Face (`pgodlews/neve-era5`:
1979-01 t2m t2, swh t3, sst t4; 1979-03 u100 t4, tcwv t2; 1979-06 cape t2/t4, i10fg t2,
skt t2, ssrd t2, msl t3/t4, sd t3/t4, sst t4, swh t4; 1979-12 sd t3, swh t3, sst t4) and 6
production-worker builds (1987-03 t2m t2, ssrd t2, sd t3, swh t3, sst t4; 1985-01 u100
t4). Between them: `hier2` and `const` blobs, none / all-missing / zstd masks, ocean-only
variables with land NaNs (`sst`, `swh`), lower limits (`sd`, `cape`, `ssrd`, `i10fg`,
`swh`, `tcwv`). The published dataset has no rain yet; wet/dry rain (`EWD1`, context-coded
masks) comes from the generated `tp` packs (tier 2 and 4, 512 `EWD1` blobs each, 511
context-coded masks) and the fixture and case blobs. The rarer features (`hier`,
`varbound` with rules and bound maps, `ctx`, `ctx-2d`, `ctx3`, exceptions) are covered by
the 47 fixtures and the 643 generated cases.

The corrupted inputs recompute the CRC-32 (and for packs the header SHA-256 and index
BLAKE2b) after mutating, so the payload decoders run on garbage: random bytes, method
swaps, shape changes, NaN/inf bounds, truncations, section lengths, index entries.

## Speed

Apple M5 Max (6 performance + 12 efficiency cores), macOS, Apple clang 21 `-O3
-ffp-contract=off`, Rust CLI built with `cargo build --release`; both with every check on
(index digest, CRC-32, decoded-value digest), values discarded (`bench` subcommand), best
of 3 runs. MB/s are of decoded float32.

| month pack | Rust, 1 thread (3 days) | C, 1 thread (3 days) | Rust, 18 threads (31 days) | C, 18 threads (31 days) |
|---|---|---|---|---|
| t2m tier 2, 1979-01 (101 MB) | 1.69 s, 177 MB/s | 1.86 s, 161 MB/s | 1.31 s, 2354 MB/s | 1.20 s, 2580 MB/s |
| u100 tier 4, 1979-03 (349 MB) | 2.42 s, 124 MB/s | 2.69 s, 111 MB/s | 1.63 s, 1902 MB/s | 1.88 s, 1643 MB/s |
| sst tier 4, 1979-01 (18 MB, 34 % land) | 1.03 s, 290 MB/s | 1.14 s, 262 MB/s | 0.68 s, 4577 MB/s | 0.81 s, 3798 MB/s |

Single-threaded, C is about 10 % slower than Rust. The time is in the `hier2` loop, a
serial chain of float64 divisions that the spec's evaluation order fixes, so neither
decoder can vectorise or reorder it; the C code keeps the spec's structure (generic
neighbour lookup per pass) rather than specialising it. `-O2` was about 10 % slower
again than `-O3`; the Makefile uses `-O3`. With threads, both decode the 256 tiles of
several days in parallel (C: four days per batch); C is faster on the t2m
month and slower on the other two.

## Spec findings

Each finding: the section, what is unclear or wrong, what turned out to be right, and
how. Exact proposed wording for each is in [`FORMAT-errata.md`](FORMAT-errata.md)
(E1-E9). Severity: **medium** = following the text literally gives a wrong result or a
false error on input the reference accepts; **low** = unclear or silent, resolved by
testing; **editorial** = correct but easy to misread. None affects the published data:
all of it decodes bit-exactly from the spec as written, and the first C build reproduced
all 47 fixtures and all 643 generated cases with no change to the decoding logic.

1. **Section 12, step 2: a finite limit beyond the float32 range (medium).** The text
   sets `lo32 = float32(lo)` "if `lo` is finite", so `lo = 1e300` gives `lo32 = +inf` and
   every value is clipped to `+inf`. The reference does not clip: a limit applies only
   if its float32 value is finite. Found when the C and Rust decoders disagreed on a
   mutated fixture blob (C refused it with a digest mismatch); settled by a probe pack:
   Python and Rust accept only the unclipped digest, for `lo = 1e300` and for
   `hi = -1e300`, and a `lo` just above `FLT_MAX` that rounds to `FLT_MAX` does clip.
   Precisely: `lo32 = float32(lo)` if the double `lo` is finite (so `+inf` for
   `lo = 1e300`), and the clip runs when *either* float32 limit is finite. With both
   overflowing there is no clip; with one finite, `min(max(v, lo32), hi32)` applies:
   `lo = 1e300, hi = 1` gives `1.0` everywhere, `lo = -1, hi = -1e300` gives `-inf`
   (the "mixed" probes; C first treated an overflowing limit as no limit and
   disagreed there, fixed after the 2026-12 review). Production limits (0, 1, +-inf)
   are unaffected. (E1)
2. **Section 4: length of the zstd mask rows (low).** `n_row = len / T`, but each row is
   also described as padded to exactly `ceil(Y*X/8)` bytes; the text does not say
   whether longer rows are valid. A probe with rows one byte longer is accepted by
   Python and Rust (the first `Y*X` bits of each row are used); C refused it at first
   and now accepts it. (E2)
3. **Sections 4, 6, 7: what "a zstd frame" admits (low).** Probes: two concatenated
   frames and a frame without a declared content size are accepted by Python and Rust;
   bytes after the last frame are refused by both. C first required exactly one frame;
   it now decodes concatenated frames and still refuses trailing bytes. (E3)
4. **Sections 9, 10.2: NaN in `eb`, `lo`, `hi` (low).** The spec does not say whether
   the header bounds are validated. Mutated blobs with a NaN limit (CRC recomputed) pass
   their digest in Rust: `max(lo, -1e308)` with Python's builtin semantics keeps the
   NaN, which then fails every comparison and acts as no limit. C first refused NaN
   limits; it now applies `max`/`min` with Python's argument-order semantics. (E4)
5. **Section 10.1: six predictors listed for `t == 0`, five used (low).** The text says
   "five for `t == 0`" but the list has six entries (the last a repeat of `A`). Five is
   right: decoding with six breaks 13 of the 47 fixtures (every `ctx` and `ctx3` one).
   (E5)
6. **Section 11: NaN bits of an empty `const` payload (editorial).** Only masked points
   (section 12) and the manifest digest name the pattern `0x7FC00000`. A probe with an
   empty payload and no mask: all three decoders use `0x7FC00000` and refuse
   `0xFFC00000`. (E6)
7. **Section 2: "BLAKE2b ... of `key + blob`" (editorial).** BLAKE2b has a key
   parameter, so "key" invites keyed hashing; it is plain concatenation with unkeyed
   BLAKE2b (digest length 8). Every index digest in the test packs matches that reading.
   (E7)
8. **Section 8: residual exponent 63 (low).** With `k = 63` the magnitude is at least
   2^63 and does not fit in int64; the spec is silent. Only corrupt streams reach it; C
   wraps modulo 2^64 and the digest check then refuses the blob. (E8)
9. **Section 3: shapes and resource limits (low).** Nothing says `T, Y, X >= 1` or how
   large a standalone blob may be (up to 65535^3 values). C refuses empty shapes, checks
   a pack blob's shape before decoding (the spec says readers check it after), and
   refuses standalone blobs above 2^28 values by default. (E9)
10. **Sections 8, 13: short payloads and the EWD1 correction (low).** A range-coded
    payload (or `ctx-2d` frame) shorter than the 5 bytes the decoder primes itself with
    was read zero-extended by C and Rust and past its end by numba; all three decoders
    now refuse it. The `EWD1` correction `c` is outside the inner blob's CRC and digest;
    a flipped sign bit decoded negative rain. The encoder writes a finite `c` with the
    sign bit clear and all three decoders refuse anything else (2026-12 review).

Confirmed as written (probes or full parity): the signed-zero clip of section 16
(`-0.0` stays `-0.0` at `lo = 0`), the minimal header of section 2, the manifest
`content_sha256` and `encoded_sha256` of section 1, the half-even tile edges, the
context-coded mask, the bound map and value rules (`varbound`), the `EWD1` wrapper,
and the evaluation-order and float32-sum rules throughout.

How the spec held up in practice: the decoder was written straight through from the
text and reproduced the Python outputs bit for bit before any finding was known. Every
finding above came from inputs the encoder never writes (fuzzed blobs and probe packs),
where the spec was silent or, in one case, wrong.
