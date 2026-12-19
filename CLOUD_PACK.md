# Névé Generic Cloud Pack (`NVPK` v1), byte by byte

`NVPK` generalizes Névé's ERA5 month pack (`E5CM`, see [FORMAT.md](FORMAT.md)) to
arbitrary 2-D and 3-D scientific grids with any chunk shape, pick-and-mix error
guarantees (`abs`, `rel`, `adaptive` rules / 2-D or 3-D `ebmap`, exact zeros, native
NaN masks) and network-first HTTP Range retrieval over S3, R2, GCS, Hugging Face or
plain HTTP.

Conventions: all integers and floats are **little-endian**. Arrays are C-order
(row-major). 2-D arrays of shape `(Y, X)` are stored logically as `(1, Y, X)`
with `rank = 2` in the header. Below, `shape3`, `chunks3` are the 3-D forms
(`(1, Y, X)` and `(1, cy, cx)` for a 2-D pack) and `(T, Y, X) = shape3`.

Sections: 1 file layout and size limits, 2 header, 3 chunk index, 4 storage orders,
5 chunk blobs and error-bound modes, 6 progressive packs, 7 the `EWD2` exact-zero
wrapper, 8 what a reader must check, 9 place on the ground (`attrs.geo`) and catalogues of
many packs.

---

## 1. File layout

```text
offset    size   field
0         4      magic       = b"NVPK"
4         2      version     = u16(1)
6         4      header_len  = u32(L)
10        4      index_len   = u32(B)
14        32     sha256      = SHA-256(header_bytes + index_bytes)
46        L      header      = canonical UTF-8 JSON (sort_keys, compact)
46+L      B      index       = chunk table, N_chunks × 24 bytes (48 in a progressive pack)
46+L+B    ...    blobs       = chunk blobs, contiguous, no padding (sections 4 to 7)
```

`data0 = 46 + L + B` is the origin of every offset in the index.

There is **no trailing whole-file checksum**. Integrity of partial HTTP Range
reads is enforced per chunk by:
1. `sha256` in the 46-byte preamble over the entire header + index table.
2. Each index entry's 64-bit position-bound BLAKE2b digest over the stored blob.
3. Each chunk blob's own CRC32 and 64-bit decoded-value BLAKE2b digest (`E5C1`,
   `NVB1`, `NVD1`).

**Size limits.** `header_len` and `index_len` are covered by no checksum (the SHA-256
can only be checked after reading that many bytes), so readers bound them first:

* `header_len + index_len` must be at most **268,435,456 bytes (256 MiB)**. A reader
  refuses a larger sum before reading or allocating anything for it. Real packs are
  far below it: 22,382 chunks of a progressive pack need about 1.1 MB.
* `46 + header_len + index_len` must not exceed the file size.
* For every stored chunk, `data0 + offset + length` must not exceed the file size
  (section 3). A reader that knows the file size checks this before it reads or
  allocates `length` bytes.

Opening a remote pack issues **one HTTP Range GET** of `HEAD_READ = 192 KiB`, which
holds the header and the index of about 8,000 chunks (4,000 in a progressive pack).
If `46 + L + B > 192 KiB`, the reader fetches the rest of the header and index in
one additional GET.

---

## 2. Header JSON (`46 .. 46+L`)

Encoded with `json.dumps(header, separators=(",", ":"), sort_keys=True)` as UTF-8.
The top level is a JSON object.

| Key | Type | Meaning |
|---|---|---|
| `format` | `"nvpk-1"` | Format identifier |
| `version` | `1` | Format version (must match preamble `u16`) |
| `rank` | `2` or `3` | Logical dimensionality |
| `shape` | `int[rank]` | Logical array shape: `[Y, X]` or `[T, Y, X]` |
| `chunks` | `int[rank]` | Nominal chunk dimensions (edge chunks clipped to `shape`) |
| `grid` | `int[3]` | Chunk counts `[nt, ny, nx]` (`nt = 1` for 2-D) |
| `order` | string | Physical blob layout on disk (section 4) |
| `axes` | `string[rank]` | Axis names (default `["y","x"]` or `["t","y","x"]`) |
| `dtype` | `"float32"` | Delivered output dtype. Readers must reject any other value. |
| `codec` | string | `"hier2"`, `"varbound"` or `"ewd2+hier2"`: how the chunks were encoded. Informational: a reader tells the blob kinds apart by their magic (section 5). |
| `bound` | object | Error guarantee specification (section 5). Readers must reject a `bound.mode` they do not know. |
| `progressive` | object | Only in progressive packs (section 6): `{"stride": s}` and optionally `"base_order"` |
| `sparse_nan_chunks` | int | Number of chunks stored with zero bytes because every value is NaN (sections 3 and 6). Informational: the index is what a reader uses. |
| `attrs` | object | Optional user metadata (units, variable, coordinates, provenance) |

Every value of `shape`, `chunks` and `grid` is an integer from `1` to `2^32 - 1`
(they are `u32` in the digest tag of section 3). A chunk dimension is at most `65535`
(the blob headers store it as `u16`), and the writer puts at most `2^28` values in a
chunk.
`grid[i] = ceil(shape3[i] / chunks3[i])`, and chunk `(it, iy, ix)` covers
`[it*ct, min(T, (it+1)*ct))` along axis 0 and likewise along the other two.
`N_chunks = nt * ny * nx`.

Readers ignore keys they do not know. `dtype` and `bound.mode` are the exception:
a value a reader does not know means the chunks may hold something else than
absolute-bound float32 values (a `"rel"` pack stores logarithms, section 5), so
decoding them anyway would return wrong numbers without any error.

---

## 3. Chunk index (`46+L .. 46+L+B`)

`N_chunks = nt * ny * nx` entries, stored in **logical row-major chunk coordinate
order `(it, iy, ix)`**, 24 bytes per entry (`<QQq`); `B = 24 * N_chunks`
(a progressive pack has 48-byte entries, section 6):

| Field | Type | Meaning |
|---|---|---|
| `offset` | `u64` | Byte offset of the blob relative to `data0 = 46 + L + B` |
| `length` | `u64` | Blob length in bytes (`0` denotes a sparse all-NaN chunk with zero stored payload bytes) |
| `digest` | `i64` | Signed little-endian 64-bit BLAKE2b (`digest_size = 8`) over `tag + blob` (`0` when `length == 0`) |

Where `tag` is the 29-byte little-endian prefix:

```text
b"NVPK1" || u32(T) || u32(Y) || u32(X) || u32(it) || u32(iy) || u32(ix)
```

A **sparse chunk** (`length == 0`, `digest == 0`) has no bytes in the file: every
value of it is NaN, and a reader fills it without fetching anything. Its `offset` is
the offset the next stored blob in physical order has (the running position), so
offsets stay contiguous. The writer stores an all-NaN chunk this way unless asked
not to; a chunk that is not all-NaN always has `length > 0`.

Storing the index in logical `(it, iy, ix)` order allows O(1) chunk lookup for
any slice regardless of how the blobs are ordered physically on disk.

---

## 4. Physical blob storage orders (`header["order"]`)

Blobs are stored contiguously with zero padding in one of three orders:

1. **`"spatial-major"`** — `(iy, ix)` outer, `it` inner.
   Every `it` chunk for a spatial tile `(iy, ix)` is adjacent on disk, so a
   point or regional time-series query across all `T` planes coalesces into
   **one HTTP Range request per touched tile** (matching `E5CM`).
2. **`"axis0-major"`** — `it` outer, `(iy, ix)` inner.
   Every spatial tile for a slab `it` is adjacent on disk, so reading a full
   2-D plane/frame coalesces into **one HTTP Range request**.
3. **`"morton"`** — sorted by 3-D Z-order (bit-interleaved `(it, iy, ix)`): bit `b`
   of `ix` goes to key bit `3b`, of `iy` to `3b + 1`, of `it` to `3b + 2`; ascending
   key. Provides balanced byte-range locality for arbitrary 3-D sub-cube queries
   `(t0:t1, y0:y1, x0:x1)`.

In a standard pack the first stored blob in this order has `offset = 0` and each
next one starts where the previous one ends. A progressive pack has two such runs
(section 6), and its base band may use another of the three orders.

Readers coalesce adjacent or nearby byte ranges within `MERGE_GAP = 32 KiB`
up to `MAX_REQUEST = 16 MiB` and fetch independent remote ranges concurrently
(with `cache_type="none"` so `fsspec` never performs unwanted read-ahead).

---

## 5. Chunk blobs and error-bound modes (`header["bound"]`)

A stored chunk is one self-contained blob, identified by its first four bytes:

| Magic | Blob | Where |
|---|---|---|
| `E5C1` | Standard blob, version 3 or 4 ([FORMAT.md](FORMAT.md) section 3) | standard packs |
| `EWD2` | Exact-zero wrapper around one of the other three (section 7) | packs written with `exact_zero` (`bound.exact_zero` present) |
| `NVB1` | Progressive base blob (section 6) | base band of a progressive pack |
| `NVD1` | Progressive detail blob (section 6) | detail band of a progressive pack |

`E5C1` is version 3 for a uniform bound, `rules` or a 2-D `ebmap`, and version 4 when
its bound map is a 3-D voxel map (the map section then starts with
`<u16 0, u16 T, u16 Y, u16 X>` instead of `<u16 Y, u16 X>`). Every blob decodes to
float32 values of the chunk's shape `(t1-t0, y1-y0, x1-x0)`; a reader checks that the
shape in the blob header is that shape.

`bound` is an object whose `mode` is one of the three below. A reader must reject
any other `mode`.

- **`mode = "abs"`:** Uniform absolute bound. Keys: `eb` (the bound), `lo`, `hi`
  (physical limits, `null` when infinite), `rules` (`[]`), `has_ebmap` (`false`),
  `ebmap_ndim` (`0`), and optionally `exact_zero` (section 7). The decoded chunk is
  the result. In an `exact_zero` pack a chunk may be coded with a bound smaller than
  `eb`, stated in its own blob (section 7).
- **`mode = "adaptive"`:** Base `eb` tightened by value-interval `rules`
  (`[[lo, hi, eb], ...]`, at most 255) and/or a 2-D `(Y, X)` or 3-D `(T, Y, X)`
  `ebmap` (stored per chunk inside the blob; per-chunk maps constant along axis 0
  automatically collapse to 2-D v3). Same keys as `abs`, with `has_ebmap` and
  `ebmap_ndim` (`0`, `2` or `3`) describing the map. The decoded chunk is the result.
- **`mode = "rel"`:** Pointwise relative bound `|y - x| <= rtol * |x|`, preserving
  exact zeros and NaNs. Keys: `rtol`, `signed` (bool), `log_offset` (float64). The
  chunks hold **transformed** values, and the reader applies the inverse below.

### Relative mode: the transform

Pack-wide parameters, chosen by the writer from the whole array:

* `rtol`, with `0 < rtol < 1`.
* `signed = true` when any value is `<= 0` (NaN does not count), else `false`. A pack
  with a zero in it is therefore always signed.
* `log_offset = 2 - ln(m)` when `signed` and the array has a nonzero value, where `m`
  is the smallest nonzero magnitude; otherwise `0.0`.

Infinite values are refused, and every nonzero magnitude must lie between the
smallest positive subnormal float32 (`MIN = 2^-149`) and the largest finite float32
(`MAX`).

Forward (writer), for each source value `x`, in float64 and then rounded to float32:

```text
z = NaN                              if x is NaN
z = 0.0                              if x == 0
z = ln|x|                            otherwise, when not signed
z = copysign(ln|x| + log_offset, x)  otherwise, when signed      (so |z| >= 2)
```

In a signed pack a stored zero therefore decodes to a value near `0` and every other
value to a magnitude above `1`, which is what the `|z| < 1.0` test of the inverse
separates.

The float32 array `z` is then stored as an ordinary absolute-bound `hier2` chunk
(`E5C1`, or `NVB1` + `NVD1` in a progressive pack) with no limits and the bound
`ln(1 + rtol) - cast - 2^-22`, where `cast` is the largest float32 rounding error of
`z` in that chunk. That bound is in the blob's own header; a reader does not need it.
The blob digests (and the base and full digests of a progressive pair) cover `z`,
not the final values, so they are the same on every platform.

Inverse (reader), for each decoded float32 value `z`:

```text
refuse the chunk if any z is +inf or -inf
v = float64(z)
if signed:  v = |v| - log_offset
y = float32(exp(clip(v, ln(MIN), ln(MAX))))        # exp and ln in float64
if signed:  y = copysign(y, z);  y = +0.0 where |z| < 1.0
y = NaN where z is NaN
```

The preview of a progressive `rel` pack is the same inverse applied to the decoded
base lattice. A sparse chunk is NaN without any transform.

The writer applies this inverse to its own reconstruction and checks the NaN mask,
the zeros and `|y - x| <= rtol * |x|` for every value before it writes the chunk.
Because the last step is `exp` in the platform's math library, the final float32
values can differ in the last bit between platforms; the `2^-22` in the bound is the
slack kept for that.

---

## 6. Two-band progressive mode (`header["progressive"]`)

When written with `progressive = stride` (`stride` in `{2, 4, 8}`), each chunk
splits `hier2` at lattice stride `s` with warm predictor and probability state
carried seamlessly across the split (~5 bytes overhead per chunk):

- **Header:** adds `"progressive": {"stride": s}`, with `"base_order"` (one of the
  three orders of section 4) added when the base band is not in `order`. A chunk
  dimension smaller than the array along that axis must be a multiple of `s`, so that
  the chunk's own `(::s, ::s, ::s)` lattice is part of the global one; readers reject
  a pack where it is not.
- **Index (`48` bytes per chunk, `<QQqQQq`, `B = 48 * N_chunks`):**
  `(base_offset, base_length, base_digest, detail_offset, detail_length, detail_digest)`
  in logical `(it, iy, ix)` order. The digests are those of section 3 with the tag
  prefix `b"NVPKB"` (base blob) or `b"NVPKD"` (detail blob) in place of `b"NVPK1"`.
  All four offsets and lengths are subject to the file-size rule of section 1.
- **Two contiguous physical bands on disk:**
  `[ ALL base blobs ] || [ ALL detail blobs ]`, both relative to `data0`.
  The base band starts at offset `0` and holds the base blobs in
  `progressive.base_order` (in `order` when that key is absent). The detail band
  starts where the base band ends and holds the detail blobs in `order`.
  Reading the coarse preview of the entire archive is **one HTTP Range GET**
  covering only the base band; zooming into any sub-cube reuses cached base
  blobs and downloads **only the touched detail blobs**. A base band in
  `"axis0-major"` with details in `"spatial-major"` makes both a one-slab preview
  and a one-tile time series one request each.
- **Sparse chunks:** a chunk whose values are all NaN has `base_length = 0`,
  `detail_length = 0` and both digests `0`; its two offsets are the running positions
  of its bands (section 3). A reader tests `base_length == 0` and fills NaN, in the
  preview as well. Any other chunk has both lengths above zero.
- **Preview lattice:** the preview of the whole array has shape
  `(ceil(T/s), ceil(Y/s), ceil(X/s))` (`(ceil(Y/s), ceil(X/s))` for a 2-D pack) and
  holds the values at indices `0, s, 2s, ...` of each axis. The base blob of chunk
  `(it, iy, ix)` decodes to shape `(ceil(t/s), ceil(y/s), ceil(x/s))` for a chunk of
  shape `(t, y, x)` and goes to preview position `(it*ct/s, iy*cy/s, ix*cx/s)`.

Base and detail blobs are `NVB1` and `NVD1`, or in an `exact_zero` pack each of them
inside an `EWD2` wrapper (section 7).

### `NVB1` (Base blob)
```text
# Version 1 (plain hier2 / const):
0..4    b"NVB1"
4..6    u16 version = 1
6..10   u32 CRC32(body)
body:   <u8 method_id, u8 stride, u16 T, u16 Y, u16 X, f64 eb, f64 lo, f64 hi>
        || base_digest (8B BLAKE2b of decoded float32 coarse lattice)
        || 3 length-prefixed (<u32>) sections: [base_payload, full_mask, base_exceptions]

# Version 2 (adaptive progressive varbound: rules and/or 2-D/3-D ebmap):
0..4    b"NVB1"
4..6    u16 version = 2
6..10   u32 CRC32(body)
body:   <u8 method_id (6), u8 stride, u16 T, u16 Y, u16 X, f64 eb, f64 lo, f64 hi, u8 n_rules>
        || rules (n_rules × 3 × f64)
        || base_digest (8B BLAKE2b of decoded float32 coarse lattice)
        || 4 length-prefixed (<u32>) sections: [base_payload, full_mask, base_exceptions, ebmap]
```

`method_id` is the method number of `E5C1` ([FORMAT.md](FORMAT.md) section 3):
`5` (`hier2`) or `7` (`const`) in version 1, `6` (`varbound`) in version 2.
`T, Y, X` is the shape of the full chunk, not of the lattice.

### `NVD1` (Detail blob)
```text
0..4    b"NVD1"
4..6    u16 version = 1
6..10   u32 CRC32(body)
body:   full_digest (8B BLAKE2b of full decoded float32 chunk)
        || 2 length-prefixed (<u32>) sections: [detail_payload, full_exceptions]
```

---

## 7. Exact-zero wrapper (`EWD2`, `codec = "ewd2+hier2"`)

A pack written with `exact_zero` keeps zeros exact in fields that are zero over large
areas (precipitation, snow, night-time radiation) and may also hold NaN. Its header
has `codec = "ewd2+hier2"`, `bound.mode = "abs"`, `bound.lo = 0.0`, `bound.hi = null`
and

```text
bound.exact_zero = {"dry_below": float, "mass_correct": bool}
```

Every stored chunk of such a pack is an `EWD2` blob (the successor of the `EWD1`
rain wrapper of [FORMAT.md](FORMAT.md) section 13, with a NaN mask added):

```text
offset  size  field
0       4     magic b"EWD2"
4       4     f32 c          value for wet points whose inner value is 0
8       4     f32 dry_below  informational: source values <= dry_below were stored as dry
12      1     u8  nan_mode   0, 1 or 2
13      4     u32 nan_len    N, the length of the NaN mask (0 when nan_mode = 0)
17      N     NaN mask       a mask in the encoding of FORMAT.md section 4
17+N    ...   inner blob     E5C1; or NVB1 / NVD1 in a progressive pack
```

`c` and `dry_below` must be finite and not negative (a set sign bit, as in `-0.0`,
is refused); `nan_mode` above 2 is refused; `nan_mode = 0` requires `nan_len = 0`;
`17 + N` must not exceed the blob length.

The inner blob is an ordinary blob with limits `lo = 0`, `hi = +inf`, whose own
missing-value mask marks the points that are **dry or missing** (it may use the
context-coded mask form `02`). Its CRC and digest are checked as usual; they cover
the inner values, before the steps below. The wrapper fields are covered by the index
digest, which is taken over the whole stored blob.

Decoding, with `y` the float32 array the inner blob decodes to and `(t, y, x)` its
shape:

1. For every point: NaN becomes `+0.0`; otherwise, if the value equals `0.0`
   (which includes `-0.0`), it becomes `c`; any other value is unchanged.
2. Restore the missing values:
   * `nan_mode = 0`: none are missing.
   * `nan_mode = 1`: the mask has shape `(1, y, x)`; a set bit makes that grid point
     NaN in every plane along axis 0.
   * `nan_mode = 2`: the mask has shape `(t, y, x)`; a set bit makes that point NaN.

The writer uses mode 1 when the same grid points are missing in every plane (a
land/sea mask) and mode 2 otherwise, and writes the mask in the empty, `01` or zstd
form.

What the writer guarantees and checks against the source before writing a chunk:
missing values are exactly the NaNs of the source; a source value `<= dry_below`
decodes to exactly `0.0` (`0 <= dry_below <= eb`, and no source value is below
`-eb`); every decoded value is `>= 0` and within `eb` of the source. With
`mass_correct`, `c` is chosen so that the sum over the chunk stays close to the
source's, and the chunk is coded with a smaller bound where that is not enough (next
subsection); otherwise `c = 0`. float64 input is encoded and checked as float64, so
the bound holds against the values that were passed in.

### Keeping the chunk total (`mass_correct`)

This is what the writer in this repository does (`neve.wetdry.compress_v2`,
`compress_progressive_v2`). None of it is needed to read a pack.

**The value `c`.** Let `W` be the wet points of the chunk (not missing, source value
`> dry_below`) and `S` those of them whose inner value decoded to `0`. With
`deficit = sum(source over W) - sum(inner values over W)` in float64,

```text
c = max(deficit / |S|, smallest source value in S), at most eb, as a float32
    that keeps every point of S within eb
```

and `c = 0` when `S` is empty. So `c` gives back what the points of `S` lost, exactly
when `deficit / |S|` lies between those two limits.

**Why that is not enough.** `c` can only add. A wet value that decodes non-zero leans
upward (`hier2` sets a prediction below the bound to `0`, and the residual then rounds
up: a value of `1.2 eb` tends to decode as `2 eb`). In a chunk whose values sit
steadily just above the bound, few or none decode to `0`, and the chunk decodes with a
surplus that nothing removes. Every value is within `eb`; only the sum is off. Measured
on one day of ERA5-Land runoff (2023-05-01, `eb = 1e-5 m`, 96 x 96 x 24 chunks): the
global total +0.31 %, and single chunks up to +23 %.

**The retry.** After `c` is applied the writer compares the totals over `W` in float64:

```text
error     = sum(decoded over W) - sum(source over W)
tolerance = max(mass_rtol * sum(source over W), mass_noise * eb * sqrt(|W|))
```

If `|error| > tolerance` it encodes the chunk again with the bound `eb / 2`, computes
`c` and the error again, and repeats with `eb / 4`, ..., at most `mass_retries` times.
It keeps the attempt with the smallest `|error|` (the larger bound on a tie), which is
not always the last one. A bound is not halved below `dry_below`. Defaults:
`mass_retries = 2`, `mass_rtol = 1e-4`, `mass_noise = 0.5`; all three are arguments of
`neve.write_pack` and of the two functions above, and `mass_retries = 0` turns the
retry off. The second term of the tolerance is for chunks with a small total (a few wet
points, or many points near the bound): there `mass_rtol` of the total is far below
what the bound can deliver, and `eb * sqrt(|W|)` is the scale of a sum of `|W|` errors
of either sign, where a surplus grows with `|W|`.

**In the file.** Nothing new. The inner blob states the bound it was coded with, as
every blob does: `eb` in the `E5C1` header ([FORMAT.md](FORMAT.md) section 3) or in the
`NVB1` header (section 6), where it also holds for the `NVD1` blob of the same chunk.
For a chunk that was encoded again that value is at most `bound.eb / 2`, or
`bound.eb / 4`, ...; `dry_below` in the wrapper and `bound` in the pack header are
unchanged. `bound.eb` is therefore the bound that holds for every chunk of the pack,
and a chunk may be within a smaller one. A decoder uses the bound of the blob it is
decoding and never `bound.eb`, so readers written before the retry existed read these
packs as they are (checked for `neve.cloudpack`, the Rust `neve_decode` and the
WebAssembly build). The header does not record the three settings, and a pack in which
no chunk was off is byte for byte the pack written with `mass_retries = 0`.

**In a progressive pack** the base and the detail blob of a chunk are always coded
with the same bound. The retry is judged on the full-resolution total only; the
preview, a sample of one point in `s^3`, is coded with the smaller bound too, and its
own total comes closer to the source's as a by-product.

**What is not promised.** An exact total. Halving the bound halves the largest
possible error of each value, and the tolerance and the number of halvings limit the
work. On the day above the default settings bring the global total of runoff from
+0.31 % to +0.003 % and the worst chunk (among chunks holding at least 0.01 % of the
total) from +23 % to 0.8 %, for 8 % more bytes; 61 of 448 chunks were encoded again.
A source that is itself rounded to the bound is the costly case: for precipitation
stored in steps of `1e-5 m` and coded with `eb = 1e-5 m`, 411 of 451 chunks were
encoded again, +0.65 % became -0.008 %, and the pack grew by 27 %. Packs written before
the retry existed (all ERA5-Land files published up to 2026-12-16) have the totals
`c` alone gives.

### In a progressive pack

The base blob is `EWD2` around `NVB1` and the detail blob is `EWD2` around `NVD1`.
Either both are wrapped or neither; a reader refuses a mixed pair.

* **Preview:** unwrap the base blob, decode the `NVB1` to the coarse lattice, then
  apply the two steps above with the *base* wrapper's `c`, `nan_mode` and mask. Its
  mask has the shape of the lattice, `(ceil(t/s), ceil(y/s), ceil(x/s))`.
* **Full resolution:** decode the inner `NVB1` and inner `NVD1` together to the full
  chunk (section 6), then apply the two steps with the *detail* wrapper's `c`,
  `nan_mode` and mask (shape of the full chunk). The base wrapper's `c` and mask are
  not used.

`c` is computed separately for the lattice and for the full chunk, so at a lattice
point that decodes to `c` the preview and the full-resolution value can differ; both
are within `eb` of the source (within the chunk's own smaller bound, where it was
encoded again to keep its total).

---

## 8. What a reader must check

In this order, before it trusts anything that follows:

1. Magic `NVPK`, preamble version `1`.
2. `header_len + index_len <= 256 MiB`, and `46 + header_len + index_len` within the
   file (section 1), before reading those bytes.
3. The SHA-256 over header and index.
4. The header is a JSON object with `format = "nvpk-1"`, `version = 1`, `rank` 2 or 3,
   `dtype = "float32"`, a known `order`, and a `bound.mode` it knows
   (`"abs"`, `"adaptive"`, `"rel"`); `shape`, `chunks` and `grid` hold integers from
   `1` to `2^32 - 1` in the stated number, and `grid` is `ceil(shape3 / chunks3)`.
5. `index_len = 24 * N_chunks` (48 in a progressive pack); for a progressive pack,
   `stride` in `{2, 4, 8}`, a known `base_order`, and chunk dimensions that are
   multiples of the stride where the chunk is smaller than the array.
6. For each chunk it reads: the byte range lies within the file; the index digest
   matches the stored bytes; the blob's own checks pass and its shape is the chunk's.

A header or index that fails a check is an error of the reader's ordinary kind (in
this repository: `ValueError` from `neve.cloudpack.CloudPack`, and an error value,
never a panic, from the Rust `neve_decode::cloudpack::CloudPack`). The Rust reader
reads `abs` and `adaptive` packs; it refuses `rel` packs, because it has no inverse
transform, and `neve.cloudpack.CloudPack` reads those itself on every backend.

---

## 9. Place on the ground (`attrs.geo`) and catalogues

Optional. A pack whose last two axes are a map grid says so in `header["attrs"]["geo"]`
(`write_pack(..., geo=neve.geo.Grid(...))` writes it):

```json
"geo": {
  "crs": "EPSG:27700",
  "transform": [529000.0, 1.0, 0.0, 182400.0, 0.0, -1.0],
  "shape": [3000, 3000],
  "pixel": "area",
  "levels": {"edges": [0, 0.25, 0.5, 1, 2, 4], "units": "m", "reference": "height above the EA 1 m DTM"}
}
```

- `transform` is GDAL's geotransform `[x0, dx, 0, y0, 0, dy]`: cell `(row, col)` covers
  `x0 + col*dx .. x0 + (col+1)*dx` and `y0 + row*dy .. y0 + (row+1)*dy`. Rotated grids
  are not supported (the two zeros). `dy` is negative when row 0 is the north edge.
- `pixel` is `"area"`: values describe cells, not points at cell corners.
- `shape` equals the pack's last two dimensions.
- `levels` (3-D packs only) gives the edges of the layers along axis 0, which may be uneven:
  layer `i` spans `edges[i] .. edges[i+1]`.

Readers that do not know `geo` ignore it; it changes no bytes outside the header.

`neve.geo` reads by place: `pack.geo.sample(x, y, crs=...)`, `pack.geo.read(bbox, crs=...)`,
`pack.geo.plan(...)`, `pack.geo.chunks(...)`. A point or box outside `bounds` is answered
from the header without a request, and an empty chunk (index length 0) is never fetched.
Each sampled point is `ok`, `nodata` (inside, but NaN) or `not_covered`.

### Catalogues

Many packs that share a CRS and cell size (for example one per 10 km grid square) are
listed in a manifest, `catalog.json`, written by `neve.geo.write_catalog`:

```json
{"neve_catalog": 1, "crs": "EPSG:27700", "cell": [1.0, -1.0],
 "tiles": {"TQ3080": {"href": "TQ3080.nvpk", "bounds": [530000, 180000, 531000, 181000],
                      "shape": [1000, 1000], "bytes": 335392, "geo": {"...": "as above"}}},
 "attrs": {}}
```

`href` is relative to the manifest unless it is a full URL. A reader fetches the manifest
once and then knows where data exists. A place with no tile is `not_covered` with no
request, rather than a 404 that CDNs and Hugging Face often do not cache. A listed tile
that the server does not have is an error (the manifest is out of date), not a gap.
`bytes` lets the reader open a tile with one range request instead of a HEAD and a GET.

