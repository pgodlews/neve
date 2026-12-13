# Névé file format, byte by byte

This is a decoder's specification of the Névé compressed ERA5 format as written by the
Python reference implementation in `src/neve` (format string `e5cm-4`: month pack
version 2, tile blob version 3). It was written from the code (`pack.py`, `safe.py`,
`wetdry.py`, `ctxmask.py`, `ctx.py`, `ctx3.py`, `hier.py`, `hier2.py`,
`varbound.py`, `build.py`, `tiers.py`) and checked by an independent decoder written
from it (`rust/neve-decode`), which reproduces the Python decoder's float32 output
bit for bit (see `rust/neve-decode/README.md`).

Statements marked **(inferred)** are my reading of behaviour the code does not state
outright; everything else is read directly from the source.

Conventions used throughout:

* All integers and floats are **little-endian**. `u8/u16/u32/i64` are unsigned/signed
  integers of that width; `f32`/`f64` are IEEE 754 binary32/binary64.
* Arrays are C order (row-major). A tile or blob holds a 3-D array of shape
  `(T, Y, X)` = (hours, latitudes, longitudes); flat index `i = (t*Y + y)*X + x`.
* "Missing" means NaN in the source (land in `sst`, `swh`; dry cells in rain).
* "A zstd frame" (mask, exceptions, bound map) means standard zstd data: one or more
  concatenated frames, decompressed and joined, with or without the content size in
  the frame header. Bytes that do not form a frame (for example trailing garbage) are
  an error. (Encoders: the published blobs use one frame per section, zstd 1.5.7 at
  level 19 in a single `ZSTD_e_end` call, content size in the header, no checksum. Any
  decoder reads them; an encoder that must reproduce the bytes exactly needs that same
  library version, as `rust/neve-encode` does.)
* Arithmetic in the payload decoders is IEEE binary64 with round-to-nearest-even and
  **no fused multiply-add and no reassociation**: every expression must be evaluated
  exactly in the order written here (left to right as in Python). A decoder that
  contracts `a*b + c` into an FMA will not reproduce the values. Some running sums are
  float32; they are marked.

Contents:

1. [Dataset layout and manifests](#1-dataset-layout-and-manifests)
2. [Month pack (`E5CM`)](#2-month-pack-e5cm)
3. [Tile blob (`E5C1` v3)](#3-tile-blob-e5c1-version-3)
4. [Missing-value mask](#4-missing-value-mask)
5. [Context-coded mask (`ctxmask`)](#5-context-coded-mask-ctxmask)
6. [Exceptions (outliers)](#6-exceptions-outliers)
7. [Bound map (`ebmap`)](#7-bound-map-ebmap)
8. [Payload: shared range decoder](#8-payload-the-shared-binary-range-decoder)
9. [Payload: `hier`, `hier2`, `varbound`](#9-payload-methods-hier-hier2-varbound)
10. [Payload: `ctx`, `ctx-2d`, `ctx3`](#10-payload-methods-ctx-ctx-2d-ctx3)
11. [Payload: `const`](#11-payload-method-const)
12. [Post-processing and the decoded-value digest](#12-post-processing-and-the-decoded-value-digest)
13. [Rain wrapper (`EWD1`)](#13-rain-wrapper-ewd1)
14. [Tiers and profiles](#14-tiers-profiles-and-limits)
15. [Format history](#15-format-history)
16. [Open questions and decoder pitfalls](#16-open-questions-and-decoder-pitfalls)

---

## 1. Dataset layout and manifests

```
tier{N}/{var}/{YYYY}/{YYYY-MM}.e5c       one variable, one tier, one month (section 2)
manifests/{YYYY}/{YYYY-MM}.json          provenance of one month
manifests/{YYYY}/{YYYY-MM}.{group}.json  an add-on pass (extra variables for that month)

era5t/tier{N}/{var}/{YYYY}/{YYYY-MM}.e5c provisional ERA5T: the days released so far
era5t/manifests/{YYYY}/{YYYY-MM}.json    provenance of a provisional month
era5t/STATUS.json                        upstream's dates and the provisional months
```

Packs at the final paths hold whole months of final ERA5 and never change. Months that
final ERA5 does not cover yet (it runs about 2-3 months behind real time) are published
under `era5t/` from ECMWF's provisional ERA5T (about 5 days behind): only there may a
pack hold part of a month, always its first N days, and such a pack is replaced as days
are added. When final ERA5 covers the month, the final packs are added and the month's
`era5t/` files deleted in one commit. A reader that wants final data only ignores
`era5t/`; a pack there is otherwise read exactly like any other.

`N` is the tier index 0 (coarsest) to 4 (finest) of section 14; `var` is the short name
(`t2m`, `tp`, ...). The grid is ERA5 0.25°: 721 latitudes from 90 to -90
(`lat[i] = linspace(90, -90, 721)[i]`), 1440 longitudes `0.25 * j` degrees east,
`j = 0..1439`.

A manifest is a JSON object (not needed to decode; useful to verify):

| key | meaning |
|---|---|
| `unit` | `"YYYY-MM"` or `"YYYY-MM.<group>"` |
| `format` | `"e5cm-4"` |
| `codec`, `codecs` | `"hier2"`; per variable `"hier2"` or `"wetdry+hier2"` (rain) |
| `code_commit`, `created_utc`, `worker`, `source`, `seconds` | provenance |
| `tiles` | `[16, 16]` |
| `files` | list of `{path, sha256, bytes}`: SHA-256 (hex) of each whole `.e5c` file |
| `days` | one row per (var, tier, date): `var, tier, eb, date, product` (`era5`/`era5t`), `source_sha256`, `encoded_sha256`, `decoded_sha256`, `max_err_over_eb`, `bytes` |
| `content_sha256` | SHA-256 hex of `json.dumps(sorted((var, tier, date, source_sha256, encoded_sha256, decoded_sha256) for each row))` (Python `json.dumps` defaults, tuples as lists) |
| `provisional` | provisional manifests only: `{first_date, last_date, days, era5t_from}` (`era5t_from`: the first ERA5T day, or null) |
| `replaced_provisional` | final manifests of months that were published as ERA5T first: `days_compared`, `days_differing` (days on which some variable's `source_sha256` differed between ERA5T and final ERA5), `dates_differing`, `variables_differing` (`{var: days}`), `variable_days_compared`, `era5t_days`, `era5t_content_sha256`, `era5t_created_utc`, `era5t_files_removed`, `promoted_utc` |

`era5t/STATUS.json` (not needed to decode) is rewritten with every change to `era5t/`:
`final_until` and `era5t_until` (upstream's last final and last ERA5T day when it was
written), `updated_utc`, and `months`: per provisional month `first_date`, `last_date`,
`days`, `era5t_from`, `products`, `content_sha256`.

`decoded_sha256` is the SHA-256 of the whole decoded day: the float32 array of shape
`(24, 721, 1440)` as little-endian bytes in C order, NaN as `0x7FC00000`. A decoder
that reproduces it is bit-exact with the encoder. `encoded_sha256` is the SHA-256 of
the day's 256 tile blobs concatenated in tile order.

## 2. Month pack (`E5CM`)

```
offset  size   field
0       4      magic b"E5CM"
4       2      u16 version = 2
6       4      u32 L = header length in bytes
10      32     SHA-256 of (header bytes + index bytes)
42      L      header: UTF-8 JSON object
42+L    B      index: i64[256][D][3], B = header["index_bytes"] = 256 * D * 24
42+L+B  ...    blobs (data area), tile-major
```

**Header JSON.** Written with `json.dumps(h, separators=(",", ":"), sort_keys=True)`
(ASCII only, non-ASCII escaped). Keys written by the builder: `arco_name`, `codec`,
`dates` (list of `"YYYY-MM-DD"`, one per day, D entries), `eb` (the tier's bound),
`format` (`"e5cm-4"`), `grid` (`[721, 1440]`), `hi` and `lo` (physical limits or
`null`), `hours_per_day` (24), `index_bytes`, `layout` (`"tile-major"`), `licence`,
`month`, `n_days` (D), `source`, `tier` (int), `tiles` (`[16, 16]`), `var`, `version`
(2). A reader needs `dates`, `n_days`, `hours_per_day`, `index_bytes`, `var` and
`tier`; the rest is informational.

**`products` (optional).** A list of D strings, `"era5"` (final ERA5) or `"era5t"`
(provisional ERA5T), one per entry of `dates`. It is written only when some day of the
pack is ERA5T, so only under `era5t/`; a pack without it holds final ERA5 on every day
(every pack at the final paths, which are byte-identical to packs written before the key
existed). A reader that exposes it must refuse a list of another length or with other
values; a reader that ignores it decodes the pack correctly but cannot tell ERA5T days
from final ones. It is not part of the index digests. The Python reader treats
`"products": null` as absent; the decoders that expose the key (Python `Pack.products`,
Rust `neve_decode::pack::Pack::products` and `neve_rs.Pack.products`, C
`nd_pack_product`, the map's `openPack(...).products`) all do the same and apply the
checks above. Readers written before the key (`neve-rs` 0.1.0, earlier C and WASM
builds) ignore it. The Python reader assumes the 16 x 16 tiling and the
721 x 1440 grid regardless of `tiles`/`grid` (the Rust reader refuses other values).

**Tiles.** 16 x 16 = 256 tiles, numbered row-major: tile `t = 16*r + c` covers rows
`YT[r]` and columns `XT[c]` (half-open). The edges are
`round_half_even(linspace(0, n, 17))`, i.e. `round_half_even(i * n / 16)`:

```
YT edges: 0 45 90 135 180 225 270 315 360 406 451 496 541 586 631 676 721
XT edges: 0 90 180 ... 1350 1440      (every 90)
```

So tiles are 45 x 90, except tile row 8 (rows 360..406) which is 46 x 90. (Note the
half-even rounding: 721/16*8 = 360.5 rounds to 360, 721/16*9 = 405.5625 to 406.)

**Index.** `index[t][d] = (offset, length, digest)` for tile `t`, day `d`, stored
tile-major (`t` outer, `d` inner), 24 bytes per entry:

* `offset`: i64, byte offset of the blob from the start of the data area (42 + L + B);
* `length`: i64, blob length in bytes (> 0);
* `digest`: i64, the first 8 bytes of a BLAKE2b digest with **digest_size = 8** (the
  output length is a BLAKE2b parameter, not a truncation of the 64-byte digest),
  interpreted as a signed little-endian integer, of the bytes
  `key + blob` (the concatenation; BLAKE2b is used unkeyed, `key` is not BLAKE2b's key
  parameter), where `key` is the UTF-8 of Python `json.dumps([var, tier, date, t])`
  with default separators, e.g. `["t2m", 2, "2025-01-01", 5]` (strings quoted and
  ASCII-escaped, `tier` an integer, `date` the day's entry in `dates`, `t` the tile
  number). This binds each blob to its variable, tier, date and tile.

**Blobs.** Stored tile by tile, and within a tile day by day, contiguously: blob
`(t, d)` is at `offset = sum of the lengths of all earlier (t', d')` in that order,
the first at 0, and the file ends exactly after the last blob. One tile's whole month
is therefore one contiguous byte range. Each blob is a tile blob (section 3) or, for
rain, a rain blob (section 13), self-describing by its magic. Every blob of a pack has
shape `(hours_per_day, tile rows, tile columns)`; readers check it after decoding.

**Reader checks (Python `Pack`)**: magic, version == 2, SHA-256 of header + index,
then per blob read: index digest, decode (with the blob's own checks), shape.
`Pack.verify()` additionally checks that offsets are contiguous from 0, lengths > 0,
and the file length equals data start + last offset + last length.

A region read decodes only the tiles it touches; the reader places tile `t`, day `d`,
hour `h`, local row `r`, column `c` at hour `d*hours_per_day + h`, latitude row
`y0 + r`, longitude column `x0 + c`.

## 3. Tile blob (`E5C1`, version 3)

```
offset  size   field
0       4      magic b"E5C1"
4       2      u16 version = 3
6       4      u32 CRC-32 of the body (zlib.crc32: reflected poly 0xEDB88320, init and
               final xor 0xFFFFFFFF)
10      ...    body
```

Body:

```
offset  size     field
0       1        u8  method index into
                     ["", "ctx", "ctx-2d", "ctx3", "hier", "hier2", "varbound", "const"]
1       2        u16 T   (hours)
3       2        u16 Y   (latitudes)
5       2        u16 X   (longitudes)
7       8        f64 eb  (the payload's quantisation bound, see below)
15      8        f64 lo  (lower physical limit, may be -inf)
23      8        f64 hi  (upper physical limit, may be +inf)
31      1        u8  R = number of value rules
32      24*R     R x (f64 rule_lo, f64 rule_hi, f64 rule_eb)
32+24R  8        digest: BLAKE2b, digest_size = 8, of the decoded values (section 12)
...              sections: 4 x (u32 length n, n bytes), in this order:
                   payload, mask, outliers, ebmap
```

The fixed part is `struct "<B3HdddB"` = 32 bytes. Exactly four sections follow and
the body ends with the fourth. `T`, `Y` and `X` are at least 1 (the encoder refuses
empty arrays). In a pack every blob's shape is known in advance (`hours_per_day`, tile
rows, tile columns), so a reader can check the header before decoding rather than
after. A standalone blob may declare up to 65535^3 values; decoders should apply their
own size limit before allocating. Method index 0 (`""`) is never written. The
production builder writes only `hier2` and `const` (and `varbound` when rules or a
bound map are given, which the builder never does).

**What `eb`, `lo`, `hi` mean.** They are the values the payload coder ran with, not
the user's request: `eb = requested_bound - margin`, where the margin (about half a
float32 step at the largest reachable magnitude, times 1.001) makes the float32 output
meet the requested bound; rule bounds and the bound map are reduced by the same margin.
`lo`/`hi` are the physical limits after the encoder dropped any it showed to be
unreachable (they may then be stored as -inf/+inf even for a variable that has a
limit). The decoder uses the stored values as they are.

Decoding a blob (Python `safe.decompress`):

1. Check magic, version (must be 3), CRC-32 of the body. Parse the header and the
   four sections.
2. Decode the mask (section 4) to a boolean array `M` of shape `(T, Y, X)`
   (true = missing or exception).
3. Decode the payload with the method named in the header (sections 9-11) to a
   float64 array, convert each value to float32 (round to nearest even).
4. Clamp to the float32 limits, set masked points to NaN, write exceptions
   (section 12).
5. Compare the BLAKE2b-64 of the result with the stored digest; mismatch is an error.

## 4. Missing-value mask

The mask section `m` is one of (tested in this order):

| bytes | meaning |
|---|---|
| empty | nothing missing: `M` all false |
| exactly `01` | everything missing: `M` all true (a zstd frame is never 1 byte) |
| first byte `02` | `02` + context-coded map (section 5) of shape `(T, Y, X)` |
| anything else | a zstd frame (first byte `0x28`, the zstd magic `28 B5 2F FD`) |

zstd variant: decompress (level 19 when written; any zstd decoder works). The result
is `T` rows of equal length `n_row = len / T` bytes (`len` a multiple of `T`, and
`n_row >= ceil(Y*X/8)` **(inferred)**). The encoder writes `n_row = ceil(Y*X/8)`;
decoders use only the first `Y*X` bits of each restored row and ignore the rest. Undo the delta: for `t = 1..T-1`,
`row[t] ^= row[t-1]` (bytewise, using the already-restored previous row: a running
XOR). Each row is `numpy.packbits` of that hour's `Y*X` mask bits in C order,
**most significant bit first**, zero-padded to `ceil(Y*X/8)` bytes; bit `k` of hour
`t` is `(row[t][k >> 3] >> (7 - (k & 7))) & 1`.

The mask marks NaN in the source **and** points stored as exceptions (section 6).
The encoder picks `02` (context-coded) only for rain blobs (`mask_coder="ctx"`) and
only when it is smaller than the zstd form.

## 5. Context-coded mask (`ctxmask`)

After the `02` tag:

```
u32 count = T*Y*X   (a sanity check; must match the shape)
bytes                range-coder stream
```

Decoding: cells are visited in C order (`t`, then `y` = i, then `x` = j). State: 1024
pairs of counts `n0[k] = n1[k] = 1` (u64), `range = 0xFFFFFFFF`, `code` (u32),
input position `pos`. Bytes past the end of the stream read as 0.

```
pos = 1                       # stream byte 0 is the encoder's initial cache byte (0)
code = 0
repeat 4: code = (code << 8) | byte(pos); pos += 1

for each cell (t, i, j):
    k = context(t, i, j)                      # 10 bits, below
    p0 = clamp((n0[k] << 12) // (n0[k] + n1[k]), 1, 4095)
    bound = (range >> 12) * p0
    if code < bound:  range = bound;                         bit = 0; n0[k] += 2
    else:             code -= bound; range -= bound;         bit = 1; n1[k] += 2
    while range < 2**24:
        range = (range << 8) & 0xFFFFFFFF
        code = ((code << 8) | byte(pos)) & 0xFFFFFFFF; pos += 1
    m[t, i, j] = bit
```

`context(t, i, j)` packs neighbours already decoded (0 where the neighbour is outside
the frame):

| bit | value |
|---|---|
| 0 | `m[t, i, j-1]` (west) |
| 1 | `m[t, i-1, j]` (north) |
| 2 | `m[t, i-1, j-1]` (north-west) |
| 3 | `m[t, i-1, j+1]` (north-east) |
| 4 | `m[t-1, i, j]` (same cell, previous hour) |
| 5 | `m[t-1, i, j-1]` |
| 6 | `m[t-1, i, j+1]` |
| 7 | `m[t-1, i-1, j]` |
| 8 | `m[t-1, i+1, j]` |
| 9 | 1 if `t == 0` else 0 |

For `t == 0` bits 4-8 are 0. Counts are never halved. The encoder is LZMA's range
encoder (`low` 33-bit, cache + carry propagation, 5 flush shifts).

## 6. Exceptions (outliers)

Points the payload cannot carry are stored exactly: +-inf, magnitudes above 2^40 x the
smallest bound, values beyond a physical limit by more than the bound (less the float32 margin), and any point
the encoder's self-check found outside its bound after decoding. These points are also
set in the mask (section 4), so the payload decoder treats them as missing.

The section is empty (none) or a zstd frame whose content, for `n` exceptions, is

```
i64[n]  index deltas: first = flat index of the first exception, then differences
f32[n]  the exact values (float32 as delivered)
```

`n = len(content) / 12`. Flat indexes are the running sum of the deltas (indexes are
strictly increasing as written). Each value is written to `y[index]` after the mask
step (section 12), so exceptions override NaN.

## 7. Bound map (`ebmap`)

Empty, or:

```
u16 Y, u16 X
u8  n                       number of distinct bounds (<= 255)
f64[n]                      the distinct bounds (sorted ascending as written)
zstd frame                  u8[Y*X]: index into the bounds per grid point, C order
```

The map is `bounds[index]` with shape `(Y, X)`, the same for every hour. It is read
only by `varbound` (other methods ignore the section), which uses
`min(map, eb)` elementwise (NaN would propagate; the encoder refuses non-finite maps).
Stored values already include the float32 margin.

### Experimental voxel maps (E5C1 version 4)

A joint volume with bounds that vary along all three axes uses version 4.
All fields and section lengths follow section 3 except for the version
number and the following replacement for the bound map.

```
u16 0, u16 T, u16 Y, u16 X
u8  n                       1 to 255
f64[n]                      positive finite bounds, with the rounding margin removed
zstd frame                  u8[T*Y*X] indices in C order
```

The leading zero distinguishes this section from the positive row count
of a shared map. Require version 4, method 6 (`varbound`), the leading zero
and dimensions equal to the payload shape. Reject an index outside the
palette and require exactly T × Y × X bytes after decompression. The bound
at each anchor or refinement point is the smaller of the header bound and
the mapped value at that voxel, before applying the usual value rules.
The decoder never estimates a gradient from reconstructed values.

Version 3 writers and all published ERA5 packs keep their existing format.
Older readers reject version 4. Independent plane encodings can represent
the same requested precision using a version 3 map in each plane.

## 8. Payload: the shared binary range decoder

`ctx`, `ctx3`, `hier`, `hier2` and `varbound` share one adaptive binary range decoder
(`ctx.py: _bit`):

* Each binary model holds two probabilities of a 0 bit in 15-bit fixed point
  (`ONE = 32768`): a fast one `pf` and a slow one `ps`, both initially 16384.
* State: `range` (u32), `code` (u32), byte position `pos`. Bytes past the end of the
  payload read as 0. Start: `code = 0`; for 5 bytes, `code = ((code << 8) | byte) &
  0xFFFFFFFF`; `range = 0xFFFFFFFF`; `pos = 5`. (The first byte is the encoder's
  initial cache byte and falls off the top.)

Decoding one bit with model `i`:

```
p = (pf[i] + ps[i]) >> 1;  p = clamp(p, 48, 32768 - 48)
bound = (range >> 15) * p
if code < bound: range = bound;                   bit = 0
else:            code -= bound; range -= bound;   bit = 1
while range < 2**24:
    range = (range << 8) & 0xFFFFFFFF
    code  = ((code << 8) | byte(pos)) & 0xFFFFFFFF;  pos += 1
if bit == 0: pf[i] += (32768 - pf[i]) >> 4;  ps[i] += (32768 - ps[i]) >> 7
else:        pf[i] -= pf[i] >> 4;            ps[i] -= ps[i] >> 7
```

**Signed residual** (`_res` / `_residual`), with a context `c`, a sign sub-context
`s` (0 unless stated), and per-codec base offsets `Z0 = 0, S0, NSIGN, E0, M0`:

```
if bit(Z0 + c) == 1: return 0
neg = bit(S0 + c*NSIGN + s)
k = 0
while k < 63 and bit(E0 + c*64 + k) == 1: k += 1
m = 1
for j in 0 .. k-1:  m = (m << 1) | bit(M0 + k*64 + j)      # mantissa, MSB first
return -m if neg else m
```

(The encoder writes the exponent `k = floor(log2 |r|)` in unary, terminated by a 0
unless `k == 63`, then the `k` bits of `|r|` below its leading 1. Mantissa models are
indexed by `k` and bit position only, shared by all contexts.) The encoder flushes
with 5 shifts; the payload is the encoder's output bytes, nothing else.

With `k = 63` the magnitude `m` is at least 2^63 and does not fit in int64. Valid
streams never reach it (it needs a residual of 2^63 steps); a decoder may treat it
as corrupt input. Wrapping modulo 2^64, like int64 arithmetic in the reference, and
then failing the digest check is also acceptable.

Model counts (all models initialised to 16384/16384 at the start of each blob):

| codec | contexts NC | S0 | NSIGN | E0 | M0 | total models |
|---|---|---|---|---|---|---|
| `hier`, `hier2` | 7*3*10 + 1 = 211 | 211 | 1 | 422 | 13926 | 18022 |
| `varbound` | 2*210 + 2 = 422 | 422 | 1 | 844 | 27852 | 31948 |
| `ctx` | 11*4 = 44 | 44 | 3 | 176 | 2992 | 7088 |
| `ctx3` | 12*4 = 48 | 48 | 3 | 192 | 3264 | 7360 |

## 9. Payload methods `hier`, `hier2`, `varbound`

All three decode into a float64 array `x` of shape `(T, Y, X)` initialised to 0,
visiting points in a fixed hierarchical order. Inputs: `eb`, `lo`, `hi` from the
header, the mask `M`. Before use the limits are replaced by
`lo = max(lo, -1e308)` and `hi = min(hi, 1e308)` (so infinities become +-1e308).
`max`/`min` are Python's builtins: they return the first argument unless the second
compares greater (smaller), so a NaN limit stays NaN. The decoder does not validate
`eb`, `lo` or `hi`; a NaN limit fails every comparison and acts as no limit (section
12 then treats it as -inf/+inf). The encoder never writes NaN.
Constants: anchor stride `S = 16`, `NL = 7` levels, `NP = 3` passes, `NG = 10`
roughness buckets, `step = 2*eb`.

`per` (longitude wraps) is true only when `X == 1440` (and `1440 % 16 == 0`), i.e. a
whole-globe blob; month-pack tiles are 90 wide, so `per` is false for them.

### 9.1 Coding one point (`_code_point`)

`hier` and `hier2`, with prediction `pred` and context `c`:

```
if pred < lo + eb: pred = lo
if pred > hi - eb: pred = hi
if M[t,y,x]: x[t,y,x] = pred; return pred          # nothing is read
r = residual(c)                                     # section 8, s = 0
v = pred + float(r) * step
if v < lo: v = lo
if v > hi: v = hi
x[t,y,x] = v; return v
```

`varbound`, where `eb` is the bound at this grid point, `ebp = ebmap'[y, x]`
(or `ebmap'[t, y, x]` in version 4). This is the bound
map min-ed with the header `eb`, or the header `eb` everywhere when there is no map.
Define `minbound(a, b) = min(ebp, min of rule_eb over rules with rule_lo <= b and
rule_hi >= a)`:

```
E = minbound(pred - 2.0*ebp, pred + 2.0*ebp)
if c < 210 and E < ebp: c += 210                   # the "fine" copy of the contexts
if pred < lo + E: pred = lo
if pred > hi - E: pred = hi
if M[t,y,x]: x = pred; return pred
r = residual(c);  v = pred + float(r) * (2.0*E);  clamp v to [lo, hi]
pad  = E*1e-6 + abs(v)*1e-12
need = minbound(v - E - pad, v + E + pad)
if need < E:                                       # refinement symbol
    r2 = residual(421)                             # context NC - 1
    v = v + float(r2) * (2.0*need);  clamp v to [lo, hi]
x[t,y,x] = v; return v
```

### 9.2 Order and predictions

**Anchors.** For `t` in `0, 16, 32, ... < T`, `y` in `0, 16, ... < Y`, `x` in
`0, 16, ... < X` (in that nesting), predict

```
pred = x[t, y, x-16]   if x >= 16
     = x[t, y-16, x]   elif y >= 16
     = x[t-16, y, x]   elif t >= 16
     = lo              elif lo > -1e300
     = 0.0
```

and code the point with context `210` (`hier`, `hier2`; = NC - 1) or `420`
(`varbound`; = NC - 2).

**Levels.** `s = 16, lvl = 0`; while `s >= 2`: `h = s/2`; three passes `p = 0, 1, 2`,
then `s = h, lvl += 1`. (So `h` = 8, 4, 2, 1 and `lvl` = 0..3.) For pass `p` the
statistics slot is `li = min(lvl, 6)*3 + p` and the visited points are (nested loops,
`t` outermost, `range(start, stop, step)` semantics):

| pass | t | y | x | interpolation axis |
|---|---|---|---|---|
| 0 (hour) | `h, h+s, ... < T` | `0, s, ... < Y` | `0, s, ... < X` | t |
| 1 (lat) | `0, h, 2h, ... < T` | `h, h+s, ... < Y` | `0, s, ... < X` | y |
| 2 (lon) | `0, h, ... < T` | `0, h, ... < Y` | `h, h+s, ... < X` | x |

Along the pass axis, with `u` the coordinate and `n` its size, the neighbours are
`b = x[.. u-h ..]` (always available),
`c = x[.. u+h ..]` if `has_c = u+h < n` else 0.0,
`a = x[.. u-3h ..]` if `has_a = u-3h >= 0` else 0.0,
`d = x[.. u+3h ..]` if `has_d = u+3h < n` else 0.0.
For pass 2 with `per`: `has_a = has_c = has_d = true` and the column indexes are taken
modulo `X` (Python modulo, non-negative).

```
interp(a, b, c, d):
  if has_c:
      lin = 0.5*(b + c)
      cub = (-a + 9.0*b + 9.0*c - d)/16.0     if has_a and has_d
          = (-a + 6.0*b + 3.0*c)/8.0          elif has_a
          = (3.0*b + 6.0*c - d)/8.0           elif has_d
          = lin                               else
  elif has_a: cub = 1.5*b - 0.5*a;  lin = b
  else:       cub = b;              lin = b
```

(Evaluate left to right: `((-a + 9.0*b) + 9.0*c) - d`.)

Roughness `g` and context:

```
g = (abs(b - c)*0.5 + abs(cub - lin)*2.0) / step     if has_c
  = abs(cub - lin) / step + 1.0                      otherwise
```

`step` here is always `2 * header eb` (also in `varbound`).

**`hier`**: running sums `errc[li]`, `errl[li]` start at 0.0.
`pred = cub if errc[li] <= errl[li] else lin`; context `c = li*10 + gb(g)`; after
coding, if the point is not masked: `errc[li] += abs(v - cub)`,
`errl[li] += abs(v - lin)`.

**`hier2` and `varbound`**: decayed errors `E[li][0..2]` all start at `1e-3`.
A continuity candidate exists when `p > 0` and `t >= h`: with `tp = t - h`, take the
same neighbours `a2, b2, c2, d2` at hour `tp` (same `has_*` flags, same wrap rule; the
unavailable ones are 0.0), `cub2 = interp(a2, b2, c2, d2).cub`, and
`tc = x[tp, y, x] + (cub - cub2)`.

```
w0 = 1.0/(E[li][0]*E[li][0]);  w1 = 1.0/(E[li][1]*E[li][1])
pred = w0*cub + w1*lin;  ws = w0 + w1
if continuity: w2 = 1.0/(E[li][2]*E[li][2]); pred += w2*tc; ws += w2
pred /= ws
if continuity: g = 0.5*g + abs(tc - cub)/step
c = li*10 + gb(g)
v = code_point(pred, c)
if not masked:
    E[li][0] = 0.98*E[li][0] + 0.02*abs(v - cub) + 1e-12
    E[li][1] = 0.98*E[li][1] + 0.02*abs(v - lin) + 1e-12
    if continuity: E[li][2] = 0.98*E[li][2] + 0.02*abs(v - tc) + 1e-12
```

`gb(g)` is the first `i` with `g < [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0][i]`,
else 9.

Every point of the array is visited exactly once (anchors plus the passes tile the
grid; points beyond the last full stride are reached through the `has_c = false`
branches). Masked points are filled with their (limit-snapped) prediction and feed later
predictions; they read no bits and do not update `errc/errl/E`.

## 10. Payload methods `ctx`, `ctx-2d`, `ctx3`

Not used by the published dataset; documented for completeness. Both visit
`t`, `y`, `x` in C order and use the causal neighbours of `(y, x)` in the same hour:

```
if y == 0 and x == 0: no neighbours
else:
  A = (y, x-1) if x > 0 else (y-1, x)
  if y > 0: B = (y-1, x); C = (y-1, x-1) if x > 0 else (y-1, x); D = (y-1, (x+1) % X)
  else:     B = C = D = A
```

`med(a, b, c)`: `mx = max(a,b)`, `mn = min(a,b)`; `mn` if `c >= mx`, `mx` if
`c <= mn`, else `a + b - c`.

### 10.1 `ctx` (integers)

Decodes integers `q`; the values are `float(q) * (2*eb)`. Six predictors (`K = 6`) for
`t > 0`, five for `t == 0`, over int64 `q`; `P = q[t-1,y,x]`, `A..D` the neighbours in
hour `t`, `dA = A - q[t-1, A]` etc. (all 0, and `A = B = C = D = P`, without
neighbours):

```
t > 0: p = [P, P+dA+dB-dC, P+med(dA,dB,dC), float(P) + 0.25*float(dA+dB+dB+dD),
            med(A,B,C), 2P - q[t-2,y,x] if t > 1 else P]
t = 0: (A..D = 0 without neighbours), nk = 5:
       p = [A, B, A+B-C, med(A,B,C), 0.5*float(A+D)]
```

`p` is a float64 array: the integer expressions are evaluated in int64 and converted.
`ctx3` uses the same five at `t == 0`.

Per-point float32 error arrays `ecur[k]`, `eprev[k]` (shape `(Y, X)`, zero-initialised,
swapped after every hour; `ecur` is not cleared on swap), int64 residual arrays `rcur`,
`rprev` likewise, int64 bias tables `bsum`, `bcnt` of size 44*3.

```
for k < nk:
    e = 0.0 (f64)
    if neighbours: e += float64( f32 sum ecur[k][A] + ecur[k][B] + ecur[k][C] + ecur[k][D] )
                      # the four-term sum is evaluated in float32, left to right
    if t > 0: e += float64(eprev[k][y,x])
    w = 1.0/((e + 0.3)*(e + 0.3)); sw += w; swp += w*p[k]; track pmin, pmax
pred0 = floor(swp/sw + 0.5)
act = |rcur[A]|+|rcur[B]|+|rcur[C]|+|rcur[D]| (if neighbours) + |rprev[y,x]| (if t > 0)
sl  = 0 if rcur[A] == 0 else (1 if rcur[A] > 0 else 2)      (0 without neighbours)
c   = abucket(act)*4 + sbucket(trunc(pmax - pmin + 0.5))
bc  = c*3 + sl
pred = pred0 + (floor(bsum[bc]/bcnt[bc] + 0.5) if bcnt[bc] > 0 else 0)
if masked: q = pred; rcur[y,x] = 0; ecur[k][y,x] = 0 for k < nk; next point
r = residual(c, s = sl);  q = pred + r
rcur[y,x] = r;  ecur[k][y,x] = float32(abs(float(q) - p[k])) for k < nk
bsum[bc] += q - pred0;  bcnt[bc] += 1
if bcnt[bc] >= 128: bsum[bc] //= 2; bcnt[bc] //= 2        (floor division)
```

`abucket(a)`: `a` if `a <= 2`, then 3 (<= 4), 4 (<= 7), 5 (<= 12), 6 (<= 20), 7 (<= 35),
8 (<= 60), 9 (<= 100), else 10. `sbucket(s)`: 0 if `s == 0`, 1 (<= 2), 2 (<= 6), else 3.

`ctx-2d`: the payload is `T` frames, each `u32 n` + `n` bytes of a `ctx` stream for
shape `(1, Y, X)` with that hour's mask; values `float(q) * (2*eb)`.

### 10.2 `ctx3` (floats)

As `ctx` but on float64 reconstructions `x`, with `step = 2*eb`, `inv = 1.0/step`,
`lo/hi` replaced by `max(lo, -1e308)` / `min(hi, 1e308)`:

* Without neighbours at `t == 0`, `A = B = C = D = 0.5*(lo + hi)` if
  `lo > -1e300 and hi < 1e300`, else `lo` if `lo > -1e300`, else 0.0. At `t > 0`,
  `A = B = C = D = P` and the `d*` are 0.0. Predictor formulas as in `ctx`, in float64.
* Weights `w = 1.0/((e + 0.05)*(e + 0.05))` (same float32 four-term sums).
* `pf0 = swp/sw`. Expected error: `ex = float64(f32 sum acur[A..D])` and `nn = 4.0` if
  neighbours; if `t > 0`: `ex += 2.0*float64(aprev[y,x])`, `nn += 2.0`;
  `ex = ex/nn if nn > 0 else 1.0`. (`acur/aprev` are float32 `(Y, X)` arrays, swapped
  per hour.)
* `c = bucket(ex)*4 + sb((pmax - pmin)*inv)`, `bc = c*3`;
  `bucket`: first `i` with `ex < [0.05, 0.1, 0.18, 0.3, 0.45, 0.7, 1.0, 1.5, 2.5, 4.5, 9.0][i]`
  else 11; `sb(s)`: 0 (< 0.25), 1 (< 0.75), 2 (< 2.0), else 3.
* `pred = pf0 + bsum[bc]/bcnt[bc]` if `bcnt[bc] > 0` (float64 tables of size 48*3);
  then snap to `lo`/`hi` exactly as in 9.1 (with the header `eb`).
* Masked: `x = pred`, `acur = 0`, `ecur[k] = 0`. Else `r = residual(c, s = 0)`,
  `v = clamp(pred + float(r)*step)`, `acur = float32(abs(v - pf0)*inv)`,
  `ecur[k] = float32(abs(v - p[k])*inv)`, `bsum[bc] += v - pf0`, `bcnt[bc] += 1.0`,
  and if `bcnt[bc] >= 64`: both are multiplied by 0.5.

## 11. Payload method `const`

Payload empty: every value is NaN, float32 bit pattern `0x7FC00000` (used when every
point is missing or an exception; the encoder then also writes the all-missing mask
`01`, which sets the same pattern).
Payload 8 bytes: one `f64` value `v`; every point is `v` (converted to float32 like any
payload output). No other payload length is valid.

## 12. Post-processing and the decoded-value digest

After the payload decoder (float64 array `x`):

1. `y = float32(x)` elementwise (round to nearest even, overflow to +-inf).
2. Limits: `lo32 = float32(lo)` (round to nearest even; a finite `lo` beyond the
   float32 range converts to an infinity) if `lo` is finite, else `-inf`; `hi32`
   likewise, else `+inf`. If either **float32** limit (`lo32` or `hi32`) is finite,
   `y = clip(y, lo32, hi32)` with NumPy's semantics, i.e. `min(max(y, lo32), hi32)`:
   `t = lo32 if y < lo32 else y; y = hi32 if t > hi32 else t` (NaN passes through).
   So with `lo = 1e300` (`lo32 = +inf`) and `hi = 1` every value becomes 1.0, while with
   `lo = 1e300` and `hi = +inf` both float32 limits are infinite and there is no clip.
   Python, Rust and C agree on all of these (`c/neve-decode/tests/spec_probe.py`).
   See section 16 on the "round inward" intent of `_limits32`.
3. Every masked point is set to NaN, bit pattern `0x7FC00000`.
4. Every exception (section 6) is written over its point.
5. Digest: BLAKE2b with digest_size 8 of the `T*Y*X` float32 values as little-endian
   bytes in C order, compared with the 8 header bytes.

The result is the tile: float32 `(T, Y, X)`, NaN where the source was missing.

## 13. Rain wrapper (`EWD1`)

```
offset  size  field
0       4     magic b"EWD1"
4       4     f32 c          per-tile value for wet cells that decode to 0
8       4     f32 dry_below  informational (cells <= dry_below were treated as dry; 0.0)
12      ...   an E5C1 blob (section 3) whose mask is the dry map
```

Decoding: decode the inner blob (with its digest check) to `y`; then for every point:
NaN (dry) becomes `+0.0`; otherwise, if `y == 0.0` (which includes -0.0), it becomes `c`;
other values are unchanged. `c` must be finite and non-negative (a rain amount);
decoders refuse a wrapper whose `c` is negative (including -0.0), infinite or NaN.
Readers tell the two blob kinds apart by the first four bytes. In the dataset the inner blob is `hier2` or `const`, with limits `lo = 0`,
`hi = +inf`, and a zstd or context-coded (`02`) mask. There is no digest of the final
rain values in the blob (the manifest's `decoded_sha256` covers them).

## 14. Tiers, profiles and limits

Requested bounds (`tiers.py`), tier 0 .. 4:

| variables | bounds |
|---|---|
| `t2m d2m skt sst` (K), `u10 v10 u100 v100 i10fg` (m/s), `tcwv` (kg/m2) | 1.0, 0.5, 0.1, 0.05, 0.01 |
| `msl sp` (Pa) | 100, 50, 10, 5, 1 |
| `tcc` (0-1) | 0.1, 0.05, 0.01, 0.005, 0.001 |
| `tp` (m) | 1e-3, 5e-4, 1e-4, 5e-5, 1e-5 |
| `sd` (m w.e.) | 1e-2, 5e-3, 1e-3, 1e-4, 1e-5 |
| `ssrd` (J/m2) | 36000, 18000, 3600, 1800, 360 |
| `cape` (J/kg) | 50, 20, 10, 5, 1 |
| `swh` (m) | 0.5, 0.2, 0.1, 0.05, 0.01 |

Profiles pick one tier per variable (`compact`: tier 0, except `tp sst sd swh` tier 2;
`standard`: tier 2, except `msl sp swh sd` tier 3, `sst` tier 4, `tp` tier 2; `fine`:
tier 4 everywhere). Files are per (variable, tier), so profiles share files.

Limits used by the builder: `lo = 0` for `tp sd tcc tcwv ssrd cape swh i10fg`, `hi = 1`
for `tcc`, otherwise infinite. Rain (`tp`) is stored with the `EWD1` wrapper, every
other variable as plain `E5C1` blobs with method `hier2` (or `const`). None of this is
needed to decode: everything a decoder needs is in the blobs.

## 15. Format history

The header's `format` string and the binary versions moved together:

| format | pack version | blob version | change |
|---|---|---|---|
| e5cm-1 | 1 | 1 | first builder (day-major packs) |
| e5cm-2 | 2 | 2 | tile-major packs with per-blob digests in the index |
| e5cm-3 | 2 | 3 | binary blob header, decoded-value digest, const / all-missing tiles |
| e5cm-4 | 2 | 3 | rain through the `EWD1` wet/dry wrapper |

Within e5cm-4 the optional header key `products` (section 2) marks ERA5T days in
provisional packs. It changes nothing for packs without it, so it is not a new format.

ERA5 uses pack version 2 with blob version 3. The current reader also
supports the experimental version 4 voxel map in section 7. It refuses
older versions. Whether any e5cm-1/2 files were published is
not recorded in the code **(inferred: no; the public dataset's files I checked are
e5cm-4)**.

## 16. Open questions and decoder pitfalls

* **`_limits32` does not round inward under NumPy 2.** `safe._limits32` intends to
  round a non-representable limit towards the inside (`nextafter`) when
  `float32(lo) < lo`, but the comparison is between a NumPy float32 and a Python float,
  which NumPy >= 2 (NEP 50) evaluates in float32, where it is never true. The decoder
  therefore clamps to `float32(lo)` rounded to nearest. Under NumPy 1.x the inward
  correction would apply and output could differ for limits that are not exactly
  representable in float32. Production limits (0, 1, +-inf) are exact, so the dataset is
  unaffected. This spec follows NumPy 2 (the version the dataset was built with).
* **Signed zero in the clip.** The clip formula in section 12 is what NumPy 2.5 does on
  arm64 (verified: `clip(-0.0, 0, 1)` gives `-0.0`). `-0.0` before the clip is not
  reachable from the payload decoders in practice **(inferred)**, so this only matters
  for hand-made blobs.
* **Malformed input.** Since neve 0.3 / neve-rs 0.2 the decoders refuse malformed input
  with an error, never a crash, panic or trap. All of them (Python, Rust, C,
  WebAssembly) refuse:
  * a range-coded payload (or `ctx-2d` frame) shorter than its 5 priming bytes;
  * a section whose declared length does not fit in the body, or a section count other
    than 4;
  * a zstd section that inflates beyond what its shape allows;
  * an `EWD1` correction `c` that is negative, infinite or NaN (section 13);
  * a `products` list of the wrong length or with values other than `era5`/`era5t`.

  The Rust, C and WebAssembly decoders also refuse, before allocating: an empty shape,
  a standalone blob of more than 2^28 values, an exception list that is not whole
  12-byte records or holds an index outside the tile, a bound map whose shape differs
  from the grid, and a pack whose `tiles`, `grid` or `hours_per_day` differ from the
  fixed values or whose index points outside the file. The Python reader assumes the
  fixed tiling and relies on the header/index checksum and each blob's CRC and digest.
  Encoder-written files never contain any of these, so decoded values are unchanged.
* **Float semantics.** numba compiles the decoders without fast-math, so no FMA
  contraction and no reassociation; float32 + float32 stays float32 (the four-term error
  sums in `ctx`/`ctx3`), while a float64 literal times a float32 gives float64. The
  decoded-value digest in every blob makes any deviation an error rather than silently
  different data.

## 17. Experimental array envelope (NVA1)

The Python array API stores one 2-D or 3-D grid. The envelope is separate from
ERA5 month packs. All integers use little-endian byte order.

| Offset | Type | Value |
|---|---|---|
| 0 | 4 bytes | ASCII `NVA1` |
| 4 | u8 | Original rank, 2 or 3 |
| 5 | u8 | 0 for a stack, 1 for slices, 2/3/4 for groups of 2/4/8 planes, 5/6/7 for up to 2/4/8 groups |
| 6 | 3 × u16 | T, Y, X. T is 1 for rank 2 |
| 12 | N × u32 | Byte length of each inner blob |
| 12 + 4N | bytes | N consecutive E5C1 blobs |
| last 4 bytes | u32 | CRC32 of all preceding bytes |

A stack has N = 1 with shape (T, Y, X). A sliced grid has N = T with shape
(1, Y, X) in each blob, ordered along the first axis. For rank 3, codes
2 through 4 store independent groups of G = 2, 4 or 8 consecutive planes
respectively. Codes 5 through 7 set G = ceil(T/K) with K = 2, 4 or 8.
In both cases N = ceil(T/G). Blob i (zero-based) starts at plane iG and
has shape (min(G, T − iG), Y, X), with no padding in the last group.
Earlier readers reject these optional layout codes. The default encoder
continues to use only codes 0 and 1. Reject unknown codes, grouped rank 2,
empty axes,
more than 2²⁸ values in the entire grid, inconsistent shapes, bad checksums,
truncation and trailing data. The encoder writes the selected layout, so
the decoder never needs to repeat a trial or know the selection heuristic.
The wrapper preserves rank and shape. It has no coordinate, unit or date metadata.
The existing per-blob limits, margins, digest and missing-value semantics apply.
The inner blobs use version 3 or the experimental version 4 from section 7.

## 18. Experimental relative array envelope (NVR1)

The Python array API supports a pointwise relative limit r with
0 < r < 1. The output must satisfy |y − x| ≤ r |x| at each finite
input, including zero. Missing samples stay NaN. All numeric fields
use little-endian byte order.

| Offset | Type | Value |
|---|---|---|
| 0 | 4 bytes | ASCII `NVR1` |
| 4 | u8 | 0 for positive logarithms, 1 for signed mode |
| 5 | f64 | Relative limit r |
| 13 | f64 | Log offset c, zero in positive mode |
| 21 | u16 | Number T of planes, 1 for rank 2 |
| 23 | T × 8 bytes | BLAKE2b-64 of each final plane in order |
| 23 + 8T | u32 | CRC32 of all preceding bytes |
| 27 + 8T | bytes | Exactly one complete NVA1 array with matching T |

The encoder uses z = ln(x) for strictly positive data. If any sample
is negative or zero, set c = 2 − ln(min |x|) over finite nonzero
samples, or zero if there are none. Map a nonzero value to
sign(x) (ln|x| + c) and zero to 0. The nonzero codes have magnitude
at least 2 before rounding. NaNs pass through both transforms. Reject
infinities and nonzero magnitudes outside the float32 range.

The inner absolute budget is ln(1 + r) less the maximum error in
casting the log grid from float64 to float32 and one float32 epsilon.
Reject nonpositive budgets. The encoder decodes the inner stream and
checks each final float32 sample against the original input before
returning any bytes. This includes subnormal values for which a fixed
relative rounding allowance may be inadequate.

On decode, use z directly in positive mode. In signed mode use
|z| − c as the exponent, restore the sign of z and set samples
with |z| < 1 to zero. Clip the exponent to the log range of positive
float32 values including subnormals before computing exp in float64
and rounding to float32. Preserve NaNs. Hash the resulting little-endian
float32 bytes in row-major order using canonical NumPy NaNs and
BLAKE2b with an eight-byte digest. Check each returned plane, even
for indexed reads. Differences in platform math that change those
bytes cause a digest error. The digest checks consistency, and cannot
prove a bound without the original input.

Reject invalid flags, r outside the open interval, c outside [−87, 106],
nonzero c in positive mode, empty or inconsistent counts, nested
relative wrappers, infinite log values, bad checksums and malformed
NVA1 data. The NVA1 checksum still covers the complete inner array.
