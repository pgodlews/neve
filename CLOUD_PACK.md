# Névé Generic Cloud Pack (`NVPK` v1), byte by byte

`NVPK` generalizes Névé's ERA5 month pack (`E5CM`, see [FORMAT.md](FORMAT.md)) to
arbitrary 2-D and 3-D scientific grids with any chunk shape, pick-and-mix error
guarantees (`abs`, `rel`, `adaptive` rules / 2-D or 3-D `ebmap`, native NaN masks)
and network-first HTTP Range retrieval over S3, R2, GCS, Hugging Face or plain HTTP.

Conventions: all integers and floats are **little-endian**. Arrays are C-order
(row-major). 2-D arrays of shape `(Y, X)` are stored logically as `(1, Y, X)`
with `rank = 2` in the header.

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
46+L      B      index       = chunk table, N_chunks × 24 bytes
46+L+B    ...    blobs       = contiguous E5C1 (v3 or v4) chunk blobs
```

There is **no trailing whole-file checksum**. Integrity of partial HTTP Range
reads is enforced per chunk by:
1. `sha256` in the 46-byte preamble over the entire header + index table.
2. Each index entry's 64-bit position-bound BLAKE2b digest.
3. Each chunk blob's own `E5C1` CRC32 and 64-bit decoded-value BLAKE2b digest.

Opening a remote pack issues **one HTTP Range GET** of `HEAD_READ = 192 KiB`
(covering up to ~8,000 chunks in a single round trip). If `46 + L + B > 192 KiB`,
the reader fetches only the remaining header/index bytes in one additional GET.

---

## 2. Header JSON (`46 .. 46+L`)

Encoded with `json.dumps(header, separators=(",", ":"), sort_keys=True)` as UTF-8.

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
| `dtype` | `"float32"` | Delivered output dtype |
| `codec` | `"hier2"` or `"varbound"` | Primary chunk codec |
| `bound` | object | Error guarantee specification (section 5) |
| `attrs` | object | Optional user metadata (units, variable, coordinates, provenance) |

---

## 3. Chunk index (`46+L .. 46+L+B`)

`N_chunks = nt * ny * nx` entries, stored in **logical row-major chunk coordinate
order `(it, iy, ix)`**, 24 bytes per entry (`<QQq`):

| Field | Type | Meaning |
|---|---|---|
| `offset` | `u64` | Byte offset of the blob relative to `data0 = 46 + L + B` |
| `length` | `u64` | Blob length in bytes (`0` denotes a sparse all-NaN chunk with zero stored payload bytes) |
| `digest` | `i64` | Signed little-endian 64-bit BLAKE2b (`digest_size = 8`) over `tag + blob` (`0` when `length == 0`) |

Where `tag` is the 29-byte little-endian prefix:

```text
b"NVPK1" || u32(T) || u32(Y) || u32(X) || u32(it) || u32(iy) || u32(ix)
```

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
3. **`"morton"`** — sorted by 3-D Z-order (bit-interleaved `(it, iy, ix)`).
   Provides balanced byte-range locality for arbitrary 3-D sub-cube queries
   `(t0:t1, y0:y1, x0:x1)`.

Readers coalesce adjacent or nearby byte ranges within `MERGE_GAP = 32 KiB`
up to `MAX_REQUEST = 16 MiB` and fetch independent remote ranges concurrently
(with `cache_type="none"` so `fsspec` never performs unwanted read-ahead).

---

## 5. Error-bound modes (`header["bound"]`)

Every chunk is a standard self-contained `E5C1` blob (v3 for uniform / 2-D
`ebmap` / `rules`; v4 for 3-D voxel `ebmap` with `<u16 0, u16 T, u16 Y, u16 X>`
prefix).

- **`mode = "abs"`:** Uniform absolute bound `eb`, optional physical limits `lo`, `hi`.
- **`mode = "adaptive"`:** Base `eb` tightened by value-interval `rules` and/or
  a 2-D `(Y, X)` or 3-D `(T, Y, X)` `ebmap` (stored per chunk inside `E5C1`;
  per-chunk maps constant along axis 0 automatically collapse to 2-D v3).
- **`mode = "rel"`:** Pointwise relative bound `|y - x| <= rtol * |x|`, preserving
  exact zeros and NaNs. Values are transformed to log space with parameters
  `signed` (bool) and `log_offset` (float64) stored in `bound`, encoded as
  deterministic `E5C1` blobs, and verified against `|y - x| <= rtol * |x|` at
  encode time. Because chunk integrity binds to the deterministic pre-`exp`
  `E5C1` reconstruction rather than platform `libm` output, files remain portable
  across OS/CPU/NumPy versions.

---

## 6. Two-band progressive mode (`header["progressive"]`)

When written with `progressive = stride` (`stride` in `{2, 4, 8}`), each chunk
splits `hier2` at lattice stride `s` with warm predictor and probability state
carried seamlessly across the split (~5 bytes overhead per chunk):

- **Header:** adds `"progressive": {"stride": s}`. Non-full chunk dimensions
  must be multiples of `s` so local `(::s, ::s, ::s)` aligns seamlessly with the
  global `(::s, ::s, ::s)` preview lattice.
- **Index (`48` bytes per chunk, `<QQqQQq`):**
  `(base_offset, base_length, base_digest, detail_offset, detail_length, detail_digest)`
  in logical `(it, iy, ix)` order. Band digest prefixes are `b"NVPKB"` and `b"NVPKD"`.
- **Two contiguous physical bands on disk:**
  `[ ALL NVB1 base blobs in order ] || [ ALL NVD1 detail blobs in order ]`.
  Reading the coarse preview of the entire archive is **one HTTP Range GET**
  covering only the base band; zooming into any sub-cube reuses cached base
  blobs and downloads **only the touched `NVD1` detail blobs**.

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

### `NVD1` (Detail blob)
```text
0..4    b"NVD1"
4..6    u16 version = 1
6..10   u32 CRC32(body)
body:   full_digest (8B BLAKE2b of full decoded float32 chunk)
        || 2 length-prefixed (<u32>) sections: [detail_payload, full_exceptions]
```
