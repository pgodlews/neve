# Proposed corrections to FORMAT.md

From the clean-room C decoder (`c/neve-decode`), written from `FORMAT.md` alone. Each item
gives the section, the current text, the proposed text, and how the behaviour was
established. "Probe" means `tests/spec_probe.py`: a small month pack written from the
spec whose blob digests are computed under one reading; the Python reference
(`Pack.read`), the Rust decoder and the C decoder accept the pack only if they follow
that reading. Numbers refer to the findings list in `README.md`.

These corrections were applied to `FORMAT.md` on 2026-12-11.

---

## E1. Section 12, step 2: a finite limit outside the float32 range (finding 1)

Current:

> 2. Limits: `lo32 = float32(lo)` if `lo` is finite else -inf, `hi32` likewise. If either
>    is finite, `y = clip(y, lo32, hi32)` with NumPy's semantics:

Proposed:

> 2. Limits: `lo32 = float32(lo)` (round to nearest even; a finite `lo` beyond the
>    float32 range converts to an infinity) if `lo` is finite, else `-inf`; `hi32`
>    likewise, else `+inf`. If either **float32** limit (`lo32` or `hi32`) is finite,
>    `y = clip(y, lo32, hi32)` with NumPy's semantics, i.e. `min(max(y, lo32), hi32)`
>    (so with `lo32 = +inf` and a finite `hi32` every value becomes `hi32`); if both
>    are infinite there is no clip:

Why: "if either is finite" can be read of the double limits or of their float32
values; only the second is right. Read of the doubles, `lo = 1e300` clips every value
to `+inf`. Probes: a const tile of 5.0 with `lo = 1e300` (and `hi = +inf`) is accepted
by Python and Rust only with the digest of 5.0 (no clip); the same for `hi = -1e300`. A
`lo` just above `FLT_MAX` that rounds to `FLT_MAX` does clip (to `FLT_MAX`) in all
three. Mixed limits: const 0.0 with `lo = 1e300, hi = 1` decodes to 1.0, and const 5.0
with `lo = -1, hi = -1e300` to `-inf`, in Python and Rust. (An earlier version of this
erratum proposed treating an overflowing limit as no limit, `lo32 = -inf`; that
disagrees with the reference in the mixed case and the C decoder followed it until the
2026-12 review.) Production limits (0, 1, +-inf) are unaffected.

## E2. Section 4, zstd variant: row length (finding 2)

Current:

> zstd variant: decompress (level 19 when written; any zstd decoder works). The result
> is `T` rows of equal length `n_row = len / T` bytes.

Proposed:

> zstd variant: decompress (level 19 when written; any zstd decoder works). The result
> is `T` rows of equal length `n_row = len / T` bytes (`len` a multiple of `T`, and
> `n_row >= ceil(Y*X/8)` **(inferred)**). The encoder writes `n_row = ceil(Y*X/8)`;
> decoders use only the first `Y*X` bits of each restored row and ignore the rest.

Why: the current text derives `n_row` from the length but then describes each row as
padded to exactly `ceil(Y*X/8)` bytes, so it is unclear whether longer rows are an error.
Probe: rows one byte longer than `ceil(Y*X/8)` are accepted by Python and Rust (the first
`Y*X` bits are used). The C decoder refused them until it was changed to match.

## E3. Sections 4, 6, 7: "a zstd frame" (finding 3)

Add to the conventions at the top:

> * "A zstd frame" (mask, exceptions, bound map) means standard zstd data: one or more
>   concatenated frames, decompressed and joined, with or without the content size in
>   the frame header. Bytes that do not form a frame (for example trailing garbage) are
>   an error.

Why: probe. Two concatenated frames and a frame without a declared content size are
accepted by Python and Rust; three bytes after the frame are refused by both ("Unknown
frame descriptor"). The C decoder first accepted exactly one frame and refused the
two-frame form.

## E4. Sections 9 and 10.2: header bounds are not validated (finding 4)

After "Before use the limits are replaced by `lo = max(lo, -1e308)` and
`hi = min(hi, 1e308)`", add:

> `max`/`min` are Python's builtins: they return the first argument unless the second
> compares greater (smaller), so a NaN limit stays NaN. The decoder does not validate
> `eb`, `lo` or `hi`; a NaN limit fails every comparison and acts as no limit (section
> 12 then treats it as -inf/+inf). The encoder never writes NaN.

Why: a mutated fixture blob with `hi = NaN` (CRC recomputed) passes its digest in the
Rust decoder; the C decoder first refused NaN limits as malformed. The spec did not say
whether such headers are valid.

## E5. Section 10.1: the `t == 0` predictor list (finding 5)

Current:

> ```
> t = 0: (A..D = 0 without neighbours)
>        p = [A, B, A+B-C, med(A,B,C), 0.5*float(A+D), A]
> ```

Proposed:

> ```
> t = 0: (A..D = 0 without neighbours), nk = 5:
>        p = [A, B, A+B-C, med(A,B,C), 0.5*float(A+D)]
> ```
>
> `p` is a float64 array: the integer expressions are evaluated in int64 and converted.
> `ctx3` uses the same five at `t == 0`.

Why: the text says five predictors at `t == 0` but lists six. Using six changes 13 of
the 47 fixtures (all `ctx` and `ctx3` ones); using five reproduces all of them.

## E6. Section 11: NaN bit pattern of an empty `const` payload (finding 6)

Current:

> Payload empty: every value is NaN (used when every point is missing or an exception).

Proposed:

> Payload empty: every value is NaN, float32 bit pattern `0x7FC00000` (used when every
> point is missing or an exception; the encoder then also writes the all-missing mask
> `01`, which sets the same pattern).

Why: probe with an empty payload and mask "none": Python, Rust and C accept the digest
of `0x7FC00000` and refuse `0xFFC00000`. The spec fixed the pattern only for masked
points (section 12 step 3) and the manifest digest.

## E7. Section 2, index digest: "key" is data, not the BLAKE2b key (finding 7)

Current:

> interpreted as a signed little-endian integer, of `key + blob`, where `key` is the
> UTF-8 of Python `json.dumps([var, tier, date, t])`

Proposed:

> interpreted as a signed little-endian integer, of the bytes `key + blob` (the
> concatenation; BLAKE2b is used unkeyed, `key` is not BLAKE2b's key parameter), where
> `key` is the UTF-8 of Python `json.dumps([var, tier, date, t])`

Why: BLAKE2b has a key parameter, so the word "key" next to it invites keyed hashing.
The concatenation reading matches every index digest in the test packs.

## E8. Section 8: exponent 63 (finding 8)

After the residual pseudocode, add:

> With `k = 63` the magnitude `m` is at least 2^63 and does not fit in int64. Valid
> streams never reach it (it needs a residual of 2^63 steps); a decoder may treat it
> as corrupt input. The C decoder wraps modulo 2^64, like int64 arithmetic in the
> reference, and then fails the digest check.

## E9. Section 3: shapes and resource limits (finding 9)

After "The fixed part is ... = 32 bytes.", add:

> `T`, `Y` and `X` are at least 1 (the encoder refuses empty arrays). In a pack every
> blob's shape is known in advance (`hours_per_day`, tile rows, tile columns), so a
> reader can check the header before decoding rather than after. A standalone blob may
> declare up to 65535^3 values; decoders should apply their own size limit before
> allocating.

---

## Statements confirmed (no change needed)

* Section 16, signed zero: `clip(-0.0, 0, 1)` keeps `-0.0`. Probe: Python, Rust and C
  accept only the `-0.0` digest.
* Section 2: a header with only `dates`, `n_days`, `hours_per_day`, `index_bytes`, `var`
  and `tier` is read by all three.
* Section 1: `content_sha256` as described (sorted tuples, default `json.dumps`
  separators) matches every manifest tested; so does `encoded_sha256`.
