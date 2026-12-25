//! Tile blobs: the `E5C1` v3 container (neve/safe.py) and the `EWD1` rain wrapper
//! (neve/wetdry.py).

use crate::hash::{blake2b8_f32, crc32};
use crate::hier::{self, Rules};
use crate::{ctx, ctxmask, Error, Result};

pub const MAGIC: &[u8; 4] = b"E5C1";
pub const VERSION: u16 = 3;
pub const VOXEL_VERSION: u16 = 4;
pub const WETDRY_MAGIC: &[u8; 4] = b"EWD1";
pub const WETDRY2_MAGIC: &[u8; 4] = b"EWD2";

/// Payload methods, indexed by the header's method byte.
pub const METHODS: [&str; 8] = [
    "", "ctx", "ctx-2d", "ctx3", "hier", "hier2", "varbound", "const",
];

/// Fixed part of the body header: `<B3HdddB` = 32 bytes.
const HEAD_LEN: usize = 1 + 3 * 2 + 3 * 8 + 1;

#[derive(Clone, Debug)]
pub struct Header {
    pub method: u8,
    pub shape: (usize, usize, usize),
    pub eb: f64,
    pub lo: f64,
    pub hi: f64,
    pub rules: Vec<[f64; 3]>,
    pub digest: [u8; 8],
}

impl Header {
    pub fn method_name(&self) -> &'static str {
        METHODS.get(self.method as usize).copied().unwrap_or("?")
    }
}

/// The four sections of a v3 blob.
pub struct Sections<'a> {
    pub payload: &'a [u8],
    pub mask: &'a [u8],
    pub outliers: &'a [u8],
    pub ebmap: &'a [u8],
}

fn rd_u16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn rd_u32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
fn rd_f64(b: &[u8], i: usize) -> f64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[i..i + 8]);
    f64::from_le_bytes(a)
}

/// Largest blob this decoder decodes, in values (2^28, as the C decoder's default):
/// a standalone blob may declare up to 65535^3 values (FORMAT.md section 3); the
/// decoder refuses more than this before allocating anything.
pub const MAX_VALUES: usize = 1 << 28;

/// Range-coded payloads (every method but `const`) start with the 5 bytes the
/// decoder primes itself with; the encoder always writes at least that many.
pub const MIN_CODED_PAYLOAD: usize = 5;

/// T*Y*X of a blob shape: every dimension at least 1 (the encoder refuses empty
/// arrays), the product computed without overflow and at most [`MAX_VALUES`].
pub fn n_values(shape: (usize, usize, usize)) -> Result<usize> {
    let (tn, yn, xn) = shape;
    if tn == 0 || yn == 0 || xn == 0 {
        return Err(Error::Format(format!("blob shape {shape:?} is empty")));
    }
    tn.checked_mul(yn)
        .and_then(|v| v.checked_mul(xn))
        .filter(|&n| n <= MAX_VALUES)
        .ok_or_else(|| {
            Error::Format(format!(
                "blob shape {shape:?} exceeds the decoder's limit of {MAX_VALUES} values"
            ))
        })
}

/// A vector of n copies of v, or an error if the memory cannot be had (no abort:
/// WebAssembly traps on an aborted allocation).
pub(crate) fn alloc<T: Clone>(n: usize, v: T) -> Result<Vec<T>> {
    let mut a = Vec::new();
    a.try_reserve_exact(n)
        .map_err(|_| Error::Format(format!("cannot allocate {n} values")))?;
    a.resize(n, v);
    Ok(a)
}

/// Parse and CRC-check a blob. Returns its header and sections.
pub fn parse(blob: &[u8]) -> Result<(Header, Sections<'_>)> {
    if blob.len() < 10 || &blob[..4] != MAGIC {
        return Err(Error::Format("not a neve blob (magic E5C1)".into()));
    }
    let ver = rd_u16(blob, 4);
    if ver != VERSION && ver != VOXEL_VERSION {
        return Err(Error::Format(format!("unsupported blob version {ver}")));
    }
    let crc = rd_u32(blob, 6);
    let body = &blob[10..];
    if crc32(body) != crc {
        return Err(Error::Integrity(
            "checksum mismatch: blob is corrupt".into(),
        ));
    }
    if body.len() < HEAD_LEN {
        return Err(Error::Format("blob header truncated".into()));
    }
    let method = body[0];
    let shape = (
        rd_u16(body, 1) as usize,
        rd_u16(body, 3) as usize,
        rd_u16(body, 5) as usize,
    );
    let eb = rd_f64(body, 7);
    let lo = rd_f64(body, 15);
    let hi = rd_f64(body, 23);
    let nr = body[31] as usize;
    let mut i = HEAD_LEN;
    if body.len() < i + 24 * nr + 8 {
        return Err(Error::Format("blob rules/digest truncated".into()));
    }
    let rules = (0..nr)
        .map(|k| {
            [
                rd_f64(body, i + 24 * k),
                rd_f64(body, i + 24 * k + 8),
                rd_f64(body, i + 24 * k + 16),
            ]
        })
        .collect();
    i += 24 * nr;
    let mut digest = [0u8; 8];
    digest.copy_from_slice(&body[i..i + 8]);
    i += 8;
    let mut secs: Vec<&[u8]> = Vec::with_capacity(4);
    while i < body.len() {
        if i + 4 > body.len() {
            return Err(Error::Format("section length truncated".into()));
        }
        let n = rd_u32(body, i) as usize;
        let sec = (i + 4)
            .checked_add(n)
            .and_then(|e| body.get(i + 4..e))
            .ok_or_else(|| Error::Format("section truncated".into()))?;
        secs.push(sec);
        i += 4 + n;
    }
    if secs.len() != 4 {
        return Err(Error::Format(format!(
            "expected 4 sections, found {}",
            secs.len()
        )));
    }
    if method as usize >= METHODS.len() || method == 0 {
        return Err(Error::Format(format!("unknown method index {method}")));
    }
    if shape.0 == 0 || shape.1 == 0 || shape.2 == 0 {
        return Err(Error::Format(format!("blob shape {shape:?} is empty")));
    }
    if (ver == VOXEL_VERSION) != secs[3].starts_with(&[0, 0])
        || (ver == VOXEL_VERSION && METHODS[method as usize] != "varbound")
    {
        return Err(Error::Format(
            "inconsistent voxel map and blob version".into(),
        ));
    }
    let h = Header {
        method,
        shape,
        eb,
        lo,
        hi,
        rules,
        digest,
    };
    Ok((
        h,
        Sections {
            payload: secs[0],
            mask: secs[1],
            outliers: secs[2],
            ebmap: secs[3],
        },
    ))
}

fn too_big(cap: usize) -> Error {
    Error::Format(format!("zstd: decompressed size exceeds {cap} bytes"))
}

/// Every zstd frame of `b` (concatenated frames allowed, as pyzstd decompresses them),
/// at most `cap` bytes of output: a frame that would expand further is an error, found
/// without producing more than `cap + 1` bytes.
#[cfg(feature = "zstd-c")]
pub(crate) fn zstd_dec(b: &[u8], cap: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut d = zstd::stream::read::Decoder::with_buffer(b)
        .map_err(|e| Error::Format(format!("zstd: {e}")))?;
    let mut out = Vec::new();
    (&mut d)
        .take(cap as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|e| Error::Format(format!("zstd: {e}")))?;
    if out.len() > cap {
        return Err(too_big(cap));
    }
    Ok(out)
}

/// Pure-Rust zstd (feature `zstd-pure`, for WebAssembly): every frame of `b`, skippable
/// frames skipped, content checksums checked when the frame carries one.
/// At most `cap` bytes of output, checked block by block (a block is at most 128 KiB),
/// and no window larger than `cap` (at least 1 MiB) is allocated.
#[cfg(all(feature = "zstd-pure", not(feature = "zstd-c")))]
pub(crate) fn zstd_dec(b: &[u8], cap: usize) -> Result<Vec<u8>> {
    use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    let fmt = |e: &dyn std::fmt::Display| Error::Format(format!("zstd: {e}"));
    let mut input = b;
    let mut out = Vec::new();
    let mut dec = FrameDecoder::new();
    dec.set_max_window_size(cap.max(1 << 20) as u64);
    while !input.is_empty() {
        match dec.reset(&mut input) {
            Ok(()) => {}
            Err(FrameDecoderError::ReadFrameHeaderError(ReadFrameHeaderError::SkipFrame {
                length,
                ..
            })) => {
                input = input
                    .get(length as usize..)
                    .ok_or_else(|| Error::Format("zstd: truncated skippable frame".into()))?;
                continue;
            }
            Err(e) => return Err(fmt(&e)),
        }
        loop {
            let done = dec
                .decode_blocks(&mut input, BlockDecodingStrategy::UptoBlocks(1))
                .map_err(|e| fmt(&e))?;
            dec.collect_to_writer(&mut out).map_err(|e| fmt(&e))?;
            if out.len() > cap {
                return Err(too_big(cap));
            }
            if done {
                break;
            }
        }
        if !dec.is_finished() {
            return Err(Error::Format("zstd: truncated frame".into()));
        }
        dec.collect_to_writer(&mut out).map_err(|e| fmt(&e))?;
        if out.len() > cap {
            return Err(too_big(cap));
        }
        if let (Some(want), Some(got)) = (dec.get_checksum_from_data(), dec.get_calculated_checksum()) {
            if want != got {
                return Err(Error::Integrity("zstd: content checksum mismatch".into()));
            }
        }
    }
    Ok(out)
}

#[cfg(not(any(feature = "zstd-c", feature = "zstd-pure")))]
compile_error!("neve-decode needs a zstd backend: feature `zstd-c` (default) or `zstd-pure`");

/// Missing-value mask: b"" none, b"\x01" all, b"\x02" + ctxmask stream, else a zstd
/// frame of per-hour packbits rows XOR-ed with the previous row.
pub fn decode_mask(b: &[u8], shape: (usize, usize, usize)) -> Result<Vec<bool>> {
    let (tn, yn, xn) = shape;
    let n = n_values(shape)?;
    if b.is_empty() {
        return alloc(n, false);
    }
    if b == [1u8] {
        return alloc(n, true);
    }
    if b[0] == 2 {
        return ctxmask::decode(&b[1..], shape);
    }
    let per = yn * xn;
    let exact = tn * per.div_ceil(8);
    // rows may be longer than ceil(Y*X/8) bytes (only the first Y*X bits are read, as
    // in the Python decoder), but not without limit: 8x the exact size, as in C
    let mut pk = zstd_dec(b, 8 * exact + 4096)?;
    if pk.len() % tn != 0 {
        return Err(Error::Format(
            "mask: packed length does not split into hours".into(),
        ));
    }
    let row = pk.len() / tn;
    if row * 8 < per {
        return Err(Error::Format("mask: packed rows too short".into()));
    }
    for t in 1..tn {
        let (prev, cur) = pk.split_at_mut(t * row);
        let prev = &prev[(t - 1) * row..];
        for (c, p) in cur[..row].iter_mut().zip(prev) {
            *c ^= *p;
        }
    }
    let mut m = alloc(n, false)?;
    for t in 0..tn {
        let r = &pk[t * row..(t + 1) * row];
        let o = &mut m[t * per..(t + 1) * per];
        for (k, v) in o.iter_mut().enumerate() {
            *v = (r[k >> 3] >> (7 - (k & 7))) & 1 == 1;
        }
    }
    Ok(m)
}

/// Per-grid-point (v3) or per-voxel (v4, prefixed with u16 0, u16 T) bound map.
pub fn decode_ebmap(b: &[u8]) -> Result<Option<(usize, usize, Vec<f64>)>> {
    decode_ebmap_for(b, None)
}

/// [`decode_ebmap`], refusing a map whose shape does not match `grid` before decompressing it.
pub(crate) fn decode_ebmap_for(
    b: &[u8],
    grid: Option<(usize, usize, usize)>,
) -> Result<Option<(usize, usize, Vec<f64>)>> {
    if b.is_empty() {
        return Ok(None);
    }
    let volume = b.starts_with(&[0, 0]);
    let header = if volume { 9 } else { 5 };
    if b.len() < header {
        return Err(Error::Format("ebmap truncated".into()));
    }
    let (t, b) = if volume {
        (rd_u16(b, 2) as usize, &b[4..])
    } else {
        (1, b)
    };
    let y = rd_u16(b, 0) as usize;
    let x = rd_u16(b, 2) as usize;
    if grid.is_some_and(|g| (g.1, g.2) != (y, x) || (volume && g.0 != t)) {
        return Err(Error::Format("ebmap shape does not match the grid".into()));
    }
    let n = b[4] as usize;
    if b.len() < 5 + 8 * n {
        return Err(Error::Format("ebmap values truncated".into()));
    }
    let count = n_values((t, y, x))?;
    let vals: Vec<f64> = (0..n).map(|k| rd_f64(b, 5 + 8 * k)).collect();
    if volume && vals.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(Error::Format("invalid voxel bounds".into()));
    }
    let idx = zstd_dec(&b[5 + 8 * n..], count)?;
    if idx.len() != count {
        return Err(Error::Format(
            "ebmap index length does not match its shape".into(),
        ));
    }
    let mut out: Vec<f64> = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| Error::Format(format!("cannot allocate {count} values")))?;
    for &k in &idx {
        out.push(
            *vals
                .get(k as usize)
                .ok_or_else(|| Error::Format("ebmap index out of range".into()))?,
        );
    }
    Ok(Some((y, x, out)))
}

/// float32 limits as safe._limits32 computes them under NumPy >= 2: the "round inward"
/// correction there compares float32 with a Python float, which NEP 50 does in
/// float32, so it never fires; the limit is simply float32(lo) (nearest).
pub(crate) fn limits32(lo: f64, hi: f64) -> (f32, f32) {
    let lo32 = if lo.is_finite() {
        lo as f32
    } else {
        f32::NEG_INFINITY
    };
    let hi32 = if hi.is_finite() {
        hi as f32
    } else {
        f32::INFINITY
    };
    (lo32, hi32)
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Compare the decoded values with the digest the encoder stored (default true).
    pub check_digest: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { check_digest: true }
    }
}

/// Decode an `E5C1` blob to float32 values, (hour, lat, lon) row-major.
pub fn decode(blob: &[u8], opt: Options) -> Result<(Header, Vec<f32>)> {
    decode_shaped(blob, opt, None)
}

/// A range-coded payload (or `ctx-2d` frame) must hold the 5 priming bytes.
fn coded(p: &[u8]) -> Result<&[u8]> {
    if p.len() < MIN_CODED_PAYLOAD {
        return Err(Error::Format(format!(
            "range-coded payload of {} bytes, shorter than its {MIN_CODED_PAYLOAD} priming bytes",
            p.len()
        )));
    }
    Ok(p)
}

/// [`decode`]; with `expect`, a blob of another shape is refused before anything is
/// decoded or allocated (pack tiles, whose shape is known in advance).
pub fn decode_shaped(
    blob: &[u8],
    opt: Options,
    expect: Option<(usize, usize, usize)>,
) -> Result<(Header, Vec<f32>)> {
    let (h, s) = parse(blob)?;
    let shape = h.shape;
    if expect.is_some_and(|e| e != shape) {
        return Err(Error::Format(format!(
            "blob shape {shape:?}, expected {:?}",
            expect.unwrap_or_default()
        )));
    }
    let n = n_values(shape)?;
    let (tn, yn, xn) = shape;
    let mask = decode_mask(s.mask, shape)?;
    let name = h.method_name();
    let to32 = |x: &[f64]| -> Result<Vec<f32>> {
        let mut y = alloc(x.len(), 0f32)?;
        for (o, &v) in y.iter_mut().zip(x) {
            *o = v as f32;
        }
        Ok(y)
    };
    let mut y: Vec<f32> = match name {
        "const" => {
            let v = if s.payload.is_empty() {
                f64::NAN
            } else if s.payload.len() == 8 {
                rd_f64(s.payload, 0)
            } else {
                return Err(Error::Format("const payload must be 0 or 8 bytes".into()));
            };
            alloc(n, v as f32)?
        }
        "ctx" => {
            let q = ctx::decode_ints(coded(s.payload)?, shape, &mask)?;
            let st = 2.0 * h.eb;
            let mut y = alloc(n, 0f32)?;
            for (o, &v) in y.iter_mut().zip(&q) {
                *o = (v as f64 * st) as f32;
            }
            y
        }
        "ctx-2d" => {
            let st = 2.0 * h.eb;
            let mut out = alloc(n, 0f32)?;
            let mut i = 0usize;
            let per = yn * xn;
            for t in 0..tn {
                if s.payload.len() - i < 4 {
                    return Err(Error::Format("ctx-2d frame length truncated".into()));
                }
                let m = rd_u32(s.payload, i) as usize;
                let fr = (i + 4)
                    .checked_add(m)
                    .and_then(|e| s.payload.get(i + 4..e))
                    .ok_or_else(|| Error::Format("ctx-2d frame truncated".into()))?;
                let q = ctx::decode_ints(coded(fr)?, (1, yn, xn), &mask[t * per..(t + 1) * per])?;
                for (o, &v) in out[t * per..(t + 1) * per].iter_mut().zip(&q) {
                    *o = (v as f64 * st) as f32;
                }
                i += 4 + m;
            }
            out
        }
        "ctx3" => {
            let x = ctx::decode_ctx3(coded(s.payload)?, shape, &mask, h.eb, h.lo, h.hi)?;
            to32(&x)?
        }
        "hier" | "hier2" | "varbound" => {
            let payload = coded(s.payload)?;
            let mut x = alloc(n, 0f64)?;
            let none = Rules::default();
            match name {
                "hier" => {
                    hier::decode::<{ hier::HIER }>(
                        payload, shape, &mask, h.eb, h.lo, h.hi, &none, None, &mut x,
                    )?;
                }
                "hier2" => {
                    hier::decode::<{ hier::HIER2 }>(
                        payload, shape, &mask, h.eb, h.lo, h.hi, &none, None, &mut x,
                    )?;
                }
                _ => {
                    let rules = Rules {
                        lo: h.rules.iter().map(|r| r[0]).collect(),
                        hi: h.rules.iter().map(|r| r[1]).collect(),
                        eb: h.rules.iter().map(|r| r[2]).collect(),
                    };
                    // varbound._ebmap: min(map, eb) per cell or voxel, or eb everywhere
                    let em: Vec<f64> = match decode_ebmap_for(s.ebmap, Some(shape))? {
                        None => alloc(yn * xn, h.eb)?,
                        // np.minimum: NaN propagates
                        Some((_, _, v)) => v
                            .into_iter()
                            .map(|e| if e.is_nan() || e < h.eb { e } else { h.eb })
                            .collect(),
                    };
                    hier::decode::<{ hier::VARBOUND }>(
                        payload,
                        shape,
                        &mask,
                        h.eb,
                        h.lo,
                        h.hi,
                        &rules,
                        Some(&em),
                        &mut x,
                    )?;
                }
            }
            to32(&x)?
        }
        _ => return Err(Error::Format(format!("method {name:?} cannot be decoded"))),
    };
    let (lo32, hi32) = limits32(h.lo, h.hi);
    if lo32.is_finite() || hi32.is_finite() {
        // np.clip as observed (NumPy 2.5, arm64 and x86-64): NaN passes through and a
        // value equal to a limit keeps its own sign of zero
        for v in y.iter_mut() {
            let t = if *v < lo32 { lo32 } else { *v };
            *v = if t > hi32 { hi32 } else { t };
        }
    }
    let nan = f32::from_bits(0x7FC0_0000); // numpy's canonical float32 NaN
    if !s.mask.is_empty() {
        for (v, &m) in y.iter_mut().zip(&mask) {
            if m {
                *v = nan;
            }
        }
    }
    if !s.outliers.is_empty() {
        // at most one exception per value: 8 bytes of index delta + 4 of value
        let raw = zstd_dec(s.outliers, 12 * n)?;
        let k = raw.len() / 12;
        if raw.len() != 12 * k {
            return Err(Error::Format(
                "outlier list length is not a multiple of 12".into(),
            ));
        }
        let mut pos: i64 = 0;
        for j in 0..k {
            let mut a = [0u8; 8];
            a.copy_from_slice(&raw[8 * j..8 * j + 8]);
            pos = pos.wrapping_add(i64::from_le_bytes(a));
            let o = 8 * k + 4 * j;
            let v = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            if pos < 0 || pos as u64 >= n as u64 {
                return Err(Error::Format("outlier index out of range".into()));
            }
            y[pos as usize] = v;
        }
    }
    if opt.check_digest && blake2b8_f32(&y) != h.digest {
        return Err(Error::Integrity(
            "decoded values differ from what the encoder produced (decoder mismatch)".into(),
        ));
    }
    Ok((h, y))
}

/// The `EWD1` wrapper's per-tile correction c: the encoder writes a finite value with
/// the sign bit clear (0, or a rain amount in (0, eb]); anything else is refused, so a
/// standalone rain blob cannot decode to negative rain. (The wrapper itself carries no
/// checksum: a pack's index digest covers it, a standalone blob needs its own.)
pub fn wetdry_c(blob: &[u8]) -> Result<f32> {
    if blob.len() < 12 || &blob[..4] != WETDRY_MAGIC {
        return Err(Error::Format("not a wetdry blob (magic EWD1)".into()));
    }
    let c = f32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
    if !c.is_finite() || c.is_sign_negative() {
        return Err(Error::Format(format!(
            "wetdry correction {c} is not a finite non-negative value"
        )));
    }
    Ok(c)
}

/// Decode an `EWD1` rain blob: dry cells (missing in the inner blob) become 0, wet
/// cells that decode to exactly 0 become the stored per-tile value c.
pub fn decode_wetdry(blob: &[u8], opt: Options) -> Result<(Header, Vec<f32>)> {
    decode_wetdry_shaped(blob, opt, None)
}

fn decode_wetdry_shaped(
    blob: &[u8],
    opt: Options,
    expect: Option<(usize, usize, usize)>,
) -> Result<(Header, Vec<f32>)> {
    let c = wetdry_c(blob)?;
    let (h, mut y) = decode_shaped(&blob[12..], opt, expect)?;
    for v in y.iter_mut() {
        if v.is_nan() {
            *v = 0.0;
        } else if *v == 0.0 {
            *v = c;
        }
    }
    Ok((h, y))
}

/// Parse an `EWD2` NaN-aware exact-zero / wet-dry wrapper around any inner blob
/// (`E5C1`, `NVB1`, or `NVD1`). Returns `(c, dry_below, nan_mode, nan_bytes, inner)`.
pub(crate) fn parse_ewd2(blob: &[u8]) -> Result<(f32, f32, u8, &[u8], &[u8])> {
    if blob.len() < 17 || &blob[..4] != WETDRY2_MAGIC {
        return Err(Error::Format("not a wetdry v2 blob (magic EWD2)".into()));
    }
    let c = f32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
    if !c.is_finite() || c.is_sign_negative() {
        return Err(Error::Format(format!(
            "wetdry v2 correction {c} is not a finite non-negative value"
        )));
    }
    let dry_below = f32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]);
    if !dry_below.is_finite() || dry_below.is_sign_negative() {
        return Err(Error::Format(format!(
            "wetdry v2 dry_below {dry_below} is not a finite non-negative value"
        )));
    }
    let nan_mode = blob[12];
    if nan_mode > 2 {
        return Err(Error::Format(format!(
            "unsupported EWD2 nan_mode {nan_mode}"
        )));
    }
    let nan_len = rd_u32(blob, 13) as usize;
    if nan_mode == 0 && nan_len != 0 {
        return Err(Error::Format(
            "EWD2 nan_mode=0 must have nan_len=0".into(),
        ));
    }
    let end = 17usize
        .checked_add(nan_len)
        .filter(|&e| e <= blob.len())
        .ok_or_else(|| Error::Format("EWD2 nan mask truncated".into()))?;
    Ok((c, dry_below, nan_mode, &blob[17..end], &blob[end..]))
}

/// Apply the `EWD2` post-pass in place: inner NaN (dry|ocean) -> exact 0.0,
/// inner wet values that rounded to 0.0 -> `c`, then restore true ocean/missing NaNs.
pub(crate) fn apply_ewd2_post(
    y: &mut [f32],
    shape: (usize, usize, usize),
    c: f32,
    nan_mode: u8,
    nan_bytes: &[u8],
) -> Result<()> {
    for v in y.iter_mut() {
        if v.is_nan() {
            *v = 0.0;
        } else if *v == 0.0 {
            *v = c;
        }
    }
    let nan = f32::from_bits(0x7FC0_0000);
    match nan_mode {
        0 => {}
        1 => {
            let (tn, yn, xn) = shape;
            let plane = yn * xn;
            let m2 = decode_mask(nan_bytes, (1, yn, xn))?;
            for t in 0..tn {
                let base = t * plane;
                for i in 0..plane {
                    if m2[i] {
                        y[base + i] = nan;
                    }
                }
            }
        }
        2 => {
            let m3 = decode_mask(nan_bytes, shape)?;
            for (v, &m) in y.iter_mut().zip(&m3) {
                if m {
                    *v = nan;
                }
            }
        }
        _ => return Err(Error::Format(format!("invalid EWD2 nan_mode {nan_mode}"))),
    }
    Ok(())
}

fn decode_wetdry2_shaped(
    blob: &[u8],
    opt: Options,
    expect: Option<(usize, usize, usize)>,
) -> Result<(Header, Vec<f32>)> {
    let (c, _dry_below, nan_mode, nan_bytes, inner) = parse_ewd2(blob)?;
    let (h, mut y) = decode_shaped(inner, opt, expect)?;
    apply_ewd2_post(&mut y, h.shape, c, nan_mode, nan_bytes)?;
    Ok((h, y))
}

/// Decode either kind of tile blob, by its magic.
pub fn decode_any(blob: &[u8], opt: Options) -> Result<(Header, Vec<f32>)> {
    decode_any_shaped(blob, opt, None)
}

/// [`decode_any`]; with `expect`, a blob of another shape is refused before decoding.
pub fn decode_any_shaped(
    blob: &[u8],
    opt: Options,
    expect: Option<(usize, usize, usize)>,
) -> Result<(Header, Vec<f32>)> {
    if blob.len() >= 4 && &blob[..4] == WETDRY_MAGIC {
        decode_wetdry_shaped(blob, opt, expect)
    } else if blob.len() >= 4 && &blob[..4] == WETDRY2_MAGIC {
        decode_wetdry2_shaped(blob, opt, expect)
    } else {
        decode_shaped(blob, opt, expect)
    }
}

/// Header of either kind of blob without decoding (wetdry: of the inner blob).
pub fn peek_any(blob: &[u8]) -> Result<Header> {
    let inner = if blob.len() >= 4 && &blob[..4] == WETDRY_MAGIC {
        blob.get(12..).unwrap_or(&[])
    } else if blob.len() >= 4 && &blob[..4] == WETDRY2_MAGIC {
        parse_ewd2(blob)?.4
    } else {
        blob
    };
    Ok(parse(inner)?.0)
}
