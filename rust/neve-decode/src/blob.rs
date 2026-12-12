//! Tile blobs: the `E5C1` v3 container (neve/safe.py) and the `EWD1` rain wrapper
//! (neve/wetdry.py).

use crate::hash::{blake2b8_f32, crc32};
use crate::hier::{self, Rules};
use crate::{ctx, ctxmask, Error, Result};

pub const MAGIC: &[u8; 4] = b"E5C1";
pub const VERSION: u16 = 3;
pub const WETDRY_MAGIC: &[u8; 4] = b"EWD1";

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

/// Parse and CRC-check a blob. Returns its header and sections.
pub fn parse(blob: &[u8]) -> Result<(Header, Sections<'_>)> {
    if blob.len() < 10 || &blob[..4] != MAGIC {
        return Err(Error::Format("not a neve blob (magic E5C1)".into()));
    }
    let ver = rd_u16(blob, 4);
    if ver != VERSION {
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
        if i + 4 + n > body.len() {
            return Err(Error::Format("section truncated".into()));
        }
        secs.push(&body[i + 4..i + 4 + n]);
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

#[cfg(feature = "zstd-c")]
fn zstd_dec(b: &[u8]) -> Result<Vec<u8>> {
    zstd::stream::decode_all(b).map_err(|e| Error::Format(format!("zstd: {e}")))
}

/// Pure-Rust zstd (feature `zstd-pure`, for WebAssembly): every frame of `b`, skippable
/// frames skipped, content checksums checked when the frame carries one.
#[cfg(all(feature = "zstd-pure", not(feature = "zstd-c")))]
fn zstd_dec(b: &[u8]) -> Result<Vec<u8>> {
    use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    use std::io::Read;
    let fmt = |e: &dyn std::fmt::Display| Error::Format(format!("zstd: {e}"));
    let mut input = b;
    let mut out = Vec::new();
    let mut dec = FrameDecoder::new();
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
        dec.decode_blocks(&mut input, BlockDecodingStrategy::All)
            .map_err(|e| fmt(&e))?;
        if !dec.is_finished() {
            return Err(Error::Format("zstd: truncated frame".into()));
        }
        dec.read_to_end(&mut out).map_err(|e| fmt(&e))?;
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
    let n = tn * yn * xn;
    if b.is_empty() {
        return Ok(vec![false; n]);
    }
    if b == [1u8] {
        return Ok(vec![true; n]);
    }
    if b[0] == 2 {
        return ctxmask::decode(&b[1..], shape);
    }
    let mut pk = zstd_dec(b)?;
    if tn == 0 || pk.len() % tn != 0 {
        return Err(Error::Format(
            "mask: packed length does not split into hours".into(),
        ));
    }
    let row = pk.len() / tn;
    let per = yn * xn;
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
    let mut m = vec![false; n];
    for t in 0..tn {
        let r = &pk[t * row..(t + 1) * row];
        let o = &mut m[t * per..(t + 1) * per];
        for (k, v) in o.iter_mut().enumerate() {
            *v = (r[k >> 3] >> (7 - (k & 7))) & 1 == 1;
        }
    }
    Ok(m)
}

/// Per-grid-point bound map: <u16 Y, u16 X, u8 n, n x f64 values, zstd(u8 indexes)>.
pub fn decode_ebmap(b: &[u8]) -> Result<Option<(usize, usize, Vec<f64>)>> {
    if b.is_empty() {
        return Ok(None);
    }
    if b.len() < 5 {
        return Err(Error::Format("ebmap truncated".into()));
    }
    let y = rd_u16(b, 0) as usize;
    let x = rd_u16(b, 2) as usize;
    let n = b[4] as usize;
    if b.len() < 5 + 8 * n {
        return Err(Error::Format("ebmap values truncated".into()));
    }
    let vals: Vec<f64> = (0..n).map(|k| rd_f64(b, 5 + 8 * k)).collect();
    let idx = zstd_dec(&b[5 + 8 * n..])?;
    if idx.len() != y * x {
        return Err(Error::Format(
            "ebmap index length does not match its shape".into(),
        ));
    }
    let mut out = Vec::with_capacity(idx.len());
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
fn limits32(lo: f64, hi: f64) -> (f32, f32) {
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
    let (h, s) = parse(blob)?;
    let shape = h.shape;
    let (tn, yn, xn) = shape;
    let n = tn * yn * xn;
    let mask = decode_mask(s.mask, shape)?;
    let name = h.method_name();
    let mut y: Vec<f32> = match name {
        "const" => {
            let v = if s.payload.is_empty() {
                f64::NAN
            } else if s.payload.len() == 8 {
                rd_f64(s.payload, 0)
            } else {
                return Err(Error::Format("const payload must be 0 or 8 bytes".into()));
            };
            vec![v as f32; n]
        }
        "ctx" => {
            let q = ctx::decode_ints(s.payload, shape, &mask);
            let st = 2.0 * h.eb;
            q.iter().map(|&v| (v as f64 * st) as f32).collect()
        }
        "ctx-2d" => {
            let st = 2.0 * h.eb;
            let mut out = Vec::with_capacity(n);
            let mut i = 0usize;
            let per = yn * xn;
            for t in 0..tn {
                if i + 4 > s.payload.len() {
                    return Err(Error::Format("ctx-2d frame length truncated".into()));
                }
                let m = rd_u32(s.payload, i) as usize;
                let fr = s
                    .payload
                    .get(i + 4..i + 4 + m)
                    .ok_or_else(|| Error::Format("ctx-2d frame truncated".into()))?;
                let q = ctx::decode_ints(fr, (1, yn, xn), &mask[t * per..(t + 1) * per]);
                out.extend(q.iter().map(|&v| (v as f64 * st) as f32));
                i += 4 + m;
            }
            out
        }
        "ctx3" => {
            let x = ctx::decode_ctx3(s.payload, shape, &mask, h.eb, h.lo, h.hi);
            x.iter().map(|&v| v as f32).collect()
        }
        "hier" | "hier2" | "varbound" => {
            let mut x = vec![0f64; n];
            let none = Rules::default();
            match name {
                "hier" => {
                    hier::decode::<{ hier::HIER }>(
                        s.payload, shape, &mask, h.eb, h.lo, h.hi, &none, None, &mut x,
                    );
                }
                "hier2" => {
                    hier::decode::<{ hier::HIER2 }>(
                        s.payload, shape, &mask, h.eb, h.lo, h.hi, &none, None, &mut x,
                    );
                }
                _ => {
                    let rules = Rules {
                        lo: h.rules.iter().map(|r| r[0]).collect(),
                        hi: h.rules.iter().map(|r| r[1]).collect(),
                        eb: h.rules.iter().map(|r| r[2]).collect(),
                    };
                    // varbound._ebmap: min(map, eb) per (y, x), or eb everywhere
                    let em: Vec<f64> = match decode_ebmap(s.ebmap)? {
                        None => vec![h.eb; yn * xn],
                        Some((my, mx, v)) => {
                            if (my, mx) != (yn, xn) {
                                return Err(Error::Format(
                                    "ebmap shape does not match the grid".into(),
                                ));
                            }
                            // np.minimum: NaN propagates
                            v.into_iter()
                                .map(|e| if e.is_nan() || e < h.eb { e } else { h.eb })
                                .collect()
                        }
                    };
                    hier::decode::<{ hier::VARBOUND }>(
                        s.payload,
                        shape,
                        &mask,
                        h.eb,
                        h.lo,
                        h.hi,
                        &rules,
                        Some(&em),
                        &mut x,
                    );
                }
            }
            x.iter().map(|&v| v as f32).collect()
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
    for (v, &m) in y.iter_mut().zip(&mask) {
        if m {
            *v = nan;
        }
    }
    if !s.outliers.is_empty() {
        let raw = zstd_dec(s.outliers)?;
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
            if pos < 0 || pos as usize >= n {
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

/// Decode an `EWD1` rain blob: dry cells (missing in the inner blob) become 0, wet
/// cells that decode to exactly 0 become the stored per-tile value c.
pub fn decode_wetdry(blob: &[u8], opt: Options) -> Result<(Header, Vec<f32>)> {
    if blob.len() < 12 || &blob[..4] != WETDRY_MAGIC {
        return Err(Error::Format("not a wetdry blob (magic EWD1)".into()));
    }
    let c = f32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
    let (h, mut y) = decode(&blob[12..], opt)?;
    for v in y.iter_mut() {
        if v.is_nan() {
            *v = 0.0;
        } else if *v == 0.0 {
            *v = c;
        }
    }
    Ok((h, y))
}

/// Decode either kind of tile blob, by its magic.
pub fn decode_any(blob: &[u8], opt: Options) -> Result<(Header, Vec<f32>)> {
    if blob.len() >= 4 && &blob[..4] == WETDRY_MAGIC {
        decode_wetdry(blob, opt)
    } else {
        decode(blob, opt)
    }
}

/// Header of either kind of blob without decoding (wetdry: of the inner blob).
pub fn peek_any(blob: &[u8]) -> Result<Header> {
    let inner = if blob.len() >= 4 && &blob[..4] == WETDRY_MAGIC {
        blob.get(12..).unwrap_or(&[])
    } else {
        blob
    };
    Ok(parse(inner)?.0)
}
