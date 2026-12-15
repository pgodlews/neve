//! Progressive two-layer containers (`NVB1` base + `NVD1` detail) for `hier2`.
//!
//! Bit-identical to `neve.progressive`: `decode_base` decodes the exact coarse
//! lattice `(::stride, ::stride, ::stride)` and verifies its BLAKE2b digest;
//! `decode_full` resumes from the warm base state down to stride 1 and verifies
//! the full-resolution float32 digest.

use crate::blob::{
    apply_ewd2_post, decode_ebmap_for, decode_mask, limits32, n_values, parse_ewd2, zstd_dec,
    Options, METHODS, WETDRY2_MAGIC,
};
use crate::hash::{blake2b8_f32, crc32};
use crate::hier::{self, ProgressiveState, Rules};
use crate::{Error, Result};

pub const BASE_MAGIC: &[u8; 4] = b"NVB1";
pub const DETAIL_MAGIC: &[u8; 4] = b"NVD1";
pub const VERSION: u16 = 1;
pub const ADAPTIVE_VERSION: u16 = 2;
const BASE_HEAD_LEN: usize = 32; // B B 3H d d d

#[derive(Debug, Clone)]
pub struct BaseHeader {
    pub method: u8,
    pub stride: usize,
    pub shape: (usize, usize, usize),
    pub eb: f64,
    pub lo: f64,
    pub hi: f64,
    pub rules: Vec<[f64; 3]>,
    pub base_digest: [u8; 8],
}

impl BaseHeader {
    pub fn coarse_shape(&self) -> (usize, usize, usize) {
        let s = self.stride;
        (
            self.shape.0.div_ceil(s),
            self.shape.1.div_ceil(s),
            self.shape.2.div_ceil(s),
        )
    }
}

fn rd_u16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn rd_u32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
fn rd_f64(b: &[u8], i: usize) -> f64 {
    f64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

fn unpack_sections<'a>(body: &'a [u8], mut i: usize, expected: usize) -> Result<Vec<&'a [u8]>> {
    let mut secs = Vec::with_capacity(expected);
    while i < body.len() {
        if i + 4 > body.len() {
            return Err(Error::Format("progressive section length truncated".into()));
        }
        let n = rd_u32(body, i) as usize;
        let sec = (i + 4)
            .checked_add(n)
            .and_then(|e| body.get(i + 4..e))
            .ok_or_else(|| Error::Format("progressive section truncated".into()))?;
        secs.push(sec);
        i += 4 + n;
    }
    if secs.len() != expected {
        return Err(Error::Format(format!(
            "expected {expected} progressive sections, found {}",
            secs.len()
        )));
    }
    Ok(secs)
}

pub fn parse_base(blob: &[u8]) -> Result<(BaseHeader, [&[u8]; 4])> {
    if blob.len() < 10 || &blob[..4] != BASE_MAGIC {
        return Err(Error::Format("not an NVB1 progressive base blob".into()));
    }
    let ver = rd_u16(blob, 4);
    if ver != VERSION && ver != ADAPTIVE_VERSION {
        return Err(Error::Format(format!("unsupported NVB1 version {ver}")));
    }
    let crc = rd_u32(blob, 6);
    let body = &blob[10..];
    if crc32(body) != crc {
        return Err(Error::Integrity("checksum mismatch: NVB1 base blob is corrupt".into()));
    }
    if body.len() < BASE_HEAD_LEN + 8 {
        return Err(Error::Format("NVB1 header truncated".into()));
    }
    let method = body[0];
    let stride = body[1] as usize;
    let shape = (
        rd_u16(body, 2) as usize,
        rd_u16(body, 4) as usize,
        rd_u16(body, 6) as usize,
    );
    let eb = rd_f64(body, 8);
    let lo = rd_f64(body, 16);
    let hi = rd_f64(body, 24);
    if method as usize >= METHODS.len() {
        return Err(Error::Format(format!("unsupported NVB1 method index {method}")));
    }
    let mname = METHODS[method as usize];
    if ver == VERSION && !matches!(mname, "hier2" | "const") {
        return Err(Error::Format(format!("unsupported NVB1 v1 method {mname:?}")));
    }
    if ver == ADAPTIVE_VERSION && mname != "varbound" {
        return Err(Error::Format(format!("NVB1 v2 requires varbound, got {mname:?}")));
    }
    if !matches!(stride, 2 | 4 | 8) {
        return Err(Error::Format(format!("unsupported NVB1 stride {stride}")));
    }
    if shape.0 == 0 || shape.1 == 0 || shape.2 == 0 {
        return Err(Error::Format(format!("empty NVB1 shape {shape:?}")));
    }
    let mut i = BASE_HEAD_LEN;
    let mut rules = Vec::new();
    let secs = if ver == ADAPTIVE_VERSION {
        if i + 1 > body.len() {
            return Err(Error::Format("NVB1 v2 rule count truncated".into()));
        }
        let nr = body[i] as usize;
        i += 1;
        if body.len() < i + 24 * nr + 8 {
            return Err(Error::Format("NVB1 v2 rules/digest truncated".into()));
        }
        for k in 0..nr {
            rules.push([
                rd_f64(body, i + 24 * k),
                rd_f64(body, i + 24 * k + 8),
                rd_f64(body, i + 24 * k + 16),
            ]);
        }
        i += 24 * nr;
        let s = unpack_sections(body, i + 8, 4)?;
        [s[0], s[1], s[2], s[3]]
    } else {
        let s = unpack_sections(body, i + 8, 3)?;
        [s[0], s[1], s[2], &[] as &[u8]]
    };
    let mut base_digest = [0u8; 8];
    base_digest.copy_from_slice(&body[i..i + 8]);
    Ok((
        BaseHeader {
            method,
            stride,
            shape,
            eb,
            lo,
            hi,
            rules,
            base_digest,
        },
        secs,
    ))
}

pub fn parse_detail(blob: &[u8]) -> Result<([u8; 8], [&[u8]; 2])> {
    if blob.len() < 10 || &blob[..4] != DETAIL_MAGIC {
        return Err(Error::Format("not an NVD1 progressive detail blob".into()));
    }
    let ver = rd_u16(blob, 4);
    if ver != VERSION {
        return Err(Error::Format(format!("unsupported NVD1 version {ver}")));
    }
    let crc = rd_u32(blob, 6);
    let body = &blob[10..];
    if crc32(body) != crc {
        return Err(Error::Integrity("checksum mismatch: NVD1 detail blob is corrupt".into()));
    }
    if body.len() < 8 {
        return Err(Error::Format("NVD1 header truncated".into()));
    }
    let mut full_digest = [0u8; 8];
    full_digest.copy_from_slice(&body[..8]);
    let secs = unpack_sections(body, 8, 2)?;
    Ok((full_digest, [secs[0], secs[1]]))
}

fn finalize_f32(vals: &[f64], mask: &[bool], lo: f64, hi: f64, outliers: &[u8]) -> Result<Vec<f32>> {
    let n = vals.len();
    let mut y = Vec::new();
    y.try_reserve_exact(n)
        .map_err(|_| Error::Format(format!("cannot allocate {n} f32 values")))?;
    for &v in vals {
        y.push(v as f32);
    }
    let (lo32, hi32) = limits32(lo, hi);
    if lo32.is_finite() || hi32.is_finite() {
        for v in y.iter_mut() {
            let t = if *v < lo32 { lo32 } else { *v };
            *v = if t > hi32 { hi32 } else { t };
        }
    }
    let nan = f32::from_bits(0x7FC0_0000);
    for (v, &m) in y.iter_mut().zip(mask) {
        if m {
            *v = nan;
        }
    }
    if !outliers.is_empty() {
        let raw = zstd_dec(outliers, 12 * n)?;
        let k = raw.len() / 12;
        if raw.len() != 12 * k {
            return Err(Error::Format(
                "progressive outlier list length is not a multiple of 12".into(),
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
                return Err(Error::Format("progressive outlier index out of range".into()));
            }
            y[pos as usize] = v;
        }
    }
    Ok(y)
}

enum BaseState {
    Const(f64),
    Hier2(ProgressiveState),
}

fn decode_base_inner(
    base_blob: &[u8],
    opt: Options,
    expect: Option<(usize, usize, usize)>,
) -> Result<(BaseHeader, Vec<f32>, Vec<bool>, BaseState)> {
    let (h, [base_pay, mask_b, outl_c, eb_b]) = parse_base(base_blob)?;
    if let Some(exp) = expect {
        if h.shape != exp {
            return Err(Error::Format(format!(
                "NVB1 shape {:?} != expected {:?}",
                h.shape, exp
            )));
        }
    }
    let _ = n_values(h.shape)?;
    let mask = decode_mask(mask_b, h.shape)?;
    let (tn, yn, xn) = h.shape;
    let s = h.stride;
    let (ct, cy, cx) = h.coarse_shape();
    let cn = ct * cy * cx;
    let mut m_coarse = Vec::with_capacity(cn);
    for t in (0..tn).step_by(s) {
        for y in (0..yn).step_by(s) {
            for x in (0..xn).step_by(s) {
                m_coarse.push(mask[(t * yn + y) * xn + x]);
            }
        }
    }
    let mname = METHODS[h.method as usize];
    let (coarse_vals, state) = if mname == "const" {
        if base_pay.len() != 0 && base_pay.len() != 8 {
            return Err(Error::Format("const NVB1 payload must be 0 or 8 bytes".into()));
        }
        let v = if base_pay.is_empty() { f64::NAN } else { rd_f64(base_pay, 0) };
        (vec![v; cn], BaseState::Const(v))
    } else if mname == "varbound" {
        if base_pay.len() < 5 {
            return Err(Error::Format("NVB1 varbound range payload shorter than 5 priming bytes".into()));
        }
        let rules = Rules {
            lo: h.rules.iter().map(|r| r[0]).collect(),
            hi: h.rules.iter().map(|r| r[1]).collect(),
            eb: h.rules.iter().map(|r| r[2]).collect(),
        };
        let em: Vec<f64> = match decode_ebmap_for(eb_b, Some(h.shape))? {
            None => vec![h.eb; yn * xn],
            Some((_, _, v)) => v
                .into_iter()
                .map(|e| if e.is_nan() || e < h.eb { e } else { h.eb })
                .collect(),
        };
        let st = hier::decode_progressive_base_mode::<{ hier::VARBOUND }>(
            base_pay, h.shape, &mask, h.eb, h.lo, h.hi, rules, Some(em), s,
        )?;
        let mut cv = Vec::with_capacity(cn);
        for t in (0..tn).step_by(s) {
            for y in (0..yn).step_by(s) {
                for x in (0..xn).step_by(s) {
                    cv.push(st.x[(t * yn + y) * xn + x]);
                }
            }
        }
        (cv, BaseState::Hier2(st))
    } else {
        if base_pay.len() < 5 {
            return Err(Error::Format("NVB1 range payload shorter than 5 priming bytes".into()));
        }
        let st = hier::decode_progressive_base(base_pay, h.shape, &mask, h.eb, h.lo, h.hi, s)?;
        let mut cv = Vec::with_capacity(cn);
        for t in (0..tn).step_by(s) {
            for y in (0..yn).step_by(s) {
                for x in (0..xn).step_by(s) {
                    cv.push(st.x[(t * yn + y) * xn + x]);
                }
            }
        }
        (cv, BaseState::Hier2(st))
    };
    let y_coarse = finalize_f32(&coarse_vals, &m_coarse, h.lo, h.hi, outl_c)?;
    if opt.check_digest && blake2b8_f32(&y_coarse) != h.base_digest {
        return Err(Error::Integrity("NVB1 coarse preview digest mismatch".into()));
    }
    Ok((h, y_coarse, mask, state))
}

/// Decode only the coarse preview from an `NVB1` (or `EWD2`-wrapped `NVB1`) blob.
pub fn decode_base(base_blob: &[u8], opt: Options) -> Result<(BaseHeader, Vec<f32>)> {
    decode_base_shaped(base_blob, opt, None)
}

/// Decode full resolution from an `(NVB1, NVD1)` (or `EWD2`-wrapped) pair.
pub fn decode_full(
    base_blob: &[u8],
    detail_blob: &[u8],
    opt: Options,
) -> Result<(BaseHeader, Vec<f32>)> {
    decode_full_shaped(base_blob, detail_blob, opt, None)
}

pub(crate) fn decode_base_shaped(
    base_blob: &[u8],
    opt: Options,
    expect: Option<(usize, usize, usize)>,
) -> Result<(BaseHeader, Vec<f32>)> {
    if base_blob.len() >= 4 && &base_blob[..4] == WETDRY2_MAGIC {
        let (c, _dry_below, nan_mode, nan_bytes, inner) = parse_ewd2(base_blob)?;
        let (h, mut y, _, _) = decode_base_inner(inner, opt, expect)?;
        apply_ewd2_post(&mut y, h.coarse_shape(), c, nan_mode, nan_bytes)?;
        Ok((h, y))
    } else {
        let (h, y, _, _) = decode_base_inner(base_blob, opt, expect)?;
        Ok((h, y))
    }
}

pub(crate) fn decode_full_shaped(
    base_blob: &[u8],
    detail_blob: &[u8],
    opt: Options,
    expect: Option<(usize, usize, usize)>,
) -> Result<(BaseHeader, Vec<f32>)> {
    let base_ewd2 = base_blob.len() >= 4 && &base_blob[..4] == WETDRY2_MAGIC;
    let det_ewd2 = detail_blob.len() >= 4 && &detail_blob[..4] == WETDRY2_MAGIC;
    if base_ewd2 != det_ewd2 {
        return Err(Error::Format(
            "progressive base and detail must both use EWD2 or neither".into(),
        ));
    }
    let (inner_base, inner_det, ewd2_meta) = if base_ewd2 {
        let (_, _, _, _, ib) = parse_ewd2(base_blob)?;
        let (c, _dry_below, nan_mode, nan_bytes, id) = parse_ewd2(detail_blob)?;
        (ib, id, Some((c, nan_mode, nan_bytes)))
    } else {
        (base_blob, detail_blob, None)
    };
    let (h, _, mask, state) = decode_base_inner(inner_base, opt, expect)?;
    let (full_dig, [det_pay, outl_f]) = parse_detail(inner_det)?;
    let n = n_values(h.shape)?;
    let vals = match state {
        BaseState::Const(v) => vec![v; n],
        BaseState::Hier2(mut st) => {
            if det_pay.len() < 5 {
                return Err(Error::Format("NVD1 range payload shorter than 5 priming bytes".into()));
            }
            hier::decode_progressive_detail(det_pay, &mask, &mut st)?;
            st.x
        }
    };
    let mut y_full = finalize_f32(&vals, &mask, h.lo, h.hi, outl_f)?;
    if opt.check_digest && blake2b8_f32(&y_full) != full_dig {
        return Err(Error::Integrity("NVD1 full reconstruction digest mismatch".into()));
    }
    if let Some((c, nan_mode, nan_bytes)) = ewd2_meta {
        apply_ewd2_post(&mut y_full, h.shape, c, nan_mode, nan_bytes)?;
    }
    Ok((h, y_full))
}
