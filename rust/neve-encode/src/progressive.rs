//! Progressive two-layer encoder (`NVB1` v1 base + `NVD1` v1 detail) for `hier2`,
//! byte-identical to `neve.progressive.compress_progressive` for float32 inputs
//! without rules or a bound map.

use neve_decode::blob::{Options as DecOptions, METHODS};
use neve_decode::hash::{blake2b8_f32, crc32};
use neve_decode::hier;
use neve_decode::progressive::{self as dec_prog, BASE_MAGIC, DETAIL_MAGIC, VERSION};

use crate::safe::{const_value, limits32, mask_enc, outliers, spacing32, MaskCoder};
use crate::{Error, Result};

const LIM: f64 = 1_099_511_627_776.0; // 2 ** 40
const NAN32: f32 = f32::from_bits(0x7FC0_0000);

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub coarse_stride: usize,
    pub lo: f64,
    pub hi: f64,
    pub strict: bool,
    pub allow_const: bool,
    pub mask_coder: MaskCoder,
    pub verify: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            coarse_stride: 4,
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            strict: true,
            allow_const: true,
            mask_coder: MaskCoder::Zstd,
            verify: true,
        }
    }
}

fn pack_base(
    method: u8,
    stride: usize,
    shape: (usize, usize, usize),
    eb: f64,
    lo: f64,
    hi: f64,
    dig: &[u8; 8],
    secs: [&[u8]; 3],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(64 + secs.iter().map(|s| s.len() + 4).sum::<usize>());
    body.push(method);
    body.push(stride as u8);
    for d in [shape.0, shape.1, shape.2] {
        body.extend_from_slice(&(d as u16).to_le_bytes());
    }
    for v in [eb, lo, hi] {
        body.extend_from_slice(&v.to_le_bytes());
    }
    body.extend_from_slice(dig);
    for s in secs {
        body.extend_from_slice(&(s.len() as u32).to_le_bytes());
        body.extend_from_slice(s);
    }
    let mut out = Vec::with_capacity(10 + body.len());
    out.extend_from_slice(BASE_MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&crc32(&body).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn pack_detail(dig: &[u8; 8], secs: [&[u8]; 2]) -> Vec<u8> {
    let mut body = Vec::with_capacity(32 + secs.iter().map(|s| s.len() + 4).sum::<usize>());
    body.extend_from_slice(dig);
    for s in secs {
        body.extend_from_slice(&(s.len() as u32).to_le_bytes());
        body.extend_from_slice(s);
    }
    let mut out = Vec::with_capacity(10 + body.len());
    out.extend_from_slice(DETAIL_MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&crc32(&body).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn finalize_slice(w: &[f64], mask: &[bool], lo: f64, hi: f64, oi: &[usize], x_src: &[f32]) -> Vec<f32> {
    let (lo32, hi32) = limits32(lo, hi);
    let clip = lo32.is_finite() || hi32.is_finite();
    let mut y: Vec<f32> = w
        .iter()
        .zip(mask)
        .map(|(&v, &m)| {
            if m {
                NAN32
            } else {
                let mut f = v as f32;
                if clip {
                    if f < lo32 {
                        f = lo32;
                    }
                    if f > hi32 {
                        f = hi32;
                    }
                }
                f
            }
        })
        .collect();
    for &i in oi {
        y[i] = x_src[i];
    }
    y
}

/// Compress a float32 `(T, Y, X)` chunk into `(base_blob, detail_blob, coarse_f32, full_f32)`.
pub fn compress_progressive(
    x: &[f32],
    shape: (usize, usize, usize),
    eb: f64,
    o: &Options,
) -> Result<(Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>)> {
    let (tn, yn, xn) = shape;
    let n = tn * yn * xn;
    if !matches!(o.coarse_stride, 2 | 4 | 8) {
        return Err(Error::Refused(format!(
            "coarse_stride must be 2, 4 or 8, got {}",
            o.coarse_stride
        )));
    }
    if x.len() != n {
        return Err(Error::Refused(format!("{} values for shape {shape:?}", x.len())));
    }
    if n == 0 {
        return Err(Error::Refused(format!("empty array {shape:?}")));
    }
    if tn > 65535 || yn > 65535 || xn > 65535 {
        return Err(Error::Refused(format!("shape {shape:?} does not fit header")));
    }
    if !(eb.is_finite() && eb > 0.0) {
        return Err(Error::Refused(format!("bound must be finite and positive, got {eb}")));
    }

    const VALID: u8 = 0;
    const NAN: u8 = 1;
    const OUT: u8 = 2;
    let mut st = vec![VALID; n];
    let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut nv = 0usize;
    for i in 0..n {
        let v = x[i] as f64;
        if v.is_nan() {
            st[i] = NAN;
        } else if !v.is_finite() || v.abs() > LIM * eb {
            st[i] = OUT;
        } else {
            nv += 1;
            mn = mn.min(v);
            mx = mx.max(v);
        }
    }
    let vmax = if nv > 0 { mn.abs().max(mx.abs()) } else { 0.0 };
    let half_src = 0.5 * spacing32(vmax as f32) as f64;
    if half_src >= 0.5 * eb {
        return Err(Error::Refused(format!(
            "bound {eb} is finer than float32 can hold at magnitude {vmax}"
        )));
    }
    let mut half = 0.5 * spacing32((vmax + eb).min(3.0e38) as f32) as f64;
    if half >= 0.5 * eb {
        half = half_src;
    }
    let margin = if o.strict { half * 1.001 + 1e-300 } else { 0.0 };
    let eb_e = eb - margin;
    let (mut lo_e, mut hi_e) = (o.lo, o.hi);
    let (a, b) = (o.lo - eb + margin, o.hi + eb - margin);
    if nv > 0 && (mn < a || mx > b) {
        (mn, mx, nv) = (f64::INFINITY, f64::NEG_INFINITY, 0);
        for i in 0..n {
            if st[i] == VALID {
                let v = x[i] as f64;
                if v < a || v > b {
                    st[i] = OUT;
                } else {
                    nv += 1;
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
        }
    }
    if nv > 0 {
        if lo_e < mn - eb {
            lo_e = f64::NEG_INFINITY;
        }
        if hi_e > mx + eb {
            hi_e = f64::INFINITY;
        }
    }

    let m_all: Vec<bool> = st.iter().map(|&s| s != VALID).collect();
    let mut w: Vec<f64> = x
        .iter()
        .zip(&m_all)
        .map(|(&v, &m)| if m { 0.0 } else { v as f64 })
        .collect();

    let method_hier2 = METHODS.iter().position(|&m| m == "hier2").unwrap() as u8;
    let method_const = METHODS.iter().position(|&m| m == "const").unwrap() as u8;

    let cv = if o.allow_const && nv > 0 {
        const_value(mn, mx, lo_e, hi_e, eb_e)
    } else {
        None
    };

    let (method, base_pay, det_pay) = if nv == 0 {
        w.fill(f64::NAN);
        (method_const, Vec::new(), Vec::new())
    } else if let Some(c) = cv {
        w.fill(c);
        (method_const, c.to_le_bytes().to_vec(), Vec::new())
    } else {
        let (bp, dp) = hier::encode_progressive(shape, &m_all, eb_e, lo_e, hi_e, o.coarse_stride, &mut w)
            .map_err(|e| Error::Broken(e.to_string()))?;
        (method_hier2, bp, dp)
    };

    let mask_b = mask_enc(&m_all, shape, o.mask_coder);
    let stride = o.coarse_stride;
    let ct = tn.div_ceil(stride);
    let cy = yn.div_ceil(stride);
    let cx = xn.div_ceil(stride);
    let cn = ct * cy * cx;

    let mut x_coarse = Vec::with_capacity(cn);
    let mut w_coarse = Vec::with_capacity(cn);
    let mut m_coarse = Vec::with_capacity(cn);
    let mut st_coarse = Vec::with_capacity(cn);
    for t in (0..tn).step_by(stride) {
        for y in (0..yn).step_by(stride) {
            for xx in (0..xn).step_by(stride) {
                let idx = (t * yn + y) * xn + xx;
                x_coarse.push(x[idx]);
                w_coarse.push(w[idx]);
                m_coarse.push(m_all[idx]);
                st_coarse.push(st[idx]);
            }
        }
    }

    let mut oi_full: Vec<usize> = (0..n).filter(|&i| st[i] == OUT).collect();
    let mut oi_coarse: Vec<usize> = (0..cn).filter(|&i| st_coarse[i] == OUT).collect();

    let mut y_full = finalize_slice(&w, &m_all, lo_e, hi_e, &oi_full, x);
    let mut y_coarse = finalize_slice(&w_coarse, &m_coarse, lo_e, hi_e, &oi_coarse, &x_coarse);

    if o.strict {
        let mut patched = false;
        for i in 0..n {
            if st[i] == VALID && ((y_full[i] as f64) - (x[i] as f64)).abs() > eb {
                oi_full.push(i);
                patched = true;
            }
        }
        for i in 0..cn {
            if st_coarse[i] == VALID && ((y_coarse[i] as f64) - (x_coarse[i] as f64)).abs() > eb {
                oi_coarse.push(i);
                patched = true;
            }
        }
        if patched {
            oi_full.sort_unstable();
            oi_full.dedup();
            oi_coarse.sort_unstable();
            oi_coarse.dedup();
            y_full = finalize_slice(&w, &m_all, lo_e, hi_e, &oi_full, x);
            y_coarse = finalize_slice(&w_coarse, &m_coarse, lo_e, hi_e, &oi_coarse, &x_coarse);
        }
        for i in 0..n {
            if (st[i] == VALID || (st[i] == OUT && x[i].is_finite()))
                && ((y_full[i] as f64) - (x[i] as f64)).abs() > eb
            {
                return Err(Error::Broken("progressive full bound broken after patching".into()));
            }
        }
        for i in 0..cn {
            if (st_coarse[i] == VALID || (st_coarse[i] == OUT && x_coarse[i].is_finite()))
                && ((y_coarse[i] as f64) - (x_coarse[i] as f64)).abs() > eb
            {
                return Err(Error::Broken("progressive coarse bound broken after patching".into()));
            }
        }
    }

    let outl_c = outliers(&oi_coarse, &x_coarse);
    let outl_f = outliers(&oi_full, x);
    let dig_c = blake2b8_f32(&y_coarse);
    let dig_f = blake2b8_f32(&y_full);
    let base_blob = pack_base(method, stride, shape, eb_e, lo_e, hi_e, &dig_c, [&base_pay, &mask_b, &outl_c]);
    let det_blob = pack_detail(&dig_f, [&det_pay, &outl_f]);

    if o.verify {
        let (_, dec_c) = dec_prog::decode_base(&base_blob, DecOptions::default())?;
        let (_, dec_f) = dec_prog::decode_full(&base_blob, &det_blob, DecOptions::default())?;
        if dec_c.len() != y_coarse.len()
            || !dec_c.iter().zip(&y_coarse).all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return Err(Error::Broken("progressive coarse verify mismatch".into()));
        }
        if dec_f.len() != y_full.len()
            || !dec_f.iter().zip(&y_full).all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return Err(Error::Broken("progressive full verify mismatch".into()));
        }
    }

    Ok((base_blob, det_blob, y_coarse, y_full))
}
