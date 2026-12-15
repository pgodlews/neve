//! The safe container, encode side: `neve/safe.py` `compress` for float32 input
//! without value rules or a bound map (what `neve.build` uses).
//!
//! Every step follows the Python code in the same order with the same float64
//! arithmetic: the float32 margin, the physical limits and exceptions, the constant
//! tile, the payload (hier2 or hier, through the shared traversal of `neve-decode`),
//! the mask (zstd or context-coded, whichever the Python picks), the exception list,
//! the self-check that stores any point outside its bound exactly, and the digest of
//! the float32 values a decoder delivers.
//!
//! The values for the digest are taken from the encoder's own reconstruction (the
//! traversal leaves in `x` exactly what the decoder computes), followed by the
//! decoder's float32 steps (round, clip to the limits, NaN mask, exceptions).
//! `Options::verify` then decodes the finished blob with the `neve-decode` decoder,
//! digest checked, and requires the same float32 bits.

use neve_decode::blob::{self, METHODS};
use neve_decode::hash::{blake2b8_f32, crc32};
use neve_decode::hier::{self, Rules};

use crate::{ctxmask, zstd19, Error, Result};

const MAGIC: &[u8; 4] = b"E5C1";
const VERSION: u16 = 3;
const LIM: f64 = 1_099_511_627_776.0; // 2 ** 40
/// numpy's canonical float32 NaN
const NAN32: f32 = f32::from_bits(0x7FC0_0000);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Hier,
    Hier2,
}

impl Method {
    pub fn parse(s: &str) -> Result<Method> {
        match s {
            "hier2" => Ok(Method::Hier2),
            "hier" => Ok(Method::Hier),
            _ => Err(Error::Unsupported(format!("method {s:?}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskCoder {
    Zstd,
    Ctx,
}

impl MaskCoder {
    pub fn parse(s: &str) -> Result<MaskCoder> {
        match s {
            "zstd" => Ok(MaskCoder::Zstd),
            "ctx" => Ok(MaskCoder::Ctx),
            _ => Err(Error::Unsupported(format!("mask coder {s:?}"))),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub method: Method,
    pub lo: f64,
    pub hi: f64,
    pub strict: bool,
    pub allow_const: bool,
    pub mask_coder: MaskCoder,
    /// Decode the finished blob with the decoder (digest checked) and require the
    /// same float32 bits as the encoder's reconstruction.
    pub verify: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            method: Method::Hier2,
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            strict: true,
            allow_const: true,
            mask_coder: MaskCoder::Zstd,
            verify: true,
        }
    }
}

/// np.spacing(np.float32(v)) for v >= 0 (inf past the largest float32).
pub(crate) fn spacing32(v: f32) -> f32 {
    v.next_up() - v
}

/// `_const_value`: one value within e of every value in [vmin, vmax] that keeps the
/// limits, or None.
pub(crate) fn const_value(vmin: f64, vmax: f64, lo: f64, hi: f64, e: f64) -> Option<f64> {
    if lo.is_finite() && vmax <= lo + e {
        return Some(lo);
    }
    if hi.is_finite() && vmin >= hi - e {
        return Some(hi);
    }
    if vmax - vmin <= 2.0 * e && vmin - lo > e && hi - vmax > e {
        return Some(0.5 * (vmin + vmax));
    }
    None
}

/// `_mask_enc`: b"" none missing, b"\x01" all missing, zstd(packbits rows, each XOR
/// the previous row), or with the ctx coder b"\x02" + ctxmask when that is shorter.
pub(crate) fn mask_enc(m: &[bool], shape: (usize, usize, usize), coder: MaskCoder) -> Vec<u8> {
    let any = m.iter().any(|&v| v);
    if !any {
        return Vec::new();
    }
    if m.iter().all(|&v| v) {
        return vec![1u8];
    }
    let (tn, yn, xn) = shape;
    let per = yn * xn;
    let row = per.div_ceil(8);
    let mut pk = vec![0u8; tn * row];
    for t in 0..tn {
        let r = &mut pk[t * row..(t + 1) * row];
        for (k, &v) in m[t * per..(t + 1) * per].iter().enumerate() {
            if v {
                r[k >> 3] |= 0x80 >> (k & 7);
            }
        }
    }
    // pk[1:] ^= pk[:-1]: numpy copies the overlapping operand first, so every row is
    // XOR-ed with the ORIGINAL row before it; go backwards to do the same in place
    for t in (1..tn).rev() {
        let (prev, cur) = pk.split_at_mut(t * row);
        for (c, p) in cur[..row].iter_mut().zip(&prev[(t - 1) * row..]) {
            *c ^= *p;
        }
    }
    let z = zstd19::compress(&pk);
    if coder == MaskCoder::Ctx {
        let mu: Vec<u8> = m.iter().map(|&v| v as u8).collect();
        let mut c = vec![2u8];
        c.extend_from_slice(&ctxmask::encode(&mu, shape));
        if c.len() < z.len() {
            return c;
        }
    }
    z
}

struct Head {
    method: u8,
    shape: (usize, usize, usize),
    eb: f64,
    lo: f64,
    hi: f64,
}

/// `_pack`: magic, version, CRC32 of the body; body = `<B3HdddB` header, (no rules),
/// digest, then each section with a u32 length.
fn pack(h: &Head, dig: &[u8; 8], secs: [&[u8]; 4]) -> Vec<u8> {
    let mut body = Vec::with_capacity(64 + secs.iter().map(|s| s.len() + 4).sum::<usize>());
    body.push(h.method);
    for d in [h.shape.0, h.shape.1, h.shape.2] {
        body.extend_from_slice(&(d as u16).to_le_bytes());
    }
    for v in [h.eb, h.lo, h.hi] {
        body.extend_from_slice(&v.to_le_bytes());
    }
    body.push(0); // number of rules
    body.extend_from_slice(dig);
    for s in secs {
        body.extend_from_slice(&(s.len() as u32).to_le_bytes());
        body.extend_from_slice(s);
    }
    let mut out = Vec::with_capacity(10 + body.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&crc32(&body).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// The exception list: zstd(int64 index deltas, then the float32 values).
pub(crate) fn outliers(oi: &[usize], x: &[f32]) -> Vec<u8> {
    if oi.is_empty() {
        return Vec::new();
    }
    let mut raw = Vec::with_capacity(12 * oi.len());
    let mut prev = 0usize;
    for &i in oi {
        raw.extend_from_slice(&((i - prev) as i64).to_le_bytes());
        prev = i;
    }
    for &i in oi {
        raw.extend_from_slice(&x[i].to_le_bytes());
    }
    zstd19::compress(&raw)
}

/// float32 limits as the decoder applies them (`_limits32` under NumPy 2).
pub(crate) fn limits32(lo: f64, hi: f64) -> (f32, f32) {
    (
        if lo.is_finite() {
            lo as f32
        } else {
            f32::NEG_INFINITY
        },
        if hi.is_finite() {
            hi as f32
        } else {
            f32::INFINITY
        },
    )
}

/// `compress(x, eb, method, lo, hi, strict=, allow_const=, mask_coder=,
/// return_decoded=True)` for float32 `x` of `shape` (T, Y, X), NaN = missing.
/// Returns the blob and the float32 values it decodes to.
pub fn compress(
    x: &[f32],
    shape: (usize, usize, usize),
    eb: f64,
    o: &Options,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let (tn, yn, xn) = shape;
    let n = tn * yn * xn;
    if x.len() != n {
        return Err(Error::Refused(format!(
            "{} values for shape {shape:?}",
            x.len()
        )));
    }
    if n == 0 {
        return Err(Error::Refused(format!("empty array {shape:?}")));
    }
    if tn > 65535 || yn > 65535 || xn > 65535 {
        return Err(Error::Refused(format!(
            "shape {shape:?} does not fit the header"
        )));
    }
    if !(eb.is_finite() && eb > 0.0) {
        return Err(Error::Refused(format!(
            "bound must be finite and positive, got {eb}"
        )));
    }
    let (lo, hi) = (o.lo, o.hi);
    let eb_min = eb;
    // Classify every point (one pass): VALID, NAN (missing) or OUT (stored exactly:
    // non-finite or beyond 2**40 bounds), with the min / max of the valid values.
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
        } else if !v.is_finite() || v.abs() > LIM * eb_min {
            st[i] = OUT;
        } else {
            nv += 1;
            mn = mn.min(v);
            mx = mx.max(v);
        }
    }
    // np.abs(x[valid]).max()
    let vmax = if nv > 0 { mn.abs().max(mx.abs()) } else { 0.0 };
    let half_src = 0.5 * spacing32(vmax as f32) as f64;
    if half_src >= 0.5 * eb_min {
        return Err(Error::Refused(format!(
            "bound {eb_min} is finer than float32 can hold at magnitude {vmax} (float32 step {})",
            2.0 * half_src
        )));
    }
    let mut half = 0.5 * spacing32((vmax + eb).min(3.0e38) as f32) as f64;
    if half >= 0.5 * eb_min {
        half = half_src;
    }
    let margin = if o.strict { half * 1.001 + 1e-300 } else { 0.0 };
    let eb_e = eb - margin;
    let (mut lo_e, mut hi_e) = (lo, hi);
    // values beyond a limit by more than the bound become exceptions too
    let (a, b) = (lo - eb_min + margin, hi + eb_min - margin);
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
        // a limit the reconstruction can never reach is dropped
        if lo_e < mn - eb {
            lo_e = f64::NEG_INFINITY;
        }
        if hi_e > mx + eb {
            hi_e = f64::INFINITY;
        }
    }
    // Exceptions are delivered as float32: the input is float32, so every finite
    // exception is exactly representable and the Python check always passes.
    let m_all: Vec<bool> = st.iter().map(|&s| s != VALID).collect();
    // the coded values (not missing, not exceptions) are exactly the valid ones
    let ce = eb_e.min(eb_min - margin);
    let cv = if o.allow_const && nv > 0 {
        const_value(mn, mx, lo_e, hi_e, ce)
    } else {
        None
    };
    // payload and the reconstruction (f64, before the decoder's float32 steps)
    let mut w: Vec<f64>;
    let (method_name, payload): (&str, Vec<u8>) = if nv == 0 {
        w = vec![f64::NAN; n];
        ("const", Vec::new())
    } else if let Some(c) = cv {
        w = vec![c; n];
        ("const", c.to_le_bytes().to_vec())
    } else {
        w = x
            .iter()
            .zip(&m_all)
            .map(|(&v, &m)| if m { 0.0 } else { v as f64 })
            .collect();
        let none = Rules::default();
        let p = match o.method {
            Method::Hier2 => hier::encode::<{ hier::HIER2 }>(
                shape, &m_all, eb_e, lo_e, hi_e, &none, None, &mut w,
            ),
            Method::Hier => {
                hier::encode::<{ hier::HIER }>(shape, &m_all, eb_e, lo_e, hi_e, &none, None, &mut w)
            }
        };
        (
            if o.method == Method::Hier2 {
                "hier2"
            } else {
                "hier"
            },
            p,
        )
    };
    let head = Head {
        method: METHODS.iter().position(|&m| m == method_name).unwrap() as u8,
        shape,
        eb: eb_e,
        lo: lo_e,
        hi: hi_e,
    };
    let mask_b = mask_enc(&m_all, shape, o.mask_coder);
    // What the decoder delivers: float32, clipped to the limits, NaN where missing,
    // exceptions exact. With strict, valid points outside their bound (float32
    // rounding next to a power of two) are collected to be stored exactly as well.
    let (lo32, hi32) = limits32(lo_e, hi_e);
    let clip = lo32.is_finite() || hi32.is_finite();
    let within = |a: f32, v: f32| ((a as f64) - (v as f64)).abs() <= eb; // NaN: false
    let mut y: Vec<f32> = Vec::with_capacity(n);
    let mut oi: Vec<usize> = Vec::new();
    let mut bad: Vec<usize> = Vec::new();
    for i in 0..n {
        let v = match st[i] {
            VALID => {
                let mut v = w[i] as f32;
                if clip {
                    let t = if v < lo32 { lo32 } else { v };
                    v = if t > hi32 { hi32 } else { t };
                }
                if o.strict && !within(v, x[i]) {
                    bad.push(i);
                }
                v
            }
            NAN => NAN32,
            _ => {
                oi.push(i);
                x[i]
            }
        };
        y.push(v);
    }
    drop(w);
    let seal = |oi: &[usize], y: &[f32]| -> Vec<u8> {
        let outl = outliers(oi, x);
        pack(&head, &blake2b8_f32(y), [&payload, &mask_b, &outl, &[]])
    };
    let blob = if bad.is_empty() {
        seal(&oi, &y)
    } else {
        // rare: store those points exactly too
        oi.extend_from_slice(&bad);
        oi.sort_unstable();
        for &i in &bad {
            y[i] = x[i];
        }
        if (0..n)
            .any(|i| (st[i] == VALID || (st[i] == OUT && x[i].is_finite())) && !within(y[i], x[i]))
        {
            return Err(Error::Broken(
                "bound still broken after patching; please report".into(),
            ));
        }
        seal(&oi, &y)
    };
    if o.verify {
        let (_, yd) = blob::decode(&blob, blob::Options { check_digest: true })?;
        if yd.iter().zip(&y).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(Error::Broken(
                "decoder output differs from the encoder's reconstruction".into(),
            ));
        }
    }
    Ok((blob, y))
}
