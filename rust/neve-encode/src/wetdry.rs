//! Rain, encode side (`neve/wetdry.py` `compress`): dry cells become missing values of
//! the inner safe blob (so they decode exactly dry), wet cells are coded with the same
//! bound and limit 0, and wet cells that decode to 0 get one per-tile value c that
//! gives back the tile's missing rain. Blob: b"EWD1" + f32 c + f32 dry_below + blob.

use neve_decode::blob;

use crate::safe::{self, MaskCoder, Method};
use crate::{Error, Result};

pub const MAGIC: &[u8; 4] = b"EWD1";

/// numpy's float64 `add.reduce` over a contiguous array: pairwise summation with
/// blocks of 128 and eight accumulators (`pairwise_sum_DOUBLE`), so the deficit is
/// the same float64 number as `x[wet].astype(np.float64).sum()` gives.
pub fn np_sum(a: &[f64]) -> f64 {
    0.0 + pairwise(a)
}

fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// `_c32`: a float32 near c (at most eb) that keeps |c - x| <= eb for every x in xs.
fn c32(c: f64, xs: &[f32], eb: f64) -> f32 {
    let mut v = (if eb < c { eb } else { c }) as f32;
    for _ in 0..8 {
        if v > 0.0 && xs.iter().all(|&x| ((v as f64) - (x as f64)).abs() <= eb) {
            return v;
        }
        // np.nextafter(v, float32(0))
        v = if v > 0.0 {
            v.next_down()
        } else if v < 0.0 {
            v.next_up()
        } else {
            v
        };
    }
    xs.iter().copied().fold(f32::INFINITY, f32::min)
}

/// |y - x| <= eb in float64, or the same value (an exception stored exactly: inf).
fn within(y: f32, x: f32, eb: f64) -> bool {
    y == x || ((y as f64) - (x as f64)).abs() <= eb
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub method: Method,
    pub dry_below: f64,
    pub mask_coder: MaskCoder,
    pub verify: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            method: Method::Hier2,
            dry_below: 0.0,
            mask_coder: MaskCoder::Ctx,
            verify: true,
        }
    }
}

/// `wetdry.compress(x, eb, method, dry_below, return_decoded=True, mask_coder)`.
pub fn compress(
    x: &[f32],
    shape: (usize, usize, usize),
    eb: f64,
    o: &Options,
) -> Result<(Vec<u8>, Vec<f32>)> {
    if x.iter().any(|v| v.is_nan()) {
        return Err(Error::Refused(
            "wetdry: missing values are not supported (rain has none)".into(),
        ));
    }
    if !x.is_empty() && (x.iter().copied().fold(f32::INFINITY, f32::min) as f64) < -eb {
        return Err(Error::Refused(
            "wetdry: rain below -eb in the source".into(),
        ));
    }
    if !(0.0 <= o.dry_below && o.dry_below <= eb) {
        return Err(Error::Refused(
            "wetdry: dry_below must be within [0, eb]".into(),
        ));
    }
    // the float32 value against the float64 threshold (as wetdry.py does): a float32
    // comparison would call a value just above dry_below dry and decode it as 0,
    // more than eb away when dry_below = eb. Same result for dry_below = 0.
    let db32 = o.dry_below as f32; // stored, informational
    let wet: Vec<bool> = x.iter().map(|&v| (v as f64) > o.dry_below).collect();
    let xm: Vec<f32> = x
        .iter()
        .zip(&wet)
        .map(|(&v, &w)| if w { v } else { f32::NAN })
        .collect();
    let so = safe::Options {
        method: o.method,
        lo: 0.0,
        hi: f64::INFINITY,
        strict: true,
        allow_const: true,
        mask_coder: o.mask_coder,
        verify: false, // the whole EWD1 blob is verified below
    };
    let (blob, ys) = safe::compress(&xm, shape, eb, &so)?;
    let mut y: Vec<f32> = ys
        .iter()
        .zip(&wet)
        .map(|(&v, &w)| if w { v } else { 0.0 })
        .collect();
    let s: Vec<usize> = (0..x.len()).filter(|&i| wet[i] && y[i] == 0.0).collect();
    let mut c = 0.0f32;
    if !s.is_empty() {
        let xw: Vec<f64> = (0..x.len())
            .filter(|&i| wet[i])
            .map(|i| x[i] as f64)
            .collect();
        let yw: Vec<f64> = (0..x.len())
            .filter(|&i| wet[i])
            .map(|i| y[i] as f64)
            .collect();
        let deficit = np_sum(&xw) - np_sum(&yw);
        let xs: Vec<f32> = s.iter().map(|&i| x[i]).collect();
        let floor = xs.iter().copied().fold(f32::INFINITY, f32::min) as f64;
        let d = deficit / s.len() as f64;
        c = c32(if floor > d { floor } else { d }, &xs, eb);
    }
    let mut out = Vec::with_capacity(12 + blob.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&c.to_le_bytes());
    out.extend_from_slice(&db32.to_le_bytes());
    out.extend_from_slice(&blob);
    for &i in &s {
        y[i] = c;
    }
    // the delivered values (dry cells 0, corrected cells c) against the source
    if let Some(i) = (0..x.len()).find(|&i| !within(y[i], x[i], eb)) {
        return Err(Error::Broken(format!(
            "wetdry: value {} decodes to {}, more than {eb} away",
            x[i], y[i]
        )));
    }
    if o.verify {
        let (_, yd) = blob::decode_wetdry(&out, blob::Options { check_digest: true })?;
        if yd.iter().zip(&y).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(Error::Broken(
                "decoder output differs from the encoder's reconstruction".into(),
            ));
        }
    }
    Ok((out, y))
}
