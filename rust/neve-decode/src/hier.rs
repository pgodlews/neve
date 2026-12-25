//! The hierarchical-interpolation payload codecs: `hier` (neve/hier.py), `hier2`
//! (neve/hier2.py, the production codec) and `varbound` (neve/varbound.py: hier2 with
//! per-value rules and a per-grid-point bound map).
//!
//! The three share a general traversal; `MODE` selects the differences at compile time.
//! The traversal is also generic over the range coder's direction ([`rc::Coder`]):
//! [`decode`] runs it with the decoder, [`encode`] with the encoder, so encoder and
//! decoder cannot drift apart. A specialised decoder for regular, unmasked
//! HIER2 planes is tested against that traversal, including consumed lengths.
//! Every floating-point expression is written in the same order as the Python/numba
//! source (no fused multiply-add, no reassociation), which is what makes the output
//! bit-identical.

use crate::rc::{self, Coder, Decoder, Encoder, Prob, ResLayout};

pub const HIER: u8 = 0;
pub const HIER2: u8 = 1;
pub const VARBOUND: u8 = 2;

const NL: usize = 7; // levels
const NP: usize = 3; // passes: hour, lat, lon
const NG: usize = 10; // roughness buckets
const S: usize = 16; // anchor stride (_stride() is 16 for every shape)

/// Model layout. hier/hier2: NC = 7*3*10 + 1 = 211 contexts (anchor context 210).
/// varbound: NCB = 210, NC = 2*210 + 2 = 422 (coarse/fine copies, anchor 420,
/// refinement 421).
struct Layout {
    nc: usize,
    res: ResLayout,
    nprob: usize,
}

const fn layout(mode: u8) -> Layout {
    let ncb = NL * NP * NG;
    let nc = if mode == VARBOUND {
        ncb * 2 + 2
    } else {
        ncb + 1
    };
    let s0 = nc;
    let e0 = s0 + nc;
    let m0 = e0 + nc * 64;
    Layout {
        nc,
        res: ResLayout {
            s0,
            nsign: 1,
            e0,
            m0,
        },
        nprob: m0 + 64 * 64,
    }
}

/// Roughness bucket: the number of thresholds g is not below (`_gb`: g < 0.1 -> 0,
/// ..., g >= 40 -> 9; NaN -> 9 as in the if-chain). Branch-free: g is noisy data.
#[inline(always)]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // !(g < t), not g >= t: NaN counts as above
fn gb(g: f64) -> usize {
    const T: [f64; 9] = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0];
    let mut k = 0usize;
    for t in T {
        k += !(g < t) as usize;
    }
    k
}

/// Neighbours at -3h (a), -h (b), +h (c), +3h (d) -> (cubic-ish, linear-ish).
#[inline(always)]
fn interp(a: f64, b: f64, c: f64, d: f64, has_a: bool, has_c: bool, has_d: bool) -> (f64, f64) {
    if has_c {
        let lin = 0.5 * (b + c);
        let cub = if has_a && has_d {
            (-a + 9.0 * b + 9.0 * c - d) / 16.0
        } else if has_a {
            (-a + 6.0 * b + 3.0 * c) / 8.0
        } else if has_d {
            (3.0 * b + 6.0 * c - d) / 8.0
        } else {
            lin
        };
        return (cub, lin);
    }
    if has_a {
        return (1.5 * b - 0.5 * a, b);
    }
    (b, b)
}

/// Value rules (closed intervals with their own bound).
#[derive(Clone, Debug, Default)]
pub struct Rules {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub eb: Vec<f64>,
}

#[inline(always)]
fn minbound(a: f64, b: f64, eb: f64, r: &Rules) -> f64 {
    let mut m = eb;
    for k in 0..r.lo.len() {
        if r.lo[k] <= b && r.hi[k] >= a && r.eb[k] < m {
            m = r.eb[k];
        }
    }
    m
}

struct Ctx<'a, C: Coder> {
    d: C,
    p: Vec<Prob>,
    lay: Layout,
    mask: &'a [bool],
    lo: f64,
    hi: f64,
    rules: &'a Rules,
}

impl<'a, C: Coder> Ctx<'a, C> {
    /// `_code_point` of hier / hier2: snap the prediction to the limits, fill a
    /// missing point with it, else code the residual and clamp. Encoding, x[i] holds
    /// the value to code on entry; both directions leave the reconstruction there.
    #[inline(always)]
    fn point(
        &mut self,
        x: &mut [f64],
        i: usize,
        mut pred: f64,
        c: usize,
        eb: f64,
        step: f64,
    ) -> f64 {
        if pred < self.lo + eb {
            pred = self.lo;
        }
        if pred > self.hi - eb {
            pred = self.hi;
        }
        if self.mask[i] {
            x[i] = pred;
            return pred;
        }
        let r = if C::ENCODE {
            ((x[i] - pred) / step + 0.5).floor() as i64
        } else {
            0
        };
        let r = self.d.residual(&mut self.p, &self.lay.res, c, 0, r);
        let mut v = pred + r as f64 * step;
        if v < self.lo {
            v = self.lo;
        }
        if v > self.hi {
            v = self.hi;
        }
        x[i] = v;
        v
    }

    /// `_code_point` of varbound: `eb` is the bound at this grid point.
    #[inline(always)]
    fn point_vb(&mut self, x: &mut [f64], i: usize, mut pred: f64, mut c: usize, eb: f64) -> f64 {
        let ncb = NL * NP * NG;
        let e = minbound(pred - 2.0 * eb, pred + 2.0 * eb, eb, self.rules);
        if c < ncb && e < eb {
            c += ncb;
        }
        if pred < self.lo + e {
            pred = self.lo;
        }
        if pred > self.hi - e {
            pred = self.hi;
        }
        if self.mask[i] {
            x[i] = pred;
            return pred;
        }
        let step = 2.0 * e;
        let r = if C::ENCODE {
            ((x[i] - pred) / step + 0.5).floor() as i64
        } else {
            0
        };
        let r = self.d.residual(&mut self.p, &self.lay.res, c, 0, r);
        let mut v = pred + r as f64 * step;
        if v < self.lo {
            v = self.lo;
        }
        if v > self.hi {
            v = self.hi;
        }
        let pad = e * 1e-6 + v.abs() * 1e-12;
        let need = minbound(v - e - pad, v + e + pad, eb, self.rules);
        if need < e {
            let s2 = 2.0 * need;
            let r2 = if C::ENCODE {
                ((x[i] - v) / s2 + 0.5).floor() as i64
            } else {
                0
            };
            let r2 = self
                .d
                .residual(&mut self.p, &self.lay.res, self.lay.nc - 1, 0, r2);
            v += r2 as f64 * s2;
            if v < self.lo {
                v = self.lo;
            }
            if v > self.hi {
                v = self.hi;
            }
        }
        x[i] = v;
        v
    }
}

/// Decode a hier / hier2 / varbound payload into `x` (len T*Y*X, row-major
/// (hour, lat, lon)). `lo`/`hi` are the stored limits (may be infinite); `mask` true =
/// missing (filled with the prediction, as the Python decoder does). `ebmap` (varbound
/// only): bound per (y, x), already min()-ed with eb. Returns bytes consumed.
#[allow(clippy::too_many_arguments)]
pub fn decode<const MODE: u8>(
    payload: &[u8],
    shape: (usize, usize, usize),
    mask: &[bool],
    eb: f64,
    lo: f64,
    hi: f64,
    rules: &Rules,
    ebmap: Option<&[f64]>,
    x: &mut [f64],
) -> crate::Result<usize> {
    check_lengths(shape, mask, ebmap, x)?;
    // A dense 2D tile has no temporal predictor. The regular lattice also
    // excludes partial strides and the special wrap at 1440 columns.
    let (nt, ny, nx) = shape;
    if MODE == HIER2
        && nt == 1
        && (S..=4096).contains(&nx)
        && (S..=4096).contains(&ny)
        && nx != 1440
        && nx % S == 0
        && ny % S == 0
        && lo == f64::NEG_INFINITY
        && hi == f64::INFINITY
        && (1e-12..=1e6).contains(&eb)
        && !mask.contains(&true)
    {
        return plane(payload, ny, nx, eb, x);
    }
    Ok(run::<MODE, _>(
        Decoder::new(payload),
        shape,
        mask,
        eb,
        lo,
        hi,
        rules,
        ebmap,
        x,
    )
    .position())
}

/// `x` and `mask` hold T*Y*X values, `ebmap` (if any) Y*X or T*Y*X.
fn check_lengths(
    shape: (usize, usize, usize),
    mask: &[bool],
    ebmap: Option<&[f64]>,
    x: &[f64],
) -> crate::Result<()> {
    let (tn, yn, xn) = shape;
    let yx = yn.checked_mul(xn);
    let n = yx.and_then(|v| v.checked_mul(tn));
    if n.is_none()
        || n != Some(x.len())
        || mask.len() != x.len()
        || ebmap.is_some_and(|m| Some(m.len()) != yx && Some(m.len()) != n)
    {
        return Err(crate::Error::Format(format!(
            "shape {shape:?} does not match the buffers ({} values, {} mask, {:?} bounds)",
            x.len(),
            mask.len(),
            ebmap.map(|m| m.len())
        )));
    }
    Ok(())
}

/// Encode a hier or hier2 payload (`hier2.encode` / `hier.encode`: `_run` with
/// enc=True). `x` holds the values to code with missing points set to 0.0 (the Python
/// wrapper's `np.where(m, 0.0, x)`); on return it holds the reconstruction, exactly
/// what [`decode`] of the returned payload produces before float32 rounding. Other
/// arguments as for [`decode`]. Both are tested byte for byte against the Python
/// encoder (rust/neve-encode). Panics if `x` or `mask` do not hold T*Y*X values.
///
/// `VARBOUND` is refused at compile time: the traversal could code it, but it is not
/// tested against `varbound.encode` (whose bound map is the raw map, min()-ed with eb
/// inside, unlike the map [`decode`] takes), so bound maps and value rules stay with
/// the Python encoder:
///
/// ```compile_fail
/// use neve_decode::hier::{self, Rules};
/// let mut x = vec![0.0f64; 4];
/// hier::encode::<{ hier::VARBOUND }>((1, 2, 2), &[false; 4], 0.1, f64::NEG_INFINITY,
///                                    f64::INFINITY, &Rules::default(), None, &mut x);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn encode<const MODE: u8>(
    shape: (usize, usize, usize),
    mask: &[bool],
    eb: f64,
    lo: f64,
    hi: f64,
    rules: &Rules,
    ebmap: Option<&[f64]>,
    x: &mut [f64],
) -> Vec<u8> {
    const {
        assert!(
            MODE == HIER || MODE == HIER2,
            "hier::encode: only HIER and HIER2 are implemented (VARBOUND is not tested)"
        )
    };
    let enc = Encoder::with_capacity(x.len() / 2 + 1024);
    run::<MODE, _>(enc, shape, mask, eb, lo, hi, rules, ebmap, x).finish()
}

/// Warm intermediate state after decoding the coarse base layer of progressive `hier2` / `varbound`.
pub struct ProgressiveState {
    pub x: Vec<f64>,
    p: Vec<Prob>,
    st: Stats,
    pub shape: (usize, usize, usize),
    eb: f64,
    lo: f64,
    hi: f64,
    rules: Rules,
    ebmap: Option<Vec<f64>>,
    pub coarse_stride: usize,
    lvl_split: usize,
    mode: u8,
}

fn lvl_for_stride(coarse_stride: usize) -> crate::Result<usize> {
    if !matches!(coarse_stride, 2 | 4 | 8) {
        return Err(crate::Error::Format(format!(
            "unsupported progressive coarse_stride {coarse_stride}"
        )));
    }
    let mut s = S;
    let mut lvl = 0usize;
    while s > coarse_stride {
        s /= 2;
        lvl += 1;
    }
    Ok(lvl)
}

/// Encode a `hier2` chunk progressively into `(base_payload, detail_payload)`.
/// `x` holds values to code with missing points set to 0.0; on return `x` holds the
/// full reconstruction before float32 rounding.
pub fn encode_progressive(
    shape: (usize, usize, usize),
    mask: &[bool],
    eb: f64,
    lo: f64,
    hi: f64,
    coarse_stride: usize,
    x: &mut [f64],
) -> crate::Result<(Vec<u8>, Vec<u8>)> {
    let lvl_split = lvl_for_stride(coarse_stride)?;
    let (tn, yn, xn) = shape;
    let yx = yn * xn;
    let n = tn * yx;
    assert_eq!(x.len(), n);
    assert_eq!(mask.len(), n);

    let lo_c = lo.max(-1e308);
    let hi_c = hi.min(1e308);
    let per = xn == 1440 && xn % S == 0;
    let lay = layout(HIER2);
    let rules = Rules::default();
    let step = 2.0 * eb;
    let idx = |t: usize, y: usize, xx: usize| -> usize { t * yx + y * xn + xx };
    let g = Grid { tn, yn, xn, yx, per };
    let mut st = Stats {
        errc: [0.0; NL * NP],
        errl: [0.0; NL * NP],
        ee: [[1e-3; 3]; NL * NP],
    };

    // Stage 1: anchors + levels down to coarse_stride
    let mut cx = Ctx {
        d: Encoder::with_capacity(n / 8 + 1024),
        p: rc::probs(lay.nprob),
        lay,
        mask,
        lo: lo_c,
        hi: hi_c,
        rules: &rules,
    };
    let anc = cx.lay.nc - 1;
    for t in (0..tn).step_by(S) {
        for y in (0..yn).step_by(S) {
            for xx in (0..xn).step_by(S) {
                let pr = if xx >= S {
                    x[idx(t, y, xx - S)]
                } else if y >= S {
                    x[idx(t, y - S, xx)]
                } else if t >= S {
                    x[idx(t - S, y, xx)]
                } else if lo_c > -1e300 {
                    lo_c
                } else {
                    0.0
                };
                let i = idx(t, y, xx);
                cx.point(x, i, pr, anc, eb, step);
            }
        }
    }
    let mut s = S;
    let mut lvl = 0usize;
    while s > coarse_stride {
        let h = s / 2;
        let li0 = lvl.min(NL - 1) * NP;
        level_pass::<HIER2, 0, _>(&mut cx, x, &g, h, s, li0, eb, step, None, &mut st);
        level_pass::<HIER2, 1, _>(&mut cx, x, &g, h, s, li0 + 1, eb, step, None, &mut st);
        level_pass::<HIER2, 2, _>(&mut cx, x, &g, h, s, li0 + 2, eb, step, None, &mut st);
        s = h;
        lvl += 1;
    }
    let p_warm = cx.p;
    let base_payload = cx.d.finish();

    // Stage 2: fresh range stream with warm probabilities + predictor weights
    let mut cx2 = Ctx {
        d: Encoder::with_capacity(n / 2 + 1024),
        p: p_warm,
        lay: layout(HIER2),
        mask,
        lo: lo_c,
        hi: hi_c,
        rules: &rules,
    };
    let mut s2 = coarse_stride;
    let mut lvl2 = lvl_split;
    while s2 > 1 {
        let h = s2 / 2;
        let li0 = lvl2.min(NL - 1) * NP;
        level_pass::<HIER2, 0, _>(&mut cx2, x, &g, h, s2, li0, eb, step, None, &mut st);
        level_pass::<HIER2, 1, _>(&mut cx2, x, &g, h, s2, li0 + 1, eb, step, None, &mut st);
        level_pass::<HIER2, 2, _>(&mut cx2, x, &g, h, s2, li0 + 2, eb, step, None, &mut st);
        s2 = h;
        lvl2 += 1;
    }
    let detail_payload = cx2.d.finish();
    Ok((base_payload, detail_payload))
}

/// Decode the coarse base layer (`anchors` down to `h >= coarse_stride`) of progressive
/// `hier2` (`MODE = HIER2`) or `varbound` (`MODE = VARBOUND`).
#[allow(clippy::too_many_arguments)]
pub fn decode_progressive_base_mode<const MODE: u8>(
    payload: &[u8],
    shape: (usize, usize, usize),
    mask: &[bool],
    eb: f64,
    lo: f64,
    hi: f64,
    rules: Rules,
    ebmap: Option<Vec<f64>>,
    coarse_stride: usize,
) -> crate::Result<ProgressiveState> {
    let lvl_split = lvl_for_stride(coarse_stride)?;
    let (tn, yn, xn) = shape;
    let yx = yn.checked_mul(xn);
    let n = yx.and_then(|v| v.checked_mul(tn));
    let n = n.ok_or_else(|| crate::Error::Format(format!("shape {shape:?} overflows")))?;
    if mask.len() != n {
        return Err(crate::Error::Format("mask length does not match shape".into()));
    }
    if let Some(ref m) = ebmap {
        if Some(m.len()) != yx && m.len() != n {
            return Err(crate::Error::Format("progressive ebmap length mismatch".into()));
        }
    }
    let mut x = Vec::new();
    x.try_reserve_exact(n)
        .map_err(|_| crate::Error::Format(format!("cannot allocate {n} f64 values")))?;
    x.resize(n, 0.0);

    let lo_c = lo.max(-1e308);
    let hi_c = hi.min(1e308);
    let per = xn == 1440 && xn % S == 0;
    let lay = layout(MODE);
    let mut cx = Ctx {
        d: Decoder::new(payload),
        p: rc::probs(lay.nprob),
        lay,
        mask,
        lo: lo_c,
        hi: hi_c,
        rules: &rules,
    };
    let yx = yn * xn;
    let step = 2.0 * eb;
    let idx = |t: usize, y: usize, xx: usize| -> usize { t * yx + y * xn + xx };
    let anc = if MODE == VARBOUND { cx.lay.nc - 2 } else { cx.lay.nc - 1 };
    let em_ref = ebmap.as_deref();
    for t in (0..tn).step_by(S) {
        for y in (0..yn).step_by(S) {
            for xx in (0..xn).step_by(S) {
                let pr = if xx >= S {
                    x[idx(t, y, xx - S)]
                } else if y >= S {
                    x[idx(t, y - S, xx)]
                } else if t >= S {
                    x[idx(t - S, y, xx)]
                } else if lo_c > -1e300 {
                    lo_c
                } else {
                    0.0
                };
                let i = idx(t, y, xx);
                if MODE == VARBOUND {
                    cx.point_vb(&mut x, i, pr, anc, em_ref.map_or(eb, |m| m[i % m.len()]));
                } else {
                    cx.point(&mut x, i, pr, anc, eb, step);
                }
            }
        }
    }
    let g = Grid { tn, yn, xn, yx, per };
    let mut st = Stats {
        errc: [0.0; NL * NP],
        errl: [0.0; NL * NP],
        ee: [[1e-3; 3]; NL * NP],
    };
    let mut s = S;
    let mut lvl = 0usize;
    while s > coarse_stride {
        let h = s / 2;
        let li0 = lvl.min(NL - 1) * NP;
        level_pass::<MODE, 0, _>(&mut cx, &mut x, &g, h, s, li0, eb, step, em_ref, &mut st);
        level_pass::<MODE, 1, _>(&mut cx, &mut x, &g, h, s, li0 + 1, eb, step, em_ref, &mut st);
        level_pass::<MODE, 2, _>(&mut cx, &mut x, &g, h, s, li0 + 2, eb, step, em_ref, &mut st);
        s = h;
        lvl += 1;
    }
    let p_warm = cx.p;
    Ok(ProgressiveState {
        x,
        p: p_warm,
        st,
        shape,
        eb,
        lo: lo_c,
        hi: hi_c,
        rules,
        ebmap,
        coarse_stride,
        lvl_split,
        mode: MODE,
    })
}

/// Convenience wrapper for plain `HIER2` progressive base decode.
pub fn decode_progressive_base(
    payload: &[u8],
    shape: (usize, usize, usize),
    mask: &[bool],
    eb: f64,
    lo: f64,
    hi: f64,
    coarse_stride: usize,
) -> crate::Result<ProgressiveState> {
    decode_progressive_base_mode::<HIER2>(
        payload,
        shape,
        mask,
        eb,
        lo,
        hi,
        Rules::default(),
        None,
        coarse_stride,
    )
}

fn resume_detail<const MODE: u8>(
    detail_payload: &[u8],
    mask: &[bool],
    state: &mut ProgressiveState,
) -> crate::Result<()> {
    let (tn, yn, xn) = state.shape;
    let yx = yn * xn;
    let per = xn == 1440 && xn % S == 0;
    let lay = layout(MODE);
    let p = std::mem::take(&mut state.p);
    let em_ref = state.ebmap.as_deref();
    let mut cx = Ctx {
        d: Decoder::new(detail_payload),
        p,
        lay,
        mask,
        lo: state.lo,
        hi: state.hi,
        rules: &state.rules,
    };
    let g = Grid { tn, yn, xn, yx, per };
    let step = 2.0 * state.eb;
    let mut s = state.coarse_stride;
    let mut lvl = state.lvl_split;
    while s > 1 {
        let h = s / 2;
        let li0 = lvl.min(NL - 1) * NP;
        level_pass::<MODE, 0, _>(&mut cx, &mut state.x, &g, h, s, li0, state.eb, step, em_ref, &mut state.st);
        level_pass::<MODE, 1, _>(&mut cx, &mut state.x, &g, h, s, li0 + 1, state.eb, step, em_ref, &mut state.st);
        level_pass::<MODE, 2, _>(&mut cx, &mut state.x, &g, h, s, li0 + 2, state.eb, step, em_ref, &mut state.st);
        s = h;
        lvl += 1;
    }
    state.p = cx.p;
    Ok(())
}

/// Resume from [`decode_progressive_base`] / [`decode_progressive_base_mode`] down to full resolution.
pub fn decode_progressive_detail(
    detail_payload: &[u8],
    mask: &[bool],
    state: &mut ProgressiveState,
) -> crate::Result<()> {
    if mask.len() != state.x.len() {
        return Err(crate::Error::Format("mask length does not match state".into()));
    }
    if state.mode == VARBOUND {
        resume_detail::<VARBOUND>(detail_payload, mask, state)
    } else {
        resume_detail::<HIER2>(detail_payload, mask, state)
    }
}

#[allow(clippy::too_many_arguments)]
fn run<const MODE: u8, C: Coder>(
    coder: C,
    shape: (usize, usize, usize),
    mask: &[bool],
    eb: f64,
    lo: f64,
    hi: f64,
    rules: &Rules,
    ebmap: Option<&[f64]>,
    x: &mut [f64],
) -> C {
    let (tn, yn, xn) = shape;
    let yx = yn * xn;
    let n = tn * yx;
    assert_eq!(x.len(), n);
    assert_eq!(mask.len(), n);
    // the Python wrappers pass max(lo, -1e308) and min(hi, 1e308)
    let lo = lo.max(-1e308);
    let hi = hi.min(1e308);
    let per = xn == 1440 && xn % S == 0;
    let lay = layout(MODE);
    let nprob = lay.nprob;
    let mut cx = Ctx {
        d: coder,
        p: rc::probs(nprob),
        lay,
        mask,
        lo,
        hi,
        rules,
    };
    let step = 2.0 * eb;
    let idx = |t: usize, y: usize, xx: usize| -> usize { t * yx + y * xn + xx };

    // anchors: raster order on the coarse grid, previous anchor as prediction
    let anc = if MODE == VARBOUND {
        cx.lay.nc - 2
    } else {
        cx.lay.nc - 1
    };
    for t in (0..tn).step_by(S) {
        for y in (0..yn).step_by(S) {
            for xx in (0..xn).step_by(S) {
                let pr = if xx >= S {
                    x[idx(t, y, xx - S)]
                } else if y >= S {
                    x[idx(t, y - S, xx)]
                } else if t >= S {
                    x[idx(t - S, y, xx)]
                } else if lo > -1e300 {
                    lo
                } else {
                    0.0
                };
                let i = idx(t, y, xx);
                if MODE == VARBOUND {
                    cx.point_vb(x, i, pr, anc, ebmap.map_or(eb, |m| m[i % m.len()]));
                } else {
                    cx.point(x, i, pr, anc, eb, step);
                }
            }
        }
    }

    let g = Grid {
        tn,
        yn,
        xn,
        yx,
        per,
    };
    let mut st = Stats {
        errc: [0.0; NL * NP],
        errl: [0.0; NL * NP],
        ee: [[1e-3; 3]; NL * NP],
    };
    let mut s = S;
    let mut lvl = 0usize;
    while s >= 2 {
        let h = s / 2;
        let li0 = lvl.min(NL - 1) * NP;
        level_pass::<MODE, 0, C>(&mut cx, x, &g, h, s, li0, eb, step, ebmap, &mut st);
        level_pass::<MODE, 1, C>(&mut cx, x, &g, h, s, li0 + 1, eb, step, ebmap, &mut st);
        level_pass::<MODE, 2, C>(&mut cx, x, &g, h, s, li0 + 2, eb, step, ebmap, &mut st);
        s = h;
        lvl += 1;
    }
    cx.d
}

struct Grid {
    tn: usize,
    yn: usize,
    xn: usize,
    yx: usize,
    per: bool,
}

/// Per (level, pass) statistics. hier: running |err| of cubic and linear; hier2 and
/// varbound: decayed running |err| of cubic, linear and continuity, starting at 1e-3.
struct Stats {
    errc: [f64; NL * NP],
    errl: [f64; NL * NP],
    ee: [[f64; 3]; NL * NP],
}

/// The four neighbours of flat index `i` along the pass axis at distances -3h, -h,
/// +h, +3h (a, b, c, d); unavailable ones read as 0.0. `xx` is the column (for the
/// longitude wrap of whole-globe blobs).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fetch<const PASS: usize>(
    x: &[f64],
    i: usize,
    xx: usize,
    h: usize,
    g: &Grid,
    has_a: bool,
    has_c: bool,
    has_d: bool,
) -> (f64, f64, f64, f64) {
    if PASS == 2 && g.per {
        let row = i - xx;
        let xn = g.xn;
        return (
            x[row + (xx + xn * 4 - 3 * h) % xn],
            x[row + xx - h],
            x[row + (xx + h) % xn],
            x[row + (xx + 3 * h) % xn],
        );
    }
    let st = match PASS {
        0 => g.yx,
        1 => g.xn,
        _ => 1,
    };
    let b = x[i - h * st];
    let c = if has_c { x[i + h * st] } else { 0.0 };
    let a = if has_a { x[i - 3 * h * st] } else { 0.0 };
    let d = if has_d { x[i + 3 * h * st] } else { 0.0 };
    (a, b, c, d)
}

/// One pass of one level: PASS 0 fills hours, 1 latitudes, 2 longitudes.
#[allow(clippy::too_many_arguments)]
fn level_pass<const MODE: u8, const PASS: usize, C: Coder>(
    cx: &mut Ctx<C>,
    x: &mut [f64],
    g: &Grid,
    h: usize,
    s: usize,
    li: usize,
    eb: f64,
    step: f64,
    ebmap: Option<&[f64]>,
    st: &mut Stats,
) {
    let (t0, ts, y0, ys, x0, xs) = match PASS {
        0 => (h, s, 0, s, 0, s),
        1 => (0, h, h, s, 0, s),
        _ => (0, h, 0, h, h, s),
    };
    let (tn, yn, xn, yx) = (g.tn, g.yn, g.xn, g.yx);
    let mut t = t0;
    while t < tn {
        let mut y = y0;
        while y < yn {
            let mut xx = x0;
            while xx < xn {
                let i = t * yx + y * xn + xx;
                let (u, n) = match PASS {
                    0 => (t, tn),
                    1 => (y, yn),
                    _ => (xx, xn),
                };
                let wrap = PASS == 2 && g.per;
                let has_c = wrap || u + h < n;
                let has_a = wrap || u >= 3 * h;
                let has_d = wrap || u + 3 * h < n;
                let (a, b, c, d) = fetch::<PASS>(x, i, xx, h, g, has_a, has_c, has_d);
                let (cub, lin) = interp(a, b, c, d, has_a, has_c, has_d);
                if MODE == HIER {
                    let pred = if st.errc[li] <= st.errl[li] { cub } else { lin };
                    let gg = if has_c {
                        ((b - c).abs() * 0.5 + (cub - lin).abs() * 2.0) / step
                    } else {
                        (cub - lin).abs() / step + 1.0
                    };
                    let cc = li * NG + gb(gg);
                    let v = cx.point(x, i, pred, cc, eb, step);
                    if !cx.mask[i] {
                        st.errc[li] += (v - cub).abs();
                        st.errl[li] += (v - lin).abs();
                    }
                } else {
                    // continuity: this point an earlier hour, moved by how the same
                    // interpolation changed over that time
                    let cont = PASS > 0 && t >= h;
                    let mut tc = 0.0f64;
                    if cont {
                        let ip = i - h * yx;
                        let (a2, b2, c2, d2) = fetch::<PASS>(x, ip, xx, h, g, has_a, has_c, has_d);
                        let (cub2, _) = interp(a2, b2, c2, d2, has_a, has_c, has_d);
                        tc = x[ip] + (cub - cub2);
                    }
                    let e = &st.ee[li];
                    let w0 = 1.0 / (e[0] * e[0]);
                    let w1 = 1.0 / (e[1] * e[1]);
                    let mut pred = w0 * cub + w1 * lin;
                    let mut ws = w0 + w1;
                    if cont {
                        let w2 = 1.0 / (e[2] * e[2]);
                        pred += w2 * tc;
                        ws += w2;
                    }
                    pred /= ws;
                    let mut gg = if has_c {
                        ((b - c).abs() * 0.5 + (cub - lin).abs() * 2.0) / step
                    } else {
                        (cub - lin).abs() / step + 1.0
                    };
                    if cont {
                        gg = 0.5 * gg + (tc - cub).abs() / step;
                    }
                    let cc = li * NG + gb(gg);
                    let v = if MODE == VARBOUND {
                        let ebp = match ebmap {
                            Some(m) => m[i % m.len()],
                            None => eb,
                        };
                        cx.point_vb(x, i, pred, cc, ebp)
                    } else {
                        cx.point(x, i, pred, cc, eb, step)
                    };
                    if !cx.mask[i] {
                        let e = &mut st.ee[li];
                        e[0] = 0.98 * e[0] + 0.02 * (v - cub).abs() + 1e-12;
                        e[1] = 0.98 * e[1] + 0.02 * (v - lin).abs() + 1e-12;
                        if cont {
                            e[2] = 0.98 * e[2] + 0.02 * (v - tc).abs() + 1e-12;
                        }
                    }
                }
                xx += xs;
            }
            y += ys;
        }
        t += ts;
    }
}

// For nonnegative finite g, seven inner thresholds of gb() are exactly
// powers of two, from 2^-2 to 2^4. Counting crossed exponents avoids
// seven comparisons without approximating the roughness or changing ties.
#[inline(always)]
fn rough(g: f64) -> usize {
    let k = (g.to_bits() >> 52) as usize;
    (k.clamp(1020, 1027) - 1020) + (g >= 0.1) as usize + (g >= 40.0) as usize
}

// Dense, unbounded HIER2 only. The limits in decode() keep even an i64
// residual below 2e25 in magnitude. At most 65536 anchors, then eight
// passes with interpolation coefficients of absolute sum <= 2, keep
// values far within the generic +/-1e308 clamps and squared errors finite.
// No change to floating-point operation order or to the entropy stream.
fn plane(payload: &[u8], ny: usize, nx: usize, eb: f64, x: &mut [f64]) -> crate::Result<usize> {
    let mut dec = Decoder::new(payload);
    let lay = layout(HIER2);
    let mut p = rc::probs(lay.nprob);
    let step = 2.0 * eb;
    for y in (0..ny).step_by(S) {
        for j in (0..nx).step_by(S) {
            let i = y * nx + j;
            let pred = if j >= S {
                x[i - S]
            } else if y >= S {
                x[i - S * nx]
            } else {
                0.0
            };
            let r = rc::residual(&mut dec, &mut p, &lay.res, lay.nc - 1, 0);
            x[i] = pred + r as f64 * step;
        }
    }
    let g = Grid {
        tn: 1,
        yn: ny,
        xn: nx,
        yx: ny * nx,
        per: false,
    };
    let mut row = crate::blob::alloc(nx / 2, (0.0, 0.0, 0usize))?;
    for lvl in 0..S.ilog2() as usize {
        let s = S >> lvl;
        plane_pass::<1>(
            &mut dec,
            &mut p,
            x,
            &g,
            s,
            (lvl * NP + 1) * NG,
            step,
            &mut row,
        );
        plane_pass::<2>(
            &mut dec,
            &mut p,
            x,
            &g,
            s,
            (lvl * NP + 2) * NG,
            step,
            &mut row,
        );
    }
    Ok(dec.position())
}

// All neighbours are from a previous pass. Prepare one row of predictors
// before running the serial range coder and error feedback. Only the
// unchanging part is moved, so feedback still sees strict raster order.
#[allow(clippy::too_many_arguments)]
fn plane_pass<const PASS: usize>(
    dec: &mut Decoder,
    p: &mut [Prob],
    x: &mut [f64],
    g: &Grid,
    s: usize,
    base: usize,
    step: f64,
    buffer: &mut [(f64, f64, usize)],
) {
    let h = s / 2;
    let (y0, ys, x0) = if PASS == 1 { (h, s, 0) } else { (0, h, h) };
    let n = if PASS == 1 { g.yn } else { g.xn };
    let mut e0 = 1e-3;
    let mut e1 = 1e-3;
    let lay = layout(HIER2);

    for y in (y0..g.yn).step_by(ys) {
        let len = g.xn / s;
        let begin = y * g.xn + x0;
        let stride = if PASS == 1 { g.xn * h } else { h };
        // Vertical neighbours are available for entire rows. Horizontally,
        // the first point and the last two may lack a neighbour.
        let interior = if PASS == 1 {
            if y >= 3 * h && y + 3 * h < n {
                0..len
            } else {
                0..0
            }
        } else {
            1..len.saturating_sub(2).max(1)
        };
        for j0 in (0..interior.start).chain(interior.end..len) {
            let j = x0 + j0 * s;
            let i = y * g.xn + j;
            let u = if PASS == 1 { y } else { j };
            let (ha, hc, hd) = (u >= 3 * h, u + h < n, u + 3 * h < n);
            let (a, b, c, d) = fetch::<PASS>(x, i, j, h, g, ha, hc, hd);
            let (cub, lin) = interp(a, b, c, d, ha, hc, hd);
            let gg = if hc {
                ((b - c).abs() * 0.5 + (cub - lin).abs() * 2.0) / step
            } else {
                (cub - lin).abs() / step + 1.0
            };
            let cc = base + rough(gg);
            buffer[j0] = (cub, lin, cc);
        }
        if !interior.is_empty() {
            let pos = begin + interior.start * s;
            let extent = (interior.len() - 1) * s + 1;
            let a = &x[pos - 3 * stride..][..extent];
            let b = &x[pos - stride..][..extent];
            let c = &x[pos + stride..][..extent];
            let d = &x[pos + 3 * stride..][..extent];
            for (j, out) in buffer[interior].iter_mut().enumerate() {
                let i = j * s;
                let (cub, lin) = interp(a[i], b[i], c[i], d[i], true, true, true);
                let gg = ((b[i] - c[i]).abs() * 0.5 + (cub - lin).abs() * 2.0) / step;
                *out = (cub, lin, base + rough(gg));
            }
        }
        let mut i = begin;
        for &(cub, lin, cc) in &buffer[..len] {
            let w0 = 1.0 / (e0 * e0);
            let w1 = 1.0 / (e1 * e1);
            let pred = (w0 * cub + w1 * lin) / (w0 + w1);
            let r = rc::residual(dec, p, &lay.res, cc, 0);
            let v = pred + r as f64 * step;
            x[i] = v;
            i += s;
            e0 = 0.98 * e0 + 0.02 * (v - cub).abs() + 1e-12;
            e1 = 0.98 * e1 + 0.02 * (v - lin).abs() + 1e-12;
        }
    }
}

#[cfg(test)]
mod plane_tests {
    use super::*;

    #[test]
    fn bucket_ties_and_neighbors() {
        for t in [0.1_f64, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0] {
            for bits in t.to_bits() - 1..=t.to_bits() + 1 {
                let v = f64::from_bits(bits);
                assert_eq!(rough(v), gb(v));
            }
        }
        for v in [0.0, f64::MIN_POSITIVE, f64::MAX] {
            assert_eq!(rough(v), gb(v));
        }
    }

    #[test]
    fn dense_planes_match_general_decoder() {
        let rules = Rules::default();
        let (lo, hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for (ny, nx) in [
            (16, 16),
            (16, 256),
            (256, 16),
            (32, 48),
            (48, 96),
            (256, 256),
        ] {
            let shape = (1, ny, nx);
            let mask = vec![false; ny * nx];
            for eb in [1e-12, 0.005, 0.02, 0.1, 1e6] {
                let mut x: Vec<_> = (0..ny * nx)
                    .map(|i| (i as f64 * 0.013).sin() * 110.0 + ((i * 11) % 23) as f64 * 0.07)
                    .collect();
                let stream = encode::<HIER2>(shape, &mask, eb, lo, hi, &rules, None, &mut x);
                for bytes in [&stream[..], &stream[..stream.len() / 2], &[]] {
                    let mut reference = vec![0.; x.len()];
                    let consumed = run::<HIER2, _>(
                        Decoder::new(bytes),
                        shape,
                        &mask,
                        eb,
                        lo,
                        hi,
                        &rules,
                        None,
                        &mut reference,
                    )
                    .position();
                    let mut got = vec![f64::NAN; x.len()];
                    let actual =
                        decode::<HIER2>(bytes, shape, &mask, eb, lo, hi, &rules, None, &mut got)
                            .unwrap();
                    assert_eq!(actual, consumed);
                    for (i, (a, b)) in reference.iter().zip(&got).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{shape:?} at {i} with eb {eb}");
                    }
                }
            }
        }
    }
}
