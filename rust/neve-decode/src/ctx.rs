//! `ctx` (neve/ctx.py, integer lattice, blended 3-D predictors) and `ctx3`
//! (neve/ctx3.py, predict-then-quantise on floats). Neither is used by the published
//! dataset (which is hier2), but a blob may name either, so both are decoded here.
//!
//! numba arithmetic is mirrored exactly, including float32 storage of the per-point
//! error arrays and float32 sums of four float32 neighbours (numba keeps
//! float32 + float32 in float32) before the sum is added to a float64.

use crate::blob::alloc;
use crate::rc::{self, Decoder, ResLayout};
use crate::{Error, Result};

/// x and mask hold T*Y*X values; returns (Y*X, T*Y*X).
fn sizes(shape: (usize, usize, usize), mask: &[bool]) -> Result<(usize, usize)> {
    let (tn, yn, xn) = shape;
    match yn.checked_mul(xn).and_then(|yx| Some((yx, yx.checked_mul(tn)?))) {
        Some((yx, n)) if n == mask.len() && K.checked_mul(yx).is_some() => Ok((yx, n)),
        _ => Err(Error::Format(format!(
            "shape {shape:?} does not match the mask ({} values)",
            mask.len()
        ))),
    }
}

const K: usize = 6;

#[inline(always)]
fn med_i(a: i64, b: i64, c: i64) -> i64 {
    let mx = if a > b { a } else { b };
    let mn = if a < b { a } else { b };
    if c >= mx {
        return mn;
    }
    if c <= mn {
        return mx;
    }
    a.wrapping_add(b).wrapping_sub(c)
}

#[inline(always)]
fn med_f(a: f64, b: f64, c: f64) -> f64 {
    let mx = if a > b { a } else { b };
    let mn = if a < b { a } else { b };
    if c >= mx {
        return mn;
    }
    if c <= mn {
        return mx;
    }
    a + b - c
}

/// Causal neighbours A (left, or up in column 0), B (up), C (up-left), D (up-right,
/// wrapping in x). None for the very first cell of a frame.
#[inline(always)]
#[allow(clippy::type_complexity)]
fn neigh(
    y: usize,
    x: usize,
    xn: usize,
) -> Option<(
    (usize, usize),
    (usize, usize),
    (usize, usize),
    (usize, usize),
)> {
    if y == 0 && x == 0 {
        return None;
    }
    let a = if x > 0 { (y, x - 1) } else { (y - 1, x) };
    if y > 0 {
        let b = (y - 1, x);
        let c = if x > 0 { (y - 1, x - 1) } else { (y - 1, x) };
        let d = (y - 1, (x + 1) % xn);
        Some((a, b, c, d))
    } else {
        Some((a, a, a, a))
    }
}

// ------------------------------------------------------------------------- ctx

const CTX_NA: usize = 11;
const CTX_NS: usize = 4;
const CTX_NC: usize = CTX_NA * CTX_NS;
const CTX_LAYOUT: ResLayout = ResLayout {
    s0: CTX_NC,
    nsign: 3,
    e0: CTX_NC + CTX_NC * 3,
    m0: CTX_NC + CTX_NC * 3 + CTX_NC * 64,
};
const CTX_NPROB: usize = CTX_LAYOUT.m0 + 64 * 64;

/// Activity bucket. A valid stream's activity (a sum of absolute residuals) is never
/// negative; one wrapped by impossible residuals of a corrupt stream counts as the
/// largest (the digest check then refuses the blob).
fn abucket(a: i64) -> usize {
    if a < 0 {
        10
    } else if a <= 2 {
        a as usize
    } else if a <= 4 {
        3
    } else if a <= 7 {
        4
    } else if a <= 12 {
        5
    } else if a <= 20 {
        6
    } else if a <= 35 {
        7
    } else if a <= 60 {
        8
    } else if a <= 100 {
        9
    } else {
        10
    }
}

fn sbucket(s: i64) -> usize {
    if s == 0 {
        0
    } else if s <= 2 {
        1
    } else if s <= 6 {
        2
    } else {
        3
    }
}

/// Decode a ctx stream into integers q (T*Y*X). The caller multiplies by 2*eb.
/// Integer arithmetic wraps (as numba's int64 does): only a corrupt stream can
/// overflow it, and the blob digest then refuses the result.
pub fn decode_ints(
    payload: &[u8],
    shape: (usize, usize, usize),
    mask: &[bool],
) -> Result<Vec<i64>> {
    let (tn, yn, xn) = shape;
    let (yx, n) = sizes(shape, mask)?;
    let mut q = alloc(n, 0i64)?;
    let mut d = Decoder::new(payload);
    let mut pr = rc::probs(CTX_NPROB);
    let mut rcur = alloc(yx, 0i64)?;
    let mut rprev = alloc(yx, 0i64)?;
    let mut ecur = alloc(K * yx, 0f32)?;
    let mut eprev = alloc(K * yx, 0f32)?;
    let mut bsum = vec![0i64; CTX_NC * 3];
    let mut bcnt = vec![0i64; CTX_NC * 3];
    let mut p = [0f64; K];
    for t in 0..tn {
        let base = t * yx;
        for y in 0..yn {
            for x in 0..xn {
                let nb = neigh(y, x, xn);
                let at = |yy: usize, xx: usize| yy * xn + xx;
                let nk;
                if t > 0 {
                    let pv = q[base - yx + y * xn + x];
                    let (a, b, c, dd, da, db, dc, ddd);
                    match nb {
                        None => {
                            a = pv;
                            b = pv;
                            c = pv;
                            da = 0;
                            db = 0;
                            dc = 0;
                            ddd = 0;
                        }
                        Some((na, nb_, nc, nd)) => {
                            let (ia, ib, ic, id) = (
                                at(na.0, na.1),
                                at(nb_.0, nb_.1),
                                at(nc.0, nc.1),
                                at(nd.0, nd.1),
                            );
                            a = q[base + ia];
                            b = q[base + ib];
                            c = q[base + ic];
                            dd = q[base + id];
                            da = a.wrapping_sub(q[base - yx + ia]);
                            db = b.wrapping_sub(q[base - yx + ib]);
                            dc = c.wrapping_sub(q[base - yx + ic]);
                            ddd = dd.wrapping_sub(q[base - yx + id]);
                        }
                    }
                    p[0] = pv as f64;
                    p[1] = pv.wrapping_add(da).wrapping_add(db).wrapping_sub(dc) as f64;
                    p[2] = pv.wrapping_add(med_i(da, db, dc)) as f64;
                    p[3] = pv as f64
                        + 0.25 * (da.wrapping_add(db).wrapping_add(db).wrapping_add(ddd) as f64);
                    p[4] = med_i(a, b, c) as f64;
                    p[5] = if t > 1 {
                        pv.wrapping_mul(2).wrapping_sub(q[base - 2 * yx + y * xn + x]) as f64
                    } else {
                        pv as f64
                    };
                    nk = K;
                } else {
                    let (a, b, c, dd) = match nb {
                        None => (0, 0, 0, 0),
                        Some((na, nb_, nc, nd)) => (
                            q[base + at(na.0, na.1)],
                            q[base + at(nb_.0, nb_.1)],
                            q[base + at(nc.0, nc.1)],
                            q[base + at(nd.0, nd.1)],
                        ),
                    };
                    p[0] = a as f64;
                    p[1] = b as f64;
                    p[2] = a.wrapping_add(b).wrapping_sub(c) as f64;
                    p[3] = med_i(a, b, c) as f64;
                    p[4] = 0.5 * (a.wrapping_add(dd) as f64);
                    p[5] = a as f64;
                    nk = 5;
                }
                let mut sw = 0.0f64;
                let mut swp = 0.0f64;
                let mut pmin = p[0];
                let mut pmax = p[0];
                for k in 0..nk {
                    let mut e = 0.0f64;
                    if let Some((na, nb_, nc, nd)) = nb {
                        let o = k * yx;
                        let s32: f32 = ecur[o + at(na.0, na.1)]
                            + ecur[o + at(nb_.0, nb_.1)]
                            + ecur[o + at(nc.0, nc.1)]
                            + ecur[o + at(nd.0, nd.1)];
                        e += s32 as f64;
                    }
                    if t > 0 {
                        e += eprev[k * yx + y * xn + x] as f64;
                    }
                    let w = 1.0 / ((e + 0.3) * (e + 0.3));
                    sw += w;
                    swp += w * p[k];
                    if p[k] < pmin {
                        pmin = p[k];
                    }
                    if p[k] > pmax {
                        pmax = p[k];
                    }
                }
                let pred0 = (swp / sw + 0.5).floor() as i64;
                let mut act: i64 = 0;
                let mut sl = 0usize;
                if let Some((na, nb_, nc, nd)) = nb {
                    let ra = rcur[at(na.0, na.1)];
                    act = act
                        .wrapping_add(ra.wrapping_abs())
                        .wrapping_add(rcur[at(nb_.0, nb_.1)].wrapping_abs())
                        .wrapping_add(rcur[at(nc.0, nc.1)].wrapping_abs())
                        .wrapping_add(rcur[at(nd.0, nd.1)].wrapping_abs());
                    sl = if ra == 0 {
                        0
                    } else if ra > 0 {
                        1
                    } else {
                        2
                    };
                }
                if t > 0 {
                    act = act.wrapping_add(rprev[y * xn + x].wrapping_abs());
                }
                let c = abucket(act) * CTX_NS + sbucket((pmax - pmin + 0.5) as i64);
                let bc = c * 3 + sl;
                let mut corr = 0i64;
                if bcnt[bc] > 0 {
                    corr = (bsum[bc] as f64 / bcnt[bc] as f64 + 0.5).floor() as i64;
                }
                let pred = pred0.wrapping_add(corr);
                let i = base + y * xn + x;
                if mask[i] {
                    q[i] = pred;
                    rcur[y * xn + x] = 0;
                    for k in 0..nk {
                        ecur[k * yx + y * xn + x] = 0.0;
                    }
                    continue;
                }
                let r = rc::residual(&mut d, &mut pr, &CTX_LAYOUT, c, sl);
                q[i] = pred.wrapping_add(r);
                let v = q[i];
                rcur[y * xn + x] = r;
                for k in 0..nk {
                    ecur[k * yx + y * xn + x] = (v as f64 - p[k]).abs() as f32;
                }
                bsum[bc] = bsum[bc].wrapping_add(v.wrapping_sub(pred0));
                bcnt[bc] += 1;
                if bcnt[bc] >= 128 {
                    bsum[bc] = bsum[bc].div_euclid(2); // Python floor division
                    bcnt[bc] = bcnt[bc].div_euclid(2);
                }
            }
        }
        std::mem::swap(&mut rcur, &mut rprev);
        std::mem::swap(&mut ecur, &mut eprev);
    }
    Ok(q)
}

// ------------------------------------------------------------------------- ctx3

const C3_NA: usize = 12;
const C3_NS: usize = 4;
const C3_NC: usize = C3_NA * C3_NS;
const C3_NSG: usize = 3;
const C3_LAYOUT: ResLayout = ResLayout {
    s0: C3_NC,
    nsign: C3_NSG,
    e0: C3_NC + C3_NC * C3_NSG,
    m0: C3_NC + C3_NC * C3_NSG + C3_NC * 64,
};
const C3_NPROB: usize = C3_LAYOUT.m0 + 64 * 64;

fn bucket3(a: f64) -> usize {
    const E: [f64; 11] = [0.05, 0.1, 0.18, 0.3, 0.45, 0.7, 1.0, 1.5, 2.5, 4.5, 9.0];
    for (i, &e) in E.iter().enumerate() {
        if a < e {
            return i;
        }
    }
    11
}

fn sb3(s: f64) -> usize {
    if s < 0.25 {
        0
    } else if s < 0.75 {
        1
    } else if s < 2.0 {
        2
    } else {
        3
    }
}

/// Decode a ctx3 stream into x (T*Y*X float64).
pub fn decode_ctx3(
    payload: &[u8],
    shape: (usize, usize, usize),
    mask: &[bool],
    eb: f64,
    lo: f64,
    hi: f64,
) -> Result<Vec<f64>> {
    let (tn, yn, xn) = shape;
    let (yx, n) = sizes(shape, mask)?;
    let lo = lo.max(-1e308);
    let hi = hi.min(1e308);
    let mut x = alloc(n, 0f64)?;
    let step = 2.0 * eb;
    let inv = 1.0 / step;
    let mut d = Decoder::new(payload);
    let mut pr = rc::probs(C3_NPROB);
    let mut ecur = alloc(K * yx, 0f32)?;
    let mut eprev = alloc(K * yx, 0f32)?;
    let mut acur = alloc(yx, 0f32)?;
    let mut aprev = alloc(yx, 0f32)?;
    let mut bsum = vec![0f64; C3_NC * 3];
    let mut bcnt = vec![0f64; C3_NC * 3];
    let mut p = [0f64; K];
    let first = if lo > -1e300 && hi < 1e300 {
        0.5 * (lo + hi)
    } else if lo > -1e300 {
        lo
    } else {
        0.0
    };
    for t in 0..tn {
        let base = t * yx;
        for y in 0..yn {
            for xx in 0..xn {
                let nb = neigh(y, xx, xn);
                let at = |yy: usize, xc: usize| yy * xn + xc;
                let nk;
                if t > 0 {
                    let pv = x[base - yx + y * xn + xx];
                    let (a, b, c, dd, da, db, dc, ddd);
                    match nb {
                        None => {
                            a = pv;
                            b = pv;
                            c = pv;
                            da = 0.0;
                            db = 0.0;
                            dc = 0.0;
                            ddd = 0.0;
                        }
                        Some((na, nb_, nc, nd)) => {
                            let (ia, ib, ic, id) = (
                                at(na.0, na.1),
                                at(nb_.0, nb_.1),
                                at(nc.0, nc.1),
                                at(nd.0, nd.1),
                            );
                            a = x[base + ia];
                            b = x[base + ib];
                            c = x[base + ic];
                            dd = x[base + id];
                            da = a - x[base - yx + ia];
                            db = b - x[base - yx + ib];
                            dc = c - x[base - yx + ic];
                            ddd = dd - x[base - yx + id];
                        }
                    }
                    p[0] = pv;
                    p[1] = pv + da + db - dc;
                    p[2] = pv + med_f(da, db, dc);
                    p[3] = pv + 0.25 * (da + db + db + ddd);
                    p[4] = med_f(a, b, c);
                    p[5] = if t > 1 {
                        2.0 * pv - x[base - 2 * yx + y * xn + xx]
                    } else {
                        pv
                    };
                    nk = K;
                } else {
                    let (a, b, c, dd) = match nb {
                        None => (first, first, first, first),
                        Some((na, nb_, nc, nd)) => (
                            x[base + at(na.0, na.1)],
                            x[base + at(nb_.0, nb_.1)],
                            x[base + at(nc.0, nc.1)],
                            x[base + at(nd.0, nd.1)],
                        ),
                    };
                    p[0] = a;
                    p[1] = b;
                    p[2] = a + b - c;
                    p[3] = med_f(a, b, c);
                    p[4] = 0.5 * (a + dd);
                    p[5] = a;
                    nk = 5;
                }
                let mut sw = 0.0f64;
                let mut swp = 0.0f64;
                let mut pmin = p[0];
                let mut pmax = p[0];
                for k in 0..nk {
                    let mut e = 0.0f64;
                    if let Some((na, nb_, nc, nd)) = nb {
                        let o = k * yx;
                        let s32: f32 = ecur[o + at(na.0, na.1)]
                            + ecur[o + at(nb_.0, nb_.1)]
                            + ecur[o + at(nc.0, nc.1)]
                            + ecur[o + at(nd.0, nd.1)];
                        e += s32 as f64;
                    }
                    if t > 0 {
                        e += eprev[k * yx + y * xn + xx] as f64;
                    }
                    let w = 1.0 / ((e + 0.05) * (e + 0.05));
                    sw += w;
                    swp += w * p[k];
                    if p[k] < pmin {
                        pmin = p[k];
                    }
                    if p[k] > pmax {
                        pmax = p[k];
                    }
                }
                let pf0 = swp / sw;
                let mut ex = 0.0f64;
                let mut nn = 0.0f64;
                if let Some((na, nb_, nc, nd)) = nb {
                    let s32: f32 = acur[at(na.0, na.1)]
                        + acur[at(nb_.0, nb_.1)]
                        + acur[at(nc.0, nc.1)]
                        + acur[at(nd.0, nd.1)];
                    ex += s32 as f64;
                    nn += 4.0;
                }
                if t > 0 {
                    ex += 2.0 * aprev[y * xn + xx] as f64;
                    nn += 2.0;
                }
                let ex = if nn > 0.0 { ex / nn } else { 1.0 };
                let c = bucket3(ex) * C3_NS + sb3((pmax - pmin) * inv);
                let bc = c * 3;
                let mut pred = pf0;
                if bcnt[bc] > 0.0 {
                    pred += bsum[bc] / bcnt[bc];
                }
                if pred < lo + eb {
                    pred = lo;
                }
                if pred > hi - eb {
                    pred = hi;
                }
                let i = base + y * xn + xx;
                if mask[i] {
                    x[i] = pred;
                    acur[y * xn + xx] = 0.0;
                    for k in 0..nk {
                        ecur[k * yx + y * xn + xx] = 0.0;
                    }
                    continue;
                }
                let r = rc::residual(&mut d, &mut pr, &C3_LAYOUT, c, 0);
                let mut v = pred + r as f64 * step;
                if v < lo {
                    v = lo;
                }
                if v > hi {
                    v = hi;
                }
                x[i] = v;
                acur[y * xn + xx] = ((v - pf0).abs() * inv) as f32;
                for k in 0..nk {
                    ecur[k * yx + y * xn + xx] = ((v - p[k]).abs() * inv) as f32;
                }
                bsum[bc] += v - pf0;
                bcnt[bc] += 1.0;
                if bcnt[bc] >= 64.0 {
                    bsum[bc] *= 0.5;
                    bcnt[bc] *= 0.5;
                }
            }
        }
        std::mem::swap(&mut acur, &mut aprev);
        std::mem::swap(&mut ecur, &mut eprev);
    }
    Ok(x)
}
