//! Context-coded bitmaps (neve/ctxmask.py): a (T, H, W) boolean map, one binary
//! decision per cell, 10-bit context, count-based 12-bit probabilities, LZMA-style
//! 32-bit range coder.

use crate::Error;

const PROB_BITS: u32 = 12;
const TOP: u64 = 1 << 24;

#[inline(always)]
fn p0(n0: u64, n1: u64) -> u64 {
    ((n0 << PROB_BITS) / (n0 + n1)).clamp(1, (1 << PROB_BITS) - 1)
}

/// `b` is the stream after the b"\x02" mask tag: u32 LE cell count, then range-coder
/// bytes. Returns T*H*W booleans (true = missing).
pub fn decode(b: &[u8], shape: (usize, usize, usize)) -> Result<Vec<bool>, Error> {
    let (tn, hn, wn) = shape;
    if b.len() < 4 {
        return Err(Error::Format(
            "ctxmask: stream shorter than its count".into(),
        ));
    }
    let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    if n != tn * hn * wn {
        return Err(Error::Format(
            "ctxmask: cell count does not match the shape".into(),
        ));
    }
    let buf = &b[4..];
    let hw = hn * wn;
    let mut m = vec![0u8; tn * hw];
    let mut n0 = [1u64; 1024];
    let mut n1 = [1u64; 1024];
    let mut pos = 1usize; // first byte is the encoder's initial cache (0)
    let mut code: u64 = 0;
    for _ in 0..4 {
        let byte = buf.get(pos).copied().unwrap_or(0) as u64;
        code = (code << 8) | byte;
        pos += 1;
    }
    let mut rng: u64 = 0xFFFF_FFFF;
    for t in 0..tn {
        let cur = t * hw;
        for i in 0..hn {
            for j in 0..wn {
                let g = |o: usize, ii: usize, jj: usize| m[o + ii * wn + jj] as usize;
                let w = if j > 0 { g(cur, i, j - 1) } else { 0 };
                let nn = if i > 0 { g(cur, i - 1, j) } else { 0 };
                let nw = if i > 0 && j > 0 {
                    g(cur, i - 1, j - 1)
                } else {
                    0
                };
                let ne = if i > 0 && j + 1 < wn {
                    g(cur, i - 1, j + 1)
                } else {
                    0
                };
                let k = if t > 0 {
                    let prv = cur - hw;
                    let p = g(prv, i, j);
                    let pw = if j > 0 { g(prv, i, j - 1) } else { 0 };
                    let pe = if j + 1 < wn { g(prv, i, j + 1) } else { 0 };
                    let pn = if i > 0 { g(prv, i - 1, j) } else { 0 };
                    let ps = if i + 1 < hn { g(prv, i + 1, j) } else { 0 };
                    w | (nn << 1)
                        | (nw << 2)
                        | (ne << 3)
                        | (p << 4)
                        | (pw << 5)
                        | (pe << 6)
                        | (pn << 7)
                        | (ps << 8)
                } else {
                    w | (nn << 1) | (nw << 2) | (ne << 3) | (1 << 9)
                };
                let bound = (rng >> PROB_BITS) * p0(n0[k], n1[k]);
                if code < bound {
                    rng = bound;
                    n0[k] += 2;
                } else {
                    code -= bound;
                    rng -= bound;
                    m[cur + i * wn + j] = 1;
                    n1[k] += 2;
                }
                while rng < TOP {
                    rng = (rng << 8) & 0xFFFF_FFFF;
                    let byte = buf.get(pos).copied().unwrap_or(0) as u64;
                    code = ((code << 8) | byte) & 0xFFFF_FFFF;
                    pos += 1;
                }
            }
        }
    }
    Ok(m.into_iter().map(|v| v != 0).collect())
}
