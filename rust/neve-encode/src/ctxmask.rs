//! Context-coded bitmaps, encode side (`neve/ctxmask.py` `_encode`): count-based
//! 12-bit probabilities, 10-bit contexts shared with the decoder
//! ([`neve_decode::ctxmask::context`]), LZMA-style range coder with carry.

use neve_decode::ctxmask::{context, p0, PROB_BITS, TOP};

/// `m`: (T, H, W) map as 0/1 bytes, row-major. Returns the stream that follows the
/// b"\x02" mask tag: u32 LE cell count, then the coder's bytes.
pub fn encode(m: &[u8], shape: (usize, usize, usize)) -> Vec<u8> {
    let (tn, hn, wn) = shape;
    assert_eq!(m.len(), tn * hn * wn);
    let mut out = Vec::with_capacity(m.len() / 8 + 64);
    out.extend_from_slice(&(m.len() as u32).to_le_bytes());
    let mut n0 = [1u64; 1024];
    let mut n1 = [1u64; 1024];
    let mut low: u64 = 0;
    let mut rng: u64 = 0xFFFF_FFFF;
    let mut cache: u64 = 0;
    let mut csize: i64 = 1;
    let mut shift_low = |low: &mut u64, out: &mut Vec<u8>| {
        if *low < 0xFF00_0000 || *low >= (1u64 << 32) {
            let carry = if *low >= (1u64 << 32) { 1 } else { 0 };
            let mut c = cache;
            loop {
                out.push(((c + carry) & 0xFF) as u8);
                c = 0xFF;
                csize -= 1;
                if csize == 0 {
                    break;
                }
            }
            cache = (*low >> 24) & 0xFF;
        }
        csize += 1;
        *low = (*low << 8) & 0xFFFF_FFFF;
    };
    let hw = hn * wn;
    for t in 0..tn {
        for i in 0..hn {
            for j in 0..wn {
                let k = context(m, t, i, j, hn, wn);
                let bound = (rng >> PROB_BITS) * p0(n0[k], n1[k]);
                if m[t * hw + i * wn + j] != 0 {
                    low += bound;
                    rng -= bound;
                    n1[k] += 2;
                } else {
                    rng = bound;
                    n0[k] += 2;
                }
                while rng < TOP {
                    rng = (rng << 8) & 0xFFFF_FFFF;
                    shift_low(&mut low, &mut out);
                }
            }
        }
    }
    for _ in 0..5 {
        shift_low(&mut low, &mut out);
    }
    out
}
