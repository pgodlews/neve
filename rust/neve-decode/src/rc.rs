//! The adaptive binary range coder shared by the payload codecs (ctx, ctx3, hier,
//! hier2, varbound): `neve/ctx.py` `_bit` and `_shift_low`. [`Decoder`] is decode
//! mode; [`Encoder`] is encode mode (used by the `neve-encode` crate). Both implement
//! [`Coder`], so a codec's traversal is written once and serves both directions.
//!
//! 32-bit LZMA-style range coder. Each context holds two 15-bit probabilities of a 0
//! bit, a fast one (adapts by 1/16) and a slow one (1/128); the coder uses their mean,
//! clamped to [48, 32768 - 48].

pub const PB: u32 = 15;
pub const ONE: u32 = 1 << PB;
const TOP: u32 = 1 << 24;

/// One context: (fast, slow) probabilities of a 0, both start at ONE / 2.
#[derive(Clone, Copy)]
pub struct Prob {
    f: u16,
    s: u16,
}

impl Default for Prob {
    fn default() -> Self {
        Prob {
            f: (ONE / 2) as u16,
            s: (ONE / 2) as u16,
        }
    }
}

pub fn probs(n: usize) -> Vec<Prob> {
    vec![Prob::default(); n]
}

pub struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
    code: u32,
    range: u32,
}

impl<'a> Decoder<'a> {
    /// The decoder primes itself with 5 bytes; the first is the encoder's initial
    /// cache byte and is shifted out. Bytes past the end of the buffer read as 0
    /// (Python/numba indexes the first five unchecked; every valid stream has >= 5).
    pub fn new(buf: &'a [u8]) -> Self {
        let mut code: u64 = 0;
        for i in 0..5 {
            let b = buf.get(i).copied().unwrap_or(0) as u64;
            code = ((code << 8) | b) & 0xFFFF_FFFF;
        }
        Decoder {
            buf,
            pos: 5,
            code: code as u32,
            range: 0xFFFF_FFFF,
        }
    }

    #[inline(always)]
    pub fn bit(&mut self, p: &mut Prob) -> u32 {
        let mut q = (p.f as u32 + p.s as u32) >> 1;
        q = q.clamp(48, ONE - 48);
        let bound = (self.range >> PB) * q;
        let bit;
        if self.code < bound {
            self.range = bound;
            bit = 0;
        } else {
            self.code -= bound;
            self.range -= bound;
            bit = 1;
        }
        // At entry range >= 2^24. With q clamped, each subrange
        // is >= 512 * 48, so at most two bytes are needed.
        if self.range < TOP {
            let n = 1 + (self.range < (TOP >> 8)) as usize;
            let b = self.buf.get(self.pos).copied().unwrap_or(0) as u32;
            self.code = (self.code << 8) | b;
            if n == 2 {
                let next = self.buf.get(self.pos + 1).copied().unwrap_or(0);
                self.code = (self.code << 8) | next as u32;
            }
            self.range <<= n * 8;
            self.pos += n;
        }
        if bit == 0 {
            p.f += ((ONE - p.f as u32) >> 4) as u16;
            p.s += ((ONE - p.s as u32) >> 7) as u16;
        } else {
            p.f -= p.f >> 4;
            p.s -= p.s >> 7;
        }
        bit
    }

    /// Bytes consumed so far (st[2] in the Python decoder).
    pub fn position(&self) -> usize {
        self.pos
    }
}

/// Encode mode of the same coder (`_bit` with enc=True, `_shift_low`, and the five
/// final `_shift_low` calls of the flush). `low` keeps the carry in bit 32.
pub struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Self {
        Self::with_capacity(1024)
    }

    pub fn with_capacity(n: usize) -> Self {
        Encoder {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(n),
        }
    }

    #[inline(never)]
    fn shift_low(&mut self) {
        let low = self.low;
        if !(0xFF00_0000..(1u64 << 32)).contains(&low) {
            let carry = (low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = (low & 0x00FF_FFFF) << 8;
    }

    #[inline(always)]
    pub fn bit(&mut self, p: &mut Prob, bit: u32) {
        let mut q = (p.f as u32 + p.s as u32) >> 1;
        q = q.clamp(48, ONE - 48);
        let bound = (self.range >> PB) * q;
        // branch-free: the bits an encoder codes are as unpredictable as the data
        let one = bit != 0;
        let mask = (one as u32).wrapping_neg(); // all ones for a 1 bit
        self.low += (bound & mask) as u64;
        self.range = if one { self.range - bound } else { bound };
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
        // 0: p += (ONE - p) >> n;  1: p -= p >> n  (both computed, one selected)
        let (f, s) = (p.f as u32, p.s as u32);
        let (f0, f1) = (f + ((ONE - f) >> 4), f - (f >> 4));
        let (s0, s1) = (s + ((ONE - s) >> 7), s - (s >> 7));
        p.f = (if one { f1 } else { f0 }) as u16;
        p.s = (if one { s1 } else { s0 }) as u16;
    }

    /// Flush (five `_shift_low`) and return the coded bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

/// One direction of the range coder. A codec traversal generic over `Coder` is
/// compiled once per direction; `ENCODE` is a constant, so each copy keeps only its
/// own branch.
pub trait Coder {
    const ENCODE: bool;
    /// Code one signed residual (see [`residual`]). Encoder: writes `r` and returns
    /// it. Decoder: ignores `r` and returns the decoded value.
    fn residual(&mut self, p: &mut [Prob], l: &ResLayout, c: usize, sctx: usize, r: i64) -> i64;
}

impl Coder for Decoder<'_> {
    const ENCODE: bool = false;
    #[inline(always)]
    fn residual(&mut self, p: &mut [Prob], l: &ResLayout, c: usize, sctx: usize, _r: i64) -> i64 {
        residual(self, p, l, c, sctx)
    }
}

impl Coder for Encoder {
    const ENCODE: bool = true;
    #[inline(always)]
    fn residual(&mut self, p: &mut [Prob], l: &ResLayout, c: usize, sctx: usize, r: i64) -> i64 {
        encode_residual(self, p, l, c, sctx, r);
        r
    }
}

/// Layout of the residual models of one codec: zero flags at Z0 + c, sign flags at
/// `s0 + c * nsign + sctx`, exponent bits at `e0 + c * 64 + i`, mantissa bits at
/// `m0 + k * 64 + j` (shared by all contexts).
#[derive(Clone, Copy)]
pub struct ResLayout {
    pub s0: usize,
    pub nsign: usize,
    pub e0: usize,
    pub m0: usize,
}

/// One signed residual: zero flag, sign, unary exponent k (at most 63), then k
/// mantissa bits below an implicit leading 1, most significant first.
#[inline(always)]
pub fn residual(d: &mut Decoder, p: &mut [Prob], l: &ResLayout, c: usize, sctx: usize) -> i64 {
    if d.bit(&mut p[c]) == 1 {
        return 0;
    }
    let neg = d.bit(&mut p[l.s0 + c * l.nsign + sctx]) == 1;
    let mut k = 0usize;
    let eb = l.e0 + c * 64;
    while k < 63 && d.bit(&mut p[eb + k]) == 1 {
        k += 1;
    }
    let mut m: i64 = 1;
    let mb = l.m0 + k * 64;
    for i in 0..k {
        // Python: for j in k-1..=0, model index k*64 + (k-1-j) = k*64 + i
        m = m.wrapping_shl(1) | d.bit(&mut p[mb + i]) as i64;
    }
    if neg {
        m.wrapping_neg()
    } else {
        m
    }
}

/// Encode one signed residual (`_res` / `_residual` with enc=True): the mirror of
/// [`residual`].
#[inline(never)]
pub fn encode_residual(
    e: &mut Encoder,
    p: &mut [Prob],
    l: &ResLayout,
    c: usize,
    sctx: usize,
    r: i64,
) {
    if r == 0 {
        e.bit(&mut p[c], 1);
        return;
    }
    e.bit(&mut p[c], 0);
    e.bit(&mut p[l.s0 + c * l.nsign + sctx], (r < 0) as u32);
    let m = r.unsigned_abs();
    // k = floor(log2(m)): the position of the leading 1
    let k = 63 - m.leading_zeros() as usize;
    let eb = l.e0 + c * 64;
    for i in 0..k {
        e.bit(&mut p[eb + i], 1);
    }
    if k < 63 {
        e.bit(&mut p[eb + k], 0);
    }
    let mb = l.m0 + k * 64;
    for i in 0..k {
        e.bit(&mut p[mb + i], ((m >> (k - 1 - i)) & 1) as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_boundaries() {
        // Exercise both branches at the one/two-byte boundary, including
        // clamped probabilities and truncated input (implicit zero bytes).
        for q in [0u16, 48, 127, 128, 129, 16384, 32640, 32641, 32768] {
            for range in [TOP, TOP + 1, TOP * 2, u32::MAX] {
                let bound = (range >> PB) * u32::from(q).clamp(48, ONE - 48);
                for code in [0, bound - 1, bound, range - 1] {
                    for buf in [&[][..], &[0xab], &[0xab, 0xcd]] {
                        let mut d = Decoder {
                            buf,
                            pos: 0,
                            code,
                            range,
                        };
                        let bit = d.bit(&mut Prob { f: q, s: q });
                        let mut r = if code < bound { bound } else { range - bound };
                        let mut c = if code < bound { code } else { code - bound };
                        let mut pos = 0;
                        while r < TOP {
                            r <<= 8;
                            c = (c << 8) | u32::from(buf.get(pos).copied().unwrap_or(0));
                            pos += 1;
                        }
                        assert_eq!(bit, u32::from(code >= bound));
                        assert_eq!((d.range, d.code, d.pos), (r, c, pos));
                    }
                }
            }
        }
    }

    /// Encoder and decoder agree on residuals of every size, through the Coder trait.
    #[test]
    fn residual_roundtrip() {
        let l = ResLayout {
            s0: 4,
            nsign: 3,
            e0: 16,
            m0: 16 + 4 * 64,
        };
        let n = l.m0 + 64 * 64;
        let mut vals: Vec<i64> = vec![
            0,
            1,
            -1,
            2,
            -2,
            3,
            1 << 20,
            -(1 << 41) + 7,
            i64::MAX,
            -i64::MAX,
        ];
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..5000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let k = (s % 50) as u32;
            vals.push(((s >> 8) as i64 % (1i64 << k).max(1)) * if s & 1 == 1 { -1 } else { 1 });
        }
        let mut pe = probs(n);
        let mut e = Encoder::new();
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(Coder::residual(&mut e, &mut pe, &l, i % 4, i % 3, v), v);
        }
        let buf = e.finish();
        let mut pd = probs(n);
        let mut d = Decoder::new(&buf);
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(
                Coder::residual(&mut d, &mut pd, &l, i % 4, i % 3, 0),
                v,
                "value {i}"
            );
        }
    }
}
