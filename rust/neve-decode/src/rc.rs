//! The adaptive binary range decoder shared by the payload codecs (ctx, ctx3, hier,
//! hier2, varbound): `neve/ctx.py` `_bit` in decode mode.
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
        while self.range < TOP {
            self.range <<= 8;
            let b = if self.pos < self.buf.len() {
                self.buf[self.pos]
            } else {
                0
            };
            self.pos += 1;
            self.code = (self.code << 8) | b as u32;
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
