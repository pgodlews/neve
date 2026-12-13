//! In-memory entropy experiments. Only trusted fixtures from the benchmark
//! are accepted. None of the trial payloads are exposed to library readers.
use super::*;
use crate::{blob, hash};
use std::time::Instant;

mod events;
use events::{Compact, Events};

type Event = (usize, i64);

struct Trace<'a> {
    original: Decoder<'a>,
    events: Compact,
}

impl Coder for Trace<'_> {
    const ENCODE: bool = false;
    fn residual(&mut self, p: &mut [Prob], l: &ResLayout, c: usize, s: usize, r: i64) -> i64 {
        let v = self.original.residual(p, l, c, s, r);
        self.events.record((c, v));
        v
    }
}

fn put(out: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

#[inline]
fn get(input: &mut &[u8]) -> u64 {
    let mut n = 0;
    for shift in (0..64).step_by(7) {
        let b = input[0];
        *input = &input[1..];
        n |= u64::from(b & 127) << shift;
        if b < 128 {
            return n;
        }
    }
    panic!("invalid varint")
}

fn pack_zstd(events: &impl Events) -> Vec<u8> {
    let mut buf = Vec::with_capacity(events.pairs().len());
    for (_, v) in events.pairs() {
        put(&mut buf, ((v << 1) ^ (v >> 63)) as u64);
    }
    zstd::bulk::compress(&buf, 3).unwrap()
}

struct Packed<'a>(&'a [u8]);
impl Coder for Packed<'_> {
    const ENCODE: bool = false;
    #[inline(always)]
    fn residual(&mut self, _: &mut [Prob], _: &ResLayout, _: usize, _: usize, _: i64) -> i64 {
        let v = get(&mut self.0);
        (v >> 1) as i64 ^ -((v & 1) as i64)
    }
}

// Word-normalized rANS. The state after a symbol is in [2^16, 2^32).
// The alphabet is zero, signed magnitudes 1..3, then signed exponents.
// Bits below the leading one of a large magnitude bypass the model.
const SCALE: u32 = 10;
const TOTAL: u32 = 1 << SCALE;
const ALPHABET: usize = 131;
const ANCHOR_ID: usize = 120; // four levels, three passes, ten buckets
const ANCHOR: usize = 210;
const MODELS: usize = ANCHOR_ID + 1;

fn symbol(r: i64) -> (usize, u32) {
    let m = r.unsigned_abs();
    let (a, k) = if m < 4 {
        (m as usize, 0)
    } else {
        let k = 63 - m.leading_zeros();
        (k as usize + 2, k)
    };
    (2 * a - usize::from(r < 0), k)
}

fn normalize(count: &[u32; ALPHABET]) -> [u32; ALPHABET] {
    let sum: u64 = count.iter().map(|&v| u64::from(v)).sum();
    let mut freq = [0; ALPHABET];
    if sum == 0 {
        return freq;
    }
    let mut used = 0;
    for (f, &n) in freq.iter_mut().zip(count) {
        if n != 0 {
            *f = ((u64::from(n) * u64::from(TOTAL) + sum / 2) / sum).max(1) as u32;
            used += *f;
        }
    }
    // Correct the rounded total while keeping each observed symbol reachable.
    while used != TOTAL {
        let i = (0..ALPHABET)
            .filter(|&i| count[i] > 0 && (used < TOTAL || freq[i] > 1))
            .max_by_key(|&i| {
                let delta =
                    i64::from(count[i]) * i64::from(TOTAL) - i64::from(freq[i]) * sum as i64;
                if used < TOTAL {
                    delta
                } else {
                    -delta
                }
            })
            .unwrap();
        if used < TOTAL {
            freq[i] += 1;
            used += 1;
        } else {
            freq[i] -= 1;
            used -= 1;
        }
    }
    freq
}

type Hist = [u32; ALPHABET];

// Approximate entropy plus the cost of transmitting a short histogram.
fn cost(hist: &Hist) -> f64 {
    let n = hist.iter().sum::<u32>() as f64;
    let len = hist.iter().rposition(|&v| v > 0).unwrap() + 1;
    let mut bits = n * n.log2() + 8.0 * len as f64;
    for (i, &count) in hist[..len].iter().enumerate() {
        if count > 0 {
            let f = count as f64;
            bits -= f * f.log2();
            if i + 1 < len && f * TOTAL as f64 >= 128.0 * n {
                bits += 8.;
            }
        }
    }
    bits
}

fn clusters(events: &impl Events) -> ([u8; MODELS], Vec<Hist>) {
    let mut counts = vec![[0; ALPHABET]; MODELS];
    for (c, v) in events.pairs() {
        counts[c.min(ANCHOR_ID)][symbol(v).0] += 1;
    }
    let mut id = [255; MODELS];
    let mut merged: Vec<Hist> = Vec::new();
    let mut costs = Vec::new();
    let mut order: Vec<_> = (0..MODELS)
        .filter(|&c| counts[c].iter().any(|&n| n > 0))
        .collect();
    order.sort_by_cached_key(|&c| std::cmp::Reverse(counts[c].iter().sum::<u32>()));
    for c in order {
        let hist = counts[c];
        let mut best = cost(&hist);
        let mut index = merged.len();
        for (i, old) in merged.iter().enumerate() {
            let total = std::array::from_fn(|j| hist[j] + old[j]);
            let add = cost(&total) - costs[i];
            if add < best {
                best = add;
                index = i;
            }
        }
        id[c] = index as u8;
        if index == merged.len() {
            merged.push(hist);
            costs.push(best);
        } else {
            for (v, n) in merged[index].iter_mut().zip(hist) {
                *v += n;
            }
            costs[index] = cost(&merged[index]);
        }
    }
    (id, merged)
}

fn rans(events: &impl Events) -> Vec<u8> {
    let (id, counts) = clusters(events);
    let mut data = vec![counts.len() as u8];
    for chunk in id.chunks(8) {
        let mut present = 0;
        for (i, &v) in chunk.iter().enumerate() {
            present |= u8::from(v != 255) << i;
        }
        data.push(present);
        data.extend(chunk.iter().copied().filter(|&v| v != 255));
    }
    let mut codes = vec![[(0u32, 0u32); ALPHABET]; counts.len()];
    for (m, hist) in counts.iter().enumerate() {
        let freq = normalize(hist);
        let len = freq.iter().rposition(|&f| f != 0).map_or(0, |i| i + 1);
        data.push(len as u8);
        let mut start = 0;
        for (i, &f) in freq[..len].iter().enumerate() {
            if i + 1 < len {
                put(&mut data, u64::from(f));
            }
            codes[m][i] = (start, f);
            start += f;
        }
    }
    let mut x = 1u32 << 16;
    for (c, v) in events.pairs().rev() {
        let (s, mut bits) = symbol(v);
        let mut mag = v.unsigned_abs();
        while bits != 0 {
            let n = bits.min(16);
            if x >> (32 - n) != 0 {
                data.extend_from_slice(&(x as u16).to_le_bytes());
                x >>= 16;
            }
            x = (x << n) | (mag as u32 & ((1 << n) - 1));
            mag >>= n;
            bits -= n;
        }
        let (base, f) = codes[id[c.min(ANCHOR_ID)] as usize][s];
        if x >> (32 - SCALE) >= f {
            data.extend_from_slice(&(x as u16).to_le_bytes());
            x >>= 16;
        }
        x = ((x / f) << SCALE) + x % f + base;
    }
    data.extend_from_slice(&x.to_le_bytes());
    data
}

struct Ans<'a> {
    offset: [usize; ANCHOR + 1],
    table: Vec<u32>,
    data: &'a [u8],
    state: u32,
}

impl<'a> Ans<'a> {
    fn new(mut data: &'a [u8]) -> Self {
        let mut offset = [usize::MAX; ANCHOR + 1];
        let models = data[0] as usize;
        data = &data[1..];
        let mut table = Vec::with_capacity(models * TOTAL as usize);
        for chunk in offset[..MODELS].chunks_mut(8) {
            let present = data[0];
            data = &data[1..];
            for (i, base) in chunk.iter_mut().enumerate() {
                if present & (1 << i) != 0 {
                    *base = data[0] as usize * TOTAL as usize;
                    data = &data[1..];
                }
            }
        }
        offset[ANCHOR] = offset[ANCHOR_ID];
        for _ in 0..models {
            let len = data[0] as usize;
            data = &data[1..];
            let mut left = TOTAL;
            for s in 0..len {
                let f = if s + 1 == len {
                    left
                } else {
                    get(&mut data) as u32
                };
                assert!(f <= left);
                left -= f;
                // One load gives frequency, slot minus cumulative and symbol.
                table.extend((0..f).map(|slot| (f << 18) | (slot << 8) | s as u32));
            }
        }
        let (data, tail) = data.split_at(data.len() - 4);
        Self {
            offset,
            table,
            data,
            state: u32::from_le_bytes(tail.try_into().unwrap()),
        }
    }

    #[inline(always)]
    fn refill(&mut self, mut x: u32) {
        if x < 1 << 16 {
            let (buf, word) = self.data.split_at(self.data.len() - 2);
            self.data = buf;
            x = (x << 16) | u16::from_le_bytes(word.try_into().unwrap()) as u32;
        }
        self.state = x;
    }
}

impl Coder for Ans<'_> {
    const ENCODE: bool = false;
    #[inline(always)]
    fn residual(&mut self, _: &mut [Prob], _: &ResLayout, c: usize, _: usize, _: i64) -> i64 {
        let x = self.state;
        let cell = self.table[self.offset[c] + (x & (TOTAL - 1)) as usize];
        self.refill((cell >> 18) * (x >> SCALE) + ((cell >> 8) & (TOTAL - 1)));
        let s = cell & 255;
        let a = (s + 1) >> 1;
        let mut m = a as i64;
        if a >= 4 {
            let mut bits = a - 2;
            m = 1;
            while bits > 0 {
                let n = (bits - 1) % 16 + 1;
                m = (m << n) | (self.state & ((1 << n) - 1)) as i64;
                self.refill(self.state >> n);
                bits -= n;
            }
        }
        if s & 1 == 0 {
            m
        } else {
            m.wrapping_neg()
        }
    }
}

#[test]
fn test_symbols() {
    let mut events = vec![(ANCHOR, i64::MIN), (0, i64::MAX)];
    let mut seed = 42_u64;
    for i in 0..100_000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        events.push((i % 120, (seed as i64) >> (i % 64)));
    }
    for extra in [vec![], vec![(0, 0); 127], vec![(0, 0); 500], events] {
        let stream = rans(&extra);
        let mut reader = Ans::new(&stream);
        let raw = zstd::bulk::decompress(&pack_zstd(&extra), extra.len() * 10).unwrap();
        let mut packed = Packed(&raw);
        for (c, r) in extra {
            for actual in [
                reader.residual(&mut [], &layout(HIER2).res, c, 0, 0),
                packed.residual(&mut [], &layout(HIER2).res, c, 0, 0),
            ] {
                assert_eq!(r, actual);
            }
        }
        assert!(reader.data.is_empty() && packed.0.is_empty());
        assert_eq!(reader.state, 1 << 16);
    }
}

fn traverse<C: Coder>(h: &blob::Header, mask: &[bool], d: C, x: &mut [f64]) -> C {
    run::<HIER2, _>(
        d,
        h.shape,
        mask,
        h.eb,
        h.lo,
        h.hi,
        &Rules::default(),
        None,
        x,
    )
}

fn u32_at(data: &[u8], i: usize) -> usize {
    u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize
}

// These fixtures use stacks, slices or independent groups. Check the envelope
// and each blob as part of every read, including the original baseline.
fn blocks(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let end = data.len() - 4;
    assert_eq!(u32_at(data, end), hash::crc32(&data[..end]) as usize);
    let n = match data[5] {
        0 => 1,
        1 => u16::from_le_bytes([data[6], data[7]]) as usize,
        code @ (5..=7) => {
            let planes = u16::from_le_bytes([data[6], data[7]]) as usize;
            let depth = planes.div_ceil(1 << (code - 4));
            planes.div_ceil(depth)
        }
        _ => panic!("unsupported benchmark layout"),
    };
    let mut pos = 12 + 4 * n;
    (0..n).map(move |i| {
        let start = pos;
        pos += u32_at(data, 12 + 4 * i);
        if i + 1 == n {
            assert_eq!(pos, end);
        }
        &data[start..pos]
    })
}

fn replay(events: &impl Events) -> Vec<u8> {
    let model = layout(HIER2);
    let mut probabilities = rc::probs(model.nprob);
    let mut encoder = Encoder::new();
    for (context, value) in events.pairs() {
        encoder.residual(&mut probabilities, &model.res, context, 0, value);
    }
    encoder.finish()
}

fn variants(data: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&data[..4], b"NVA1");
    let mut streams = vec![Vec::new(); 2];
    let mut sizes = vec![Vec::new(); 2];
    for b in blocks(data) {
        let (h, s) = blob::parse(b).unwrap();
        assert_eq!(h.method_name(), "hier2");
        assert!(s.ebmap.is_empty() && s.outliers.is_empty() && h.rules.is_empty());
        assert_eq!((h.lo, h.hi), (f64::NEG_INFINITY, f64::INFINITY));
        let mask = blob::decode_mask(s.mask, h.shape).unwrap();
        let mut x = vec![0.; mask.len()];
        let trace = traverse(
            &h,
            &mask,
            Trace {
                original: Decoder::new(s.payload),
                events: Compact::allocate(mask.len()),
            },
            &mut x,
        );
        assert_eq!(replay(&trace.events), s.payload);
        let payloads = [rans(&trace.events), pack_zstd(&trace.events)];
        for (k, payload) in payloads.into_iter().enumerate() {
            // Preserve the whole original header, mask and output digest.
            // The outer trial magic identifies the replacement payload.
            let mut next = b[..50].to_vec();
            next.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            next.extend(payload);
            next.extend_from_slice(&b[54 + s.payload.len()..]);
            let crc = hash::crc32(&next[10..]);
            next[6..10].copy_from_slice(&crc.to_le_bytes());
            sizes[k].extend_from_slice(&(next.len() as u32).to_le_bytes());
            streams[k].extend(next);
        }
    }
    let mut result = vec![data.to_vec()];
    for (i, stream) in streams.into_iter().enumerate() {
        let mut trial = data[..12].to_vec();
        trial[2] = b'X';
        trial[3] = b'1' + i as u8;
        trial.extend_from_slice(&sizes[i]);
        trial.extend(stream);
        trial.extend_from_slice(&hash::crc32(&trial).to_le_bytes());
        result.push(trial);
    }
    result
}

fn read(data: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in blocks(data) {
        append_block(&data[..4], b, &mut out);
    }
    out
}

fn reconstruct(magic: &[u8], b: &[u8]) -> (Vec<f64>, Vec<bool>, [u8; 8]) {
    let (h, s) = blob::parse(b).unwrap();
    let mask = blob::decode_mask(s.mask, h.shape).unwrap();
    let mut x = vec![0.; mask.len()];
    match magic {
        b"NVA1" => {
            traverse(&h, &mask, Decoder::new(s.payload), &mut x);
        }
        b"NVX1" => {
            let ans = traverse(&h, &mask, Ans::new(s.payload), &mut x);
            assert_eq!(ans.state, 1 << 16);
            assert!(ans.data.is_empty());
        }
        b"NVX2" => {
            let raw = zstd::bulk::decompress(s.payload, mask.len() * 10).unwrap();
            let packed = traverse(&h, &mask, Packed(&raw), &mut x);
            assert!(packed.0.is_empty());
        }
        _ => unreachable!(),
    }
    (x, mask, h.digest)
}

fn append_block(magic: &[u8], b: &[u8], out: &mut Vec<f32>) {
    let (x, mask, digest) = reconstruct(magic, b);
    let at = out.len();
    out.extend(
        x.iter()
            .zip(mask)
            .map(|(&v, m)| if m { f32::NAN } else { v as f32 }),
    );
    assert_eq!(hash::blake2b8_f32(&out[at..]), digest);
}

#[test]
#[ignore = "requires prepared NVA1 fixtures"]
fn benchmark() {
    use std::{env, fs, io::Write, path::PathBuf};
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let dest = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    const REPEATS: usize = 9;
    for corpus in env::var("NEVE_ENTROPY_CASES").unwrap().split(',') {
        let dir = root.join(corpus);
        let mut csv = fs::File::create(dest.join(format!("{corpus}.csv"))).unwrap();
        write!(csv,"source,sample,field,bound,raw_bytes,stream_sha256,decoded_sha256,codec,nbytes,trial_sha256").unwrap();
        for i in 1..=REPEATS {
            write!(csv, ",decode_ns_{i}").unwrap();
        }
        writeln!(csv).unwrap();
        for (i, meta) in fs::read_to_string(dir.join("cases.csv"))
            .unwrap()
            .lines()
            .skip(1)
            .enumerate()
        {
            let data = fs::read(dir.join(format!("{i}.nva"))).unwrap();
            assert_eq!(
                meta.split(',').next_back().unwrap(),
                hash::hex(&hash::sha256(&data))
            );
            let expected: Vec<_> = blocks(&data)
                .flat_map(|b| blob::decode(b, blob::Options::default()).unwrap().1)
                .map(f32::to_bits)
                .collect();
            let streams = variants(&data);
            let hashes: Vec<_> = streams
                .iter()
                .map(|s| hash::hex(&hash::sha256(s)))
                .collect();
            let mut digest = hash::Sha256::new();
            for v in &expected {
                digest.update(&v.to_le_bytes());
            }
            let decoded = hash::hex(&digest.finish());
            let mut times = [[0; REPEATS]; 3];
            for run in 0..=REPEATS {
                for j in 0..streams.len() {
                    let k = (run + j) % streams.len();
                    let start = Instant::now();
                    let y = read(&streams[k]);
                    let ns = start.elapsed().as_nanos();
                    assert!(y.iter().map(|v| v.to_bits()).eq(expected.iter().copied()));
                    if run > 0 {
                        times[k][run - 1] = ns;
                    }
                }
            }
            for (k, name) in ["range", "rans", "zstd"].iter().enumerate() {
                write!(
                    csv,
                    "{meta},{decoded},{name},{},{}",
                    streams[k].len(),
                    hashes[k]
                )
                .unwrap();
                for ns in times[k] {
                    write!(csv, ",{ns}").unwrap();
                }
                writeln!(csv).unwrap();
            }
        }
    }
}

mod write;

mod parallel;
