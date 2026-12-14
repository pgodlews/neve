//! Finite plain hier2 trials. Scratch is owned by one caller, never a
//! global cache. Only the layout headers of trusted fixtures are reused.
use super::*;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};

const BATCH: usize = 8192;
struct Producer {
    events: Compact,
    free: Receiver<Compact>,
    ready: SyncSender<Compact>,
    used: usize,
}

impl Coder for Producer {
    const ENCODE: bool = true;
    #[inline(always)]
    fn residual(&mut self, _: &mut [Prob], _: &ResLayout, c: usize, _: usize, r: i64) -> i64 {
        self.events.record((c, r));
        self.used += 1;
        if self.used == BATCH {
            let next = self.free.recv().unwrap();
            self.ready
                .send(std::mem::replace(&mut self.events, next))
                .unwrap();
            self.used = 0;
        }
        r
    }
}

// Keep a single probability state and range stream across batches. The
// producer and consumer run before any grouped work, on two CPUs at most.
fn pipeline(h: &blob::Header, mask: &[bool], x: &mut [f64]) -> Vec<u8> {
    let n = x.len();
    let (ready, take) = sync_channel::<Compact>(3);
    let (give, free) = sync_channel(3);
    for _ in 0..2 {
        give.send(Compact::allocate(BATCH)).unwrap();
    }
    std::thread::scope(|scope| {
        let writer = scope.spawn(move || {
            let model = layout(HIER2);
            let mut probs = rc::probs(model.nprob);
            let mut coder = Encoder::with_capacity(n / 2 + 1024);
            for mut chunk in take {
                for (c, v) in chunk.pairs() {
                    coder.residual(&mut probs, &model.res, c, 0, v);
                }
                chunk.clear();
                // The producer may already have completed.
                let _ = give.send(chunk);
            }
            coder.finish()
        });
        let producer = Producer {
            events: Compact::allocate(BATCH),
            free,
            ready,
            used: 0,
        };
        let Producer {
            events,
            ready,
            used,
            ..
        } = traverse(h, mask, producer, x);
        if used > 0 {
            ready.send(events).unwrap();
        }
        drop(ready);
        writer.join().unwrap()
    })
}

// Feed little-endian float32 reconstruction bytes directly into BLAKE2b.
fn seal(frame: &Frame, x: &[f64]) -> Vec<u8> {
    let mut h = hash::Blake2b::new(8);
    let mut buf = [0u8; 4096];
    for part in x.chunks(1024) {
        for (v, dst) in part.iter().zip(buf.chunks_exact_mut(4)) {
            dst.copy_from_slice(&(*v as f32).to_le_bytes());
        }
        h.update(&buf[..4 * part.len()]);
    }
    let mut b = frame.prefix.to_vec();
    b.extend(h.finish());
    b
}

fn group(frame: &Frame, x: &mut [f64], mask: &[bool], mode: Mode, pipe: bool) -> Group {
    assert_eq!(x.len(), frame.values.len());
    for (dst, &v) in x.iter_mut().zip(frame.values) {
        *dst = f64::from(v);
    }
    let mask = &mask[..x.len()];
    let (payload, trace) = if mode == Mode::Range {
        let data = if pipe && x.len() >= 4 * BATCH {
            pipeline(&frame.header, mask, x)
        } else {
            let enc = Encoder::with_capacity(x.len() / 2 + 1024);
            traverse(&frame.header, mask, enc, x).finish()
        };
        (data, None)
    } else {
        let events = traverse(&frame.header, mask, Capture(Compact::allocate(x.len())), x).0;
        (rans(&events), Some(events))
    };
    (seal(frame, x), payload, trace)
}

#[derive(Default)]
pub(super) struct Workspace {
    values: Vec<f64>,
    mask: Vec<bool>,
}

impl Workspace {
    fn resize(&mut self, n: usize) {
        self.values.resize(n, 0.);
        self.mask.resize(n, false);
    }
    pub(super) fn write<const ALLOW_RANS: bool>(
        &mut self,
        pool: &ThreadPool,
        x: &Input,
        layouts: &[Layout],
        pipe: bool,
    ) -> (Choice, Vec<u8>, Stats) {
        self.resize(x.values.len());
        select_with::<ALLOW_RANS>(x, layouts, 2, 8, LIMIT, |l, m| {
            if l.parts.len() == 1 {
                let g = group(&l.parts[0], &mut self.values, &self.mask, m, pipe);
                return finish_groups(l, m, vec![g]);
            }
            pool.install(|| {
                let size = l.parts[0].values.len();
                let groups = self
                    .values
                    .par_chunks_mut(size)
                    .zip_eq(l.parts.par_iter())
                    .map(|(dst, f)| group(f, dst, &self.mask, m, false))
                    .collect();
                finish_groups(l, m, groups)
            })
        })
    }
    pub(super) fn decode(&mut self, pool: &ThreadPool, data: &[u8]) -> Vec<f32> {
        let parts: Vec<_> = blocks(data).collect();
        let dim = |i: usize| usize::from(u16::from_le_bytes([data[i], data[i + 1]]));
        let (t, y, x) = (dim(6), dim(8), dim(10));
        let n = blob::n_values((t, y, x)).unwrap();
        self.resize(n);
        let depth = match data[5] {
            0 => t,
            k @ (5..=7) => t.div_ceil(1 << (k - 4)),
            _ => unreachable!(),
        };
        let mut result = vec![0.; n];
        let decode = |dst: &mut [f32], scratch: &mut [f64], b: &[u8]| {
            let (h, s) = blob::parse(b).unwrap();
            assert!(
                s.mask.is_empty()
                    && s.ebmap.is_empty()
                    && s.outliers.is_empty()
                    && h.rules.is_empty()
            );
            assert_eq!(blob::n_values(h.shape).unwrap(), dst.len());
            let mask = &self.mask[..dst.len()];
            match &data[..4] {
                b"NVA1" => {
                    traverse(&h, mask, Decoder::new(s.payload), scratch);
                }
                b"NVX1" => {
                    let a = traverse(&h, mask, Ans::new(s.payload), scratch);
                    assert!(a.data.is_empty() && a.state == 1 << 16);
                }
                _ => unreachable!(),
            }
            for (v, &r) in dst.iter_mut().zip(scratch.iter()) {
                *v = r as f32;
            }
            assert_eq!(hash::blake2b8_f32(dst), h.digest);
        };
        if parts.len() == 1 {
            decode(&mut result, &mut self.values, parts[0]);
        } else {
            let size = depth * y * x;
            pool.install(|| {
                result
                    .par_chunks_mut(size)
                    .zip_eq(self.values.par_chunks_mut(size))
                    .zip_eq(parts.par_iter())
                    .for_each(|((dst, scratch), b)| decode(dst, scratch, b))
            });
        }
        result
    }
}

#[test]
fn queue_boundaries() {
    for n in [BATCH - 1, BATCH, BATCH + 1, 5 * BATCH] {
        let h = blob::Header {
            method: 5,
            shape: (1, 1, n),
            eb: 0.01,
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            rules: Vec::new(),
            digest: [0; 8],
        };
        let mut x: Vec<_> = (0..n).map(|i| ((i * 107) % 1009) as f64).collect();
        let mut y = x.clone();
        let mask = vec![false; n];
        let expected = traverse(&h, &mask, Encoder::new(), &mut x).finish();
        assert_eq!(pipeline(&h, &mask, &mut y), expected);
        assert_eq!(x, y);
    }
}

#[test]
#[ignore = "requires prepared reference fields"]
fn fast_io() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let dest = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let pool = pool(LIMIT);
    let mut csv = fs::File::create(dest.join("fast.csv")).unwrap();
    write!(
        csv,
        "case,mode,target,codec,nbytes,trial_sha256,decoded_sha256,max_error"
    )
    .unwrap();
    for op in ["encode", "verified", "read"] {
        for i in 1..=if op == "read" { 6 } else { 3 } {
            write!(csv, ",{op}_ns_{i}").unwrap();
        }
    }
    writeln!(csv).unwrap();
    for_inputs(&root, |key, x| {
        let arrays = [1, 2, 4, 8].map(|k| fs::read(root.join(format!("{key}-{k}.nva"))).unwrap());
        let layouts = load_layouts(&arrays, x);
        let mut work = Workspace::default();
        let mut reference = None;
        let mut times = [[0u128; 12]; 3];
        for round in 0..=3 {
            for j in 0..3 {
                let i = (round + j) % 3;
                let start = Instant::now();
                let (c, b, s) = if i == 0 {
                    select_with::<true>(x, &layouts, 2, 8, LIMIT, |l, m| pooled_encode(&pool, l, m))
                } else {
                    work.write::<true>(&pool, x, &layouts, i == 2)
                };
                let enc = start.elapsed().as_nanos();
                let y = if i == 0 {
                    pooled_read(&pool, &b, true)
                } else {
                    work.decode(&pool, &b)
                };
                check(&y, x);
                let full = start.elapsed().as_nanos();
                if round > 0 {
                    times[i][round - 1] = enc;
                    times[i][round + 2] = full;
                }
                if let Some((ref_c, ref_b, ref_s)) = &reference {
                    assert!(ref_b == &b && ref_c == &c && ref_s == &s);
                } else {
                    assert!(100 * b.len() <= 108 * arrays[0].len());
                    reference = Some((c, b, s));
                }
            }
        }
        let (c, b, _) = reference.unwrap();
        // Poison stale predictions before decoding a fresh stream.
        work.values.fill(f64::NAN);
        let y = work.decode(&pool, &b);
        check(&y, x);
        let sha = digest(&y);
        assert_eq!(sha, digest(&read(&b)));
        let error = y
            .iter()
            .zip(x.values)
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .fold(0., f64::max);
        for run in 0..6 {
            for j in 0..2 {
                let i = (run + j) % 2;
                let start = Instant::now();
                let y = if i == 0 {
                    pooled_read(&pool, &b, true)
                } else {
                    work.decode(&pool, &b)
                };
                times[i][6 + run] = start.elapsed().as_nanos();
                std::hint::black_box(y);
            }
        }
        for (i, name) in ["pool", "slab", "pipe"].iter().enumerate() {
            write!(
                csv,
                "{key},{name},{},{},{},{},{sha},{error}",
                c.target,
                c.codec(),
                b.len(),
                hash::hex(&hash::sha256(&b))
            )
            .unwrap();
            for t in &times[i][..if i == 2 { 6 } else { 12 }] {
                write!(csv, ",{t}").unwrap();
            }
            if i == 2 {
                write!(csv, ",,,,,,").unwrap();
            }
            writeln!(csv).unwrap();
        }
    });
}

mod plain;
