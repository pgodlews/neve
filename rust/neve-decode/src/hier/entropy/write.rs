//! Verified writes at fixed layout and precision. Independent fields are
//! finite, unmasked and use no clamps, maps, exception lists or rules.
use super::*;
use std::{env, fs, io::Write, path::PathBuf};

struct Capture(Vec<Event>);

impl Coder for Capture {
    const ENCODE: bool = true;
    #[inline(always)]
    fn residual(&mut self, _: &mut [Prob], _: &ResLayout, c: usize, _: usize, r: i64) -> i64 {
        self.0.push((c, r));
        r
    }
}

struct Frame<'a> {
    header: blob::Header,
    prefix: &'a [u8],
    values: &'a [f32],
}

fn frames<'a>(array: &'a [u8], mut source: &'a [f32]) -> Vec<Frame<'a>> {
    let mut result = Vec::new();
    for b in blocks(array) {
        let (header, s) = blob::parse(b).unwrap();
        assert_eq!(header.method_name(), "hier2");
        assert!(
            header.rules.is_empty()
                && s.mask.is_empty()
                && s.outliers.is_empty()
                && s.ebmap.is_empty()
        );
        assert_eq!((header.lo, header.hi), (f64::NEG_INFINITY, f64::INFINITY));
        let (values, tail) = source.split_at(blob::n_values(header.shape).unwrap());
        source = tail;
        // Stop before the digest. CRC, digest and payload are regenerated.
        result.push(Frame {
            header,
            prefix: &b[..42],
            values,
        });
    }
    assert!(source.is_empty());
    result
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Range,
    Rans,
    Limit,
}

fn encode(prefix: &[u8], frames: &[Frame], mode: Mode) -> Vec<u8> {
    let mut blobs = Vec::new();
    let mut traces = Vec::new();
    let mut range = Vec::new();
    for frame in frames {
        let mut x: Vec<f64> = frame.values.iter().copied().map(f64::from).collect();
        let mask = vec![false; x.len()];
        if mode == Mode::Range {
            let encoder = Encoder::with_capacity(x.len() / 2 + 1024);
            range.push(traverse(&frame.header, &mask, encoder, &mut x).finish());
        } else {
            let events = traverse(
                &frame.header,
                &mask,
                Capture(Vec::with_capacity(x.len())),
                &mut x,
            )
            .0;
            if mode == Mode::Limit {
                range.push(replay(&events));
            }
            traces.push(events);
        }
        let y: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut b = frame.prefix.to_vec();
        b.extend_from_slice(&hash::blake2b8_f32(&y));
        blobs.push(b);
    }
    let elements: usize = frames.iter().map(|f| f.values.len()).sum();
    // Array header and CRC, length table, blob headers and four section lengths.
    let size = |parts: &[Vec<u8>]| {
        16 + frames.len() * (4 + 50 + 16) + parts.iter().map(Vec::len).sum::<usize>()
    };
    let mut ans = mode == Mode::Rans;
    let mut payloads = range;
    if ans || (mode == Mode::Limit && 8 * size(&payloads) >= elements) {
        let trial: Vec<_> = traces.iter().map(|e| rans(e)).collect();
        if ans || 100 * size(&trial) <= 103 * size(&payloads) {
            ans = true;
            payloads = trial;
        }
    }
    let mut data = Vec::with_capacity(size(&payloads));
    data.extend_from_slice(prefix);
    if ans {
        data[..4].copy_from_slice(b"NVX1");
    }
    for p in &payloads {
        data.extend_from_slice(&((66 + p.len()) as u32).to_le_bytes());
    }
    for (mut b, p) in blobs.into_iter().zip(payloads) {
        b.extend_from_slice(&(p.len() as u32).to_le_bytes());
        b.extend(p);
        b.extend_from_slice(&[0; 12]);
        let crc = hash::crc32(&b[10..]);
        b[6..10].copy_from_slice(&crc.to_le_bytes());
        data.extend(b);
    }
    data.extend_from_slice(&hash::crc32(&data).to_le_bytes());
    data
}

#[test]
#[ignore = "requires original float32 fields and prepared arrays"]
fn verified_writes() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let dest = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let mut out = fs::File::create(dest.join("writes.csv")).unwrap();
    const RUNS: usize = 6;
    write!(
        out,
        "corpus,stream_sha256,source_sha256,mode,trial_sha256,nbytes"
    )
    .unwrap();
    for i in 1..=RUNS {
        write!(out, ",write_ns_{i}").unwrap();
    }
    writeln!(out).unwrap();
    for corpus in ["loose", "new", "tight"] {
        let dir = root.join(corpus);
        for (index, meta) in fs::read_to_string(dir.join("cases.csv"))
            .unwrap()
            .lines()
            .skip(1)
            .enumerate()
        {
            let raw = fs::read(root.join(format!("original/{index}.f32"))).unwrap();
            let source: Vec<_> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert!(source.iter().all(|v| v.is_finite()));
            let original = fs::read(dir.join(format!("{index}.nva"))).unwrap();
            let stream = hash::hex(&hash::sha256(&original));
            let input = hash::hex(&hash::sha256(&raw));
            let eb: f64 = meta.split(',').nth(3).unwrap().parse().unwrap();
            let frames = frames(&original, &source);
            let mut times = [[0; RUNS]; 3];
            let modes = [Mode::Range, Mode::Rans, Mode::Limit];
            let mut reference = [Vec::new(), Vec::new(), Vec::new()];
            for run in 0..=RUNS {
                for j in 0..3 {
                    let k = (run + j) % 3;
                    let start = Instant::now();
                    let data = encode(&original[..12], &frames, modes[k]);
                    let y = read(&data);
                    assert_eq!(y.len(), source.len());
                    assert!(y
                        .iter()
                        .zip(&source)
                        .all(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() <= eb));
                    let ns = start.elapsed().as_nanos();
                    if run == 0 {
                        reference[k] = data;
                    } else {
                        assert_eq!(data.len(), reference[k].len());
                        assert!(data == reference[k]);
                        times[k][run - 1] = ns;
                    }
                }
            }
            assert!(reference[0] == original);
            for (k, name) in ["range", "rans", "limit"].iter().enumerate() {
                let digest = hash::hex(&hash::sha256(&reference[k]));
                write!(
                    out,
                    "{corpus},{stream},{input},{name},{digest},{}",
                    reference[k].len()
                )
                .unwrap();
                for ns in times[k] {
                    write!(out, ",{ns}").unwrap();
                }
                writeln!(out).unwrap();
            }
        }
    }
}
