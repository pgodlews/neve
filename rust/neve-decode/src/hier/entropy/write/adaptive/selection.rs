//! Capped encoding with lazy entropy fallback and optional split screening.
use super::*;

const PROBES: usize = 4096;

// Estimate the savings from referring to the preceding plane. Magnitude
// classes cost floor(log2(1 + |error| / bound)) proxy bits. For normal
// finite data the biased exponent gives this class without a logarithm.
fn continuity(x: &Input) -> i64 {
    let (t, height, width) = x.shape;
    if t < 2 || width < 3 {
        return 0;
    }
    let plane = height * width;
    let interior = (t - 1) * height * (width - 2);
    let midpoint = |i: usize| {
        let v = |j: usize| f64::from(x.values[j]);
        v(i) - (v(i - 1) + v(i + 1)) * 0.5
    };
    let class = |v: f64| ((1.0 + v.abs() / x.bound).to_bits() >> 52) as i64;
    let mut seed = 42_u64;
    let mut gain = 0;
    for _ in 0..PROBES {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pos = (seed >> 32) as usize % interior;
        let i = plane + pos / (width - 2) * width + pos % (width - 2) + 1;
        let error = midpoint(i);
        gain += class(error) - class(error - midpoint(i - plane));
    }
    gain
}

// Heuristic only. Neither an under- nor an overestimate authorizes a
// stream larger than the exact budget. Use no source or machine IDs.
fn reset_bytes(x: &Input, bytes: usize, gain: i64) -> usize {
    let rate = 8.0 * bytes as f64 / x.values.len() as f64;
    let mut estimate = 256;
    if rate < 1.0 / 16.0 || gain as f64 * 20.0 > PROBES as f64 * rate {
        let bits = (rate * 0.5).clamp(0.125, 0.875);
        estimate += (bits * (x.shape.1 * x.shape.2) as f64 / 8.0).ceil() as usize;
    }
    estimate
}

#[derive(Default, Debug, PartialEq)]
struct Stats {
    passes: usize,
    replays: usize,
    skipped: usize,
    gain: i64,
}

fn select(
    x: &Input,
    layouts: &[Layout],
    margin: usize,
    percent: u8,
    max_workers: usize,
) -> (Choice, Vec<u8>, Stats) {
    select_with::<true>(x, layouts, margin, percent, max_workers, |l, mode| {
        encode::<Compact>(l.prefix, &l.parts, mode).0
    })
}

fn select_with<const ALLOW_RANS: bool>(
    x: &Input,
    layouts: &[Layout],
    margin: usize,
    percent: u8,
    max_workers: usize,
    mut candidate: impl FnMut(&Layout, Mode) -> Vec<u8>,
) -> (Choice, Vec<u8>, Stats) {
    let joint = candidate(&layouts[0], Mode::Range);
    let mut stats = Stats {
        passes: 1,
        ..Stats::default()
    };
    let slack = (joint.len() as u128 * u128::from(percent) / 100) as usize;
    let cap = joint.len() + slack;
    let try_ans = ALLOW_RANS && 16 * joint.len() >= 3 * x.values.len();
    let reset = if margin > 0 {
        stats.gain = continuity(x);
        reset_bytes(x, joint.len(), stats.gain)
    } else {
        0
    };

    for target in x.targets(max_workers) {
        if target == 1 && !try_ans {
            break;
        }
        // Margin only affects screening. The exact final cap never changes.
        if (workers(x.shape.0, target) - 1) * reset > slack * margin {
            stats.skipped += 1;
            continue;
        }
        let layout = &layouts[target.ilog2() as usize];
        let mode = match (try_ans, target) {
            (false, _) => Mode::Range,
            (true, 1) => Mode::Rans, // Joint range is already the fallback.
            (true, _) => Mode::PreferRans(cap),
        };
        stats.passes += 1;
        let data = candidate(layout, mode);
        let ans = &data[..4] == b"NVX1";
        stats.replays += usize::from(try_ans && !ans);
        if data.len() <= cap {
            return (Choice { target, ans }, data, stats);
        }
    }
    (STACK, joint, stats)
}

#[test]
fn probe_extremes() {
    let mut input = Input {
        values: &[0., 2., 0., 0., 2., 0.],
        shape: (2, 1, 3),
        bound: 1.,
    };
    assert_eq!(continuity(&input), PROBES as i64);
    input.values = &[0., 2., 0., 0., -2., 0.];
    assert_eq!(continuity(&input), -(PROBES as i64));
    input.shape = (1, 2, 3);
    assert_eq!(continuity(&input), 0);
    assert_eq!(reset_bytes(&input, 8, 0), 256);
    input.shape = (3, 1, 2);
    assert_eq!(continuity(&input), 0);
}

fn trial(root: &Path, key: &str, x: &Input, file: &mut fs::File, margin: usize) {
    let arrays = [1, 2, 4, 8].map(|k| fs::read(root.join(format!("{key}-{k}.nva"))).unwrap());
    let layouts = arrays.each_ref().map(|a| Layout {
        prefix: &a[..12],
        parts: frames(a, x.values),
    });
    let encode_one = |c| encode_choice(&layouts, c);
    let run = |profile| {
        let start = Instant::now();
        let (c, data, stats) = if profile == 0 {
            let mut stats = Stats::default();
            let (c, b) = x.bounded(LIMIT, 8, |choice| {
                stats.passes += 1;
                encode_one(choice)
            });
            (c, b, stats)
        } else {
            select(x, &layouts, if profile == 2 { margin } else { 0 }, 8, LIMIT)
        };
        let y = read(&data);
        check(&y, x);
        let ns = start.elapsed().as_nanos();
        (c, data, stats, ns)
    };

    let refs = [0, 1, 2].map(run);
    assert_eq!(refs[0].0, refs[1].0);
    assert!(refs[0].1 == refs[1].1);
    let mut times = [[0; 3]; 3];
    for (round, row) in times.iter_mut().enumerate() {
        for j in 0..3 {
            let i = (round + j) % 3;
            let (c, data, stats, ns) = run(i);
            assert_eq!(refs[i].0, c);
            assert!(data == refs[i].1);
            assert_eq!(refs[i].2, stats);
            row[i] = ns;
        }
    }
    let mut reads = [[0; 2]; 6];
    for (round, row) in reads.iter_mut().enumerate() {
        for j in 0..2 {
            let i = (round + j) % 2;
            let (c, data, _, _) = &refs[i * 2];
            let start = Instant::now();
            let y = parallel::decode(data, c.target > 1);
            row[i] = start.elapsed().as_nanos();
            std::hint::black_box(y);
        }
    }

    // Independent controls outside the timer validate all candidate lengths
    // for the offline search audit, including those skipped by screening.
    let mut sizes = [0; 8];
    for (i, sz) in sizes.iter_mut().enumerate() {
        let c = Choice {
            target: 1 << (i / 2),
            ans: i % 2 == 1,
        };
        let data = encode_one(c);
        if !c.ans {
            assert!(data == arrays[i / 2]);
        }
        for (choice, b, ..) in &refs {
            if *choice == c {
                assert!(*b == data);
            }
        }
        *sz = data.len();
    }
    for (i, (c, b, s, _)) in refs.iter().enumerate() {
        assert!(100 * b.len() <= 108 * arrays[0].len());
        let y = parallel::decode(b, c.target > 1);
        check(&y, x);
        let name = [
            "original",
            "reuse",
            if margin == 1 { "screen" } else { "guarded" },
        ][i];
        write!(
            file,
            "{key},{name},{},{},{},{},{},{},{},{}",
            c.target,
            c.codec(),
            s.passes,
            s.replays,
            s.skipped,
            s.gain,
            hash::hex(&hash::sha256(b)),
            digest(&y)
        )
        .unwrap();
        for n in sizes {
            write!(file, ",{n}").unwrap();
        }
        for t in times {
            write!(file, ",{}", t[i]).unwrap();
        }
        for t in reads {
            if i == 1 {
                write!(file, ",").unwrap();
            } else {
                write!(file, ",{}", t[i / 2]).unwrap();
            }
        }
        writeln!(file).unwrap();
    }
}

#[test]
#[ignore = "requires finite fields and prepared reference streams"]
fn capped_writes() {
    measure(1);
}

#[test]
#[ignore = "requires separate confirmation fields"]
fn guarded_writes() {
    measure(2);
}

fn measure(margin: usize) {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let dest = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let mut file = fs::File::create(dest.join("selection.csv")).unwrap();
    write!(
        file,
        "case,profile,target,codec,passes,replays,skipped,gain,trial_sha256,decoded_sha256"
    )
    .unwrap();
    for k in [1, 2, 4, 8] {
        write!(file, ",range_{k},rans_{k}").unwrap();
    }
    for i in 1..=3 {
        write!(file, ",write_ns_{i}").unwrap();
    }
    for i in 1..=6 {
        write!(file, ",read_ns_{i}").unwrap();
    }
    writeln!(file).unwrap();
    for_inputs(&root, |key, x| trial(&root, key, x, &mut file, margin));
}

#[test]
fn fallback_at_exact_byte_boundary() {
    let mut prefix = b"E5C1\x03\0\0\0\0\0\x05\x01\0\x08\0\x08\0".to_vec();
    for d in [0.25, f64::NEG_INFINITY, f64::INFINITY] {
        prefix.extend_from_slice(&d.to_le_bytes());
    }
    prefix.push(0);
    let values: Vec<_> = (0..128).map(|i| ((i * 107) % 1000) as f32).collect();
    let frames: Vec<_> = values
        .chunks(64)
        .map(|part| Frame {
            header: blob::Header {
                method: 5,
                shape: (1, 8, 8),
                eb: 0.25,
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
                rules: vec![],
                digest: [0; 8],
            },
            prefix: &prefix,
            values: part,
        })
        .collect();
    let encode_as = |mode| encode::<Compact>(b"NVA1\x03\x05\x02\0\x08\0\x08\0", &frames, mode).0;
    let ans = encode_as(Mode::Rans);
    let range = encode_as(Mode::Range);
    assert_eq!(encode_as(Mode::PreferRans(ans.len())), ans);
    assert_eq!(encode_as(Mode::PreferRans(ans.len() - 1)), range);
    assert_eq!(read(&ans), read(&range));
}

mod workers;
