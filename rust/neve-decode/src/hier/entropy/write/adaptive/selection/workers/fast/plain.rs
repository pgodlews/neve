//! Build the plain rank-three headers from raw values alone. No reference
//! payloads or precomputed dimensions, digests or lengths are required.
use super::*;

struct Headers {
    array: Vec<u8>,
    parts: Vec<(blob::Header, Vec<u8>)>,
}

fn dimensions(dst: &mut Vec<u8>, (t, y, x): (usize, usize, usize)) {
    for d in [t, y, x] {
        dst.extend(u16::try_from(d).unwrap().to_le_bytes());
    }
}

// Match the strict per-blob float32 rounding allowance in safe.py.
// Values requiring exceptions are outside this experiment.
fn effective_bound(values: &[f32], bound: f64) -> Option<f64> {
    let vmax = values.iter().map(|v| v.abs()).fold(0_f32, f32::max);
    let spacing = |v: f32| f64::from(f32::from_bits(v.to_bits() + 1) - v);
    let src = spacing(vmax);
    if src >= bound || f64::from(vmax) > (1_u64 << 40) as f64 * bound {
        return None;
    }
    let step = spacing((f64::from(vmax) + bound).min(3.0e38) as f32);
    let step = if step >= bound { src } else { step };
    Some(bound - (0.5 * step * 1.001 + 1e-300))
}

fn headers(input: &Input) -> Option<[Headers; 4]> {
    let (t, y, x) = input.shape;
    if blob::n_values(input.shape).ok()? != input.values.len()
        || t.max(y).max(x) > u16::MAX as usize
        || !input.bound.is_finite()
        || input.bound <= 0.
        || input.bound > 3.0e38
        || !input.values.iter().all(|v| v.is_finite())
    {
        return None;
    }
    effective_bound(input.values, input.bound)?;
    Some([(1, 0), (2, 5), (4, 6), (8, 7)].map(|(target, code)| {
        let mut array = b"NVA1".to_vec();
        array.extend([3, code]);
        dimensions(&mut array, input.shape);
        let depth = t.div_ceil(target);
        let parts = (0..t)
            .step_by(depth)
            .map(|start| {
                let stop = (start + depth).min(t);
                let values = &input.values[start * y * x..stop * y * x];
                let h = blob::Header {
                    method: 5,
                    shape: (depth.min(t - start), y, x),
                    eb: effective_bound(values, input.bound).unwrap(),
                    lo: f64::NEG_INFINITY,
                    hi: f64::INFINITY,
                    rules: vec![],
                    digest: [0; 8],
                };
                let mut b = blob::MAGIC.to_vec();
                b.extend(blob::VERSION.to_le_bytes());
                b.extend([0; 4]); // CRC filled during assembly
                b.push(h.method);
                dimensions(&mut b, h.shape);
                for value in [h.eb, h.lo, h.hi] {
                    b.extend(value.to_le_bytes());
                }
                b.push(0);
                (h, b)
            })
            .collect();
        Headers { array, parts }
    }))
}

fn from_raw<const ALLOW_RANS: bool>(
    input: &Input,
    scratch: &mut Workspace,
    pool: &ThreadPool,
) -> (Choice, Vec<u8>) {
    let owned = headers(input).expect("expected finite plain field");
    let layouts = owned.each_ref().map(|h| {
        let mut remaining = input.values;
        let parts = h
            .parts
            .iter()
            .map(|(header, prefix)| {
                let (values, tail) = remaining.split_at(blob::n_values(header.shape).unwrap());
                remaining = tail;
                Frame {
                    header: header.clone(),
                    prefix,
                    values,
                }
            })
            .collect();
        assert!(remaining.is_empty());
        Layout {
            prefix: &h.array,
            parts,
        }
    });
    let (c, data, _) = scratch.write::<ALLOW_RANS>(pool, input, &layouts, true);
    let y = scratch.decode(pool, &data);
    check(&y, input);
    (c, data)
}

#[test]
fn rounding_near_power_of_two() {
    let step = 2_f64.powi(-15);
    assert_eq!(
        effective_bound(&[255.99], 0.1),
        Some(0.1 - 0.5 * step * 1.001)
    );
    assert_eq!(effective_bound(&[256.], step), None);
    assert_eq!(effective_bound(&[f32::MAX], 1.), None);
}

#[test]
fn reject_unsupported_input() {
    let mut input = Input {
        values: &[0.],
        shape: (1, 1, 1),
        bound: 1.,
    };
    assert!(headers(&input).is_some());
    for shape in [(0, 1, 1), (2, 1, 1), (1, 1, usize::MAX)] {
        input.shape = shape;
        assert!(headers(&input).is_none());
    }
    input.shape = (1, 1, 1);
    for b in [f64::NAN, f64::INFINITY, 0., -0.5] {
        input.bound = b;
        assert!(headers(&input).is_none());
    }
    input.bound = 1.;
    input.values = &[f32::NAN];
    assert!(headers(&input).is_none());
    let values = vec![0.; 65536];
    input.values = &values;
    input.shape = (1, 1, 65536);
    assert!(headers(&input).is_none());
}

#[test]
fn reuse_across_shapes() {
    let workers = pool(2);
    let mut work = Workspace::default();
    for shape in [(5, 257, 257), (1, 1, 1), (3, 7, 11), (2, 1, 33333)] {
        let values: Vec<_> = (0..blob::n_values(shape).unwrap())
            .map(|i| (i % 83) as f32)
            .collect();
        let input = Input {
            values: &values,
            shape,
            bound: 0.125,
        };
        let (c, bytes) = from_raw::<false>(&input, &mut work, &workers);
        assert!(!c.ans);
        assert_eq!(&bytes[..4], b"NVA1");
        let decoded: Vec<_> = blocks(&bytes)
            .flat_map(|b| blob::decode(b, blob::Options::default()).unwrap().1)
            .collect();
        check(&decoded, &input);
        work.values.fill(f64::NAN);
        assert_eq!(work.decode(&workers, &bytes), decoded);
        let (_, trial) = from_raw::<true>(&input, &mut work, &workers);
        check(&read(&trial), &input);
    }
}

#[test]
#[ignore = "raw fields, case metadata and output directory"]
fn raw_arrays() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let out = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let workers = pool(LIMIT);
    let mut work = Workspace::default();
    for_inputs(&root, |key, x| {
        let (_, mixed) = from_raw::<true>(x, &mut work, &workers);
        let (choice, range) = from_raw::<false>(x, &mut work, &workers);
        assert!(!choice.ans);
        fs::write(out.join(format!("{key}.nva")), range).unwrap();
        fs::write(out.join(format!("{key}.trial")), mixed).unwrap();
    });
}

// Pair the two deployability options, including raw input checks, header
// construction and verification. Keep each workspace across all fields.
#[test]
#[ignore = "raw input timing"]
fn raw_speed() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let out = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let workers = pool(LIMIT);
    let mut work = [Workspace::default(), Workspace::default()];
    let mut csv = fs::File::create(out.join("raw.csv")).unwrap();
    write!(csv, "case,mode,stream_sha256").unwrap();
    for op in ["verified", "read"] {
        for run in 1..=if op == "read" { 6 } else { 4 } {
            write!(csv, ",{op}_ns_{run}").unwrap();
        }
    }
    writeln!(csv).unwrap();
    for_inputs(&root, |key, x| {
        let mut times = [[0u128; 10]; 2];
        let mut streams = [Vec::new(), Vec::new()];
        for run in 0..=4 {
            for j in 0..2 {
                let i = (run + j) % 2;
                let start = Instant::now();
                let (_, b) = if i == 0 {
                    from_raw::<false>(x, &mut work[i], &workers)
                } else {
                    from_raw::<true>(x, &mut work[i], &workers)
                };
                let ns = start.elapsed().as_nanos();
                if run == 0 {
                    streams[i] = b;
                } else {
                    times[i][run - 1] = ns;
                    assert!(b == streams[i]);
                }
            }
        }
        for run in 0..6 {
            for j in 0..2 {
                let i = (run + j) % 2;
                let start = Instant::now();
                let y = work[i].decode(&workers, &streams[i]);
                times[i][4 + run] = start.elapsed().as_nanos();
                check(&y, x);
            }
        }
        for (i, name) in ["range", "mixed"].iter().enumerate() {
            write!(
                csv,
                "{key},{name},{}",
                hash::hex(&hash::sha256(&streams[i]))
            )
            .unwrap();
            for t in times[i] {
                write!(csv, ",{t}").unwrap();
            }
            writeln!(csv).unwrap();
        }
    });
}
