//! One persistent pool for independent first-axis groups. No global pool,
//! no shared mutable codec state and no change to the envelope.
use super::*;
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};

fn pool(width: usize) -> ThreadPool {
    let workers = ThreadPoolBuilder::new().num_threads(width).build().unwrap();
    // Exclude startup even on the first measured array.
    workers.broadcast(|_| ());
    workers
}

fn pooled_read(pool: &ThreadPool, data: &[u8], direct: bool) -> Vec<f32> {
    if data[5] == 0 {
        return read(data);
    }
    let parts: Vec<_> = blocks(data).collect();
    let magic = &data[..4];
    if !direct {
        // Match the scoped decoder's separate group buffers and final copy.
        let mut groups = pool
            .install(|| {
                parts
                    .par_iter()
                    .map(|part| {
                        let mut y = Vec::new();
                        append_block(magic, part, &mut y);
                        y
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter();
        let mut out = groups.next().unwrap();
        out.reserve_exact(groups.as_slice().iter().map(Vec::len).sum());
        for group in groups {
            out.extend(group);
        }
        return out;
    }
    let dim = |i: usize| usize::from(u16::from_le_bytes([data[i], data[i + 1]]));
    let (t, y, x) = (dim(6), dim(8), dim(10));
    let depth = match data[5] {
        1 => 1,
        code @ (5..=7) => t.div_ceil(1 << (code - 4)),
        _ => unreachable!(),
    };
    let mut out = vec![0_f32; blob::n_values((t, y, x)).unwrap()];
    pool.install(|| {
        out.par_chunks_mut(depth * y * x)
            .zip_eq(parts.par_iter())
            .for_each(|(dst, part)| {
                let (values, mask, digest) = reconstruct(magic, part);
                assert_eq!(dst.len(), values.len());
                for ((slot, v), missing) in dst.iter_mut().zip(values).zip(mask) {
                    *slot = if missing { f32::NAN } else { v as f32 };
                }
                assert_eq!(hash::blake2b8_f32(dst), digest);
            });
    });
    out
}

fn pooled_encode(pool: &ThreadPool, layout: &Layout, mode: Mode) -> Vec<u8> {
    if layout.parts.len() == 1 {
        return encode::<Compact>(layout.prefix, &layout.parts, mode).0;
    }
    assert!(matches!(
        mode,
        Mode::Range | Mode::Rans | Mode::PreferRans(_)
    ));
    pool.install(|| {
        let groups: Vec<_> = layout
            .parts
            .par_iter()
            .map(|frame| {
                let mut x: Vec<f64> = frame.values.iter().copied().map(f64::from).collect();
                let mask = vec![false; x.len()];
                let (payload, trace) = if mode == Mode::Range {
                    let enc = Encoder::with_capacity(x.len() / 2 + 1024);
                    (traverse(&frame.header, &mask, enc, &mut x).finish(), None)
                } else {
                    let events = traverse(
                        &frame.header,
                        &mask,
                        Capture(Compact::allocate(x.len())),
                        &mut x,
                    )
                    .0;
                    (rans(&events), Some(events))
                };
                let y: Vec<_> = x.into_iter().map(|v| v as f32).collect();
                let mut header = frame.prefix.to_vec();
                header.extend_from_slice(&hash::blake2b8_f32(&y));
                (header, payload, trace)
            })
            .collect();
        finish_groups(layout, mode, groups)
    })
}

type Group = (Vec<u8>, Vec<u8>, Option<Compact>);

fn finish_groups(layout: &Layout, mode: Mode, groups: Vec<Group>) -> Vec<u8> {
    let mut headers = Vec::new();
    let mut payloads = Vec::new();
    let mut traces = Vec::new();
    for (header, payload, trace) in groups {
        headers.push(header);
        payloads.push(payload);
        if let Some(events) = trace {
            traces.push(events);
        }
    }
    let mut ans = mode != Mode::Range;
    if let Mode::PreferRans(cap) = mode {
        // The budget is for the whole array. Decide once, after all
        // lengths are known, and reuse events even on a parallel retry.
        if envelope_size(&payloads) > cap {
            drop(payloads);
            payloads = traces.par_iter().map(replay).collect();
            ans = false;
        }
    }
    assemble(layout.prefix, headers, payloads, ans)
}

fn load_layouts<'a>(arrays: &'a [Vec<u8>; 4], x: &'a Input) -> [Layout<'a>; 4] {
    arrays.each_ref().map(|a| Layout {
        prefix: &a[..12],
        parts: frames(a, x.values),
    })
}

fn benchmark_case(root: &Path, key: &str, x: &Input, pool: &ThreadPool, csv: &mut fs::File) {
    let arrays = [1, 2, 4, 8].map(|k| fs::read(root.join(format!("{key}-{k}.nva"))).unwrap());
    let layouts = load_layouts(&arrays, x);
    let write = |parallel| {
        let start = Instant::now();
        let (c, b, stats) = if parallel {
            select_with::<true>(x, &layouts, 2, 8, LIMIT, |layout, mode| {
                pooled_encode(pool, layout, mode)
            })
        } else {
            select(x, &layouts, 2, 8, LIMIT)
        };
        let encoded = start.elapsed().as_nanos();
        let y = if parallel {
            pooled_read(pool, &b, true)
        } else {
            read(&b)
        };
        check(&y, x);
        let total = start.elapsed().as_nanos();
        (c, b, stats, encoded, total)
    };
    let (choice, data, stats, ..) = write(false);
    let (pc, pb, ps, ..) = write(true);
    assert_eq!((choice, &stats), (pc, &ps));
    assert!(data == pb);
    assert!(data.len() * 100 <= arrays[0].len() * 108);
    if !choice.ans {
        assert!(data == arrays[choice.target.ilog2() as usize]);
    }
    let mut encoding = [[0; 2]; 4];
    let mut verified = [[0; 2]; 4];
    for (run, (enc, full)) in encoding.iter_mut().zip(&mut verified).enumerate() {
        for j in 0..2 {
            let i = (run + j) % 2;
            let (c, b, s, enc_ns, total_ns) = write(i == 1);
            assert_eq!((choice, &stats), (c, &s));
            assert!(data == b);
            enc[i] = enc_ns;
            full[i] = total_ns;
        }
    }
    let decode = |i| match i {
        0 => parallel::decode(&data, choice.target > 1),
        1 => pooled_read(pool, &data, false),
        _ => pooled_read(pool, &data, true),
    };
    let expected = digest(&read(&data));
    for i in 0..3 {
        let y = decode(i);
        check(&y, x);
        assert_eq!(digest(&y), expected);
    }
    let mut reads = [[0; 3]; 9];
    for (run, row) in reads.iter_mut().enumerate() {
        for j in 0..3 {
            let i = (j + run) % 3;
            let start = Instant::now();
            let y = decode(i);
            row[i] = start.elapsed().as_nanos();
            std::hint::black_box(y);
        }
    }
    write!(
        csv,
        "{key},{},{},{},{},{},{},{},{},{}",
        choice.target,
        choice.codec(),
        blocks(&data).count(),
        stats.passes,
        stats.replays,
        stats.skipped,
        data.len(),
        hash::hex(&hash::sha256(&data)),
        expected
    )
    .unwrap();
    for row in encoding.iter().chain(&verified) {
        for t in row {
            write!(csv, ",{t}").unwrap();
        }
    }
    for row in reads {
        for t in row {
            write!(csv, ",{t}").unwrap();
        }
    }
    writeln!(csv).unwrap();
}

#[test]
#[ignore = "requires checked 3D reference fixtures"]
fn pooled_io() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let dest = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let mut csv = fs::File::create(dest.join("pool.csv")).unwrap();
    write!(
        csv,
        "case,target,codec,groups,passes,replays,skipped,nbytes,trial_sha256,decoded_sha256"
    )
    .unwrap();
    for op in ["encode", "verified"] {
        for i in 1..=4 {
            write!(csv, ",serial_{op}_ns_{i},pool_{op}_ns_{i}").unwrap();
        }
    }
    for i in 1..=9 {
        write!(csv, ",scoped_ns_{i},joined_ns_{i},direct_ns_{i}").unwrap();
    }
    writeln!(csv).unwrap();
    let pool = pool(LIMIT);
    for_inputs(&root, |key, x| {
        benchmark_case(&root, key, x, &pool, &mut csv)
    });
}

#[test]
fn uneven_groups_share_workers_and_replay_in_order() {
    // Five planes, target four, actual depths 2 + 2 + 1.
    let mut prefixes = Vec::new();
    for depth in [2u8, 2, 1] {
        let mut prefix = b"E5C1\x03\0\0\0\0\0\x05".to_vec();
        prefix.extend_from_slice(&[depth, 0, 8, 0, 8, 0]);
        for v in [0.25, f64::NEG_INFINITY, f64::INFINITY] {
            prefix.extend_from_slice(&v.to_le_bytes());
        }
        prefix.push(0);
        prefixes.push(prefix);
    }
    let input: Vec<_> = (0..320).map(|i| ((i * 17) % 811) as f32).collect();
    let layout = Layout {
        prefix: b"NVA1\x03\x06\x05\0\x08\0\x08\0",
        parts: input
            .chunks(128)
            .zip(&prefixes)
            .map(|(values, prefix)| Frame {
                header: blob::Header {
                    method: 5,
                    shape: (values.len() / 64, 8, 8),
                    eb: 0.25,
                    lo: f64::NEG_INFINITY,
                    hi: f64::INFINITY,
                    rules: vec![],
                    digest: [0; 8],
                },
                prefix,
                values,
            })
            .collect(),
    };
    let serial = |m| encode::<Compact>(layout.prefix, &layout.parts, m).0;
    let ans = serial(Mode::Rans);
    let range = serial(Mode::Range);
    let reference = read(&range);
    assert_eq!(reference.len(), input.len());
    let mut scratch = fast::Workspace::default();
    for n in [1, 2, 4] {
        let threads = pool(n);
        for (mode, expected) in [
            (Mode::Range, &range),
            (Mode::PreferRans(ans.len()), &ans),
            (Mode::PreferRans(ans.len() - 1), &range),
            (Mode::Rans, &ans),
        ] {
            let data = pooled_encode(&threads, &layout, mode);
            assert_eq!(&data, expected);
            assert_eq!(scratch.decode(&threads, &data), reference);
            assert_eq!(pooled_read(&threads, &data, false), reference);
            assert_eq!(pooled_read(&threads, &data, true), reference);
        }
        let mut broken = ans.clone();
        broken[24 + 42] ^= 1; // Break a reconstruction digest but repair both CRCs.
        let end = 24 + u32_at(&broken, 12);
        let crc = hash::crc32(&broken[34..end]);
        broken[30..34].copy_from_slice(&crc.to_le_bytes());
        let n = broken.len() - 4;
        let crc = hash::crc32(&broken[..n]);
        broken[n..].copy_from_slice(&crc.to_le_bytes());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pooled_read(
                &threads, &broken, true
            )))
            .is_err()
        );
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || scratch.decode(&threads, &broken)
        ))
        .is_err());
        assert_eq!(scratch.decode(&threads, &ans), reference);
        assert_eq!(pooled_read(&threads, &ans, true), reference);
    }
}

#[test]
#[ignore = "one verified 128-cube write in a fresh process"]
fn peak_write() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let mut count = 0;
    visit_inputs(
        &root,
        |key| key == "16-tight",
        |key, x| {
            assert_eq!(x.shape, (128, 128, 128));
            let arrays =
                [1, 2, 4, 8].map(|k| fs::read(root.join(format!("{key}-{k}.nva"))).unwrap());
            let layouts = load_layouts(&arrays, x);
            let (choice, data, y) = match env::var("NEVE_BUFFER").unwrap().as_str() {
                "serial" => {
                    let (c, b, _) = select(x, &layouts, 2, 8, LIMIT);
                    let y = read(&b);
                    (c, b, y)
                }
                "pool" => {
                    let pool = pool(LIMIT);
                    let (c, b, _) = select_with::<true>(x, &layouts, 2, 8, LIMIT, |l, m| {
                        pooled_encode(&pool, l, m)
                    });
                    let y = pooled_read(&pool, &b, true);
                    (c, b, y)
                }
                mode @ ("slab" | "pipe") => {
                    let pool = pool(LIMIT);
                    let mut scratch = fast::Workspace::default();
                    let (c, b, _) = scratch.write::<true>(&pool, x, &layouts, mode == "pipe");
                    let y = scratch.decode(&pool, &b);
                    (c, b, y)
                }
                _ => panic!("unknown peak mode"),
            };
            check(&y, x);
            assert_eq!(
                choice,
                Choice {
                    target: 8,
                    ans: true
                }
            );
            println!("probe {} {}", data.len(), hash::hex(&hash::sha256(&data)));
            count += 1;
        },
    );
    assert_eq!(count, 1);
}

mod fast;
