//! Cross the residual coder and number of groups on the same input grids.
use super::*;
use std::{env, fs, io::Write, path::PathBuf, thread};

pub(super) fn decode(data: &[u8], parallel: bool) -> Vec<f32> {
    if !parallel {
        return read(data);
    }
    let mut chunks = blocks(data);
    let first = chunks.next().unwrap();
    let worker = |blob: &[u8]| {
        let mut y = Vec::new();
        append_block(&data[..4], blob, &mut y);
        y
    };
    thread::scope(|scope| {
        // The caller decodes the first group. Collect the others in plane order.
        let handles: Vec<_> = chunks.map(|b| scope.spawn(move || worker(b))).collect();
        let mut result = worker(first);
        let rest: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        result.reserve_exact(rest.iter().map(Vec::len).sum());
        for v in rest {
            result.extend(v);
        }
        result
    })
}

struct Trial {
    target: usize,
    workers: usize,
    data: Vec<u8>,
    decoded: String,
    times: [u128; 8],
}

fn trials(root: &std::path::Path, i: usize) -> Vec<Trial> {
    let mut cases = Vec::new();
    for target in [1, 4, 8] {
        let data = fs::read(root.join(format!("{i}-{target}.nva"))).unwrap();
        let n = blocks(&data).count();
        let expected: Vec<_> = blocks(&data)
            .flat_map(|b| blob::decode(b, blob::Options::default()).unwrap().1)
            .map(f32::to_bits)
            .collect();
        let mut digest = hash::Sha256::new();
        for v in &expected {
            digest.update(&v.to_le_bytes());
        }
        let decoded = hash::hex(&digest.finish());
        for stream in variants(&data).into_iter().take(2) {
            let workers: &[usize] = match target {
                1 => &[1],
                4 => &[1, n],
                _ => &[n],
            };
            for &k in workers {
                assert!(decode(&stream, k > 1)
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(expected.iter().copied()));
                cases.push(Trial {
                    target,
                    workers: k,
                    data: stream.clone(),
                    decoded: decoded.clone(),
                    times: [0; 8],
                });
            }
        }
    }
    cases
}

#[test]
#[ignore = "requires grouped arrays"]
fn grouped_reads() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let dest = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let mut csv = fs::File::create(dest.join("parallel.csv")).unwrap();
    write!(
        csv,
        "corpus,field_index,target,workers,codec,nbytes,trial_sha256,decoded_sha256"
    )
    .unwrap();
    for i in 1..=8 {
        write!(csv, ",decode_ns_{i}").unwrap();
    }
    writeln!(csv).unwrap();
    for corpus in ["loose", "new", "tight"] {
        let dir = root.join(format!("groups-{corpus}"));
        for i in 0..16 {
            let mut cases = trials(&dir, i);
            assert_eq!(cases.len(), 8);
            // The warm-up above checked the reference bytes. Each decode
            // verifies the digest of every block, including inside the timer.
            for run in 0..8 {
                for j in 0..8 {
                    let c = &mut cases[(j + run) % 8];
                    let start = Instant::now();
                    let y = decode(&c.data, c.workers > 1);
                    c.times[run] = start.elapsed().as_nanos();
                    std::hint::black_box(y);
                }
            }
            for c in cases {
                let codec = if &c.data[..4] == b"NVA1" {
                    "range"
                } else {
                    "rans"
                };
                write!(
                    csv,
                    "{corpus},{i},{},{},{codec},{},{},{}",
                    c.target,
                    c.workers,
                    c.data.len(),
                    hash::hex(&hash::sha256(&c.data)),
                    c.decoded
                )
                .unwrap();
                for ns in c.times {
                    write!(csv, ",{ns}").unwrap();
                }
                writeln!(csv).unwrap();
            }
        }
    }
}
