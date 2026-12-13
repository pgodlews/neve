//! Whole-array policy for trusted finite fields, with and without a byte cap.
//! The writer uses only the prepared headers, the source and its error bound.
use super::*;
use std::path::Path;

struct Input<'a> {
    values: &'a [f32],
    shape: (usize, usize, usize),
    bound: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Choice {
    target: usize,
    ans: bool,
}

const STACK: Choice = Choice {
    target: 1,
    ans: false,
};
const LIMIT: usize = 8;

impl Choice {
    fn index(self) -> usize {
        2 * self.target.ilog2() as usize + self.ans as usize
    }
    fn codec(self) -> &'static str {
        if self.ans {
            "rans"
        } else {
            "range"
        }
    }
}

fn workers(t: usize, target: usize) -> usize {
    t.div_ceil(t.div_ceil(target))
}

impl Input<'_> {
    // A cheap proxy for the fraction of spatial midpoint predictions
    // needing correction. Sample the interior of rows with replacement.
    fn rough(&self) -> bool {
        let width = self.shape.2;
        if width < 3 {
            return false;
        }
        let mut seed = 42_u64;
        let mut hits = 0;
        for _ in 0..4096 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let p = (seed >> 32) as usize % (self.values.len() / width * (width - 2));
            let i = p / (width - 2) * width + 1 + p % (width - 2);
            let x = |j: usize| f64::from(self.values[j]);
            hits += usize::from((x(i) - 0.5 * (x(i - 1) + x(i + 1))).abs() > self.bound);
        }
        hits >= 1024
    }

    fn targets(&self, max_workers: usize) -> impl Iterator<Item = usize> + '_ {
        assert!(max_workers >= 1);
        [8, 4, 2, 1].into_iter().filter(move |&k| {
            let n = workers(self.shape.0, k);
            k == 1
                || (n <= max_workers
                    && n > workers(self.shape.0, k / 2)
                    && self.values.len() / n >= 65536)
        })
    }

    fn quick(&self, max_workers: usize) -> Choice {
        let ans = self.rough();
        let cap = if ans { max_workers } else { max_workers.min(4) };
        Choice {
            target: self.targets(cap).next().unwrap(),
            ans,
        }
    }

    // Count the complete joint range stream, then try higher parallelism
    // first. Low-rate streams skip the rANS trial. Keep only the fallback
    // and the current candidate, never all layouts in the adaptive writer.
    fn bounded(
        &self,
        max_workers: usize,
        percent: u8,
        mut write: impl FnMut(Choice) -> Vec<u8>,
    ) -> (Choice, Vec<u8>) {
        let joint = write(STACK);
        let limit = joint.len() as u128 * (100 + u128::from(percent)) / 100;
        let try_ans = 16 * joint.len() >= 3 * self.values.len();
        for target in self.targets(max_workers) {
            for ans in [true, false] {
                if (ans && !try_ans) || (target == 1 && !ans) {
                    continue;
                }
                let choice = Choice { target, ans };
                let data = write(choice);
                if data.len() as u128 <= limit {
                    return (choice, data);
                }
            }
        }
        (STACK, joint)
    }
}

#[test]
fn budget_and_fallback() {
    let x = Input {
        values: &vec![1.; 1 << 19],
        shape: (16, 128, 256),
        bound: 0.01,
    };
    assert!(!x.rough());
    assert_eq!(
        x.quick(8),
        Choice {
            target: 4,
            ans: false
        }
    );
    assert_eq!(x.quick(3).target, 2);
    assert_eq!(x.quick(1), STACK);
    let (choice, data) = x.bounded(4, 8, |c| {
        assert!(c.target <= 4);
        vec![
            0;
            if c == STACK {
                100000
            } else if c.ans {
                108001
            } else {
                108000
            }
        ]
    });
    assert_eq!(
        choice,
        Choice {
            target: 4,
            ans: false
        }
    );
    assert_eq!(data.len(), 108000);
    let (choice, _) = x.bounded(8, 0, |c| {
        assert!(!c.ans);
        vec![0; if c == STACK { 500 } else { 501 }]
    });
    assert_eq!(choice, STACK);
    let y: Vec<_> = (0..1 << 19).map(|i| (i % 2) as f32).collect();
    let rough = Input { values: &y, ..x };
    assert_eq!(
        rough.quick(8),
        Choice {
            target: 8,
            ans: true
        }
    );
    assert_eq!(rough.bounded(8, 0, |_| vec![0; 100000]).0, rough.quick(8));
    assert_eq!(workers(34, 8), 7);
    assert_eq!(workers(10, 8), 5);
    let tiny = Input {
        values: &[1.; 8],
        shape: (2, 2, 2),
        bound: 0.01,
    };
    assert_eq!(tiny.quick(8), STACK);
}

struct Layout<'a> {
    prefix: &'a [u8],
    parts: Vec<Frame<'a>>,
}

fn encode_choice(layouts: &[Layout], c: Choice) -> Vec<u8> {
    let layout = &layouts[c.target.ilog2() as usize];
    let mode = if c.ans { Mode::Rans } else { Mode::Range };
    encode::<Compact>(layout.prefix, &layout.parts, mode).0
}

fn check(y: &[f32], x: &Input) {
    assert_eq!(y.len(), x.values.len());
    assert!(y
        .iter()
        .zip(x.values)
        .all(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() <= x.bound));
}

fn digest(y: &[f32]) -> String {
    let mut h = hash::Sha256::new();
    for v in y {
        h.update(&v.to_le_bytes());
    }
    hash::hex(&h.finish())
}

fn bench(root: &Path, key: &str, x: &Input, out: &mut fs::File, writes: &mut fs::File) {
    let arrays = [1, 2, 4, 8].map(|k| fs::read(root.join(format!("{key}-{k}.nva"))).unwrap());
    let layouts = arrays.each_ref().map(|a| Layout {
        prefix: &a[..12],
        parts: frames(a, x.values),
    });
    let make = |c| encode_choice(&layouts, c);
    let choices: [Choice; 8] = std::array::from_fn(|i| Choice {
        target: 1 << (i / 2),
        ans: i % 2 == 1,
    });
    let streams = choices.map(make);
    let mut hashes = Vec::new();
    for (i, data) in streams.iter().enumerate() {
        if i % 2 == 0 {
            assert!(*data == arrays[i / 2]);
        }
        assert_eq!(workers(x.shape.0, choices[i].target), blocks(data).count());
        let y = parallel::decode(data, choices[i].target > 1);
        check(&y, x);
        let sha = digest(&y);
        if i % 2 == 1 {
            assert_eq!(hashes[i - 1], sha);
        }
        hashes.push(sha);
    }
    let mut reads = [[0; 8]; 8];
    for (run, times) in reads.iter_mut().enumerate() {
        for j in 0..8 {
            let i = (j + run) % 8;
            let start = Instant::now();
            let y = parallel::decode(&streams[i], choices[i].target > 1);
            times[i] = start.elapsed().as_nanos();
            std::hint::black_box(y);
        }
    }
    for (i, c) in choices.iter().enumerate() {
        write!(
            out,
            "{key},{},{},{},{},{},{}",
            c.target,
            workers(x.shape.0, c.target),
            c.codec(),
            streams[i].len(),
            hash::hex(&hash::sha256(&streams[i])),
            hashes[i]
        )
        .unwrap();
        for t in reads.iter().map(|times| times[i]) {
            write!(out, ",{t}").unwrap();
        }
        writeln!(out).unwrap();
    }
    let profiles = ["joint", "fixed8", "quick", "bounded"];
    for run in 0..=4 {
        for j in 0..4 {
            let profile = profiles[(run + j) % 4];
            let mut attempts = 0;
            let mut writer = |c| {
                attempts += 1;
                make(c)
            };
            let start = Instant::now();
            let (c, data) = if profile == "bounded" {
                x.bounded(LIMIT, 8, writer)
            } else {
                let c = match profile {
                    "joint" => STACK,
                    "fixed8" => choices[7],
                    _ => x.quick(LIMIT),
                };
                (c, writer(c))
            };
            check(&read(&data), x);
            let ns = start.elapsed().as_nanos();
            assert!(data == streams[c.index()]);
            if run > 0 {
                writeln!(
                    writes,
                    "{key},{profile},{},{},{attempts},{run},{ns}",
                    c.target,
                    c.codec()
                )
                .unwrap();
            }
        }
    }
}

#[test]
#[ignore = "requires held-out float32 fields and grouping templates"]
fn adaptive_writes() {
    let root = PathBuf::from(env::var("NEVE_ENTROPY_ROOT").unwrap());
    let dest = PathBuf::from(env::var("NEVE_ENTROPY_OUT").unwrap());
    let mut out = fs::File::create(dest.join("reads.csv")).unwrap();
    let mut writes = fs::File::create(dest.join("writes.csv")).unwrap();
    writeln!(writes, "case,profile,target,codec,attempts,run,write_ns").unwrap();
    write!(
        out,
        "case,target,workers,codec,nbytes,trial_sha256,decoded_sha256"
    )
    .unwrap();
    for i in 1..=8 {
        write!(out, ",decode_ns_{i}").unwrap();
    }
    writeln!(out).unwrap();
    for_inputs(&root, |key, x| bench(&root, key, x, &mut out, &mut writes));
}

fn for_inputs(root: &Path, visit: impl FnMut(&str, &Input)) {
    visit_inputs(root, |_| true, visit);
}

fn visit_inputs(root: &Path, include: impl Fn(&str) -> bool, mut visit: impl FnMut(&str, &Input)) {
    for line in fs::read_to_string(root.join("cases.csv"))
        .unwrap()
        .lines()
        .skip(1)
    {
        let row: Vec<_> = line.split(',').collect();
        let key = format!("{}-{}", row[0], row[3]);
        if !include(&key) {
            continue;
        }
        let raw = fs::read(root.join(format!("{}.f32", row[0]))).unwrap();
        assert_eq!(hash::hex(&hash::sha256(&raw)), row[6]);
        let values: Vec<_> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        drop(raw);
        let dims: Vec<usize> = row[5].split('x').map(|n| n.parse().unwrap()).collect();
        let shape = (dims[0], dims[1], dims[2]);
        assert_eq!(blob::n_values(shape).unwrap(), values.len());
        let x = Input {
            values: &values,
            shape,
            bound: row[4].parse().unwrap(),
        };
        visit(&key, &x);
    }
}

mod selection;
