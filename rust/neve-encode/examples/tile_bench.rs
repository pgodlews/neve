//! Time the parts of encoding one tile: cargo run --release --example tile_bench -- TILE.f32 T Y X EB
use neve_decode::blob;
use neve_decode::hash::blake2b8_f32;
use neve_decode::hier::{self, Rules};
use neve_encode::safe;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let x: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let shape = (
        a[2].parse().unwrap(),
        a[3].parse().unwrap(),
        a[4].parse().unwrap(),
    );
    let eb: f64 = a[5].parse().unwrap();
    let n = x.len();
    let reps = 200;
    let mask = vec![false; n];
    let t = Instant::now();
    let mut p = Vec::new();
    for _ in 0..reps {
        let mut w: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        p = hier::encode::<{ hier::HIER2 }>(
            shape,
            &mask,
            eb,
            f64::NEG_INFINITY,
            f64::INFINITY,
            &Rules::default(),
            None,
            &mut w,
        );
    }
    println!(
        "hier2 encode   {:.3} ms ({} bytes)",
        t.elapsed().as_secs_f64() * 1e3 / reps as f64,
        p.len()
    );
    let t = Instant::now();
    for _ in 0..reps {
        let mut w = vec![0f64; n];
        hier::decode::<{ hier::HIER2 }>(
            &p,
            shape,
            &mask,
            eb,
            f64::NEG_INFINITY,
            f64::INFINITY,
            &Rules::default(),
            None,
            &mut w,
        )
        .expect("decode");
    }
    println!(
        "hier2 decode   {:.3} ms",
        t.elapsed().as_secs_f64() * 1e3 / reps as f64
    );
    let t = Instant::now();
    let mut d = [0u8; 8];
    for _ in 0..reps {
        d = blake2b8_f32(&x);
    }
    println!(
        "blake2b        {:.3} ms {:?}",
        t.elapsed().as_secs_f64() * 1e3 / reps as f64,
        d[0]
    );
    for verify in [false, true] {
        let o = safe::Options {
            verify,
            ..Default::default()
        };
        let t = Instant::now();
        let mut b = Vec::new();
        for _ in 0..reps {
            b = safe::compress(&x, shape, eb, &o).unwrap().0;
        }
        println!(
            "safe verify={verify} {:.3} ms",
            t.elapsed().as_secs_f64() * 1e3 / reps as f64
        );
        let t = Instant::now();
        for _ in 0..reps {
            blob::decode(&b, blob::Options::default()).unwrap();
        }
        if verify {
            println!(
                "blob decode    {:.3} ms",
                t.elapsed().as_secs_f64() * 1e3 / reps as f64
            );
        }
    }
}
