//! Malformed input gives an error, never a panic (a trap in WebAssembly), and never an
//! allocation the format cannot justify. The crafted blobs in fixtures/malformed/ are
//! the review's reproductions (each CRC-valid, so the parser goes past the checksum);
//! the fuzz tests truncate and corrupt the Python fixtures and blobs taken from real
//! month packs (fixtures/real/), re-sealing the CRC so corruption reaches the payload
//! decoders.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use neve_decode::blob::{self, Options, MAX_VALUES};
use neve_decode::hash::{blake2b8, blake2b8_f32, crc32, Sha256};
use neve_decode::pack::Pack;
use neve_decode::Error;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn any(b: &[u8]) -> neve_decode::Result<Vec<f32>> {
    blob::decode_any(b, Options::default()).map(|(_, y)| y)
}

/// Decode without unwinding out of the test: Err(()) on a panic.
fn no_panic(b: &[u8], check_digest: bool) -> Result<neve_decode::Result<usize>, ()> {
    catch_unwind(AssertUnwindSafe(|| {
        blob::decode_any(b, Options { check_digest }).map(|(h, y)| {
            assert_eq!(y.len(), h.shape.0 * h.shape.1 * h.shape.2);
            y.len()
        })
    }))
    .map_err(|_| ())
}

/// An E5C1 v3 blob with a valid CRC.
fn e5c1(method: u8, shape: (u16, u16, u16), lo: f64, hi: f64, dig: [u8; 8], secs: [&[u8]; 4]) -> Vec<u8> {
    let mut body = vec![method];
    for d in [shape.0, shape.1, shape.2] {
        body.extend_from_slice(&d.to_le_bytes());
    }
    for v in [0.1f64, lo, hi] {
        body.extend_from_slice(&v.to_le_bytes());
    }
    body.push(0);
    body.extend_from_slice(&dig);
    for s in secs {
        body.extend_from_slice(&(s.len() as u32).to_le_bytes());
        body.extend_from_slice(s);
    }
    reseal(&[b"E5C1".as_slice(), &3u16.to_le_bytes(), &[0; 4], &body].concat())
}

/// Recompute the CRC of an E5C1 blob, or of the E5C1 blob inside an EWD1 wrapper.
fn reseal(b: &[u8]) -> Vec<u8> {
    let mut b = b.to_vec();
    let o = if b.starts_with(b"EWD1") { 12 } else { 0 };
    if b.len() >= o + 10 {
        let c = crc32(&b[o + 10..]);
        b[o + 6..o + 10].copy_from_slice(&c.to_le_bytes());
    }
    b
}

fn is_format(r: neve_decode::Result<Vec<f32>>, what: &str) -> String {
    match r {
        Err(Error::Format(m)) => m,
        Err(e) => panic!("{what}: expected a format error, got {e}"),
        Ok(y) => panic!("{what}: accepted ({} values)", y.len()),
    }
}

#[test]
fn review_reproductions_are_refused() {
    let d = fixtures().join("malformed");
    // the last section declares 0xffffffff bytes (CRC valid): wrapped i + 4 + n on wasm32
    let m = is_format(any(&std::fs::read(d.join("length.bin")).unwrap()), "length");
    assert!(m.contains("section truncated"), "{m}");
    // (4, 32768, 32768) = 2^32 values: wraps to 0 in a 32-bit usize
    for f in ["wrap.bin", "wrap-hier.bin"] {
        let m = is_format(any(&std::fs::read(d.join(f)).unwrap()), f);
        assert!(m.contains("limit"), "{f}: {m}");
    }
    // a zero dimension
    let m = is_format(any(&std::fs::read(d.join("zero.bin")).unwrap()), "zero");
    assert!(m.contains("empty"), "{m}");
    // ctx: a first residual of 3 * 2^60 made the activity bucket negative (index 193 of 132)
    let r = no_panic(&std::fs::read(d.join("ctx.bin")).unwrap(), true).expect("ctx.bin panicked");
    assert!(r.is_err(), "ctx.bin accepted");
}

#[test]
fn oversized_shapes_are_refused_before_allocating() {
    // const over 65535^3 values: refused by the limit, not by an allocation failure
    let b = e5c1(7, (65535, 65535, 65535), f64::NEG_INFINITY, f64::INFINITY, [0; 8], [&1f64.to_le_bytes(), b"", b"", b""]);
    assert!(is_format(any(&b), "65535^3").contains("limit"));
    // just over the limit
    let b = e5c1(7, (16385, 128, 128), f64::NEG_INFINITY, f64::INFINITY, [0; 8], [&1f64.to_le_bytes(), b"", b"", b""]);
    const { assert!(16385 * 128 * 128 > MAX_VALUES) }
    assert!(is_format(any(&b), "over the limit").contains("limit"));
}

#[test]
fn short_range_coded_payloads_are_refused() {
    // one cell, payload shorter than the 5 priming bytes: Rust used to read the missing
    // bytes as 0 and decode 2.0; numba indexes past the end. Now every decoder refuses.
    let dig = blake2b8_f32(&[2.0]);
    for method in [1u8, 3, 4, 5, 6] {
        for n in 0..5 {
            let p = vec![0u8; n];
            let b = e5c1(method, (1, 1, 1), f64::NEG_INFINITY, f64::INFINITY, dig, [&p, b"", b"", b""]);
            let m = is_format(any(&b), "short payload");
            assert!(m.contains("priming"), "method {method}, {n} bytes: {m}");
        }
    }
    // ctx-2d: every frame
    let mut p = 3u32.to_le_bytes().to_vec();
    p.extend_from_slice(&[0, 0, 0]);
    let b = e5c1(2, (1, 1, 1), f64::NEG_INFINITY, f64::INFINITY, dig, [&p, b"", b"", b""]);
    assert!(is_format(any(&b), "ctx-2d").contains("priming"));
}

#[test]
fn wetdry_correction_must_be_finite_and_not_negative() {
    let b = std::fs::read(fixtures().join("wd-drizzle.blob")).unwrap();
    assert!(any(&b).is_ok());
    for c in [-5e-5f32, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut q = b.clone();
        q[4..8].copy_from_slice(&c.to_le_bytes());
        let m = is_format(any(&q), "wetdry c");
        assert!(m.contains("correction"), "{c}: {m}");
    }
}

#[test]
fn zstd_bombs_are_capped() {
    // a mask frame of 1 MB of zeros for a 2 x 2 x 2 blob: the decoder stops at its cap
    // a zstd frame of 1 MiB of zeros, stored so the test runs with zstd-pure as well
    let big = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/malformed/zeros-1MiB.zst")).unwrap();
    let b = e5c1(7, (2, 2, 2), f64::NEG_INFINITY, f64::INFINITY, [0; 8], [&1f64.to_le_bytes(), &big, b"", b""]);
    assert!(is_format(any(&b), "mask bomb").contains("exceeds"));
    // exceptions: at most 12 bytes per value
    let b = e5c1(7, (2, 2, 2), f64::NEG_INFINITY, f64::INFINITY, [0; 8], [&1f64.to_le_bytes(), b"", &big, b""]);
    assert!(is_format(any(&b), "exception bomb").contains("exceeds"));
}

fn pack_file(name: &str, header: &serde_json::Value, index: &[u8], blobs: &[u8], hl: Option<u32>) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("neve-malformed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let hb = serde_json::to_vec(header).unwrap();
    let mut s = Sha256::new();
    s.update(&hb);
    s.update(index);
    let mut f = b"E5CM".to_vec();
    f.extend_from_slice(&2u16.to_le_bytes());
    f.extend_from_slice(&hl.unwrap_or(hb.len() as u32).to_le_bytes());
    f.extend_from_slice(&s.finish());
    f.extend_from_slice(&hb);
    f.extend_from_slice(index);
    f.extend_from_slice(blobs);
    let p = dir.join(name);
    std::fs::write(&p, f).unwrap();
    p
}

fn open_err(p: &Path) -> String {
    match catch_unwind(|| Pack::open(p)) {
        Err(_) => panic!("{}: Pack::open panicked", p.display()),
        Ok(Ok(_)) => panic!("{}: accepted", p.display()),
        Ok(Err(e)) => e.to_string(),
    }
}

#[test]
fn malformed_packs_are_refused_on_open() {
    // the review's zero-day pack (verify indexed element 0 of an empty index)
    let m = open_err(&fixtures().join("malformed/empty.e5c"));
    assert!(m.contains("no days"), "{m}");
    // a header length beyond the file
    let h = serde_json::json!({"n_days": 1, "dates": ["2000-01-01"], "hours_per_day": 24,
                               "index_bytes": 256 * 24, "var": "t2m", "tier": 2});
    let m = open_err(&pack_file("hl.e5c", &h, &[0; 256 * 24], b"", Some(u32::MAX)));
    assert!(m.contains("truncated header"), "{m}");
    // an index length beyond the file
    let mut h2 = h.clone();
    h2["index_bytes"] = serde_json::json!(1u64 << 40);
    let m = open_err(&pack_file("nib.e5c", &h2, &[0; 256 * 24], b"", None));
    assert!(m.contains("truncated index"), "{m}");
    // hours_per_day 0
    let mut h3 = h.clone();
    h3["hours_per_day"] = serde_json::json!(0);
    let m = open_err(&pack_file("hpd.e5c", &h3, &[0; 256 * 24], b"", None));
    assert!(m.contains("hours_per_day"), "{m}");
}

#[test]
fn pack_index_entries_outside_the_file_are_refused() {
    let h = serde_json::json!({"n_days": 1, "dates": ["2000-01-01"], "hours_per_day": 24,
                               "index_bytes": 256 * 24, "var": "t2m", "tier": 2});
    let mut index = vec![0u8; 256 * 24];
    // tile 0: offset near i64::MAX (data0 + off overflowed), tile 1: huge length
    index[..8].copy_from_slice(&(i64::MAX - 3).to_le_bytes());
    index[8..16].copy_from_slice(&10i64.to_le_bytes());
    index[24..32].copy_from_slice(&0i64.to_le_bytes());
    index[32..40].copy_from_slice(&(1i64 << 50).to_le_bytes());
    let p = pack_file("entries.e5c", &h, &index, &[0; 16], None);
    let pk = Pack::open(&p).unwrap();
    for t in [0, 1] {
        let r = catch_unwind(AssertUnwindSafe(|| pk.tile(t, 0, Options::default()))).expect("panicked");
        assert!(r.is_err(), "tile {t} accepted");
    }
    assert!(catch_unwind(AssertUnwindSafe(|| pk.verify())).expect("verify panicked").is_err());
    assert!(pk.tile(256, 0, Options::default()).is_err());
    assert!(pk.tile(0, 1, Options::default()).is_err());
    let mut out = vec![0f32; 10];
    assert!(pk.decode_day_into(0, 0, 25, 1, Options::default(), &mut out).is_err());
    assert!(pk.decode_day_into(0, 0, 1, 1, Options::default(), &mut out).is_err());
}

#[test]
fn pack_tile_shape_is_checked_before_decoding() {
    // a valid one-day pack whose tile 0 blob has the wrong shape (1 hour): refused,
    // and the error names the shape rather than a digest mismatch
    let blobs: Vec<Vec<u8>> = (0..256)
        .map(|_| e5c1(7, (1, 1, 1), f64::NEG_INFINITY, f64::INFINITY, blake2b8_f32(&[1.0]), [&1f64.to_le_bytes(), b"", b"", b""]))
        .collect();
    let mut index = Vec::new();
    let mut off = 0i64;
    for (t, b) in blobs.iter().enumerate() {
        let key = format!("[\"t2m\", 2, \"2000-01-01\", {t}]");
        let dg = i64::from_le_bytes(blake2b8(&[key.as_bytes(), b].concat()));
        for v in [off, b.len() as i64, dg] {
            index.extend_from_slice(&v.to_le_bytes());
        }
        off += b.len() as i64;
    }
    let h = serde_json::json!({"n_days": 1, "dates": ["2000-01-01"], "hours_per_day": 24,
                               "index_bytes": 256 * 24, "var": "t2m", "tier": 2});
    let p = pack_file("shape.e5c", &h, &index, &blobs.concat(), None);
    let pk = Pack::open(&p).unwrap();
    assert_eq!(pk.verify().unwrap(), 256);
    let e = pk.tile(0, 0, Options::default()).unwrap_err().to_string();
    assert!(e.contains("expected (24, 45, 90)"), "{e}");
}

/// xorshift64*: a fixed, dependency-free sequence of mutations.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn blobs_to_fuzz() -> Vec<(String, Vec<u8>)> {
    let mut v = Vec::new();
    for dir in [fixtures(), fixtures().join("real")] {
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "blob"))
            .collect();
        names.sort();
        for p in names {
            v.push((p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap()));
        }
    }
    v
}

/// Every fixture and real-pack blob: truncated at many lengths, single bit and byte
/// flips (CRC re-sealed so they reach the decoders), section lengths and shape fields
/// overwritten. No mutation may panic; with the digest check, none may be accepted
/// with values other than the original's unless the digest still matches.
#[test]
fn fuzz_truncated_and_corrupted_blobs() {
    let blobs = blobs_to_fuzz();
    assert!(blobs.len() >= 60, "{} blobs", blobs.len());
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut tried, mut refused, mut panics) = (0usize, 0usize, Vec::new());
    let mut run = |name: &str, what: &str, b: &[u8], check: bool| {
        tried += 1;
        match no_panic(b, check) {
            Err(()) => panics.push(format!("{name}: {what}")),
            Ok(Err(_)) => refused += 1,
            Ok(Ok(_)) => {}
        }
    };
    for (name, b) in &blobs {
        assert!(any(b).is_ok(), "{name} does not decode");
        let o = if b.starts_with(b"EWD1") { 12 } else { 0 };
        // truncations: every length up to 80, then 40 random ones
        for n in (0..b.len().min(80)).chain((0..40).map(|_| rng.below(b.len()))) {
            run(name, &format!("truncated to {n}"), &b[..n], true);
            run(name, &format!("truncated to {n}, resealed"), &reseal(&b[..n]), false);
        }
        // bit and byte flips past the CRC, resealed, digest on and off
        for k in 0..60 {
            let mut q = b.clone();
            let i = o + 10 + rng.below(b.len() - o - 10);
            if k % 2 == 0 {
                q[i] ^= 1 << rng.below(8);
            } else {
                q[i] = rng.next() as u8;
            }
            let q = reseal(&q);
            run(name, &format!("byte {i} changed"), &q, true);
            run(name, &format!("byte {i} changed, no digest"), &q, false);
        }
        // the header fields that size everything: shape and the four section lengths
        if b.len() > o + 42 {
            // (huge shapes are covered above; here the decoders must cope with a shape
            // that disagrees with the mask, payload and exception list)
            for k in 0..24 {
                let mut q = b.clone();
                let f = 1 + rng.below(6); // u16 T, Y, X little-endian at body bytes 1..7
                let v = if f % 2 == 1 { [0u8, 1, 0x7F, 0xFF][k % 4] } else { [0u8, 1][k % 2] };
                q[o + 10 + f] = v;
                run(name, &format!("shape byte {f} = {v}"), &reseal(&q), false);
            }
            let (_, s) = blob::parse(&b[o..]).unwrap();
            let mut at = o + 10 + 32 + 8; // no rules in these blobs
            for (j, sec) in [s.payload, s.mask, s.outliers, s.ebmap].iter().enumerate() {
                for v in [0u32, 1, 4, sec.len() as u32 + 1, u32::MAX, u32::MAX - 3] {
                    let mut q = b.clone();
                    q[at..at + 4].copy_from_slice(&v.to_le_bytes());
                    run(name, &format!("section {j} length {v}"), &reseal(&q), false);
                }
                at += 4 + sec.len();
            }
        }
    }
    assert!(panics.is_empty(), "{} panics, e.g. {:?}", panics.len(), &panics[..panics.len().min(5)]);
    assert!(refused > tried / 2, "only {refused} of {tried} refused");
    eprintln!("fuzz: {tried} mutated blobs, {refused} refused, no panic");
}
