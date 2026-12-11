//! Small blobs written by the Python encoder (parity/parity.py gen), with the SHA-256
//! of the Python decoder's float32 output. Covers every payload method, every mask
//! kind, exceptions, a bound map on a whole-globe (wrapping) blob, const tiles and
//! the wet/dry wrapper. The full harness (hundreds of real tiles, month packs) is
//! parity/parity.py.

use std::path::Path;

use neve_decode::blob::{self, Options};
use neve_decode::hash::hex;
use neve_decode::npy::sha256_f32;

#[test]
fn python_fixtures_bit_exact() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let list = std::fs::read_to_string(dir.join("expected.txt")).unwrap();
    let mut n = 0;
    for line in list
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let (name, want) = line.split_once(' ').unwrap();
        let b = std::fs::read(dir.join(format!("{name}.blob"))).unwrap();
        let (h, y) =
            blob::decode_any(&b, Options::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(y.len(), h.shape.0 * h.shape.1 * h.shape.2, "{name}");
        assert_eq!(
            hex(&sha256_f32(&y)),
            want,
            "{name}: output differs from the Python decoder"
        );
        n += 1;
    }
    assert!(n >= 40, "only {n} fixtures");
}

#[test]
fn corrupt_blob_is_refused() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut b = std::fs::read(dir.join("syn-long-hier2-nan.blob")).unwrap();
    let k = b.len() / 2;
    b[k] ^= 0x10;
    assert!(blob::decode_any(&b, Options::default()).is_err());
}
