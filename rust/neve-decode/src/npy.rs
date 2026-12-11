//! Output helpers: raw little-endian float32 and NumPy .npy (format 1.0).

use std::io::Write;

use crate::hash::Sha256;

/// Write float32 values as little-endian bytes, in chunks (no unsafe reinterpretation).
pub fn write_f32_le(w: &mut impl Write, v: &[f32]) -> std::io::Result<()> {
    let mut buf = vec![0u8; 1 << 16];
    for ch in v.chunks(buf.len() / 4) {
        for (i, x) in ch.iter().enumerate() {
            buf[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf[..4 * ch.len()])?;
    }
    Ok(())
}

/// SHA-256 of float32 values as little-endian bytes.
pub fn sha256_f32(v: &[f32]) -> [u8; 32] {
    let mut s = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    for ch in v.chunks(buf.len() / 4) {
        for (i, x) in ch.iter().enumerate() {
            buf[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
        s.update(&buf[..4 * ch.len()]);
    }
    s.finish()
}

/// .npy header (version 1.0) for a C-order little-endian float32 array.
pub fn npy_header(shape: &[usize]) -> Vec<u8> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shp = if dims.len() == 1 {
        format!("({},)", dims[0])
    } else {
        format!("({})", dims.join(", "))
    };
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shp}, }}");
    // magic (6) + version (2) + u16 length (2) + dict + '\n', padded to a multiple of 64
    let total = 10 + dict.len() + 1;
    let pad = (64 - total % 64) % 64;
    dict.push_str(&" ".repeat(pad));
    dict.push('\n');
    let mut h = b"\x93NUMPY\x01\x00".to_vec();
    h.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    h.extend_from_slice(dict.as_bytes());
    h
}
