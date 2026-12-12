//! WebAssembly bindings for `neve-decode` (wasm-bindgen). The decoding code is the
//! native crate's, built with its `zstd-pure` feature (pure-Rust zstd, no CLI), so the
//! float32 output is the same as `neve_rs` / the CLI / the Python reference decoder.
//!
//! Everything here is synchronous and single-threaded: the web page runs one instance
//! per Web Worker and hands each worker whole tile-days (tiles are independent).

use neve_decode::blob::{self, Options};
use neve_decode::hash::{blake2b8, hex};
use neve_decode::npy::sha256_f32;
use wasm_bindgen::prelude::*;

fn js(e: neve_decode::Error) -> JsError {
    JsError::new(&e.to_string())
}

/// Decode one tile-day blob (`E5C1` or the rain wrapper `EWD1`) to float32 values,
/// (hours, rows, cols) row-major. `check_digest`: compare the decoded values with the
/// digest the encoder stored in the blob (the default everywhere else).
#[wasm_bindgen]
pub fn decode_blob(blob: &[u8], check_digest: bool) -> Result<Vec<f32>, JsError> {
    let (_, y) = blob::decode_any(blob, Options { check_digest }).map_err(js)?;
    Ok(y)
}

/// Decode a contiguous run of blobs (one tile, consecutive days, as stored in a month
/// pack) given their lengths; returns the values of all of them, concatenated.
#[wasm_bindgen]
pub fn decode_span(bytes: &[u8], lengths: &[u32], check_digest: bool) -> Result<Vec<f32>, JsError> {
    let mut out: Vec<f32> = Vec::new();
    let mut o = 0usize;
    for &n in lengths {
        // checked: o + n wraps in a 32-bit usize (wasm32) with lengths near 2^32
        let b = o
            .checked_add(n as usize)
            .and_then(|e| bytes.get(o..e))
            .ok_or_else(|| JsError::new("decode_span: lengths exceed the bytes given"))?;
        let (_, y) = blob::decode_any(b, Options { check_digest }).map_err(js)?;
        // an allocation failure is an error here, not a trap
        out.try_reserve(y.len())
            .map_err(|_| JsError::new("decode_span: out of memory"))?;
        out.extend_from_slice(&y);
        o += b.len();
    }
    if o != bytes.len() {
        return Err(JsError::new("decode_span: bytes left over after the last blob"));
    }
    Ok(out)
}

/// Header of a blob without decoding: [method, hours, rows, cols, eb, lo, hi]
/// (method index into `METHODS`; lo/hi are -inf/+inf when unbounded).
#[wasm_bindgen]
pub fn blob_info(blob: &[u8]) -> Result<Vec<f64>, JsError> {
    let h = blob::peek_any(blob).map_err(js)?;
    Ok(vec![
        h.method as f64,
        h.shape.0 as f64,
        h.shape.1 as f64,
        h.shape.2 as f64,
        h.eb,
        h.lo,
        h.hi,
    ])
}

/// Name of a payload method index (as returned by `blob_info`).
#[wasm_bindgen]
pub fn method_name(m: u8) -> String {
    blob::METHODS.get(m as usize).copied().unwrap_or("?").to_string()
}

/// The month-pack index digest of a blob: blake2b-64 of `key` + blob as a signed
/// little-endian int64, where key is Python's `json.dumps([var, tier, date, tile])`,
/// e.g. `["t2m", 2, "1979-01-01", 133]`. Compare with the pack index entry to check
/// that a ranged read returned the right bytes.
#[wasm_bindgen]
pub fn index_digest(key: &str, blob: &[u8]) -> i64 {
    let mut v = Vec::with_capacity(key.len() + blob.len());
    v.extend_from_slice(key.as_bytes());
    v.extend_from_slice(blob);
    i64::from_le_bytes(blake2b8(&v))
}

/// SHA-256 (hex) of float32 values as little-endian bytes (the fixtures' check).
#[wasm_bindgen]
pub fn sha256_f32_hex(values: &[f32]) -> String {
    hex(&sha256_f32(values))
}
