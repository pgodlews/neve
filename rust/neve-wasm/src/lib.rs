//! WebAssembly bindings for `neve-decode` (wasm-bindgen). The decoding code is the
//! native crate's, built with its `zstd-pure` feature (pure-Rust zstd, no CLI), so the
//! float32 output is the same as `neve_rs` / the CLI / the Python reference decoder.
//!
//! Everything here is synchronous and single-threaded: the web page runs one instance
//! per Web Worker and hands each worker whole tile-days (tiles are independent).

use neve_decode::blob::{self, Options};
use neve_decode::cloudpack;
use neve_decode::hash::{blake2b8, hex};
use neve_decode::npy::sha256_f32;
use neve_decode::progressive;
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

// --- NVPK cloud packs (CLOUD_PACK.md) ----------------------------------------------
// The page reads the pack header and index itself (plain JSON and little-endian
// integers) and fetches chunk blobs with HTTP range requests; these bindings check a
// fetched blob against its index entry and decode it. `shape` is the chunk's own
// (t, y, x), which the caller knows from the header: a blob of another shape is refused.

fn dims3(v: &[u32], what: &str) -> Result<(usize, usize, usize), JsError> {
    match v {
        [a, b, c] => Ok((*a as usize, *b as usize, *c as usize)),
        _ => Err(JsError::new(&format!("{what} must hold 3 integers"))),
    }
}

/// The index digest of a stored NVPK chunk blob (CLOUD_PACK.md, sections 3 and 6):
/// blake2b-64 over tag + blob as a signed little-endian int64. `band`: 0 for a standard
/// pack (`NVPK1`), 1 for the base band (`NVPKB`), 2 for the detail band (`NVPKD`) of a
/// progressive pack. `shape3` is the pack's (T, Y, X), `coord` the chunk's (it, iy, ix).
#[wasm_bindgen]
pub fn nvpk_chunk_digest(band: u8, shape3: &[u32], coord: &[u32], blob: &[u8]) -> Result<i64, JsError> {
    let tag: &[u8; 5] = match band {
        0 => b"NVPK1",
        1 => b"NVPKB",
        2 => b"NVPKD",
        _ => return Err(JsError::new("nvpk_chunk_digest: band must be 0, 1 or 2")),
    };
    Ok(cloudpack::chunk_digest(dims3(shape3, "shape3")?, dims3(coord, "coord")?, blob, tag))
}

/// Decode one chunk of a standard NVPK pack (`E5C1`, or `EWD2` around it) to float32
/// values, (t, y, x) row-major.
#[wasm_bindgen]
pub fn nvpk_decode_chunk(blob: &[u8], shape: &[u32], check_digest: bool) -> Result<Vec<f32>, JsError> {
    let expect = dims3(shape, "shape")?;
    let (_, y) = blob::decode_any_shaped(blob, Options { check_digest }, Some(expect)).map_err(js)?;
    Ok(y)
}

/// Decode the coarse lattice of one progressive chunk from its base blob (`NVB1`, or
/// `EWD2` around it): the values at indices 0, s, 2s, ... of each axis, shape
/// (ceil(t/s), ceil(y/s), ceil(x/s)) row-major, for the pack's stride `s`.
#[wasm_bindgen]
pub fn nvpk_decode_base(blob: &[u8], shape: &[u32], stride: u8, check_digest: bool) -> Result<Vec<f32>, JsError> {
    let expect = dims3(shape, "shape")?;
    let (h, y) = progressive::decode_base(blob, Options { check_digest }).map_err(js)?;
    if h.shape != expect || h.stride != stride as usize {
        return Err(JsError::new(&format!(
            "format error: base blob is {:?} with stride {}, expected {:?} with stride {}",
            h.shape, h.stride, expect, stride
        )));
    }
    Ok(y)
}

/// Decode one progressive chunk at full resolution from its base and detail blobs
/// (`NVB1` + `NVD1`, or both inside `EWD2`), (t, y, x) row-major.
#[wasm_bindgen]
pub fn nvpk_decode_full(base: &[u8], detail: &[u8], shape: &[u32], check_digest: bool) -> Result<Vec<f32>, JsError> {
    let expect = dims3(shape, "shape")?;
    let (h, y) = progressive::decode_full(base, detail, Options { check_digest }).map_err(js)?;
    if h.shape != expect {
        return Err(JsError::new(&format!(
            "format error: progressive chunk is {:?}, expected {:?}",
            h.shape, expect
        )));
    }
    Ok(y)
}
