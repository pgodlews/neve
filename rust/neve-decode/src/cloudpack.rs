//! Generic 2-D / 3-D cloud-native indexed packs (`NVPK` v1, see `CLOUD_PACK.md`).
//!
//! Parallel to [`crate::pack`] (`E5CM`), without ERA5 hardcoding: supports arbitrary
//! 2-D/3-D shapes, chunk grids, storage orders (`spatial-major`, `axis0-major`,
//! `morton`), standard (`E5C1` v3/v4) chunks and two-band progressive (`NVB1`/`NVD1`)
//! chunks, with multi-threaded chunk decoding and position-bound BLAKE2b verification.
//!
//! Relative-bound packs (`bound.mode = "rel"`) are refused at [`CloudPack::open`]: their
//! chunks hold log-space values and this reader has no inverse transform (the Python
//! reader `neve.cloudpack.CloudPack` does). An unknown `bound.mode` or `dtype` is refused
//! for the same reason. Nothing in a header or index makes this module panic: sizes are
//! checked against the file before anything is allocated or read.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use serde_json::Value;

use crate::blob::{self, Options};
use crate::hash::{blake2b8, Sha256};
use crate::pack::default_threads;
use crate::progressive;
use crate::{Error, Result};

pub const MAGIC: &[u8; 4] = b"NVPK";
pub const VERSION: u16 = 1;
const PREAMBLE_LEN: usize = 46;
/// Largest `header_len + index_len` a reader accepts (`CLOUD_PACK.md`, section 1).
pub const MAX_HEAD_INDEX: u64 = 256 << 20;
/// Shape, chunk and grid values are `u32` in the chunk digest tag.
const MAX_DIM: u64 = u32::MAX as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageOrder {
    SpatialMajor,
    Axis0Major,
    Morton,
}

impl StorageOrder {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "spatial-major" => Ok(Self::SpatialMajor),
            "axis0-major" => Ok(Self::Axis0Major),
            "morton" => Ok(Self::Morton),
            _ => Err(Error::Format(format!("unknown NVPK storage order {s:?}"))),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StdEntry {
    offset: u64,
    length: u64,
    digest: i64,
}

#[derive(Debug, Clone, Copy)]
struct ProgEntry {
    base_offset: u64,
    base_length: u64,
    base_digest: i64,
    detail_offset: u64,
    detail_length: u64,
    detail_digest: i64,
}

enum Index {
    Standard(Vec<StdEntry>),
    Progressive { stride: usize, base_order: StorageOrder, entries: Vec<ProgEntry> },
}

enum Job {
    Std((usize, usize, usize), Vec<u8>),
    Prog((usize, usize, usize), Vec<u8>, Vec<u8>),
}

impl Job {
    fn coord(&self) -> (usize, usize, usize) {
        match self {
            Job::Std(c, _) | Job::Prog(c, _, _) => *c,
        }
    }
    fn decode(&self, expect: (usize, usize, usize)) -> Result<Vec<f32>> {
        match self {
            Job::Std(_, b) => Ok(blob::decode_any_shaped(b, Options::default(), Some(expect))?.1),
            Job::Prog(_, bb, db) => Ok(progressive::decode_full_shaped(bb, db, Options::default(), Some(expect))?.1),
        }
    }
}

/// An open `NVPK` v1 cloud pack file. Safe to read from multiple threads.
pub struct CloudPack {
    path: PathBuf,
    file: Mutex<File>,
    pub rank: usize,
    pub shape3: (usize, usize, usize),
    pub chunks3: (usize, usize, usize),
    pub grid: (usize, usize, usize),
    pub order: StorageOrder,
    pub header_json: String,
    data0: u64,
    /// File size when it was opened: no chunk may lie outside it.
    file_len: u64,
    index: Index,
}

fn rd_u16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn rd_u32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
fn rd_u64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
fn rd_i64(b: &[u8], i: usize) -> i64 {
    i64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// 3-D Z-order key. Coordinates are below 2^32 (checked at open), so 96 bits suffice.
fn morton3(z: usize, y: usize, x: usize) -> u128 {
    let (z, y, x) = (z as u128, y as u128, x as u128);
    let mut out = 0u128;
    let mut bit = 0u32;
    while bit < 32 && ((z | y | x) >> bit) != 0 {
        out |= ((x >> bit) & 1) << (3 * bit);
        out |= ((y >> bit) & 1) << (3 * bit + 1);
        out |= ((z >> bit) & 1) << (3 * bit + 2);
        bit += 1;
    }
    out
}

fn coords_in_order(grid: (usize, usize, usize), order: StorageOrder) -> Vec<(usize, usize, usize)> {
    let (nt, ny, nx) = grid;
    let mut v = Vec::with_capacity(nt * ny * nx);
    match order {
        StorageOrder::SpatialMajor => {
            for iy in 0..ny {
                for ix in 0..nx {
                    for it in 0..nt {
                        v.push((it, iy, ix));
                    }
                }
            }
        }
        StorageOrder::Axis0Major => {
            for it in 0..nt {
                for iy in 0..ny {
                    for ix in 0..nx {
                        v.push((it, iy, ix));
                    }
                }
            }
        }
        StorageOrder::Morton => {
            for it in 0..nt {
                for iy in 0..ny {
                    for ix in 0..nx {
                        v.push((it, iy, ix));
                    }
                }
            }
            v.sort_by_key(|&(it, iy, ix)| morton3(it, iy, ix));
        }
    }
    v
}

pub fn chunk_digest(
    shape3: (usize, usize, usize),
    coord: (usize, usize, usize),
    blob: &[u8],
    band: &[u8; 5],
) -> i64 {
    let mut buf = Vec::with_capacity(29 + blob.len());
    buf.extend_from_slice(band);
    for v in [shape3.0, shape3.1, shape3.2, coord.0, coord.1, coord.2] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    buf.extend_from_slice(blob);
    i64::from_le_bytes(blake2b8(&buf))
}

/// `idx` is a valid chunk index (`idx * c < n`), so the product cannot overflow.
fn chunk_bounds(n: usize, c: usize, idx: usize) -> (usize, usize) {
    let start = idx * c;
    (start, start.saturating_add(c).min(n))
}

/// The integers of header array `key`, each in `1..=u32::MAX` (a zero would divide by
/// zero in the grid arithmetic; larger values do not fit the chunk digest tag).
fn parse_dims(v: &Value, key: &str) -> Result<Vec<usize>> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Format(format!("NVPK header missing array {key:?}")))?;
    arr.iter()
        .map(|x| {
            x.as_u64()
                .filter(|&u| (1..=MAX_DIM).contains(&u))
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    Error::Format(format!("NVPK header {key:?} must hold integers in 1..2^32-1"))
                })
        })
        .collect()
}

/// A vector of `n` copies of `v`, or an error when the memory cannot be had (no abort).
fn alloc_filled<T: Clone>(n: usize, v: T) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| Error::Format(format!("cannot allocate {n} values")))?;
    out.resize(n, v);
    Ok(out)
}

fn product3(a: usize, b: usize, c: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| Error::Format(format!("NVPK {what} overflows")))
}

impl CloudPack {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path)?;
        let file_len = f.metadata()?.len();
        let mut pre = [0u8; PREAMBLE_LEN];
        f.read_exact(&mut pre)?;
        if &pre[0..4] != MAGIC {
            return Err(Error::Format("not an NVPK cloud pack".into()));
        }
        let ver = rd_u16(&pre, 4);
        if ver != VERSION {
            return Err(Error::Format(format!("unsupported NVPK version {ver}")));
        }
        // The two lengths are covered by no checksum: bound them, and check them against
        // the file, before allocating anything for them.
        let head_index = rd_u32(&pre, 6) as u64 + rd_u32(&pre, 10) as u64;
        if head_index > MAX_HEAD_INDEX {
            return Err(Error::Format(format!(
                "NVPK header_len + index_len is {head_index} bytes, above the {MAX_HEAD_INDEX}-byte limit"
            )));
        }
        let data0 = PREAMBLE_LEN as u64 + head_index;
        if data0 > file_len {
            return Err(Error::Format(
                "NVPK header and index run past the end of the file".into(),
            ));
        }
        let hl = rd_u32(&pre, 6) as usize;
        let il = rd_u32(&pre, 10) as usize;
        let expected_sha = &pre[14..46];

        let mut hb = alloc_filled(hl, 0u8)?;
        f.read_exact(&mut hb)?;
        let mut ib = alloc_filled(il, 0u8)?;
        f.read_exact(&mut ib)?;

        let mut sha = Sha256::new();
        sha.update(&hb);
        sha.update(&ib);
        if sha.finish() != expected_sha {
            return Err(Error::Integrity("NVPK header/index SHA-256 mismatch".into()));
        }

        let header_json = String::from_utf8(hb)
            .map_err(|_| Error::Format("NVPK header is not valid UTF-8".into()))?;
        let h: Value = serde_json::from_str(&header_json)
            .map_err(|e| Error::Format(format!("NVPK header JSON: {e}")))?;

        if h.get("format").and_then(Value::as_str) != Some("nvpk-1")
            || h.get("version").and_then(Value::as_u64) != Some(VERSION as u64)
        {
            return Err(Error::Format("invalid NVPK header metadata".into()));
        }
        let rank: usize = match h.get("rank").and_then(Value::as_u64) {
            Some(2) => 2,
            Some(3) => 3,
            Some(r) => return Err(Error::Format(format!("unsupported NVPK rank {r}"))),
            None => return Err(Error::Format("NVPK header missing rank".into())),
        };
        // Chunks hold values an unknown dtype or bound mode may define differently
        // ("rel" stores logarithms): decoding them as plain float32 would return wrong
        // numbers without any error.
        match h.get("dtype").and_then(Value::as_str) {
            Some("float32") => {}
            other => {
                return Err(Error::Format(format!("unsupported NVPK dtype {other:?}")));
            }
        }
        match h.get("bound").and_then(|b| b.get("mode")).and_then(Value::as_str) {
            Some("abs") | Some("adaptive") => {}
            Some("rel") => {
                return Err(Error::Format(
                    "the native NVPK reader does not support relative-bound packs \
                     (bound.mode \"rel\"); read them with neve.cloudpack.CloudPack"
                        .into(),
                ));
            }
            other => {
                return Err(Error::Format(format!("unknown NVPK bound.mode {other:?}")));
            }
        }
        let shape_v = parse_dims(&h, "shape")?;
        let chunks_v = parse_dims(&h, "chunks")?;
        let grid_v = parse_dims(&h, "grid")?;
        if shape_v.len() != rank || chunks_v.len() != rank || grid_v.len() != 3 {
            return Err(Error::Format("NVPK shape/chunks/grid length mismatch".into()));
        }
        let shape3 = if rank == 2 {
            (1, shape_v[0], shape_v[1])
        } else {
            (shape_v[0], shape_v[1], shape_v[2])
        };
        let chunks3 = if rank == 2 {
            (1, chunks_v[0], chunks_v[1])
        } else {
            (chunks_v[0], chunks_v[1], chunks_v[2])
        };
        let grid = (grid_v[0], grid_v[1], grid_v[2]);
        let expected_grid = (
            shape3.0.div_ceil(chunks3.0),
            shape3.1.div_ceil(chunks3.1),
            shape3.2.div_ceil(chunks3.2),
        );
        if grid != expected_grid {
            return Err(Error::Format("NVPK grid does not match shape/chunks".into()));
        }
        let order = StorageOrder::parse(
            h.get("order")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Format("NVPK header missing order".into()))?,
        )?;

        let n_chunks = product3(grid.0, grid.1, grid.2, "chunk count")?;
        let index = match h.get("progressive") {
            None | Some(Value::Null) => {
                if n_chunks.checked_mul(24) != Some(il) {
                    return Err(Error::Format("NVPK standard index length mismatch".into()));
                }
                let mut entries = Vec::with_capacity(n_chunks);
                for k in 0..n_chunks {
                    let o = k * 24;
                    entries.push(StdEntry {
                        offset: rd_u64(&ib, o),
                        length: rd_u64(&ib, o + 8),
                        digest: rd_i64(&ib, o + 16),
                    });
                }
                Index::Standard(entries)
            }
            Some(p) => {
                let stride: usize = match p.get("stride").and_then(Value::as_u64) {
                    Some(2) => 2,
                    Some(4) => 4,
                    Some(8) => 8,
                    Some(s) => {
                        return Err(Error::Format(format!("unsupported NVPK progressive stride {s}")));
                    }
                    None => return Err(Error::Format("NVPK progressive missing stride".into())),
                };
                // A chunk that is not the whole axis starts on the preview lattice
                // only if its size is a multiple of the stride (CLOUD_PACK.md, section 6).
                for (c, d) in [(chunks3.0, shape3.0), (chunks3.1, shape3.1), (chunks3.2, shape3.2)] {
                    if c < d && c % stride != 0 {
                        return Err(Error::Format(format!(
                            "NVPK chunk dimension {c} is not a multiple of the progressive stride {stride}"
                        )));
                    }
                }
                let base_order = match p.get("base_order") {
                    None | Some(Value::Null) => order,
                    Some(v) => StorageOrder::parse(v.as_str().ok_or_else(|| {
                        Error::Format("NVPK progressive base_order is not a string".into())
                    })?)?,
                };
                if n_chunks.checked_mul(48) != Some(il) {
                    return Err(Error::Format("NVPK progressive index length mismatch".into()));
                }
                let mut entries = Vec::with_capacity(n_chunks);
                for k in 0..n_chunks {
                    let o = k * 48;
                    entries.push(ProgEntry {
                        base_offset: rd_u64(&ib, o),
                        base_length: rd_u64(&ib, o + 8),
                        base_digest: rd_i64(&ib, o + 16),
                        detail_offset: rd_u64(&ib, o + 24),
                        detail_length: rd_u64(&ib, o + 32),
                        detail_digest: rd_i64(&ib, o + 40),
                    });
                }
                Index::Progressive { stride, base_order, entries }
            }
        };

        Ok(Self {
            path,
            file: Mutex::new(f),
            file_len,
            rank,
            shape3,
            chunks3,
            grid,
            order,
            header_json,
            data0,
            index,
        })
    }

    pub fn progressive_stride(&self) -> Option<usize> {
        match self.index {
            Index::Standard(_) => None,
            Index::Progressive { stride, .. } => Some(stride),
        }
    }

    fn slot(&self, (it, iy, ix): (usize, usize, usize)) -> usize {
        (it * self.grid.1 + iy) * self.grid.2 + ix
    }

    /// `len` bytes at `off` after the index. The range is checked against the file
    /// before anything is allocated: an index entry is only as trustworthy as the file.
    fn read_range(&self, off: u64, len: u64) -> Result<Vec<u8>> {
        let start = self.data0.checked_add(off);
        let n = start
            .and_then(|s| s.checked_add(len))
            .filter(|&end| end <= self.file_len)
            .and_then(|_| usize::try_from(len).ok())
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: chunk bytes (offset {off}, length {len}) are outside the {}-byte file",
                    self.path.display(),
                    self.file_len
                ))
            })?;
        let mut buf = alloc_filled(n, 0u8)?;
        let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
        f.seek(SeekFrom::Start(self.data0 + off))?;
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Verify chunk contiguity, exact file size and all position-bound digests.
    pub fn verify(&self) -> Result<usize> {
        let phys = coords_in_order(self.grid, self.order);
        let file_len = {
            let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
            f.seek(SeekFrom::End(0))?
        };
        let add = |a: u64, b: u64| {
            a.checked_add(b)
                .ok_or_else(|| Error::Format("NVPK index lengths overflow".into()))
        };
        match &self.index {
            Index::Standard(entries) => {
                let mut exp_off = 0u64;
                for &c in &phys {
                    let e = entries[self.slot(c)];
                    if e.offset != exp_off {
                        return Err(Error::Format(format!("chunk {c:?} offset not contiguous")));
                    }
                    if e.length == 0 {
                        if e.digest != 0 {
                            return Err(Error::Format(format!("empty chunk {c:?} has non-zero digest")));
                        }
                        continue;
                    }
                    exp_off = add(exp_off, e.length)?;
                }
                if add(self.data0, exp_off)? != file_len {
                    return Err(Error::Format("NVPK file length mismatch".into()));
                }
                for &c in &phys {
                    let e = entries[self.slot(c)];
                    if e.length == 0 {
                        continue;
                    }
                    let b = self.read_range(e.offset, e.length)?;
                    if chunk_digest(self.shape3, c, &b, b"NVPK1") != e.digest {
                        return Err(Error::Integrity(format!("chunk {c:?} digest mismatch")));
                    }
                }
            }
            Index::Progressive { base_order, entries, .. } => {
                let base_phys = coords_in_order(self.grid, *base_order);
                let mut exp_off = 0u64;
                for &c in &base_phys {
                    let e = entries[self.slot(c)];
                    if e.base_offset != exp_off {
                        return Err(Error::Format(format!("base chunk {c:?} not contiguous")));
                    }
                    if e.base_length == 0 {
                        if e.base_digest != 0 || e.detail_length != 0 || e.detail_digest != 0 {
                            return Err(Error::Format(format!("inconsistent empty progressive chunk {c:?}")));
                        }
                        continue;
                    }
                    exp_off = add(exp_off, e.base_length)?;
                }
                for &c in &phys {
                    let e = entries[self.slot(c)];
                    if e.detail_offset != exp_off {
                        return Err(Error::Format(format!("detail chunk {c:?} not contiguous")));
                    }
                    if e.detail_length == 0 {
                        if e.base_length != 0 || e.detail_digest != 0 {
                            return Err(Error::Format(format!("inconsistent empty progressive detail {c:?}")));
                        }
                        continue;
                    }
                    exp_off = add(exp_off, e.detail_length)?;
                }
                if add(self.data0, exp_off)? != file_len {
                    return Err(Error::Format("NVPK progressive file length mismatch".into()));
                }
                for &c in &base_phys {
                    let e = entries[self.slot(c)];
                    if e.base_length == 0 {
                        continue;
                    }
                    let bb = self.read_range(e.base_offset, e.base_length)?;
                    if chunk_digest(self.shape3, c, &bb, b"NVPKB") != e.base_digest {
                        return Err(Error::Integrity(format!("base chunk {c:?} digest mismatch")));
                    }
                }
                for &c in &phys {
                    let e = entries[self.slot(c)];
                    if e.detail_length == 0 {
                        continue;
                    }
                    let db = self.read_range(e.detail_offset, e.detail_length)?;
                    if chunk_digest(self.shape3, c, &db, b"NVPKD") != e.detail_digest {
                        return Err(Error::Integrity(format!("detail chunk {c:?} digest mismatch")));
                    }
                }
            }
        }
        Ok(phys.len())
    }

    fn touched(
        &self,
        t: (usize, usize),
        y: (usize, usize),
        x: (usize, usize),
    ) -> Result<Vec<(usize, usize, usize)>> {
        if t.0 > t.1 || t.1 > self.shape3.0 || y.0 > y.1 || y.1 > self.shape3.1 || x.0 > x.1 || x.1 > self.shape3.2 {
            return Err(Error::Format(format!(
                "slice ({t:?}, {y:?}, {x:?}) out of bounds for {:?}",
                self.shape3
            )));
        }
        if t.0 == t.1 || y.0 == y.1 || x.0 == x.1 {
            return Ok(Vec::new());
        }
        let ct0 = t.0 / self.chunks3.0;
        let ct1 = ((t.1 - 1) / self.chunks3.0).min(self.grid.0 - 1);
        let cy0 = y.0 / self.chunks3.1;
        let cy1 = ((y.1 - 1) / self.chunks3.1).min(self.grid.1 - 1);
        let cx0 = x.0 / self.chunks3.2;
        let cx1 = ((x.1 - 1) / self.chunks3.2).min(self.grid.2 - 1);
        let mut out = Vec::new();
        for it in ct0..=ct1 {
            for iy in cy0..=cy1 {
                for ix in cx0..=cx1 {
                    out.push((it, iy, ix));
                }
            }
        }
        Ok(out)
    }

    /// Decode a 3-D box `(t0..t1, y0..y1, x0..x1)` at full resolution in parallel.
    pub fn read_slice(
        &self,
        t: (usize, usize),
        y: (usize, usize),
        x: (usize, usize),
        threads: Option<usize>,
    ) -> Result<Vec<f32>> {
        let coords = self.touched(t, y, x)?;
        let ot = t.1 - t.0;
        let oy = y.1 - y.0;
        let ox = x.1 - x.0;
        let mut out = alloc_filled(product3(ot, oy, ox, "slice size")?, f32::from_bits(0x7FC0_0000))?;
        if coords.is_empty() {
            return Ok(out);
        }

        // Read all touched non-empty chunk bytes up front (empty sparse chunks stay NaN)
        let mut jobs = Vec::with_capacity(coords.len());
        match &self.index {
            Index::Standard(entries) => {
                for &c in &coords {
                    let e = entries[self.slot(c)];
                    if e.length == 0 {
                        continue;
                    }
                    let b = self.read_range(e.offset, e.length)?;
                    if chunk_digest(self.shape3, c, &b, b"NVPK1") != e.digest {
                        return Err(Error::Integrity(format!("{}: chunk {c:?} digest mismatch", self.path.display())));
                    }
                    jobs.push(Job::Std(c, b));
                }
            }
            Index::Progressive { entries, .. } => {
                for &c in &coords {
                    let e = entries[self.slot(c)];
                    if e.base_length == 0 {
                        continue;
                    }
                    let bb = self.read_range(e.base_offset, e.base_length)?;
                    if chunk_digest(self.shape3, c, &bb, b"NVPKB") != e.base_digest {
                        return Err(Error::Integrity(format!("base chunk {c:?} digest mismatch")));
                    }
                    let db = self.read_range(e.detail_offset, e.detail_length)?;
                    if chunk_digest(self.shape3, c, &db, b"NVPKD") != e.detail_digest {
                        return Err(Error::Integrity(format!("detail chunk {c:?} digest mismatch")));
                    }
                    jobs.push(Job::Prog(c, bb, db));
                }
            }
        }
        if jobs.is_empty() {
            return Ok(out);
        }

        let nworkers = threads.filter(|&w| w > 0).unwrap_or_else(default_threads).min(jobs.len());
        let decoded: Vec<Result<((usize, usize, usize), (usize, usize, usize), Vec<f32>)>> = if nworkers <= 1 {
            jobs.iter()
                .map(|j| self.decode_job(j))
                .collect()
        } else {
            let next = AtomicUsize::new(0);
            let slots: Vec<Mutex<Option<Result<((usize, usize, usize), (usize, usize, usize), Vec<f32>)>>>> =
                (0..jobs.len()).map(|_| Mutex::new(None)).collect();
            std::thread::scope(|s| {
                for _ in 0..nworkers {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= jobs.len() {
                            break;
                        }
                        let res = self.decode_job(&jobs[i]);
                        *slots[i].lock().unwrap() = Some(res);
                    });
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
        };

        for item in decoded {
            let ((it, iy, ix), (ct, cy, cx), chunk_vals) = item?;
            let (t0, t1) = chunk_bounds(self.shape3.0, self.chunks3.0, it);
            let (y0, y1) = chunk_bounds(self.shape3.1, self.chunks3.1, iy);
            let (x0, x1) = chunk_bounds(self.shape3.2, self.chunks3.2, ix);
            debug_assert_eq!((ct, cy, cx), (t1 - t0, y1 - y0, x1 - x0));
            let ot0 = t0.max(t.0);
            let ot1 = t1.min(t.1);
            let oy0 = y0.max(y.0);
            let oy1 = y1.min(y.1);
            let ox0 = x0.max(x.0);
            let ox1 = x1.min(x.1);
            let row_len = ox1 - ox0;
            for ti in ot0..ot1 {
                for yi in oy0..oy1 {
                    let src_off = ((ti - t0) * cy + (yi - y0)) * cx + (ox0 - x0);
                    let dst_off = ((ti - t.0) * oy + (yi - y.0)) * ox + (ox0 - x.0);
                    out[dst_off..dst_off + row_len]
                        .copy_from_slice(&chunk_vals[src_off..src_off + row_len]);
                }
            }
        }
        Ok(out)
    }

    fn decode_job(
        &self,
        job: &Job,
    ) -> Result<((usize, usize, usize), (usize, usize, usize), Vec<f32>)> {
        let (it, iy, ix) = job.coord();
        let (t0, t1) = chunk_bounds(self.shape3.0, self.chunks3.0, it);
        let (y0, y1) = chunk_bounds(self.shape3.1, self.chunks3.1, iy);
        let (x0, x1) = chunk_bounds(self.shape3.2, self.chunks3.2, ix);
        let expect = (t1 - t0, y1 - y0, x1 - x0);
        let vals = job.decode(expect)?;
        Ok(((it, iy, ix), expect, vals))
    }

    /// Decode only the coarse base layer for a progressive pack.
    pub fn read_preview(&self, threads: Option<usize>) -> Result<((usize, usize, usize), Vec<f32>)> {
        let (stride, base_order, entries) = match &self.index {
            Index::Progressive { stride, base_order, entries } => (*stride, *base_order, entries),
            Index::Standard(_) => return Err(Error::Format("not a progressive NVPK pack".into())),
        };
        let ct = if self.rank == 2 { 1 } else { self.shape3.0.div_ceil(stride) };
        let cy = self.shape3.1.div_ceil(stride);
        let cx = self.shape3.2.div_ceil(stride);
        let mut out = alloc_filled(product3(ct, cy, cx, "preview size")?, f32::from_bits(0x7FC0_0000))?;
        let phys = coords_in_order(self.grid, base_order);
        let mut blobs = Vec::with_capacity(phys.len());
        for &c in &phys {
            let e = entries[self.slot(c)];
            if e.base_length == 0 {
                continue;
            }
            let bb = self.read_range(e.base_offset, e.base_length)?;
            if chunk_digest(self.shape3, c, &bb, b"NVPKB") != e.base_digest {
                return Err(Error::Integrity(format!("base chunk {c:?} digest mismatch")));
            }
            blobs.push((c, bb));
        }
        if blobs.is_empty() {
            return Ok(((ct, cy, cx), out));
        }

        let nworkers = threads.filter(|&w| w > 0).unwrap_or_else(default_threads).min(blobs.len().max(1));
        let decode_one = |c: (usize, usize, usize), bb: &[u8]| -> Result<((usize, usize, usize), (usize, usize, usize), Vec<f32>)> {
            let (t0, t1) = chunk_bounds(self.shape3.0, self.chunks3.0, c.0);
            let (y0, y1) = chunk_bounds(self.shape3.1, self.chunks3.1, c.1);
            let (x0, x1) = chunk_bounds(self.shape3.2, self.chunks3.2, c.2);
            let (h, vals) = progressive::decode_base_shaped(bb, Options::default(), Some((t1 - t0, y1 - y0, x1 - x0)))?;
            Ok((c, h.coarse_shape(), vals))
        };

        let results: Vec<_> = if nworkers <= 1 {
            blobs.iter().map(|(c, bb)| decode_one(*c, bb)).collect()
        } else {
            let next = AtomicUsize::new(0);
            let slots: Vec<Mutex<Option<Result<_>>>> = (0..blobs.len()).map(|_| Mutex::new(None)).collect();
            std::thread::scope(|s| {
                for _ in 0..nworkers {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= blobs.len() {
                            break;
                        }
                        let (c, ref bb) = blobs[i];
                        *slots[i].lock().unwrap() = Some(decode_one(c, bb));
                    });
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
        };

        for item in results {
            let ((it, iy, ix), (bt, by, bx), vals) = item?;
            let ct0 = if self.rank == 2 { 0 } else { (it * self.chunks3.0) / stride };
            let cy0 = (iy * self.chunks3.1) / stride;
            let cx0 = (ix * self.chunks3.2) / stride;
            // open() checked that chunks start on the preview lattice, so this holds;
            // an error, not a panic, if it ever does not
            if ct0 + bt > ct || cy0 + by > cy || cx0 + bx > cx || vals.len() != bt * by * bx {
                return Err(Error::Format(format!(
                    "base chunk {:?} does not fit the preview lattice",
                    (it, iy, ix)
                )));
            }
            for ti in 0..bt {
                for yi in 0..by {
                    let src_off = (ti * by + yi) * bx;
                    let dst_off = ((ct0 + ti) * cy + (cy0 + yi)) * cx + cx0;
                    out[dst_off..dst_off + bx].copy_from_slice(&vals[src_off..src_off + bx]);
                }
            }
        }
        Ok(((ct, cy, cx), out))
    }
}

#[cfg(test)]
mod tests {
    //! Header and index content never panics and never decides an allocation by itself.
    //! The packs here hold only sparse (zero-length) chunks, so no chunk bytes are needed.
    use super::*;
    use serde_json::json;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn base_header() -> Value {
        json!({
            "format": "nvpk-1", "version": 1, "rank": 3,
            "shape": [4, 32, 32], "chunks": [4, 16, 16], "grid": [1, 2, 2],
            "order": "spatial-major", "axes": ["t", "y", "x"], "dtype": "float32",
            "codec": "hier2", "bound": {"mode": "abs", "eb": 0.01}, "attrs": {}
        })
    }

    /// Preamble (with a matching SHA-256) + header + index.
    fn seal(header: &Value, index: &[u8]) -> Vec<u8> {
        let hb = serde_json::to_vec(header).unwrap();
        let mut sha = Sha256::new();
        sha.update(&hb);
        sha.update(index);
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
        out.extend_from_slice(&(index.len() as u32).to_le_bytes());
        out.extend_from_slice(&sha.finish());
        out.extend_from_slice(&hb);
        out.extend_from_slice(index);
        out
    }

    struct Tmp(PathBuf);
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn tmp(bytes: &[u8]) -> Tmp {
        let name = format!(
            "neve-nvpk-test-{}-{}.nvpk",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let p = std::env::temp_dir().join(name);
        std::fs::write(&p, bytes).unwrap();
        Tmp(p)
    }

    fn open_err(bytes: &[u8]) -> Error {
        let t = tmp(bytes);
        match CloudPack::open(&t.0) {
            Ok(_) => panic!("a malformed pack opened"),
            Err(e) => e,
        }
    }

    fn format_msg(e: Error) -> String {
        match e {
            Error::Format(s) => s,
            other => panic!("expected a format error, got {other}"),
        }
    }

    #[test]
    fn sparse_pack_reads_as_nan() {
        let t = tmp(&seal(&base_header(), &[0u8; 4 * 24]));
        let p = CloudPack::open(&t.0).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(p.verify().unwrap_or_else(|e| panic!("{e}")), 4);
        let y = p.read_slice((1, 3), (5, 30), (0, 32), Some(1)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(y.len(), 2 * 25 * 32);
        assert!(y.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn zero_or_oversize_dimensions_are_format_errors() {
        for (key, val) in [
            ("chunks", json!([4, 0, 16])),
            ("chunks", json!([0, 16, 16])),
            ("shape", json!([4, 0, 32])),
            ("grid", json!([1, 0, 2])),
            ("chunks", json!([4, 16, 4294967296u64])),
            ("chunks", json!([4, -16, 16])),
            ("chunks", json!([4, 16.5, 16])),
            ("chunks", json!("4,16,16")),
        ] {
            let mut h = base_header();
            h[key] = val;
            format_msg(open_err(&seal(&h, &[0u8; 4 * 24])));
        }
        // a chunk count that overflows usize, and one that only overflows as bytes
        for dims in [json!([4294967295u64, 4294967295u64, 4294967295u64]), json!([1, 4294967295u64, 4294967295u64])] {
            let mut h = base_header();
            h["shape"] = dims.clone();
            h["grid"] = dims;
            h["chunks"] = json!([1, 1, 1]);
            format_msg(open_err(&seal(&h, &[0u8; 4 * 24])));
        }
    }

    #[test]
    fn relative_and_unknown_modes_and_dtypes_are_refused() {
        let mut h = base_header();
        h["bound"] = json!({"mode": "rel", "rtol": 0.01, "signed": false, "log_offset": 0.0});
        assert!(format_msg(open_err(&seal(&h, &[0u8; 4 * 24]))).contains("relative-bound"));
        for bound in [json!({"mode": "log2"}), json!({}), json!(null), json!({"mode": 1})] {
            let mut h = base_header();
            h["bound"] = bound;
            assert!(format_msg(open_err(&seal(&h, &[0u8; 4 * 24]))).contains("bound.mode"));
        }
        for dtype in [json!("float64"), json!("int16"), json!(null), json!(32)] {
            let mut h = base_header();
            h["dtype"] = dtype;
            assert!(format_msg(open_err(&seal(&h, &[0u8; 4 * 24]))).contains("dtype"));
        }
    }

    #[test]
    fn preamble_lengths_are_bounded_before_allocating() {
        let good = seal(&base_header(), &[0u8; 4 * 24]);
        // 4 GiB - 1 each: above the limit
        let mut b = good.clone();
        b[6..10].copy_from_slice(&u32::MAX.to_le_bytes());
        b[10..14].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(format_msg(open_err(&b)).contains("limit"));
        // under the limit, but more than the file holds
        let mut b = good.clone();
        b[10..14].copy_from_slice(&(64u32 << 20).to_le_bytes());
        assert!(format_msg(open_err(&b)).contains("past the end"));
        // shorter than a preamble: an I/O error, not a panic
        assert!(matches!(open_err(&good[..20]), Error::Io(_)));
    }

    #[test]
    fn index_entries_outside_the_file_are_errors() {
        for (offset, length) in [
            (0u64, (1u64 << 63) + 5),
            (0, 1 << 40),
            (u64::MAX - 8, 16),
            (u64::MAX, u64::MAX),
            (1, 1),
        ] {
            let mut index = vec![0u8; 4 * 24];
            index[0..8].copy_from_slice(&offset.to_le_bytes());
            index[8..16].copy_from_slice(&length.to_le_bytes());
            index[16..24].copy_from_slice(&7i64.to_le_bytes());
            let t = tmp(&seal(&base_header(), &index));
            let p = CloudPack::open(&t.0).unwrap_or_else(|e| panic!("{e}"));
            match p.read_slice((0, 4), (0, 32), (0, 32), Some(1)) {
                Err(Error::Format(s)) => assert!(s.contains("outside"), "{s}"),
                Err(other) => panic!("expected a format error, got {other}"),
                Ok(_) => panic!("read chunk bytes that are not in the file"),
            }
            assert!(p.verify().is_err());
        }
    }

    #[test]
    fn progressive_chunks_must_sit_on_the_preview_lattice() {
        let mut h = base_header();
        h["progressive"] = json!({"stride": 4});
        h["chunks"] = json!([4, 6, 16]);
        h["grid"] = json!([1, 6, 2]);
        assert!(format_msg(open_err(&seal(&h, &[0u8; 12 * 48]))).contains("multiple"));
        for p in [json!({"stride": 3}), json!({}), json!(4), json!({"stride": 4, "base_order": 7})] {
            let mut h = base_header();
            h["progressive"] = p;
            format_msg(open_err(&seal(&h, &[0u8; 4 * 48])));
        }
        // a valid, all-sparse progressive pack: the preview is all NaN
        let mut h = base_header();
        h["progressive"] = json!({"stride": 4, "base_order": "axis0-major"});
        let t = tmp(&seal(&h, &[0u8; 4 * 48]));
        let p = CloudPack::open(&t.0).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(p.verify().unwrap_or_else(|e| panic!("{e}")), 4);
        let (shape, y) = p.read_preview(Some(1)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(shape, (1, 8, 8));
        assert!(y.len() == 64 && y.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn morton_key_holds_32_bit_coordinates() {
        assert_eq!(morton3(0, 0, 1 << 31), 1u128 << 93);
        assert_eq!(morton3(1 << 31, 0, 0), 1u128 << 95);
        assert_eq!(morton3(1, 1, 1), 7);
        assert_eq!(morton3(2, 0, 3), 0b100_001 | 0b001_000);
    }
}
