//! Month packs (neve/pack.py): `E5CM` v2, one variable, one tier, one month, tile-major.
//!
//! ```text
//! b"E5CM" | u16 version (2) | u32 header length | sha256(header + index) | header JSON
//! | index: int64 LE (256 tiles, days, 3) = (offset from start of blobs, length, digest)
//! | blobs, tile by tile, day by day within a tile
//! ```

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use serde_json::Value;

use crate::blob::{self, Options};
use crate::hash::{blake2b8, Sha256};
use crate::{Error, Result};

pub const MAGIC: &[u8; 4] = b"E5CM";
pub const VERSION: u16 = 2;
pub const NY: usize = 721;
pub const NX: usize = 1440;
pub const TY: usize = 16;
pub const TX: usize = 16;
pub const NTILES: usize = TY * TX;
const PREAMBLE: usize = 42;

/// `np.linspace(0, n, k + 1).round()` edges as (start, end) pairs. numpy computes
/// i * (n / k) and rounds half to even (721 / 16 * 8 = 360.5 -> 360).
pub fn split(n: usize, k: usize) -> Vec<(usize, usize)> {
    let step = n as f64 / k as f64;
    let mut e: Vec<usize> = (0..=k)
        .map(|i| (i as f64 * step).round_ties_even() as usize)
        .collect();
    e[k] = n;
    e.windows(2).map(|w| (w[0], w[1])).collect()
}

/// The 256 tiles, row-major: ((y0, y1), (x0, x1)).
pub fn tiles() -> Vec<((usize, usize), (usize, usize))> {
    let yt = split(NY, TY);
    let xt = split(NX, TX);
    let mut v = Vec::with_capacity(NTILES);
    for &y in &yt {
        for &x in &xt {
            v.push((y, x));
        }
    }
    v
}

/// Python `json.dumps` (default settings) of a scalar JSON value.
pub fn py_json(v: &Value) -> Result<String> {
    Ok(match v {
        Value::Null => "null".into(),
        Value::Bool(b) => if *b { "true" } else { "false" }.into(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.fract() == 0.0 && f.abs() < 1e16 {
                    format!("{f:.1}")
                } else {
                    return Err(Error::Format(format!(
                        "cannot reproduce Python repr of {f}"
                    )));
                }
            }
        }
        Value::String(s) => py_json_str(s),
        _ => return Err(Error::Format("digest key holds a list or object".into())),
    })
}

fn py_json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7E => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    o.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

#[cfg(unix)]
fn read_at(f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off)
}

#[cfg(windows)]
fn read_at(f: &File, mut off: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_read(buf, off)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        off += n as u64;
    }
    Ok(())
}

/// Other targets (wasm32-unknown-unknown has no file system: `File::open` fails there,
/// so this only has to compile). Seek + read is not safe for concurrent readers.
#[cfg(not(any(unix, windows)))]
fn read_at(f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = f;
    f.seek(SeekFrom::Start(off))?;
    f.read_exact(buf)
}

pub struct Pack {
    pub path: PathBuf,
    file: File,
    pub header: Value,
    pub dates: Vec<String>,
    pub hours_per_day: usize,
    /// (tile, day) -> (offset, length, digest)
    index: Vec<[i64; 3]>,
    pub data0: u64,
    tiles: Vec<((usize, usize), (usize, usize))>,
    key_var: String,
    key_tier: String,
}

impl Pack {
    pub fn open(path: impl AsRef<Path>) -> Result<Pack> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let src = path.display().to_string();
        let mut pre = [0u8; PREAMBLE];
        read_at(&file, 0, &mut pre).map_err(|_| Error::Format(format!("{src}: truncated")))?;
        if &pre[..4] != MAGIC {
            return Err(Error::Format(format!("{src}: not a month pack")));
        }
        let ver = u16::from_le_bytes([pre[4], pre[5]]);
        if ver != VERSION {
            return Err(Error::Format(format!(
                "{src}: unsupported pack version {ver}"
            )));
        }
        let hl = u32::from_le_bytes([pre[6], pre[7], pre[8], pre[9]]) as usize;
        let mut hb = vec![0u8; hl];
        read_at(&file, PREAMBLE as u64, &mut hb)
            .map_err(|_| Error::Format(format!("{src}: truncated header")))?;
        let header: Value = serde_json::from_slice(&hb)
            .map_err(|e| Error::Format(format!("{src}: header JSON: {e}")))?;
        let geti = |k: &str| -> Result<usize> {
            header
                .get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| Error::Format(format!("{src}: header lacks integer {k:?}")))
        };
        let nib = geti("index_bytes")?;
        let n_days = geti("n_days")?;
        let hours_per_day = geti("hours_per_day")?;
        let mut ib = vec![0u8; nib];
        read_at(&file, (PREAMBLE + hl) as u64, &mut ib)
            .map_err(|_| Error::Format(format!("{src}: truncated index")))?;
        let mut s = Sha256::new();
        s.update(&hb);
        s.update(&ib);
        if s.finish()[..] != pre[10..42] {
            return Err(Error::Integrity(format!(
                "{src}: header/index checksum mismatch"
            )));
        }
        if nib != NTILES * n_days * 24 {
            return Err(Error::Format(format!(
                "{src}: index is {nib} bytes, expected {}",
                NTILES * n_days * 24
            )));
        }
        // the reader's tiling is fixed (pack.TILES); refuse a header that says otherwise
        if let Some(t) = header.get("tiles") {
            if t != &serde_json::json!([TY, TX]) {
                return Err(Error::Format(format!(
                    "{src}: tiles {t}, this reader knows 16 x 16"
                )));
            }
        }
        if let Some(g) = header.get("grid") {
            if g != &serde_json::json!([NY, NX]) {
                return Err(Error::Format(format!(
                    "{src}: grid {g}, this reader knows 721 x 1440"
                )));
            }
        }
        let dates: Vec<String> = header
            .get("dates")
            .and_then(|d| d.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .ok_or_else(|| Error::Format(format!("{src}: header lacks dates")))?;
        if dates.len() != n_days {
            return Err(Error::Format(format!(
                "{src}: {} dates for {n_days} days",
                dates.len()
            )));
        }
        let index = ib
            .chunks_exact(24)
            .map(|c| {
                let f = |k: usize| {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(&c[8 * k..8 * k + 8]);
                    i64::from_le_bytes(a)
                };
                [f(0), f(1), f(2)]
            })
            .collect();
        let key_var = py_json(header.get("var").unwrap_or(&Value::Null))?;
        let key_tier = py_json(header.get("tier").unwrap_or(&Value::Null))?;
        Ok(Pack {
            path,
            file,
            header,
            dates,
            hours_per_day,
            index,
            data0: (PREAMBLE + hl + nib) as u64,
            tiles: tiles(),
            key_var,
            key_tier,
        })
    }

    pub fn n_days(&self) -> usize {
        self.dates.len()
    }

    pub fn tile_bounds(&self, t: usize) -> ((usize, usize), (usize, usize)) {
        self.tiles[t]
    }

    pub fn entry(&self, t: usize, d: usize) -> [i64; 3] {
        self.index[t * self.n_days() + d]
    }

    /// Raw blob bytes of tile t, day d (not yet checked).
    pub fn read_blob(&self, t: usize, d: usize) -> Result<Vec<u8>> {
        let [off, len, _] = self.entry(t, d);
        if off < 0 || len <= 0 {
            return Err(Error::Format(format!("tile {t} day {d}: bad index entry")));
        }
        let mut b = vec![0u8; len as usize];
        read_at(&self.file, self.data0 + off as u64, &mut b).map_err(|e| {
            Error::Format(format!(
                "{}: truncated blob (tile {t} day {d}): {e}",
                self.path.display()
            ))
        })?;
        Ok(b)
    }

    /// Bytes of tiles `t` for days d0..=d1 in one read (tile-major: contiguous).
    pub fn read_tile_span(&self, t: usize, d0: usize, d1: usize) -> Result<(i64, Vec<u8>)> {
        let o0 = self.entry(t, d0)[0];
        let e = self.entry(t, d1);
        let n = e[0] + e[1] - o0;
        if o0 < 0 || n <= 0 {
            return Err(Error::Format(format!("tile {t}: bad index entries")));
        }
        let mut b = vec![0u8; n as usize];
        read_at(&self.file, self.data0 + o0 as u64, &mut b)?;
        Ok((o0, b))
    }

    /// The index digest of a blob: blake2b-64 of json.dumps([var, tier, date, t]) + blob,
    /// as a signed little-endian int64.
    pub fn blob_digest(&self, d: usize, t: usize, blob: &[u8]) -> i64 {
        let key = format!(
            "[{}, {}, {}, {}]",
            self.key_var,
            self.key_tier,
            py_json_str(&self.dates[d]),
            t
        );
        let mut v = key.into_bytes();
        v.extend_from_slice(blob);
        i64::from_le_bytes(blake2b8(&v))
    }

    /// Check a blob against its index digest, decode it and check its shape.
    pub fn decode_blob(&self, t: usize, d: usize, b: &[u8], opt: Options) -> Result<Vec<f32>> {
        if self.blob_digest(d, t, b) != self.entry(t, d)[2] {
            return Err(Error::Integrity(format!(
                "{}: tile {t} day {} does not match its index digest",
                self.path.display(),
                self.dates[d]
            )));
        }
        let (h, y) = blob::decode_any(b, opt)?;
        let ((y0, y1), (x0, x1)) = self.tiles[t];
        if h.shape != (self.hours_per_day, y1 - y0, x1 - x0) {
            return Err(Error::Format(format!(
                "tile {t} day {}: shape {:?}",
                self.dates[d], h.shape
            )));
        }
        Ok(y)
    }

    pub fn tile(&self, t: usize, d: usize, opt: Options) -> Result<Vec<f32>> {
        let b = self.read_blob(t, d)?;
        self.decode_blob(t, d, &b, opt)
    }

    /// Structure check without decoding (Pack.verify): contiguous offsets, exact file
    /// length, every blob's index digest. Returns the blob count.
    pub fn verify(&self) -> Result<usize> {
        let n = self.index.len();
        let mut ok = self.index[0][0] == 0;
        for k in 0..n {
            if self.index[k][1] <= 0
                || (k > 0 && self.index[k][0] != self.index[k - 1][0] + self.index[k - 1][1])
            {
                ok = false;
            }
        }
        if !ok {
            return Err(Error::Format("index offsets are not contiguous".into()));
        }
        let end = self.data0 + (self.index[n - 1][0] + self.index[n - 1][1]) as u64;
        let len = self.file.metadata()?.len();
        if len != end {
            return Err(Error::Format(format!(
                "file is {len} bytes, index says {end}"
            )));
        }
        for t in 0..NTILES {
            let (o0, buf) = self.read_tile_span(t, 0, self.n_days() - 1)?;
            for d in 0..self.n_days() {
                let [o, l, dg] = self.entry(t, d);
                let s = (o - o0) as usize;
                if self.blob_digest(d, t, &buf[s..s + l as usize]) != dg {
                    return Err(Error::Integrity(format!(
                        "tile {t} day {} digest mismatch",
                        self.dates[d]
                    )));
                }
            }
        }
        Ok(n)
    }

    /// Decode hours [h0, h1) of day d over the whole globe into `out`
    /// ((h1 - h0) x 721 x 1440, row-major), tiles in parallel on `threads` threads.
    pub fn decode_day_into(
        &self,
        d: usize,
        h0: usize,
        h1: usize,
        threads: usize,
        opt: Options,
        out: &mut [f32],
    ) -> Result<()> {
        let nh = h1 - h0;
        assert!(h1 <= self.hours_per_day && h0 < h1);
        assert_eq!(out.len(), nh * NY * NX);
        par_map(
            NTILES,
            threads,
            |t| self.tile(t, d, opt),
            |t, y| {
                let ((y0, y1), (x0, x1)) = self.tiles[t];
                let (ty, tx) = (y1 - y0, x1 - x0);
                for h in h0..h1 {
                    for r in 0..ty {
                        let src = &y[(h * ty + r) * tx..(h * ty + r + 1) * tx];
                        let o = ((h - h0) * NY + y0 + r) * NX + x0;
                        out[o..o + tx].copy_from_slice(src);
                    }
                }
            },
        )
    }

    /// Decode every (tile, day) blob without assembling (benchmarks); returns the
    /// number of float32 values decoded. Work is split per (tile, day).
    pub fn decode_all(&self, days: &[usize], threads: usize, opt: Options) -> Result<usize> {
        let jobs: Vec<(usize, usize)> = (0..NTILES)
            .flat_map(|t| days.iter().map(move |&d| (t, d)))
            .collect();
        let mut total = 0usize;
        par_map(
            jobs.len(),
            threads,
            |j| self.tile(jobs[j].0, jobs[j].1, opt).map(|v| v.len()),
            |_, n| total += n,
        )?;
        Ok(total)
    }

    /// SHA-256 of a whole decoded day (24 x 721 x 1440 float32 LE), as the manifest's
    /// `decoded_sha256`.
    pub fn day_sha256(&self, d: usize, threads: usize, opt: Options) -> Result<String> {
        let mut out = vec![0f32; self.hours_per_day * NY * NX];
        self.decode_day_into(d, 0, self.hours_per_day, threads, opt, &mut out)?;
        Ok(crate::hash::hex(&crate::npy::sha256_f32(&out)))
    }
}

/// Run `f(0..n)` on `threads` worker threads, handing each result to `sink` on the
/// calling thread (in completion order). Stops at the first error.
pub fn par_map<T: Send>(
    n: usize,
    threads: usize,
    f: impl Fn(usize) -> Result<T> + Sync,
    mut sink: impl FnMut(usize, T),
) -> Result<()> {
    let threads = threads.max(1).min(n.max(1));
    if threads == 1 {
        for i in 0..n {
            sink(i, f(i)?);
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let (tx, rx) = mpsc::sync_channel::<(usize, Result<T>)>(threads * 2);
    std::thread::scope(|s| {
        for _ in 0..threads {
            let tx = tx.clone();
            let (next, f, stop) = (&next, &f, &stop);
            s.spawn(move || loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                if tx.send((i, f(i))).is_err() {
                    break;
                }
            });
        }
        drop(tx);
        let mut err = None;
        for (i, r) in rx {
            match r {
                Ok(v) => {
                    if err.is_none() {
                        sink(i, v)
                    }
                }
                Err(e) => {
                    stop.store(true, Ordering::Relaxed);
                    if err.is_none() {
                        err = Some(e);
                    }
                }
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_edges() {
        let y: Vec<usize> = split(NY, TY).iter().map(|e| e.0).collect();
        assert_eq!(
            y,
            vec![0, 45, 90, 135, 180, 225, 270, 315, 360, 406, 451, 496, 541, 586, 631, 676]
        );
        assert_eq!(split(NX, TX)[15], (1350, 1440));
    }

    #[test]
    fn json_key() {
        assert_eq!(py_json(&serde_json::json!("t2m")).unwrap(), "\"t2m\"");
        assert_eq!(py_json(&serde_json::json!(2)).unwrap(), "2");
        assert_eq!(py_json(&serde_json::json!(null)).unwrap(), "null");
        assert_eq!(py_json_str("é\"x"), "\"\\u00e9\\\"x\"");
    }
}
