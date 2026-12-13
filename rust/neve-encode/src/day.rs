//! One variable-day: `neve.build.encode_day`. Every tier, every one of the 256 tiles,
//! then the checks the Python build makes (missing-value mask unchanged, every value
//! within its bound) and the hashes that go into the month manifest.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use neve_decode::hash::hex;
use neve_decode::pack::{self, NX, NY};
use sha2::{Digest, Sha256};

use crate::safe::{self, Method};
use crate::{wetdry, Error, Result};

#[derive(Clone, Copy, Debug)]
pub struct DayOptions {
    pub method: Method,
    /// Rain: the `EWD1` wet/dry wrapper (build.WETDRY).
    pub wetdry: bool,
    /// Rain: values at or below this are dry (build.DRY_BELOW: 1e-8 m, which covers the
    /// +-1.86e-9 m ERA5 uses for dry on some days).
    pub dry_below: f64,
    /// Physical limits (build.limits); ignored for wet/dry (always [0, inf)).
    pub lo: f64,
    pub hi: f64,
    /// Decode every blob again with the decoder (digest checked).
    pub verify: bool,
    pub threads: usize,
}

/// A finished tile: blob, decoded values, largest |error|, whether it has any value.
type Job = (Vec<u8>, Vec<f32>, f64, bool);
/// ((y0, y1), (x0, x1)) of a tile.
type TileSpan = ((usize, usize), (usize, usize));

/// One tier of one day, as `encode_day` returns it.
pub struct TierResult {
    pub tier: usize,
    pub blobs: Vec<Vec<u8>>,
    pub encoded_sha256: String,
    pub decoded_sha256: String,
    pub max_err_over_eb: f64,
    pub bytes: usize,
}

/// `x`: (T, 721, 1440) float32, row-major. `tiers`: (tier index, bound) pairs.
pub fn encode_day(
    x: &[f32],
    hours: usize,
    tiers: &[(usize, f64)],
    o: &DayOptions,
) -> Result<Vec<TierResult>> {
    let plane = NY * NX;
    if hours == 0 || hours > 65535 || hours.checked_mul(plane) != Some(x.len()) {
        return Err(Error::Refused(format!(
            "expected ({hours}, {NY}, {NX}) values"
        )));
    }
    let tl = pack::tiles();
    let nt = tl.len();
    // Tier by tier: the 256 tiles of a tier on `threads` threads (encode, then the checks
    // build.encode_day makes: mask unchanged, largest error), then the tier's hashes.
    // Only one tier's decoded values are held at a time (two while the previous tier is
    // hashed on its own thread, when running multi-threaded).
    let run = |ti: usize, eb: f64, t: usize| -> Result<Job> {
        let ((y0, y1), (x0, x1)) = tl[t];
        let (ty, tx) = (y1 - y0, x1 - x0);
        let mut tile = Vec::with_capacity(hours * ty * tx);
        for h in 0..hours {
            for y in y0..y1 {
                let r = h * plane + y * NX;
                tile.extend_from_slice(&x[r + x0..r + x1]);
            }
        }
        let shape = (hours, ty, tx);
        let verify = verifies(t, o.verify);
        let (b, y) = if o.wetdry {
            let wo = wetdry::Options {
                method: o.method,
                dry_below: o.dry_below,
                verify,
                ..Default::default()
            };
            wetdry::compress(&tile, shape, eb, &wo)?
        } else {
            let so = safe::Options {
                method: o.method,
                lo: o.lo,
                hi: o.hi,
                verify,
                ..Default::default()
            };
            safe::compress(&tile, shape, eb, &so)?
        };
        let (worst, any) = tile_error(&tile, &y).map_err(|e| Error::Broken(format!("tier {ti}: {e}")))?;
        Ok((b, y, worst, any))
    };
    let tier_result = |(ti, eb): (usize, f64), tiles: Vec<Job>| -> Result<TierResult> {
        let (worst, any) = tiles
            .iter()
            .fold((0.0f64, false), |(w, a), j| (w.max(j.2), a || j.3));
        let worst = if any { worst / eb } else { 0.0 };
        if worst > 1.0 {
            return Err(Error::Broken(format!(
                "tier {ti}: bound broken, worst {worst:.6} x bound"
            )));
        }
        let mut hs = Sha256::new();
        for j in &tiles {
            hs.update(&j.0);
        }
        let encoded_sha256 = hex(&hs.finalize());
        let decoded_sha256 = hex(&sha256_grid(&tiles, &tl, hours));
        let bytes = tiles.iter().map(|j| j.0.len()).sum();
        let blobs = tiles.into_iter().map(|j| j.0).collect();
        Ok(TierResult {
            tier: ti,
            blobs,
            encoded_sha256,
            decoded_sha256,
            max_err_over_eb: worst,
            bytes,
        })
    };
    let encode_tier = |ti: usize, eb: f64| -> Result<Vec<Job>> {
        let mut res: Vec<Option<Job>> = (0..nt).map(|_| None).collect();
        par_run(nt, o.threads, |t| run(ti, eb, t), &mut res)?;
        Ok(res
            .into_iter()
            .map(|r| r.expect("every tile encoded"))
            .collect())
    };
    if o.threads <= 1 {
        return tiers
            .iter()
            .map(|&(ti, eb)| tier_result((ti, eb), encode_tier(ti, eb)?))
            .collect();
    }
    std::thread::scope(|s| {
        let mut out = Vec::with_capacity(tiers.len());
        let mut pending: Option<std::thread::ScopedJoinHandle<'_, Result<TierResult>>> = None;
        for &(ti, eb) in tiers {
            let tiles = encode_tier(ti, eb)?;
            if let Some(h) = pending.take() {
                out.push(h.join().expect("hash thread")?);
            }
            let tr = &tier_result;
            pending = Some(s.spawn(move || tr((ti, eb), tiles)));
        }
        if let Some(h) = pending {
            out.push(h.join().expect("hash thread")?);
        }
        Ok(out)
    })
}

/// Whether tile t's blob is decoded again by the decoder (digest checked) before it is
/// accepted: every tile with `verify`; without it (NEVE_ENCODE_VERIFY=0) still one tile
/// in 17 (t = 0, 17, .., 255: one in every row and column of tiles), so a fault in the
/// encoder's range coder or traversal cannot pass a whole day unseen, for ~6 % of the
/// cost of verifying everything.
pub fn verifies(t: usize, verify: bool) -> bool {
    verify || t % 17 == 0
}

/// Largest |decoded - source| over the finite source values of a tile, and whether it
/// has any finite value. NaN (missing) must stay NaN and +-inf (stored exactly) must
/// come back as the same infinity; they are checked on their own and kept out of the
/// error, so they never hide (inf - inf = NaN) or replace the finite error.
pub fn tile_error(src: &[f32], dec: &[f32]) -> std::result::Result<(f64, bool), String> {
    let (mut worst, mut any) = (0.0f64, false);
    for (&a, &v) in src.iter().zip(dec) {
        if a.is_nan() || v.is_nan() {
            if a.is_nan() != v.is_nan() {
                return Err("missing-value mask changed".into());
            }
        } else if a.is_infinite() {
            if v != a {
                return Err(format!("{a} decoded as {v}"));
            }
        } else {
            let e = (v as f64 - a as f64).abs(); // inf if v is: the bound check refuses it
            if e > worst {
                worst = e;
            }
            any = true;
        }
    }
    Ok((worst, any))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonfinite_values_do_not_hide_the_finite_error() {
        // review: [+inf, 0.09, 5] -> the finite error must still be reported
        let src = [f32::INFINITY, 0.09, 5.0, f32::NAN, f32::NEG_INFINITY];
        let dec = [f32::INFINITY, 0.0, 5.0, f32::NAN, f32::NEG_INFINITY];
        let (w, any) = tile_error(&src, &dec).unwrap();
        assert!(any);
        assert_eq!(w, 0.09f32 as f64);
        assert!(tile_error(&src, &[f32::NEG_INFINITY, 0.09, 5.0, f32::NAN, f32::NEG_INFINITY]).is_err());
        assert!(tile_error(&src, &[f32::INFINITY, 0.09, 5.0, 1.0, f32::NEG_INFINITY]).is_err());
        let (w, _) = tile_error(&[1.0], &[f32::INFINITY]).unwrap();
        assert!(w.is_infinite());
        assert_eq!(tile_error(&[f32::INFINITY, f32::NAN], &[f32::INFINITY, f32::NAN]).unwrap(), (0.0, false));
    }

    #[test]
    fn without_verify_one_tile_in_17_is_still_decoded() {
        let t: Vec<usize> = (0..256).filter(|&t| verifies(t, false)).collect();
        assert_eq!(t.len(), 16);
        let rows: std::collections::BTreeSet<usize> = t.iter().map(|t| t / 16).collect();
        let cols: std::collections::BTreeSet<usize> = t.iter().map(|t| t % 16).collect();
        assert_eq!((rows.len(), cols.len()), (16, 16));
        assert!((0..256).all(|t| verifies(t, true)));
    }
}

/// SHA-256 of the day as (T, 721, 1440) little-endian float32
/// (`np.ascontiguousarray(dec, "<f4")`), fed row by row from the tiles without
/// assembling the grid.
fn sha256_grid(tiles: &[Job], tl: &[TileSpan], hours: usize) -> [u8; 32] {
    let mut s = Sha256::new();
    let mut row = vec![0u8; 4 * NX];
    // tiles are row-major: the tiles of one band of rows are consecutive
    for h in 0..hours {
        let mut b0 = 0;
        while b0 < tl.len() {
            let (y0, y1) = tl[b0].0;
            let n = tl[b0..].iter().take_while(|t| t.0 == (y0, y1)).count();
            let ty = y1 - y0;
            for yy in 0..ty {
                for (k, &(_, (x0, x1))) in tl[b0..b0 + n].iter().enumerate() {
                    let tx = x1 - x0;
                    let src = &tiles[b0 + k].1[(h * ty + yy) * tx..(h * ty + yy + 1) * tx];
                    for (i, v) in src.iter().enumerate() {
                        row[4 * (x0 + i)..4 * (x0 + i) + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                s.update(&row);
            }
            b0 += n;
        }
    }
    s.finalize().into()
}

/// Run `f(0..n)` on `threads` scoped threads (work handed out one job at a time) and
/// put each result in `res[i]`. Stops handing out jobs at the first error.
fn par_run<T: Send>(
    n: usize,
    threads: usize,
    f: impl Fn(usize) -> Result<T> + Sync,
    res: &mut [Option<T>],
) -> Result<()> {
    let threads = threads.max(1).min(n.max(1));
    if threads == 1 {
        for (i, r) in res.iter_mut().enumerate().take(n) {
            *r = Some(f(i)?);
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let results: Vec<Mutex<Option<Result<T>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = f(i);
                if r.is_err() {
                    stop.store(true, Ordering::Relaxed);
                }
                *results[i].lock().unwrap() = Some(r);
            });
        }
    });
    for (i, m) in results.into_iter().enumerate() {
        match m.into_inner().unwrap() {
            Some(Ok(v)) => res[i] = Some(v),
            Some(Err(e)) => return Err(e),
            None => {}
        }
    }
    Ok(())
}
