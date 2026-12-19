//! British National Grid references, as `neve.geo.bng_ref`, `bng_parse` and `bng_tile`.

use crate::{err, par, Error, Result};

const LETTERS: &[u8; 25] = b"ABCDEFGHJKLMNOPQRSTUVWXYZ"; // no I

fn letters(e100k: i64, n100k: i64) -> Result<[u8; 2]> {
    if !((0..7).contains(&e100k) && (0..13).contains(&n100k)) {
        return err("outside the British National Grid (0-700 km east, 0-1300 km north)");
    }
    let l1 = (19 - n100k) - (19 - n100k) % 5 + (e100k + 10) / 5;
    let l2 = (19 - n100k) * 5 % 25 + e100k % 5;
    Ok([LETTERS[l1 as usize], LETTERS[l2 as usize]])
}

fn metres(v: f64) -> Result<i64> {
    if !v.is_finite() || v.abs() > 9.0e15 {
        return err(format!("{v} is not a usable easting or northing"));
    }
    Ok(v.floor() as i64)
}

/// Grid reference of the square of 10^(5 - digits/2) metres containing the point:
/// `bng_ref(530425, 180800, 10, " ") == "TQ 30425 80800"`.
pub fn bng_ref(easting: f64, northing: f64, digits: u32, sep: &str) -> Result<String> {
    if !matches!(digits, 0 | 2 | 4 | 6 | 8 | 10) {
        return err("digits must be 0, 2, 4, 6, 8 or 10");
    }
    let (e, n) = (metres(easting)?, metres(northing)?);
    let l = letters(e.div_euclid(100000), n.div_euclid(100000))?;
    let letters = std::str::from_utf8(&l).expect("ASCII");
    if digits == 0 {
        return Ok(letters.to_string());
    }
    let k = (digits / 2) as usize;
    let q = 10i64.pow(5 - k as u32);
    let es = format!("{:0k$}", e.rem_euclid(100000) / q);
    let ns = format!("{:0k$}", n.rem_euclid(100000) / q);
    Ok(if sep.is_empty() { format!("{letters}{es}{ns}") } else { format!("{letters}{sep}{es}{sep}{ns}") })
}

/// South-west corner and size of a grid reference's square: "TQ2979" -> (529000, 179000,
/// 1000); "TQ 30425 80800" -> (530425, 180800, 1); "TQ38SW" -> (530000, 180000, 5000).
/// Spaces anywhere and lower case are accepted.
pub fn bng_parse(reference: &str) -> Result<(f64, f64, f64)> {
    let bad = || Error(format!("not a British National Grid reference: {reference:?}"));
    let s: Vec<u8> = reference
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_uppercase())
        .map(|c| if c.is_ascii() { c as u8 } else { 0 })
        .collect();
    if s.len() < 2 {
        return Err(bad());
    }
    let pos = |c: u8| LETTERS.iter().position(|&l| l == c);
    let (l1, l2) = match (pos(s[0]), pos(s[1])) {
        (Some(a), Some(b)) => (a as i64, b as i64),
        _ => return Err(bad()),
    };
    let e100k = (l1 - 2).rem_euclid(5) * 5 + l2 % 5;
    let n100k = (19 - (l1 / 5) * 5) - l2 / 5;
    if !((0..7).contains(&e100k) && (0..13).contains(&n100k)) {
        return err(format!("{reference:?} is outside the British National Grid"));
    }
    let mut rest = &s[2..];
    let mut quad: Option<(i64, i64)> = None;
    if rest.len() >= 2 {
        quad = match &rest[rest.len() - 2..] {
            b"SW" => Some((0, 0)),
            b"SE" => Some((1, 0)),
            b"NW" => Some((0, 1)),
            b"NE" => Some((1, 1)),
            _ => None,
        };
        if quad.is_some() {
            rest = &rest[..rest.len() - 2];
        }
    }
    if !rest.len().is_multiple_of(2) || rest.len() > 10 || !rest.iter().all(u8::is_ascii_digit) {
        return Err(bad());
    }
    let k = rest.len() / 2;
    let mut size = 10i64.pow(5 - k as u32);
    let num = |d: &[u8]| d.iter().fold(0i64, |acc, &c| acc * 10 + (c - b'0') as i64);
    let mut e = e100k * 100000 + if k > 0 { num(&rest[..k]) * size } else { 0 };
    let mut n = n100k * 100000 + if k > 0 { num(&rest[k..]) * size } else { 0 };
    if let Some((qe, qn)) = quad {
        if size != 10000 {
            return err(format!("{reference:?}: quadrants (NE, NW, SE, SW) only follow a 10 km square"));
        }
        size /= 2;
        e += qe * size;
        n += qn * size;
    }
    Ok((e as f64, n as f64, size as f64))
}

/// Name of the square of `size` metres containing the point, without spaces:
/// 100000 -> "TQ", 10000 -> "TQ38", 5000 -> "TQ38SW", 1000 -> "TQ3080".
pub fn bng_tile(easting: f64, northing: f64, size: u32) -> Result<String> {
    if size == 5000 {
        let ns = if northing.rem_euclid(10000.0) >= 5000.0 { 'N' } else { 'S' };
        let ew = if easting.rem_euclid(10000.0) >= 5000.0 { 'E' } else { 'W' };
        let mut r = bng_ref(easting, northing, 2, "")?;
        r.push(ns);
        r.push(ew);
        return Ok(r);
    }
    let digits = match size {
        100000 => 0,
        10000 => 2,
        1000 => 4,
        100 => 6,
        10 => 8,
        1 => 10,
        _ => return err("size must be 100000, 10000, 5000, 1000, 100, 10 or 1"),
    };
    bng_ref(easting, northing, digits, "")
}

/// Run `f` on every point on `threads` threads; the first failure (lowest index) is
/// returned, prefixed with the point's index.
fn map_points<T: Send + Default + Clone, F>(n: usize, threads: usize, f: F) -> Result<Vec<T>>
where
    F: Fn(usize) -> Result<T> + Sync,
{
    let mut out: Vec<std::result::Result<T, Error>> = vec![Ok(T::default()); n];
    par::for_chunks(&mut out, threads, |start, chunk| {
        for (k, o) in chunk.iter_mut().enumerate() {
            *o = f(start + k);
        }
    });
    out.into_iter()
        .enumerate()
        .map(|(i, r)| r.map_err(|e| Error(format!("point {i}: {}", e.0))))
        .collect()
}

/// [`bng_ref`] for many points.
pub fn bng_refs(e: &[f64], n: &[f64], digits: u32, sep: &str, threads: usize) -> Result<Vec<String>> {
    if e.len() != n.len() {
        return err("eastings and northings must have the same length");
    }
    if !matches!(digits, 0 | 2 | 4 | 6 | 8 | 10) {
        return err("digits must be 0, 2, 4, 6, 8 or 10");
    }
    map_points(e.len(), threads, |i| bng_ref(e[i], n[i], digits, sep))
}

/// [`bng_tile`] for many points.
pub fn bng_tiles(e: &[f64], n: &[f64], size: u32, threads: usize) -> Result<Vec<String>> {
    if e.len() != n.len() {
        return err("eastings and northings must have the same length");
    }
    if !matches!(size, 100000 | 10000 | 5000 | 1000 | 100 | 10 | 1) {
        return err("size must be 100000, 10000, 5000, 1000, 100, 10 or 1");
    }
    map_points(e.len(), threads, |i| bng_tile(e[i], n[i], size))
}

/// [`bng_parse`] for many references: (eastings, northings, sizes).
pub fn bng_parse_many<S: AsRef<str> + Sync>(refs: &[S], threads: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let v: Vec<(f64, f64, f64)> = map_points(refs.len(), threads, |i| bng_parse(refs[i].as_ref()))?;
    let mut e = Vec::with_capacity(v.len());
    let mut n = Vec::with_capacity(v.len());
    let mut s = Vec::with_capacity(v.len());
    for (a, b, c) in v {
        e.push(a);
        n.push(b);
        s.push(c);
    }
    Ok((e, n, s))
}
