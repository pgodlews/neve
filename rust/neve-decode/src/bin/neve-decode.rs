//! neve-decode: decode Névé month packs (.e5c) or single tile blobs to float32.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use neve_decode::blob::{self, Options};
use neve_decode::npy;
use neve_decode::pack::{self, Pack, NX, NY};
use neve_decode::{Error, Result};

#[derive(Parser)]
#[command(
    name = "neve-decode",
    version,
    about = "Decode Névé compressed ERA5 files to float32"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// Worker threads (default: all cores)
    #[arg(long, global = true)]
    threads: Option<usize>,
    /// Skip the per-blob check of decoded values against the encoder's digest
    #[arg(long, global = true)]
    no_digest: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Fmt {
    /// raw little-endian float32, C order
    F32,
    /// NumPy .npy
    Npy,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print the header of a month pack or blob
    Info { file: PathBuf },
    /// Decode a month pack (whole globe; all hours, or --days / --hours), or a single
    /// E5C1 / EWD1 blob file, to raw float32 or .npy
    Decode {
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// output format (default: from the extension, .npy -> npy, else f32)
        #[arg(long, value_enum)]
        format: Option<Fmt>,
        /// day indexes within the month, START:END (end exclusive)
        #[arg(long)]
        days: Option<String>,
        /// hour indexes within the month, START:END (end exclusive); overrides --days
        #[arg(long)]
        hours: Option<String>,
    },
    /// Decode one tile of one day: (hours, tile rows, tile columns)
    Tile {
        file: PathBuf,
        #[arg(long)]
        tile: usize,
        #[arg(long)]
        day: usize,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, value_enum)]
        format: Option<Fmt>,
    },
    /// Decode one variable over an hour range from a dataset tree
    /// (tier{N}/{var}/{YYYY}/{YYYY-MM}.e5c), whole globe
    Range {
        root: PathBuf,
        var: String,
        tier: u32,
        /// first hour, YYYY-MM-DDTHH
        start: String,
        /// last hour (inclusive), YYYY-MM-DDTHH
        end: String,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, value_enum)]
        format: Option<Fmt>,
    },
    /// Check a month pack: structure and blob digests; with --manifest also decode every
    /// day and compare with the manifest's decoded_sha256 (and the file's sha256)
    Verify {
        file: PathBuf,
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// Time decoding of a month pack (decoded values are discarded)
    Bench {
        file: PathBuf,
        #[arg(long)]
        days: Option<String>,
        /// repeat and report the best run
        #[arg(long, default_value_t = 1)]
        repeat: usize,
    },
}

fn parse_span(s: &str, n: usize) -> Result<(usize, usize)> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| Error::Format(format!("expected START:END, got {s:?}")))?;
    let a: usize = if a.is_empty() {
        0
    } else {
        a.parse()
            .map_err(|_| Error::Format(format!("bad start {a:?}")))?
    };
    let b: usize = if b.is_empty() {
        n
    } else {
        b.parse()
            .map_err(|_| Error::Format(format!("bad end {b:?}")))?
    };
    if a >= b || b > n {
        return Err(Error::Format(format!("span {a}:{b} outside 0:{n}")));
    }
    Ok((a, b))
}

fn fmt_of(out: &Path, f: Option<Fmt>) -> Fmt {
    f.unwrap_or(if out.extension().is_some_and(|e| e == "npy") {
        Fmt::Npy
    } else {
        Fmt::F32
    })
}

fn open_out(out: &Path, fmt: Fmt, shape: &[usize]) -> Result<BufWriter<File>> {
    let mut w = BufWriter::with_capacity(1 << 22, File::create(out)?);
    if let Fmt::Npy = fmt {
        w.write_all(&npy::npy_header(shape))?;
    }
    Ok(w)
}

fn is_pack(path: &Path) -> Result<bool> {
    let mut m = [0u8; 4];
    use std::io::Read;
    File::open(path)?.read_exact(&mut m)?;
    Ok(&m == pack::MAGIC)
}

/// Days in a month (proleptic Gregorian).
fn month_days(y: i32, m: u32) -> u32 {
    match m {
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
                29
            } else {
                28
            }
        }
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn parse_hour(s: &str) -> Result<(i32, u32, u32, usize)> {
    let bad = || Error::Format(format!("expected YYYY-MM-DDTHH, got {s:?}"));
    let (d, h) = s.split_once('T').ok_or_else(bad)?;
    let p: Vec<&str> = d.split('-').collect();
    if p.len() != 3 {
        return Err(bad());
    }
    let y: i32 = p[0].parse().map_err(|_| bad())?;
    let m: u32 = p[1].parse().map_err(|_| bad())?;
    let dd: u32 = p[2].parse().map_err(|_| bad())?;
    let h: usize = h.parse().map_err(|_| bad())?;
    if !(1..=12).contains(&m) || dd < 1 || dd > month_days(y, m) || h > 23 {
        return Err(bad());
    }
    Ok((y, m, dd, h))
}

/// One line for `info`: "era5 (all N days)", or the counts and the ERA5T dates.
fn products_summary(p: &Pack) -> String {
    let t: Vec<&str> = p
        .products
        .iter()
        .zip(&p.dates)
        .filter(|(x, _)| x.as_str() == "era5t")
        .map(|(_, d)| d.as_str())
        .collect();
    if t.is_empty() {
        format!("era5 (all {} days)", p.n_days())
    } else {
        format!(
            "{} era5, {} era5t (era5t: {})",
            p.n_days() - t.len(),
            t.len(),
            t.join(", ")
        )
    }
}

fn run(cli: Cli) -> Result<()> {
    let threads = cli.threads.unwrap_or_else(pack::default_threads);
    let opt = Options {
        check_digest: !cli.no_digest,
    };
    match cli.cmd {
        Cmd::Info { file } => {
            if is_pack(&file)? {
                let p = Pack::open(&file)?;
                let mut h = p.header.clone();
                if let Some(o) = h.as_object_mut() {
                    if let Some(d) = o.get("dates").and_then(|d| d.as_array()).cloned() {
                        let first = d.first().cloned().unwrap_or_default();
                        let last = d.last().cloned().unwrap_or_default();
                        o.insert(
                            "dates".into(),
                            serde_json::json!(format!("{} .. {} ({} days)", first, last, d.len())),
                        );
                    }
                    // per-day product, always shown (all "era5" when the key is absent)
                    o.insert("products".into(), serde_json::json!(products_summary(&p)));
                }
                println!("{}", serde_json::to_string_pretty(&h).unwrap_or_default());
                let mut methods = std::collections::BTreeMap::<String, usize>::new();
                let mut wet = 0usize;
                for t in 0..pack::NTILES {
                    for d in 0..p.n_days() {
                        let b = p.read_blob(t, d)?;
                        if b.starts_with(blob::WETDRY_MAGIC) {
                            wet += 1;
                        }
                        let hd = blob::peek_any(&b)?;
                        let (_, s) = blob::parse(if b.starts_with(blob::WETDRY_MAGIC) {
                            b.get(12..).unwrap_or(&[])
                        } else {
                            &b
                        })?;
                        let mtag = match s.mask.first() {
                            None => "none",
                            Some(1) if s.mask.len() == 1 => "all",
                            Some(2) => "ctxmask",
                            _ => "zstd",
                        };
                        let key = format!(
                            "{} mask={} outliers={} ebmap={} rules={}",
                            hd.method_name(),
                            mtag,
                            !s.outliers.is_empty(),
                            !s.ebmap.is_empty(),
                            hd.rules.len()
                        );
                        *methods.entry(key).or_default() += 1;
                    }
                }
                println!("blobs: {} ({} wet/dry)", pack::NTILES * p.n_days(), wet);
                for (k, v) in methods {
                    println!("  {v:6}  {k}");
                }
            } else {
                let b = std::fs::read(&file)?;
                let h = blob::peek_any(&b)?;
                println!("{h:?} method={}", h.method_name());
            }
        }
        Cmd::Decode {
            file,
            out,
            format,
            days,
            hours,
        } => {
            let fmt = fmt_of(&out, format);
            if !is_pack(&file)? {
                let b = std::fs::read(&file)?;
                let (h, y) = blob::decode_any(&b, opt)?;
                let mut w = open_out(&out, fmt, &[h.shape.0, h.shape.1, h.shape.2])?;
                npy::write_f32_le(&mut w, &y)?;
                w.flush()?;
                return Ok(());
            }
            let p = Pack::open(&file)?;
            let hpd = p.hours_per_day;
            let nh_all = p.n_days() * hpd;
            let (a, b) = match (hours, days) {
                (Some(h), _) => parse_span(&h, nh_all)?,
                (None, Some(d)) => {
                    let (d0, d1) = parse_span(&d, p.n_days())?;
                    (d0 * hpd, d1 * hpd)
                }
                (None, None) => (0, nh_all),
            };
            let mut w = open_out(&out, fmt, &[b - a, NY, NX])?;
            let mut buf = vec![0f32; hpd * NY * NX];
            for d in a / hpd..b.div_ceil(hpd) {
                let h0 = a.max(d * hpd) - d * hpd;
                let h1 = b.min((d + 1) * hpd) - d * hpd;
                let o = &mut buf[..(h1 - h0) * NY * NX];
                p.decode_day_into(d, h0, h1, threads, opt, o)?;
                npy::write_f32_le(&mut w, o)?;
            }
            w.flush()?;
        }
        Cmd::Tile {
            file,
            tile,
            day,
            out,
            format,
        } => {
            let p = Pack::open(&file)?;
            if tile >= pack::NTILES || day >= p.n_days() {
                return Err(Error::Format("tile or day out of range".into()));
            }
            let y = p.tile(tile, day, opt)?;
            let ((y0, y1), (x0, x1)) = p.tile_bounds(tile);
            let mut w = open_out(
                &out,
                fmt_of(&out, format),
                &[p.hours_per_day, y1 - y0, x1 - x0],
            )?;
            npy::write_f32_le(&mut w, &y)?;
            w.flush()?;
        }
        Cmd::Range {
            root,
            var,
            tier,
            start,
            end,
            out,
            format,
        } => {
            let s = parse_hour(&start)?;
            let e = parse_hour(&end)?;
            if (e.0, e.1, e.2, e.3) < (s.0, s.1, s.2, s.3) {
                return Err(Error::Format("end before start".into()));
            }
            // plan: (pack, day index, h0, h1)
            let mut plan: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut packs: Vec<Pack> = Vec::new();
            let (mut y, mut m) = (s.0, s.1);
            loop {
                let path = root.join(format!("tier{tier}/{var}/{y:04}/{y:04}-{m:02}.e5c"));
                let p = Pack::open(&path)
                    .map_err(|err| Error::Format(format!("{}: {err}", path.display())))?;
                let hpd = p.hours_per_day;
                if hpd != 24 {
                    return Err(Error::Format(format!(
                        "{}: {hpd} hours per day",
                        path.display()
                    )));
                }
                let d_first = if (y, m) == (s.0, s.1) { s.2 } else { 1 };
                let d_last = if (y, m) == (e.0, e.1) {
                    e.2
                } else {
                    month_days(y, m)
                };
                for dd in d_first..=d_last {
                    let date = format!("{y:04}-{m:02}-{dd:02}");
                    let di = p.dates.iter().position(|x| *x == date).ok_or_else(|| {
                        Error::Format(format!("{}: no day {date}", path.display()))
                    })?;
                    let h0 = if (y, m, dd) == (s.0, s.1, s.2) {
                        s.3
                    } else {
                        0
                    };
                    let h1 = if (y, m, dd) == (e.0, e.1, e.2) {
                        e.3 + 1
                    } else {
                        24
                    };
                    plan.push((packs.len(), di, h0, h1));
                }
                packs.push(p);
                if (y, m) == (e.0, e.1) {
                    break;
                }
                m += 1;
                if m == 13 {
                    m = 1;
                    y += 1;
                }
            }
            let nh: usize = plan.iter().map(|x| x.3 - x.2).sum();
            let mut w = open_out(&out, fmt_of(&out, format), &[nh, NY, NX])?;
            let mut buf = vec![0f32; 24 * NY * NX];
            for &(pi, d, h0, h1) in &plan {
                let o = &mut buf[..(h1 - h0) * NY * NX];
                packs[pi].decode_day_into(d, h0, h1, threads, opt, o)?;
                npy::write_f32_le(&mut w, o)?;
            }
            w.flush()?;
            eprintln!("wrote {nh} hours x {NY} x {NX} to {}", out.display());
        }
        Cmd::Verify { file, manifest } => {
            let p = Pack::open(&file)?;
            let n = p.verify()?;
            println!("{}: structure ok, {n} blob digests ok", file.display());
            if let Some(mp) = manifest {
                let m: serde_json::Value = serde_json::from_slice(&std::fs::read(&mp)?)
                    .map_err(|e| Error::Format(format!("manifest: {e}")))?;
                let var = p
                    .header
                    .get("var")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let tier = p
                    .header
                    .get("tier")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(u64::MAX);
                // whole-file sha256, if the manifest lists this file
                let rel_end = format!("tier{tier}/{var}/");
                if let Some(f) = m["files"].as_array().and_then(|fs| {
                    fs.iter().find(|f| {
                        f["path"]
                            .as_str()
                            .is_some_and(|s| s.starts_with(&rel_end) && file.ends_with(s))
                    })
                }) {
                    let got =
                        neve_decode::hash::hex(&neve_decode::hash::sha256(&std::fs::read(&file)?));
                    let want = f["sha256"].as_str().unwrap_or("");
                    println!(
                        "file sha256 {}",
                        if got == want {
                            "matches the manifest"
                        } else {
                            "DIFFERS from the manifest"
                        }
                    );
                    if got != want {
                        return Err(Error::Integrity(
                            "file sha256 differs from the manifest".into(),
                        ));
                    }
                }
                let rows = m["days"].as_array().cloned().unwrap_or_default();
                let (mut ok, mut bad, mut missing) = (0, 0, 0);
                for (d, date) in p.dates.iter().enumerate() {
                    let want = rows.iter().find(|r| {
                        r["var"].as_str() == Some(var.as_str())
                            && r["tier"].as_u64() == Some(tier)
                            && r["date"].as_str() == Some(date.as_str())
                    });
                    let Some(want) = want.and_then(|r| r["decoded_sha256"].as_str()) else {
                        missing += 1;
                        continue;
                    };
                    let got = p.day_sha256(d, threads, opt)?;
                    if got == want {
                        ok += 1;
                    } else {
                        bad += 1;
                        println!("{date}: decoded sha256 {got} != manifest {want}");
                    }
                }
                println!("decoded days matching the manifest: {ok}, differing: {bad}, not in manifest: {missing}");
                if bad > 0 {
                    return Err(Error::Integrity(
                        "decoded values differ from the manifest".into(),
                    ));
                }
            }
        }
        Cmd::Bench { file, days, repeat } => {
            let p = Pack::open(&file)?;
            let (d0, d1) = match days {
                Some(d) => parse_span(&d, p.n_days())?,
                None => (0, p.n_days()),
            };
            let ds: Vec<usize> = (d0..d1).collect();
            let mut best = f64::INFINITY;
            let mut nval = 0;
            for _ in 0..repeat.max(1) {
                let t0 = Instant::now();
                nval = p.decode_all(&ds, threads, opt)?;
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let comp: i64 = (0..pack::NTILES)
                .flat_map(|t| ds.iter().map(move |&d| (t, d)))
                .map(|(t, d)| p.entry(t, d).map(|e| e[1]).unwrap_or(0))
                .sum();
            println!(
                "{} days {d0}:{d1}: {nval} values, {:.1} MB compressed, {:.3} s, {:.0} MB/s float32 out, {:.3} s per day, threads {threads}, digest {}",
                file.display(),
                comp as f64 / 1e6,
                best,
                nval as f64 * 4.0 / 1e6 / best,
                best / ds.len() as f64,
                opt.check_digest
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("neve-decode: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_shows_products() {
        let f = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/products/mixed.e5c");
        let mut p = Pack::open(f).unwrap();
        assert_eq!(products_summary(&p), "2 era5, 1 era5t (era5t: 2026-11-30)");
        p.products = vec!["era5".into(); 3];
        assert_eq!(products_summary(&p), "era5 (all 3 days)");
    }
}
