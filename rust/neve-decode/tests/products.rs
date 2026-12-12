//! The optional pack header key `products` (FORMAT.md section 2): one "era5" or "era5t"
//! per day, absent for all-final packs.

use std::path::{Path, PathBuf};

use neve_decode::blob::Options;
use neve_decode::hash::Sha256;
use neve_decode::pack::Pack;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// A pack with this header, an all-zero index and no blobs (enough for `Pack::open`).
fn pack_file(name: &str, header: &serde_json::Value) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("neve-products-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = header["n_days"].as_u64().unwrap() as usize;
    let index = vec![0u8; 256 * n * 24];
    let hb = serde_json::to_vec(header).unwrap();
    let mut s = Sha256::new();
    s.update(&hb);
    s.update(&index);
    let mut f = b"E5CM".to_vec();
    f.extend_from_slice(&2u16.to_le_bytes());
    f.extend_from_slice(&(hb.len() as u32).to_le_bytes());
    f.extend_from_slice(&s.finish());
    f.extend_from_slice(&hb);
    f.extend_from_slice(&index);
    let p = dir.join(name);
    std::fs::write(&p, f).unwrap();
    p
}

fn header(products: Option<serde_json::Value>) -> serde_json::Value {
    let mut h = serde_json::json!({"n_days": 2, "dates": ["2026-11-29", "2026-11-30"],
        "hours_per_day": 24, "index_bytes": 256 * 2 * 24, "var": "t2m", "tier": 2});
    if let Some(p) = products {
        h["products"] = p;
    }
    h
}

#[test]
fn absent_key_means_all_era5() {
    let p = Pack::open(pack_file("absent.e5c", &header(None))).unwrap();
    assert_eq!(p.products, vec!["era5", "era5"]);
    // null is read as absent, as the Python reader (pack.check_products) does
    let p = Pack::open(pack_file(
        "null.e5c",
        &header(Some(serde_json::Value::Null)),
    ))
    .unwrap();
    assert_eq!(p.products, vec!["era5", "era5"]);
}

#[test]
fn valid_mixed_list() {
    let h = header(Some(serde_json::json!(["era5", "era5t"])));
    let p = Pack::open(pack_file("mixed.e5c", &h)).unwrap();
    assert_eq!(p.products, vec!["era5", "era5t"]);
}

#[test]
fn bad_products_are_refused() {
    for (i, bad) in [
        serde_json::json!(["era5"]),                   // too short
        serde_json::json!(["era5", "era5t", "era5t"]), // too long
        serde_json::json!([]),
        serde_json::json!(["era5", "final"]), // bad value
        serde_json::json!(["era5", "ERA5T"]),
        serde_json::json!(["era5", 1]),
        serde_json::json!(["era5", null]),
        serde_json::json!("era5t"), // not a list
        serde_json::json!({"0": "era5"}),
        serde_json::json!(true),
    ]
    .into_iter()
    .enumerate()
    {
        let e = Pack::open(pack_file(
            &format!("bad{i}.e5c"),
            &header(Some(bad.clone())),
        ))
        .err()
        .unwrap_or_else(|| panic!("{bad} accepted"))
        .to_string();
        assert!(e.contains("products"), "{bad}: {e}");
    }
}

#[test]
fn mixed_month_written_by_python() {
    // tests/fixtures/products/mixed.e5c, made by make.py there with neve.pack.write
    let p = Pack::open(fixtures().join("products/mixed.e5c")).unwrap();
    assert_eq!(p.dates, vec!["2026-11-28", "2026-11-29", "2026-11-30"]);
    assert_eq!(p.products, vec!["era5", "era5", "era5t"]);
    assert_eq!(p.verify().unwrap(), 256 * 3);
    // each day decodes to its constant (280, 281, 282 K)
    let mut out = vec![0f32; 721 * 1440];
    for d in 0..3 {
        p.decode_day_into(d, 0, 1, 2, Options::default(), &mut out)
            .unwrap();
        assert!(out.iter().all(|&v| v == 280.0 + d as f32), "day {d}");
    }
}
