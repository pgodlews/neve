use neve_geo::bng::{bng_parse, bng_ref, bng_refs, bng_tile};
use neve_geo::crs::{transform, Crs, TransverseMercator};
use neve_geo::tiles::TileIndex;

/// Ordnance Survey worked example (A guide to coordinate systems in Great Britain, C.1):
/// OSGB36 52°39'27.2531"N 1°43'4.5177"E is E 651409.903, N 313177.270.
#[test]
fn os_worked_example() {
    let lat = 52.0 + 39.0 / 60.0 + 27.2531 / 3600.0;
    let lon = 1.0 + 43.0 / 60.0 + 4.5177 / 3600.0;
    let tm = TransverseMercator::bng();
    let (e, n) = tm.forward(lon, lat);
    assert!((e - 651409.903).abs() < 1e-3, "{e}");
    assert!((n - 313177.270).abs() < 1e-3, "{n}");
    let (lo, la) = tm.inverse(e, n);
    assert!((lo - lon).abs() < 1e-10 && (la - lat).abs() < 1e-10);
}

#[test]
fn round_trips() {
    let lon: Vec<f64> = (0..200).map(|i| -7.5 + i as f64 * 0.045).collect();
    let lat: Vec<f64> = (0..200).map(|i| 50.0 + i as f64 * 0.04).collect();
    for epsg in [27700, 2157, 32630, 32730, 3857] {
        let (x, y) = transform(&lon, &lat, 4326, epsg, 0).unwrap();
        let (lo, la) = transform(&x, &y, epsg, 4326, 0).unwrap();
        // BNG goes through the Helmert shift at height 0 both ways: a few mm round trip,
        // as in the NumPy code
        let tol = if epsg == 27700 { 1e-7 } else { 1e-9 };
        for i in 0..lon.len() {
            assert!((lo[i] - lon[i]).abs() < tol && (la[i] - lat[i]).abs() < tol, "EPSG:{epsg} point {i}");
        }
    }
    // threaded and single-threaded agree exactly
    let big: Vec<f64> = (0..100_000).map(|i| 100000.0 + i as f64 * 5.0).collect();
    let a = transform(&big, &big, 27700, 4326, 1).unwrap();
    let b = transform(&big, &big, 27700, 4326, 8).unwrap();
    assert_eq!(a, b);
    assert!(Crs::from_epsg(9999).is_err());
}

#[test]
fn grid_references() {
    assert_eq!(bng_ref(530425.0, 180800.0, 10, " ").unwrap(), "TQ 30425 80800");
    assert_eq!(bng_ref(530425.0, 180800.0, 6, " ").unwrap(), "TQ 304 808");
    assert_eq!(bng_ref(530425.0, 180800.0, 0, " ").unwrap(), "TQ");
    assert_eq!(bng_tile(530425.0, 180800.0, 5000).unwrap(), "TQ38SW");
    assert_eq!(bng_tile(530425.0, 180800.0, 1000).unwrap(), "TQ3080");
    assert_eq!(bng_parse("TQ2979").unwrap(), (529000.0, 179000.0, 1000.0));
    assert_eq!(bng_parse("tq 30425 80800").unwrap(), (530425.0, 180800.0, 1.0));
    assert_eq!(bng_parse("TQ38SW").unwrap(), (530000.0, 180000.0, 5000.0));
    assert!(bng_parse("TQ385").is_err());
    assert!(bng_parse("SE2NE").is_err());
    assert!(bng_ref(-1.0, 0.0, 10, " ").is_err());
    assert!(bng_ref(f64::NAN, 0.0, 10, " ").is_err());
    let e = bng_refs(&[0.0, 1.0e9], &[0.0, 0.0], 10, " ", 0).unwrap_err();
    assert!(e.0.starts_with("point 1:"), "{e}");
    // every 100 km square: ref -> parse -> same corner
    for ex in 0..7 {
        for ny in 0..13 {
            let r = bng_ref(ex as f64 * 1e5 + 12345.0, ny as f64 * 1e5 + 67890.0, 4, "").unwrap();
            let (e, n, s) = bng_parse(&r).unwrap();
            assert_eq!((e, n, s), (ex as f64 * 1e5 + 12000.0, ny as f64 * 1e5 + 67000.0, 1000.0), "{r}");
        }
    }
}

#[test]
fn tile_lookup() {
    // 3 x 2 regular tiles of 10 x 10, one missing
    let kx = [0, 1, 2, 0, 2];
    let ky = [0, 0, 0, 1, 1];
    let reg = TileIndex::regular(100.0, 200.0, 10.0, 10.0, &kx, &ky).unwrap();
    let bounds: Vec<[f64; 4]> = kx.iter().zip(&ky).map(|(&a, &b)| {
        let (x0, y0) = (100.0 + a as f64 * 10.0, 200.0 + b as f64 * 10.0);
        [x0, y0, x0 + 10.0, y0 + 10.0]
    }).collect();
    let irr = TileIndex::irregular(&bounds).unwrap();
    let xs = [100.0, 109.999, 110.0, 125.0, 115.0, 99.0, 130.0, f64::NAN, 105.0];
    let ys = [200.0, 205.0, 205.0, 215.0, 215.0, 205.0, 205.0, 205.0, 219.999];
    let want = [0, 0, 1, 4, -1, -1, -1, -1, 3];
    assert_eq!(reg.lookup(&xs, &ys, 0).unwrap(), want);
    assert_eq!(irr.lookup(&xs, &ys, 0).unwrap(), want);
    // overlapping tiles: the first listed wins
    let ov = TileIndex::irregular(&[[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 100.0, 100.0], [0.0, 0.0, 2.0, 2.0]]).unwrap();
    assert_eq!(ov.lookup(&[1.0, 6.0, 50.0, 100.0], &[1.0, 6.0, 50.0, 50.0], 0).unwrap(), [0, 0, 1, -1]);
}
