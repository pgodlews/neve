//! Byte identity with the Python/numba encoder: every case in tests/fixtures/cases.json
//! (written by parity/gen_fixtures.py with the Python encoder) is encoded here and its
//! blob must have the same SHA-256 as the Python blob, the decoded float32 values the
//! same SHA-256 as Python's, and the inputs Python refuses must be refused. Every blob
//! is also decoded by neve-decode (digest checked) and its values checked against the
//! bound.

use std::path::Path;

use neve_decode::blob;
use neve_decode::hash::{hex, sha256};
use neve_decode::npy::sha256_f32;
use neve_encode::safe::{self, MaskCoder, Method};
use neve_encode::{wetdry, Error};
use serde_json::Value;

fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        v => v.as_f64().unwrap(),
    }
}

#[test]
fn python_encoder_fixtures_byte_identical() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let raw =
        zstd::stream::decode_all(&std::fs::read(dir.join("inputs.f32.zst")).unwrap()[..]).unwrap();
    let inputs: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let doc: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    let cases = doc["cases"].as_array().unwrap();
    let (mut same, mut refused, mut real) = (0, 0, 0);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let sh: Vec<usize> = c["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let shape = (sh[0], sh[1], sh[2]);
        let off = c["offset"].as_u64().unwrap() as usize;
        let x = &inputs[off..off + sh[0] * sh[1] * sh[2]];
        let p = &c["params"];
        let eb = num(&p["eb"]);
        let method =
            Method::parse(p.get("method").and_then(|v| v.as_str()).unwrap_or("hier2")).unwrap();
        let res = if c["kind"] == "wetdry" {
            let o = wetdry::Options {
                method,
                dry_below: p.get("dry_below").map(num).unwrap_or(0.0),
                mask_coder: MaskCoder::parse(
                    p.get("mask_coder")
                        .and_then(|v| v.as_str())
                        .unwrap_or("ctx"),
                )
                .unwrap(),
                verify: true,
            };
            wetdry::compress(x, shape, eb, &o)
        } else {
            let o = safe::Options {
                method,
                lo: p.get("lo").map(num).unwrap_or(f64::NEG_INFINITY),
                hi: p.get("hi").map(num).unwrap_or(f64::INFINITY),
                strict: p.get("strict").and_then(|v| v.as_bool()).unwrap_or(true),
                allow_const: p
                    .get("allow_const")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                mask_coder: MaskCoder::parse(
                    p.get("mask_coder")
                        .and_then(|v| v.as_str())
                        .unwrap_or("zstd"),
                )
                .unwrap(),
                verify: true,
            };
            safe::compress(x, shape, eb, &o)
        };
        if c.get("error").is_some() {
            assert!(
                matches!(res, Err(Error::Refused(_))),
                "{name}: Python refuses this input, Rust did not"
            );
            refused += 1;
            continue;
        }
        let (b, y) = res.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            hex(&sha256(&b)),
            c["blob_sha256"].as_str().unwrap(),
            "{name}: blob differs from Python's"
        );
        assert_eq!(
            hex(&sha256_f32(&y)),
            c["decoded_sha256"].as_str().unwrap(),
            "{name}: decoded values differ"
        );
        // independent decode, digest checked, and the bound
        let (_, yd) = blob::decode_any(&b, blob::Options::default()).unwrap();
        assert!(
            yd.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}"
        );
        let strict = p.get("strict").and_then(|v| v.as_bool()).unwrap_or(true);
        if strict {
            for (i, (&a, &v)) in x.iter().zip(&yd).enumerate() {
                if a.is_nan() {
                    assert!(
                        v.is_nan() || c["kind"] == "wetdry",
                        "{name}: missing value {i} decoded {v}"
                    );
                } else if a.is_finite() && c["kind"] != "wetdry"
                    || (c["kind"] == "wetdry" && a > 0.0)
                {
                    assert!(
                        ((v as f64) - (a as f64)).abs() <= eb,
                        "{name}: value {i}: {a} -> {v}"
                    );
                }
            }
        }
        if name.starts_with("real-") {
            real += 1;
        }
        same += 1;
    }
    assert_eq!(real, 90, "18 variables x 5 tiers");
    assert!(
        same >= 140 && refused == 3,
        "{same} identical, {refused} refused"
    );
}
