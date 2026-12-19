"""CI smoke test for an installed neve-rs wheel, on the platform it was built for.

Decoder: decode every fixture blob and compare the SHA-256 of its float32 output with
the reference decoder's (expected.txt). Encoder (builds that have it): encode the 154
encoder fixture cases and compare each blob's SHA-256 with the Python encoder's
(cases.json), and check that zstd level 19 writes the golden bytes (pyzstd's, the
bytes the published data were written with). Needs numpy and pyzstd.

Coordinates (builds that have them): the Ordnance Survey worked example through the
British National Grid, and a grid reference round trip.

usage: python ci_smoke.py rust/neve-decode/tests/fixtures [rust/neve-encode/tests/fixtures]
"""
import hashlib, json, pathlib, sys

import numpy as np
import neve_rs

bad = 0
d = pathlib.Path(sys.argv[1])
expected = {}
for line in (d / "expected.txt").read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        name, digest = line.split()
        expected[name] = digest
for name, want in sorted(expected.items()):
    b = (d / f"{name}.blob").read_bytes()
    (a,) = neve_rs.decode_blobs(b, [(0, len(b))])
    got = hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()
    if got != want:
        bad += 1
        print("MISMATCH", name)
print(f"neve_rs {neve_rs.__version__}: {len(expected) - bad} of {len(expected)} fixture blobs bit-identical")
if not expected:
    bad += 1

if len(sys.argv) > 2:
    import pyzstd
    if not neve_rs.HAS_ENCODER:
        sys.exit("this neve_rs has no encoder")
    # the golden payloads live in neve.backend (stdlib-only at import)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
    from neve import backend
    # the wheel's zstd must write the golden bytes; the runner's pyzstd is only reported
    # (some Pythons link an older system zstd, e.g. 1.5.5: neve then keeps the Rust encoder
    # off and production workers refuse to start there)
    for name, f in (("neve_rs", neve_rs.zstd_compress19), ("pyzstd", lambda p: pyzstd.compress(p, 19))):
        ok = backend.zstd_golden_digest(f) == backend.ZSTD_GOLDEN_SHA256
        if name == "neve_rs":
            bad += not ok
        print(f"zstd golden bytes, {name} (zstd {pyzstd.zstd_version if name == 'pyzstd' else neve_rs.zstd_version()}):"
              f" {'ok' if ok else 'DIFFERENT' + ('' if name == 'neve_rs' else ' (runner Python, not the wheel: informational)')}")

    e = pathlib.Path(sys.argv[2])
    cases = json.loads((e / "cases.json").read_text())["cases"]
    inputs = np.frombuffer(pyzstd.decompress((e / "inputs.f32.zst").read_bytes()), "<f4")
    num = lambda v: float(v) if v in ("inf", "-inf") else v          # noqa: E731
    n_ok = 0
    for c in cases:
        x = inputs[c["offset"]:c["offset"] + int(np.prod(c["shape"]))].reshape(c["shape"]).copy()
        p = {k: num(v) for k, v in c["params"].items()}
        if c["kind"] == "wetdry":
            f = lambda: neve_rs.encode_wetdry(x, float(p["eb"]), p.get("method", "hier2"),  # noqa: E731
                                              float(p.get("dry_below", 0.0)), p.get("mask_coder", "ctx"))
        else:
            f = lambda: neve_rs.encode_safe(x, float(p["eb"]), p.get("method", "hier2"),  # noqa: E731
                                            float(p.get("lo", -np.inf)), float(p.get("hi", np.inf)),
                                            p.get("strict", True), p.get("allow_const", True),
                                            p.get("mask_coder", "zstd"))
        try:
            blob, _ = f()
            same = "error" not in c and hashlib.sha256(blob).hexdigest() == c["blob_sha256"]
        except ValueError:
            same = "error" in c
        n_ok += same
        if not same:
            print("ENCODER MISMATCH", c["name"])
    bad += n_ok != len(cases)
    print(f"encoder: {n_ok} of {len(cases)} fixture cases byte-identical to the Python encoder")
if getattr(neve_rs, "HAS_GEO", False):
    # OS guide C.1: OSGB36 52d39'27.2531"N 1d43'4.5177"E is E 651409.903 N 313177.270.
    # Through WGS84 (Helmert both ways) the grid point comes back within a centimetre.
    e, n = np.array([651409.903]), np.array([313177.270])
    lon, lat = neve_rs.geo_transform(e, n, 27700, 4326)
    e2, n2 = neve_rs.geo_transform(lon, lat, 4326, 27700)
    geo_ok = abs(e2[0] - e[0]) < 0.01 and abs(n2[0] - n[0]) < 0.01 and 1.7 < lon[0] < 1.73 and 52.6 < lat[0] < 52.67
    refs = neve_rs.geo_bng_refs(np.array([530425.0]), np.array([180800.0]))
    pe, pn, ps = neve_rs.geo_bng_parse(refs + ["TQ38SW"])
    geo_ok &= refs == ["TQ 30425 80800"] and list(pe) == [530425.0, 530000.0] and list(ps) == [1.0, 5000.0]
    bad += not geo_ok
    print(f"geo: {'ok' if geo_ok else 'WRONG'}")
sys.exit(1 if bad else 0)
