"""CI smoke test for an installed neve-rs wheel: decode every fixture blob and compare
the SHA-256 of its float32 output with the reference decoder's (expected.txt).
usage: python ci_smoke.py rust/neve-decode/tests/fixtures"""
import hashlib, pathlib, sys

import numpy as np
import neve_rs

d = pathlib.Path(sys.argv[1])
expected = {}
for line in (d / "expected.txt").read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        name, digest = line.split()
        expected[name] = digest

bad = 0
for name, want in sorted(expected.items()):
    b = (d / f"{name}.blob").read_bytes()
    (a,) = neve_rs.decode_blobs(b, [(0, len(b))])
    got = hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()
    if got != want:
        bad += 1
        print("MISMATCH", name)
print(f"neve_rs {neve_rs.__version__}: {len(expected) - bad} of {len(expected)} fixture blobs bit-identical")
sys.exit(1 if bad or not expected else 0)
