"""Write the encoder fixtures: inputs and what the Python/numba encoder makes of them.

    python gen_fixtures.py DAY_DIR [OUT_DIR]

DAY_DIR: one ARCO-ERA5 day as <var>.npy (24, 721, 1440) float32 (all 18 variables).
OUT_DIR defaults to ../tests/fixtures. Run from the repository root with src/ importable.

Writes
  inputs.f32.zst  every case's float32 input, concatenated, zstd level 19
  cases.json      per case: how to encode it, where its input is, and the SHA-256 of the
                  blob and of the decoded float32 values the Python encoder produced (or
                  the error it raised)

Cases: synthetic fields (every blob feature the build can produce: hier2 and hier,
missing-value masks coded with zstd and with the context coder, physical limits,
exceptions, the self-check patch next to a power of two, constant tiles, a whole-globe
blob that wraps in longitude, refused bounds, every wet/dry rain case) and a real
12 x 24 crop of all 18 variables (Alps and Gulf of Genoa: land/sea mask, snow,
rain) at every tier. The Rust test (tests/fixtures.rs) and tests/test_rust_encoder.py
both read these files.
"""
import hashlib, json, pathlib, sys

import numpy as np
import pyzstd

from neve import build, safe, wetdry
from neve.tiers import TIERS

VARS = ["t2m", "d2m", "skt", "sst", "u10", "v10", "u100", "v100", "i10fg", "msl", "sp", "tcc",
        "tp", "sd", "tcwv", "ssrd", "cape", "swh"]
CROP = (slice(None), slice(176, 188), slice(20, 44))   # 46-43 N, 5-11 E


def smooth(shape, seed, base=280.0, amp=10.0, noise=0.3):
    rng = np.random.default_rng(seed)
    T, Y, X = shape
    t, y, x = np.meshgrid(np.arange(T), np.arange(Y), np.arange(X), indexing="ij")
    f = base + amp * np.sin(x / 7.0 + t / 5.0) * np.cos(y / 9.0) + 0.3 * amp * np.cos(x / 23.0 - y / 11.0)
    return (f + noise * rng.standard_normal(shape)).astype(np.float32)


def rainlike(shape, seed, eb):
    rng = np.random.default_rng(seed)
    f = smooth(shape, seed, 0.0, 1.0, 0.2).astype(np.float64)
    x = np.where(f > 0.4, (f - 0.4) * 30 * eb, 0.0)
    x = np.where(rng.random(shape) < 0.02, rng.random(shape) * eb * 0.5, x)   # drizzle
    return x.astype(np.float32)


def synthetic():
    """(name, x, kind, params) for the synthetic cases."""
    out = []

    def s(name, x, eb, **kw):
        out.append((name, x, "safe", dict(eb=eb, **kw)))

    def w(name, x, eb, **kw):
        out.append((name, x, "wetdry", dict(eb=eb, **kw)))

    shapes = {"small": (24, 13, 17), "odd": (5, 7, 9), "one": (1, 1, 1), "long": (40, 9, 11),
              "globe": (2, 3, 1440)}
    for sn, shp in shapes.items():
        x = smooth(shp, 1)
        for m in ("hier2", "hier"):
            s(f"syn-{sn}-{m}", x, 0.1, method=m)
        s(f"syn-{sn}-hier2-loose", x, 0.1, strict=False)
        xm = x.copy()
        xm[..., : max(1, shp[2] // 3)] = np.nan
        s(f"syn-{sn}-hier2-nan", xm, 0.05)
        s(f"syn-{sn}-hier2-lo0", rainlike(shp, 2, 1e-4), 1e-4, lo=0.0)
        c = np.clip(smooth(shp, 3, 0.5, 0.6, 0.05), 0, 1)
        s(f"syn-{sn}-hier2-unit", c, 1e-3, lo=0.0, hi=1.0)
        s(f"syn-{sn}-hier-unit", c, 1e-3, method="hier", lo=0.0, hi=1.0)
    shp = (24, 13, 17)
    n = int(np.prod(shp))
    s("const-value", (np.full(shp, 287.25) + 0.01 * np.sin(np.arange(17))).astype(np.float32), 0.1)
    s("const-allnan", np.full(shp, np.nan, np.float32), 0.1)
    cm = np.full(shp, 271.3, np.float32); cm[:, :, :8] = np.nan
    s("const-partnan", cm, 0.1)
    s("const-dry", np.full(shp, 1e-6, np.float32), 1e-4, lo=0.0)
    s("const-overcast", np.full(shp, 0.9995, np.float32), 1e-3, lo=0.0, hi=1.0)
    s("const-off", np.full(shp, 3.0, np.float32), 0.1, allow_const=False)
    xo = smooth(shp, 6)
    xo[0, 0, 0] = np.inf; xo[3, 7, 11] = -np.inf; xo[5, 5, 5] = 2.0 ** 100; xo[23, 12, 16] = -3 * 2.0 ** 90
    s("outl-inf-huge", xo, 0.1)
    ro = rainlike(shp, 7, 1e-4)
    ro[2, 2, 2] = -0.5; ro[4, 4, 4] = -1e-3
    s("outl-below-lo", ro, 1e-4, lo=0.0)
    co = np.clip(smooth(shp, 8, 0.5, 0.6, 0.05), 0, 1); co[1, 1, 1] = 1.7
    s("outl-above-hi", co, 1e-3, lo=0.0, hi=1.0)
    s("outl-all", np.full((2, 3, 4), np.inf, np.float32), 0.1)
    xn = xo.copy(); xn[:, :, 10:] = np.nan
    s("outl-and-nan", xn, 0.1)
    p2 = (255.95 + 0.04 * np.sin(np.arange(n).reshape(shp) / 50.0)).astype(np.float32)
    s("outl-pow2", p2, 0.01)                 # self-check patch: 255.99 decoding past 256
    s("outl-pow2-loose", p2, 0.01, strict=False)
    r = rainlike(shp, 9, 1e-4)
    rm = np.where(r > 0, r, np.nan).astype(np.float32)
    s("mask-ctx", rm, 1e-4, lo=0.0, mask_coder="ctx")
    s("mask-zstd", rm, 1e-4, lo=0.0, mask_coder="zstd")
    s("mask-ctx-t1", rm[:1], 1e-4, lo=0.0, mask_coder="ctx")
    s("msl-tight", smooth(shp, 12, 101325.0, 2000.0, 20.0), 1.0)
    s("tiny-eb", smooth(shp, 13, 0.0, 1e-3, 1e-5), 1e-6)
    s("refused-eb-below-float32", smooth(shp, 14), 1e-6)       # 1e-6 K at 280 K: refused
    s("refused-eb-zero", smooth(shp, 14), 0.0)
    w("wd-ctx", r, 1e-4)
    w("wd-zstd", r, 1e-4, mask_coder="zstd")
    w("wd-drybelow", r, 1e-4, dry_below=2e-5)
    w("wd-alldry", np.zeros(shp, np.float32), 1e-4)
    w("wd-allwet", (np.abs(smooth(shp, 10, 0.0, 1.0, 0.1)) * 1e-3 + 1e-6).astype(np.float32), 1e-4)
    w("wd-drizzle", (np.random.default_rng(11).random(shp) * 0.9e-4).astype(np.float32), 1e-4)
    w("wd-negdry", np.where(r > 0, r, np.float32(-1.9e-9)).astype(np.float32), 1e-4)
    w("wd-method-hier", r, 1e-4, method="hier")
    w("wd-refused-negative", np.full(shp, -1.0, np.float32), 1e-4)
    return out


def real(day):
    out = []
    for v in VARS:
        x = np.ascontiguousarray(np.load(f"{day}/{v}.npy", mmap_mode="r")[CROP], np.float32)
        lo, hi = build.limits(v)
        for ti, eb in enumerate(TIERS[v]):
            if v in build.WETDRY:
                out.append((f"real-{v}-t{ti}", x, "wetdry", dict(eb=eb)))
            else:
                out.append((f"real-{v}-t{ti}", x, "safe", dict(eb=eb, lo=lo, hi=hi)))
    return out


def python_encode(x, kind, p):
    """The reference: neve.safe.compress / neve.wetdry.compress, return_decoded=True."""
    p = dict(p)
    eb = p.pop("eb")
    if kind == "wetdry":
        return wetdry.compress(x, eb, p.get("method", "hier2"), p.get("dry_below", 0.0), True,
                               p.get("mask_coder", "ctx"))
    return safe.compress(x, eb, p.get("method", "hier2"), p.get("lo", -np.inf), p.get("hi", np.inf),
                         strict=p.get("strict", True), return_decoded=True,
                         allow_const=p.get("allow_const", True), mask_coder=p.get("mask_coder", "zstd"))


def main():
    day = sys.argv[1]
    out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else pathlib.Path(__file__).parents[1] / "tests/fixtures")
    out.mkdir(parents=True, exist_ok=True)
    cases, chunks, off, seen = [], [], 0, {}
    for name, x, kind, p in synthetic() + real(day):
        x = np.ascontiguousarray(x, "<f4")
        key = hashlib.sha256(x.tobytes()).hexdigest()
        if key not in seen:                     # each distinct input is stored once
            seen[key] = off
            chunks.append(x.tobytes())
            off += x.size
        c = dict(name=name, kind=kind, shape=list(x.shape), offset=seen[key],
                 params={k: (str(v) if isinstance(v, float) and np.isinf(v) else v) for k, v in p.items()})
        try:
            b, y = python_encode(x, kind, p)
            c["blob_sha256"] = hashlib.sha256(b).hexdigest()
            c["blob_bytes"] = len(b)
            c["decoded_sha256"] = hashlib.sha256(np.ascontiguousarray(y, "<f4").tobytes()).hexdigest()
        except ValueError as e:
            c["error"] = str(e)
        cases.append(c)
    (out / "inputs.f32.zst").write_bytes(pyzstd.compress(b"".join(chunks), 19))
    (out / "cases.json").write_text(json.dumps(dict(
        note="generated by parity/gen_fixtures.py with the Python/numba encoder; inf limits as strings",
        cases=cases), indent=1))
    print(f"{len(cases)} cases, {off} values, {sum(1 for c in cases if 'error' in c)} refused")


if __name__ == "__main__":
    main()
