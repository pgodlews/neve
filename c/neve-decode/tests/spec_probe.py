#!/usr/bin/env python3
"""Black-box probes for questions FORMAT.md leaves open.

Each probe writes a small one-day month pack, from the specification alone, whose
256 tiles are hand-made E5C1 blobs. Where the spec allows two readings, one pack is
written per reading, with the blob digests computed under that reading; the
decoder that accepts a pack (digest check passes) follows that reading. The packs
are then read by the Python reference (`neve.pack.Pack(path).read(days=[0])`, the
only Python API used), the Rust CLI and the C CLI.

    python spec_probe.py WORK_DIR --c NEVE_DECODE_C --rust NEVE_DECODE \
        [--python PYTHON --py-src REPO/src]

Needs the `zstandard` module for the mask probes (skipped without it).
"""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import zlib

YT = [round(i * 721 / 16) for i in range(17)]  # Python round() is half-even, like the spec
XT = [90 * i for i in range(17)]
HPD = 24


def f32(x):
    """float32 rounding (overflow to inf), as bytes and back"""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_bytes(vals):
    out = bytearray()
    for v in vals:
        if isinstance(v, int):           # raw bit pattern
            out += struct.pack("<I", v)
        else:
            try:
                out += struct.pack("<f", v)
            except OverflowError:
                out += struct.pack("<f", math.copysign(math.inf, v))
    return bytes(out)


def blob_e5c1(method, shape, eb, lo, hi, digest, payload=b"", mask=b"", outl=b"", ebmap=b""):
    T, Y, X = shape
    body = struct.pack("<B3HdddB", method, T, Y, X, eb, lo, hi, 0) + digest
    for s in (payload, mask, outl, ebmap):
        body += struct.pack("<I", len(s)) + s
    return b"E5C1" + struct.pack("<HI", 3, zlib.crc32(body) & 0xFFFFFFFF) + body


def b2(data):
    return hashlib.blake2b(data, digest_size=8).digest()


def write_pack(path, var, tier, blobs, header_extra=None, minimal=False):
    """blobs[t] = bytes of tile t (one day)"""
    dates = ["2000-01-01"]
    D = 1
    h = {"dates": dates, "n_days": D, "hours_per_day": HPD, "index_bytes": 256 * D * 24,
         "var": var, "tier": tier}
    if not minimal:
        h.update({"arco_name": var, "codec": "hier2", "eb": 0.1, "format": "e5cm-4", "grid": [721, 1440],
                  "hi": None, "lo": None, "layout": "tile-major", "licence": "test", "month": "2000-01",
                  "source": "spec probe", "tiles": [16, 16], "version": 2})
    if header_extra:
        h.update(header_extra)
    hb = json.dumps(h, separators=(",", ":"), sort_keys=True).encode()
    index = bytearray()
    off = 0
    for t in range(256):
        key = json.dumps([var, tier, dates[0], t]).encode()
        index += struct.pack("<qq", off, len(blobs[t])) + b2(key + blobs[t])
        off += len(blobs[t])
    with open(path, "wb") as f:
        f.write(b"E5CM" + struct.pack("<HI", 2, len(hb)) + hashlib.sha256(hb + bytes(index)).digest())
        f.write(hb)
        f.write(index)
        for b in blobs:
            f.write(b)


def tile_shape(t):
    r, c = divmod(t, 16)
    return (HPD, YT[r + 1] - YT[r], XT[c + 1] - XT[c])


def const_pack(path, v, lo, hi, out_value, minimal=False, mask_fn=None, empty_payload=False):
    """every tile: const v; digest of a tile whose every value is out_value (a float or a
    raw uint32 bit pattern); mask_fn(shape) -> mask section bytes"""
    blobs = []
    for t in range(256):
        shape = tile_shape(t)
        n = shape[0] * shape[1] * shape[2]
        vals = [out_value] * n
        mask = b""
        if mask_fn:
            mask, nan_idx = mask_fn(shape)
            for i in nan_idx:
                vals[i] = 0x7FC00000
        payload = b"" if empty_payload else struct.pack("<d", v)
        blobs.append(blob_e5c1(7, shape, 0.1, lo, hi, b2(f32_bytes(vals)), payload, mask))
    write_pack(path, "t2m", 2, blobs, minimal=minimal)


def run_python(a, path):
    if not a.python:
        return "n/a"
    code = ("import sys\nfrom neve.pack import Pack\n"
            "try:\n a, la, lo = Pack(sys.argv[1]).read(days=[0])\n print('ok', a.shape)\n"
            "except Exception as e:\n print('refused:', type(e).__name__, str(e)[:120])\n")
    env = dict(os.environ, PYTHONPATH=os.path.abspath(a.py_src))
    r = subprocess.run([a.python, "-c", code, path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    return (r.stdout.decode().strip() or r.stderr.decode().strip().splitlines()[-1])[:160]


def run_cli(binary, path, work):
    r = subprocess.run([binary, "decode", path, "-o", os.path.join(work, "probe.f32"), "--threads", "4"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return "ok" if r.returncode == 0 else "refused: " + r.stderr.decode().strip()[:120]


def probe(a, name, variants):
    print(f"== {name}")
    for label, path in variants:
        print(f"  {label}")
        print(f"    python: {run_python(a, path)}")
        print(f"    rust:   {run_cli(a.rust, path, a.work)}")
        print(f"    c:      {run_cli(a.c, path, a.work)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--c", required=True)
    ap.add_argument("--rust", required=True)
    ap.add_argument("--python")
    ap.add_argument("--py-src")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    P = lambda n: os.path.join(a.work, n + ".e5c")

    # 1. a finite limit whose float32 overflows: section 12 says lo32 = float32(lo)
    #    "if lo is finite" -> +inf, and the clip then turns every value into +inf
    const_pack(P("lo1e300-clip-inf"), 5.0, 1e300, math.inf, math.inf)
    const_pack(P("lo1e300-no-clip"), 5.0, 1e300, math.inf, 5.0)
    probe(a, "const 5.0 with lo = 1e300 (float32(lo) overflows)",
          [("reading A: lo32 = float32(1e300) = +inf, values clipped to +inf", P("lo1e300-clip-inf")),
           ("reading B: no clip, values 5.0", P("lo1e300-no-clip"))])

    const_pack(P("hi-neg1e300-clip"), 5.0, -math.inf, -1e300, -math.inf)
    const_pack(P("hi-neg1e300-no-clip"), 5.0, -math.inf, -1e300, 5.0)
    probe(a, "const 5.0 with hi = -1e300 (float32(hi) overflows to -inf)",
          [("reading A: hi32 = -inf, values clipped to -inf", P("hi-neg1e300-clip")),
           ("reading B: no clip, values 5.0", P("hi-neg1e300-no-clip"))])
    # 1b. mixed: one limit's float32 overflows, the other is finite. Section 12 clips
    #     when either float32 limit is finite, with lo32 = float32(lo) = +inf: then
    #     min(max(v, +inf), hi32) = hi32 (reading A, Python and Rust; the C decoder
    #     used -inf for an overflowing lo, reading B, until the 2026-12 review)
    const_pack(P("mixed-lo1e300-hi1-A"), 0.0, 1e300, 1.0, 1.0)
    const_pack(P("mixed-lo1e300-hi1-B"), 0.0, 1e300, 1.0, 0.0)
    probe(a, "const 0.0 with lo = 1e300, hi = 1 (float32(lo) overflows, hi finite)",
          [("reading A: lo32 = +inf, clip gives hi32 = 1.0", P("mixed-lo1e300-hi1-A")),
           ("reading B: lo32 = -inf, values 0.0", P("mixed-lo1e300-hi1-B"))])
    const_pack(P("mixed-hi-neg1e300-lo-1-A"), 5.0, -1.0, -1e300, -math.inf)
    const_pack(P("mixed-hi-neg1e300-lo-1-B"), 5.0, -1.0, -1e300, 5.0)
    probe(a, "const 5.0 with lo = -1, hi = -1e300 (float32(hi) overflows, lo finite)",
          [("reading A: hi32 = -inf, clip gives -inf", P("mixed-hi-neg1e300-lo-1-A")),
           ("reading B: hi32 = +inf, values 5.0", P("mixed-hi-neg1e300-lo-1-B"))])

    const_pack(P("lo-flt-max-round"), 5.0, 3.4028235e38 * (1 + 2**-26), math.inf, 3.4028234663852886e38)
    probe(a, "const 5.0 with lo just above FLT_MAX (float32(lo) rounds down to FLT_MAX)",
          [("values clipped to FLT_MAX", P("lo-flt-max-round"))])

    # 2. signed zero through the clip (section 16): clip(-0.0, 0, 1)
    const_pack(P("negzero-keep"), -0.0, 0.0, 1.0, 0x80000000)
    const_pack(P("negzero-plus"), -0.0, 0.0, 1.0, 0x00000000)
    probe(a, "const -0.0 with lo = 0, hi = 1",
          [("reading A: -0.0 kept", P("negzero-keep")), ("reading B: +0.0", P("negzero-plus"))])

    # 2b. const with an empty payload (all NaN) but no all-missing mask: which NaN bits?
    const_pack(P("nan-7fc"), 0.0, -math.inf, math.inf, 0x7FC00000, empty_payload=True)
    const_pack(P("nan-ffc"), 0.0, -math.inf, math.inf, 0xFFC00000, empty_payload=True)
    probe(a, "const with an empty payload and mask 'none'",
          [("NaN = 0x7FC00000", P("nan-7fc")), ("NaN = 0xFFC00000", P("nan-ffc"))])

    # 3. a header with only the keys section 2 says a reader needs
    const_pack(P("minimal-header"), 1.0, -math.inf, math.inf, 1.0, minimal=True)
    probe(a, "header with only dates, n_days, hours_per_day, index_bytes, var, tier",
          [("minimal header", P("minimal-header"))])

    # 4. zstd mask rows longer than ceil(Y*X/8), and bytes after the zstd frame
    try:
        from compression import zstd as _z   # Python >= 3.14
        compress = lambda b: _z.compress(b, level=3)

        def compress_unsized(b):           # streaming: no content size in the frame header
            c = _z.ZstdCompressor(level=3)
            return c.compress(b) + c.flush()
    except ImportError:
        try:
            import zstandard
            compress = zstandard.ZstdCompressor(level=3).compress
            compress_unsized = None
        except ImportError:
            print("== zstd mask probes skipped (no zstd module)")
            return

    def mask_rows(shape, extra_per_row=0, trailing=b"", how="sized"):
        T, Y, X = shape
        nrow = (Y * X + 7) // 8 + extra_per_row
        rows = []
        for t in range(T):
            r = bytearray(nrow)
            r[0] = 0x80              # first point of every hour missing
            rows.append(r)
        # delta: stored row t = row t xor row t-1
        enc = bytearray(rows[0])
        for t in range(1, T):
            enc += bytes(x ^ y for x, y in zip(rows[t], rows[t - 1]))
        raw = bytes(enc)
        if how == "unsized":
            z = compress_unsized(raw)
        elif how == "two-frames":
            z = compress(raw[:len(raw) // 2]) + compress(raw[len(raw) // 2:])
        else:
            z = compress(raw)
        return z + trailing, [t * Y * X for t in range(T)]

    const_pack(P("mask-exact"), 2.0, -math.inf, math.inf, 2.0, mask_fn=lambda s: mask_rows(s))
    const_pack(P("mask-long-rows"), 2.0, -math.inf, math.inf, 2.0, mask_fn=lambda s: mask_rows(s, 1))
    const_pack(P("mask-trailing"), 2.0, -math.inf, math.inf, 2.0, mask_fn=lambda s: mask_rows(s, 0, b"\0\0\0"))
    probe(a, "zstd mask layout", [("rows of exactly ceil(Y*X/8) bytes (control)", P("mask-exact")),
                                  ("rows one byte longer", P("mask-long-rows")),
                                  ("3 bytes after the zstd frame", P("mask-trailing"))])
    if compress_unsized:
        const_pack(P("mask-unsized"), 2.0, -math.inf, math.inf, 2.0, mask_fn=lambda s: mask_rows(s, how="unsized"))
        const_pack(P("mask-two-frames"), 2.0, -math.inf, math.inf, 2.0,
                   mask_fn=lambda s: mask_rows(s, how="two-frames"))
        probe(a, "zstd frame forms", [("frame without a content size", P("mask-unsized")),
                                      ("two concatenated frames", P("mask-two-frames"))])


if __name__ == "__main__":
    sys.exit(main())
