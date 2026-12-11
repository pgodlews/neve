#!/usr/bin/env python3
"""Parity harness for neve-decode-c: runs the C, Rust and Python decoders as black boxes.

Standard library only. The Python reference is used only through
`neve.pack.Pack(path).read(days=[d])`, in a subprocess of the interpreter given with
--python (with PYTHONPATH=--py-src).

Checks (each section runs when its inputs are given):

  selftest   the C self-test (hash vectors, JSON, fixtures)
  fixtures   every *.blob in --fixtures: SHA-256 of the C output vs expected.txt, and
             C output == Rust output byte for byte
  cases      every *.blob in --cases: C == Rust, and C == NAME.py.f32 when present
             (Python decoder output); corrupt-*.blob must be refused by both
  packs      every tier*/VAR/YYYY/YYYY-MM.e5c under each --packs ROOT:
             C `verify --manifest ROOT/manifests/YYYY/YYYY-MM.json` (file SHA-256,
             content_sha256, every day's encoded_sha256 and decoded_sha256), or the
             per-day SHA-256s in ROOT/expected.json; then C == Rust on the whole month,
             on an --hours range across a day boundary and on three tiles
  python     for each --py-pack: first and last day, SHA-256 of Pack.read vs C
  corrupt    --corrupt N mutated copies of every fixture blob and of one small pack
             (CRC / digests recomputed so the payload decoders run on garbage): the C
             decoder (and --asan-bin) must exit 0 or 1 without a sanitizer report, and
             when C and Rust both accept, their outputs must match

Example:
  python3 parity.py --c BUILD/neve-decode-c --rust RUST/neve-decode \\
      --selftest BUILD/nd_selftest --fixtures ../../rust/neve-decode/tests/fixtures \\
      --cases CASES/blobs --packs DATA1 --packs DATA2 \\
      --python VENV/bin/python --py-src ../../src --py-pack DATA1/tier3/sd/1979/1979-06.e5c \\
      --work /tmp/parity --corrupt 40 --asan-bin BUILD/asan/neve-decode-c
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import sys
import time
import zlib

FAILS = []
COUNTS = {}


def count(key, n=1):
    COUNTS[key] = COUNTS.get(key, 0) + n


def fail(msg):
    FAILS.append(msg)
    print("FAIL", msg, flush=True)


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def stream_sha(cmd, env=None):
    """Runs cmd (which writes raw float32 to /dev/stdout) and hashes its stdout."""
    h = hashlib.sha256()
    n = 0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    while True:
        b = p.stdout.read(1 << 22)
        if not b:
            break
        h.update(b)
        n += len(b)
    err = p.stderr.read()
    rc = p.wait()
    return rc, h.hexdigest(), n, err.decode(errors="replace")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def same_file(a, b):
    return os.path.getsize(a) == os.path.getsize(b) and sha_file(a) == sha_file(b)


# ---------------------------------------------------------------- sections

def sec_selftest(a):
    extra = []
    if a.fixtures:
        extra = [a.fixtures]
        packs = [p for root in a.packs for p in find_packs(root)]
        if packs:
            extra.append(min(packs, key=os.path.getsize))  # pack from memory == from file
    r = run([a.selftest] + extra)
    out = r.stdout.decode()
    print(out.strip().splitlines()[-1] if out.strip() else "(no output)")
    if r.returncode != 0:
        fail("selftest: " + out[-500:])
    count("selftest runs")


def decode_blob_pair(a, blob, work):
    oc, orr = os.path.join(work, "c.f32"), os.path.join(work, "r.f32")
    for f in (oc, orr):
        if os.path.exists(f):
            os.remove(f)
    rc = run([a.c, "decode", blob, "-o", oc])
    rr = run([a.rust, "decode", blob, "-o", orr])
    return rc, rr, oc, orr


def sec_fixtures(a, work):
    exp = {}
    with open(os.path.join(a.fixtures, "expected.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            name, h = line.split()
            exp[name] = h
    for blob in sorted(glob.glob(os.path.join(a.fixtures, "*.blob"))):
        name = os.path.basename(blob)[:-5]
        rc, rr, oc, orr = decode_blob_pair(a, blob, work)
        if rc.returncode != 0:
            fail(f"fixture {name}: C refused: {rc.stderr.decode().strip()}")
            continue
        if name in exp:
            if sha_file(oc) != exp[name]:
                fail(f"fixture {name}: C output differs from expected.txt")
            else:
                count("fixtures: C == expected.txt (Python)")
        if rr.returncode != 0:
            fail(f"fixture {name}: Rust refused: {rr.stderr.decode().strip()}")
        elif not same_file(oc, orr):
            fail(f"fixture {name}: C != Rust")
        else:
            count("fixtures: C == Rust")


def sec_cases(a, work):
    blobs = sorted(glob.glob(os.path.join(a.cases, "*.blob")))
    t0 = time.time()
    for blob in blobs:
        name = os.path.basename(blob)[:-5]
        rc, rr, oc, orr = decode_blob_pair(a, blob, work)
        if name.startswith("corrupt"):
            if rc.returncode == 1 and rr.returncode != 0:
                count("cases: corrupt blob refused by C and Rust")
            else:
                fail(f"case {name}: corrupt blob not refused (C rc {rc.returncode}, Rust rc {rr.returncode})")
            continue
        if rc.returncode != 0:
            fail(f"case {name}: C refused: {rc.stderr.decode().strip()}")
            continue
        py = os.path.join(a.cases, name + ".py.f32")
        if os.path.exists(py):
            if same_file(oc, py):
                count("cases: C == Python output")
            else:
                fail(f"case {name}: C != Python output")
        if rr.returncode == 0 and same_file(oc, orr):
            count("cases: C == Rust")
        else:
            fail(f"case {name}: C != Rust (Rust rc {rr.returncode})")
    rs = os.path.join(os.path.dirname(os.path.abspath(a.cases)), "rs")
    for blob in sorted(glob.glob(os.path.join(rs, "*.blob"))):
        name = os.path.basename(blob)[:-5]
        rc, rr, oc, orr = decode_blob_pair(a, blob, work)
        if rc.returncode == 1 and rr.returncode != 0:
            count("cases: corrupt blob refused by C and Rust")
        else:
            fail(f"case rs/{name}: corrupt blob not refused (C rc {rc.returncode}, Rust rc {rr.returncode})")
    print(f"  cases: {len(blobs)} blobs in {time.time() - t0:.0f} s", flush=True)


PACK_RE = re.compile(r"tier(\d+)/([^/]+)/(\d{4})/(\d{4}-\d{2})\.e5c$")


def find_packs(root):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*.e5c"), recursive=True)):
        rel = os.path.relpath(p, root)
        if PACK_RE.search(rel.replace(os.sep, "/")) and "/.cache/" not in "/" + rel:
            out.append(p)
    return out


def pack_root_and_month(path):
    m = PACK_RE.search(path.replace(os.sep, "/"))
    root = path[: m.start()].rstrip("/")
    return root, m.group(3), m.group(4), path.replace(os.sep, "/")[m.start():]


def sec_packs(a, work):
    expected_cache = {}
    for root in a.packs:
        for pk in find_packs(root):
            proot, year, month, rel = pack_root_and_month(pk)
            label = os.path.relpath(pk, root)
            man = os.path.join(proot, "manifests", year, month + ".json")
            t0 = time.time()
            rv = run([a.c, "info", pk])
            if rv.returncode != 0 and b"unsupported" in rv.stderr:
                rr = run([a.rust, "info", pk])
                if rr.returncode != 0:
                    count("packs: older pack version refused by C and Rust")
                    print(f"  {label}: {rv.stderr.decode().strip()}", flush=True)
                else:
                    fail(f"pack {label}: C refuses ({rv.stderr.decode().strip()}), Rust accepts")
                continue
            if os.path.exists(man):
                r = run([a.c, "verify", pk, "--manifest", man, "--threads", str(a.threads)])
                out = r.stdout.decode()
                m = re.search(r"decoded days: (\d+) of (\d+) checked against decoded_sha256, (\d+) mismatches", out)
                me = re.search(r"encoded days: (\d+) of", out)
                ok = r.returncode == 0 and m and m.group(1) == m.group(2) and "file sha256: ok" in out \
                    and "content_sha256: ok" in out
                if ok:
                    count("packs: verified against a manifest")
                    count("days: decoded_sha256 matched", int(m.group(1)))
                    count("days: encoded_sha256 matched", int(me.group(1)) if me else 0)
                else:
                    fail(f"pack {label}: verify --manifest failed:\n{out[-1500:]}{r.stderr.decode()[-500:]}")
            else:
                ej = os.path.join(proot, "expected.json")
                if ej not in expected_cache:
                    expected_cache[ej] = json.load(open(ej)) if os.path.exists(ej) else {}
                want = expected_cache[ej].get(rel)
                r = run([a.c, "verify", pk, "--threads", str(a.threads)])
                if r.returncode != 0:
                    fail(f"pack {label}: verify failed: {r.stdout.decode()}{r.stderr.decode()}")
                if want:
                    for d, h in enumerate(want):
                        rc, got, n, err = stream_sha([a.c, "decode", pk, "--days", f"{d}:{d + 1}", "-o", "/dev/stdout",
                                                      "--threads", str(a.threads)])
                        if rc == 0 and got == h:
                            count("days: matched expected.json")
                        else:
                            fail(f"pack {label} day {d}: C {got} != expected {h} {err}")
            # C vs Rust: whole month
            rc, hc, nc, errc = stream_sha([a.c, "decode", pk, "-o", "/dev/stdout", "--threads", str(a.threads)])
            rr, hr, nr, errr = stream_sha([a.rust, "decode", pk, "-o", "/dev/stdout", "--threads", str(a.threads)])
            if rc == 0 and rr == 0 and hc == hr and nc == nr:
                count("packs: whole month C == Rust")
            else:
                fail(f"pack {label}: whole month C ({rc}, {hc}) != Rust ({rr}, {hr}) {errc} {errr}")
            # an hour range across a day boundary
            rc, hc, _, _ = stream_sha([a.c, "decode", pk, "--hours", "20:30", "-o", "/dev/stdout"])
            rr, hr, _, _ = stream_sha([a.rust, "decode", pk, "--hours", "20:30", "-o", "/dev/stdout"])
            if rc == 0 and rr == 0 and hc == hr:
                count("packs: --hours 20:30 C == Rust")
            else:
                fail(f"pack {label}: --hours C != Rust")
            # tiles (row 8 is 46 rows), first and last day
            info = run([a.c, "info", pk]).stdout.decode()
            nd = int(re.search(r"days: (\d+)", info).group(1))
            for t in (0, 135, 255):
                for d in sorted({0, nd - 1}):
                    oc, orr = os.path.join(work, "tc.npy"), os.path.join(work, "tr.npy")
                    r1 = run([a.c, "tile", pk, "--tile", str(t), "--day", str(d), "-o", oc])
                    r2 = run([a.rust, "tile", pk, "--tile", str(t), "--day", str(d), "-o", orr])
                    if r1.returncode == 0 and r2.returncode == 0 and same_file(oc, orr):
                        count("tiles: C == Rust (.npy, byte for byte)")
                    else:
                        fail(f"pack {label}: tile {t} day {d} C != Rust")
            print(f"  {label}: {time.time() - t0:.0f} s", flush=True)


PY_SNIPPET = r"""
import hashlib, sys
import numpy as np
from neve.pack import Pack
p = Pack(sys.argv[1])
for d in sys.argv[2:]:
    arr, lats, lons = p.read(days=[int(d)])
    b = np.ascontiguousarray(arr, dtype='<f4').tobytes()
    print(d, arr.shape, hashlib.sha256(b).hexdigest(), flush=True)
"""


def sec_python(a):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.abspath(a.py_src)
    for pk in a.py_pack:
        info = run([a.c, "info", pk]).stdout.decode()
        nd = int(re.search(r"days: (\d+)", info).group(1))
        days = sorted({0, nd - 1})
        r = run([a.python, "-c", PY_SNIPPET, pk] + [str(d) for d in days], env=env)
        if r.returncode != 0:
            fail(f"python {pk}: {r.stderr.decode()[-800:]}")
            continue
        for line in r.stdout.decode().splitlines():
            d, rest = line.split(" ", 1)
            h = rest.split()[-1]
            rc, hc, _, _ = stream_sha([a.c, "decode", pk, "--days", f"{d}:{int(d) + 1}", "-o", "/dev/stdout"])
            if rc == 0 and hc == h:
                count("python: Pack.read day == C")
            else:
                fail(f"python {pk} day {d}: Pack.read {h} != C {hc}")


# ---------------------------------------------------------------- corruption

def fix_crc(b, base):
    """Recomputes the CRC-32 of an E5C1 blob that starts at offset base."""
    body = bytes(b[base + 10:])
    b[base + 6:base + 10] = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def mutate_blob(data, rng):
    b = bytearray(data)
    base = 12 if b[:4] == b"EWD1" else 0
    kind = rng.randrange(8)
    body = base + 10
    if kind == 0:                      # random byte, CRC left wrong
        i = rng.randrange(len(b))
        b[i] ^= 1 << rng.randrange(8)
        return bytes(b), "flip"
    if kind == 1:                      # truncate
        return bytes(b[:rng.randrange(len(b))]), "truncate"
    if kind == 2 and len(b) > body:    # method byte
        b[body] = rng.randrange(0, 9)
    elif kind == 3:                    # shape: small changes only (keeps run time sane)
        k = rng.randrange(3)
        v = struct.unpack_from("<H", b, body + 1 + 2 * k)[0]
        struct.pack_into("<H", b, body + 1 + 2 * k, max(0, min(65535, v + rng.choice((-3, -1, 1, 2, 7)))))
    elif kind == 4:                    # eb / lo / hi
        k = rng.randrange(3)
        struct.pack_into("<d", b, body + 7 + 8 * k,
                         rng.choice((0.0, -1.0, 1e-300, float("inf"), float("nan"), 1e300, 0.5)))
    elif kind == 5:                    # rules count
        b[body + 31] = rng.randrange(256)
    else:                              # random bytes in the sections
        for _ in range(rng.randrange(1, 6)):
            i = rng.randrange(body + 32, len(b)) if len(b) > body + 32 else rng.randrange(len(b))
            b[i] = rng.randrange(256)
    if len(b) >= base + 10:
        fix_crc(b, base)
    return bytes(b), f"crc-fixed-{kind}"


def run_checked(cmd, label, env=None):
    r = run(cmd, env=env)
    err = r.stderr.decode(errors="replace")
    if r.returncode not in (0, 1) or "Sanitizer" in err or "runtime error" in err:
        fail(f"corrupt {label}: {' '.join(cmd[:2])} exit {r.returncode}: {err[-600:]}")
        return None
    return r.returncode


def sec_corrupt(a, work):
    rng = random.Random(a.seed)
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "exitcode=99:abort_on_error=0"
    env["UBSAN_OPTIONS"] = "halt_on_error=1:exitcode=98:print_stacktrace=1"
    cdir = os.path.join(work, "corrupt")
    os.makedirs(cdir, exist_ok=True)
    bins = [a.c] + ([a.asan_bin] if a.asan_bin else [])
    srcs = sorted(glob.glob(os.path.join(a.fixtures, "*.blob"))) if a.fixtures else []
    n = 0
    for src in srcs:
        data = open(src, "rb").read()
        for k in range(a.corrupt):
            mut, kind = mutate_blob(data, rng)
            path = os.path.join(cdir, "m.blob")
            open(path, "wb").write(mut)
            oc, orr = os.path.join(cdir, "c.f32"), os.path.join(cdir, "r.f32")
            codes = [run_checked([b, "decode", path, "-o", oc], f"{os.path.basename(src)} #{k} {kind}", env) for b in bins]
            rr = run([a.rust, "decode", path, "-o", orr]).returncode
            n += 1
            if codes[0] == 0 and rr == 0:
                if same_file(oc, orr):
                    count("corrupt blobs: accepted by both, outputs equal")
                else:
                    fail(f"corrupt {os.path.basename(src)} #{k} {kind}: both accept, outputs differ")
            elif codes[0] == 1 and rr != 0:
                count("corrupt blobs: refused by both")
            elif codes[0] is not None:
                count(f"corrupt blobs: C {'accepts' if codes[0] == 0 else 'refuses'}, Rust {'accepts' if rr == 0 else 'refuses'}")
                if a.verbose:
                    print(f"  disagreement {os.path.basename(src)} #{k} {kind}: C {codes[0]} Rust {rr}")
                    open(os.path.join(cdir, f"disagree-{n}.blob"), "wb").write(mut)
    # packs: the smallest pack found
    packs = []
    for root in a.packs or []:
        packs += find_packs(root)
    if packs:
        pk = min(packs, key=os.path.getsize)
        corrupt_pack(a, pk, rng, cdir, bins, env)
    print(f"  corrupt: {n} blob variants", flush=True)


def corrupt_pack(a, pk, rng, cdir, bins, env):
    data = open(pk, "rb").read()
    L = struct.unpack_from("<I", data, 6)[0]
    hdr = json.loads(data[42:42 + L])
    D = hdr["n_days"]
    ib = 256 * D * 24
    istart, dstart = 42 + L, 42 + L + ib

    def reseal(b):  # header + index SHA-256
        L2 = struct.unpack_from("<I", b, 6)[0]
        b[10:42] = hashlib.sha256(bytes(b[42:42 + L2 + ib])).digest()

    for k in range(max(4, a.corrupt // 2)):
        b = bytearray(data)
        kind = rng.randrange(5)
        if kind == 0:
            b = b[:rng.randrange(len(b))]
        elif kind == 1:                  # header JSON byte, resealed
            b[42 + rng.randrange(L)] = rng.randrange(32, 127)
            reseal(b)
        elif kind == 2:                  # index entry, resealed
            e = istart + 24 * rng.randrange(256 * D) + 8 * rng.randrange(2)
            struct.pack_into("<q", b, e, rng.choice((-1, 0, 1 << 40, len(data), rng.randrange(len(data)))))
            reseal(b)
        else:                            # a blob byte, CRC and index digest recomputed
            t, d = rng.randrange(256), rng.randrange(D)
            off, ln, _ = struct.unpack_from("<qqq", b, istart + 24 * (t * D + d))
            s = dstart + off
            blob = bytearray(b[s:s + ln])
            base = 12 if blob[:4] == b"EWD1" else 0
            i = rng.randrange(base + 10, ln)
            blob[i] = rng.randrange(256)
            fix_crc(blob, base)
            key = json.dumps([hdr["var"], hdr["tier"], hdr["dates"][d], t]).encode()
            dig = hashlib.blake2b(key + bytes(blob), digest_size=8).digest()
            b[s:s + ln] = blob
            b[istart + 24 * (t * D + d) + 16:istart + 24 * (t * D + d) + 24] = dig
        path = os.path.join(cdir, "m.e5c")
        open(path, "wb").write(b)
        oc, orr = os.path.join(cdir, "c.f32"), os.path.join(cdir, "r.f32")
        codes = [run_checked([x, "decode", path, "-o", oc, "--threads", "4"], f"pack #{k} kind {kind}", env) for x in bins]
        for x in bins:
            run_checked([x, "verify", path], f"pack verify #{k} kind {kind}", env)
        rr = run([a.rust, "decode", path, "-o", orr]).returncode
        if codes[0] == 0 and rr == 0:
            if same_file(oc, orr):
                count("corrupt packs: accepted by both, outputs equal")
            else:
                fail(f"corrupt pack #{k}: both accept, outputs differ")
        elif codes[0] == 1 and rr != 0:
            count("corrupt packs: refused by both")
        elif codes[0] is not None:
            count(f"corrupt packs: C {'accepts' if codes[0] == 0 else 'refuses'}, Rust {'accepts' if rr == 0 else 'refuses'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c", required=True, help="neve-decode-c binary")
    ap.add_argument("--rust", required=True, help="Rust neve-decode binary")
    ap.add_argument("--selftest", help="nd_selftest binary")
    ap.add_argument("--fixtures", help="fixture directory (*.blob + expected.txt)")
    ap.add_argument("--cases", help="directory of *.blob (+ NAME.py.f32 Python outputs)")
    ap.add_argument("--packs", action="append", default=[], help="dataset root (repeatable)")
    ap.add_argument("--python", help="Python with the neve package's dependencies")
    ap.add_argument("--py-src", help="directory to put on PYTHONPATH for `import neve`")
    ap.add_argument("--py-pack", action="append", default=[], help="pack for the Pack.read spot check (repeatable)")
    ap.add_argument("--work", required=True, help="scratch directory")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--corrupt", type=int, default=0, help="mutations per fixture blob")
    ap.add_argument("--asan-bin", help="sanitizer build of neve-decode-c for the corruption runs")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    if a.selftest:
        print("== selftest", flush=True)
        sec_selftest(a)
    if a.fixtures:
        print("== fixtures", flush=True)
        sec_fixtures(a, a.work)
    if a.cases:
        print("== cases", flush=True)
        sec_cases(a, a.work)
    if a.packs:
        print("== packs", flush=True)
        sec_packs(a, a.work)
    if a.py_pack:
        print("== python", flush=True)
        if not (a.python and a.py_src):
            fail("--py-pack needs --python and --py-src")
        else:
            sec_python(a)
    if a.corrupt:
        print("== corrupt", flush=True)
        sec_corrupt(a, a.work)
    print(f"\n== summary ({time.time() - t0:.0f} s)")
    for k in sorted(COUNTS):
        print(f"  {k}: {COUNTS[k]}")
    print(f"  failures: {len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
