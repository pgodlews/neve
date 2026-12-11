"""Bit-exact parity between the Python reference decoder (neve) and neve-decode (Rust).

    python parity.py gen   OUT [--week DIR]      # encode test cases with the Python encoder
    python parity.py check OUT --bin PATH        # decode with both, compare float32 bits
    python parity.py real  FILE.e5c ... --bin PATH [--days N]   # real month packs

Run from the repository root with src/ on PYTHONPATH (the neve package).

gen writes OUT/blobs/<name>.blob (a tile blob, E5C1 or EWD1) and <name>.py.f32 (the
Python decoder's output, little-endian float32, C order), and OUT/packs/ month packs
built the way neve.build does (encode_day + pack.write) with OUT/packs/expected.json
(sha256 of each day as the Python Pack reader decodes it). check runs the Rust CLI on
every case and compares bit patterns (NaN payloads included); it also checks that
corrupted inputs are refused. Coverage (methods, mask tags, outliers, ebmap, rules,
wet/dry) is read back from the blobs themselves, not from what gen intended.
"""
import argparse, hashlib, json, os, pathlib, struct, subprocess, sys, time, zlib

import numpy as np

from neve import build, pack, safe, wetdry
from neve.tiers import TIERS

WEEK = os.environ.get("NEVE_WEEK", "data/week-2025-01-20")   # a local copy of ARCO-ERA5 days
VARS = ["t2m", "d2m", "skt", "sst", "u10", "v10", "u100", "v100", "i10fg", "msl", "sp", "tcc",
        "tp", "sd", "tcwv", "ssrd", "cape", "swh"]
# tiles: north polar row, a 46-row tile (row 8), mid-latitude, tropics, Antarctic row
TILES_PICK = [0, 8 * 16 + 5, 4 * 16 + 1, 7 * 16 + 9, 15 * 16 + 3]


# ---------------------------------------------------------------- generation

def smooth(shape, seed, base=280.0, amp=10.0, noise=0.3):
    rng = np.random.default_rng(seed)
    T, Y, X = shape
    t, y, x = np.meshgrid(np.arange(T), np.arange(Y), np.arange(X), indexing="ij")
    f = base + amp * np.sin(x / 7.0 + t / 5.0) * np.cos(y / 9.0) + 0.3 * amp * np.cos(x / 23.0 - y / 11.0)
    return f + noise * rng.standard_normal(shape)


def rainlike(shape, seed, eb):
    rng = np.random.default_rng(seed)
    f = smooth(shape, seed, 0.0, 1.0, 0.2)
    x = np.where(f > 0.4, (f - 0.4) * 30 * eb, 0.0)
    x = np.where(rng.random(shape) < 0.02, rng.random(shape) * eb * 0.5, x)   # drizzle
    return x.astype(np.float32)


class Gen:
    def __init__(self, out):
        self.out = pathlib.Path(out)
        (self.out / "blobs").mkdir(parents=True, exist_ok=True)
        self.n = 0

    def add(self, name, blob):
        y = wetdry.decode_any(blob)                    # Python decoder, digest checked
        (self.out / "blobs" / f"{name}.blob").write_bytes(blob)
        (self.out / "blobs" / f"{name}.py.f32").write_bytes(np.ascontiguousarray(y, "<f4").tobytes())
        self.n += 1

    def safe(self, name, x, eb, *a, **kw):
        try:
            self.add(name, safe.compress(x, eb, *a, **kw))
        except ValueError as e:                        # refused by the encoder: not a case
            print(f"  skip {name}: {e}")

    def wet(self, name, x, eb, **kw):
        self.add(name, wetdry.compress(x, eb, **kw))


def gen_synthetic(g):
    shapes = {"tile": (24, 45, 90), "tile46": (24, 46, 90), "odd": (5, 7, 9), "one": (1, 1, 1),
              "long": (40, 19, 21), "globe": (3, 18, 1440)}
    for sname, shp in shapes.items():
        x = smooth(shp, 1)
        for m in ["hier2", "hier", "ctx", "ctx-2d", "ctx3", "varbound"]:
            g.safe(f"syn-{sname}-{m}", x, 0.1, m)
            g.safe(f"syn-{sname}-{m}-loose", x, 0.1, m, strict=False)
        # missing values (zstd mask), physical limits
        xm = x.copy()
        xm[..., : max(1, shp[2] // 3)] = np.nan
        for m in ["hier2", "hier", "ctx", "ctx-2d", "ctx3", "varbound"]:
            g.safe(f"syn-{sname}-{m}-nan", xm, 0.05, m)
        r = rainlike(shp, 2, 1e-4)
        for m in ["hier2", "hier", "ctx3", "varbound"]:
            g.safe(f"syn-{sname}-{m}-lo0", r, 1e-4, m, lo=0.0)
        c = np.clip(smooth(shp, 3, 0.5, 0.6, 0.05), 0, 1)
        for m in ["hier2", "hier", "ctx3", "varbound"]:
            g.safe(f"syn-{sname}-{m}-unit", c, 1e-3, m, lo=0.0, hi=1.0)
    x = smooth((24, 45, 90), 4)
    # value rules, bound map, both
    rules = [(275.0, 285.0, 0.01), (290.0, 1e9, 0.02)]
    ebmap = np.where(np.arange(90)[None, :] < 30, 0.005, 0.5) * np.ones((45, 1))
    ebmap[20:25] = 0.03
    g.safe("vb-rules", x, 0.1, rules=rules)
    g.safe("vb-ebmap", x, 0.1, ebmap=ebmap)
    g.safe("vb-both", x, 0.1, rules=rules, ebmap=ebmap)
    g.safe("vb-both-lo", x, 0.1, lo=270.0, rules=rules, ebmap=ebmap)
    xm = x.copy(); xm[:, 10:15, 40:60] = np.nan
    g.safe("vb-both-nan", xm, 0.1, rules=rules, ebmap=ebmap)
    g.safe("vb-globe-ebmap", smooth((2, 17, 1440), 5), 0.2,
           ebmap=np.where(np.arange(1440)[None, :] % 200 < 50, 0.01, 0.2) * np.ones((17, 1)))
    # const tiles: one value, all missing, value plus missing, at a limit
    g.safe("const-value", np.full((24, 45, 90), 287.25) + 0.01 * np.sin(np.arange(90)), 0.1)
    g.safe("const-allnan", np.full((24, 45, 90), np.nan), 0.1)
    cm = np.full((24, 45, 90), 271.3); cm[:, :, :50] = np.nan
    g.safe("const-partnan", cm, 0.1)
    g.safe("const-dry", np.full((24, 45, 90), 1e-6), 1e-4, lo=0.0)
    g.safe("const-overcast", np.full((24, 45, 90), 0.9995), 1e-3, lo=0.0, hi=1.0)
    g.safe("const-off", np.full((24, 45, 90), 3.0), 0.1, allow_const=False)
    # exceptions: +-inf, huge values, beyond the limits, all exceptions
    xo = smooth((24, 45, 90), 6)
    xo[0, 0, 0] = np.inf; xo[3, 7, 11] = -np.inf; xo[5, 5, 5] = 2.0 ** 100; xo[23, 44, 89] = -3 * 2.0 ** 90   # exact in float32
    g.safe("outl-inf-huge", xo, 0.1)
    ro = rainlike((24, 45, 90), 7, 1e-4).astype(np.float64)
    ro[2, 2, 2] = -0.5; ro[4, 4, 4] = -1e-3
    g.safe("outl-below-lo", ro, 1e-4, lo=0.0)
    co = np.clip(smooth((24, 45, 90), 8, 0.5, 0.6, 0.05), 0, 1); co[1, 1, 1] = 1.7
    g.safe("outl-above-hi", co, 1e-3, lo=0.0, hi=1.0)
    g.safe("outl-all", np.full((2, 3, 4), np.inf), 0.1)
    xn = xo.copy(); xn[:, :, 60:] = np.nan
    g.safe("outl-and-nan", xn, 0.1)
    # self-check patching near a power of two (255.99 K decoding past 256)
    p2 = 255.95 + 0.04 * np.sin(np.arange(24 * 45 * 90).reshape(24, 45, 90) / 50.0)
    g.safe("outl-pow2", p2, 0.01)
    # context-coded masks (mask_coder="ctx") on safe blobs, and every mask tag on rain
    r = rainlike((24, 45, 90), 9, 1e-4)
    rm = np.where(r > 0, r, np.nan)
    g.safe("mask-ctx", rm, 1e-4, lo=0.0, mask_coder="ctx")
    g.safe("mask-zstd", rm, 1e-4, lo=0.0, mask_coder="zstd")
    g.wet("wd-ctx", r, 1e-4)
    g.wet("wd-zstd", r, 1e-4, mask_coder="zstd")
    g.wet("wd-drybelow", r, 1e-4, dry_below=2e-5)
    g.wet("wd-alldry", np.zeros((24, 45, 90), np.float32), 1e-4)
    g.wet("wd-allwet", (np.abs(smooth((24, 45, 90), 10, 0.0, 1.0, 0.1)) * 1e-3 + 1e-6).astype(np.float32), 1e-4)
    g.wet("wd-drizzle", (np.random.default_rng(11).random((24, 45, 90)) * 0.9e-4).astype(np.float32), 1e-4)
    g.wet("wd-negdry", np.where(r > 0, r, np.float32(-1.9e-9)).astype(np.float32), 1e-4)
    for m in ["hier", "ctx3", "ctx", "varbound"]:
        try:
            g.wet(f"wd-method-{m}", r, 1e-4, method=m)
        except Exception as e:
            print(f"  skip wd-method-{m}: {e}")
    # a 2-D-only mask shape cannot use ctx; T=1 frames
    g.safe("mask-ctx-t1", rm[:1], 1e-4, lo=0.0, mask_coder="ctx")
    # large magnitudes (pressure), tight bounds
    g.safe("msl-tight", smooth((24, 45, 90), 12, 101325.0, 2000.0, 20.0), 1.0)
    g.safe("tiny-eb", smooth((24, 45, 90), 13, 0.0, 1e-3, 1e-5), 1e-6)


def tile_of(a, t, hours):
    (y0, y1), (x0, x1) = pack.TILES[t]
    return np.ascontiguousarray(a[hours[0]:hours[1], y0:y1, x0:x1])


def gen_real(g, week):
    """Real ERA5 tiles (one day), every variable at every tier, encoded as build.py does."""
    for v in VARS:
        a = np.load(f"{week}/{v}.npy", mmap_mode="r")
        lo, hi = build.limits(v)
        for t in TILES_PICK:
            x = tile_of(a, t, (24, 48)).astype(np.float32)
            for ti, eb in enumerate(TIERS[v]):
                name = f"real-{v}-t{ti}-tile{t}"
                if v in build.WETDRY:
                    g.wet(name, x, eb, method=build.CODEC)
                else:
                    g.safe(name, x, eb, build.CODEC, lo, hi)
        print(f"  real tiles: {v} done", flush=True)


def gen_packs(out, week, specs):
    """Month packs built the way build.build_month does, two days each."""
    root = pathlib.Path(out) / "packs"
    exp = {}
    dates = ["2025-01-20", "2025-01-21"]
    for v, ti in specs:
        a = np.load(f"{week}/{v}.npy", mmap_mode="r")
        day_blobs = []
        for d in range(len(dates)):
            x = np.ascontiguousarray(a[24 * d:24 * (d + 1)], np.float32)
            day_blobs.append(build.encode_day(v, x, [ti])[ti]["blobs"])
        lo, hi = build.limits(v)
        rel = f"tier{ti}/{v}/2025/2025-01.e5c"
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        header = dict(format=build.FORMAT, var=v, arco_name=build.ARCO[v], tier=ti, eb=TIERS[v][ti],
                      codec=build.codec_for(v), month="2025-01", dates=dates,
                      lo=None if np.isinf(lo) else lo, hi=None if np.isinf(hi) else hi, hours_per_day=24,
                      source="parity test (ERA5 week 2025-01-20)", licence="CC-BY-4.0")
        pack.write(str(p), header, day_blobs)
        pk = pack.Pack(str(p))
        exp[rel] = [hashlib.sha256(np.ascontiguousarray(pk.read(days=[d])[0], "<f4").tobytes()).hexdigest()
                    for d in range(len(dates))]
        print(f"  pack {rel}: {p.stat().st_size / 1e6:.1f} MB", flush=True)
    (root / "expected.json").write_text(json.dumps(exp, indent=1))


# ---------------------------------------------------------------- checking

MASK_TAGS = {None: "none", 1: "all", 2: "ctxmask", 0x28: "zstd"}


def describe(blob):
    """What a blob actually holds, read from its bytes."""
    wd = blob[:4] == b"EWD1"
    inner = blob[12:] if wd else blob
    h, _, (payload, mb, outl, ebm) = safe._unpack(inner)
    tag = "none" if not mb else ("all" if mb == b"\x01" else MASK_TAGS.get(mb[0], f"0x{mb[0]:02x}"))
    return dict(wetdry=wd, method=h["m"], mask=tag, outliers=bool(outl), ebmap=bool(ebm), rules=len(h["r"]),
                limits=("lo" if np.isfinite(h["lo"]) else "") + ("hi" if np.isfinite(h["hi"]) else ""),
                shape=tuple(h["s"]))


def compare(a, b):
    """(equal, n_diff, first index) on float32 bit patterns."""
    ua, ub = np.frombuffer(a, "<u4"), np.frombuffer(b, "<u4")
    if ua.shape != ub.shape:
        return False, -1, None
    d = np.flatnonzero(ua != ub)
    return d.size == 0, int(d.size), (int(d[0]) if d.size else None)


def run(binp, *args):
    return subprocess.run([binp, *map(str, args)], capture_output=True, text=True)


def check(out, binp):
    out = pathlib.Path(out)
    tmp = out / "rs"
    tmp.mkdir(exist_ok=True)
    fails, cov, n = [], {}, 0
    t_py = t_rs = 0.0
    for bp in sorted((out / "blobs").glob("*.blob")):
        name = bp.name[:-5]
        blob = bp.read_bytes()
        d = describe(blob)
        for k in ("method", "mask", "limits"):
            cov.setdefault(k, {}).setdefault(d[k], 0)
            cov[k][d[k]] += 1
        for k in ("wetdry", "outliers", "ebmap"):
            cov.setdefault(k, {}).setdefault(d[k], 0)
            cov[k][d[k]] += 1
        cov.setdefault("rules", {}).setdefault(d["rules"] > 0, 0)
        cov["rules"][d["rules"] > 0] += 1
        o = tmp / f"{name}.rs.f32"
        t0 = time.perf_counter()
        r = run(binp, "decode", bp, "-o", o, "--format", "f32", "--threads", "1")
        t_rs += time.perf_counter() - t0
        n += 1
        if r.returncode != 0:
            fails.append((name, "rust error: " + r.stderr.strip()))
            continue
        ok, nd, first = compare((out / "blobs" / f"{name}.py.f32").read_bytes(), o.read_bytes())
        if not ok:
            fails.append((name, f"{nd} values differ, first at {first} ({d})"))
        o.unlink()
    print(f"blob cases: {n}, bit-exact: {n - len(fails)}")
    for k, v in cov.items():
        print(f"  {k:9s} " + ", ".join(f"{a}: {b}" for a, b in sorted(v.items(), key=lambda z: str(z[0]))))
    # month packs
    exp_p = out / "packs" / "expected.json"
    if exp_p.exists():
        exp = json.loads(exp_p.read_text())
        for rel, shas in exp.items():
            p = out / "packs" / rel
            for d, want in enumerate(shas):
                o = tmp / "day.f32"
                r = run(binp, "decode", p, "--days", f"{d}:{d + 1}", "-o", o, "--format", "f32")
                if r.returncode != 0:
                    fails.append((f"{rel} day {d}", "rust error: " + r.stderr.strip()))
                    continue
                got = hashlib.sha256(o.read_bytes()).hexdigest()
                o.unlink()
                ok = got == want
                print(f"  pack {rel} day {d}: {'bit-exact' if ok else 'DIFFERS'}")
                if not ok:
                    fails.append((f"{rel} day {d}", "sha256 differs"))
            r = run(binp, "verify", p)
            if r.returncode != 0:
                fails.append((rel, "verify failed: " + r.stderr.strip()))
    fails += check_corrupt(out, binp, tmp)
    print(f"failures: {len(fails)}")
    for f in fails:
        print("  FAIL", *f)
    return not fails


def check_corrupt(out, binp, tmp):
    """Corrupted inputs must be refused (exit code != 0), as Python refuses them."""
    fails = []
    src = sorted((out / "blobs").glob("real-t2m-t2-*.blob"))[0].read_bytes()
    cases = {}
    b = bytearray(src); b[len(b) // 2] ^= 0x40
    cases["crc"] = bytes(b)                                     # CRC32 catches it
    # change one payload byte AND fix the CRC: the decoded-value digest must catch it
    h, dig, secs = safe._unpack(src)
    pay = bytearray(secs[0]); pay[len(pay) // 3] ^= 0x01
    body = bytearray(src[10:])
    i = body.find(bytes(secs[0]))
    body[i:i + len(pay)] = pay
    cases["digest"] = src[:4] + struct.pack("<HI", 3, zlib.crc32(bytes(body))) + bytes(body)
    cases["version"] = src[:4] + struct.pack("<H", 2) + src[6:]
    cases["magic"] = b"E5C0" + src[4:]
    for k, blob in cases.items():
        p = tmp / f"corrupt-{k}.blob"
        p.write_bytes(blob)
        try:
            wetdry.decode_any(blob)
            py = "decoded"
        except Exception as e:
            py = type(e).__name__
        r = run(binp, "decode", p, "-o", tmp / "x.f32")
        rs = "decoded" if r.returncode == 0 else "refused"
        print(f"  corrupt {k:8s}: python {py}, rust {rs} ({r.stderr.strip()[:70]})")
        if (py == "decoded") != (rs == "decoded"):
            fails.append((f"corrupt-{k}", f"python {py}, rust {rs}"))
    return fails


def real(files, binp, ndays):
    """Real month packs: Python Pack.read vs Rust, first ndays days and the last day."""
    ok = True
    for f in files:
        pk = pack.Pack(f)
        days = sorted(set(list(range(min(ndays, len(pk.dates)))) + [len(pk.dates) - 1]))
        for d in days:
            t0 = time.perf_counter()
            y = pk.read(days=[d])[0]
            tp = time.perf_counter() - t0
            o = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "neve-parity-day.f32"
            t0 = time.perf_counter()
            r = run(binp, "decode", f, "--days", f"{d}:{d + 1}", "-o", o, "--format", "f32")
            trs = time.perf_counter() - t0
            if r.returncode != 0:
                print(f"{f} day {d}: rust error {r.stderr.strip()}"); ok = False; continue
            same, nd, first = compare(np.ascontiguousarray(y, "<f4").tobytes(), o.read_bytes())
            o.unlink()
            print(f"{f} {pk.dates[d]}: {'bit-exact' if same else f'{nd} DIFFER (first {first})'}"
                  f"  python {tp:.2f} s, rust {trs:.2f} s")
            ok &= same
    return ok


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen"); g.add_argument("out"); g.add_argument("--week", default=WEEK)
    g.add_argument("--no-packs", action="store_true")
    g.add_argument("--synthetic-only", action="store_true")
    c = sp.add_parser("check"); c.add_argument("out"); c.add_argument("--bin", required=True)
    r = sp.add_parser("real"); r.add_argument("files", nargs="+"); r.add_argument("--bin", required=True)
    r.add_argument("--days", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "gen":
        gg = Gen(a.out)
        t0 = time.time()
        gen_synthetic(gg)
        print(f"synthetic: {gg.n} blobs, {time.time() - t0:.0f} s", flush=True)
        if a.synthetic_only:
            return
        gen_real(gg, a.week)
        print(f"total: {gg.n} blobs, {time.time() - t0:.0f} s", flush=True)
        if not a.no_packs:
            gen_packs(a.out, a.week, [("t2m", 2), ("tp", 2), ("tp", 4), ("sst", 4), ("tcc", 0), ("swh", 3),
                                      ("ssrd", 1)])
    elif a.cmd == "check":
        sys.exit(0 if check(a.out, a.bin) else 1)
    else:
        sys.exit(0 if real(a.files, a.bin, a.days) else 1)


if __name__ == "__main__":
    main()
