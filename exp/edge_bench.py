"""Decode benchmark for small devices (Jetson Orin etc.): what a user of the published
month files actually does, measured on the device.

    first use     python start + import + decode one tile, with an empty and with a
                  warm numba cache (our decoder is compiled on first use)
    full day      decode one whole day of one variable (256 tiles, single core, as
                  shipped): seconds, peak memory, and whether the decoded bytes hash
                  to the value the builder recorded on another machine
    region        48 hours of a UK box; one month at one point (London)
    rivals        decode time of other codecs on the same raw day (exp/rivals.py)
    power         board input power from tegrastats while decoding, and at idle

usage: python exp/edge_bench.py PACK_DIR RAW_DIR OUT.json
  PACK_DIR: tier*/<var>/<YYYY>/<YYYY-MM>.e5c and manifests/<YYYY>/<YYYY-MM>.json
  RAW_DIR:  <var>.npy, one raw day (24, 721, 1440) for the rival codecs
"""
import glob, hashlib, json, os, pathlib, platform, re, resource, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent))
from neve import pack                     # noqa: E402
from neve.tiers import TIERS              # noqa: E402

PY = sys.executable


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def device():
    return dict(machine=platform.machine(), python=platform.python_version(), numpy=np.__version__,
                numba=__import__("numba").__version__, cpus=os.cpu_count(),
                model=sh("tr -d '\\0' < /proc/device-tree/model") or sh("sysctl -n machdep.cpu.brand_string"),
                l4t=sh("head -1 /etc/nv_tegra_release"), jetpack=sh("dpkg-query -W nvidia-jetpack"),
                power_mode=sh("nvpmodel -q 2>/dev/null | head -1"),
                mem_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
                disk=sh("findmnt -no SOURCE,FSTYPE --target " + str(HERE)))


class Power:
    """Average board input power (VDD_IN, mW) from tegrastats while the block runs."""
    def __init__(self):
        self.ok = shutil.which("tegrastats") is not None

    def __enter__(self):
        if self.ok:
            self.log = tempfile.NamedTemporaryFile(suffix=".log", delete=False).name
            self.p = subprocess.Popen(["tegrastats", "--interval", "100", "--logfile", self.log])
            time.sleep(0.3)
        return self

    def __exit__(self, *a):
        self.mw = None
        if self.ok:
            self.p.terminate(); self.p.wait()
            txt = open(self.log).read()
            os.unlink(self.log)
            # Orin Nano reports total input power (VDD_IN); AGX Orin only per-rail
            # module power, so there we sum its rails (GPU+SoC, CPU+CV, 5 V system)
            vals = [int(m) for m in re.findall(r"VDD_IN (\d+)mW", txt)]
            if not vals:
                vals = [sum(int(v) for v in re.findall(r"(?:VDD_GPU_SOC|VDD_CPU_CV|VIN_SYS_5V0) (\d+)mW", ln))
                        for ln in txt.splitlines()]
                vals = [v for v in vals if v]
            self.mw = float(np.mean(vals[1:])) if len(vals) > 1 else None


def child(code):
    """Run code in a fresh interpreter; it prints one JSON line. Adds wall time."""
    t = time.perf_counter()
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    out["wall_s"] = round(time.perf_counter() - t, 3)
    return out


PRE = f"import sys, json, time, resource, hashlib; sys.path.insert(0, {str(HERE.parents[1] / 'src')!r}); "


def first_use(path):
    code = PRE + (f"t=time.perf_counter(); from neve import pack; p=pack.Pack({path!r}); a=p.tile(0, 0); "
                  "print(json.dumps(dict(in_process_s=round(time.perf_counter()-t,3))))")
    cache = tempfile.mkdtemp()
    os.environ["NUMBA_CACHE_DIR"] = cache
    cold = child(code)
    warm = child(code)
    shutil.rmtree(cache)
    os.environ.pop("NUMBA_CACHE_DIR")
    return dict(cold=cold, warm=warm)


def full_day(path, expect_sha):
    code = PRE + (f"from neve import pack; import numpy as np; p=pack.Pack({path!r}); p.tile(0,0); "
                  "rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; ts=[]\n"
                  "for i in range(3):\n"
                  "    t=time.perf_counter(); a,_,_=p.read(days=[0]); ts.append(time.perf_counter()-t)\n"
                  "h=hashlib.sha256(np.ascontiguousarray(a,'<f4').tobytes()).hexdigest()\n"
                  "print(json.dumps(dict(s=sorted(ts)[1], rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"
                  " rss_before_mb=rss0/1024, sha=h)))")
    with Power() as pw:
        r = child(code)
    r["board_mw"] = pw.mw
    r["identical_to_builder"] = (r.pop("sha") == expect_sha) if expect_sha else None
    return r


def timed(f, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2]


def main():
    pack_dir, raw_dir, out = map(pathlib.Path, sys.argv[1:4])
    parts = os.environ.get("EDGE_PARTS", "idle,first,full,region,rivals").split(",")
    res = dict(device=device())
    if "idle" in parts:
        with Power() as pw:
            time.sleep(5)
        res["idle_board_mw"] = pw.mw

    files = sorted(glob.glob(str(pack_dir / "tier*/*/*/*.e5c")))
    mans = {}
    for m in glob.glob(str(pack_dir / "manifests/*/*.json")):
        j = json.load(open(m))
        for r in j["days"]:
            mans[(r["var"], r["tier"], r["date"])] = r["decoded_sha256"]
    if "first" in parts:
        res["first_use"] = first_use(files[0])
    res["full_day"] = []
    for f in files if "full" in parts else []:
        p = pack.Pack(f)
        v, t, d0 = p.header["var"], p.header["tier"], p.dates[0]
        r = full_day(f, mans.get((v, t, d0)))
        r.update(var=v, tier=t, date=d0, mb_month=os.path.getsize(f) / 1e6,
                 mb_day=os.path.getsize(f) / 1e6 / len(p.dates))
        res["full_day"].append(r)
        print(v, t, r, flush=True)

    reg = []
    for f in files if "region" in parts else []:
        p = pack.Pack(f)
        v, t = p.header["var"], p.header["tier"]
        p.tile(0, 0)
        uk = timed(lambda: p.read(days=[0, 1], lat=(49, 61), lon=(-11, 2)))
        pt = timed(lambda: p.read(lat=(51.5, 51.5), lon=(-0.25, -0.25)))
        reg.append(dict(var=v, tier=t, uk_48h_s=uk, london_month_s=pt))
    res["region"] = reg

    import rivals
    riv = []
    for rawf in sorted(glob.glob(str(raw_dir / "*.npy"))) if "rivals" in parts else []:
        v = pathlib.Path(rawf).stem
        x = np.load(rawf)
        eb = TIERS[v][2]
        for cn in ["ours", "sz3", "zfp", "sperr", "om", "f32+zstd", "blosc-lz4", "pcodec"]:
            r = dict(var=v, tier=2, codec=cn)
            try:
                lossless = cn in rivals.LOSSLESS
                n, y, tdec = rivals.CODECS[cn](x, 0.0 if lossless else eb, v)
                ts = [tdec] + [rivals.CODECS[cn](x, 0.0 if lossless else eb, v)[2] for _ in range(2)]
                r.update(bytes=n, bpv=8 * n / x.size, decode_s=sorted(ts)[1],
                         max_over_eb=float(np.abs(np.asarray(y, np.float64).reshape(x.shape) - x).max() / eb))
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {e}"[:200]
            riv.append(r)
            print(r, flush=True)
    res["rivals"] = riv
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
