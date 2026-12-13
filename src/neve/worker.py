"""Worker: claim a month from the dispatcher, build it, upload, report; repeat.

  NEVE_TOKEN=... python -m neve.worker URL WORK_DIR [--label NAME] [--once] [--wait]
        [--workers N] [--strategy auto|normal|low-memory|micro]
        [--memory-budget 8G] [--disk-budget 50G] [--stall-minutes 120]

URL is the dispatcher (e.g. http://127.0.0.1:8765, through an SSH tunnel or TLS proxy).
WORK_DIR is scratch space for one month of output (a few GB); it is emptied after
each unit (and leftovers of an earlier run are removed at start, so give each worker
process its own WORK_DIR). A finished month is sent while the next one builds (one
send at a time). Stops when the dispatcher has nothing left (unless --wait).

Encode processes and build strategy are chosen per unit from the machine (neve.hw:
CPUs, available memory, free disk in WORK_DIR, and the unit's variables and tiers)
and logged; --workers / --strategy fix them, the budgets cap what may be used.

Leases: the worker renews its unit's lease while the build makes progress (a day
finished within --stall-minutes); a lost lease stops the build at the next day and is
never reported as a failure (the unit already belongs to another worker). A unit this
code cannot build (a newer format, or a "min_worker" above WORKER_VERSION) is given
back without counting an attempt.
"""
import argparse, hashlib, http.client, json, os, pathlib, re, secrets, shutil, signal, sys, threading, time, traceback
import urllib.request, urllib.error

# Bump when units may need this code (a new codec, config key or manifest rule); the
# dispatcher gives a unit with config "min_worker": N only to workers with N or later.
# 1: workers that do not send a version (before this field).
# 3: provisional units ("YYYY-MM.era5t": config "days", era5t/ paths and manifest).
# 4: rain coded with dry at or below build.DRY_BELOW (1e-8 m), neve_rs >= 0.3.0.
WORKER_VERSION = 4
PROVISIONAL_MIN_WORKER = 3
UNIT_DIR = re.compile(r"^\d{4}-\d{2}(\.[a-z0-9][a-z0-9_-]{0,31})?$")


class HTTPError(RuntimeError):
    """A request that did not get the answer it needed; code 0 = no answer at all."""
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class LeaseLost(RuntimeError):
    """The unit is no longer ours: stop, and do not report it as failed."""


def _sha_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class Client:
    def __init__(self, url, token):
        self.url, self.token = url.rstrip("/"), token
        # tells apart worker processes that share one token (one VM, several workers)
        self.instance = secrets.token_hex(8)

    def _req(self, method, path, body=None, headers=None, data=None):
        h = {"Authorization": f"Bearer {self.token}", "X-Neve-Instance": self.instance}
        if body is not None:
            data = json.dumps(body).encode(); h["Content-Type"] = "application/json"
        h.update(headers or {})
        r = urllib.request.Request(self.url + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(r, timeout=600) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as e:
            try:
                raw = e.read()
            except (OSError, http.client.HTTPException):
                raw = b""
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"error": raw.decode(errors="replace")}
        # dispatcher restarting, tunnel down, or the answer cut off mid-way
        # (IncompleteRead and BadStatusLine are not OSErrors)
        except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as e:
            return 0, {"error": f"{type(e).__name__}: {e}"}

    def post(self, path, body):
        return self._req("POST", path, body=body)

    def put_file(self, unit, rel, path):
        p = pathlib.Path(path)
        sha = _sha_file(p)                  # streamed: a pack can be larger than free RAM
        with open(p, "rb") as f:
            code, r = self._req("PUT", f"/files/{unit}/{rel}", data=f,
                                headers={"X-SHA256": sha, "Content-Length": str(p.stat().st_size),
                                         "Content-Type": "application/octet-stream"})
        if code != 200:
            raise HTTPError(code, f"upload {rel}: HTTP {code} {r}")


def plan_unit(cfg, work, workers=None, strategy=None, memory_budget=None, disk_budget=None, days=31):
    """Strategy and encode processes for a unit config on this machine (neve.hw)."""
    from . import hw
    m = hw.machine(work, memory_budget, disk_budget)
    return m, hw.choose(m, cfg["tiers"], cfg.get("vars"), days, workers, strategy)


def supported(cfg):
    """None if this code can build a unit with this config, else why not."""
    from . import products
    fmt = products.config_format(cfg)
    if fmt != products.FORMAT:
        return f"asks for format {fmt}, this code writes {products.FORMAT}"
    if int(cfg.get("min_worker") or 0) > WORKER_VERSION:
        return f"needs worker version {cfg['min_worker']}, this is {WORKER_VERSION}"
    return None


def build_unit(cl, job, work, workers, label, log, res=None, stall=7200):
    """Build one claimed month; heartbeats keep its lease until send_unit finishes,
    as long as the build makes progress (a day done within `stall` seconds).
    res: dict(strategy=, memory_budget=, disk_budget=) for the per-unit plan."""
    from .build import build_month
    unit, cfg = job["unit"], job["config"]
    out = pathlib.Path(work) / unit
    shutil.rmtree(out, ignore_errors=True)
    res = res or {}
    m, plan = plan_unit(cfg, work, workers, res.get("strategy"), res.get("memory_budget"), res.get("disk_budget"))
    log(f"{unit}: {m}; {plan}")
    stop, lost = threading.Event(), threading.Event()
    seen = dict(t=time.time(), building=True)

    def beat():
        while not stop.wait(min(60, job["lease_seconds"] / 4)):
            if seen["building"] and time.time() - seen["t"] > stall:
                # hung (a stuck read or pool): let another worker have the unit
                log(f"{unit}: no progress for {stall / 60:.0f} min, giving the unit back")
                lost.set(); cl.post("/release", {"unit": unit, "reason": f"no progress for {stall:.0f} s"})
                return
            code, _ = cl.post("/heartbeat", {"unit": unit})
            if code == 409:
                lost.set(); log(f"{unit}: lease lost"); return

    def progress():
        """Called by build_month after every day: stop building a unit that is not ours."""
        if lost.is_set():
            raise LeaseLost(f"{unit}: lease lost while building")
        seen["t"] = time.time()

    threading.Thread(target=beat, daemon=True).start()
    try:
        # "days": a provisional unit's part month (old workers never get one: min_worker)
        manifest, mpath = build_month(unit, out, cfg["tiers"], cfg.get("vars"), cfg.get("days"), plan.workers, label,
                                      heartbeat=progress, log=log, strategy=plan.strategy, fmt=cfg.get("format"))
    except BaseException:
        stop.set(); shutil.rmtree(out, ignore_errors=True); raise
    seen["building"] = False             # sending: bounded by request timeouts and retries
    return dict(job=job, manifest=manifest, mpath=mpath, out=out, stop=stop, lost=lost)


def _transient(e):
    """No answer (code 0: tunnel or dispatcher down, answer cut off) or a proxy's or
    busy server's 5xx: worth retrying rather than failing a built month."""
    code = getattr(e, "code", None)
    if code is None:
        m = re.search(r"HTTP (\d+) ", str(e))
        code = int(m[1]) if m else None
    return code == 0 or (code is not None and 500 <= code < 600)


def _retry(fn, what, log, tries=20, wait=15):
    """Run fn until it returns without a transient error (_transient): a tunnel or
    dispatcher restart then costs a pause instead of a whole built month."""
    for i in range(tries):
        try:
            return fn()
        except RuntimeError as e:
            if isinstance(e, LeaseLost) or not _transient(e) or i == tries - 1:
                raise
            log(f"{what}: connection lost, retry {i + 1} in {wait} s")
            time.sleep(wait)


def _lease_lost(e):
    return isinstance(e, LeaseLost) or getattr(e, "code", None) == 409 or " HTTP 409 " in str(e)


def send_unit(cl, b, log):
    """Send a built month's files (if this is the uploading copy) and report it done."""
    from . import products
    job, manifest, out = b["job"], b["manifest"], b["out"]
    unit = job["unit"]
    try:
        if b["lost"].is_set():
            raise LeaseLost(f"{unit}: lease lost while building")
        if job["upload"]:
            for f in manifest["files"]:
                _retry(lambda f=f: cl.put_file(unit, f["path"], out / f["path"]), f"{unit} {f['path']}", log)
            mrel = products.manifest_path(unit)
            _retry(lambda: cl.put_file(unit, mrel, b["mpath"]), f"{unit} manifest", log)

        def complete():
            code, r = cl.post("/complete", {"unit": unit, "manifest": manifest})
            if code != 200:
                raise HTTPError(code, f"complete: HTTP {code} {r}")
        _retry(complete, f"{unit} complete", log)
        tot = sum(f["bytes"] for f in manifest["files"])
        log(f"{unit}: done, {tot / 1e6:.0f} MB, {manifest['seconds']:.0f} s, uploaded={job['upload']}")
    finally:
        b["stop"].set()
        shutil.rmtree(out, ignore_errors=True)


def run_unit(cl, job, work, workers, label, log):
    send_unit(cl, build_unit(cl, job, work, workers, label, log), log)


class Sender:
    """Sends one built month in the background while the next one builds.
    At most one send runs at a time; a failed send reports the unit as failed
    (unless the unit is no longer ours: then the dispatcher has given it to another)."""
    def __init__(self, cl, log):
        self.cl, self.log, self.t = cl, log, None

    def _run(self, b):
        try:
            send_unit(self.cl, b, self.log)
        except Exception as e:
            unit = b["job"]["unit"]
            if _lease_lost(e):
                self.log(f"{unit}: not ours any more ({e}); not reported as failed")
                return
            self.log(f"{unit}: FAILED {e}")
            self.cl.post("/fail", {"unit": unit, "error": traceback.format_exc()[-1500:]})

    def wait(self):
        if self.t:
            self.t.join(); self.t = None

    def start(self, b):
        self.wait()
        self.t = threading.Thread(target=self._run, args=(b,), daemon=True); self.t.start()


def sweep(work):
    """Remove unit folders an earlier run left in WORK_DIR (killed, out of memory)."""
    for d in pathlib.Path(work).iterdir():
        if d.is_dir() and UNIT_DIR.match(d.name):
            shutil.rmtree(d, ignore_errors=True)


def main():
    # SIGTERM (systemd stop, pkill) becomes a normal exit, so the encoding pool shuts
    # down instead of leaving orphaned child processes; the lease then simply expires.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("work")
    ap.add_argument("--workers", type=int, help="encode processes (default: from CPUs and memory, per unit)")
    ap.add_argument("--strategy", default="auto", choices=("auto", "normal", "low-memory", "micro"))
    ap.add_argument("--memory-budget", help="RAM the worker may plan for, e.g. 8G (default: what is available)")
    ap.add_argument("--disk-budget", help="disk in WORK_DIR the worker may plan for, e.g. 50G")
    ap.add_argument("--stall-minutes", type=float, default=120,
                    help="give a unit back if no day of it finishes for this long")
    ap.add_argument("--label", default=os.environ.get("NEVE_LABEL", "worker"))
    ap.add_argument("--once", action="store_true"); ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    # production bytes must equal the published ones and the other workers' (cross-checks)
    from . import backend
    zp = backend.python_zstd_problem()
    if zp and os.environ.get("NEVE_ALLOW_ZSTD_MISMATCH") != "1":
        sys.exit(f"this worker would write other bytes than the published data: {zp} "
                 f"(NEVE_ALLOW_ZSTD_MISMATCH=1 to run anyway, e.g. against a test dispatcher)")
    tok = os.environ.get("NEVE_TOKEN") or os.environ.get("ERA5C_TOKEN") or sys.exit("set NEVE_TOKEN")
    cl = Client(a.url, tok)
    log = lambda m: print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}", flush=True)
    pathlib.Path(a.work).mkdir(parents=True, exist_ok=True)
    sweep(a.work)
    from . import hw, products
    res = dict(strategy=a.strategy, memory_budget=hw.parse_size(a.memory_budget),
               disk_budget=hw.parse_size(a.disk_budget))
    from .tiers import profile_tiers
    m, plan = plan_unit(dict(tiers=profile_tiers(["standard", "fine"])), a.work, a.workers, a.strategy,
                        res["memory_budget"], res["disk_budget"])
    log(f"machine: {m}")
    log(f"for a full standard+fine month this would be: {plan} (re-planned for each unit)")
    sender = Sender(cl, log)
    caps = dict(formats=[products.FORMAT], version=WORKER_VERSION)
    while True:
        code, job = cl.post("/claim", caps)
        if code == 204:
            sender.wait()
            if a.wait:
                time.sleep(300); continue
            log("nothing left to do"); return
        if code == 503:
            log("dispatcher: staging disk full, waiting"); time.sleep(300); continue
        if code != 200:
            log(f"claim failed: HTTP {code} {job}"); time.sleep(60); continue
        log(f"{job['unit']}: claimed (upload={job['upload']})")
        why = supported(job["config"])
        if why:                     # a dispatcher that does not filter by version: give it back
            log(f"{job['unit']}: cannot build it here ({why}); giving it back")
            cl.post("/release", {"unit": job["unit"], "reason": why})
            time.sleep(60); continue
        try:
            b = build_unit(cl, job, a.work, a.workers, a.label, log, res, a.stall_minutes * 60)
        except LeaseLost as e:
            log(f"{e}: stopped building"); continue
        except Exception as e:
            log(f"{job['unit']}: FAILED {e}")
            cl.post("/fail", {"unit": job["unit"], "error": traceback.format_exc()[-1500:]})
            time.sleep(30); continue
        sender.start(b)            # send this month while the next one builds
        if a.once:
            sender.wait(); return

if __name__ == "__main__":
    main()
