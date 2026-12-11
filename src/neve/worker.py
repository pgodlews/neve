"""Worker: claim a month from the dispatcher, build it, upload, report; repeat.

  NEVE_TOKEN=... python -m neve.worker URL WORK_DIR [--workers N] [--label NAME] [--once]

URL is the dispatcher (e.g. http://127.0.0.1:8765, through an SSH tunnel or TLS proxy).
WORK_DIR is scratch space for one month of output (a few GB); it is emptied after
each unit. A finished month is sent while the next one builds (one send at a time).
Stops when the dispatcher has nothing left (unless --wait).
"""
import argparse, hashlib, json, os, pathlib, shutil, signal, sys, threading, time, traceback
import urllib.request, urllib.error


class Client:
    def __init__(self, url, token):
        self.url, self.token = url.rstrip("/"), token

    def _req(self, method, path, body=None, headers=None, data=None):
        h = {"Authorization": f"Bearer {self.token}"}
        if body is not None:
            data = json.dumps(body).encode(); h["Content-Type"] = "application/json"
        h.update(headers or {})
        r = urllib.request.Request(self.url + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(r, timeout=600) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"error": raw.decode(errors="replace")}
        except (urllib.error.URLError, OSError) as e:      # dispatcher restarting, tunnel down
            return 0, {"error": f"{type(e).__name__}: {e}"}

    def post(self, path, body):
        return self._req("POST", path, body=body)

    def put_file(self, unit, rel, path):
        p = pathlib.Path(path)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        with open(p, "rb") as f:
            code, r = self._req("PUT", f"/files/{unit}/{rel}", data=f,
                                headers={"X-SHA256": sha, "Content-Length": str(p.stat().st_size),
                                         "Content-Type": "application/octet-stream"})
        if code != 200:
            raise RuntimeError(f"upload {rel}: HTTP {code} {r}")


def build_unit(cl, job, work, workers, label, log):
    """Build one claimed month; heartbeats keep its lease until send_unit finishes."""
    from .build import build_month
    unit, cfg = job["unit"], job["config"]
    out = pathlib.Path(work) / unit
    shutil.rmtree(out, ignore_errors=True)
    stop, lost = threading.Event(), threading.Event()

    def beat():
        while not stop.wait(min(60, job["lease_seconds"] / 4)):
            code, _ = cl.post("/heartbeat", {"unit": unit})
            if code == 409:
                lost.set(); log(f"{unit}: lease lost"); return

    threading.Thread(target=beat, daemon=True).start()
    try:
        manifest, mpath = build_month(unit, out, cfg["tiers"], cfg.get("vars"), None, workers, label, log=log)
    except BaseException:
        stop.set(); shutil.rmtree(out, ignore_errors=True); raise
    return dict(job=job, manifest=manifest, mpath=mpath, out=out, stop=stop, lost=lost)


def _retry(fn, what, log, tries=20, wait=15):
    """Run fn until it returns without a connection error (code 0): a tunnel or
    dispatcher restart then costs a pause instead of a whole built month."""
    for i in range(tries):
        try:
            return fn()
        except RuntimeError as e:
            if "HTTP 0 " not in str(e) or i == tries - 1:
                raise
            log(f"{what}: connection lost, retry {i + 1} in {wait} s")
            time.sleep(wait)


def send_unit(cl, b, log):
    """Send a built month's files (if this is the uploading copy) and report it done."""
    job, manifest, out = b["job"], b["manifest"], b["out"]
    unit = job["unit"]
    try:
        if b["lost"].is_set():
            raise RuntimeError("lease lost while building")
        if job["upload"]:
            for f in manifest["files"]:
                _retry(lambda f=f: cl.put_file(unit, f["path"], out / f["path"]), f"{unit} {f['path']}", log)
            _retry(lambda: cl.put_file(unit, f"manifests/{unit[:4]}/{unit}.json", b["mpath"]), f"{unit} manifest", log)

        def complete():
            code, r = cl.post("/complete", {"unit": unit, "manifest": manifest})
            if code != 200:
                raise RuntimeError(f"complete: HTTP {code} {r}")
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
    At most one send runs at a time; a failed send reports the unit as failed."""
    def __init__(self, cl, log):
        self.cl, self.log, self.t = cl, log, None

    def _run(self, b):
        try:
            send_unit(self.cl, b, self.log)
        except Exception as e:
            unit = b["job"]["unit"]
            self.log(f"{unit}: FAILED {e}")
            self.cl.post("/fail", {"unit": unit, "error": traceback.format_exc()[-1500:]})

    def wait(self):
        if self.t:
            self.t.join(); self.t = None

    def start(self, b):
        self.wait()
        self.t = threading.Thread(target=self._run, args=(b,), daemon=True); self.t.start()


def main():
    # SIGTERM (systemd stop, pkill) becomes a normal exit, so the encoding pool shuts
    # down instead of leaving orphaned child processes; the lease then simply expires.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("work")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--label", default=os.environ.get("NEVE_LABEL", "worker"))
    ap.add_argument("--once", action="store_true"); ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    tok = os.environ.get("NEVE_TOKEN") or os.environ.get("ERA5C_TOKEN") or sys.exit("set NEVE_TOKEN")
    cl = Client(a.url, tok)
    log = lambda m: print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}", flush=True)
    pathlib.Path(a.work).mkdir(parents=True, exist_ok=True)
    sender = Sender(cl, log)
    while True:
        code, job = cl.post("/claim", {})
        if code == 204:
            sender.wait()
            if a.wait:
                time.sleep(300); continue
            log("nothing left to do"); return
        if code != 200:
            log(f"claim failed: HTTP {code} {job}"); time.sleep(60); continue
        log(f"{job['unit']}: claimed (upload={job['upload']})")
        try:
            b = build_unit(cl, job, a.work, a.workers, a.label, log)
        except Exception as e:
            log(f"{job['unit']}: FAILED {e}")
            cl.post("/fail", {"unit": job["unit"], "error": traceback.format_exc()[-1500:]})
            time.sleep(30); continue
        sender.start(b)            # send this month while the next one builds
        if a.once:
            sender.wait(); return

if __name__ == "__main__":
    main()
