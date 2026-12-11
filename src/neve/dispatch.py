"""Dispatcher: hands out months to workers, takes their files, records manifests.

stdlib only (http.server + sqlite3). Every request needs a bearer token; each token
belongs to one worker label and can only claim, heartbeat, upload, complete, fail.

  python -m neve.dispatch init  STATE_DIR --from 1979-01 --to 2026-08 [--tiers 2 | --profiles compact,standard,fine] [--verify 0.05]
  python -m neve.dispatch token STATE_DIR LABEL         # prints a new token for a worker
  python -m neve.dispatch serve STATE_DIR [--host 127.0.0.1] [--port 8765] [--lease 1200]
  python -m neve.dispatch status STATE_DIR

STATE_DIR holds state.db, tokens.json and staging/<unit>/... (files of the primary copy).

Protocol (JSON over HTTP):
  POST /claim                  -> 200 {unit, config, upload} | 204 nothing to do
  POST /heartbeat {unit}       -> extends the lease
  PUT  /files/<unit>/<path>    -> body = file, header X-SHA256; stored in staging
  POST /complete {unit, manifest}
  POST /fail {unit, error}
  GET  /status
A unit is "done" once its required number of copies (1, or 2 for cross-checked units)
have completed with the same content hash. A hash mismatch parks it as "conflict".
"""
import argparse, shutil, hashlib, json, os, pathlib, random, re, secrets, sqlite3, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_FILE = 2 << 30          # 2 GiB per file
MAX_JSON = 64 << 20
MAX_ATTEMPTS = 3
UNIT_RE = re.compile(r"^\d{4}-\d{2}$")
PATH_RE = re.compile(r"^(tier\d+/[a-z0-9]+/\d{4}/\d{4}-\d{2}\.e5c|manifests/\d{4}/\d{4}-\d{2}\.json)$")

SCHEMA = """
create table if not exists units (
  unit text primary key, state text not null default 'pending',
  copies_needed int not null default 1, attempts int not null default 0,
  last_error text);
create table if not exists leases (
  unit text, worker text, until real, primary_copy int, primary key (unit, worker));
create table if not exists results (
  unit text, worker text, content_sha256 text, manifest text, primary_copy int,
  finished real, primary key (unit, worker));
create table if not exists meta (k text primary key, v text);
"""


def db(state):
    c = sqlite3.connect(pathlib.Path(state) / "state.db", timeout=30, isolation_level=None,
                        check_same_thread=False)   # the server serialises access with a lock
    c.execute("pragma journal_mode=wal")
    c.executescript(SCHEMA)
    if "config" not in [r[1] for r in c.execute("pragma table_info(units)")]:
        c.execute("alter table units add column config text")   # per-unit config (add-on passes)
    return c


def months(a, b):
    y, m = map(int, a.split("-")); y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield f"{y:04d}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def cmd_init(a):
    st = pathlib.Path(a.state); st.mkdir(parents=True, exist_ok=True)
    (st / "staging").mkdir(exist_ok=True)
    c = db(st)
    rnd = random.Random(a.seed)
    n = 0
    for u in months(a.start, a.end):
        copies = 2 if rnd.random() < a.verify else 1
        n += c.execute("insert or ignore into units(unit, copies_needed) values (?, ?)", (u, copies)).rowcount
    from .tiers import profile_tiers
    tiers = profile_tiers(a.profiles.split(",")) if getattr(a, "profiles", None) else [int(t) for t in a.tiers.split(",")]
    cfg = dict(tiers=tiers, profiles=getattr(a, "profiles", None), vars=a.vars.split(",") if a.vars else None)
    c.execute("insert or replace into meta values ('config', ?)", (json.dumps(cfg),))
    tok = st / "tokens.json"
    if not tok.exists():
        tok.write_text("{}"); os.chmod(tok, 0o600)
    print(f"{n} units added; config {cfg}")


def cmd_add(a):
    """Queue an add-on pass: units "<YYYY-MM>.<suffix>" with their own variables and
    tiers, claimed only after every unit of the main pass. --hold queues them as
    'held' until `release` (for example, until every worker runs code that knows them)."""
    from .tiers import profile_tiers
    c = db(a.state)
    tiers = profile_tiers(a.profiles.split(",")) if a.profiles else [int(t) for t in a.tiers.split(",")]
    vars_ = a.vars.split(",")
    if isinstance(tiers, dict):
        tiers = {v: tiers[v] for v in vars_}
    cfg = json.dumps(dict(tiers=tiers, profiles=a.profiles, vars=vars_))
    rnd = random.Random(a.seed)
    n = 0
    for u in months(a.start, a.end):
        copies = 2 if rnd.random() < a.verify else 1
        n += c.execute("insert or ignore into units(unit, state, copies_needed, config) values (?, ?, ?, ?)",
                       (f"{u}.{a.suffix}", "held" if a.hold else "pending", copies, cfg)).rowcount
    print(f"{n} units added ({'held' if a.hold else 'pending'}); config {cfg}")


def cmd_release(a):
    c = db(a.state)
    n = c.execute("update units set state='pending' where state='held' and unit like ?",
                  (f"%.{a.suffix}",)).rowcount
    print(f"{n} units released")


def cmd_token(a):
    tok = pathlib.Path(a.state) / "tokens.json"
    t = json.loads(tok.read_text())
    new = secrets.token_urlsafe(32)
    t[hashlib.sha256(new.encode()).hexdigest()] = a.label      # only the hash is stored
    tok.write_text(json.dumps(t, indent=1)); os.chmod(tok, 0o600)
    print(new)


def status(c):
    s = dict(c.execute("select state, count(*) from units group by state").fetchall())
    now = time.time()
    s["active_leases"] = [dict(unit=u, worker=w, seconds_left=round(t - now))
                          for u, w, t in c.execute("select unit, worker, until from leases where until > ?", (now,))]
    s["conflicts"] = [u for (u,) in c.execute("select unit from units where state='conflict'")]
    s["failed"] = [dict(unit=u, error=e) for u, e in c.execute("select unit, last_error from units where state='failed'")]
    return s


def cmd_status(a):
    print(json.dumps(status(db(a.state)), indent=1))


def _tree_bytes(d):
    """Bytes already written under d (0 if missing)."""
    try:
        return float(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()))
    except OSError:
        return 0.0


class State:
    def __init__(self, state, lease, min_free_gb=0.0, unit_gb=5.5):
        self.dir = pathlib.Path(state)
        self.lease = lease
        # disk guard: no new primary copy (the one that stages files here) unless the
        # staging disk keeps min_free_gb free after every staging unit in flight
        self.min_free = min_free_gb * 1e9
        self.unit_bytes = unit_gb * 1e9
        self.lock = threading.Lock()
        self.c = db(state)
        self.config = json.loads(self.c.execute("select v from meta where k='config'").fetchone()[0])

    def tokens(self):
        return json.loads((self.dir / "tokens.json").read_text())

    def claim(self, worker):
        now = time.time()
        with self.lock:
            c = self.c
            c.execute("begin immediate")
            try:
                c.execute("delete from leases where until <= ?", (now,))
                row = c.execute("""
                  select u.unit, u.copies_needed,
                         (select count(*) from results r where r.unit = u.unit) as have, u.config
                  from units u
                  where u.state = 'pending'
                    and not exists (select 1 from results r where r.unit = u.unit and r.worker = ?)
                    and not exists (select 1 from leases l where l.unit = u.unit and l.worker = ?)
                    and (select count(*) from leases l where l.unit = u.unit)
                        + (select count(*) from results r where r.unit = u.unit) < u.copies_needed
                  order by u.config is not null, u.attempts, u.unit limit 1""", (worker, worker)).fetchone()
                if not row:
                    c.execute("commit"); return None
                unit, copies, have, ucfg = row
                # one copy uploads files (primary); a cross-check copy only reports hashes
                primary = not c.execute("select 1 from results where unit=? and primary_copy=1", (unit,)).fetchone() \
                    and not c.execute("select 1 from leases where unit=? and primary_copy=1", (unit,)).fetchone()
                if primary and self.min_free:
                    # reserve, per staging unit in flight, only what has not arrived yet
                    units = [r[0] for r in c.execute("select unit from leases where primary_copy=1")]
                    need = sum(max(0.0, self.unit_bytes - _tree_bytes(self.dir / "staging" / u)) for u in units)
                    free = shutil.disk_usage(self.dir / "staging").free
                    if free - need - self.unit_bytes < self.min_free:
                        c.execute("commit"); return None      # staging full: wait for uploads
                c.execute("insert or replace into leases values (?, ?, ?, ?)", (unit, worker, now + self.lease, int(primary)))
                c.execute("commit")
            except Exception:
                c.execute("rollback"); raise
        cfg = json.loads(ucfg) if ucfg else self.config
        return dict(unit=unit, config=cfg, upload=bool(primary), lease_seconds=self.lease)

    def heartbeat(self, worker, unit):
        with self.lock:
            n = self.c.execute("update leases set until=? where unit=? and worker=?",
                               (time.time() + self.lease, unit, worker)).rowcount
        return n == 1

    def complete(self, worker, unit, manifest):
        with self.lock:
            c = self.c
            row = c.execute("select primary_copy from leases where unit=? and worker=?", (unit, worker)).fetchone()
            if not row:
                return 409, "no lease for this unit (expired?)"
            if manifest.get("unit") != unit:
                return 400, "manifest unit mismatch"
            stage = self.dir / "staging" / unit
            primary = bool(row[0])
            if primary:
                for f in manifest["files"] + [dict(path=f"manifests/{unit[:4]}/{unit}.json")]:
                    p = stage / f["path"]
                    if not p.exists():
                        return 400, f"missing uploaded file {f['path']}"
                    if "sha256" in f and hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
                        return 400, f"hash mismatch for {f['path']}"
            c.execute("begin immediate")
            c.execute("insert or replace into results values (?, ?, ?, ?, ?, ?)",
                      (unit, worker, manifest["content_sha256"], json.dumps(manifest), int(primary), time.time()))
            c.execute("delete from leases where unit=? and worker=?", (unit, worker))
            hashes = {h for (h,) in c.execute("select content_sha256 from results where unit=?", (unit,))}
            have = c.execute("select count(*) from results where unit=?", (unit,)).fetchone()[0]
            need = c.execute("select copies_needed from units where unit=?", (unit,)).fetchone()[0]
            if len(hashes) > 1:
                c.execute("update units set state='conflict' where unit=?", (unit,))
            elif have >= need:
                c.execute("update units set state='done' where unit=?", (unit,))
            c.execute("commit")
        return 200, "ok"

    def fail(self, worker, unit, error):
        with self.lock:
            c = self.c
            c.execute("begin immediate")
            c.execute("delete from leases where unit=? and worker=?", (unit, worker))
            c.execute("update units set attempts=attempts+1, last_error=? where unit=?", (error[:2000], unit))
            c.execute("update units set state='failed' where unit=? and attempts>=?", (unit, MAX_ATTEMPTS))
            c.execute("commit")


def make_handler(S):
    class H(BaseHTTPRequestHandler):
        server_version = "neve-dispatch/1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {getattr(self, 'worker', '-')} {fmt % args}\n")

        def _auth(self):
            h = self.headers.get("Authorization", "")
            tok = h[7:] if h.startswith("Bearer ") else ""
            self.worker = S.tokens().get(hashlib.sha256(tok.encode()).hexdigest()) if tok else None
            if not self.worker:
                self._send(401, {"error": "bad token"}); return False
            return True

        def _send(self, code, obj=None):
            b = json.dumps(obj).encode() if obj is not None else b""
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _json(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_JSON:
                raise ValueError("body too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if not self._auth():
                return
            if self.path == "/status":
                with S.lock:
                    return self._send(200, status(S.c))
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._auth():
                return
            try:
                body = self._json()
                if self.path == "/claim":
                    r = S.claim(self.worker)
                    return self._send(200, r) if r else self._send(204)
                unit = body.get("unit", "")
                if not UNIT_RE.match(unit):
                    return self._send(400, {"error": "bad unit"})
                if self.path == "/heartbeat":
                    return self._send(200 if S.heartbeat(self.worker, unit) else 409, {})
                if self.path == "/complete":
                    code, msg = S.complete(self.worker, unit, body["manifest"])
                    return self._send(code, {"result": msg})
                if self.path == "/fail":
                    S.fail(self.worker, unit, str(body.get("error", "")))
                    return self._send(200, {})
                self._send(404, {"error": "not found"})
            except Exception as e:
                self._send(400, {"error": f"{type(e).__name__}: {e}"})

        def do_PUT(self):
            if not self._auth():
                return
            m = re.match(r"^/files/(\d{4}-\d{2})/(.+)$", self.path)
            if not m or not PATH_RE.match(m.group(2)) or ".." in m.group(2):
                return self._send(400, {"error": "bad path"})
            unit, rel = m.groups()
            if not rel.endswith(f"{unit}.e5c") and not rel.endswith(f"{unit}.json"):
                return self._send(400, {"error": "path does not belong to unit"})
            with S.lock:
                ok = S.c.execute("select 1 from leases where unit=? and worker=?", (unit, self.worker)).fetchone()
            if not ok:
                return self._send(409, {"error": "no lease for this unit"})
            n = int(self.headers.get("Content-Length", -1))
            if not 0 <= n <= MAX_FILE:
                return self._send(400, {"error": "bad or missing Content-Length"})
            want = self.headers.get("X-SHA256", "")
            dest = S.dir / "staging" / unit / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + f".{self.worker}.part")
            h = hashlib.sha256(); left = n
            with open(tmp, "wb") as f:
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk); h.update(chunk); left -= len(chunk)
            if left or h.hexdigest() != want:
                tmp.unlink(missing_ok=True)
                return self._send(400, {"error": "incomplete upload or SHA-256 mismatch"})
            os.replace(tmp, dest)
            self._send(200, {"stored": rel})
    return H


def cmd_serve(a):
    S = State(a.state, a.lease, a.min_free_gb, a.unit_gb)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(S))
    print(f"dispatcher on {a.host}:{a.port}, lease {a.lease}s", flush=True)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("init"); p.add_argument("state"); p.add_argument("--from", dest="start", required=True)
    p.add_argument("--to", dest="end", required=True); p.add_argument("--tiers", default="2")
    p.add_argument("--profiles", help="e.g. compact,standard,fine (overrides --tiers)")
    p.add_argument("--vars"); p.add_argument("--verify", type=float, default=0.05); p.add_argument("--seed", type=int, default=1)
    p = sp.add_parser("add"); p.add_argument("state"); p.add_argument("--from", dest="start", required=True)
    p.add_argument("--to", dest="end", required=True); p.add_argument("--vars", required=True)
    p.add_argument("--suffix", required=True); p.add_argument("--tiers", default="2"); p.add_argument("--profiles")
    p.add_argument("--verify", type=float, default=0.05); p.add_argument("--seed", type=int, default=2)
    p.add_argument("--hold", action="store_true")
    p = sp.add_parser("release"); p.add_argument("state"); p.add_argument("--suffix", required=True)
    p = sp.add_parser("token"); p.add_argument("state"); p.add_argument("label")
    p = sp.add_parser("serve"); p.add_argument("state"); p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765); p.add_argument("--lease", type=int, default=1200)
    p.add_argument("--min-free-gb", type=float, default=50.0, help="keep this much free on the staging disk")
    p.add_argument("--unit-gb", type=float, default=5.5, help="staging space one unit can need (about 4.7 GB for standard+fine)")
    p = sp.add_parser("status"); p.add_argument("state")
    a = ap.parse_args()
    {"init": cmd_init, "add": cmd_add, "release": cmd_release, "token": cmd_token, "serve": cmd_serve, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
