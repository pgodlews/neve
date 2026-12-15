"""ERA5-Land (`NVPK`) fleet dispatcher, worker, and sharded Hugging Face uploader.

Mirrors `neve.dispatch` / `neve.upload` / `neve.worker` (stdlib HTTP + SQLite +
SHA-256 staging on a central relay host), tailored for ERA5-Land dual-order progressive
`NVPK` packs across both sources:
  * `arco`:   unit `YYYY-MM.<var>` (one month of one of the 20 ECMWF ARCO vars)
  * `cds`:    unit `YYYY-MM.cds10` (one month of all 10 CDS GRIB vars bundled)
  * `static`: unit `static.lai`    (366-day static `lai_hv` + `lai_lv`)

Usage on dispatcher host:
  python -m neve.era5land_dispatch init   STATE_DIR --from 2022-07 --to 2022-07 --repo-id pgodlews/neve-era5-land
  python -m neve.era5land_dispatch token  STATE_DIR oci-w1
  python -m neve.era5land_dispatch serve  STATE_DIR --host 127.0.0.1 --port 8766 --min-free-gb 50
  python -m neve.era5land_dispatch upload STATE_DIR pgodlews/neve-era5-land --batch 16 --loop 120
  python -m neve.era5land_dispatch status STATE_DIR

Usage on workers (via SSH tunnel `ssh -N -L 8766:127.0.0.1:8766 <dispatcher-host>`):
  NEVE_TOKEN=... python -m neve.era5land_dispatch worker http://127.0.0.1:8766 /tmp/era5l-work --sources arco --threads 32 --wait
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
import pathlib
import re
import secrets
import shutil
import sqlite3
import threading
import time
from typing import Any
import urllib.parse

import requests

from . import era5land, era5land_ingest as ingest

MAX_FILE = 4 << 30
MAX_JSON = 16 << 20
MAX_ATTEMPTS = 3

UNIT_RE = re.compile(r"^(?:\d{4}-\d{2}\.[a-z0-9_]{1,24}|static\.lai)$")
PATH_RE = re.compile(
    r"^(?:(compact|standard|fine)/[a-z0-9_]+/[a-z0-9_]+_\d{4}-\d{2}\.nvpk"
    r"|static/(compact|standard|fine)/[a-z0-9_]+_366d\.nvpk"
    r"|manifests/(?:[a-z0-9_]+/[a-z0-9_]+_\d{4}-\d{2}|static_lai)\.json)$"
)
SHA_RE = re.compile(r"^[0-9a-f]{64}$")

ALL_HOURLY_VARS: tuple[str, ...] = era5land.TIER1_VARS + era5land.TIER2_VARS
ARCO_VARS: tuple[str, ...] = tuple(sorted(ingest.ARCO_GROUPS.keys()))
CDS_ONLY_VARS: tuple[str, ...] = tuple(
    v for v in ALL_HOURLY_VARS if v not in ingest.ARCO_GROUPS
)


def _sha_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def _iter_months(start_ym: str, end_ym: str) -> list[tuple[int, int]]:
    sy, sm = (int(x) for x in start_ym.split("-"))
    ey, em = (int(x) for x in end_ym.split("-"))
    out: list[tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def _tiers_for(var: str, requested_tiers: tuple[str, ...] | None = None) -> tuple[str, ...]:
    if requested_tiers is not None:
        return tuple(ingest.profiles_for_var(var, list(requested_tiers)))
    return tuple(ingest.profiles_for_var(var, ["auto"]))


def expected_paths_for_unit(unit: str, cfg: dict[str, Any]) -> list[str]:
    if unit == "static.lai":
        profs = list(cfg.get("profiles", ["standard"]))
        paths = [f"static/{prof}/{v}_366d.nvpk" for v in era5land.STATIC_VARS for prof in profs]
        paths.append("manifests/static_lai.json")
        return sorted(paths)
    ym = unit.split(".")[0]
    paths = []
    for var in cfg["vars"]:
        for tier in cfg["tiers"][var]:
            paths.append(f"{tier}/{var}/{var}_{ym}.nvpk")
        paths.append(f"manifests/{var}/{var}_{ym}.json")
    return sorted(paths)


# ----------------------------------------------------------------------
# SQLite State Store
# ----------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS units (
    unit        TEXT PRIMARY KEY,
    source      TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending', -- pending | leased | staged | uploaded | failed
    worker      TEXT,
    lease_until REAL,
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT,
    commit_id   TEXT,
    updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_units_status_src ON units(status, source);
"""


class StateDB:
    def __init__(self, state_dir: pathlib.Path):
        self.state_dir = pathlib.Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "staging").mkdir(exist_ok=True)
        self.db_path = self.state_dir / "state.db"
        self.tokens_path = self.state_dir / "tokens.json"
        self._lock = threading.Lock()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.executescript(SCHEMA)

    def load_tokens(self) -> dict[str, str]:
        if not self.tokens_path.exists():
            return {}
        return json.loads(self.tokens_path.read_text())

    def issue_token(self, label: str) -> str:
        tok = secrets.token_urlsafe(32)
        with self._lock:
            tokens = self.load_tokens()
            tokens[tok] = label
            tmp = self.tokens_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(tokens, indent=2, sort_keys=True) + "\n")
            os.chmod(tmp, 0o600)
            tmp.replace(self.tokens_path)
        return tok

    def staging_dir(self, unit: str) -> pathlib.Path:
        if not UNIT_RE.match(unit):       # never join a name with "/" or ".." to the staging root
            raise ValueError(f"invalid unit name {unit!r}")
        return self.state_dir / "staging" / unit

    def free_gb(self) -> float:
        return shutil.disk_usage(self.state_dir).free / (1 << 30)

    def enqueue(self, unit: str, source: str, config: dict[str, Any], *, already_uploaded: bool = False) -> bool:
        now = time.time()
        status = "uploaded" if already_uploaded else "pending"
        with self._lock, self._conn() as con:
            cur = con.execute(
                "INSERT OR IGNORE INTO units(unit, source, config_json, status, updated_at) VALUES (?, ?, ?, ?, ?)",
                (unit, source, json.dumps(config, sort_keys=True), status, now),
            )
            return cur.rowcount > 0

    def claim(self, worker: str, sources: list[str], lease_s: int, min_free_gb: float) -> tuple[str, dict[str, Any] | None]:
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute("BEGIN IMMEDIATE")
            # Reclaim expired leases first
            con.execute(
                "UPDATE units SET status='pending', worker=NULL, lease_until=NULL, updated_at=? "
                "WHERE status='leased' AND lease_until < ?",
                (now, now),
            )
            if not sources:
                con.execute("COMMIT")
                return "empty", None
            placeholders = ",".join("?" for _ in sources)
            row = con.execute(
                f"SELECT unit, source, config_json FROM units "
                f"WHERE status='pending' AND source IN ({placeholders}) "
                f"ORDER BY unit DESC LIMIT 1",
                tuple(sources),
            ).fetchone()
            if row is None:
                con.execute("COMMIT")
                return "empty", None
            if self.free_gb() < min_free_gb:
                con.execute("COMMIT")
                return "busy", None
            con.execute(
                "UPDATE units SET status='leased', worker=?, lease_until=?, updated_at=? WHERE unit=?",
                (worker, now + lease_s, now, row["unit"]),
            )
            con.execute("COMMIT")
            return "ok", {
                "unit": row["unit"],
                "source": row["source"],
                "config": json.loads(row["config_json"]),
            }

    def heartbeat(self, unit: str, worker: str, lease_s: int) -> bool:
        now = time.time()
        with self._lock, self._conn() as con:
            cur = con.execute(
                "UPDATE units SET lease_until=?, updated_at=? WHERE unit=? AND worker=? AND status='leased'",
                (now + lease_s, now, unit, worker),
            )
            return cur.rowcount > 0

    def check_lease(self, unit: str, worker: str) -> dict[str, Any] | None:
        now = time.time()
        with self._conn() as con:
            row = con.execute(
                "SELECT unit, source, config_json, worker, lease_until, status FROM units WHERE unit=?",
                (unit,),
            ).fetchone()
        if row is None or row["status"] != "leased" or row["worker"] != worker or float(row["lease_until"] or 0) < now:
            return None
        return {"unit": row["unit"], "source": row["source"], "config": json.loads(row["config_json"])}

    def complete(self, unit: str, worker: str, file_hashes: dict[str, str]) -> tuple[bool, str]:
        lease = self.check_lease(unit, worker)
        if lease is None:
            return False, "no active lease for unit"
        expected = expected_paths_for_unit(unit, lease["config"])
        sdir = self.staging_dir(unit)
        missing = [rel for rel in expected if not (sdir / rel).is_file()]
        if missing:
            return False, f"missing staged files: {missing[:5]}"
        for rel in expected:
            want = file_hashes.get(rel)
            if not want or not SHA_RE.match(want):
                return False, f"missing/invalid sha256 for {rel}"
            got = _sha_file(sdir / rel)
            if got != want:
                return False, f"sha256 mismatch on {rel}: {got} != {want}"
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute(
                "UPDATE units SET status='staged', lease_until=NULL, last_error=NULL, updated_at=? "
                "WHERE unit=? AND worker=? AND status='leased'",
                (now, unit, worker),
            )
        return True, "ok"

    def fail(self, unit: str, worker: str, error: str) -> bool:
        """Give up a unit this worker holds a lease on. A unit that is not leased to the
        worker (already staged or uploaded, e.g. a late /fail after a /complete whose reply
        was lost) is left alone, and so are its staged files."""
        now = time.time()
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT attempts FROM units WHERE unit=? AND worker=? AND status='leased'", (unit, worker)
            ).fetchone()
            if row is None:
                return False
            att = int(row["attempts"]) + 1
            new_status = "failed" if att >= MAX_ATTEMPTS else "pending"
            cur = con.execute(
                "UPDATE units SET status=?, worker=NULL, lease_until=NULL, attempts=?, last_error=?, updated_at=? "
                "WHERE unit=? AND worker=? AND status='leased'",
                (new_status, att, error[:2000], now, unit, worker),
            )
            if cur.rowcount != 1:
                return False
        shutil.rmtree(self.staging_dir(unit), ignore_errors=True)
        return True

    def release(self, unit: str, worker: str, reason: str = "") -> bool:
        """Hand back a unit this worker holds a lease on. Staged files are removed only when
        that lease existed: the unit name comes from the request."""
        now = time.time()
        with self._lock, self._conn() as con:
            cur = con.execute(
                "UPDATE units SET status='pending', worker=NULL, lease_until=NULL, last_error=?, updated_at=? "
                "WHERE unit=? AND worker=? AND status='leased'",
                (reason[:500] or None, now, unit, worker),
            )
            if cur.rowcount != 1:
                return False
        shutil.rmtree(self.staging_dir(unit), ignore_errors=True)
        return True

    def list_staged(self, *, shard: tuple[int, int] | None = None, limit: int = 8) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT unit, source, config_json FROM units WHERE status='staged' ORDER BY updated_at ASC"
            ).fetchall()
        out = []
        for r in rows:
            if shard is not None:
                s_idx, s_tot = shard
                h = int(hashlib.blake2b(r["unit"].encode(), digest_size=4).hexdigest(), 16)
                if h % s_tot != s_idx:
                    continue
            out.append({"unit": r["unit"], "source": r["source"], "config": json.loads(r["config_json"])})
            if len(out) >= limit:
                break
        return out

    def mark_uploaded(self, units: list[str], commit_id: str) -> None:
        now = time.time()
        with self._lock, self._conn() as con:
            done = []
            for u in units:
                cur = con.execute(
                    "UPDATE units SET status='uploaded', commit_id=?, updated_at=? WHERE unit=? AND status='staged'",
                    (commit_id, now, u),
                )
                if cur.rowcount == 1:
                    done.append(u)
        for u in done:
            shutil.rmtree(self.staging_dir(u), ignore_errors=True)

    def summary(self) -> dict[str, Any]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT source, status, COUNT(*) AS n FROM units GROUP BY source, status"
            ).fetchall()
            active = con.execute(
                "SELECT unit, worker, lease_until FROM units WHERE status='leased' ORDER BY unit"
            ).fetchall()
        counts: dict[str, dict[str, int]] = {}
        totals: dict[str, int] = {}
        for r in rows:
            counts.setdefault(r["source"], {})[r["status"]] = int(r["n"])
            totals[r["status"]] = totals.get(r["status"], 0) + int(r["n"])
        return {
            "free_gb": round(self.free_gb(), 2),
            "totals": totals,
            "by_source": counts,
            "active_leases": [
                {"unit": r["unit"], "worker": r["worker"], "ttl_s": round(float(r["lease_until"]) - time.time(), 1)}
                for r in active
            ],
        }


# ----------------------------------------------------------------------
# HTTP Server
# ----------------------------------------------------------------------

def make_server(db: StateDB, host: str, port: int, lease_s: int, min_free_gb: float) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            ts = time.strftime("%H:%M:%S")
            worker = getattr(self, "_worker", "-")
            print(f"{ts} {worker} {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _auth(self) -> str | None:
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                self._send_json(401, {"error": "missing bearer token"})
                return None
            tok = auth[7:].strip()
            worker = db.load_tokens().get(tok)
            if not worker:
                self._send_json(403, {"error": "invalid token"})
                return None
            self._worker = worker
            return worker

        def _read_json(self) -> dict[str, Any] | None:
            cl = int(self.headers.get("Content-Length", "0"))
            if cl < 0 or cl > MAX_JSON:
                self._send_json(413, {"error": "json too large"})
                return None
            raw = self.rfile.read(cl) if cl else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/health":
                self._send_json(200, {"ok": True})
                return
            if self.path == "/status":
                self._send_json(200, db.summary())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            worker = self._auth()
            if worker is None:
                return
            body = self._read_json()
            if body is None:
                return
            if self.path == "/claim":
                sources = list(body.get("sources") or ["arco"])
                state, item = db.claim(worker, sources, lease_s, min_free_gb)
                if state == "empty":
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif state == "busy":
                    self._send_json(503, {"error": "staging disk below min_free_gb"})
                else:
                    self._send_json(200, item)
                return
            if self.path in ("/heartbeat", "/complete", "/fail", "/release"):
                unit = str(body.get("unit", ""))
                if not UNIT_RE.match(unit):
                    self._send_json(400, {"error": "invalid unit"})
                    return
            if self.path == "/heartbeat":
                ok = db.heartbeat(unit, worker, lease_s)
                self._send_json(200 if ok else 409, {"ok": ok})
                return
            if self.path == "/complete":
                ok, msg = db.complete(unit, worker, dict(body.get("hashes", {})))
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return
            if self.path == "/fail":
                ok = db.fail(unit, worker, str(body.get("error", "")))
                self._send_json(200, {"ok": ok})
                return
            if self.path == "/release":
                ok = db.release(unit, worker, str(body.get("reason", "")))
                self._send_json(200, {"ok": ok})
                return
            self._send_json(404, {"error": "not found"})

        def do_PUT(self) -> None:
            worker = self._auth()
            if worker is None:
                return
            if not self.path.startswith("/files/"):
                self._send_json(404, {"error": "not found"})
                return
            rest = urllib.parse.unquote(self.path[len("/files/"):])
            parts = rest.split("/", 1)
            if len(parts) != 2:
                self._send_json(400, {"error": "expected /files/<unit>/<relpath>"})
                return
            unit, rel = parts
            if not UNIT_RE.match(unit) or not PATH_RE.match(rel) or ".." in rel:
                self._send_json(400, {"error": f"invalid unit/path: {unit}/{rel}"})
                return
            lease = db.check_lease(unit, worker)
            if lease is None:
                self._send_json(409, {"error": "no active lease"})
                return
            if rel not in expected_paths_for_unit(unit, lease["config"]):
                self._send_json(400, {"error": f"unexpected file {rel} for unit {unit}"})
                return
            want_sha = self.headers.get("X-SHA256", "").lower().strip()
            if not SHA_RE.match(want_sha):
                self._send_json(400, {"error": "missing/invalid X-SHA256"})
                return
            cl = int(self.headers.get("Content-Length", "-1"))
            if cl < 0 or cl > MAX_FILE:
                self._send_json(413, {"error": "invalid Content-Length"})
                return
            dest = db.staging_dir(unit) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            h = hashlib.sha256()
            rem = cl
            try:
                with open(tmp, "wb") as f:
                    while rem > 0:
                        chunk = self.rfile.read(min(rem, 4 << 20))
                        if not chunk:
                            raise EOFError("truncated PUT body")
                        f.write(chunk)
                        h.update(chunk)
                        rem -= len(chunk)
                got_sha = h.hexdigest()
                if got_sha != want_sha:
                    tmp.unlink(missing_ok=True)
                    self._send_json(422, {"error": f"sha256 mismatch: {got_sha} != {want_sha}"})
                    return
                tmp.replace(dest)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, {"ok": True, "bytes": cl, "sha256": got_sha})

    return ThreadingHTTPServer((host, port), Handler)


# ----------------------------------------------------------------------
# Commands: init, serve, upload, worker
# ----------------------------------------------------------------------

def cmd_init(args: argparse.Namespace) -> None:
    db = StateDB(args.state_dir)
    existing_hf: set[str] = set()
    if args.repo_id:
        u = ingest.HFUploader(args.repo_id, require_private=not args.allow_public)
        existing_hf = u.existing
        print(f"[init] checked HF {args.repo_id} (private={u.private}, {len(existing_hf)} existing files)")

    req_tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip()) if args.tiers else None
    req_vars = [v.strip() for v in args.vars.split(",") if v.strip()] if args.vars else list(ALL_HOURLY_VARS)
    arco_vars = [v for v in req_vars if v in ingest.ARCO_GROUPS]
    cds_vars = [v for v in req_vars if v not in ingest.ARCO_GROUPS]

    added = 0
    skipped_hf = 0
    for y, m in _iter_months(args.from_ym, args.to_ym):
        ym = f"{y:04d}-{m:02d}"
        for v in arco_vars:
            cfg = {"year": y, "month": m, "vars": [v], "tiers": {v: list(_tiers_for(v, req_tiers))}}
            unit = f"{ym}.{v}"
            exp = expected_paths_for_unit(unit, cfg)
            done = bool(existing_hf) and all(p in existing_hf for p in exp)
            if db.enqueue(unit, "arco", cfg, already_uploaded=done):
                added += 1
                if done:
                    skipped_hf += 1
        if cds_vars:
            cfg = {
                "year": y,
                "month": m,
                "vars": cds_vars,
                "tiers": {v: list(_tiers_for(v, req_tiers)) for v in cds_vars},
            }
            unit = f"{ym}.cds10"
            exp = expected_paths_for_unit(unit, cfg)
            done = bool(existing_hf) and all(p in existing_hf for p in exp)
            if db.enqueue(unit, "cds", cfg, already_uploaded=done):
                added += 1
                if done:
                    skipped_hf += 1

    if args.include_static:
        cfg = {"leap_year": 2020, "profiles": ["standard"], "vars": list(era5land.STATIC_VARS)}
        exp = expected_paths_for_unit("static.lai", cfg)
        done = bool(existing_hf) and all(p in existing_hf for p in exp)
        if db.enqueue("static.lai", "static", cfg, already_uploaded=done):
            added += 1
            if done:
                skipped_hf += 1

    print(f"[init] added={added} already_on_hf={skipped_hf} summary={json.dumps(db.summary()['totals'])}")


def cmd_upload(args: argparse.Namespace) -> None:
    db = StateDB(args.state_dir)
    uploader = ingest.HFUploader(args.repo_id, require_private=not args.allow_public)
    shard = None
    if args.shard:
        a, b = (int(x) for x in args.shard.split("/"))
        shard = (a, b)
    while True:
        staged = db.list_staged(shard=shard, limit=args.batch)
        if not staged:
            if not args.loop:
                break
            time.sleep(args.loop)
            continue
        ops: list[tuple[pathlib.Path, str]] = []
        unit_names: list[str] = []
        for item in staged:
            u = item["unit"]
            sdir = db.staging_dir(u)
            exp = expected_paths_for_unit(u, item["config"])
            if not all((sdir / rel).is_file() for rel in exp):
                continue
            for rel in exp:
                ops.append((sdir / rel, rel))
            unit_names.append(u)
        if ops:
            msg = f"Add ERA5-Land units: {', '.join(unit_names[:4])}" + (
                f" (+{len(unit_names) - 4} more)" if len(unit_names) > 4 else ""
            )
            cid = uploader.upload_files(ops, commit_message=msg, delete_local=False)
            db.mark_uploaded(unit_names, cid)
            print(f"[upload] committed {len(unit_names)} units ({len(ops)} files) -> {cid[:10]}", flush=True)
        if not args.loop:
            break


def cmd_worker(args: argparse.Namespace) -> None:
    token = args.token or os.environ.get("NEVE_TOKEN", "").strip()
    if not token and args.token_file:
        token = pathlib.Path(args.token_file).read_text().strip()
    if not token:
        raise SystemExit("NEVE_TOKEN or --token-file required")

    base_url = args.url.rstrip("/")
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    sess = requests.Session()
    sess.headers.update({"Authorization": f"Bearer {token}"})

    arco_src = ingest.ECMWFArcoSource(dl_threads=args.download_workers) if "arco" in sources else None
    cds_src = ingest.CDSGribSource(scratch_dir=work_dir / "cds_tmp") if ("cds" in sources or "static" in sources) else None
    n_threads = int(args.threads) if args.threads is not None else max(1, os.cpu_count() or 1)

    while True:
        r = sess.post(f"{base_url}/claim", json={"sources": sources}, timeout=30)
        if r.status_code == 204:
            if not args.wait:
                print("[worker] queue empty, exiting", flush=True)
                return
            time.sleep(args.poll_seconds)
            continue
        if r.status_code == 503:
            print("[worker] dispatcher staging disk full (503), sleeping 30s", flush=True)
            time.sleep(30)
            continue
        r.raise_for_status()
        job = r.json()
        unit = job["unit"]
        src = job["source"]
        cfg = job["config"]
        print(f"[worker] claimed {unit} ({src})", flush=True)

        stop_hb = threading.Event()
        def _hb() -> None:
            while not stop_hb.wait(60.0):
                try:
                    sess.post(f"{base_url}/heartbeat", json={"unit": unit}, timeout=15)
                except Exception:
                    pass
        hb_thread = threading.Thread(target=_hb, daemon=True)
        hb_thread.start()

        unit_dir = work_dir / unit
        shutil.rmtree(unit_dir, ignore_errors=True)
        unit_dir.mkdir(parents=True, exist_ok=True)
        try:
            produced: list[tuple[pathlib.Path, str]] = []
            if src == "arco":
                assert arco_src is not None
                var = cfg["vars"][0]
                y, m = int(cfg["year"]), int(cfg["month"])
                ym = f"{y:04d}-{m:02d}"
                tiers = list(cfg["tiers"][var])
                t0_utc, _, n_hours = ingest.month_hours(y, m)
                arr = arco_src.load_hours(var, t0_utc, n_hours)
                rows = ingest.pack_month_array(
                    arr, var, y, m, unit_dir,
                    profiles=tiers, source_name="ecmwf-arco", threads=n_threads, verify=True,
                )
                del arr
                for row in rows:
                    produced.append((pathlib.Path(row["path"]), row["rel_path"]))
                mpath = unit_dir / "manifests" / var / f"{var}_{ym}.json"
                mpath.parent.mkdir(parents=True, exist_ok=True)
                mpath.write_text(json.dumps({"var": var, "month": ym, "source": "ecmwf-arco", "files": ingest.manifest_rows(rows)}, indent=2) + "\n")
                produced.append((mpath, f"manifests/{var}/{var}_{ym}.json"))
            elif src == "cds":
                assert cds_src is not None
                y, m = int(cfg["year"]), int(cfg["month"])
                ym = f"{y:04d}-{m:02d}"
                vars_list = list(cfg["vars"])
                for var, arr in cds_src.iter_month_bundle(vars_list, y, m):
                    tiers = list(cfg["tiers"][var])
                    rows = ingest.pack_month_array(
                        arr, var, y, m, unit_dir,
                        profiles=tiers, source_name="cds-grib", threads=n_threads, verify=True,
                    )
                    del arr
                    for row in rows:
                        produced.append((pathlib.Path(row["path"]), row["rel_path"]))
                    mpath = unit_dir / "manifests" / var / f"{var}_{ym}.json"
                    mpath.parent.mkdir(parents=True, exist_ok=True)
                    mpath.write_text(json.dumps({"var": var, "month": ym, "source": "cds-grib", "files": ingest.manifest_rows(rows)}, indent=2) + "\n")
                    produced.append((mpath, f"manifests/{var}/{var}_{ym}.json"))
            elif src == "static":
                assert cds_src is not None
                leap_year = int(cfg.get("leap_year", 2020))
                profs = list(cfg.get("profiles", ["standard"]))
                rows = ingest.build_static_lai(
                    unit_dir, leap_year=leap_year, profiles=profs, threads=n_threads, cds_source=cds_src,
                )
                for row in rows:
                    rel = row["rel_path"]
                    produced.append((unit_dir / rel, rel))
                mpath = unit_dir / "manifests" / "static_lai.json"
                mpath.parent.mkdir(parents=True, exist_ok=True)
                mpath.write_text(json.dumps({"leap_year": leap_year, "files": ingest.manifest_rows(rows)}, indent=2) + "\n")
                produced.append((mpath, "manifests/static_lai.json"))
            else:
                raise ValueError(f"unknown source {src!r}")

            hashes: dict[str, str] = {}
            for lp, rel in produced:
                sha = _sha_file(lp)
                hashes[rel] = sha
                with open(lp, "rb") as f:
                    pr = sess.put(
                        f"{base_url}/files/{urllib.parse.quote(unit)}/{urllib.parse.quote(rel)}",
                        data=f,
                        headers={"X-SHA256": sha, "Content-Length": str(lp.stat().st_size)},
                        timeout=600,
                    )
                    pr.raise_for_status()
            cr = sess.post(f"{base_url}/complete", json={"unit": unit, "hashes": hashes}, timeout=60)
            cr.raise_for_status()
            print(f"[worker] completed {unit} ({len(produced)} files)", flush=True)
        except Exception as exc:
            print(f"[worker] FAILED {unit}: {exc}", flush=True)
            try:
                sess.post(f"{base_url}/fail", json={"unit": unit, "error": str(exc)}, timeout=30)
            except Exception:
                pass
            time.sleep(5)
        finally:
            stop_hb.set()
            hb_thread.join(timeout=2)
            shutil.rmtree(unit_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="ERA5-Land NVPK dispatcher, worker, and HF uploader.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("state_dir", type=pathlib.Path)
    p_init.add_argument("--from", dest="from_ym", required=True)
    p_init.add_argument("--to", dest="to_ym", required=True)
    p_init.add_argument("--vars", default=None)
    p_init.add_argument("--tiers", default=None)
    p_init.add_argument("--repo-id", default=None)
    p_init.add_argument("--allow-public", action="store_true")
    p_init.add_argument("--include-static", action="store_true")

    p_tok = sub.add_parser("token")
    p_tok.add_argument("state_dir", type=pathlib.Path)
    p_tok.add_argument("label")

    p_srv = sub.add_parser("serve")
    p_srv.add_argument("state_dir", type=pathlib.Path)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8766)
    p_srv.add_argument("--lease", type=int, default=1800)
    p_srv.add_argument("--min-free-gb", type=float, default=50.0)

    p_st = sub.add_parser("status")
    p_st.add_argument("state_dir", type=pathlib.Path)

    p_up = sub.add_parser("upload")
    p_up.add_argument("state_dir", type=pathlib.Path)
    p_up.add_argument("repo_id")
    p_up.add_argument("--allow-public", action="store_true")
    p_up.add_argument("--batch", type=int, default=6)
    p_up.add_argument("--shard", default=None, help="S/N shard index (e.g. 0/2)")
    p_up.add_argument("--loop", type=int, default=0, help="Poll interval seconds (0 = single pass)")

    p_wk = sub.add_parser("worker")
    p_wk.add_argument("url")
    p_wk.add_argument("work_dir", type=pathlib.Path)
    p_wk.add_argument("--sources", default="arco")
    p_wk.add_argument("--token", default=None)
    p_wk.add_argument("--token-file", default=None)
    p_wk.add_argument("--threads", type=int, default=None)
    p_wk.add_argument("--download-workers", type=int, default=16)
    p_wk.add_argument("--poll-seconds", type=int, default=15)
    p_wk.add_argument("--wait", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "token":
        tok = StateDB(args.state_dir).issue_token(args.label)
        print(tok)
    elif args.cmd == "serve":
        db = StateDB(args.state_dir)
        srv = make_server(db, args.host, args.port, args.lease, args.min_free_gb)
        print(f"era5land dispatcher on {args.host}:{args.port}, lease={args.lease}s, min_free_gb={args.min_free_gb}", flush=True)
        srv.serve_forever()
    elif args.cmd == "status":
        print(json.dumps(StateDB(args.state_dir).summary(), indent=2))
    elif args.cmd == "upload":
        cmd_upload(args)
    elif args.cmd == "worker":
        cmd_worker(args)


if __name__ == "__main__":
    main()
