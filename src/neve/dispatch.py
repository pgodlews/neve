"""Dispatcher: hands out months to workers, takes their files, records manifests.

stdlib only (http.server + sqlite3; neve.products for paths). Every request needs a
bearer token; each token belongs to one worker label and can only claim, heartbeat,
upload, complete, fail, release.

  python -m neve.dispatch init  STATE_DIR --from 1979-01 --to 2026-08 [--tiers 2 | --profiles compact,standard,fine] [--verify 0.05]
  python -m neve.dispatch token STATE_DIR LABEL         # prints a new token for a worker
  python -m neve.dispatch serve STATE_DIR [--host 127.0.0.1] [--port 8765] [--lease 1200]
                                [--max-unit-hours 24] [--min-free-gb 50] [--unit-gb N]
  python -m neve.dispatch status STATE_DIR
  python -m neve.dispatch plan  STATE_DIR --profiles compact,standard,fine --suffix NAME
                                [--products t2m:0,tp:2:4] [--from YYYY-MM --to YYYY-MM]
                                [--published hf|hf:REPO|DIR|URL] [--dry-run] [--hold] [--min-worker N]
                                [--upstream arco|none|YYYY-MM-DD] [--provisional]
      queues, per month, only the products that are neither published nor already
      queued (neve.plan); unit "YYYY-MM.NAME", config {"tiers": {var: [..]}, "vars": [..]}.
      Months that are not final ERA5 upstream (ARCO's valid_time_stop, or the date
      given) are never queued for the final paths; --provisional also queues each
      provisional month as "YYYY-MM.era5t-dNN" (its first NN days, era5t/ paths).
  python -m neve.dispatch release STATE_DIR --suffix NAME [--min-worker N]

STATE_DIR holds state.db, tokens.json and staging/<unit>/... (files of the primary copy).

Protocol (JSON over HTTP; header X-Neve-Instance optionally tells apart several worker
processes sharing one token):
  POST /claim {formats, version}  -> 200 {unit, config, upload} | 204 nothing to do
                                     | 503 staging disk full, try later
       a worker only gets units whose format it writes and whose "min_worker" (a
       worker.WORKER_VERSION) it meets; a body without them means an older worker
       (format e5cm-4, version 1)
  POST /heartbeat {unit}       -> extends the lease (refused after --max-unit-hours)
  PUT  /files/<unit>/<path>    -> body = file, header X-SHA256; stored in staging
                                  (the primary copy only, while its lease lasts)
  POST /complete {unit, manifest}
  POST /fail {unit, error}     -> counts an attempt (needs the caller's lease)
  POST /release {unit, reason} -> gives the unit back without counting an attempt
  GET  /status
A manifest must list exactly the packs the unit's config asks for, in its format, each
with its SHA-256 and every day of the month. Only a provisional unit ("YYYY-MM.era5t",
products.is_provisional) may hold part of a month: the first N days (its config's
"days", when given), the same for every pack, all under era5t/. A unit is "done" once its required number
of copies (1, or 2 for cross-checked units) have completed with the same content hash
and the same file hashes. A mismatch parks it as "conflict".
"""
import argparse, contextlib, shutil, hashlib, json, os, pathlib, random, re, secrets, sqlite3, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_FILE = 2 << 30          # 2 GiB per file
MAX_JSON = 64 << 20
MAX_ATTEMPTS = 3
# a main-pass unit is a month; an add-on unit is "<month>.<suffix>" (dispatch add / plan)
UNIT_RE = re.compile(r"^\d{4}-\d{2}(\.[a-z0-9][a-z0-9_-]{0,31})?$")
PATH_RE = re.compile(r"^((era5t/)?(e5cm-\d+/)?tier\d+/[a-z0-9]+/\d{4}/\d{4}-\d{2}\.e5c"
                     r"|manifests/\d{4}/\d{4}-\d{2}(\.[a-z0-9][a-z0-9_-]{0,31})?\.json"
                     r"|era5t/manifests/\d{4}/\d{4}-\d{2}\.json)$")
MANIFEST_DIRS = ("manifests/", "era5t/manifests/")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
INSTANCE_RE = re.compile(r"^[A-Za-z0-9_-]{0,64}$")
OLD_WORKER = 1              # worker.WORKER_VERSION of workers that do not send one
BUSY = "busy"               # claim: work exists, but the staging disk is full


def path_in_unit(unit, rel):
    """A unit uploads its month's packs and its own manifest, nothing else: a
    provisional unit only under era5t/, any other unit never there."""
    from .products import is_provisional, PROVISIONAL
    month = unit.split(".")[0]
    if rel.startswith(MANIFEST_DIRS):
        return rel == manifest_path(unit)
    if rel.startswith(f"{PROVISIONAL}/") != is_provisional(unit):
        return False
    return rel.endswith(f"/{month[:4]}/{month}.e5c")


def manifest_path(unit):
    from .products import manifest_path as mp
    return mp(unit)


def canonical(obj):
    """One JSON text per value (key order and spacing do not matter; NaN stays NaN)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha_file(p, chunk=1 << 22):
    """SHA-256 of a file, read in chunks (packs are up to 2 GiB)."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def expected_files(unit, cfg):
    """{relative pack path: Product} a unit with this config must deliver."""
    from . import products
    return {products.path(p, unit): p for p in products.from_config(cfg)}


def check_manifest(unit, cfg, manifest):
    """Raise ValueError unless `manifest` is a complete build of exactly what the unit's
    config asks for: its format, every pack (no more, no fewer) with a SHA-256, and
    every day of the month for each. Returns the sorted [(path, sha256)]."""
    from . import products
    if not isinstance(manifest, dict):
        raise ValueError("manifest is not a JSON object")
    if manifest.get("unit") != unit:
        raise ValueError("manifest unit mismatch")
    want_fmt = products.config_format(cfg)
    if manifest.get("format") != want_fmt:
        raise ValueError(f"unit wants format {want_fmt}, manifest has {manifest.get('format')}")
    if not isinstance(manifest.get("content_sha256"), str) or not manifest["content_sha256"]:
        raise ValueError("manifest has no content_sha256")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("manifest has no file list")
    got = {}
    for f in files:
        rel = f.get("path") if isinstance(f, dict) else None
        if not isinstance(rel, str) or not PATH_RE.match(rel) or rel.startswith(MANIFEST_DIRS) \
                or not path_in_unit(unit, rel):
            raise ValueError(f"bad file path {rel!r}")
        if not isinstance(f.get("sha256"), str) or not SHA_RE.match(f["sha256"]):
            raise ValueError(f"{rel}: no valid sha256")
        if rel in got:
            raise ValueError(f"{rel} listed twice")
        got[rel] = f["sha256"]
    want = expected_files(unit, cfg)
    if set(got) != set(want):
        miss, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        raise ValueError(f"files do not match the unit's config: missing {miss[:4]}{'...' if len(miss) > 4 else ''}"
                         f", not asked for {extra[:4]}{'...' if len(extra) > 4 else ''}")
    days = manifest.get("days")
    if not isinstance(days, list):
        raise ValueError("manifest has no days")
    dates = set(products.month_dates(unit))
    have = {}
    for r in days:
        if not isinstance(r, dict):
            raise ValueError("bad days row")
        have.setdefault((r.get("var"), r.get("tier")), set()).add(r.get("date"))
    if products.is_provisional(unit):
        # part of a month, from the 1st: the config's "days" or, without it, as built
        n = cfg.get("days") or max((len(x & dates) for x in have.values()), default=0)
        try:
            dates = set(products.first_days(unit[:7], int(n)))
        except ValueError as e:
            raise ValueError(f"provisional unit: {e}") from None
    keys = {(p.var, p.tier) for p in want.values()}
    if set(have) - keys:
        raise ValueError(f"days rows for products not asked for: {sorted(map(str, set(have) - keys))[:4]}")
    for rel, p in sorted(want.items()):
        n = len(have.get((p.var, p.tier), set()) & dates)
        if have.get((p.var, p.tier), set()) != dates:
            raise ValueError(f"{rel}: {n} of {len(dates)} days of the month (a partial build)")
    return sorted(got.items())


def files_key(manifest_json):
    """Sorted (path, sha256) of a stored manifest: what two copies of a unit must share."""
    try:
        m = json.loads(manifest_json)
        return canonical(sorted((f.get("path"), f.get("sha256")) for f in m.get("files") or ()))
    except (ValueError, TypeError, AttributeError):
        return manifest_json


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
# columns added after the first release (additive only: old state DBs keep working)
ADDED = [("units", "config", "text"),        # per-unit config (add-on passes)
         ("leases", "instance", "text"),     # worker process behind a shared token
         ("leases", "claimed", "real")]      # when the lease was granted (renewal cap)


def db(state):
    c = sqlite3.connect(pathlib.Path(state) / "state.db", timeout=30, isolation_level=None,
                        check_same_thread=False)   # the server serialises access with a lock
    c.execute("pragma journal_mode=wal")
    c.executescript(SCHEMA)
    for table, col, typ in ADDED:
        if col not in [r[1] for r in c.execute(f"pragma table_info({table})")]:
            c.execute(f"alter table {table} add column {col} {typ}")
    return c


@contextlib.contextmanager
def transaction(c):
    """BEGIN IMMEDIATE ... COMMIT; any exception rolls back, so one bad request never
    leaves the shared connection inside a transaction."""
    c.execute("begin immediate")
    try:
        yield c
    except BaseException:
        if c.in_transaction:
            c.execute("rollback")
        raise
    else:
        c.execute("commit")


def months(a, b):
    y, m = map(int, a.split("-")); y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield f"{y:04d}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def cmd_init(a):
    from . import products
    from .tiers import profile_tiers
    st = pathlib.Path(a.state); st.mkdir(parents=True, exist_ok=True)
    (st / "staging").mkdir(exist_ok=True)
    c = db(st)
    tiers = profile_tiers(a.profiles.split(",")) if getattr(a, "profiles", None) else [int(t) for t in a.tiers.split(",")]
    if a.vars:
        vars_ = a.vars.split(",")
    else:     # explicit, so a variable added to the code later is not taken as built
        from .build import ARCO
        vars_ = list(ARCO)
    cfg = dict(tiers=tiers, profiles=getattr(a, "profiles", None), vars=vars_, format=products.FORMAT)
    row = c.execute("select v from meta where k='config'").fetchone()
    if row and products.from_config(json.loads(row[0])) != products.from_config(cfg):
        # the main pass's config says what every main-pass unit builds: never rewrite it
        sys.exit(f"this state DB already has the main-pass config {row[0]}; use `add` or `plan` "
                 "for other products")
    rnd = random.Random(a.seed)
    n = 0
    with transaction(c):
        for u in months(a.start, a.end):
            copies = 2 if rnd.random() < a.verify else 1
            n += c.execute("insert or ignore into units(unit, copies_needed) values (?, ?)", (u, copies)).rowcount
        if not row:
            c.execute("insert into meta values ('config', ?)", (json.dumps(cfg),))
    tok = st / "tokens.json"
    if not tok.exists():
        tok.write_text("{}"); os.chmod(tok, 0o600)
    print(f"{n} units added; config {cfg}")


def _check_suffix(c, suffix, mlist):
    """Unit names "<month>.<suffix>" that already exist (a reused suffix would leave
    them as they are and silently drop what the new run asks for)."""
    names = [f"{m}.{suffix}" for m in mlist]
    have = set()
    for i in range(0, len(names), 500):
        part = names[i:i + 500]
        have |= {u for (u,) in c.execute(f"select unit from units where unit in ({','.join('?' * len(part))})", part)}
    return sorted(have)


def cmd_add(a):
    """Queue an add-on pass: units "<YYYY-MM>.<suffix>" with their own variables and
    tiers, claimed only after every unit of the main pass. --hold queues them as
    'held' until `release` (for example, until every worker runs code that knows them)."""
    from . import plan, products
    from .tiers import profile_tiers
    if not plan.UNIT_SUFFIX.match(a.suffix):
        sys.exit(f"bad --suffix {a.suffix!r}: lowercase letters, digits, - and _")
    if products.is_provisional(f"2000-01.{a.suffix}"):
        sys.exit(f"--suffix {a.suffix!r} is reserved for provisional (era5t/) units: plan --provisional queues them")
    c = db(a.state)
    tiers = profile_tiers(a.profiles.split(",")) if a.profiles else [int(t) for t in a.tiers.split(",")]
    vars_ = a.vars.split(",")
    if isinstance(tiers, dict):
        tiers = {v: tiers[v] for v in vars_}
    cfg = dict(tiers=tiers, profiles=a.profiles, vars=vars_, format=products.FORMAT)
    if getattr(a, "min_worker", None):
        cfg["min_worker"] = int(a.min_worker)
    cfg = json.dumps(cfg)
    mlist = list(months(a.start, a.end))
    if clash := _check_suffix(c, a.suffix, mlist):
        sys.exit(f"{len(clash)} units with suffix {a.suffix!r} exist already ({clash[0]} ...): pick a new suffix")
    rnd = random.Random(a.seed)
    n = 0
    with transaction(c):
        for u in mlist:
            copies = 2 if rnd.random() < a.verify else 1
            n += c.execute("insert into units(unit, state, copies_needed, config) values (?, ?, ?, ?)",
                           (f"{u}.{a.suffix}", "held" if a.hold else "pending", copies, cfg)).rowcount
    print(f"{n} units added ({'held' if a.hold else 'pending'}); config {cfg}")


def cmd_plan(a):
    """Queue (or with --dry-run, print) the products still missing per month."""
    from . import plan, products
    if not plan.UNIT_SUFFIX.match(a.suffix):
        sys.exit(f"bad --suffix {a.suffix!r}: lowercase letters, digits, - and _")
    if products.is_provisional(f"2000-01.{a.suffix}"):
        sys.exit(f"--suffix {a.suffix!r} is reserved for provisional (era5t/) units: plan --provisional queues them")
    fmt = a.format or products.FORMAT
    vars_ = a.vars.split(",") if a.vars else None
    want = set()
    if a.profiles:
        want |= products.for_profiles(a.profiles.split(","), vars_, fmt)
    if a.products:
        want |= {p for p in products.from_spec(a.products, fmt) if not vars_ or p.var in vars_}
    if not want:
        sys.exit("nothing wanted: give --profiles and/or --products")
    st = pathlib.Path(a.state)
    if not (st / "state.db").exists():
        if not a.dry_run:
            sys.exit(f"{st / 'state.db'} not found: run init first")
        c = None
    elif a.dry_run:      # read only: a dry run never writes to the state DB
        c = sqlite3.connect(f"file:{st / 'state.db'}?mode=ro", uri=True)
    else:
        c = db(st)
    if a.start and a.end:
        mlist = list(months(a.start, a.end))
    elif c is not None:
        mlist = sorted({u.split(".")[0] for (u,) in c.execute("select unit from units")})
        mlist = [m for m in mlist if (not a.start or m >= a.start) and (not a.end or m <= a.end)]
    else:
        sys.exit("give --from and --to (no state DB to take the months from)")
    if not mlist:
        sys.exit("no months selected")
    if c is not None and (clash := _check_suffix(c, a.suffix, mlist)):
        msg = (f"{len(clash)} units with suffix {a.suffix!r} exist already ({clash[0]} ...): pick a new "
               "suffix (a reused one would leave them as they are and drop what this run asks for)")
        if not a.dry_run:
            sys.exit(msg)
        print(f"WARNING {msg}")
    up = _upstream(getattr(a, "upstream", None) or "none")
    prov_units = []
    if up is not None:
        from . import era5t
        held = dict(era5t.provisional_months(up))
        if getattr(a, "provisional", False):
            prov_units = [(m, held[m]) for m in mlist if m in held]
        later = [m for m in mlist if not era5t.is_final(m, up)]
        if later:
            print(f"{len(later)} months are not final ERA5 upstream (final until {up.final_until}, "
                  f"ERA5T until {up.era5t_until}): not queued for the final paths "
                  f"({', '.join(later[:3])}{' ...' if len(later) > 3 else ''})")
            mlist = [m for m in mlist if era5t.is_final(m, up)]
    if not mlist and not prov_units:
        print("no final month to plan")
        return
    mset = set(mlist)
    have = plan.published_from(a.published, want, mset, check_days=getattr(a, "check_published", None)) \
        if a.published != "none" else {}
    busy = plan.queued(c, mset) if c is not None else {}
    todo = plan.missing(mlist, want, have, busy)
    print(f"wanted per month: {len(want)} products ({plan.describe(want)})")
    print(f"months: {len(mlist)} ({mlist[0] if mlist else '-'} .. {mlist[-1] if mlist else '-'}); "
          f"published from {a.published}: "
          f"{sum(len(have.get(m, ())) for m in mlist)} products; queued in state DB: "
          f"{sum(len(busy.get(m, ())) for m in mlist)}")
    if c is not None:
        att = plan.attention(c, mset, want)
        if att["held"]:
            print(f"NOTE {len(att['held'])} held units count as queued for wanted products "
                  f"(release them with `dispatch release`): {', '.join(att['held'][:5])}"
                  + (" ..." if len(att["held"]) > 5 else ""))
        if att["conflict"]:
            print(f"WARNING {len(att['conflict'])} units in conflict (two copies differed; never uploaded): "
                  f"{', '.join(att['conflict'][:5])}" + (" ..." if len(att["conflict"]) > 5 else "")
                  + "; their products count as missing")
    for m in mlist:
        if m in todo:
            print(f"  {m}.{a.suffix}: {plan.describe(todo[m])}")
        elif not a.quiet:
            print(f"  {m}: complete")
    print(f"{len(todo)} of {len(mlist)} months need a unit, {sum(map(len, todo.values()))} products")
    prov_new = []
    if prov_units:
        from .worker import PROVISIONAL_MIN_WORKER
        for m, days in prov_units:
            unit = f"{m}.era5t-d{days:02d}"
            exists = c is not None and c.execute("select 1 from units where unit=?", (unit,)).fetchone()
            print(f"  {unit}: provisional, days 1-{days}" + (" (queued already)" if exists else ""))
            if not exists:
                cfg = plan.unit_config(want, a.profiles)
                cfg.update(days=days, min_worker=max(PROVISIONAL_MIN_WORKER, int(getattr(a, "min_worker", None) or 0)))
                prov_new.append((unit, cfg))
    if a.dry_run or not (todo or prov_new):
        return
    rnd = random.Random(a.seed)
    n = 0
    with transaction(c):
        for unit, cfg in prov_new:          # provisional: one copy, never cross-checked twice
            n += c.execute("insert into units(unit, state, copies_needed, config) values (?, ?, 1, ?)",
                           (unit, "held" if a.hold else "pending", json.dumps(cfg))).rowcount
        for m in mlist:
            if m not in todo:
                continue
            copies = 2 if rnd.random() < a.verify else 1
            cfg = plan.unit_config(todo[m], a.profiles)
            if getattr(a, "min_worker", None):
                cfg["min_worker"] = int(a.min_worker)
            n += c.execute("insert into units(unit, state, copies_needed, config) values (?, ?, ?, ?)",
                           (f"{m}.{a.suffix}", "held" if a.hold else "pending", copies, json.dumps(cfg))).rowcount
    print(f"{n} units added ({'held' if a.hold else 'pending'})")


def _upstream(spec):
    """--upstream: "arco" (read ARCO-ERA5's attributes), "none" (no check) or the last
    final day "YYYY-MM-DD" (ERA5T taken as reaching no further)."""
    from . import era5t
    if spec == "none":
        return None
    if spec == "arco":
        return era5t.read_attrs()
    return era5t.from_attrs({"valid_time_stop": spec})


def cmd_release(a):
    """Release the held units of one suffix (exact match), optionally requiring a
    minimum worker version (worker.WORKER_VERSION) for them from now on."""
    c = db(a.state)
    n = 0
    with transaction(c):
        rows = c.execute("select unit, config from units where state='held' and instr(unit, '.') > 0 "
                         "and substr(unit, instr(unit, '.') + 1) = ?", (a.suffix,)).fetchall()
        for unit, cfg in rows:
            if getattr(a, "min_worker", None):
                d = json.loads(cfg) if cfg else dict(json.loads(
                    c.execute("select v from meta where k='config'").fetchone()[0]))
                d["min_worker"] = int(a.min_worker)
                c.execute("update units set config=? where unit=?", (json.dumps(d), unit))
            n += c.execute("update units set state='pending' where unit=? and state='held'", (unit,)).rowcount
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


def unit_estimate(cfg):
    """Staging bytes one unit with this config can need (neve.hw's output estimate)."""
    try:
        from . import hw
        return float(hw.unit_shape(cfg.get("tiers", [2]), cfg.get("vars"), 31)[2])
    except Exception:
        return 5.5e9


class State:
    def __init__(self, state, lease, min_free_gb=0.0, unit_gb=None, max_unit_hours=24.0):
        self.dir = pathlib.Path(state)
        self.lease = lease
        # disk guard: no new primary copy (the one that stages files here) unless the
        # staging disk keeps min_free_gb free after every staging unit in flight
        self.min_free = min_free_gb * 1e9
        self.unit_bytes = unit_gb * 1e9 if unit_gb else None     # None: estimate per unit
        # a lease is not renewed past this (a hung build would otherwise hold its unit forever)
        self.max_unit = max_unit_hours * 3600 if max_unit_hours else None
        self.lock = threading.Lock()
        self.c = db(state)
        self.config = json.loads(self.c.execute("select v from meta where k='config'").fetchone()[0])
        self._est = {}
        stage = self.dir / "staging"
        stage.mkdir(exist_ok=True)
        for p in stage.rglob("*.part"):          # uploads cut off by an earlier dispatcher
            try:
                if time.time() - p.stat().st_mtime > 3600:
                    p.unlink()
            except OSError:
                pass

    def tokens(self):
        return json.loads((self.dir / "tokens.json").read_text())

    def unit_config(self, unit, c=None):
        row = (c or self.c).execute("select config from units where unit=?", (unit,)).fetchone()
        if row is None:
            raise KeyError(unit)
        return json.loads(row[0]) if row[0] else self.config

    def _estimate(self, cfg_text):
        if self.unit_bytes:
            return self.unit_bytes
        if cfg_text not in self._est:
            self._est[cfg_text] = unit_estimate(json.loads(cfg_text) if cfg_text else self.config)
        return self._est[cfg_text]

    def _lease(self, c, unit, worker, instance):
        # a lease granted before instance ids (NULL) belongs to every process of its worker
        return c.execute("select primary_copy, until, claimed from leases where unit=? and worker=? "
                         "and (instance is null or instance=?)", (unit, worker, instance or "")).fetchone()

    def claim(self, worker, caps=None, instance=""):
        """A job dict, or None (nothing for this worker, or the staging disk is full)."""
        job = self.claim_job(worker, caps, instance)
        return job if isinstance(job, dict) else None

    def claim_job(self, worker, caps=None, instance=""):
        """A job dict; None if nothing is left for this worker; BUSY if there is work
        but the staging disk is full. caps: {"formats": [..], "version": n} from the
        worker (missing: an older worker, format e5cm-4 and version OLD_WORKER)."""
        from . import products
        caps = caps if isinstance(caps, dict) else {}
        formats = set(caps.get("formats") or [products.FIRST_FORMAT])
        try:
            version = int(caps.get("version") or OLD_WORKER)
        except (TypeError, ValueError):
            version = OLD_WORKER
        now = time.time()
        with self.lock, transaction(self.c) as c:
            c.execute("delete from leases where until <= ?", (now,))
            rows = c.execute("""
              select u.unit, u.config from units u
              where u.state = 'pending'
                and not exists (select 1 from results r where r.unit = u.unit and r.worker = ?)
                and not exists (select 1 from leases l where l.unit = u.unit and l.worker = ?)
                and (select count(*) from leases l where l.unit = u.unit)
                    + (select count(*) from results r where r.unit = u.unit) < u.copies_needed
              order by u.config is not null, u.attempts, u.unit""", (worker, worker)).fetchall()
            room, busy = None, False
            for unit, ucfg in rows:
                cfg = json.loads(ucfg) if ucfg else self.config
                if products.config_format(cfg) not in formats or int(cfg.get("min_worker") or 0) > version:
                    continue          # this worker's code cannot build it: leave it for one that can
                # one copy uploads files (primary); a cross-check copy only reports hashes
                primary = not c.execute("select 1 from results where unit=? and primary_copy=1", (unit,)).fetchone() \
                    and not c.execute("select 1 from leases where unit=? and primary_copy=1", (unit,)).fetchone()
                if primary and self.min_free:
                    if room is None:
                        # reserve, per staging unit in flight, only what has not arrived yet
                        need = sum(max(0.0, self._estimate(cf) - _tree_bytes(self.dir / "staging" / u))
                                   for u, cf in c.execute("select l.unit, u.config from leases l join units u "
                                                          "on u.unit = l.unit where l.primary_copy=1"))
                        room = shutil.disk_usage(self.dir / "staging").free - need - self.min_free
                    if room - self._estimate(ucfg) < 0:
                        busy = True
                        continue      # staging full: a cross-check copy (no staging) may still go
                c.execute("insert or replace into leases(unit, worker, until, primary_copy, instance, claimed) "
                          "values (?, ?, ?, ?, ?, ?)", (unit, worker, now + self.lease, int(primary), instance or "", now))
                return dict(unit=unit, config=cfg, upload=bool(primary), lease_seconds=self.lease)
        return BUSY if busy else None

    def heartbeat(self, worker, unit, instance=""):
        now = time.time()
        oldest = now - self.max_unit if self.max_unit else -1.0
        with self.lock:
            n = self.c.execute("update leases set until=? where unit=? and worker=? and (instance is null or instance=?) "
                               "and (claimed is null or claimed >= ?)",
                               (now + self.lease, unit, worker, instance or "", oldest)).rowcount
        return n == 1

    def may_upload(self, worker, unit, instance=""):
        """None if this lease may stage files now, else (HTTP code, reason)."""
        row = self._lease(self.c, unit, worker, instance)
        if not row:
            return 409, "no lease for this unit"
        if not row[0]:
            return 403, "this copy is a cross-check: it does not upload files"
        if row[1] <= time.time():
            return 409, "lease expired"
        return None

    def complete(self, worker, unit, manifest, instance=""):
        with self.lock:
            row = self._lease(self.c, unit, worker, instance)
            if not row:
                return 409, "no lease for this unit (expired?)"
            primary = bool(row[0])
            cfg = self.unit_config(unit)
        # checks and file hashing outside the lock: hashing a month takes a while
        try:
            files = check_manifest(unit, cfg, manifest)
        except ValueError as e:
            return 400, str(e)
        if primary:
            stage = self.dir / "staging" / unit
            for rel, want in files:
                p = stage / rel
                if not p.is_file():
                    return 400, f"missing uploaded file {rel}"
                if sha_file(p) != want:
                    return 400, f"hash mismatch for {rel}"
            mp = stage / manifest_path(unit)
            if not mp.is_file():
                return 400, f"missing uploaded file {manifest_path(unit)}"
            try:
                if mp.stat().st_size > MAX_JSON or canonical(json.loads(mp.read_text())) != canonical(manifest):
                    return 400, "the uploaded manifest file differs from the manifest sent"
            except (ValueError, UnicodeDecodeError):
                return 400, "the uploaded manifest file is not JSON"
        with self.lock, transaction(self.c) as c:
            row = self._lease(c, unit, worker, instance)
            if not row or bool(row[0]) != primary:
                return 409, "lease lost while checking the files"
            c.execute("insert or replace into results values (?, ?, ?, ?, ?, ?)",
                      (unit, worker, manifest["content_sha256"], json.dumps(manifest), int(primary), time.time()))
            c.execute("delete from leases where unit=? and worker=?", (unit, worker))
            res = c.execute("select content_sha256, manifest from results where unit=?", (unit,)).fetchall()
            need = c.execute("select copies_needed from units where unit=?", (unit,)).fetchone()[0]
            if len({h for h, _ in res}) > 1 or len({files_key(m) for _, m in res}) > 1:
                why = "content hashes differ" if len({h for h, _ in res}) > 1 else "file hashes differ"
                c.execute("update units set state='conflict', last_error=? where unit=? and state='pending'",
                          (f"copies disagree: {why}", unit))
            elif len(res) >= need:
                c.execute("update units set state='done' where unit=? and state='pending'", (unit,))
        return 200, "ok"

    def fail(self, worker, unit, error, instance=""):
        """Counts an attempt; only the caller's own lease of a pending unit. False if
        the caller holds no lease (it expired, or the unit went to another worker)."""
        with self.lock, transaction(self.c) as c:
            n = c.execute("delete from leases where unit=? and worker=? and (instance is null or instance=?)",
                          (unit, worker, instance or "")).rowcount
            if not n:
                return False
            c.execute("update units set attempts=attempts+1, last_error=? where unit=? and state='pending'",
                      (error[:2000], unit))
            c.execute("update units set state='failed' where unit=? and state='pending' and attempts>=?",
                      (unit, MAX_ATTEMPTS))
        return True

    def release(self, worker, unit, reason, instance=""):
        """Give a unit back without counting an attempt (e.g. this worker cannot build it)."""
        with self.lock, transaction(self.c) as c:
            n = c.execute("delete from leases where unit=? and worker=? and (instance is null or instance=?)",
                          (unit, worker, instance or "")).rowcount
            if n:
                c.execute("update units set last_error=? where unit=?", (f"released by {worker}: {reason}"[:2000], unit))
        return bool(n)


def make_handler(S):
    class H(BaseHTTPRequestHandler):
        server_version = "neve-dispatch/1"
        timeout = 300            # a silent connection (dead tunnel) frees its thread

        def log_message(self, fmt, *args):
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {getattr(self, 'worker', '-')} {fmt % args}\n")

        def _auth(self):
            h = self.headers.get("Authorization", "")
            tok = h[7:] if h.startswith("Bearer ") else ""
            self.worker = S.tokens().get(hashlib.sha256(tok.encode()).hexdigest()) if tok else None
            if not self.worker:
                self._send(401, {"error": "bad token"}); return False
            self.instance = self.headers.get("X-Neve-Instance", "")
            if not INSTANCE_RE.match(self.instance):
                self._send(400, {"error": "bad X-Neve-Instance"}); return False
            return True

        def _send(self, code, obj=None, headers=None):
            b = json.dumps(obj).encode() if obj is not None else b""
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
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
                if not isinstance(body, dict):
                    return self._send(400, {"error": "body must be a JSON object"})
                if self.path == "/claim":
                    r = S.claim_job(self.worker, body, self.instance)
                    if r == BUSY:
                        return self._send(503, {"error": "staging disk full, try later"}, {"Retry-After": "300"})
                    return self._send(200, r) if r else self._send(204)
                unit = body.get("unit", "")
                if not isinstance(unit, str) or not UNIT_RE.match(unit):
                    return self._send(400, {"error": "bad unit"})
                if self.path == "/heartbeat":
                    return self._send(200 if S.heartbeat(self.worker, unit, self.instance) else 409, {})
                if self.path == "/complete":
                    code, msg = S.complete(self.worker, unit, body.get("manifest"), self.instance)
                    return self._send(code, {"result": msg})
                if self.path == "/fail":
                    ok = S.fail(self.worker, unit, str(body.get("error", "")), self.instance)
                    return self._send(200, {}) if ok else self._send(409, {"error": "no lease for this unit"})
                if self.path == "/release":
                    ok = S.release(self.worker, unit, str(body.get("reason", "")), self.instance)
                    return self._send(200, {}) if ok else self._send(409, {"error": "no lease for this unit"})
                self._send(404, {"error": "not found"})
            except Exception as e:
                self._send(400, {"error": f"{type(e).__name__}: {e}"})

        def do_PUT(self):
            if not self._auth():
                return
            m = re.match(r"^/files/([^/]+)/(.+)$", self.path)
            if not m or not UNIT_RE.match(m.group(1)) or not PATH_RE.match(m.group(2)) or ".." in m.group(2):
                return self._send(400, {"error": "bad path"})
            unit, rel = m.groups()
            if not path_in_unit(unit, rel):
                return self._send(400, {"error": "path does not belong to unit"})
            with S.lock:
                err = S.may_upload(self.worker, unit, self.instance)
                try:
                    allowed = rel == manifest_path(unit) or rel in expected_files(unit, S.unit_config(unit))
                except KeyError:
                    allowed = False
            if err:
                return self._send(err[0], {"error": err[1]})
            if not allowed:
                return self._send(400, {"error": "path is not one of the unit's files"})
            n = int(self.headers.get("Content-Length", -1))
            if not 0 <= n <= MAX_FILE:
                return self._send(400, {"error": "bad or missing Content-Length"})
            want = self.headers.get("X-SHA256", "")
            dest = S.dir / "staging" / unit / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            # one temporary name per request: two uploads of one file never share it
            tmp = dest.with_name(f"{dest.name}.{secrets.token_hex(8)}.part")
            try:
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
                with S.lock:          # the lease may have ended while the body arrived
                    err = S.may_upload(self.worker, unit, self.instance)
                    if not err:
                        os.replace(tmp, dest)
                if err:
                    tmp.unlink(missing_ok=True)
                    return self._send(err[0], {"error": err[1]})
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            self._send(200, {"stored": rel})
    return H


def cmd_serve(a):
    S = State(a.state, a.lease, a.min_free_gb, a.unit_gb, a.max_unit_hours)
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
    p.add_argument("--min-worker", type=int, help="only workers with this worker.WORKER_VERSION or later get these units")
    p = sp.add_parser("plan"); p.add_argument("state"); p.add_argument("--suffix", required=True)
    p.add_argument("--profiles", help="e.g. compact,standard,fine"); p.add_argument("--products", help="e.g. t2m:0,tp:2:4")
    p.add_argument("--vars", help="only these variables"); p.add_argument("--format", help="pack format (default: current)")
    p.add_argument("--from", dest="start"); p.add_argument("--to", dest="end")
    p.add_argument("--published", default="hf", help="hf, hf:OWNER/REPO[@REV], a directory or fsspec URL, or none")
    p.add_argument("--check-published", action=argparse.BooleanOptionalAction, default=None,
                   help="read each published pack's header and count it only if it holds the whole month "
                        "(default: on for a directory or URL, off for hf, which only the dispatcher writes)")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--hold", action="store_true")
    p.add_argument("--quiet", action="store_true", help="do not list complete months")
    p.add_argument("--verify", type=float, default=0.05); p.add_argument("--seed", type=int, default=3)
    p.add_argument("--min-worker", type=int, help="only workers with this worker.WORKER_VERSION or later get these units")
    p.add_argument("--upstream", default="arco",
                   help="arco: never queue final products for months ARCO-ERA5 holds only as provisional "
                        "ERA5T (reads its attributes); YYYY-MM-DD: the last final day; none: no check")
    p.add_argument("--provisional", action="store_true",
                   help="also queue a provisional unit (era5t/ paths, the days released so far) per "
                        "provisional month in --from/--to (neve.refresh normally does this)")
    p = sp.add_parser("release"); p.add_argument("state"); p.add_argument("--suffix", required=True)
    p.add_argument("--min-worker", type=int, help="from now on, only workers with this worker.WORKER_VERSION or later")
    p = sp.add_parser("token"); p.add_argument("state"); p.add_argument("label")
    p = sp.add_parser("serve"); p.add_argument("state"); p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765); p.add_argument("--lease", type=int, default=1200)
    p.add_argument("--max-unit-hours", type=float, default=24.0,
                   help="stop renewing a unit's lease this long after it was claimed (a hung build)")
    p.add_argument("--min-free-gb", type=float, default=50.0, help="keep this much free on the staging disk")
    p.add_argument("--unit-gb", type=float, default=None,
                   help="staging space one unit can need (default: estimated per unit from its products)")
    p = sp.add_parser("status"); p.add_argument("state")
    a = ap.parse_args()
    {"init": cmd_init, "add": cmd_add, "plan": cmd_plan, "release": cmd_release, "token": cmd_token, "serve": cmd_serve, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
