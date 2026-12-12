"""Dispatcher, worker and uploader under misuse: bad manifests, late or foreign workers,
lost leases, partial builds, mixed worker versions, cut connections (no ARCO, no HF)."""
import contextlib, hashlib, io, json, pathlib, socket, sqlite3, sys, threading, time, types
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import dispatch, products, upload, worker

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_pipeline import fake_manifest   # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def init(st, start="2000-01", end="2000-03", vars_="t2m", tiers="2", **kw):
    a = dict(state=str(st), start=start, end=end, tiers=tiers, vars=vars_, verify=0.0, seed=1)
    a.update(kw)
    with contextlib.redirect_stdout(io.StringIO()):
        dispatch.cmd_init(types.SimpleNamespace(**a))


def token(st, label):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dispatch.cmd_token(types.SimpleNamespace(state=str(st), label=label))
    return buf.getvalue().strip()


def stage(S, unit, tmp, content="x", days=None):
    """Build a fake t2m tier-2 unit and put its files in staging as a primary would."""
    m, f, mp = fake_manifest(unit, tmp, content, days)
    d = S.dir / "staging" / unit
    for rel, src in ((m["files"][0]["path"], f), (dispatch.manifest_path(unit), mp)):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(src.read_bytes())
    return m


@pytest.fixture
def S(tmp_path):
    st = tmp_path / "state"
    init(st)
    return dispatch.State(str(st), lease=60)


@pytest.fixture
def http(tmp_path):
    st = tmp_path / "state"
    init(st)
    dispatch.db(st).execute("update units set copies_needed=2 where unit='2000-02'")
    toks = {k: token(st, k) for k in "abc"}
    S = dispatch.State(str(st), lease=60)
    srv = dispatch.ThreadingHTTPServer(("127.0.0.1", 0), dispatch.make_handler(S))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield types.SimpleNamespace(url=url, st=st, S=S, cl={k: worker.Client(url, t) for k, t in toks.items()})
    srv.shutdown()


# --- B1: no request can leave the shared connection inside a transaction ----------

def test_bad_manifest_does_not_wedge_the_dispatcher(S, tmp_path):
    j = S.claim("w1")
    m = stage(S, j["unit"], tmp_path)
    del m["content_sha256"]                                   # was a KeyError after BEGIN
    assert S.complete("w1", j["unit"], m)[0] == 400
    assert not S.c.in_transaction
    assert S.claim("w2")["unit"] == "2000-02"                 # the next request still works


def test_exception_inside_the_transaction_rolls_back(S, tmp_path, monkeypatch):
    j = S.claim("w1")
    m = stage(S, j["unit"], tmp_path)
    monkeypatch.setattr(dispatch, "files_key", lambda m: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        S.complete("w1", j["unit"], m)
    assert not S.c.in_transaction
    assert S.c.execute("select count(*) from results").fetchone()[0] == 0     # nothing half-written
    monkeypatch.undo()
    assert S.claim("w2") is not None
    assert S.complete("w1", j["unit"], m) == (200, "ok")      # w1 still holds its lease


# --- B2: fail() needs the caller's lease and a pending unit ------------------------

def test_late_fail_cannot_flip_a_done_unit(S, tmp_path):
    j = S.claim("w1")
    assert S.complete("w1", j["unit"], stage(S, j["unit"], tmp_path)) == (200, "ok")
    for _ in range(dispatch.MAX_ATTEMPTS):
        assert S.fail("w2", j["unit"], "late worker") is False
        assert S.fail("w1", j["unit"], "late worker") is False
    assert S.c.execute("select state, attempts from units where unit=?", (j["unit"],)).fetchone() == ("done", 0)


def test_fail_counts_only_the_own_lease(S):
    j = S.claim("w1")
    assert S.fail("w2", j["unit"], "not mine") is False
    assert S.fail("w1", j["unit"], "boom") is True
    assert S.c.execute("select attempts, last_error from units where unit=?", (j["unit"],)).fetchone() == (1, "boom")


def test_fail_over_http_without_lease_is_409(http):
    A = http.cl["a"]
    assert A.post("/fail", {"unit": "2000-01", "error": "x"})[0] == 409


class FakeClient:
    def __init__(self, heartbeat=200):
        self.posts, self.heartbeat = [], heartbeat

    def post(self, path, body):
        self.posts.append(path)
        return (self.heartbeat, {}) if path == "/heartbeat" else (200, {})


def test_worker_stops_building_when_its_lease_is_lost(tmp_path, monkeypatch):
    from neve import build
    days_built = []

    def fake_build(unit, out, tiers, vars_, days, workers, label, heartbeat=None, **kw):
        for d in range(31):
            time.sleep(0.05)
            days_built.append(d)
            heartbeat()
        raise AssertionError("built the whole month")

    monkeypatch.setattr(build, "build_month", fake_build)
    monkeypatch.setattr(worker, "plan_unit", lambda *a, **k: (None, types.SimpleNamespace(workers=1, strategy="normal")))
    cl = FakeClient(heartbeat=409)
    job = dict(unit="2000-01", config=dict(tiers=[2], vars=["t2m"]), upload=True, lease_seconds=0.4)
    with pytest.raises(worker.LeaseLost):
        worker.build_unit(cl, job, tmp_path, 1, "w", lambda m: None)
    assert len(days_built) < 31 and "/fail" not in cl.posts


def test_worker_gives_back_a_stalled_unit(tmp_path, monkeypatch):
    from neve import build

    def hung_build(unit, out, tiers, vars_, days, workers, label, heartbeat=None, **kw):
        time.sleep(1.2)                                       # no day finishes
        heartbeat()

    monkeypatch.setattr(build, "build_month", hung_build)
    monkeypatch.setattr(worker, "plan_unit", lambda *a, **k: (None, types.SimpleNamespace(workers=1, strategy="normal")))
    cl = FakeClient()
    job = dict(unit="2000-01", config=dict(tiers=[2], vars=["t2m"]), upload=True, lease_seconds=0.4)
    with pytest.raises(worker.LeaseLost):
        worker.build_unit(cl, job, tmp_path, 1, "w", lambda m: None, stall=0.3)
    assert "/release" in cl.posts and "/fail" not in cl.posts


def test_sender_does_not_report_a_lost_unit_as_failed(tmp_path):
    cl = FakeClient()
    b = dict(job=dict(unit="2000-01", upload=False), manifest={}, out=tmp_path / "o",
             stop=threading.Event(), lost=threading.Event())
    b["lost"].set()
    worker.Sender(cl, lambda m: None)._run(b)
    assert "/fail" not in cl.posts

    class Gone(FakeClient):
        def post(self, path, body):
            self.posts.append(path)
            return (409, {"result": "no lease"}) if path == "/complete" else (200, {})
    cl = Gone()
    b["lost"].clear()
    worker.Sender(cl, lambda m: None)._run(dict(b, manifest=dict(files=[], seconds=0)))
    assert cl.posts == ["/complete"]


# --- B3: what a worker may stage and complete -------------------------------------

def test_complete_refuses_foreign_paths_missing_hashes_and_wrong_products(S, tmp_path):
    j = S.claim("w1"); u = j["unit"]
    good = stage(S, u, tmp_path)
    f0 = good["files"][0]
    bad = {
        "traversal": dict(good, files=[f0, dict(path="../../tokens.json", sha256=f0["sha256"])]),
        "no sha256": dict(good, files=[dict(path=f0["path"])]),
        "empty": dict(good, files=[]),
        "other var": dict(good, files=[dict(f0, path=f"tier2/u10/2000/{u}.e5c")]),
        "other tier": dict(good, files=[dict(f0, path=f"tier4/t2m/2000/{u}.e5c")]),
        "e5cm-4 prefix": dict(good, files=[dict(f0, path=f"e5cm-4/tier2/t2m/2000/{u}.e5c")]),
        "format": dict(good, format="e5cm-999"),
        "no format": {k: v for k, v in good.items() if k != "format"},
        "twice": dict(good, files=[f0, f0]),
    }
    for why, m in bad.items():
        code, msg = S.complete("w1", u, m)
        assert code == 400, (why, msg)
    assert S.c.execute("select state from units where unit=?", (u,)).fetchone()[0] == "pending"
    assert S.complete("w1", u, good) == (200, "ok")


def test_init_and_add_units_record_and_enforce_their_format(tmp_path):
    st = tmp_path / "state"
    init(st, end="2000-01")
    with contextlib.redirect_stdout(io.StringIO()):
        dispatch.cmd_add(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", vars="tcc",
                                               suffix="tcc", tiers="2", profiles=None, verify=0.0, seed=2, hold=False))
    c = dispatch.db(st)
    assert json.loads(c.execute("select v from meta where k='config'").fetchone()[0])["format"] == products.FORMAT
    assert json.loads(c.execute("select config from units where unit='2000-01.tcc'").fetchone()[0])["format"] \
        == products.FORMAT
    # a config without "format" (older dispatchers) means the first format
    with pytest.raises(ValueError, match="format"):
        dispatch.check_manifest("2000-01", dict(tiers=[2], vars=["t2m"]), dict(unit="2000-01", format="e5cm-5"))


def test_staged_manifest_must_equal_the_posted_one(S, tmp_path):
    j = S.claim("w1"); u = j["unit"]
    m = stage(S, u, tmp_path)
    forged = dict(m, content_sha256="forged")
    (S.dir / "staging" / u / dispatch.manifest_path(u)).write_text(json.dumps(forged))
    code, msg = S.complete("w1", u, m)
    assert code == 400 and "manifest" in msg
    (S.dir / "staging" / u / dispatch.manifest_path(u)).write_text(json.dumps(m, indent=1))   # same JSON, other layout
    assert S.complete("w1", u, m) == (200, "ok")


def test_put_only_own_files_from_the_primary_copy_with_a_live_lease(http, tmp_path):
    A, B = http.cl["a"], http.cl["b"]
    f = tmp_path / "f.e5c"; f.write_bytes(b"data")
    jobs = [A.post("/claim", {})[1] for _ in range(2)]
    ja = next(j for j in jobs if j["unit"] == "2000-02")
    u = ja["unit"]
    for rel in (f"tier2/u10/2000/{u}.e5c", f"tier4/t2m/2000/{u}.e5c", f"e5cm-4/tier2/t2m/2000/{u}.e5c"):
        with pytest.raises(RuntimeError, match="HTTP 400"):
            A.put_file(u, rel, f)                             # not one of this unit's files
    A.put_file(u, f"tier2/t2m/2000/{u}.e5c", f)
    code, jb = B.post("/claim", {})                           # cross-check copy of 2000-02
    assert jb["unit"] == u and not jb["upload"]
    g = tmp_path / "g.e5c"; g.write_bytes(b"SECONDARY_CLOBBER")
    with pytest.raises(RuntimeError, match="HTTP 403"):
        B.put_file(u, f"tier2/t2m/2000/{u}.e5c", g)
    assert (http.st / "staging" / u / f"tier2/t2m/2000/{u}.e5c").read_bytes() == b"data"
    # an expired lease may not stage files any more
    http.S.c.execute("update leases set until=? where unit=? and worker='a'", (time.time() - 1, u))
    with pytest.raises(RuntimeError, match="HTTP 409"):
        A.put_file(u, f"tier2/t2m/2000/{u}.e5c", f)


def test_put_rechecks_the_lease_before_storing(http, tmp_path, monkeypatch):
    A = http.cl["a"]
    j = A.post("/claim", {})[1]; u = j["unit"]
    calls = []
    real = http.S.may_upload

    def may_upload(*a):                     # the lease ends while the body is arriving
        calls.append(1)
        return real(*a) if len(calls) == 1 else (409, "lease expired")
    monkeypatch.setattr(http.S, "may_upload", may_upload)
    f = tmp_path / "f.e5c"; f.write_bytes(b"late")
    with pytest.raises(RuntimeError, match="HTTP 409"):
        A.put_file(u, f"tier2/t2m/2000/{u}.e5c", f)
    d = http.st / "staging" / u
    assert not list(d.rglob("*.e5c")) and not list(d.rglob("*.part"))


def test_upload_check_repeats_the_validation(tmp_path):
    st = tmp_path / "staging"
    u = "2000-01"
    m, f, mp = fake_manifest(u, st / u)
    assert upload.check(st, u, m)[0] == m["files"][0]["path"]
    for why, bad in {
        "traversal": dict(m, files=[dict(m["files"][0], path="../../tokens.json")]),
        "no sha256": dict(m, files=[dict(path=m["files"][0]["path"])]),
        "partial": dict(m, days=m["days"][:3]),
    }.items():
        mp.write_text(json.dumps(bad))
        with pytest.raises(RuntimeError):
            upload.check(st, u, bad)
    mp.write_text(json.dumps(dict(m, content_sha256="other")))
    with pytest.raises(RuntimeError, match="manifest"):
        upload.check(st, u, m)


# --- Codex #1 and #7: copies must agree on file hashes; partial builds never count --

def test_copies_with_equal_content_but_different_files_conflict(tmp_path):
    st = tmp_path / "state"
    init(st, end="2000-01")
    dispatch.db(st).execute("update units set copies_needed=2")
    S = dispatch.State(str(st), lease=60)
    a, b = S.claim("A"), S.claim("B")
    assert a["upload"] and not b["upload"]
    ma = stage(S, "2000-01", tmp_path / "a")
    mb = dict(ma, files=[dict(ma["files"][0], sha256=sha(b"stale spill pack"))])   # same content hash
    assert S.complete("A", "2000-01", ma) == (200, "ok")
    assert S.complete("B", "2000-01", mb) == (200, "ok")
    assert S.c.execute("select state, last_error from units").fetchone() == ("conflict", "copies disagree: file hashes differ")


def test_partial_build_is_refused(S, tmp_path):
    j = S.claim("w1"); u = j["unit"]
    m = stage(S, u, tmp_path, days=1)
    code, msg = S.complete("w1", u, m)
    assert code == 400 and "partial" in msg
    assert S.complete("w1", u, stage(S, u, tmp_path)) == (200, "ok")


# --- M1: files are hashed in chunks, never read whole ------------------------------

def test_no_whole_file_reads(http, tmp_path, monkeypatch):
    A = http.cl["a"]
    j = A.post("/claim", {})[1]; u = j["unit"]
    m, f, mp = fake_manifest(u, tmp_path)
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: pytest.fail(f"read_bytes({self})"))
    A.put_file(u, m["files"][0]["path"], f)
    A.put_file(u, dispatch.manifest_path(u), mp)
    assert A.post("/complete", {"unit": u, "manifest": m})[0] == 200
    upload.check(http.st / "staging", u, m)


# --- M3: units a worker cannot build are not given to it, and never burn attempts --

def test_claim_respects_worker_format_and_version(tmp_path):
    st = tmp_path / "state"
    init(st, end="2000-01")
    c = dispatch.db(st)
    c.execute("update units set state='done'")
    c.execute("insert into units(unit, config) values ('2000-01.f5', ?)",
              (json.dumps(dict(tiers={"t2m": [2]}, vars=["t2m"], format="e5cm-5")),))
    c.execute("insert into units(unit, config) values ('2000-01.v3', ?)",
              (json.dumps(dict(tiers={"t2m": [0]}, vars=["t2m"], format=products.FORMAT,
                               min_worker=worker.WORKER_VERSION + 1)),))     # a version newer than this code
    S = dispatch.State(str(st), lease=60)
    assert S.claim("old") is None                              # an old worker: e5cm-4, version 1
    assert S.claim("new", dict(formats=[products.FORMAT], version=worker.WORKER_VERSION)) is None
    assert S.claim("v3", dict(formats=[products.FORMAT], version=worker.WORKER_VERSION + 1))["unit"] == "2000-01.v3"
    assert S.claim("f5", dict(formats=["e5cm-5"], version=2))["unit"] == "2000-01.f5"
    assert S.release("f5", "2000-01.f5", "changed my mind") is True
    assert S.c.execute("select attempts, state from units where unit='2000-01.f5'").fetchone() == (0, "pending")
    assert worker.supported(dict(tiers=[2], format="e5cm-5")) and worker.supported(dict(tiers=[2], min_worker=99))
    assert worker.supported(dict(tiers=[2])) is None


def test_release_command_sets_min_worker(tmp_path):
    st = tmp_path / "state"
    init(st, end="2000-01")
    with contextlib.redirect_stdout(io.StringIO()):
        dispatch.cmd_add(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", vars="tcc",
                                               suffix="tcc", tiers="2", profiles=None, verify=0.0, seed=2, hold=True))
        dispatch.cmd_release(types.SimpleNamespace(state=str(st), suffix="tcc", min_worker=2))
    c = dispatch.db(st)
    state, cfg = c.execute("select state, config from units where unit='2000-01.tcc'").fetchone()
    assert state == "pending" and json.loads(cfg)["min_worker"] == 2


# --- M5: lease renewal cap, transient errors, half-close, cut uploads --------------

def test_heartbeat_is_refused_after_the_unit_time_cap(tmp_path):
    st = tmp_path / "state"
    init(st, end="2000-01")
    S = dispatch.State(str(st), lease=60, max_unit_hours=1)
    j = S.claim("w")
    assert S.heartbeat("w", j["unit"])
    S.c.execute("update leases set claimed=?", (time.time() - 3700,))
    assert not S.heartbeat("w", j["unit"])


def test_shared_token_instances_do_not_share_a_lease(http):
    A = http.cl["a"]
    A2 = worker.Client(http.url, A.token)                     # same token, another process
    j = A.post("/claim", {})[1]
    assert A2.post("/heartbeat", {"unit": j["unit"]})[0] == 409
    assert A2.post("/fail", {"unit": j["unit"], "error": "x"})[0] == 409
    assert A.post("/heartbeat", {"unit": j["unit"]})[0] == 200


def test_cut_off_answer_counts_as_no_answer():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)

    def serve():
        c, _ = srv.accept()
        c.recv(65536)
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nContent-Type: application/json\r\n\r\n{\"un")
        c.close()
    threading.Thread(target=serve, daemon=True).start()
    code, r = worker.Client(f"http://127.0.0.1:{srv.getsockname()[1]}", "t").post("/complete", {})
    assert code == 0 and "IncompleteRead" in r["error"]
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise worker.HTTPError(503 if len(calls) == 1 else 0, "complete: HTTP 503 {}")
        return "ok"
    assert worker._retry(flaky, "x", lambda m: None, wait=0) == "ok" and len(calls) == 3


def test_cut_upload_leaves_no_part_file(http, tmp_path):
    A = http.cl["a"]
    j = A.post("/claim", {})[1]; u = j["unit"]
    host, port = http.url[7:].split(":")
    s = socket.create_connection((host, int(port)))
    s.sendall((f"PUT /files/{u}/tier2/t2m/2000/{u}.e5c HTTP/1.1\r\nHost: x\r\n"
               f"Authorization: Bearer {A.token}\r\nX-SHA256: {'0' * 64}\r\nContent-Length: 10000000\r\n\r\n").encode()
              + b"x" * 300000)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, __import__("struct").pack("ii", 1, 0))
    s.close()                                                  # reset mid-body
    d = http.st / "staging" / u
    for _ in range(50):
        time.sleep(0.1)
        if not list(d.rglob("*.part")):
            break
    assert not list(d.rglob("*.part"))


def test_stale_part_files_are_swept_at_start(tmp_path):
    st = tmp_path / "state"
    init(st, end="2000-01")
    p = st / "staging/2000-01/tier2/t2m/2000/2000-01.e5c.a.part"
    p.parent.mkdir(parents=True); p.write_bytes(b"x")
    fresh = p.with_name("2000-01.e5c.b.part"); fresh.write_bytes(b"x")
    import os
    os.utime(p, (time.time() - 7200, time.time() - 7200))
    dispatch.State(str(st), lease=60)
    assert not p.exists() and fresh.exists()                  # a fresh one may be in flight


def test_worker_sweeps_leftover_unit_dirs(tmp_path):
    for n in ("2000-01", "2000-02.tcc", "keep"):
        (tmp_path / n / "x").mkdir(parents=True)
    worker.sweep(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep"]


# --- m1: a full staging disk still serves cross-checks, and says "later" -----------

def test_full_staging_disk_serves_cross_checks_and_answers_503(http):
    A, B = http.cl["a"], http.cl["b"]
    jobs = [A.post("/claim", {})[1] for _ in range(2)]        # 2000-01, 2000-02 (primary)
    assert {j["unit"] for j in jobs} == {"2000-01", "2000-02"}
    http.S.c.execute("insert into units(unit) values ('1999-12')")   # first in line, needs staging
    http.S.min_free = 1e18                                    # nothing fits any more
    code, j = B.post("/claim", {})
    assert code == 200 and j["unit"] == "2000-02" and not j["upload"]     # cross-check: no staging
    code, r = B.post("/claim", {})
    assert code == 503                                         # 1999-12 and 2000-03 wait for space
    assert dispatch.State(str(http.st), lease=60, min_free_gb=0.0).claim("c")["unit"] == "1999-12"


def test_unit_estimate_follows_the_units_products():
    small = dispatch.unit_estimate(dict(tiers={"t2m": [0]}, vars=["t2m"]))
    from neve.tiers import profile_tiers
    big = dispatch.unit_estimate(dict(tiers=profile_tiers(["compact", "standard", "fine"])))
    assert small < 0.5e9 < 5.5e9 < big


# --- m5: timeouts --------------------------------------------------------------------

def test_timeouts(tmp_path, monkeypatch):
    assert dispatch.make_handler(None).timeout > 0
    seen = {}
    real = sqlite3.connect
    monkeypatch.setattr(upload.sqlite3, "connect", lambda *a, **k: (seen.update(k), real(*a, **k))[1])
    st = tmp_path / "state"
    init(st, end="2000-01")
    upload.staged_units(st)
    assert seen.get("timeout", 5) >= 30


def test_real_build_manifest_passes_and_a_short_one_does_not(tmp_path, monkeypatch):
    import numpy as np
    from neve import build, pack

    class Src:                                   # a constant field: cheap to encode
        final_until = t5_until = np.datetime64("2100-01-01")
        def day(self, var, date):
            return np.full((24, pack.NY, pack.NX), 0.5, np.float32)
        def product(self, date):
            return "era5"
    monkeypatch.setattr(build, "Source", Src)
    cfg = dict(tiers={"tcc": [0]}, vars=["tcc"], format=products.FORMAT)
    m, mp = build.build_month("2001-02.tcc", tmp_path / "full", cfg["tiers"], cfg["vars"], workers=1)
    assert [p for p, _ in dispatch.check_manifest("2001-02.tcc", cfg, m)] == ["tier0/tcc/2001/2001-02.e5c"]
    assert dispatch.canonical(json.loads(mp.read_text())) == dispatch.canonical(json.loads(json.dumps(m)))
    s, _ = build.build_month("2001-02.tcc", tmp_path / "short", cfg["tiers"], cfg["vars"], days=2, workers=1)
    with pytest.raises(ValueError, match="2 of 28 days"):
        dispatch.check_manifest("2001-02.tcc", cfg, s)
    assert products.covered(s) == {} and list(products.covered(m)) == [products.Product("tcc", 0)]
