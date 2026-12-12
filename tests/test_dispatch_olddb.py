"""A state DB written by the dispatcher before the safety fixes (the production one has
a finished, uploaded main pass and held add-on units) still loads, reports, plans,
uploads and runs its remaining units with the current code."""
import contextlib, hashlib, io, json, pathlib, shutil, sqlite3, subprocess, sys, types
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import build, dispatch, plan, products, upload, worker
from neve.tiers import profile_tiers

ROOT = pathlib.Path(__file__).parents[1]
OLD = "3e49b4c"            # integration~3: the dispatcher the production state DB was run with
MAIN_VARS = [v for v in build.ARCO if v not in ("tp", "sp", "tcc")]
# the schema as every dispatcher before the fixes wrote it (units.config added by f6956cc)
OLD_SCHEMA = """
create table units (unit text primary key, state text not null default 'pending',
  copies_needed int not null default 1, attempts int not null default 0, last_error text);
create table leases (unit text, worker text, until real, primary_copy int, primary key (unit, worker));
create table results (unit text, worker text, content_sha256 text, manifest text, primary_copy int,
  finished real, primary key (unit, worker));
create table meta (k text primary key, v text);
alter table units add column config text;
"""


def old_module():
    """neve.dispatch as of OLD (None without git or that commit)."""
    if not shutil.which("git"):
        return None
    r = subprocess.run(["git", "show", f"{OLD}:src/neve/dispatch.py"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        return None
    mod = types.ModuleType("neve._dispatch_old")
    mod.__package__ = "neve"
    exec(compile(r.stdout, "old_dispatch.py", "exec"), mod.__dict__)
    return mod


def build_files(unit, cfg, out):
    """A complete (every day) fake build of a unit config, files under out; old-style
    manifest (no encoder fields), as build_month wrote it."""
    prods = sorted(products.from_config(cfg))
    files = []
    for p in prods:
        rel = products.path(p, unit)
        f = out / rel; f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(f"pack {rel}".encode())
        files.append(dict(path=rel, sha256=hashlib.sha256(f.read_bytes()).hexdigest(), bytes=f.stat().st_size))
    m = dict(unit=unit, format="e5cm-4", codec="hier2", code_commit="f6956cc", content_sha256="c-" + unit,
             worker=dict(label="old", machine="x86_64", python="3.12.3", numpy="2.1", numba="0.60"),
             tiles=[16, 16], files=files, seconds=100.0,
             days=[dict(var=p.var, tier=p.tier, date=d, product="era5", source_sha256="s", encoded_sha256="e",
                        decoded_sha256="d") for p in prods for d in products.month_dates(unit)])
    mp = out / dispatch.manifest_path(unit); mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(m, indent=1))
    return m


def quiet(fn, **a):
    with contextlib.redirect_stdout(io.StringIO()):
        fn(types.SimpleNamespace(**a))


def make_old_db_with_code(old, st, tmp):
    quiet(old.cmd_init, state=str(st), start="2000-01", end="2000-03", tiers="2", profiles="standard,fine",
          vars=",".join(MAIN_VARS), verify=0.0, seed=1)
    c = old.db(st)
    c.execute("update units set copies_needed=2 where unit='2000-02'")
    S = old.State(str(st), lease=1200)
    for w in ("A", "A", "A", "B"):
        j = S.claim(w)
        m = build_files(j["unit"], j["config"], tmp / w / j["unit"])
        if j["upload"]:
            for rel in [f["path"] for f in m["files"]] + [dispatch.manifest_path(j["unit"])]:
                dst = st / "staging" / j["unit"] / rel; dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((tmp / w / j["unit"] / rel).read_bytes())
        assert S.complete(w, j["unit"], m) == (200, "ok")
    quiet(old.cmd_add, state=str(st), start="2000-01", end="2000-03", vars="tp,sp,tcc", suffix="tps",
          tiers="2", profiles="standard,fine", verify=0.0, seed=2, hold=True)
    quiet(old.cmd_plan, state=str(st), suffix="all3", profiles="compact,standard,fine", products=None, vars=None,
          format=None, start=None, end=None, published="none", dry_run=False, hold=True, quiet=True,
          verify=0.0, seed=3)
    # a lease an old worker still holds when the new dispatcher starts
    c.execute("insert into units(unit) values ('2000-04')")
    assert S.claim("C")["unit"] == "2000-04"


def make_old_db_with_schema(st, tmp):
    st.mkdir(parents=True); (st / "staging").mkdir(); (st / "tokens.json").write_text("{}")
    c = sqlite3.connect(st / "state.db", isolation_level=None)
    c.executescript(OLD_SCHEMA)
    main = dict(tiers=profile_tiers(["standard", "fine"]), profiles="standard,fine", vars=MAIN_VARS)
    c.execute("insert into meta values ('config', ?)", (json.dumps(main),))
    for u in ("2000-01", "2000-02", "2000-03"):
        c.execute("insert into units(unit, state, copies_needed) values (?, 'done', ?)", (u, 2 if u == "2000-02" else 1))
        m = build_files(u, main, tmp / "A" / u)
        shutil.copytree(tmp / "A" / u, st / "staging" / u)
        for w, prim in (("A", 1),) + ((("B", 0),) if u == "2000-02" else ()):
            c.execute("insert into results values (?, ?, ?, ?, ?, 0)", (u, w, m["content_sha256"], json.dumps(m), prim))
    tps = dict(tiers={v: profile_tiers(["standard", "fine"])[v] for v in ("tp", "sp", "tcc")},
               profiles="standard,fine", vars=["tp", "sp", "tcc"])          # cmd_add: no "format"
    for u in ("2000-01", "2000-02", "2000-03"):
        c.execute("insert into units(unit, state, config) values (?, 'held', ?)", (f"{u}.tps", json.dumps(tps)))
        todo = sorted(products.for_profiles(["compact", "standard", "fine"]) - products.from_config(main)
                      - products.from_config(tps))
        c.execute("insert into units(unit, state, config) values (?, 'held', ?)",
                  (f"{u}.all3", json.dumps(plan.unit_config(todo, "compact,standard,fine"))))
    c.execute("insert into units(unit) values ('2000-04')")
    c.execute("insert into leases values ('2000-04', 'C', 1e12, 1)")
    c.close()


@pytest.mark.parametrize("how", ["old-code", "schema"])
def test_old_state_db_keeps_working(tmp_path, how):
    st = tmp_path / "state"
    if how == "old-code":
        old = old_module()
        if old is None:
            pytest.skip(f"needs git and commit {OLD}")
        make_old_db_with_code(old, st, tmp_path)
    else:
        make_old_db_with_schema(st, tmp_path)
    # the uploader had marked two months uploaded and removed their staging
    c0 = sqlite3.connect(st / "state.db", isolation_level=None)
    c0.execute("create table if not exists uploaded (unit text primary key, commit_id text, at real)")
    for u in ("2000-01", "2000-02"):
        c0.execute("insert into uploaded values (?, 'abc', 0)", (u,))
        shutil.rmtree(st / "staging" / u)
    c0.close()

    S = dispatch.State(str(st), lease=1200)                  # loads, migrates (additive) the schema
    s = dispatch.status(S.c)
    assert s["done"] == 3 and s["held"] == 6 and s["pending"] == 1 and not s["conflicts"]
    assert {r["unit"] for r in s["active_leases"]} == {"2000-04"}
    cols = [r[1] for r in S.c.execute("pragma table_info(leases)")]
    assert cols[:4] == ["unit", "worker", "until", "primary_copy"] and {"instance", "claimed"} <= set(cols)

    # the old worker's lease still works (no instance id, no claim time)
    assert S.heartbeat("C", "2000-04")
    assert S.heartbeat("C", "2000-04", "a1b2")               # ... also once that worker sends one
    # the done, not yet uploaded month passes the uploader's (stricter) check
    _, units = upload.staged_units(st)
    assert [u for u, _ in units] == ["2000-03"]
    assert upload.check(st / "staging", "2000-03", units[0][1])[-1] == "manifests/2000/2000-03.json"

    # the planner sees the main pass as built (from its manifests) and the held units as queued
    busy = plan.queued(S.c, {"2000-01"})
    assert busy["2000-01"] == products.for_profiles(["compact", "standard", "fine"])
    att = plan.attention(S.c, {"2000-01"})
    assert att["held"] == ["2000-01.all3", "2000-01.tps"]

    # release one held pass, then a current worker claims and completes its units
    with contextlib.redirect_stdout(io.StringIO()):
        dispatch.cmd_release(types.SimpleNamespace(state=str(st), suffix="tps"))
    caps = dict(formats=[products.FORMAT], version=worker.WORKER_VERSION)
    for _ in range(3):
        j = S.claim("N", caps, "i1")
        assert j["unit"].endswith(".tps") and j["upload"]
        m = build_files(j["unit"], j["config"], st / "staging" / j["unit"])
        assert S.complete("N", j["unit"], m, "i1") == (200, "ok"), j["unit"]
    assert S.claim("N", caps, "i1") is None                    # 2000-04 is leased, .all3 held
    s = dispatch.status(dispatch.db(st))
    assert s["done"] == 6 and s["held"] == 3
    # an old worker (no capabilities) can still get the remaining add-on units
    with contextlib.redirect_stdout(io.StringIO()):
        dispatch.cmd_release(types.SimpleNamespace(state=str(st), suffix="all3"))
    assert S.claim("old")["unit"].endswith(".all3")
