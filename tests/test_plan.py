"""Products, the planner (offline, fake listings) and `dispatch plan`."""
import contextlib, io, json, pathlib, sys, threading, types
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import build, dispatch, plan, products, worker
from neve.products import Product
from neve.tiers import PROFILES, profile_tiers

MAIN_VARS = [v for v in build.ARCO if v not in ("tp", "sp", "tcc")]
ALL3 = ["compact", "standard", "fine"]


def write_pack_header(p, month, days=None):
    """A file with a month pack's preamble and header (dates: the whole month, or the
    first `days`), enough for the planner's whole-month check."""
    import struct
    hb = json.dumps(dict(dates=products.month_dates(month)[:days])).encode()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"E5CM" + struct.pack("<HI", 2, len(hb)) + b"\0" * 32 + hb)


def publish(root, paths):
    for rel in paths:
        r = products.parse(rel)
        p = root / rel
        if r:
            write_pack_header(p, r[1])
        else:
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x")


def main_pass_listing(month):
    """What the published dataset holds for a month of the main pass: 15 variables at
    their standard and fine tiers, plus the month's manifest."""
    paths = [f"manifests/{month[:4]}/{month}.json"]
    for v in MAIN_VARS:
        for t in {PROFILES["standard"][v], PROFILES["fine"][v]}:
            paths.append(products.path(Product(v, t), month))
    return paths


def test_path_round_trip():
    p = Product("t2m", 2)
    assert products.path(p, "2016-01") == "tier2/t2m/2016/2016-01.e5c"
    assert products.path(p, "2016-01.tcc") == "tier2/t2m/2016/2016-01.e5c"     # add-on units: same files
    assert products.parse("tier2/t2m/2016/2016-01.e5c") == (p, "2016-01")
    q = Product("t2m", 2, "e5cm-5")
    assert products.path(q, "2016-01") == "e5cm-5/tier2/t2m/2016/2016-01.e5c"
    assert products.parse(products.path(q, "2016-01")) == (q, "2016-01")
    for junk in ("manifests/2016/2016-01.json", "tier2/t2m/2015/2016-01.e5c", "README.md",
                 "e5cm-4/tier2/t2m/2016/2016-01.e5c", "tier2/t2m/2016/2016-01.e5c.tmp"):
        assert products.parse(junk) is None, junk
    # the builder writes exactly where the planner looks
    assert build.FORMAT == products.FORMAT


def test_products_match_profile_tiers():
    want = products.for_profiles(ALL3)
    assert products.tiers_by_var(want) == profile_tiers(ALL3)
    assert products.from_spec("t2m:0,tp:2:4") == {Product("t2m", 0), Product("tp", 2), Product("tp", 4)}
    with pytest.raises(ValueError):
        products.from_spec("t2m:9")
    with pytest.raises(ValueError):
        products.for_profiles(["huge"])


def test_plan_main_pass_month_needs_exactly_the_rest():
    want = products.for_profiles(ALL3)
    have = plan.published(main_pass_listing("2016-01") + main_pass_listing("2016-02"))
    todo = plan.missing(["2016-01", "2016-02", "2016-03"], want, have)
    got = products.tiers_by_var(todo["2016-01"])
    expect = {**{v: [0] for v in ("t2m", "d2m", "skt", "u10", "v10", "u100", "v100", "i10fg", "msl", "tcwv", "ssrd", "cape")},
              "sst": [2], "sd": [2], "swh": [2], "tp": [2, 4], "tcc": [0, 2, 4], "sp": [0, 3, 4]}
    assert got == expect
    assert todo["2016-02"] == todo["2016-01"]
    assert set(todo["2016-03"]) == want                       # nothing published: everything
    # once those are published too, nothing is left
    done = main_pass_listing("2016-01") + [products.path(p, "2016-01") for p in todo["2016-01"]]
    assert plan.missing(["2016-01"], want, plan.published(done)) == {}


def test_plan_new_tier_profile_or_format_queues_only_that(monkeypatch):
    listing = main_pass_listing("2016-01")
    have = plan.published(listing)
    std_fine = products.for_profiles(["standard", "fine"])
    assert plan.missing(["2016-01"], std_fine - {Product(v, t) for v in ("tp", "sp", "tcc") for t in range(5)}, have) == {}
    # a new profile that picks tier 1 for t2m: only t2m tier 1 is missing
    monkeypatch.setitem(PROFILES, "medium", {**PROFILES["standard"], "t2m": 1})
    want = products.for_profiles(["standard", "fine", "medium"], vars_=MAIN_VARS)
    assert plan.missing(["2016-01"], want, have) == {"2016-01": [Product("t2m", 1)]}
    # a new format version: every product of it is missing, at its own paths
    want5 = products.for_profiles(["standard"], vars_=["t2m", "msl"], fmt="e5cm-5")
    todo = plan.missing(["2016-01"], want5, have)["2016-01"]
    assert todo == sorted(want5) and all(products.path(p, "2016-01").startswith("e5cm-5/") for p in todo)
    assert plan._tops(want5) == ["e5cm-5/tier2", "e5cm-5/tier3"]


def test_unit_config_runs_on_old_workers_schema():
    want = products.for_profiles(ALL3)
    todo = plan.missing(["2016-01"], want, plan.published(main_pass_listing("2016-01")))["2016-01"]
    cfg = plan.unit_config(todo, "compact,standard,fine")
    # the keys a worker at f6956cc reads: tiers {var: [ints]} and vars (a list)
    assert set(cfg["vars"]) == set(cfg["tiers"]) and all(isinstance(t, int) for ts in cfg["tiers"].values() for t in ts)
    assert cfg["tiers"]["tp"] == [2, 4] and cfg["format"] == products.FORMAT
    assert json.loads(json.dumps(cfg)) == cfg
    assert products.from_config(cfg) == set(todo)
    with pytest.raises(ValueError):
        plan.unit_config({Product("t2m", 0), Product("t2m", 0, "e5cm-5")})


def test_list_dir_and_queued(tmp_path):
    publish(tmp_path / "pub", main_pass_listing("2000-01") + ["tier2/t2m/2000/2000-01.e5c.tmp"])
    want = products.for_profiles(ALL3)
    have = plan.published_from(str(tmp_path / "pub"), want, {"2000-01"})
    assert have == plan.published(main_pass_listing("2000-01"))
    assert plan.published_from(f"file://{tmp_path / 'pub'}", want, {"2000-01"}) == have


def _plan(st, **kw):
    a = dict(state=str(st), suffix="all3", profiles="compact,standard,fine", products=None, vars=None,
             format=None, start=None, end=None, published="none", dry_run=False, hold=False, quiet=False,
             verify=0.0, seed=3)
    a.update(kw)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dispatch.cmd_plan(types.SimpleNamespace(**a))
    return buf.getvalue()


def test_dispatch_plan_subtracts_published_and_queued(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-03", tiers="2",
                                            profiles="standard,fine", vars=",".join(MAIN_VARS), verify=0.0, seed=1))
    pub = tmp_path / "pub"
    publish(pub, main_pass_listing("2000-01"))
    c = dispatch.db(st)
    c.execute("update units set state='failed' where unit='2000-03'")       # failed: its products are missing
    out = _plan(st, published=str(pub), dry_run=True)
    assert "2000-01.all3: t2m:0 d2m:0" in out and "tcc:0,2,4" in out
    assert c.execute("select count(*) from units").fetchone()[0] == 3        # dry run wrote nothing
    _plan(st, published=str(pub))
    rows = dict(c.execute("select unit, config from units where unit like '%.all3'").fetchall())
    assert sorted(rows) == ["2000-01.all3", "2000-02.all3", "2000-03.all3"]
    c1, c2, c3 = (json.loads(rows[f"2000-0{i}.all3"]) for i in (1, 2, 3))
    assert c1["tiers"]["t2m"] == [0] and c1["tiers"]["tp"] == [2, 4] and c1["tiers"]["sp"] == [0, 3, 4]
    assert c2 == c1                                     # 2000-02 is queued in the main pass: same remainder
    assert c3["tiers"]["t2m"] == [0, 2, 4]              # 2000-03 failed: everything
    # planning again queues nothing new
    assert "0 of 3 months need a unit" in _plan(st, published=str(pub), suffix="again")
    # main-pass units are still claimed first
    S = dispatch.State(str(st), lease=60)
    assert S.claim("w")["unit"] == "2000-01"


@pytest.fixture
def addon_server(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    dispatch.db(st).execute("update units set state='done' where unit='2000-01'")
    _plan(st, products="t2m:0", profiles=None, start="2000-01", end="2000-01", suffix="t0")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dispatch.cmd_token(types.SimpleNamespace(state=str(st), label="a"))
    S = dispatch.State(str(st), lease=60)
    srv = dispatch.ThreadingHTTPServer(("127.0.0.1", 0), dispatch.make_handler(S))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", buf.getvalue().strip(), st
    srv.shutdown()


def test_addon_unit_through_http(addon_server, tmp_path):
    """An add-on unit ("YYYY-MM.<suffix>") can heartbeat, upload its packs and its own
    manifest, and complete (the unit pattern used to accept plain months only)."""
    url, tok, st = addon_server
    cl = worker.Client(url, tok)
    code, job = cl.post("/claim", {})
    assert code == 200 and job["unit"] == "2000-01.t0" and job["config"]["tiers"] == {"t2m": [0]}
    unit = job["unit"]
    assert cl.post("/heartbeat", {"unit": unit})[0] == 200
    f = tmp_path / "p.e5c"; f.write_bytes(b"pack")
    mpath = tmp_path / "m.json"
    m = dict(unit=unit, format=products.FORMAT, content_sha256="h",
             files=[dict(path="tier0/t2m/2000/2000-01.e5c", sha256=__import__("hashlib").sha256(b"pack").hexdigest())],
             days=[dict(var="t2m", tier=0, date=d) for d in products.month_dates(unit)])
    mpath.write_text(json.dumps(m))
    cl.put_file(unit, "tier0/t2m/2000/2000-01.e5c", f)
    cl.put_file(unit, f"manifests/2000/{unit}.json", mpath)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        cl.put_file(unit, "tier0/t2m/2000/2000-02.e5c", f)            # another month's file
    with pytest.raises(RuntimeError, match="HTTP 400"):
        cl.put_file(unit, "manifests/2000/2000-01.json", mpath)       # the main pass's manifest
    bad = dict(m, format="e5cm-9")
    assert cl.post("/complete", {"unit": unit, "manifest": bad})[0] == 400     # wrong format refused
    assert cl.post("/complete", {"unit": unit, "manifest": m})[0] == 200
    assert dispatch.status(dispatch.db(st)).get("done") == 2
    assert (st / "staging" / unit / f"manifests/2000/{unit}.json").exists()


def test_path_in_unit():
    assert dispatch.path_in_unit("2000-01", "tier2/t2m/2000/2000-01.e5c")
    assert dispatch.path_in_unit("2000-01.tcc", "tier4/tcc/2000/2000-01.e5c")
    assert dispatch.path_in_unit("2000-01.tcc", "e5cm-5/tier4/tcc/2000/2000-01.e5c")
    assert dispatch.path_in_unit("2000-01.tcc", "manifests/2000/2000-01.tcc.json")
    assert not dispatch.path_in_unit("2000-01.tcc", "manifests/2000/2000-01.json")
    assert not dispatch.path_in_unit("2000-01", "tier2/t2m/2000/2000-011.e5c")


def _done(c, unit, manifest, state="done"):
    c.execute("update units set state=? where unit=?", (state, unit))
    c.execute("insert into results values (?, 'w', ?, ?, 1, 0)", (unit, manifest.get("content_sha256", "h"), json.dumps(manifest)))


def _manifest(unit, prods, days=None):
    return dict(unit=unit, format=products.FORMAT, content_sha256="h",
                files=[dict(path=products.path(p, unit), sha256="0" * 64) for p in prods],
                days=[dict(var=p.var, tier=p.tier, date=d) for p in prods for d in products.month_dates(unit)[:days]])


def test_plan_refuses_a_reused_suffix(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-02", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    _plan(st, products="t2m:0", profiles=None, suffix="t0")
    c = dispatch.db(st)
    c.execute("update units set state='failed' where unit='2000-01.t0'")
    # same suffix, more products: used to exit 0 having added nothing for 2000-01 or t2m:4
    with pytest.raises(SystemExit, match="exist already"):
        _plan(st, products="t2m:0:4", profiles=None, suffix="t0")
    assert c.execute("select count(*) from units").fetchone()[0] == 4                 # nothing written
    assert "WARNING" in _plan(st, products="t2m:0:4", profiles=None, suffix="t0", dry_run=True)
    _plan(st, products="t2m:0:4", profiles=None, suffix="t04")
    cfg = {u: json.loads(v) for u, v in c.execute("select unit, config from units where unit like '%.t04'")}
    assert cfg["2000-01.t04"]["tiers"] == {"t2m": [0, 4]} and cfg["2000-02.t04"]["tiers"] == {"t2m": [4]}


def test_queued_takes_done_units_from_their_manifests(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-04", tiers="2",
                                            vars="t2m,u10", verify=0.0, seed=1))
    c = dispatch.db(st)
    t2, u2 = Product("t2m", 2), Product("u10", 2)
    _done(c, "2000-01", _manifest("2000-01", [t2]))              # built less than the config says
    _done(c, "2000-02", _manifest("2000-02", [t2, u2], days=3))  # a partial build
    _done(c, "2000-03", _manifest("2000-03", [t2, u2]), state="conflict")
    busy = plan.queued(c)
    assert busy["2000-01"] == {t2}                               # not u10: it was never built
    assert "2000-02" not in busy and "2000-03" not in busy
    assert busy["2000-04"] == {t2, u2}                           # pending: its config
    out = _plan(st, profiles=None, products="t2m:2,u10:2", suffix="re")
    assert "WARNING 1 units in conflict" in out and "2000-03" in out
    assert "4 of 4 months need a unit" not in out and "3 of 4 months need a unit" in out


def test_init_never_rewrites_the_main_config(tmp_path):
    st = tmp_path / "state"
    a = dict(state=str(st), start="2000-01", end="2000-01", tiers="2", vars="t2m", verify=0.0, seed=1)
    dispatch.cmd_init(types.SimpleNamespace(**a))
    dispatch.cmd_init(types.SimpleNamespace(**dict(a, end="2000-02")))     # more months, same products: fine
    with pytest.raises(SystemExit, match="main-pass config"):
        dispatch.cmd_init(types.SimpleNamespace(**dict(a, vars="t2m,u10")))
    c = dispatch.db(st)
    assert json.loads(c.execute("select v from meta where k='config'").fetchone()[0])["vars"] == ["t2m"]
    assert c.execute("select count(*) from units").fetchone()[0] == 2
    # no --vars: the variables are written out, so a variable added to the code later is not "built"
    st2 = tmp_path / "s2"
    dispatch.cmd_init(types.SimpleNamespace(**dict(a, state=str(st2), vars=None)))
    cfg = json.loads(dispatch.db(st2).execute("select v from meta where k='config'").fetchone()[0])
    assert cfg["vars"] == list(build.ARCO) and cfg["format"] == products.FORMAT


def test_plan_notes_held_units(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    _plan(st, products="t2m:0", profiles=None, suffix="t0", hold=True)
    out = _plan(st, products="t2m:0", profiles=None, suffix="again")
    assert "NOTE 1 held units" in out and "2000-01.t0" in out and "0 of 1 months need a unit" in out


def test_release_matches_the_suffix_exactly(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    for suf, t in (("t_2", 0), ("tp2", 1), ("xt_2", 3)):
        _plan(st, products=f"t2m:{t}", profiles=None, suffix=suf, hold=True)
    with contextlib.redirect_stdout(io.StringIO()):
        dispatch.cmd_release(types.SimpleNamespace(state=str(st), suffix="t_2"))
    states = dict(dispatch.db(st).execute("select unit, state from units where unit like '%.%'").fetchall())
    assert states == {"2000-01.t_2": "pending", "2000-01.tp2": "held", "2000-01.xt_2": "held"}


def test_plan_with_no_months(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    with pytest.raises(SystemExit, match="no months"):
        _plan(st, start="2000-05", end="2000-01", dry_run=True)
    with pytest.raises(SystemExit, match="no months"):
        _plan(st, start="2001-01", dry_run=True)


def test_partial_pack_does_not_count_as_published(tmp_path):
    pub = tmp_path / "pub"
    full, short = products.path(Product("t2m", 2), "2015-02"), products.path(Product("t2m", 2), "2015-03")
    write_pack_header(pub / full, "2015-02")
    write_pack_header(pub / short, "2015-03", days=1)             # a one-day build at the month's path
    (pub / products.path(Product("t2m", 2), "2015-04")).write_bytes(b"not a pack")
    want = {Product("t2m", 2)}
    have = plan.published_from(str(pub), want)
    assert have == {"2015-02": want}
    assert set(plan.missing(["2015-02", "2015-03", "2015-04"], want, have)) == {"2015-03", "2015-04"}
    assert plan.published_from(str(pub), want, check_days=False).keys() == {"2015-02", "2015-03", "2015-04"}
