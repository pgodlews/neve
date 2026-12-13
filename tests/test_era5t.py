"""Provisional ERA5T: era5t/ paths and part months, the per-day "products" header key,
the reader's provisional option, the planner, promotion and the refresh job. Offline:
a fake ARCO source and a local folder standing in for Hugging Face."""
import json, pathlib, sys, types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import neve
from neve import build, dataset, dispatch, era5t, pack, plan, products, refresh, upload, worker
from neve.products import Product
from neve.tiers import PROFILES, TIERS


class Src:
    """ARCO stand-in. final_until / era5t_until: as ARCO's attributes. revised: (var,
    date) pairs whose final ERA5 differs from their ERA5T (read as final once
    final_until reaches them). const: one value per day (fast to encode)."""

    def __init__(self, final_until="2100-01-01", era5t_until=None, revised=(), const=False, empty=()):
        self.final_until = np.datetime64(final_until)
        self.t5_until = np.datetime64(era5t_until or final_until)
        self.revised, self.const, self.empty = set(revised), const, set(empty)
        self.calls = 0

    def has_day(self, date):
        return date not in self.empty

    def day(self, var, date, out=None):
        self.calls += 1
        d = int(date[8:10])
        if self.const:
            a = np.full((24, pack.NY, pack.NX), {"t2m": 270.0, "msl": 101000.0}.get(var, 1.0) + d, np.float32)
        else:
            y = np.linspace(0, 3, pack.NY)[:, None]; x = np.linspace(0, 6, pack.NX)[None, :]
            h = np.arange(24)[:, None, None]
            if var == "tp":
                a = np.maximum(0, np.sin(3 * x + h / 4 + d) * np.cos(2 * y) - 0.3) * 2e-3
            else:
                a = 270 + 20 * np.cos(y) + 5 * np.sin(x + d) + 0.1 * h
            a = np.ascontiguousarray(np.broadcast_to(a, (24, pack.NY, pack.NX)), np.float32)
        if (var, date) in self.revised and self.product(date) == "era5":
            a = a + np.float32(0.5)
        if out is not None:
            out[:] = a
            return out
        return a

    def product(self, date):
        return build.Source.product(self, date)


def quiet(*_a, **_k):
    pass


# ---------------------------------------------------------------- paths and units

def test_provisional_paths_and_units():
    p = Product("t2m", 2)
    assert products.is_provisional("2026-12.era5t") and products.is_provisional("2026-12.era5t-d05")
    assert not products.is_provisional("2026-12") and not products.is_provisional("2026-12.tcc")
    assert not products.is_provisional("2026-12.era5tx")
    assert products.path(p, "2026-12") == "tier2/t2m/2026/2026-12.e5c"
    assert products.path(p, "2026-12.era5t") == "era5t/tier2/t2m/2026/2026-12.e5c"
    assert products.path(p, "2026-12", provisional=True) == "era5t/tier2/t2m/2026/2026-12.e5c"
    assert products.manifest_path("2026-12") == "manifests/2026/2026-12.json"
    assert products.manifest_path("2026-12.tcc") == "manifests/2026/2026-12.tcc.json"
    assert products.manifest_path("2026-12.era5t-d05") == "era5t/manifests/2026/2026-12.json"
    # final parsing never takes an era5t/ pack; parse_any does, and says so
    assert products.parse("era5t/tier2/t2m/2026/2026-12.e5c") is None
    assert products.parse_any("era5t/tier2/t2m/2026/2026-12.e5c") == (p, "2026-12", True)
    assert products.parse_any("tier2/t2m/2026/2026-12.e5c") == (p, "2026-12", False)
    # a final unit never writes under era5t/, a provisional one only there
    assert dispatch.path_in_unit("2026-12.era5t", "era5t/tier2/t2m/2026/2026-12.e5c")
    assert not dispatch.path_in_unit("2026-12.era5t", "tier2/t2m/2026/2026-12.e5c")
    assert not dispatch.path_in_unit("2026-12", "era5t/tier2/t2m/2026/2026-12.e5c")
    assert dispatch.path_in_unit("2026-12.era5t", "era5t/manifests/2026/2026-12.json")
    assert not dispatch.path_in_unit("2026-12", "era5t/manifests/2026/2026-12.json")
    for rel in ("era5t/tier2/t2m/2026/2026-12.e5c", "era5t/manifests/2026/2026-12.json"):
        assert dispatch.PATH_RE.match(rel), rel
    assert not dispatch.PATH_RE.match("era5t/manifests/2026/2026-12.x.json")
    assert not dispatch.PATH_RE.match("era5t/era5t/tier2/t2m/2026/2026-12.e5c")


def test_upstream_months():
    up = era5t.from_attrs({"valid_time_stop": "2026-08-31", "valid_time_stop_era5t": "2026-12-05",
                           "last_updated": "x"})
    assert era5t.provisional_months(up) == [("2026-09", 30), ("2026-10", 31), ("2026-11", 30), ("2026-12", 5)]
    assert era5t.is_final("2026-08", up) and not era5t.is_final("2026-09", up)
    mid = era5t.Upstream("2026-09-10", "2026-09-20")
    assert era5t.provisional_months(mid) == [("2026-09", 20)]
    assert era5t.day_products("2026-09", 12, mid) == ["era5"] * 10 + ["era5t"] * 2
    assert era5t.provisional_months(era5t.Upstream("2026-08-31", "2026-08-31")) == []


def test_read_attrs_from_a_store(tmp_path):
    (tmp_path / ".zattrs").write_text(json.dumps({"valid_time_stop": "2026-08-31",
                                                  "valid_time_stop_era5t": "2026-12-05", "last_updated": "t"}))
    assert era5t.read_attrs(str(tmp_path)) == era5t.Upstream("2026-08-31", "2026-12-05", "t")


# ---------------------------------------------------------------- packs and builds

# Packs of this branch for production-like input (float32 C-order, all days final) must
# be the bytes the code before the ERA5T change wrote: these hashes were made by the
# integration branch's build_month (752d6b4) with the same source.
GOLDEN = {"tier2/t2m/2001/2001-03.e5c": "0d7fc236991513d35d9da1f19d076f80c49a035e2ebdeb320775a8fca41f5447",
          "tier2/tp/2001/2001-03.e5c": "d7ee2156686d718bee0d2abb447880940634b72a42b9e6a561b228ebae075ce5"}   # neve 0.4.0: rain dry threshold 1e-8 in the blob header
GOLDEN_CONTENT = "253e2becaf271efa2a057579f08d262b9a5a88a65bccec7e7141abd9f34a23c1"


def test_final_packs_byte_identical_and_without_products_key(tmp_path):
    m, mp = build.build_month("2001-03", tmp_path, {"t2m": [2], "tp": [2]}, ["t2m", "tp"], days=2, workers=1,
                              strategy="normal", source=Src(), log=quiet)
    assert {f["path"]: f["sha256"] for f in m["files"]} == GOLDEN
    assert m["content_sha256"] == GOLDEN_CONTENT and "provisional" not in m
    for rel in GOLDEN:
        pk = pack.Pack(str(tmp_path / rel))
        assert "products" not in pk.header and pk.products == ["era5", "era5"]


def test_mixed_month_is_provisional_with_per_day_products(tmp_path):
    src = Src("2001-03-02", "2001-03-04")
    # a final unit refuses ERA5T days
    with pytest.raises(ValueError, match="provisional ERA5T upstream"):
        build.build_month("2001-03", tmp_path / "f", {"t2m": [2]}, ["t2m"], days=3, workers=1, source=src, log=quiet)
    # a provisional unit builds the days ERA5T holds (4), under era5t/ only
    m, mp = build.build_month("2001-03.era5t", tmp_path, {"t2m": [2], "tp": [2]}, ["t2m", "tp"], workers=1,
                              source=src, log=quiet)
    assert mp == tmp_path / "era5t/manifests/2001/2001-03.json"
    assert sorted(f["path"] for f in m["files"]) == ["era5t/tier2/t2m/2001/2001-03.e5c", "era5t/tier2/tp/2001/2001-03.e5c"]
    assert not (tmp_path / "tier2").exists() and not (tmp_path / "manifests").exists()
    assert m["provisional"] == dict(first_date="2001-03-01", last_date="2001-03-04", days=4, era5t_from="2001-03-03")
    for f in m["files"]:
        pk = pack.Pack(str(tmp_path / f["path"]))
        assert pk.dates == ["2001-03-01", "2001-03-02", "2001-03-03", "2001-03-04"]
        assert pk.header["products"] == pk.products == ["era5", "era5", "era5t", "era5t"]
    assert {(r["date"], r["product"]) for r in m["days"]} == {
        ("2001-03-01", "era5"), ("2001-03-02", "era5"), ("2001-03-03", "era5t"), ("2001-03-04", "era5t")}
    # the same final days build the same blobs as a final build would
    f, _ = build.build_month("2001-03", tmp_path / "f2", {"t2m": [2]}, ["t2m"], days=2, workers=1, source=src, log=quiet)
    fr = {r["date"]: r["encoded_sha256"] for r in f["days"]}
    assert all(fr[r["date"]] == r["encoded_sha256"] for r in m["days"] if r["var"] == "t2m" and r["date"] in fr)

    # dispatcher and uploader: a provisional unit may hold the first N days...
    cfg = plan.unit_config({Product("t2m", 2), Product("tp", 2)})
    dispatch.check_manifest("2001-03.era5t", dict(cfg, days=4), m)
    dispatch.check_manifest("2001-03.era5t", cfg, m)
    with pytest.raises(ValueError, match="days of the month"):
        dispatch.check_manifest("2001-03.era5t", dict(cfg, days=5), m)
    stage = tmp_path / "stage"
    for f in m["files"] + [dict(path=products.manifest_path("2001-03.era5t"))]:
        (stage / "2001-03.era5t" / f["path"]).parent.mkdir(parents=True, exist_ok=True)
        (stage / "2001-03.era5t" / f["path"]).write_bytes((tmp_path / f["path"]).read_bytes())
    assert sorted(upload.check(stage, "2001-03.era5t", m))[-1] == "era5t/tier2/tp/2001/2001-03.e5c"
    # ... but the same part month as a final unit is refused (paths and days)
    final = json.loads(json.dumps(m).replace("era5t/", ""))
    final["unit"] = "2001-03"
    with pytest.raises(ValueError, match="partial build"):
        dispatch.check_manifest("2001-03", cfg, final)
    with pytest.raises(ValueError, match="bad file path"):
        dispatch.check_manifest("2001-03", cfg, dict(m, unit="2001-03"))
    assert products.covered(m) == {} and products.covered(final) == {}
    assert set(products.provisional_covered(m)) == {Product("t2m", 2), Product("tp", 2)}


def test_pack_products_key_is_checked(tmp_path):
    blobs = build.encode_day("t2m", np.full((2, pack.NY, pack.NX), 280, np.float32), (0,))[0]["blobs"]
    h = dict(var="t2m", tier=0, eb=TIERS["t2m"][0], hours_per_day=2, dates=["2001-03-01"])
    for bad in (["era5", "era5t"], ["final"], "era5t"):
        with pytest.raises(ValueError, match="products"):
            pack.write(tmp_path / "x.e5c", dict(h, products=bad), [blobs])
    pack.write(tmp_path / "x.e5c", dict(h, products=["era5t"]), [blobs])
    assert pack.Pack(str(tmp_path / "x.e5c")).products == ["era5t"]


# ---------------------------------------------------------------- reader

H = 2


def _field(base, seed):
    r = np.random.default_rng(seed)
    y = np.linspace(0, 3, pack.NY)[:, None]
    return (base + 2 * np.cos(y) + r.normal(0, 0.05, (H, pack.NY, pack.NX))).astype(np.float32)


def _write(root, rel_pre, var, month, dates, base, prods=None):
    tier = PROFILES["standard"][var]
    blobs, truth = [], []
    for k, d in enumerate(dates):
        x = _field(base + k, sum(map(ord, rel_pre + d)))
        truth.append(x)
        blobs.append(build.encode_day(var, x, (tier,))[tier]["blobs"])
    p = root / rel_pre / f"tier{tier}/{var}/{month[:4]}/{month}.e5c"
    p.parent.mkdir(parents=True, exist_ok=True)
    h = dict(var=var, tier=tier, eb=TIERS[var][tier], hours_per_day=H, dates=dates)
    if prods:
        h["products"] = prods
    pack.write(p, h, blobs)
    return np.concatenate(truth)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """Final t2m for 2020-01-30/31; ERA5T copies of 2020-01 (stale, must lose) and of
    2020-02-01/02 (the provisional month)."""
    root = tmp_path_factory.mktemp("tree")
    jan = _write(root, "", "t2m", "2020-01", ["2020-01-30", "2020-01-31"], 270)
    _write(root, "era5t", "t2m", "2020-01", ["2020-01-30", "2020-01-31"], 300, ["era5t", "era5t"])
    feb = _write(root, "era5t", "t2m", "2020-02", ["2020-02-01", "2020-02-02"], 280, ["era5t", "era5t"])
    return root, jan, feb


@pytest.mark.parametrize("lazy", [False, True])
def test_reader_provisional_option_and_precedence(tree, lazy):
    if lazy:
        pytest.importorskip("dask")
    root, jan, feb = tree
    dataset.clear_caches()
    eb = TIERS["t2m"][PROFILES["standard"]["t2m"]]
    with pytest.raises(FileNotFoundError, match="provisional=True"):
        neve.open_dataset("era5", variables=["t2m"], start="2020-01-30", end="2020-02-02", root=root, lazy=lazy)
    ds = neve.open_dataset("era5", variables=["t2m"], start="2020-01-30", end="2020-01-31", root=root, lazy=lazy)
    assert set(ds["product"].values) == {"era5"} and ds.attrs["provisional"] == 0
    assert ds.attrs["era5t_time_range"] == "none" and ds.attrs["era5_time_range"] == "2020-01-30T00 .. 2020-01-31T12"
    ds = neve.open_dataset("era5", variables=["t2m"], start="2020-01-30", end="2020-02-02", root=root,
                           lazy=lazy, provisional=True)
    assert list(ds["product"].values) == ["era5"] * 4 + ["era5t"] * 4
    assert ds.attrs["provisional"] == 1 and "provisional_note" in ds.attrs
    assert ds.attrs["era5_time_range"] == "2020-01-30T00 .. 2020-01-31T12"
    assert ds.attrs["era5t_time_range"] == "2020-02-01T00 .. 2020-02-02T12"
    v = ds["2m_temperature"].values
    assert np.abs(v[:4] - jan).max() <= eb          # January from the final copy, not the stale ERA5T one
    assert np.abs(v[4:] - feb).max() <= eb
    # a box and a list of times keep the labels in step
    ds = neve.open_dataset("era5", variables=["t2m"], times=["2020-01-31T12", "2020-02-02T00"], root=root,
                           lat=(40, 50), lon=(0, 10), lazy=lazy, provisional=True)
    assert list(ds["product"].values) == ["era5", "era5t"]


# ---------------------------------------------------------------- MCP

def test_mcp_provisional_option_label_and_coverage(tree, monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("mcp")
    from neve.mcp import data, server
    root, _, _ = tree
    monkeypatch.setenv("NEVE_ROOT", str(root))
    monkeypatch.setenv("NEVE_MCP_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("NEVE_MCP_CACHE", str(tmp_path / "cache"))
    dataset.clear_caches(); data._COVERAGE.clear()
    body = lambda r: json.loads(r[0])
    with pytest.raises(ValueError, match="provisional=true"):
        server.timeseries("t2m", 52.2, 21.0, "2020-01-30", "2020-02-02")
    b = body(server.timeseries("t2m", 52.2, 21.0, "2020-01-30", "2020-02-02", provisional=True))
    assert b["provisional"]["hours"] == 4 and b["provisional"]["first"] == "2020-02-01T00"
    assert "PROVISIONAL" in b["summary"]
    b = body(server.timeseries("t2m", 52.2, 21.0, "2020-01-30", "2020-01-31", provisional=True))
    assert "provisional" not in b and "PROVISIONAL" not in b["summary"]
    b = body(server.field_map("t2m", "2020-02-01T12", [0, 40, 20, 55], provisional=True))
    assert b["provisional"]["hours"] == 1
    # coverage: from the manifests' fallback, then from era5t/STATUS.json
    (root / "era5t/manifests/2020").mkdir(parents=True, exist_ok=True)
    (root / "era5t/manifests/2020/2020-02.json").write_text(json.dumps(
        {"provisional": {"first_date": "2020-02-01", "last_date": "2020-02-02"}}))
    cov = data.coverage(str(root), max_age_s=0)["provisional"]
    assert cov == {"months": ["2020-02"], "first_date": "2020-02-01", "last_date": "2020-02-02"}
    (root / "era5t/STATUS.json").write_text(json.dumps({"final_until": "2020-01-31", "era5t_until": "2020-02-02",
        "updated_utc": "t", "months": {"2020-02": {"first_date": "2020-02-01", "last_date": "2020-02-02"}}}))
    dataset.clear_caches(); data._COVERAGE.clear()
    b = body(server.list_coverage())
    assert b["provisional"]["last_date"] == "2020-02-02" and b["provisional"]["final_until"] == "2020-01-31"
    assert "Provisional ERA5T" in b["summary"]


# ---------------------------------------------------------------- planner

def _plan_args(st, **kw):
    a = dict(state=str(st), suffix="p1", profiles=None, products="t2m:2", vars=None, format=None,
             start="2000-01", end="2000-04", published="none", check_published=None, dry_run=False, hold=False,
             quiet=False, verify=0.0, seed=3, min_worker=None)
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_plan_skips_months_only_provisional_upstream(tmp_path, monkeypatch, capsys):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", tiers="2", vars="t2m",
                                            verify=0.0, seed=1))
    monkeypatch.setattr(era5t, "read_attrs", lambda store=None: era5t.Upstream("2000-02-29", "2000-04-10"))
    dispatch.cmd_plan(_plan_args(st, upstream="arco"))
    c = dispatch.db(st)
    units = [u for (u,) in c.execute("select unit from units order by unit")]
    assert units == ["2000-01", "2000-02.p1"]          # 2000-01 is queued by the main pass already
    assert "2 months are not final ERA5 upstream" in capsys.readouterr().out
    # --provisional queues each provisional month as its own era5t unit (worker >= 3)
    dispatch.cmd_plan(_plan_args(st, suffix="p2", upstream="arco", provisional=True))
    rows = dict(c.execute("select unit, config from units where unit like '%era5t%'").fetchall())
    assert sorted(rows) == ["2000-03.era5t-d31", "2000-04.era5t-d10"]
    cfg = json.loads(rows["2000-04.era5t-d10"])
    assert cfg["days"] == 10 and cfg["min_worker"] == worker.PROVISIONAL_MIN_WORKER <= worker.WORKER_VERSION
    assert dispatch.expected_files("2000-04.era5t-d10", cfg) == {"era5t/tier2/t2m/2000/2000-04.e5c": Product("t2m", 2)}
    # provisional units never count as queued final products
    assert "2000-03" not in plan.queued(c, {"2000-03", "2000-04"})
    # an older worker never gets one
    S = dispatch.State(str(st), lease=60)
    c.execute("update units set state='done' where unit not like '%era5t%'")
    assert S.claim("old") is None
    assert S.claim("new", dict(formats=[products.FORMAT], version=worker.WORKER_VERSION))["unit"].endswith("era5t-d31")
    # the suffix is reserved; without an upstream check nothing changes (old callers)
    with pytest.raises(SystemExit, match="reserved"):
        dispatch.cmd_plan(_plan_args(st, suffix="era5t"))
    with pytest.raises(SystemExit, match="reserved"):
        dispatch.cmd_add(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-01", vars="t2m",
                                               suffix="era5t-x", tiers="2", profiles=None, verify=0, seed=1, hold=False))
    dispatch.cmd_plan(_plan_args(st, suffix="p3"))          # no check: March and April are queued
    assert [u for (u,) in c.execute("select unit from units where unit like '%.p3' order by unit")] == \
        ["2000-03.p3", "2000-04.p3"]


# ---------------------------------------------------------------- refresh and promotion

WANT = [("t2m", 0), ("msl", 0)]


class Run:
    """A refresh setup: published tree, work folder, upstream that the test moves."""

    def __init__(self, tmp_path, revised=(), empty=()):
        self.empty = set(empty)
        self.pub = refresh.DirPublisher(tmp_path / "hf")
        self.work = tmp_path / "work"
        self.up = era5t.Upstream("2001-01-31", "2001-02-03", "t0")
        self.revised = revised
        self.builds = []
        self.logs = []

    def builder(self, unit, *a, **k):
        self.builds.append(unit)
        return build.build_month(unit, *a, **k)

    def refresher(self):
        src = lambda: Src(self.up.final_until, self.up.era5t_until, self.revised, const=True, empty=self.empty)
        return refresh.Refresher(dict(products=WANT, workers=1, strategy="normal"), self.pub, lambda: self.up,
                                 src, self.work, self.logs.append, self.builder)

    def run(self, state=None, **kw):
        return self.refresher().run(state, **kw)

    def files(self, prefix=""):
        return self.pub.list(prefix)


def test_refresh_builds_only_on_change_and_is_idempotent(tmp_path):
    r = Run(tmp_path)
    code, st = r.run(None)
    assert code == 0 and st["ok"] and st["upstream"]["era5t_until"] == "2001-02-03"
    assert r.builds == ["2001-02.era5t"] and len(r.pub.commits) == 1
    assert r.files() == ["era5t/STATUS.json", "era5t/manifests/2001/2001-02.json",
                         "era5t/tier0/msl/2001/2001-02.e5c", "era5t/tier0/t2m/2001/2001-02.e5c"]
    assert pack.Pack(str(r.pub.root / "era5t/tier0/t2m/2001/2001-02.e5c")).products == ["era5t"] * 3
    status = json.loads(r.pub.read("era5t/STATUS.json"))
    assert status["months"]["2001-02"]["last_date"] == "2001-02-03" and status["era5t_until"] == "2001-02-03"
    # same upstream: nothing read beyond the attributes, nothing built or committed
    code, st2 = r.run(st)
    assert code == 0 and r.builds == ["2001-02.era5t"] and len(r.pub.commits) == 1
    assert "nothing to do" in r.logs[-1]
    # a backfill (or a lost state file) re-plans, finds the copy current, and does nothing either
    code, _ = r.run(None, backfill=True)
    assert code == 0 and r.builds == ["2001-02.era5t"] and len(r.pub.commits) == 1
    assert any("up to date" in x for x in r.logs)
    # ERA5T advances: the month is rebuilt with its new days and replaced in one commit
    r.up = r.up._replace(era5t_until="2001-02-05", last_updated="t1")
    code, st3 = r.run(st2)
    assert code == 0 and r.builds == ["2001-02.era5t"] * 2 and len(r.pub.commits) == 2
    assert pack.Pack(str(r.pub.root / "era5t/tier0/t2m/2001/2001-02.e5c")).dates[-1] == "2001-02-05"
    msg, added, deleted = r.pub.commits[-1]
    assert deleted == [] and "era5t/manifests/2001/2001-02.json" in added
    # dry run: plans, writes nothing
    r.up = r.up._replace(era5t_until="2001-02-06")
    code, st4 = r.run(st3, dry_run=True)
    assert code == 0 and st4 is None and len(r.pub.commits) == 2 and any("would rebuild" in x for x in r.logs)


def test_promotion_adds_final_and_removes_era5t_in_one_commit(tmp_path):
    r = Run(tmp_path, revised={("t2m", "2001-02-02")})
    _, st = r.run(None)
    t5_files = [f for f in r.files("era5t") if f != "era5t/STATUS.json"]
    assert len(t5_files) == 3
    # final ERA5 reaches the end of February; ERA5T is into March
    r.up = era5t.Upstream("2001-02-28", "2001-03-02", "t2")

    class Broken(refresh.DirPublisher):          # the promotion commit fails: nothing changes
        def commit(self, add, delete, message):
            if message.startswith("Final"):
                raise RuntimeError("hub down")
            return super().commit(add, delete, message)
    good = r.pub
    r.pub = Broken(good.root)
    code, st_bad = r.run(st)
    assert code == 1 and not st_bad["ok"] and st_bad["failed"] == ["2001-02"]
    assert set(t5_files) <= set(r.files("era5t")) and r.files("tier0") == [] and r.files("manifests") == []
    assert r.files("era5t/manifests/2001") == ["era5t/manifests/2001/2001-02.json", "era5t/manifests/2001/2001-03.json"]
    assert sorted(json.loads(r.pub.read("era5t/STATUS.json"))["months"]) == ["2001-02", "2001-03"]
    # next run (state says not ok) retries; March is current already
    r.pub = good
    n0 = len(good.commits)
    code, st2 = r.run(st_bad)
    assert code == 0 and st2["ok"]
    msg, added, deleted = good.commits[-1]
    assert len(good.commits) == n0 + 1 and msg.startswith("Final ERA5 2001-02")
    assert sorted(deleted) == sorted(t5_files)           # every era5t/ file of the month, nothing else
    assert {"tier0/t2m/2001/2001-02.e5c", "tier0/msl/2001/2001-02.e5c", "manifests/2001/2001-02.json"} <= set(added)
    assert not [f for f in r.files("era5t") if "2001-02" in f]
    m = json.loads(good.read("manifests/2001/2001-02.json"))
    rec = m["replaced_provisional"]
    assert rec["days_compared"] == 3 and rec["days_differing"] == 1 and rec["dates_differing"] == ["2001-02-02"]
    assert rec["variables_differing"] == {"t2m": 1} and rec["era5t_days"] == 3 and rec["era5t_files_removed"] == 3
    assert len(pack.Pack(str(good.root / "tier0/t2m/2001/2001-02.e5c")).dates) == 28
    assert "products" not in pack.Pack(str(good.root / "tier0/t2m/2001/2001-02.e5c")).header
    status = json.loads(good.read("era5t/STATUS.json"))
    assert list(status["months"]) == ["2001-03"] and status["final_until"] == "2001-02-28"
    # the reader now finds February final and March provisional
    dataset.clear_caches()
    ds = neve.open_dataset("era5", variables=["t2m"], start="2001-02-27", end="2001-03-02", root=good.root,
                           profile="compact", provisional=True, lazy=False)
    assert list(np.unique(ds["product"].values[:48])) == ["era5"] and set(ds["product"].values[48:]) == {"era5t"}
    # nothing left to do
    builds = list(r.builds)
    assert r.run(None, backfill=True)[0] == 0 and r.builds == builds


def test_promotion_when_final_is_already_published(tmp_path):
    """The final month was built elsewhere (the dispatcher): no build, the record goes into
    its manifest, and era5t/ goes in the same commit."""
    r = Run(tmp_path)
    _, st = r.run(None)
    r.up = era5t.Upstream("2001-02-28", "2001-02-28", "t3")
    src = Src("2001-02-28", const=True)
    m, mp = build.build_month("2001-02", r.pub.root, {"t2m": [0], "msl": [0]}, ["t2m", "msl"], workers=1,
                              source=src, log=quiet)
    n0, builds = len(r.pub.commits), list(r.builds)
    code, _ = r.run(st)
    assert code == 0 and r.builds == builds and len(r.pub.commits) == n0 + 1
    msg, added, deleted = r.pub.commits[-1]
    assert added == ["era5t/STATUS.json", "manifests/2001/2001-02.json"] and len(deleted) == 3
    rec = json.loads(r.pub.read("manifests/2001/2001-02.json"))["replaced_provisional"]
    assert rec["days_differing"] == 0 and rec["days_compared"] == 3
    assert r.files("era5t") == ["era5t/STATUS.json"]


def test_refresh_main_lock_dry_run_and_token(tmp_path, monkeypatch):
    logs = []
    up = era5t.Upstream("2001-01-31", "2001-02-02", "t")
    args = ["--work", str(tmp_path / "w"), "--publish-dir", str(tmp_path / "hf"), "--products", "t2m:0",
            "--workers", "1", "--strategy", "normal"]
    run = lambda extra: refresh.main(args + extra, upstream=lambda: up,
                                     source_factory=lambda: Src("2001-01-31", "2001-02-02", const=True), log=logs.append)
    assert run(["--dry-run"]) == 0
    assert not (tmp_path / "hf").exists() and not (tmp_path / "w/refresh-state.json").exists()
    with refresh.lock(tmp_path / "w/refresh.lock") as got:
        assert got
        assert run([]) == 0 and "holds the lock" in logs[-1]
    assert not (tmp_path / "hf").exists()
    assert run([]) == 0
    st = json.loads((tmp_path / "w/refresh-state.json").read_text())
    assert st["ok"] and st["upstream"]["era5t_until"] == "2001-02-02"
    assert (tmp_path / "hf/era5t/tier0/t2m/2001/2001-02.e5c").exists()
    # Hugging Face without a token: refused unless it is a dry run; the token is never logged
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert refresh.main(["--work", str(tmp_path / "w2")], upstream=lambda: up, log=logs.append) == 2
    (tmp_path / "tok").write_text("hf_secret_value\n")
    assert refresh.read_token(str(tmp_path / "tok")) == "hf_secret_value"
    assert not any("hf_secret_value" in x for x in logs)


def test_complete_until_stops_before_an_empty_day():
    up = era5t.Upstream("2001-01-31", "2001-02-07")
    assert era5t.complete_until(up, Src(empty={"2001-02-06"}), "2001-02-01") == (up._replace(era5t_until="2001-02-05"), "2001-02-06")
    assert era5t.complete_until(up, Src(), "2001-02-01") == (up, None)
    assert era5t.complete_until(up, Src(empty={"2001-02-01"}), "2001-02-01")[0].era5t_until == "2001-01-31"
    assert era5t.complete_until(up, object(), "2001-02-01") == (up, None)         # no has_day: trusted


def test_refresh_publishes_to_the_day_before_an_upstream_hole(tmp_path):
    r = Run(tmp_path, empty={"2001-02-03"})              # upstream lists 02-03 but it holds nothing
    code, st = r.run(None)
    assert code == 0 and not st["ok"] and st["held_back"] == "2001-02-03"
    assert st["upstream"]["era5t_until"] == "2001-02-03"   # what upstream said, so the next run re-checks
    assert pack.Pack(str(r.pub.root / "era5t/tier0/t2m/2001/2001-02.e5c")).dates[-1] == "2001-02-02"
    assert any("holds no values yet" in x for x in r.logs)
    # same hole next hour: re-checked, nothing rebuilt or committed
    code, st2 = r.run(st)
    assert code == 0 and r.builds == ["2001-02.era5t"] and len(r.pub.commits) == 1 and not st2["ok"]
    # upstream fills the day: the month is rebuilt to 02-03 and the state is ok again
    r.empty.clear()
    code, st3 = r.run(st2)
    assert code == 0 and st3["ok"] and r.builds == ["2001-02.era5t"] * 2
    assert pack.Pack(str(r.pub.root / "era5t/tier0/t2m/2001/2001-02.e5c")).dates[-1] == "2001-02-03"
