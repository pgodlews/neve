"""Month pack, encode_day, dispatcher protocol (no network to ARCO needed)."""
import hashlib, json, pathlib, sys, threading, time, types
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import pack, build, dispatch, worker


def field(T=2, seed=0):
    r = np.random.default_rng(seed)
    y = np.linspace(0, 3, pack.NY)[:, None]; x = np.linspace(0, 6, pack.NX)[None, :]
    base = 270 + 20 * np.cos(y) + 5 * np.sin(x)
    return np.stack([base + t * 0.3 + r.normal(0, 0.2, base.shape) for t in range(T)]).astype(np.float32)


def test_encode_day_and_pack_roundtrip(tmp_path):
    x = field()
    x[:, 300:320, 100:140] = np.nan                      # a missing patch
    res = build.encode_day("t2m", x, (2,))
    r = res[2]
    assert r["max_err_over_eb"] <= 1.0
    p = tmp_path / "m.e5c"
    pack.write(p, dict(var="t2m", tier=2, eb=0.1, hours_per_day=2, dates=["2000-01-01", "2000-01-02"]),
               [r["blobs"], r["blobs"]])
    P = pack.Pack(str(p))
    assert P.header["n_days"] == 2 and P.index.shape == (256, 2, 3) and P.verify() == 512
    full, lat, lon = P.read(days=[1])
    assert np.array_equal(np.isnan(full), np.isnan(x))
    m = ~np.isnan(x)
    assert np.abs(full[m].astype(np.float64) - x[m]).max() <= 0.1
    assert hashlib.sha256(np.ascontiguousarray(full, "<f4").tobytes()).hexdigest() == r["decoded_sha256"]


def test_pack_box_and_wrap(tmp_path):
    x = field(seed=1)
    r = build.encode_day("t2m", x, (2,))[2]
    p = tmp_path / "m.e5c"; pack.write(p, dict(var="t2m", tier=2, hours_per_day=2, dates=["2000-01-01"]), [r["blobs"]])
    P = pack.Pack(str(p))
    full, _, _ = P.read()
    a, lat, lon = P.read(lat=(49.5, 61), lon=(350, 10))   # wraps across 0 deg
    assert lon[0] == 350 and lon[-1] == 10 and len(lon) == 81
    yi = np.flatnonzero((pack.LAT >= 49.5) & (pack.LAT <= 61))
    xi = np.concatenate([np.arange(1400, 1440), np.arange(0, 41)])
    assert np.array_equal(a, full[:, yi][:, :, xi], equal_nan=True)
    for full_turn in ((0, 360), (-180, 180)):
        g, _, lon = P.read(lon=full_turn)
        assert len(lon) == 1440 and np.array_equal(g, full, equal_nan=True)
    b, lat, _ = P.read(lat=(-90, -89.5), lon=(0, 0))      # south pole row, one column
    assert b.shape[1:] == (3, 1) and lat[-1] == -90


def _pack2(tmp_path, seed=3):
    x = field(seed=seed)
    r = build.encode_day("t2m", x, (2,))[2]
    p = tmp_path / "m.e5c"
    pack.write(p, dict(var="t2m", tier=2, hours_per_day=2, dates=["2000-01-01", "2000-01-02"]),
               [r["blobs"], build.encode_day("t2m", x + 1, (2,))[2]["blobs"]])
    return p, r


def test_pack_rejects_partial_days_and_wrong_counts(tmp_path):
    p, r = _pack2(tmp_path)
    with pytest.raises(ValueError, match="shape"):           # 2-hour blobs in a 24-hour pack
        pack.write(tmp_path / "x.e5c", dict(var="t2m", tier=2, dates=["2000-01-01"]), [r["blobs"]])
    with pytest.raises(ValueError, match="tiles"):
        pack.write(tmp_path / "x.e5c", dict(var="t2m", tier=2, hours_per_day=2, dates=["d"]), [r["blobs"][:-1]])
    with pytest.raises(ValueError, match="dates"):
        pack.write(tmp_path / "x.e5c", dict(var="t2m", tier=2, hours_per_day=2, dates=[]), [r["blobs"]])
    assert not (tmp_path / "x.e5c").exists() and not (tmp_path / "x.e5c.tmp").exists()


def test_pack_detects_swapped_blob_and_tampering(tmp_path):
    import struct
    p, _ = _pack2(tmp_path)
    raw = bytearray(p.read_bytes())
    P = pack.Pack(str(p))
    hl = struct.unpack("<I", raw[6:10])[0]
    i0 = 42 + hl
    # swap tile 0's two days in the data area, keep the index: the digest must catch it
    (o0, n0, _), (o1, n1, _) = P.index[0, 0], P.index[0, 1]
    d0 = P.data0
    a, b = bytes(raw[d0 + o0:d0 + o0 + n0]), bytes(raw[d0 + o1:d0 + o1 + n1])
    sw = bytearray(raw); sw[d0 + o0:d0 + o0 + n1 + n0] = b + a
    q = tmp_path / "swap.e5c"; q.write_bytes(bytes(sw))
    # (lengths differ, so rebuild the index too, but keep the original digests)
    idx = P.index.copy(); idx[0, 0, :2] = (o0, n1); idx[0, 1, :2] = (o0 + n1, n0)
    sw[i0:i0 + idx.nbytes] = idx.astype("<i8").tobytes()
    q.write_bytes(bytes(sw))
    with pytest.raises(ValueError, match="checksum"):          # index changed: preamble hash
        pack.Pack(str(q))
    import hashlib
    hb = bytes(sw[42:42 + hl]); sw[10:42] = hashlib.sha256(hb + idx.astype("<i8").tobytes()).digest()
    q.write_bytes(bytes(sw))
    Q = pack.Pack(str(q))                                      # header re-signed: digest still catches it
    with pytest.raises(ValueError, match="digest"):
        Q.tile(0, 0)
    with pytest.raises(ValueError, match="digest"):
        Q.verify()
    tr = tmp_path / "trunc.e5c"; tr.write_bytes(bytes(raw[:-5]))
    with pytest.raises(ValueError):
        pack.Pack(str(tr)).verify()


def test_pack_month_series_is_one_read(tmp_path):
    # the fsspec read path (URLs; a local file with the Rust backend is read in Rust)
    p, _ = _pack2(tmp_path)
    opened = [pack.Pack(str(p), backend="numba")]
    if pack._backend.neve_rs() is not None:
        opened.append(pack.Pack("file://" + str(p), backend="rust"))
    for P in opened:
        calls = []
        orig = P._read
        P._read = lambda o, n: (calls.append((o, n)), orig(o, n))[1]
        a, _, _ = P.read(lat=(51, 51.5), lon=(359.5, 359.75))     # inside one tile
        assert len(calls) == 1 and a.shape == (4, 3, 2)


def test_encode_day_is_deterministic():
    x = field(seed=2)
    a = build.encode_day("u10", x, (2,))[2]
    b = build.encode_day("u10", x, (2,))[2]
    assert a["encoded_sha256"] == b["encoded_sha256"] and a["decoded_sha256"] == b["decoded_sha256"]


@pytest.fixture
def server(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-03", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    c = dispatch.db(st); c.execute("update units set copies_needed=2 where unit='2000-02'")
    toks = {}
    for lab in ("a", "b", "c"):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dispatch.cmd_token(types.SimpleNamespace(state=str(st), label=lab))
        toks[lab] = buf.getvalue().strip()
    S = dispatch.State(str(st), lease=2)
    srv = dispatch.ThreadingHTTPServer(("127.0.0.1", 0), dispatch.make_handler(S))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield url, toks, st
    srv.shutdown()


def fake_manifest(unit, tmp, content="x", days=None):
    """A manifest of a t2m tier-2 build of the unit's month (every day, or `days`)."""
    from neve import products
    f = tmp / f"tier2/t2m/{unit[:4]}/{unit}.e5c"; f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"pack-" + unit.encode())
    dates = products.month_dates(unit)[:days]
    m = dict(unit=unit, format=products.FORMAT, content_sha256=content,
             files=[dict(path=f"tier2/t2m/{unit[:4]}/{unit}.e5c", sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                         bytes=f.stat().st_size)],
             days=[dict(var="t2m", tier=2, date=d) for d in dates], seconds=1.0)
    mp = tmp / f"manifests/{unit[:4]}/{unit}.json"; mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(m))
    return m, f, mp


def finish(cl, job, tmp, content="x"):
    unit = job["unit"]
    m, f, mp = fake_manifest(unit, tmp, content)
    if job["upload"]:
        cl.put_file(unit, m["files"][0]["path"], f)
        cl.put_file(unit, f"manifests/{unit[:4]}/{unit}.json", mp)
    return cl.post("/complete", {"unit": unit, "manifest": m})


def test_dispatcher_flow(server, tmp_path):
    url, toks, st = server
    A, B = worker.Client(url, toks["a"]), worker.Client(url, toks["b"])
    assert worker.Client(url, "nope").post("/claim", {})[0] == 401
    done = set()
    for _ in range(3):
        code, job = A.post("/claim", {})
        assert code == 200 and job["upload"]
        assert finish(A, job, tmp_path / "a")[0] == 200
        done.add(job["unit"])
    assert done == {"2000-01", "2000-02", "2000-03"}
    assert A.post("/claim", {})[0] == 204                 # A never gets a second copy of its own unit
    code, job = B.post("/claim", {})                      # cross-check copy of 2000-02
    assert code == 200 and job["unit"] == "2000-02" and not job["upload"]
    assert finish(B, job, tmp_path / "b")[0] == 200
    s = dispatch.status(dispatch.db(st))
    assert s.get("done") == 3 and not s["conflicts"]
    assert (st / "staging/2000-02/tier2/t2m/2000/2000-02.e5c").exists()


def test_conflict_lease_expiry_and_bad_paths(server, tmp_path):
    url, toks, st = server
    A, B, C = (worker.Client(url, toks[k]) for k in "abc")
    # lease expiry: A claims and goes silent; after 2 s B gets the same unit
    code, ja = A.post("/claim", {}); assert ja["unit"] == "2000-01"
    time.sleep(2.2)
    code, jb = B.post("/claim", {}); assert jb["unit"] == "2000-01" and jb["upload"]
    with pytest.raises(RuntimeError, match="no lease"):      # A's late upload is refused
        finish(A, ja, tmp_path / "a")
    m, _, _ = fake_manifest("2000-01", tmp_path / "a")
    assert A.post("/complete", {"unit": "2000-01", "manifest": m})[0] == 409
    assert finish(B, jb, tmp_path / "b")[0] == 200
    # cross-check mismatch -> conflict
    for cl, lab in ((A, "a2"), (C, "c2")):
        code, j = cl.post("/claim", {})
        while j["unit"] != "2000-02":
            finish(cl, j, tmp_path / lab); code, j = cl.post("/claim", {})
        finish(cl, j, tmp_path / lab, content=lab)
    s = dispatch.status(dispatch.db(st))
    assert "2000-02" in s["conflicts"]
    # path traversal and foreign paths are refused
    code, j = C.post("/claim", {})
    for bad in ("../../x", "tier2/t2m/2000/1999-01.e5c", "tier2/t2m/2000/../../etc.e5c"):
        code, r = C._req("PUT", f"/files/2000-03/{bad}", data=b"x", headers={"X-SHA256": "0", "Content-Length": "1"})
        assert code == 400


def test_lon_index_edge_cases():
    for full in ((0, 360), (-180, 180), (180, -180), (10, 370)):
        assert len(pack.lon_index(full)) == 1440
    assert len(pack.lon_index((0, 0))) == 1
    w = pack.lon_index((350, 10))
    assert len(w) == 81 and pack.LON[w[0]] == 350 and pack.LON[w[-1]] == 10
    assert len(pack.lon_index((-10, 10))) == 81


def test_read_no_days(tmp_path):
    p, _ = _pack2(tmp_path)
    a, _, _ = pack.Pack(str(p)).read(days=[])
    assert a.shape[0] == 0



def test_profiles():
    from neve.tiers import PROFILES, TIERS, profile_tiers
    for name, prof in PROFILES.items():
        assert set(prof) == set(TIERS), name
        assert prof["tp"] >= 2, f"{name}: rain coarser than tier 2 is not published"
    want = profile_tiers(["compact", "standard", "fine"])
    assert want["tp"] == [2, 4] and want["t2m"] == [0, 2, 4]


def test_rain_goes_through_wetdry(tmp_path):
    from neve import build, wetdry
    rng = np.random.default_rng(5)
    x = rng.gamma(0.3, 2e-4, (24, 721, 1440)).astype("f4")
    x[rng.random(x.shape) < 0.4] = 0
    r = build.encode_day("tp", x, (2,))[2]
    assert all(b[:4] == wetdry.MAGIC for b in r["blobs"])
    p = tmp_path / "tp.e5c"
    pack.write(p, dict(var="tp", tier=2, dates=["2000-01-01"]), [r["blobs"]])
    y, _, _ = pack.Pack(str(p)).read()
    y = y[0] if y.ndim == 4 else y
    dry = x <= build.DRY_BELOW                  # 1e-8 m: ERA5's packing offsets are dry
    assert (y[dry] == 0).all() and (y[~dry] > 0).all()
    assert (np.abs(y.astype(np.float64) - x) <= 1e-4).all()



def test_disk_guard_holds_primary_copies(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-02", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    full = dispatch.State(str(st), lease=60, min_free_gb=1e9)        # never enough space
    assert full.claim("w1") is None
    ok = dispatch.State(str(st), lease=60, min_free_gb=0.001, unit_gb=0.001)
    assert ok.claim("w1")["upload"] is True


def test_worker_sends_while_next_builds(server, tmp_path, monkeypatch):
    """The worker loop: a month's send overlaps the next build, and every unit ends done."""
    url, toks, st = server
    events = []

    def fake_build(unit, out, tiers, vars_, days, workers, label, log=None, **kw):
        events.append(("build", unit, time.time()))
        time.sleep(0.3)
        m, _, mp = fake_manifest(unit, pathlib.Path(out))
        m["seconds"] = 0.3
        mp.write_text(json.dumps(m))            # the manifest file is what was sent
        return m, mp

    slow_put = worker.Client.put_file
    def put(self, unit, rel, path):
        events.append(("send", unit, time.time())); time.sleep(0.4)
        return slow_put(self, unit, rel, path)

    monkeypatch.setattr(build, "build_month", fake_build)
    monkeypatch.setattr(worker.Client, "put_file", put)
    monkeypatch.setenv("NEVE_TOKEN", toks["a"])
    monkeypatch.setattr(sys, "argv", ["worker", url, str(tmp_path / "w"), "--label", "a"])
    worker.main()
    s = dispatch.status(dispatch.db(st))
    assert s.get("done") == 2 and not s["failed"]          # 2000-02 still needs b's cross-check
    builds = [t for k, u, t in events if k == "build"]
    sends = [(u, t) for k, u, t in events if k == "send"]
    # the second month started building before the first month's files had all been sent
    first_unit = sends[0][0]
    last_send_of_first = max(t for u, t in sends if u == first_unit)
    assert builds[1] < last_send_of_first
    assert not any((tmp_path / "w").iterdir())              # scratch emptied


def test_addon_pass_held_then_after_main(tmp_path):
    st = tmp_path / "state"
    dispatch.cmd_init(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-02", tiers="2",
                                            vars="t2m", verify=0.0, seed=1))
    dispatch.cmd_add(types.SimpleNamespace(state=str(st), start="2000-01", end="2000-02", vars="tcc",
                                           suffix="tcc", tiers="2", profiles="standard,fine",
                                           verify=0.0, seed=2, hold=True))
    S = dispatch.State(str(st), lease=60)
    got = [S.claim(w) for w in ("a", "b", "c")]
    assert [g["unit"] for g in got[:2]] == ["2000-01", "2000-02"] and got[2] is None   # held: not given
    assert got[0]["config"]["vars"] == ["t2m"]
    dispatch.cmd_release(types.SimpleNamespace(state=str(st), suffix="tcc"))
    j = S.claim("c")
    assert j["unit"] == "2000-01.tcc" and j["config"]["vars"] == ["tcc"]
    assert j["config"]["tiers"] == {"tcc": [2, 4]}
    # a fresh main unit still goes first, ahead of add-on units
    dispatch.db(st).execute("insert into units(unit) values ('2000-03')")
    assert S.claim("d")["unit"] == "2000-03"


def test_build_month_addon_manifest_name(tmp_path, monkeypatch):
    class Src:
        final_until = t5_until = np.datetime64("2100-01-01")
        def day(self, var, date):
            rng = np.random.default_rng(0)
            return np.clip(rng.random((24, pack.NY, pack.NX)), 0, 1).astype(np.float32) * 0 + 0.5
        def product(self, date):
            return "era5"
    monkeypatch.setattr(build, "Source", Src)
    m, mp = build.build_month("2000-01.tcc", tmp_path, {"tcc": [0]}, ["tcc"], days=1, workers=1)
    assert m["unit"] == "2000-01.tcc"
    assert mp == tmp_path / "manifests/2000/2000-01.tcc.json" and mp.exists()
    assert [f["path"] for f in m["files"]] == ["tier0/tcc/2000/2000-01.e5c"]


def test_disk_guard_counts_bytes_already_staged(tmp_path):
    """The guard reserves for a staging unit only the bytes that have not arrived yet."""
    d = tmp_path / "staging" / "2000-01"; d.mkdir(parents=True)
    (d / "f.bin").write_bytes(b"x" * 900)
    assert dispatch._tree_bytes(d) == 900
    assert dispatch._tree_bytes(tmp_path / "staging" / "missing") == 0


def test_send_retries_through_a_connection_drop(tmp_path):
    from neve import worker
    calls = []
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("upload x: HTTP 0 {'error': 'URLError'}")
        return "ok"
    assert worker._retry(flaky, "x", lambda m: None, wait=0) == "ok" and len(calls) == 3
    import pytest
    with pytest.raises(RuntimeError, match="HTTP 409"):
        worker._retry(lambda: (_ for _ in ()).throw(RuntimeError("complete: HTTP 409 {}")), "x", lambda m: None, wait=0)
