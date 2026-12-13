"""neve-mcp (src/neve/mcp): offline, on small local month packs (2 hours a day).

The conftest fixture `neve_root` holds t2m, msl, sst and tp for 2020-01-30 .. 2020-02-02;
`clim_root` below adds t2m for the same January days in 2018 and 2019 with known
offsets, for the climatology and anomaly tools. One test talks MCP over stdio to a
real `neve-mcp` subprocess."""
import asyncio
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
pytest.importorskip("matplotlib")
import neve
from neve import build, pack
from neve.mcp import data, meter
from neve.tiers import PROFILES, TIERS

H = 2
EB_T2M = TIERS["t2m"][PROFILES["standard"]["t2m"]]
EB_MSL = TIERS["msl"][PROFILES["standard"]["msl"]]


@pytest.fixture(autouse=True)
def _dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("NEVE_MCP_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("NEVE_MCP_CACHE", str(tmp_path / "cache"))


def flat_field(value, seed):
    r = np.random.default_rng(seed)
    y = np.linspace(0, 3, pack.NY)[:, None]
    return (value + 2 * np.cos(y) + r.normal(0, 0.05, (H, pack.NY, pack.NX))).astype(np.float32)


@pytest.fixture(scope="module")
def clim_root(tmp_path_factory):
    """t2m on 30-31 Jan of 2018, 2019, 2020 at 270, 272 and 280 K (+ small noise)."""
    root = tmp_path_factory.mktemp("clim")
    tier = PROFILES["standard"]["t2m"]
    truth = {}
    for k, (y, base) in enumerate(((2018, 270.0), (2019, 272.0), (2020, 280.0))):
        dates = [f"{y}-01-30", f"{y}-01-31"]
        blobs = []
        for d, date in enumerate(dates):
            x = flat_field(base, 10 * k + d)
            truth[date] = x
            blobs.append(build.encode_day("t2m", x, (tier,))[tier]["blobs"])
        p = root / f"tier{tier}/t2m/{y}/{y}-01.e5c"
        p.parent.mkdir(parents=True, exist_ok=True)
        pack.write(p, dict(var="t2m", tier=tier, eb=TIERS["t2m"][tier], hours_per_day=H, dates=dates), blobs)
    return root, truth


# ---------------------------------------------------------------- pure helpers

def test_bbox_point_and_lons():
    assert data.parse_bbox([-98, 18, -72, 38]) == (18, 38, -98, -72)
    with pytest.raises(ValueError):
        data.parse_bbox([0, 10, 10, 5])
    with pytest.raises(ValueError):
        data.parse_bbox([0, -80, 359, 80])                    # too big
    assert data.nearest(48.86, 2.35) == (48.75, 2.25)
    assert data.nearest(48.9, -0.1) == (49.0, 0.0) and data.nearest(0, -0.2) == (0.0, 359.75)
    xs = data.plot_lons(np.array([262.0, 300.0, 0.0, 10.0]), -98)
    assert list(xs) == [-98.0, -60.0, 0.0, 10.0]
    assert data.lon180(359.75) == -0.25


def test_step_times():
    s, e = data.hour_range("2020-01-30", "2020-02-02")
    assert len(data.step_times(s, e, "hourly")) == 96
    assert len(data.step_times(s, e, "6h")) == 16
    d = data.step_times(s, e, "daily", hour=12)
    assert [str(t)[:13] for t, _ in d] == ["2020-01-30 12", "2020-01-31 12", "2020-02-01 12", "2020-02-02 12"]
    dm = data.step_times(s, e, "daily_mean")
    assert len(dm) == 4 and all(len(h) == 24 for _, h in dm)
    m = data.step_times(*data.hour_range("2020-01-01", "2020-03-31"), "monthly", day_stride=5)
    assert [str(t)[:7] for t, _ in m] == ["2020-01", "2020-02", "2020-03"]
    assert sorted({h.day for h in m[0][1]}) == [1, 6, 11, 16, 21, 26, 31]
    with pytest.raises(ValueError):
        data.step_times(s, e, "weekly")


def test_years_months_and_shift():
    assert data.parse_years("1979-1982") == [1979, 1980, 1981, 1982]
    assert data.parse_years([1979, 2002])[-1] == 2002 and len(data.parse_years([1979, 2002])) == 24
    assert data.month_ranges(["1979-01", "1979-02", "1979-03", "1980-05", "1980-07"]) == \
        ["1979-01..1979-03", "1980-05", "1980-07"]
    assert data.shift_years(pd.Timestamp("2004-02-29T06"), -1) == pd.Timestamp("2003-02-28T06")


def test_variables_bounds_and_unpublished(clim_root):
    # what is published comes from the tree itself (here: t2m at its standard tier only)
    root, _ = clim_root
    assert data.short_name("2m_temperature") == "t2m" and data.short_name("wind100") == "ws100"
    assert data.bound("t2m", "standard") == EB_T2M
    assert data.bound("ws100", "standard") == pytest.approx(np.hypot(0.1, 0.1))
    data.check_published("t2m", "standard", root)
    with pytest.raises(ValueError, match="not published"):
        data.check_published("tp", "standard", root)
    with pytest.raises(ValueError, match="not published"):
        data.check_published("t2m", "compact", root)
    rows = {r["var"]: r for r in data.variable_table(data.available(root))}
    assert rows["sp"]["published"] is False and rows["msl"]["display_units"] == "hPa"
    assert rows["t2m"]["published"] is True and rows["t2m"]["published_in"] == ["standard"]


def test_track_follows_the_storm_not_a_heat_low():
    lats = np.arange(40, 10, -0.25)
    xs = np.arange(260, 290, 0.25)
    LA, LO = np.meshgrid(lats, xs, indexing="ij")
    T = 24
    msl = np.full((T, len(lats), len(xs)), 101300.0)
    for k in range(T):                                   # storm moving NW, deepening
        clat, clon = 20 + 0.25 * k, 285 - 0.5 * k
        msl[k] -= (1000 + 100 * k) * np.exp(-((LA - clat) ** 2 + (LO - clon) ** 2) / 2)
        msl[k] -= 1200 * np.exp(-((LA - 35) ** 2 + (LO - 262) ** 2) / 4)   # stationary heat low
    rows = data.track(msl, None, pd.date_range("2005-08-25", periods=T, freq="h"), lats, xs)
    assert all(abs(r["lat"] - (20 + 0.25 * k)) <= 0.5 for k, r in enumerate(rows))
    assert all(abs(r["lon"] - data.lon180(285 - 0.5 * k)) <= 0.5 for k, r in enumerate(rows))


# ---------------------------------------------------------------- reader changes

def test_open_dataset_times_reads_only_those_days(neve_root):
    root, truth = neve_root
    want = ["2020-01-31T12", "2020-02-02T00"]
    ds = neve.open_dataset("era5", variables=["t2m"], times=want, lat=(40, 50), lon=(0, 10),
                           root=root, lazy=False)
    assert [str(t)[:13] for t in ds.time.values] == ["2020-01-31T12", "2020-02-02T00"]
    yi = np.flatnonzero((pack.LAT >= 40) & (pack.LAT <= 50)); xi = pack.lon_index((0, 10))
    got = ds["2m_temperature"].values
    for k, (date, h) in enumerate((("2020-01-31", 1), ("2020-02-02", 0))):
        ref = truth[("t2m", date)][h][np.ix_(yi, xi)]
        ok = np.isfinite(ref)
        assert np.max(np.abs(got[k][ok] - ref[ok])) <= EB_T2M * (1 + 1e-6)
    with pytest.raises(ValueError, match="no hour"):
        neve.open_dataset("era5", variables=["t2m"], times=["2020-01-31T05"], root=root, lazy=False)


def test_pack_reads_without_readahead(neve_root):
    root, _ = neve_root
    p = pack.Pack(str(root / f"tier{PROFILES['standard']['msl']}/msl/2020/2020-01.e5c"))
    assert type(getattr(p.f, "cache", None)).__name__ in ("BaseCache", "NoneType")


def test_read_groups_daily_mean_matches_truth(neve_root):
    root, truth = neve_root
    s, e = data.hour_range("2020-01-30", "2020-02-02")
    groups = data.step_times(s, e, "daily_mean")
    stack, labels, lats, lons = data.read_groups("msl", "standard", groups, (50, 52), (0, 3), root)
    assert stack.shape[0] == 4
    yi = np.flatnonzero((pack.LAT >= 50) & (pack.LAT <= 52)); xi = pack.lon_index((0, 3))
    for k, d in enumerate(["2020-01-30", "2020-01-31", "2020-02-01", "2020-02-02"]):
        ref = truth[("msl", d)][:, yi][:, :, xi].mean(axis=0)
        assert np.max(np.abs(stack[k] - ref)) <= EB_MSL * (1 + 1e-6)


def test_meter_counts_wire_bytes():
    httpx2 = pytest.importorskip("httpx2")
    from huggingface_hub.utils import _http
    meter.install()
    client = _http.get_session()
    class Body(httpx2.SyncByteStream):                       # streamed, like a real response
        def __iter__(self):
            yield b"x" * 1000
            yield b"x" * 234

    client._transport = httpx2.MockTransport(lambda req: httpx2.Response(206, stream=Body()))
    with meter.Meter() as m:
        r = client.get("https://huggingface.co/datasets/x/resolve/main/f", headers={"range": "bytes=0-1233"})
        assert len(r.content) == 1234
    c = m.cost()
    assert c["bytes_fetched"] == 1234 and c["requests"] == 1
    _http.close_session()


# ---------------------------------------------------------------- tools (no MCP transport)

@pytest.fixture
def local(monkeypatch, neve_root):
    monkeypatch.setenv("NEVE_ROOT", str(neve_root[0]))
    from neve.mcp import server
    return server, neve_root[1]


def _body(res):
    return json.loads(res[0])


def test_timeseries_tool(local):
    server, truth = local
    res = server.timeseries("t2m", 52.2, 21.0, "2020-01-30", "2020-02-02", step="12h")
    b = _body(res)
    assert b["grid_point"] == {"lat": 52.25, "lon": 21.0} and len(b["values"]) == 8
    i, j = int(round((90 - 52.25) * 4)), int(21.0 * 4)
    ref = np.concatenate([truth[("t2m", d)][:, i, j] for d in
                          ["2020-01-30", "2020-01-31", "2020-02-01", "2020-02-02"]])
    got = np.array([r["value"] for r in b["values"]])
    assert np.max(np.abs(got - ref)) <= EB_T2M + 1e-4
    assert b["cost"]["bytes_fetched"] == 0                       # local files, no HTTP
    assert "wall_s" in b["cost"] and "decode_s_summed" in b["cost"] and "not observations" in b["limits"]
    assert res[1].mime_type == "image/png" if hasattr(res[1], "mime_type") else True
    assert all(pathlib.Path(f).exists() for f in b["files"])


def test_region_series_matches_the_box(local):
    server, truth = local
    bbox = [20.0, 50.0, 22.0, 54.0]
    b = _body(server.region_series("t2m", bbox, "2020-01-30T00", "2020-01-30T12", step="12h"))
    assert b["step"] == "12h" and len(b["values"]) == 2 and "area-weighted" in b["summary"]
    lat, lon = (50.0, 54.0), data.box_lon(20.0, 22.0)
    yi = np.flatnonzero((pack.LAT >= lat[0]) & (pack.LAT <= lat[1]))
    sl = truth[("t2m", "2020-01-30")][np.ix_(np.arange(H), yi, pack.lon_index(lon))]
    assert np.isfinite(sl).all()
    means = data.area_mean(sl, pack.LAT[yi])
    for row, field, mean in zip(b["values"], sl, means):
        assert row["mean"] == pytest.approx(float(mean), abs=EB_T2M + 1e-3)
        assert row["min"] == pytest.approx(float(np.min(field)), abs=EB_T2M + 1e-3)
        assert row["max"] == pytest.approx(float(np.max(field)), abs=EB_T2M + 1e-3)
    assert all(pathlib.Path(f).exists() for f in b["files"])
    day = _body(server.region_series("t2m", bbox, "2020-01-30T00", "2020-01-30T12", step="daily_mean"))
    assert len(day["values"]) == 1
    avg = np.mean(sl, axis=0)
    assert day["values"][0]["mean"] == pytest.approx(float(data.area_mean(avg, pack.LAT[yi])), abs=EB_T2M + 1e-3)
    assert day["values"][0]["min"] == pytest.approx(float(np.min(avg)), abs=EB_T2M + 1e-3)
    with pytest.raises(ValueError, match="0.5"):
        server.region_series("t2m", [2.2, 48.7, 2.3, 48.8], "2020-01-30T00", "2020-01-30T01")


def test_filmstrip_keeps_the_extreme_frame():
    from neve.mcp.render import filmstrip_indices
    even = filmstrip_indices(7, n=6)
    assert list(even) == [0, 1, 2, 4, 5, 6]          # index 3 falls between samples
    kept = filmstrip_indices(7, n=6, keep=(3,))
    assert kept[0] == 0 and kept[-1] == 6 and 3 in kept and len(kept) == 6
    both = filmstrip_indices(20, n=6, keep=(7, 13))
    assert set(both) >= {0, 7, 13, 19} and len(both) == 6
    assert list(filmstrip_indices(4, n=6)) == [0, 1, 2, 3]


def test_field_map_reduces_a_period(local):
    server, truth = local
    bbox = [20.0, 50.0, 22.0, 54.0]
    lat, lon = (50.0, 54.0), data.box_lon(20.0, 22.0)
    yi = np.flatnonzero((pack.LAT >= lat[0]) & (pack.LAT <= lat[1]))
    xi = pack.lon_index(lon)
    sl = np.concatenate([truth[("t2m", d)][np.ix_(np.arange(H), yi, xi)]
                         for d in ("2020-01-31", "2020-02-01")], axis=0)
    assert sl.shape[0] == 4 and np.isfinite(sl).all()
    lats = pack.LAT[yi]
    _, conv, _ = data.display("t2m")

    def check(reduce, field):
        b = _body(server.field_map("t2m", "2020-01-31T00", bbox, end="2020-02-01T12", reduce=reduce))
        assert b["reduce"] == reduce and b["end"].startswith("2020-02-01") and ".." in b["min"]["time"]
        tol = EB_T2M + 0.02
        assert float(b["mean"].split()[0]) == pytest.approx(float(conv(data.area_mean(field, lats))), abs=tol)
        assert float(b["min"]["value"].split()[0]) == pytest.approx(float(conv(np.min(field))), abs=tol)
        assert float(b["max"]["value"].split()[0]) == pytest.approx(float(conv(np.max(field))), abs=tol)

    check("mean", np.mean(sl, axis=0))
    check("max", np.max(sl, axis=0))
    check("min", np.min(sl, axis=0))
    with pytest.raises(ValueError, match="end"):
        server.field_map("t2m", "2020-01-31T00", bbox, reduce="max")
    one = _body(server.field_map("t2m", "2020-01-31T00", bbox))
    assert "reduce" not in one and one["time"] == "2020-01-31 00:00"


def test_field_map_and_animate(local):
    server, _ = local
    b = _body(server.field_map("msl", "2020-01-31T12", [-10, 40, 10, 60]))
    assert b["grid"] == [81, 81] and "hPa" in b["min"]["value"]
    res = server.animate("msl", "2020-01-30", "2020-02-02", [-10, 40, 10, 60], step="daily", hour=12)
    b = _body(res)
    assert b["frames"] == 4 and pathlib.Path(b["file"]).suffix == ".gif" and pathlib.Path(b["file"]).stat().st_size > 0
    with pytest.raises(ValueError, match="max_frames"):
        server.animate("msl", "2020-01-30", "2020-02-02", [-10, 40, 10, 60], step="hourly", max_frames=10)
    with pytest.raises(ValueError, match="not published"):        # sp is not in this tree
        server.field_map("sp", "2020-01-31T12", [-10, 40, 10, 60])
    b = _body(server.field_map("tp", "2020-01-31T12", [-10, 40, 10, 60]))   # tp is: it works
    assert b["grid"] == [81, 81]


@pytest.fixture(scope="module")
def storm_root(tmp_path_factory):
    """msl with a low moving east along 50 N (2 days x 2 hours) and i10fg strongest at it."""
    root = tmp_path_factory.mktemp("storm")
    LA, LO = np.meshgrid(pack.LAT, pack.LON, indexing="ij")
    for v in ("msl", "i10fg"):
        tier = PROFILES["standard"][v]
        dates, blobs = ["2020-01-30", "2020-01-31"], []
        for d in range(2):
            x = np.empty((H, pack.NY, pack.NX), np.float32)
            for h in range(H):
                k = 2 * d + h
                bump = np.exp(-((LA - 50) ** 2 + (LO - (2 + 2 * k)) ** 2) / 3)
                x[h] = 101000 - 4000 * bump if v == "msl" else 5 + 30 * bump
            blobs.append(build.encode_day(v, x, (tier,))[tier]["blobs"])
        p = root / f"tier{tier}/{v}/2020/2020-01.e5c"
        p.parent.mkdir(parents=True, exist_ok=True)
        pack.write(p, dict(var=v, tier=tier, eb=TIERS[v][tier], hours_per_day=H, dates=dates), blobs)
    return root


def test_storm_track_tool(monkeypatch, storm_root):
    monkeypatch.setenv("NEVE_ROOT", str(storm_root))
    from neve.mcp import server
    b = _body(server.storm_track("2020-01-30", "2020-01-31", [-10, 40, 20, 60]))
    got = [(r["lat"], r["lon"]) for r in b["track"]]
    assert got == [(50.0, 2.0), (50.0, 4.0), (50.0, 6.0), (50.0, 8.0)]       # the four real hours
    assert b["deepest"]["msl_hpa"] == pytest.approx(970.0, abs=0.1)
    assert b["max_gust"]["max_gust_ms"] == pytest.approx(35.0, abs=0.2)
    assert "under-resolves" in b["summary"]


def test_climatology_and_anomaly(monkeypatch, clim_root):
    root, truth = clim_root
    monkeypatch.setenv("NEVE_ROOT", str(root))
    from neve.mcp import server
    b = _body(server.anomaly("t2m", "2020-01-30", "2020-01-31", "2018-2019", lat=10.0, lon=30.0))
    i, j = int(round((90 - 10) * 4)), 30 * 4
    t = np.mean([truth[f"2020-01-{d}"][:, i, j] for d in (30, 31)])
    c = np.mean([truth[f"{y}-01-{d}"][:, i, j] for y in (2018, 2019) for d in (30, 31)])
    got = float(b["anomaly"].split()[0])
    assert abs(got - (t - c)) <= 2 * EB_T2M + 0.01 and got > 8              # about +9 K
    assert b["reference_years_below"] == 2 and b["cached_years"] == []
    again = _body(server.anomaly("t2m", "2020-01-30", "2020-01-31", "2018-2019", lat=10.0, lon=30.0))
    assert again["cached_years"] == [2018, 2019] and again["anomaly"] == b["anomaly"]
    box = _body(server.anomaly("t2m", "2020-01-30", "2020-01-31", [2018, 2019], bbox=[20, 0, 40, 20]))
    assert box["anomaly_max"]["value"].startswith("+")
    cl = _body(server.climatology("t2m", "2020-01-30", "2020-01-31", "2018-2019", lat=10.0, lon=30.0))
    assert [y["year"] for y in cl["yearly_means"]] == [2018, 2019]


# ---------------------------------------------------------------- over MCP (stdio)

def test_mcp_stdio_roundtrip(neve_root, tmp_path):
    mcp = pytest.importorskip("mcp")
    root, _ = neve_root
    env = dict(os.environ, NEVE_ROOT=str(root), NEVE_MCP_OUT=str(tmp_path / "o"),
               NEVE_MCP_CACHE=str(tmp_path / "c"),
               PYTHONPATH=str(pathlib.Path(__file__).parents[1] / "src"))
    params = mcp.StdioServerParameters(command=sys.executable, args=["-m", "neve.mcp.server"], env=env)

    async def go():
        async with mcp.Client(params) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            res = await c.call_tool("timeseries", {"var": "msl", "lat": 51.5, "lon": -0.1,
                                                   "start": "2020-01-30", "end": "2020-01-31", "step": "12h"})
            bad = await c.call_tool("timeseries", {"var": "rain", "lat": 51.5, "lon": -0.1,
                                                   "start": "2020-01-30", "end": "2020-01-30"})
            return c.server_info, tools, res, bad

    info, tools, res, bad = asyncio.run(go())
    assert info.name == "neve-mcp" and info.title == "Névé ERA5" and info.version and info.website_url
    assert set(tools) == {"list_coverage", "timeseries", "region_series", "field_map", "animate",
                          "storm_track", "climatology", "anomaly"}
    assert "under-resolves" in tools["storm_track"].description
    assert "box" in tools["region_series"].description.lower()
    for t in tools.values():
        ann = t.annotations
        assert ann is not None
        assert ann.read_only_hint is True and ann.destructive_hint is False
        assert ann.idempotent_hint is True and ann.open_world_hint is True
        for prop in t.input_schema.get("properties", {}).values():
            assert prop.get("description"), (t.name, prop)
    assert tools["field_map"].input_schema["properties"]["reduce"]["enum"] == ["mean", "min", "max"]
    assert tools["field_map"].input_schema["properties"]["profile"]["enum"] == ["standard", "fine", "compact"]
    assert tools["field_map"].input_schema["properties"]["bbox"]["minItems"] == 4
    assert tools["animate"].input_schema["properties"]["format"]["enum"] == ["gif", "mp4"]
    assert not res.is_error, res
    kinds = [c.type for c in res.content]
    assert kinds == ["text", "image"]
    body = json.loads(res.content[0].text)
    assert len(body["values"]) == 4 and body["cost"]["requests"] == 0
    assert bad.is_error
    err = bad.content[0].text
    assert "unknown variable" in err and "t2m" in err and "Traceback" not in err


def test_mcp_cli_version():
    import subprocess
    out = subprocess.run(
        [sys.executable, "-m", "neve.mcp.server", "--version"],
        capture_output=True, text=True, check=True,
        env=dict(os.environ, PYTHONPATH=str(pathlib.Path(__file__).parents[1] / "src")),
    )
    assert out.stdout.strip().startswith("neve-mcp ")


# ---------------------------------------------------------------- meter

def test_meter_keeps_the_apps_client_and_counts_with_hooks():
    httpx2 = pytest.importorskip("httpx2")
    from huggingface_hub.utils import _http
    import inspect
    from neve import backend, wetdry
    dec = wetdry.decode_any
    made = []

    def mine():
        made.append(1)
        return httpx2.Client(follow_redirects=True, headers={"x-mine": "1"})
    _http.set_client_factory(mine)
    try:
        s0 = _http.get_session()
        meter.install()
        s1 = _http.get_session()
        assert s1 is s0 and not s0.is_closed and s1.headers.get("x-mine") == "1" and len(made) == 1
        assert backend.neve_rs() is None or inspect.ismodule(backend.neve_rs())
        assert wetdry.decode_any is dec
        s0._transport = httpx2.MockTransport(lambda req: httpx2.Response(200, content=b"y" * 77))
        with meter.Meter() as m:
            s0.get("https://huggingface.co/x")
        assert m.cost()["bytes_fetched"] == 77 and m.cost()["requests"] == 1
        meter.uninstall()
        assert meter._on_response not in s0.event_hooks["response"]
        with meter.Meter() as m2:                   # a Meter re-installs
            s0.get("https://huggingface.co/x")
        assert m2.cost()["bytes_fetched"] == 77
    finally:
        meter.uninstall()
        _http.set_client_factory(_http.default_client_factory)


def test_meter_counts_through_a_proxy(monkeypatch):
    httpx2 = pytest.importorskip("httpx2")
    import http.server, threading
    from huggingface_hub.utils import _http
    seen = []

    class Proxy(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            body = b"p" * 500
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for k in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{srv.server_address[1]}")
    _http.set_client_factory(_http.default_client_factory)        # a client that reads the env
    try:
        meter.install()
        c = _http.get_session()
        assert c._transport_for_url(httpx2.URL("http://data.example/x")) is not c._transport   # proxied
        with meter.Meter() as m:
            r = c.get("http://data.example/x")
        assert r.status_code == 200 and seen == ["http://data.example/x"]
        assert m.cost()["bytes_fetched"] == 500 and m.cost()["requests"] == 1
    finally:
        meter.uninstall()
        srv.shutdown()
        monkeypatch.delenv("HTTP_PROXY")
        _http.set_client_factory(_http.default_client_factory)


def test_meter_counts_local_reads_and_decodes(local):
    server, _ = local
    b = _body(server.timeseries("t2m", 52.2, 21.0, "2020-01-30", "2020-02-02", step="12h"))
    assert b["cost"]["blobs_decoded"] == 4 and b["cost"]["local_bytes_read"] > 0
    assert b["cost"]["bytes_fetched"] == 0 and b["cost"]["requests"] == 0


# ---------------------------------------------------------------- boxes across the dateline / the whole circle

def test_bbox_spans_are_kept():
    assert data.parse_bbox([-180, -10, 180, 10]) == (-10, 10, -180, 180)      # whole circle
    assert data.parse_bbox([0, -10, 360, 10])[3] == 360
    assert data.parse_bbox([170, 40, -170, 50]) == (40, 50, 170, 190)         # crosses the dateline
    lon = data.box_lon(-180, 180)
    xi = pack.lon_index(lon)
    assert len(xi) == 1440 and pack.LON[xi[0]] == 180.0 and pack.LON[xi[-1]] == 179.75
    xs = data.plot_lons(pack.LON[xi], -180)
    assert np.all(np.diff(xs) > 0)                                           # plots left to right
    assert len(pack.lon_index(data.box_lon(170, 190))) == 81
    with pytest.raises(ValueError, match="west and east"):
        data.parse_bbox([10, 40, 10, 50])
    with pytest.raises(ValueError, match="finite"):
        data.parse_bbox([float("nan"), 40, 10, 50])


def test_whole_circle_and_dateline_boxes_in_tools(local, monkeypatch, clim_root):
    server, truth = local
    b = _body(server.field_map("msl", "2020-01-31T12", [-180, 40, 180, 50]))
    assert b["grid"] == [41, 1440]
    yi = np.flatnonzero((pack.LAT >= 40) & (pack.LAT <= 50))
    ref = truth[("msl", "2020-01-31")][1][yi]
    assert abs(float(b["min"]["value"].split()[0]) - ref.min() / 100) <= EB_MSL / 100 + 0.01
    assert _body(server.field_map("msl", "2020-01-31T12", [170, 40, -170, 50]))["grid"] == [41, 81]
    a = _body(server.animate("msl", "2020-01-30", "2020-01-31", [-180, 40, 180, 50], step="daily"))
    assert a["frames"] == 2
    with pytest.raises(ValueError, match="grid points"):
        server.field_map("msl", "2020-01-31T12", [10, 40, 10.1, 40.1])
    # anomaly over the whole band = mean over every longitude, area-weighted
    root, tt = clim_root
    monkeypatch.setenv("NEVE_ROOT", str(root))
    box = _body(server.anomaly("t2m", "2020-01-30", "2020-01-31", "2018-2019", bbox=[-180, 0, 180, 20]))
    yi = np.flatnonzero((pack.LAT >= 0) & (pack.LAT <= 20))
    w = np.cos(np.radians(pack.LAT[yi]))[:, None]
    def m(y):
        f = np.mean([tt[f"{y}-01-{d}"][:, yi] for d in (30, 31)], axis=(0, 1))
        return float((f * w).sum() / (w.sum() * f.shape[1]))
    want = m(2020) - (m(2018) + m(2019)) / 2
    assert abs(float(box["anomaly"].split()[0]) - want) <= 2 * EB_T2M + 0.01
    assert "area-weighted" in box["summary"]


def test_area_mean_weights_by_latitude():
    lats = np.array([60.0, 0.0])
    f = np.array([[1.0, 1.0], [3.0, np.nan]])
    w = np.cos(np.radians(lats))
    assert data.area_mean(f, lats) == pytest.approx((w[0] * 2 + w[1] * 3) / (2 * w[0] + w[1]))
    assert np.allclose(data.area_mean(np.stack([f, f]), lats), data.area_mean(f, lats))


# ---------------------------------------------------------------- times with offsets

def test_offset_times_are_converted_and_labelled_utc(local):
    server, _ = local
    box = [-10, 40, 10, 60]
    a = _body(server.field_map("msl", "2020-01-31T14:00+02:00", box))
    b = _body(server.field_map("msl", "2020-01-31T12", box))
    assert a["time"] == "2020-01-31 12:00" and a["min"] == b["min"] and "12:00 UTC" in a["summary"]
    with pytest.raises(ValueError, match="offset"):
        server.timeseries("t2m", 52.2, 21.0, "2020-01-30T00+01:00", "2020-02-02")


# ---------------------------------------------------------------- what is published, pre-flight, limits

def test_publication_comes_from_the_tree(local, neve_root, tmp_path):
    server, _ = local
    b = _body(server.list_coverage())
    std = b["profiles"]["standard"]
    assert set(std["published_variables"]) == {"t2m", "msl", "sst", "tp"}
    # compact shares tp's tier with standard: only tp's files exist for it here
    assert b["profiles"]["compact"]["published_variables"] == ["tp"]
    assert b["profiles"]["fine"]["published_variables"] == ["sst"]
    assert b["month_ranges"] == ["2020-01..2020-02"]
    assert "compact: 1 of 18 variables" in b["summary"] and "tp" not in std["missing_variables"]
    assert "not published yet" not in data.LIMITS                    # no dated claims
    # publishing a variable makes it available without a code change
    root = tmp_path / "tree"
    import shutil
    shutil.copytree(neve_root[0], root)
    with pytest.raises(ValueError, match="not published"):
        data.check_published("sp", "standard", root)
    src = root / f"tier{PROFILES['standard']['msl']}/msl"
    shutil.copytree(src, root / f"tier{PROFILES['standard']['sp']}/sp")
    from neve import dataset
    dataset.clear_caches()
    data.check_published("sp", "standard", root)


def test_unpublished_months_fail_before_any_download(local, monkeypatch):
    server, _ = local
    from neve import dataset
    def boom(path):
        raise AssertionError(f"opened {path}")
    monkeypatch.setattr(dataset, "open_pack", boom)
    with pytest.raises(ValueError, match="2020-03") as e:
        server.timeseries("t2m", 52.2, 21.0, "2020-01-30", "2020-03-01")
    assert "Nothing was downloaded" in str(e.value)


def test_limits_refuse_before_reading(local, monkeypatch):
    server, _ = local
    from neve import dataset
    monkeypatch.setattr(dataset, "open_pack", lambda p: (_ for _ in ()).throw(AssertionError("read")))
    monkeypatch.setenv("NEVE_MCP_MAX_TILE_DAYS", "3")
    with pytest.raises(ValueError, match="tile-days.*Nothing was downloaded"):
        server.field_map("msl", "2020-01-31T12", [-10, 40, 10, 60])
    monkeypatch.delenv("NEVE_MCP_MAX_TILE_DAYS")
    monkeypatch.setenv("NEVE_MCP_MAX_FRAMES", "3")
    with pytest.raises(ValueError, match="frames is over the limit"):
        server.animate("msl", "2020-01-30", "2020-02-02", [-10, 40, 10, 60], step="daily", max_frames=1000)
    monkeypatch.delenv("NEVE_MCP_MAX_FRAMES")
    monkeypatch.setenv("NEVE_MCP_MAX_MEMORY_MB", "1")
    with pytest.raises(ValueError, match="memory"):
        server.animate("msl", "2020-01-30", "2020-02-02", [-60, 0, 60, 80], step="hourly")
    monkeypatch.setenv("NEVE_MCP_MAX_MB", "1")
    with pytest.raises(ValueError, match="MB"):
        server.anomaly("t2m", "2020-01-30", "2020-01-31", "1979-2019", bbox=[-60, 0, 60, 80])


def test_estimate_counts_tiles_days_and_memory():
    s, e = data.hour_range("2020-01-30", "2020-02-02")
    g = data.step_times(s, e, "hourly")
    est = data.estimate("ws100", "standard", g, (40, 60), (350, 10))
    assert est["tiles"] == 3 * 2 and est["days"] == 4 and est["tile_days"] == 6 * 4 * 2   # two components
    assert est["months"] == 2 and est["est_memory_mb"] > 0


def test_bad_arguments_fail_before_reading(local, monkeypatch):
    server, _ = local
    from neve import dataset
    monkeypatch.setattr(dataset, "open_pack", lambda p: (_ for _ in ()).throw(AssertionError("read")))
    box = [-10, 40, 10, 60]
    with pytest.raises(ValueError, match="fps"):
        server.animate("msl", "2020-01-30", "2020-01-31", box, fps=0)
    with pytest.raises(ValueError, match="hour"):
        server.animate("msl", "2020-01-30", "2020-01-31", box, step="daily", hour=30)
    with pytest.raises(ValueError, match="1h or more"):
        server.animate("msl", "2020-01-30", "2020-01-31", box, step="0h")
    with pytest.raises(ValueError, match="finite"):
        server.timeseries("t2m", float("nan"), 21.0, "2020-01-30", "2020-01-31")
    with pytest.raises(ValueError, match="reference_years"):
        server.anomaly("t2m", "2020-01-30", "2020-01-31", "abc", lat=10.0, lon=30.0)
    assert data.parse_years("2013,2014") == [2013, 2014]


def test_daily_mean_steps_are_linear():
    import time as _t
    s, e = data.hour_range("2000-01-01", "2001-12-31")
    t = _t.perf_counter()
    g = data.step_times(s, e, "daily_mean")
    assert len(g) == 731 and all(len(h) == 24 for _, h in g)
    assert _t.perf_counter() - t < 2.0                     # was ~12 s (quadratic)


def test_single_hour_groups_are_float32_direct(neve_root):
    root, truth = neve_root
    s, e = data.hour_range("2020-01-30", "2020-02-02")
    g = data.step_times(s, e, "hourly")
    stack, labels, lats, lons = data.read_groups("msl", "standard", g, (50, 52), (0, 3), root)
    assert stack.dtype == np.float32 and stack.shape[0] == 96
    assert np.isfinite(stack[0]).all() and np.isnan(stack[1]).all()          # 2 hours a day stored


def test_clim_key_depends_on_tree_and_tiers():
    s, e = data.hour_range("2020-01-30", "2020-01-31")
    k = lambda p, r: data.clim_key("t2m", p, s, e, (0, 20), (0, 20), [2019], 1, r)
    assert k("standard", None) != k("standard", "/x") and k("standard", None) != k("fine", None)


# ---------------------------------------------------------------- cancellation

def test_cancelled_call_releases_the_server(local, monkeypatch):
    anyio = pytest.importorskip("anyio")
    import threading, time as _t
    server, _ = local
    started = threading.Event()

    def slow_open(*a, **k):
        started.set()
        for _ in range(200):                                  # 10 s unless cancelled
            data.checkpoint()
            _t.sleep(0.05)
        raise AssertionError("not cancelled")
    real_open = data._open
    monkeypatch.setattr(data, "_open", slow_open)
    tool = server.cancellable(server.timeseries)

    async def go():
        with anyio.move_on_after(0.5):
            await tool(var="t2m", lat=52.2, lon=21.0, start="2020-01-30", end="2020-02-02")
    t0 = _t.perf_counter()
    anyio.run(go)
    assert started.is_set() and _t.perf_counter() - t0 < 2
    assert server._lock.acquire(timeout=3)                    # released by the cancelled call
    server._lock.release()
    monkeypatch.setattr(data, "_open", real_open)
    b = _body(server.timeseries("t2m", 52.2, 21.0, "2020-01-30", "2020-02-02", step="12h"))
    assert len(b["values"]) == 8


def test_anomaly_at_a_point_with_no_data_says_so(monkeypatch, clim_root):
    """sst over land is all NaN: a clear error, not a matplotlib 'Axis limits' crash."""
    root, _ = clim_root
    monkeypatch.setenv("NEVE_ROOT", str(root))
    from neve.mcp import data, server
    wm, cl = data.window_mean, data.climatology

    def nan_window(*a, **k):
        t, nh, la, lo = wm(*a, **k)
        return np.full_like(t, np.nan), nh, la, lo

    def nan_clim(*a, **k):
        per, *rest = cl(*a, **k)
        return (np.full_like(per, np.nan), *rest)
    monkeypatch.setattr(data, "window_mean", nan_window)
    monkeypatch.setattr(data, "climatology", nan_clim)
    with pytest.raises(ValueError, match="no values at this point"):
        server.anomaly("t2m", "2020-01-30", "2020-01-31", "2018-2019", lat=10.0, lon=30.0)
