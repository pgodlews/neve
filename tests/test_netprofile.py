"""neve.netprofile: byte ranges match the readers' own plans; pricing and host rules."""
import json
from dataclasses import replace

import numpy as np
import pytest

import neve
from neve import netprofile as npf
from neve import pack
from neve.cloudpack import CloudPack
from conftest import pack_path


@pytest.fixture(scope="module")
def nvpk(tmp_path_factory):
    p = tmp_path_factory.mktemp("np") / "a.nvpk"
    r = np.random.default_rng(1)
    a = np.cumsum(r.normal(size=(30, 70, 90)), axis=2).astype(np.float32)
    neve.write_pack(p, a, eb=0.05, chunks=(10, 16, 16))
    return p


@pytest.fixture(scope="module")
def nvpk_prog(tmp_path_factory):
    p = tmp_path_factory.mktemp("np") / "p.nvpk"
    r = np.random.default_rng(2)
    a = np.cumsum(r.normal(size=(16, 64, 64)), axis=2).astype(np.float32)
    neve.write_pack(p, a, eb=0.05, chunks=(8, 32, 32), order="morton", progressive=4)
    return p


def test_tiered_cost():
    tiers = ((10_000, 0.085), (50_000, 0.08), (npf.INF, 0.06))
    assert npf.tiered_cost(500, 1000, tiers) == 0
    assert npf.tiered_cost(2000, 1000, tiers) == pytest.approx(1000 * 0.085)
    # 10 TB at 0.085 (after 1 TB free the first tier ends at 10 TB cumulative), then 0.08
    assert npf.tiered_cost(12_000, 1000, tiers) == pytest.approx(9000 * 0.085 + 2000 * 0.08)
    assert npf.tiered_cost(60_000, 0, tiers) == pytest.approx(10_000 * 0.085 + 40_000 * 0.08 + 10_000 * 0.06)


def test_optimal_chunk_matches_numeric_minimum():
    p_req, p_byte, D = 1e-6, 0.08e-9, 4e6
    for d in (1, 2, 3):
        c = npf.optimal_chunk_bytes(p_req / p_byte, D, d)
        grid = np.geomspace(c / 20, c * 20, 4001)
        cost = [npf._box_cost(x, p_req, p_byte, D, d) for x in grid]
        assert grid[int(np.argmin(cost))] == pytest.approx(c, rel=0.01)


@pytest.mark.parametrize("which", ["nvpk", "nvpk_prog"])
def test_nvpk_ranges_match_query_plan(which, request):
    src = request.getfixturevalue(which)
    lay = npf.open_layout(src)
    cp = CloudPack(str(src))
    T, Y, X = lay.shape
    for box in [(0, T, 3, 4, 5, 6), (2, 9, 10, 40, 0, X), (0, T, 0, Y, 0, X)]:
        rng = lay.ranges(*box)
        key = (slice(box[0], box[1]), slice(box[2], box[3]), slice(box[4], box[5]))
        plan = cp.query_plan(key, merge_gap=pack.MERGE_GAP, max_request=pack.MAX_REQUEST)
        assert sum(b - a for a, b in rng) == plan["chunk_bytes"]
        assert len(pack.merge_ranges(rng, gap=pack.MERGE_GAP, max_request=pack.MAX_REQUEST)) == plan["http_requests"]
    whole = lay.ranges(0, T, 0, Y, 0, X)
    assert lay.head_bytes + sum(b - a for a, b in whole) <= lay.file_bytes
    assert max(b for _, b in whole) == lay.file_bytes


def test_e5c_ranges(neve_root):
    root, _ = neve_root
    p = pack_path(root, "t2m", "2020-01")
    lay = npf.open_layout(p)
    P = pack.Pack(str(p))
    nd = len(P.dates)
    assert lay.kind == "e5c" and lay.shape == (nd * P.H, pack.NY, pack.NX)
    # one point over the whole month: one tile, every day, contiguous (tile-major)
    pt = lay.ranges(0, lay.shape[0], 100, 101, 200, 201)
    assert len(pt) == nd
    assert len(pack.merge_ranges(pt, gap=0)) == 1
    # one hour of the whole map: every tile of that day
    m = lay.ranges(0, 1, 0, pack.NY, 0, pack.NX)
    assert len(m) == len(pack.TILES)
    whole = lay.ranges(0, lay.shape[0], 0, pack.NY, 0, pack.NX)
    assert sum(b - a for a, b in whole) == int(P.index[..., 1].sum())
    assert lay.file_bytes == p.stat().st_size


def test_default_host_is_hf(nvpk):
    rep = npf.profile_network(nvpk)
    assert [h.host for h in rep.hosts] == ["hf"]
    hf = rep.hosts[0]
    assert hf.monthly_usd == 0
    assert hf.reader["reuse_redirect"] is True          # saves a hub round trip per request
    assert hf.quota["limit_per_5min"] == 3000
    assert hf.seconds < hf.current_seconds
    assert rep.portable is None


def test_quota_scales_with_plan(nvpk):
    a = npf.profile_network(nvpk, hf_plan="anonymous").hosts[0].quota
    p = npf.profile_network(nvpk, hf_plan="pro").hosts[0].quota
    assert p["limit_per_5min"] == 12000 and p["peak_share"] < a["peak_share"]


def test_cache_limit_and_fills(nvpk):
    small_cap = replace(npf.HOSTS["cloudflare"], name="cf-small", max_cacheable=1000)
    rep = npf.profile_network(nvpk, [small_cap, "azure"])
    cf, az = rep.hosts
    assert not cf.cacheable
    assert any("cache limit" in a for a in cf.advice)
    assert az.cacheable
    # an Azure miss fills whole 8 MiB blocks (here: the whole small pack) plus prefetch
    area = next(q for q in az.queries if q.query == "area")
    assert area.origin_bytes >= min(rep.layout["file_bytes"], 8 * npf.MIB) - 1
    assert az.cost_lines["fixed"] == 35.0


def test_flat_plan_picked_when_it_fits(nvpk):
    size = npf.open_layout(nvpk).file_bytes
    # ~5 TB a month in few requests: past the pay-as-you-go free 1 TB, inside Pro's 50 TB
    bulk = [npf.Query("bulk", (None, None, None), 5e12 / size)]
    aws = npf.profile_network(nvpk, ["aws"], workload=bulk, archive_bytes=0).hosts[0]
    assert aws.plan.startswith("flat ")
    payg = npf.tiered_cost(aws.totals["gb"], 1000, npf.HOSTS["aws"].egress_tiers)
    assert aws.cost_lines["fixed"] < payg
    # far more requests than any flat plan includes: pay as you go
    many = [npf.Query("area", (5, 10, 10), 600e6)]
    aws = npf.profile_network(nvpk, ["aws"], workload=many, archive_bytes=0).hosts[0]
    assert aws.plan == "pay as you go"


def test_oracle_free_egress_then_paid(nvpk):
    wl = [npf.Query("bulk", (None, None, None), 10)]
    o = npf.profile_network(nvpk, ["oracle"], workload=wl, archive_bytes=0).hosts[0]
    assert o.cost_lines["delivery"] == 0
    assert "CORS" in o.browser


def test_reader_choice_respects_slowdown(nvpk):
    h = npf.profile_network(nvpk, ["azure"], max_slowdown=1.0).hosts[0]
    fastest = min(c["seconds"] for c in h.candidates)
    assert h.seconds == pytest.approx(fastest)


def test_portable_layout(nvpk):
    rep = npf.profile_network(nvpk, ["hf", "cloudflare", "azure", "aws"])
    p = rep.portable
    assert p["hosts"] == ["hf", "cloudflare", "azure", "aws"]
    assert "8.0 MiB" in p["alignment"]["value"]
    assert "cloudflare" in p["pack_size"]["why"]
    assert all(r["extra_usd"] >= -1e-9 for r in p["regret"])


def test_report_formats_and_serialises(nvpk):
    rep = npf.profile_network(nvpk, ["hf", "oracle"])
    text = rep.format()
    assert "## Hosts" in text and "### oracle" in text and "## Portable layout" in text
    json.dumps(rep.to_dict(), default=str)


def test_cli_json(nvpk, capsys):
    assert npf.main([str(nvpk), "--hosts", "hf,cloudflare", "--json", "--warm"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert [h["host"] for h in d["hosts"]] == ["hf", "cloudflare"]
    assert d["network"]["open_per_query"] is False


def test_unknown_host():
    with pytest.raises(ValueError, match="unknown host"):
        npf.get_host("gcs")


def test_url_helpers():
    assert npf.host_of_url("hf://datasets/a/b/x.nvpk") == "hf"
    assert npf.host_of_url("https://acct.blob.core.windows.net/c/x") == "azure"
    assert npf.host_of_url("/tmp/x.nvpk") is None
    assert (npf._https_url("hf://datasets/pgodlews/neve-era5/tier2/t2m/2020/2020-07.e5c")
            == "https://huggingface.co/datasets/pgodlews/neve-era5/resolve/main/tier2/t2m/2020/2020-07.e5c")
    assert npf._https_url("hf://datasets/a/b@rev/x.e5c") == "https://huggingface.co/datasets/a/b/resolve/rev/x.e5c"


def test_measure_needs_url(nvpk):
    rep = npf.profile_network(nvpk, measure=True)
    assert "error" in rep.measurements[0]


def test_measure_reuses_redirect(nvpk, monkeypatch):
    """With HTTP faked: a URL that redirects is measured both ways, and reuse sends no
    further requests to the hub."""
    calls = []

    def fake_get(url, a, b, origin="https://example.org", follow=True):
        calls.append(url)
        hub = url.startswith("https://huggingface.co/")
        return {"status": 206, "bytes": b - a, "ttfb": 0.01, "total": 0.02, "redirects": int(hub),
                "hub_seconds": 0.0, "final_url": "https://cdn.example/x" if hub else url,
                "cache": "edge test", "cors": "ok"}

    monkeypatch.setattr(npf, "_get", fake_get)
    lay = npf.open_layout(nvpk)
    wl = npf.default_workload(lay.shape)
    boxes = {q.name: npf._placements(lay, q, 1, np.random.default_rng(0)) for q in wl}
    out = npf.measure_reads("hf://datasets/a/b/x.nvpk", lay, wl, boxes, samples=2)
    modes = {m["mode"] for m in out}
    assert modes == {"resolve each", "reuse CDN URL"}
    assert all(m["redirects"] == 0 for m in out if m["mode"] == "reuse CDN URL")
    assert all(m["redirects"] == m["requests"] for m in out if m["mode"] == "resolve each")
    rep = npf.profile_network(nvpk)
    rep.measurements = out
    assert "Median after" in rep.format()
