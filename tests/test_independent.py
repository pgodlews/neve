"""Independent inputs, strict error checks and paired benchmark records."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import independent_summary as summary


def bench():
    pytest.importorskip("h5py")
    pytest.importorskip("numcodecs")
    import independent
    return independent


def test_counts_and_sentinel(tmp_path):
    b = bench()
    assert b.SOURCES.keys() == b.HASHES.keys()
    path = tmp_path/"x"
    path.write_bytes(b"header\nData:\n"+np.array([4, 4, 0, -179, 275, 32767], ">i4").tobytes())
    x = b.dods(path, (1, 2, 2), True)
    np.testing.assert_allclose(x, [[[0., -1.79], [2.75, np.nan]]])
    assert x.dtype == np.float32
    with pytest.raises(ValueError, match="counts"):
        b.dods(path, (1, 1, 2), True)


def test_strict_check():
    b = bench()
    x = np.array([[[10., 2., 9., np.nan]]], "f")
    y = x.copy()
    y[0, 0, 0] += 1
    assert b.metrics(x, y, 1.)["passed"] == 1
    y[0, 0, 0] = np.nextafter(y[0, 0, 0], np.float32(np.inf))
    assert b.metrics(x, y, 1.)["passed"] == 0
    y[0, 0, 3] = 0
    with pytest.raises(ValueError):
        b.metrics(x, y, 1.)
    assert 0 < b.guarded_bound(x, 1.) < 1.


def test_registered_pairs():
    b = bench()
    cases = summary.collect()
    assert Counter(k[0] for k in cases) == {"oisst": 6, "ncep": 6, "wrf": 12, "athena": 24}
    for key, g in cases.items():
        assert set(g) == set(b.METHODS) | {"cliz", "mgard-huffman", "cliz-guard", "sperr-guard"}
        assert len({(r["source_sha256"], r["shape"], r["bound"]) for r in g.values()}) == 1
        assert float(key[3]) in b.FRACTIONS
        for name, r in g.items():
            if name.startswith("hier2-"):
                assert r["passed"] == "1"
                assert r["nbytes"] == g["hier2-"+r["layout"]]["nbytes"]
            if name.endswith("-guard"):
                assert 0 < float(r["internal_bound"]) < float(r["bound"])
            if r["passed"] == "1":
                assert int(r["nbytes"]) > 0 and 0 <= float(r["worst_ratio"]) <= 1
                assert not r["failure"]
            else:
                assert r["failure"]
            if key[2] == "velz":
                valid = all(cases[key[:2]+(v, key[3])][name]["passed"] == "1" for v in b.VELOCITIES)
                assert bool(r["speed_rmse"]) == valid
    assert summary.compare(cases)["cases"] == 48
    assert summary.compare(cases, extra=True)["control"] <= summary.compare(cases)["control"]


def test_spacing_groups():
    rows = summary.read("continuity")
    assert len(rows) == 36
    for field, offsets in (("air", (0, 120)), ("density", (0, 4)), ("vx", (0, 4))):
        for start in offsets:
            g = [r for r in rows if r["field"] == field and int(r["start"]) == start]
            assert [int(r["step"]) for r in g] == [1, 2, 4, 8, 16, 32]
            assert len({(r["bound"], r["planes"]) for r in g}) == 1
            assert all(-1 <= float(r["corr"]) <= 1 and float(r["worst_ratio"]) <= 1 for r in g)


def test_matched_budgets():
    rows = summary.read("independent_speed")
    cases = summary.collect()
    assert len(rows) == 60
    for c in ("hier2-auto", "hier2-balanced", "hier2-slices", "sz3", "sz3-2d", "zfp"):
        g = [r for r in rows if r["codec"] == c]
        expected = sum(int(t[c]["nbytes"]) for k, t in cases.items() if float(k[-1]) == .001)
        assert {int(r["stored_bytes"]) for r in g} == {expected}
        assert len({r["decoded_sha256"] for r in g}) == 1
        assert Counter(r["workers"] for r in g) == {"1": 5, "4": 5}
        for r in g:
            assert all(int(r[t+"_ns"]) > 0 for t in ("write", "read", "plane"))
            assert 0 < int(r["max_worker_rss"]) <= int(r["sum_worker_peaks"])


def test_transfer_records():
    b = bench()
    import transfer
    assert set(transfer.HASHES) == {name for name, _, _ in transfer.ranges()}
    cases = summary.collect(("transfer",))
    assert Counter(k[0] for k in cases) == {"roms": 6, "nyx": 6, "f3": 6}
    for (family, _, _, _), g in cases.items():
        assert set(g) == set(b.METHODS) | {"cliz", "mgard-huffman", "cliz-guard", "sperr-guard"}
        assert len({(r["source_sha256"], r["shape"], r["bound"]) for r in g.values()}) == 1
        for name, row in g.items():
            assert (row["passed"] == "1") == (not row["failure"])
            if name.startswith("hier2-"):
                assert row["passed"] == "1"
            if row["passed"] == "1":
                assert float(row["worst_ratio"]) <= 1
            count = np.prod([int(s) for s in row["shape"].split("x")])
            assert (int(row["valid"]) < count) == (family == "roms")
            assert float(row["conversion_max"]) < float(row["bound"])


def test_log_transform():
    bench()
    import transfer
    x = np.geomspace(.08, 850000., 1000).astype("f")
    v, reserve = transfer.log_input(x)
    assert np.max(np.abs(v-np.log(x.astype(float)))) == reserve
    for tol in (1e-2, 1e-3, 1e-4):
        bound = np.log1p(tol)-reserve-np.finfo("f").eps
        for sign in (-1, 1):
            y = np.exp(v.astype(float)+sign*bound).astype("f")
            assert np.all(np.abs(y.astype(float)-x)/x <= tol)
    with pytest.raises(ValueError):
        transfer.log_input(np.array([0., 1.]))


def test_nyx_diagnostics():
    b = bench()
    initial = summary.collect(("transfer",))
    density = summary.read("nyx_density")
    assert len(density) == 12
    for r in density:
        case = initial["nyx", "248", "baryon_density", r["fraction"]][r["codec"]]
        assert r["nbytes"] == case["nbytes"]
        assert 0 <= int(r["negative"])+int(r["zero"]) <= int(r["over_ten_percent"]) <= int(r["count"])
    rows = summary.read("nyx_relative")
    assert len(rows) == 90
    for field in ("baryon_density", "temperature"):
        for tol in b.FRACTIONS:
            g = {r["codec"]: r for r in rows if r["field"] == field and float(r["relative_limit"]) == tol}
            assert set(g) == set(b.METHODS) | {"cliz"}
            assert g["hier2-auto"]["passed"] == "1"
            for r in g.values():
                if r["passed"] == "1":
                    assert float(r["max_relative"]) <= tol and int(r["nonpositive"]) == 0


def test_group_control_and_sensitivity():
    groups = summary.collect()
    average, omitted, limits = summary.sensitivity(groups)
    assert round(average, 2) == 9.36
    assert set(omitted) == {"oisst", "ncep", "wrf", "athena"}
    assert round(min(omitted.values()), 2) == 6.47
    assert round(max(omitted.values()), 2) == 9.81
    assert len(limits) == 3 and min(limits.values()) > 6
    stats = list(summary.group_comparison())
    assert len(stats) == 3
    assert all(row["wins"] == 16 for row in stats)
    rows = summary.read("group_control")
    assert len(rows) == 48
    assert len(summary.read("group_times")) == 60
    frozen = {r["stream_sha256"]: r["decoded_sha256"] for r in summary.read("array_portability")
              if r["mode"] == "split4"}
    for r in rows:
        key = tuple(r[k] for k in ("family", "sample", "field", "fraction"))
        original = groups[key]["hier2-auto"]
        assert r["bound"] == original["bound"] and r["shape"] == original["shape"]
        if float(r["fraction"]) == .001:
            assert frozen[r["stream_sha256"]] == r["hier2_sha256"]
