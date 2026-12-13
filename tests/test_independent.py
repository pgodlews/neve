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
