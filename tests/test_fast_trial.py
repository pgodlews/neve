"""Offline checks for the matched worker-budget experiment."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import fast_trial as fast


@pytest.fixture(scope="module")
def reference():
    return fast.cases()


def test_all_hosts_and_plan(tmp_path, reference):
    fast.plan(tmp_path/"plan.csv")
    plan = fast.trial.read(tmp_path/"plan.csv")
    assert [(r["sample"], r["case"]) for r in plan] == list(reference)
    hosts, peaks = fast.reports()
    assert len(fast.common(hosts)) == 180
    for chip, rows in hosts.items():
        assert sum(r["raw"] for r in rows.values()) == 804546720
        assert sum(r["nbytes"] for r in rows.values()) == 62367520
        assert peaks[chip].keys() == set(fast.WRITERS)
        assert all(v > 0 for v in peaks[chip].values())
        for key, r in rows.items():
            assert r["max_error"] <= float(r["bound"])
            for m in fast.NATIVE:
                assert r[m+"_bytes"] == hosts["m5"][key][m+"_bytes"]


def records():
    return [fast.trial.read(fast.ROOT/f"results/{name}_m5.csv") for name in ("fast", "matched")]


@pytest.mark.parametrize("index,field,bad", [
    (0, "trial_sha256", "0"*64), (0, "target", "0"), (0, "max_error", "1e8"),
    (0, "verified_ns_1", "2"), (0, "mode", "wrong"), (1, "nbytes", "0"),
    (1, "groups", "0"), (1, "max_error", "nan"), (1, "encode_ns_4", "0"),
    (1, "read_ns_6", "-1"),
])
def test_reject_bad_measurements(reference, index, field, bad):
    rows = records()
    rows[index][0][field] = bad
    with pytest.raises(ValueError):
        fast.audit(*rows, reference)


def test_pairing(reference):
    rows, rivals = records()
    with pytest.raises(ValueError, match="duplicate"):
        fast.audit(rows, rivals+[rivals[0]], reference)
    with pytest.raises(ValueError, match="incomplete"):
        fast.audit(rows[:-1], rivals, reference)
    with pytest.raises(ValueError, match="shares"):
        fast.audit([dict(r, read_ns_1="1") if r["mode"] == "pipe" else r for r in rows],
                   rivals, reference)
    runs = {c: fast.audit(rows, rivals, reference) for c in fast.CHIPS}
    rivals[0]["max_error"] = "1e20"
    runs["i9"] = fast.audit(rows, rivals, reference)
    keys = fast.common(runs)
    assert (rivals[0]["sample"], rivals[0]["case"]) not in keys
    assert len(keys) == len(reference)-1


def test_resample_fields_as_units():
    rows = [dict(sample=g, field="same", a=a, b=b)
            for g in fast.pool.SETS for a, b in [(2, 1), (4, 5), (6, 2)]]
    assert fast.pool.intervals(rows, 100, pairs=[("a", "b")]) == {"b": (1.5, 1.5)}
    with pytest.raises(ValueError, match="unique"):
        fast.pool.intervals(rows, 100, pairs=[("a", "b"), ("b", "b")])
