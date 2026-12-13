"""Offline integrity checks for the worker-pool measurements."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import pool_trial as pool


@pytest.fixture(scope="module")
def reference():
    return pool.controls()


def test_worker_reports():
    for rows in pool.reports().values():
        assert len(rows) == 180
        assert {r["groups"] for r in rows} == {1, 2, 4, 5, 6, 7, 8}
        assert sum(r["groups"] > 1 for r in rows) == 162
        assert sum(r["raw"] for r in rows) == 804546720
        assert pool.intervals(rows, 100) == pool.intervals(list(rows), 100)
        for a, b in pool.PAIRS:
            assert pool.speed(rows, a, b) == pytest.approx(pool.rate(rows, b)/pool.rate(rows, a))
    for stats in pool.peaks().values():
        assert stats["pool"] > 0 and stats["serial"] > 0


@pytest.mark.parametrize("key,value", [
    ("groups", "99"), ("nbytes", "0"), ("passes", "0"), ("trial_sha256", "0"*64),
    ("decoded_sha256", "0"*64), ("direct_ns_9", "0"), ("serial_verified_ns_3", "1"),
    ("pool_encode_ns_2", "0"), ("joined_ns_8", "-1"),
])
def test_reject_changed_trials(reference, key, value):
    samples = pool.trial.read(pool.ROOT/"results/pool_i9.csv")
    samples[0][key] = value
    with pytest.raises(ValueError):
        pool.audit(samples, reference)


def test_reject_incomplete_or_duplicate(reference):
    samples = pool.trial.read(pool.ROOT/"results/pool_m5.csv")
    with pytest.raises(ValueError, match="incomplete"):
        pool.audit(samples[:-1], reference)
    with pytest.raises(ValueError, match="duplicate"):
        pool.audit(samples+[samples[0]], reference)


def test_reject_peak_mismatch(reference):
    data = pool.trial.read(pool.ROOT/"results/pool_rss.csv")
    samples = [r for r in data if r["chip"] == "ryzen"]
    with pytest.raises(ValueError, match="missing memory"):
        pool.memory(samples[:-1], reference)
    samples[2]["trial_sha256"] = "0"*64
    with pytest.raises(ValueError, match="invalid memory"):
        pool.memory(samples, reference)
