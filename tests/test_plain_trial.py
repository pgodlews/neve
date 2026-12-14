"""Raw fields must reproduce the existing range format and guarded trial."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import plain_trial as plain


def records():
    return plain.trial.read(plain.ROOT/"results/plain.csv")


def test_plain_hashes_and_timings():
    rows = records()
    assert plain.audit(rows) == 61889348
    assert len(rows) == 180
    for data in plain.reports(rows).values():
        assert len(data) == 180
        assert sum(r["ans"] for r in data) == 69


@pytest.mark.parametrize("key,value", [
    ("range_sha256", "0"*64), ("trial_sha256", "0"*64), ("decoded_sha256", "0"*64),
    ("nbytes", "1"), ("max_error", "nan"), ("max_error", "1e10"), ("target", "3"),
])
def test_reject_changed_plain(key, value):
    rows = records()
    rows[0][key] = value
    with pytest.raises(ValueError):
        plain.audit(rows)


def test_reject_mispaired():
    rows = records()
    data = plain.trial.read(plain.ROOT/"results/plain_m5.csv")
    ref = plain.cases()
    with pytest.raises(ValueError, match="incomplete"):
        plain.paired(data[1:], rows, ref)
    with pytest.raises(ValueError, match="duplicate"):
        plain.paired(data+[data[-1]], rows, ref)
    data[0]["stream_sha256"] = "0"*64
    with pytest.raises(ValueError, match="different stream"):
        plain.paired(data, rows, ref)
