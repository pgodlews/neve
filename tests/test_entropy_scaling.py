"""Cross-platform checks on experimental event storage and 3-D reads."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import entropy_scaling as scaling


def rows(name):
    return scaling.trial.read(scaling.ROOT/f"results/entropy_i9_{name}.csv")


def test_scaling_results():
    results = scaling.reports()
    assert set(results) == {"m5", "i9", "ryzen"}
    for single, memory, groups in results.values():
        assert single[0]["n"] == single[1]["n"] == 122
        assert memory["wide"]["bytes_per_value"] == 16
        assert round(memory["rans"]["bytes_per_value"], 2) == 2.02
        assert memory["rans"]["max_mib"] == 4.0625
        assert memory["rans"]["peak_mib"] < memory["wide"]["peak_mib"]
        for level in (*scaling.LEVELS, "all"):
            for codec in ("range", "rans"):
                assert groups[level, 4, False, codec][0] == groups[level, 4, True, codec][0]
        assert groups["all", 1, False, "range"][0] == 12610018
        assert groups["all", 4, True, "rans"][0] == 13321850


def test_buffer_checks():
    buffers, rss = rows("buffers"), rows("rss")
    with pytest.raises(ValueError, match="incomplete"):
        scaling.memory(buffers, rss[:-1])
    with pytest.raises(ValueError, match="probe"):
        scaling.memory(buffers, [dict(rss[0], trial_sha256="0"*64), *rss[1:]])
    with pytest.raises(ValueError, match="allocation"):
        scaling.memory([dict(buffers[0], event_bytes="123456789"), *buffers[1:]], rss)


@pytest.mark.parametrize("key,bad", [("decoded_sha256", "0"*64), ("workers", "3"), ("decode_ns_8", "0")])
def test_parallel_checks(key, bad):
    records = rows("parallel")
    records[0][key] = bad
    with pytest.raises(ValueError):
        scaling.parallel(records)


def test_changed_serial_rans():
    records = rows("serial")
    next(r for r in records if r["codec"] == "rans")["trial_sha256"] = "0"*64
    with pytest.raises(ValueError, match="serial streams changed"):
        scaling.serial(records)
