"""Policy boundaries, spatial sample and tamper checks for capped writes."""
from pathlib import Path
import struct
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import selection_summary as s


def test_continuity():
    def gain(v):
        return s.continuity(struct.pack("<6f", 0, 2, 0, 0, v, 0), (2, 1, 3), 1.)

    assert gain(2) == s.PROBES
    assert gain(-2) == -s.PROBES
    assert s.continuity(b"", (1, 4, 3), .1) == 0
    assert s.continuity(b"", (2, 4, 2), .1) == 0


def test_repeat_and_replay():
    shape = (16, 256, 128)
    sizes = {opt: 108001 for opt in s.adaptive.OPTIONS}
    sizes[s.adaptive.JOINT] = 100000
    sizes[8, "range"] = 108000
    assert s.predict(shape, sizes, 0, "original") == ((8, "range"), 3, 0, 0)
    assert s.predict(shape, sizes, 0, "reuse") == ((8, "range"), 2, 1, 0)
    sizes[8, "rans"] = 108000
    assert s.predict(shape, sizes, 0, "reuse") == ((8, "rans"), 2, 0, 0)
    sizes[8, "range"] = sizes[8, "rans"] = 108001
    assert s.predict(shape, sizes, 0, "reuse") == (s.adaptive.JOINT, 5, 3, 0)
    sizes[s.adaptive.JOINT] = 500
    assert s.predict(shape, sizes, 0, "screen") == (s.adaptive.JOINT, 1, 0, 3)


def test_measured_policies():
    for group in s.reports().values():
        for rows in group.values():
            for r in rows:
                assert r["choices"]["original"] == r["choices"]["reuse"]
                assert sum(r["counts"]["reuse"]) == r["counts"]["original"][0]
                assert r["counts"]["screen"][0] <= r["counts"]["reuse"][0]
            for mode in s.MODES:
                assert s.metrics(rows, mode)["worst"] <= 8.000001


@pytest.mark.parametrize("row,key,value", [
    (0, "passes", "91"), (0, "read_ns_1", "-1"), (1, "read_ns_1", "1"),
    (1, "trial_sha256", "a"*64), (1, "write_ns_3", "0"), (2, "skipped", "-1"),
    (2, "gain", "12345678"), (2, "range_2", "21"), (2, "decoded_sha256", "b"*64),
])
def test_detect_changes(row, key, value):
    def load(name):
        return s.trial.read(s.ROOT/f"results/selection_transfer_{name}.csv")

    samples = {c: load(c) for c in s.CHIPS}
    samples["i9"][row][key] = value
    with pytest.raises(ValueError):
        s.audit(load("cases"), samples)


def test_guard_does_not_increase_the_final_size_cap():
    shape = (16, 256, 128)
    sizes = {opt: 16000 for opt in s.adaptive.OPTIONS}
    sizes[s.adaptive.JOINT] = 15000
    # Seven estimated resets cost 1792 bytes, between one and two allowances.
    assert s.predict(shape, sizes, 0, "screen", 1)[0] == (4, "range")
    assert s.predict(shape, sizes, 0, "screen", 2)[0] == (8, "range")
    sizes[8, "range"] = 16201
    assert s.predict(shape, sizes, 0, "screen", 2)[0] == (4, "range")


def test_decision_replay():
    results = s.reports()
    for group in s.SETS:
        rows = results[group]["m5"]
        actual = s.metrics(rows, "screen")
        assert s.replay(rows, 2 if group == "confirm" else 1) == (actual["passes"], actual["changed"])
