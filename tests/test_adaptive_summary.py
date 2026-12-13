"""Cross-check the selector, budget boundaries and recorded experiment."""
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import adaptive_summary as study


def test_probe_and_worker_limits():
    assert study.sample_hits(struct.pack("<fff", 1, 2, 1), 3, 1) == 0
    assert study.sample_hits(struct.pack("<fff", 1, 2, 1), 3, .5) == 4096
    assert study.workers(34, 8) == 7
    assert study.workers(11, 8) == 6
    assert list(study.targets((64, 64, 64))) == [4, 2, 1]
    assert list(study.targets((10, 256, 256), 4)) == [4, 2, 1]
    assert list(study.targets((3, 512, 512))) == [4, 2, 1]


def test_bounded_search():
    shape = (16, 256, 128)
    sizes = {opt: 108001 for opt in study.OPTIONS}
    sizes[study.JOINT] = 100000
    assert study.bounded(shape, sizes) == (study.JOINT, 8)
    sizes[4, "rans"] = 108000
    assert study.bounded(shape, sizes) == ((4, "rans"), 4)
    sizes[8, "range"] = 108000
    assert study.bounded(shape, sizes) == ((8, "range"), 3)
    assert study.bounded(shape, sizes, entropy=False) == ((8, "range"), 2)
    sizes[study.JOINT] = 500
    sizes[8, "rans"] = 400
    assert study.bounded(shape, sizes) == (study.JOINT, 4)
    assert study.decisions(shape, sizes, 1023)["quick"] == ((4, "range"), 1)
    assert study.decisions(shape, sizes, 1024)["quick"] == ((8, "rans"), 1)


def test_adaptive_records():
    results = study.reports()
    for rows in results.values():
        assert len(rows) == 60
        assert study.metrics(rows, "bounded")["over"] == 0
        assert study.metrics(rows, "cap0")["worst"] <= 0
        assert study.metrics(rows, "oracle")["read"] >= study.metrics(rows, "bounded")["read"]
        assert {r["chosen"]["bounded"][1] for r in rows} == {"range", "rans"}
        assert all(r["chosen"]["cap8"] == r["chosen"]["bounded"] for r in rows)


@pytest.mark.parametrize("stem,key,value", [
    ("i9_reads", "workers", "2"), ("m5_reads", "decoded_sha256", "0"*64),
    ("ryzen_reads", "decode_ns_8", "0"), ("ryzen_reads", "nbytes", "1000"),
    ("m5_writes", "attempts", "88"), ("i9_writes", "write_ns", "-10"),
])
def test_reject_modified_records(stem, key, value):
    def load(label):
        return study.trial.read(study.ROOT/f"results/adaptive_{label}.csv")

    samples = {f"{c}_{op}": load(f"{c}_{op}")
               for c in study.CHIPS for op in ("reads", "writes")}
    samples[stem][0][key] = value
    with pytest.raises(ValueError):
        study.audit(load("cases"), samples)
