"""Cross-check the entropy experiment against the published range streams."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"exp"))
import entropy_trial as trial


def rows():
    return trial.read(trial.ROOT/"results/entropy.csv")


def test_same_inputs_and_reconstructions():
    cases = trial.validate(rows())
    assert len(cases) == 122
    for c in cases:
        assert all(len(bytes.fromhex(r["trial_sha256"])) == 32 for r in c.values())
        assert len(bytes.fromhex(c["range"]["decoded_sha256"])) == 32
    for name in trial.CORPORA:
        group = [c for c in cases if c["range"]["corpus"] == name]
        reference = trial.metrics(group, "range")
        assert reference["speedup"] == 1 and reference["growth"] == 0
        assert all(trial.metrics(group, codec)["mb_s"] > 0 for codec in ("rans", "zstd"))


@pytest.mark.parametrize("kind", ["missing", "duplicate", "digest", "duration"])
def test_broken_comparisons(kind):
    data = rows()
    if kind == "missing":
        data.pop()
    elif kind == "duplicate":
        data.append(data[0])
    elif kind == "digest":
        data[1]["decoded_sha256"] = "0"*64
    elif kind == "duration":
        data[-1]["decode_ns_9"] = "0"
    with pytest.raises(ValueError):
        trial.validate(data)


@pytest.mark.parametrize("raw,candidate,choice", [(3200, 103, "rans"), (3200, 104, "range"),
                                              (3204, 90, "range"), (3196, 101, "rans")])
def test_size_guard(raw, candidate, choice):
    case = {"range": dict(nbytes="100", raw_bytes=str(raw)), "rans": dict(nbytes=str(candidate))}
    assert trial.choose(case) == choice


def test_verified_writes():
    cases = trial.validate(rows())
    data = trial.read(trial.ROOT/"results/entropy_writes.csv")
    assert len(data) == 3*48
    trial.write_summary(data, cases)
    with pytest.raises(ValueError, match="missing"):
        trial.write_summary(data[:-1], cases)
    for k in ("trial_sha256", "source_sha256"):
        bad = [dict(data[0], **{k: "0"*64}), *data[1:]]
        with pytest.raises(ValueError, match="differs"):
            trial.write_summary(bad, cases)
