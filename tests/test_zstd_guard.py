"""Production workers refuse a Python whose zstd writes other bytes than the published data
(seen on CI: Python 3.14 on Ubuntu 24.04 arm64 links the system zstd 1.5.5)."""
import sys

import pytest

from neve import backend, worker


def test_this_python_writes_the_golden_bytes():
    assert backend.python_zstd_problem() is None


def test_worker_refuses_a_mismatched_zstd(monkeypatch):
    monkeypatch.setattr(backend, "python_zstd_problem", lambda: "pyzstd (zstd 1.5.5) does not write ...")
    monkeypatch.delenv("NEVE_ALLOW_ZSTD_MISMATCH", raising=False)
    monkeypatch.setattr(sys, "argv", ["neve.worker", "http://127.0.0.1:9", "/nonexistent"])
    with pytest.raises(SystemExit, match="other bytes than the published data"):
        worker.main()


def test_override_goes_on_to_the_token_check(monkeypatch):
    monkeypatch.setattr(backend, "python_zstd_problem", lambda: "mismatch")
    monkeypatch.setenv("NEVE_ALLOW_ZSTD_MISMATCH", "1")
    for k in ("NEVE_TOKEN", "ERA5C_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sys, "argv", ["neve.worker", "http://127.0.0.1:9", "/nonexistent"])
    with pytest.raises(SystemExit, match="set NEVE_TOKEN"):
        worker.main()
