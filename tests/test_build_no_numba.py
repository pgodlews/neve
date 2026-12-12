"""A month build on a machine without numba (Intel Macs) writes its manifest."""
import sys

import pytest

from neve import backend, build


def test_worker_info_without_numba(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)          # import numba -> ImportError
    w = build._worker_info("t", "normal", 1, "numba")
    assert w["numba"] is None and w["encoder"] == "numba"
    if not backend.rust_encoder_problem():
        assert build._worker_info("t", "micro", 1, "rust")["neve_rs"]
