"""Machines without numba (Intel Macs: no numba/llvmlite wheels after 0.62.1)."""
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from neve import backend

INTEL = "sys_platform == 'darwin' and platform_machine == 'x86_64'"


def test_dependencies_leave_numba_out_on_intel_macs():
    deps = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    base = deps["dependencies"]
    assert "numba; sys_platform != 'darwin' or platform_machine != 'x86_64'" in base
    assert f"neve-rs>=0.4,<0.6; {INTEL}" in base
    assert not any(d.split(";")[0].strip() == "numba" and ";" not in d for d in base)
    assert deps["optional-dependencies"]["reference"] == ["numba"]


def test_decoder_without_numba(monkeypatch):
    monkeypatch.setattr(backend, "_have_numba", lambda: False)
    monkeypatch.delenv("NEVE_BACKEND", raising=False)
    monkeypatch.setattr(backend, "_forced", None)
    if backend.neve_rs() is not None:
        assert backend.resolve() == "rust"
    monkeypatch.setattr(backend, "neve_rs", lambda: None)
    with pytest.raises(ImportError, match="no decoder"):
        backend.resolve()


def test_encoder_default_without_numba(monkeypatch):
    monkeypatch.delenv("NEVE_ENCODER", raising=False)
    monkeypatch.setattr(backend, "_forced_enc", None)
    assert backend.encoder() == ("numba" if backend._have_numba() else "rust")
    monkeypatch.setattr(backend, "_have_numba", lambda: False)
    monkeypatch.setattr(backend, "rust_encoder_problem", lambda: None)
    assert backend.encoder() == "rust"
    monkeypatch.setattr(backend, "rust_encoder_problem", lambda: "missing")
    assert backend.encoder() == "numba"          # nothing usable: the build reports numba missing


def test_new_modules_import_without_numba():
    """wetdry, cloudpack and era5land import (and pack.write's own import of wetdry works)
    on a machine with no numba: the numba coders are only loaded when they are used."""
    code = (
        "import sys, importlib\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('numba', 'llvmlite'):\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "for m in ('neve', 'neve.pack', 'neve.progressive', 'neve.wetdry', 'neve.cloudpack',\n"
        "          'neve.xarray_io', 'neve.era5land', 'neve.profile'):\n"
        "    importlib.import_module(m)\n"
        "assert 'numba' not in sys.modules\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
