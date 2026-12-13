"""Version numbers agree: neve's pyproject and installed metadata, neve-rs's pyproject,
the Cargo crates and the installed neve_rs (runtime __version__ comes from Cargo), and
the neve-rs range neve's extras require admits the neve-rs being built."""
import importlib.metadata as md
import pathlib
import re
import tomllib

import pytest

ROOT = pathlib.Path(__file__).parents[1]


def toml(p):
    return tomllib.loads((ROOT / p).read_text())


def test_neve_version():
    v = toml("pyproject.toml")["project"]["version"]
    assert v == "0.3.2"
    try:
        assert md.version("neve") == v
    except md.PackageNotFoundError:
        pytest.skip("neve is not installed (running from a source tree)")


def test_neve_rs_versions_agree():
    py = toml("rust/neve-py/pyproject.toml")["project"]["version"]
    crates = {c: toml(f"rust/{c}/Cargo.toml")["package"]["version"]
              for c in ("neve-py", "neve-decode", "neve-encode", "neve-wasm")}
    assert py == "0.2.0"
    assert set(crates.values()) == {py}, crates
    # each crate's own lock file records the version of the path crates it builds
    for c in crates:
        lock = toml(f"rust/{c}/Cargo.lock")
        for pkg in lock["package"]:
            if pkg["name"] in crates:
                assert pkg["version"] == py, (c, pkg["name"], pkg["version"])
    neve_rs = pytest.importorskip("neve_rs")
    assert neve_rs.__version__ == py
    assert md.version("neve-rs") == py


def test_extras_admit_this_neve_rs():
    """neve[fast] and neve[mcp] require neve-rs >=0.2,<0.3; the neve-rs in this tree
    must satisfy it (bump both together). neve-rs stays optional: a core dependency only on
    Intel Macs, where numba has no current wheels."""
    proj = toml("pyproject.toml")["project"]
    py = tuple(int(x) for x in toml("rust/neve-py/pyproject.toml")["project"]["version"].split("."))
    core = [d for d in proj["dependencies"] if d.startswith("neve-rs")]
    assert core == ["neve-rs>=0.2,<0.3; sys_platform == 'darwin' and platform_machine == 'x86_64'"]
    for extra in ("fast", "mcp"):
        (req,) = [d for d in proj["optional-dependencies"][extra] if d.startswith("neve-rs")]
        a, b, c, d = map(int, re.fullmatch(r"neve-rs>=(\d+)\.(\d+),<(\d+)\.(\d+)", req).groups())
        assert (a, b) <= py[:2] < (c, d), (extra, req, py)
