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
    assert v == "0.7.0"
    try:
        assert md.version("neve") == v
    except md.PackageNotFoundError:
        pytest.skip("neve is not installed (running from a source tree)")


def test_neve_mcp_versions_and_manifests_agree():
    import json
    neve_v = toml("pyproject.toml")["project"]["version"]
    mcp_proj = toml("packages/neve-mcp/pyproject.toml")["project"]
    mcp_v = mcp_proj["version"]
    assert mcp_v == neve_v
    init_text = (ROOT / "packages/neve-mcp/src/neve_mcp/__init__.py").read_text()
    assert f'__version__ = "{mcp_v}"' in init_text
    # neve-mcp must require a neve[mcp] range that admits this neve version
    (req,) = [d for d in mcp_proj["dependencies"] if d.startswith("neve[mcp]")]
    a, b, c, d, e = map(int, re.fullmatch(r"neve\[mcp\]>=(\d+)\.(\d+)\.(\d+),<(\d+)\.(\d+)", req).groups())
    nv = tuple(int(x) for x in neve_v.split("."))
    assert (a, b, c) <= nv < (d, e, 0), (req, nv)
    # server.json and the PyPI README's mcp-name tag must match
    srv = json.loads((ROOT / "server.json").read_text())
    assert srv["version"] == mcp_v
    assert len(srv["description"]) <= 100
    (pkg,) = srv["packages"]
    assert pkg["registryType"] == "pypi" and pkg["identifier"] == "neve-mcp" and pkg["version"] == mcp_v
    mcp_readme = (ROOT / "packages/neve-mcp/README.md").read_text()
    assert f"mcp-name: {srv['name']}" in mcp_readme
    glama = json.loads((ROOT / "glama.json").read_text())
    assert "pgodlews" in glama["maintainers"]


def test_claude_plugin_agrees_with_release():
    """The Claude plugin pins a released neve, its lock holds that version, and its copy of
    the skill is the repo's skill (the plugin folder must be self-contained). The plugin
    installs neve from PyPI, so it can only move to a version after that version is
    published: between the version bump in this tree and the plugin's own bump it stays one
    release behind, never ahead."""
    import json
    neve_v = toml("pyproject.toml")["project"]["version"]
    plug = ROOT / "plugins/neve-era5"
    meta = json.loads((plug / ".claude-plugin/plugin.json").read_text())
    plug_v = meta["version"]
    assert tuple(map(int, plug_v.split("."))) <= tuple(map(int, neve_v.split("."))), (plug_v, neve_v)
    market = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    (entry,) = market["plugins"]
    assert entry["name"] == meta["name"] and entry["version"] == plug_v
    assert entry["source"] == "./plugins/neve-era5"
    proj = toml("plugins/neve-era5/pyproject.toml")["project"]
    assert proj["version"] == plug_v
    assert proj["dependencies"] == [f"neve[mcp]=={plug_v}"]
    locked = {p["name"]: p["version"] for p in toml("plugins/neve-era5/uv.lock")["package"]}
    assert locked["neve"] == plug_v
    assert (plug / "skills/neve-era5/SKILL.md").read_bytes() == (ROOT / "skills/neve-era5/SKILL.md").read_bytes()


def test_neve_rs_versions_agree():
    py = toml("rust/neve-py/pyproject.toml")["project"]["version"]
    crates = {c: toml(f"rust/{c}/Cargo.toml")["package"]["version"]
              for c in ("neve-py", "neve-decode", "neve-encode", "neve-wasm", "neve-geo")}
    assert py == "0.5.0"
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
    """neve[fast] and neve[mcp] require neve-rs >=0.4,<0.6; the neve-rs in this tree
    must satisfy it (bump both together). neve-rs stays optional: a core dependency only on
    Intel Macs, where numba has no current wheels."""
    proj = toml("pyproject.toml")["project"]
    py = tuple(int(x) for x in toml("rust/neve-py/pyproject.toml")["project"]["version"].split("."))
    core = [d for d in proj["dependencies"] if d.startswith("neve-rs")]
    assert core == ["neve-rs>=0.4,<0.6; sys_platform == 'darwin' and platform_machine == 'x86_64'"]
    for extra in ("fast", "mcp"):
        (req,) = [d for d in proj["optional-dependencies"][extra] if d.startswith("neve-rs")]
        a, b, c, d = map(int, re.fullmatch(r"neve-rs>=(\d+)\.(\d+),<(\d+)\.(\d+)", req).groups())
        assert (a, b) <= py[:2] < (c, d), (extra, req, py)
