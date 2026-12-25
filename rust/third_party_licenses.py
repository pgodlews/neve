"""Write the licence texts of the third-party Rust crates compiled into a build.

    python rust/third_party_licenses.py rust/neve-py   rust/neve-py/LICENSE-THIRD-PARTY.txt
    python rust/third_party_licenses.py rust/neve-wasm rust/neve-wasm/LICENSE-THIRD-PARTY.txt \
        --target wasm32-unknown-unknown

The crates are those `cargo tree` lists as normal (not build or proc-macro)
dependencies, i.e. the code linked into the wheel or the WebAssembly module. Each
crate's licence files (LICENSE*, LICENCE*, COPYING*, NOTICE*) come from its source in
the Cargo registry; identical texts are written once with the crates they cover.
zstd-sys also carries the zstd C library, whose BSD licence (zstd/LICENSE; zstd is
dual BSD/GPLv2, used here under BSD) is included. Needs the crates downloaded
(`cargo fetch`); runs offline. --check compares with the existing file instead.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE")


def crates(crate_dir, target):
    t = ["--target", target] if target else []
    tree = subprocess.run(["cargo", "tree", "--offline", "--locked", "-e", "normal,no-proc-macro", "--prefix",
                           "none", "--format", "{p}", *t], cwd=crate_dir, check=True, capture_output=True,
                          text=True).stdout
    want = {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
    meta = json.loads(subprocess.run(["cargo", "metadata", "--offline", "--locked", "--format-version", "1",
                                      *(["--filter-platform", target] if target else [])],
                                     cwd=crate_dir, check=True, capture_output=True, text=True).stdout)
    out = []
    for p in meta["packages"]:
        if (p["name"], "v" + p["version"]) in want and p["source"]:      # registry crates only
            out.append(p)
    return sorted(out, key=lambda p: (p["name"], p["version"]))


def licence_files(p):
    root = pathlib.Path(p["manifest_path"]).parent
    files = [f for f in sorted(root.iterdir()) if f.is_file() and f.name.upper().startswith(NAMES)]
    # The published crate omits the repository's root MIT licence.
    # Upstream commit 47714dc3c424e82213d7f2eb4a833e3843017be5, file LICENSE.
    if not files and p["name"] == "blake2b_simd" and p["version"] == "1.0.5":
        files.append(pathlib.Path(__file__).parent / "licenses" / "blake2b_simd-1.0.5.LICENSE")
    if p["name"] == "zstd-sys":
        files.append(root / "zstd" / "LICENSE")
    return files


def render(crate_dir, target):
    texts = {}                     # digest -> (text, [crate labels])
    lines = []
    for p in crates(crate_dir, target):
        label = f"{p['name']} {p['version']}"
        files = licence_files(p)
        lines.append(f"  {label:40s} {p.get('license') or p.get('license_file') or '?'}")
        if not files:
            raise SystemExit(f"{label}: no licence file found in {pathlib.Path(p['manifest_path']).parent}")
        for f in files:
            t = f.read_text(encoding="utf-8", errors="replace").strip() + "\n"
            k = hashlib.sha256(t.encode()).hexdigest()
            texts.setdefault(k, (t, []))[1].append(f"{label} ({f.name if f.parent.name != 'zstd' else 'zstd/LICENSE: zstd C library'})")
    name = pathlib.Path(crate_dir).resolve().name
    head = [f"Third-party software compiled into {name}",
            "=" * (34 + len(name)), "",
            "Each crate below is linked into this build; its licence texts follow,",
            "each text once, with the crates it covers. Crates offered under a choice",
            "of licences (e.g. MIT OR Apache-2.0) are used under any one of them.", "",
            "Crates (name, version, licence):", *lines, ""]
    body = []
    for t, who in texts.values():
        body += ["-" * 78, "Applies to: " + "; ".join(who), "-" * 78, "", t]
    return "\n".join(head + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crate_dir")
    ap.add_argument("out")
    ap.add_argument("--target")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = render(a.crate_dir, a.target)
    out = pathlib.Path(a.out)
    if a.check:
        if not out.exists() or out.read_text() != text:
            sys.exit(f"{out} is out of date: rerun rust/third_party_licenses.py")
        return
    out.write_text(text)
    print(f"wrote {out} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
