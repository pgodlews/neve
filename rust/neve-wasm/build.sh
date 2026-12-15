#!/bin/sh
# Build the WebAssembly decoder and its JS glue into web/map/wasm/, or into the
# directory given as the first argument (rust/neve-wasm/build.sh web/globe/wasm).
# Needs: rustup target add wasm32-unknown-unknown
#        cargo install wasm-bindgen-cli --version 0.2.130 --locked   (must match Cargo.toml)
# Optional: wasm-opt (binaryen) on PATH, for a smaller and slightly faster module.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../../web/map/wasm"
if [ $# -ge 1 ]; then
    mkdir -p "$1"
    out=$(cd "$1" && pwd)
fi
target="${CARGO_TARGET_DIR:-$here/target}"
root=$(cd "$here/../.." && pwd)
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
cd "$here"
# keep local paths out of the module (panic messages carry source file names);
# CARGO_ENCODED_RUSTFLAGS (0x1f-separated) so paths with spaces work
sep=$(printf '\037')
CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$root=neve${sep}--remap-path-prefix=$cargo_home=cargo" \
    cargo build --release --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir "$out" \
    "$target/wasm32-unknown-unknown/release/neve_wasm.wasm"
# the licences of the Rust crates compiled into the module (rust/third_party_licenses.py)
cp "$here/LICENSE" "$out/LICENSE"
cp "$here/LICENSE-THIRD-PARTY.txt" "$out/LICENSE-THIRD-PARTY.txt"
if command -v wasm-opt >/dev/null 2>&1; then
    wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int \
        "$out/neve_wasm_bg.wasm" -o "$out/neve_wasm_bg.wasm"
fi
ls -l "$out"
