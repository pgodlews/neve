// Bit-identity check of the WebAssembly decoder against the Python reference decoder:
// decodes every fixture blob of rust/neve-decode/tests/fixtures with web/map/wasm and
// compares the SHA-256 of the float32 output (little-endian) with expected.txt.
// Also checks that a corrupted blob is refused.
//
//   node rust/neve-wasm/test/fixtures.mjs        (from the repository root)
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..", "..");
const wasm = await import(join(root, "web/map/wasm/neve_wasm.js"));
wasm.initSync({ module: readFileSync(join(root, "web/map/wasm/neve_wasm_bg.wasm")) });

const dir = join(root, "rust/neve-decode/tests/fixtures");
const lines = readFileSync(join(dir, "expected.txt"), "utf8")
  .split("\n").filter((l) => l.trim() && !l.startsWith("#"));
let ok = 0, bad = 0;
for (const line of lines) {
  const [name, want] = line.trim().split(/\s+/);
  const blob = readFileSync(join(dir, `${name}.blob`));
  try {
    const info = wasm.blob_info(blob);
    const y = wasm.decode_blob(blob, true);
    const n = info[1] * info[2] * info[3];
    const got = wasm.sha256_f32_hex(y);
    if (y.length === n && got === want) {
      ok++;
    } else {
      bad++;
      console.log(`MISMATCH ${name}: ${got} (len ${y.length}, want ${n})`);
    }
  } catch (e) {
    bad++;
    console.log(`ERROR ${name}: ${e.message ?? e}`);
  }
}
const corrupt = new Uint8Array(readFileSync(join(dir, "syn-long-hier2-nan.blob")));
corrupt[corrupt.length >> 1] ^= 0x10;
let refused = false;
try { wasm.decode_blob(corrupt, true); } catch { refused = true; }
console.log(`${ok}/${lines.length} fixtures bit-identical; corrupt blob refused: ${refused}`);
process.exit(bad === 0 && ok === lines.length && refused ? 0 : 1);
