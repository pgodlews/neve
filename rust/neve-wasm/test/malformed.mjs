// Malformed input against the release WebAssembly decoder (web/map/wasm): every case
// must give a JS error, never a trap (a WebAssembly.RuntimeError: "unreachable", an
// out-of-bounds access, or an aborted allocation, which also leaves the instance
// unusable). Cases: the review's reproductions (rust/neve-decode/tests/fixtures/
// malformed), decode_span lengths that wrap a 32-bit usize, and a fuzz of truncated
// and corrupted fixture and real-pack blobs (CRC re-sealed so they reach the payload
// decoders). After all of that, the fixtures must still decode bit-identically.
//
//   node rust/neve-wasm/test/malformed.mjs [WASM_DIR]   (default web/map/wasm)
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..", "..");
const wdir = process.argv[2] ? resolve(process.argv[2]) : join(root, "web/map/wasm");
const wasm = await import(join(wdir, "neve_wasm.js"));
wasm.initSync({ module: readFileSync(join(wdir, "neve_wasm_bg.wasm")) });
const dir = join(root, "rust/neve-decode/tests/fixtures");

const crcTable = new Uint32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
const crc32 = (b) => {
  let c = 0xffffffff;
  for (const x of b) c = crcTable[(c ^ x) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const isEwd = (b) => b.length >= 4 && String.fromCharCode(...b.subarray(0, 4)) === "EWD1";
function reseal(b) {
  const o = isEwd(b) ? 12 : 0;
  if (b.length >= o + 10) new DataView(b.buffer, b.byteOffset).setUint32(o + 6, crc32(b.subarray(o + 10)), true);
  return b;
}

let tried = 0, refused = 0;
const traps = [];
function run(what, f) {   // true if accepted
  tried++;
  try {
    f();
    return true;
  } catch (e) {
    if (e instanceof WebAssembly.RuntimeError) traps.push(`${what}: ${e.message}`);
    else refused++;
    return false;
  }
}
function mustRefuse(what, f) {
  if (run(what, f)) traps.push(`${what}: accepted`);
}

// the review's reproductions
for (const f of ["ctx.bin", "length.bin", "wrap.bin", "wrap-hier.bin", "zero.bin"]) {
  const b = new Uint8Array(readFileSync(join(dir, "malformed", f)));
  mustRefuse(f, () => wasm.decode_blob(b, true));
  // ctx.bin is a well-formed stream whose int64 predictor wraps: refused by its digest,
  // decoded (wrapping, as the C decoder does) without it; it must not trap either way
  if (f === "ctx.bin") run(`${f} (no digest)`, () => wasm.decode_blob(b, false));
  else mustRefuse(`${f} (no digest)`, () => wasm.decode_blob(b, false));
}
// decode_span: o + n wrapped on wasm32
const one = new Uint8Array(readFileSync(join(dir, "const-value.blob")));
mustRefuse("span wrap", () => wasm.decode_span(one, new Uint32Array([one.length, 0xffffffff - one.length + 1]), true));
mustRefuse("span overrun", () => wasm.decode_span(one, new Uint32Array([one.length + 1]), true));

// fuzz
let seed = 0x9e3779b97f4a7c15n;
const rnd = () => {
  seed ^= seed >> 12n; seed ^= (seed << 25n) & 0xffffffffffffffffn; seed ^= seed >> 27n;
  return Number(((seed * 0x2545f4914f6cdd1dn) & 0xffffffffffffffffn) >> 11n);
};
const blobs = [];
for (const d of [dir, join(dir, "real")])
  for (const f of readdirSync(d).filter((f) => f.endsWith(".blob")).sort())
    blobs.push([f, new Uint8Array(readFileSync(join(d, f)))]);
for (const [name, b] of blobs) {
  const o = isEwd(b) ? 12 : 0;
  for (let k = 0; k < 120; k++) {
    const n = k < 80 ? Math.min(k, b.length - 1) : rnd() % b.length;
    run(`${name} truncated to ${n}`, () => wasm.decode_blob(b.slice(0, n), true));
    run(`${name} truncated to ${n}, resealed`, () => wasm.decode_blob(reseal(b.slice(0, n)), false));
  }
  for (let k = 0; k < 60; k++) {
    const q = b.slice();
    const i = o + 10 + (rnd() % (b.length - o - 10));
    q[i] = k % 2 ? rnd() & 0xff : q[i] ^ (1 << (rnd() % 8));
    reseal(q);
    run(`${name} byte ${i}`, () => wasm.decode_blob(q, true));
    run(`${name} byte ${i}, no digest`, () => wasm.decode_blob(q, false));
  }
}

// still decodes the fixtures bit-identically afterwards
const lines = readFileSync(join(dir, "expected.txt"), "utf8").split("\n").filter((l) => l.trim() && !l.startsWith("#"));
let ok = 0;
for (const line of lines) {
  const [name, want] = line.trim().split(/\s+/);
  if (wasm.sha256_f32_hex(wasm.decode_blob(readFileSync(join(dir, `${name}.blob`)), true)) === want) ok++;
}
console.log(`${tried} malformed inputs, ${refused} refused, ${traps.length} traps; fixtures afterwards ${ok}/${lines.length}`);
for (const t of traps.slice(0, 10)) console.log("TRAP", t);
process.exit(traps.length === 0 && ok === lines.length && refused > tried / 2 ? 0 : 1);
