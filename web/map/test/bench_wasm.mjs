// Time the wasm decoder per tile-day on the blobs headless.mjs saved (single thread,
// min of --repeat runs per tile-day, same method as compare_neve_rs.py).
//   node web/map/test/bench_wasm.mjs OUT_DIR [--repeat 5] [--wasm path/to/neve_wasm_bg.wasm]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const wasm = await import(join(here, "../wasm/neve_wasm.js"));
wasm.initSync({ module: readFileSync(opt("wasm", join(here, "../wasm/neve_wasm_bg.wasm"))) });
const out = argv[0], repeat = +opt("repeat", 5);
const meta = JSON.parse(readFileSync(join(out, "tiles.json"), "utf8"));
const buf = new Uint8Array(readFileSync(join(out, "blobs.bin")));
const perTile = (idx) => idx.map((t) => {
  const [o, n] = meta.spans[t];
  const b = buf.subarray(o, o + n);
  let best = Infinity;
  for (let k = 0; k < repeat; k++) {
    const t0 = performance.now();
    wasm.decode_blob(b, true);
    best = Math.min(best, performance.now() - t0);
  }
  return best;
});
const med = (a) => { const s = a.slice().sort((x, y) => x - y); return s[s.length >> 1]; };
const sum = (a) => a.reduce((x, y) => x + y, 0);
for (const [name, idx] of [["Europe", meta.tiles.filter((t) => t.eu).map((t) => t.tile)], ["globe", [...Array(256).keys()]]]) {
  const ms = perTile(idx);
  console.log(`wasm (Node ${process.version}), ${name} (${ms.length} tile-days): median ${med(ms).toFixed(2)} ms, ` +
    `mean ${(sum(ms) / ms.length).toFixed(2)} ms, sum ${sum(ms).toFixed(0)} ms (min of ${repeat})`);
}
