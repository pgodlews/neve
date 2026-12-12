// Headless end-to-end check of the map's data path, with the page's own modules
// (neve.js for discovery / ranged reads / index parsing, the wasm decoder the workers
// load). Reads from Hugging Face, so it needs network access.
//
//   node web/map/test/headless.mjs [OUT_DIR] [--var t2m] [--profile standard]
//        [--date 1979-01-15] [--concurrency 12] [--no-cdn]
//
// 1. lists the dataset (tree API), opens the month pack (first 256 KiB), checks it;
// 2. fetches one day over Europe (lon -25..45, lat 34..72) and then the rest of the
//    globe, measuring bytes, requests and wall time, decoding every tile-day in wasm
//    (single thread, timed per tile-day);
// 3. assembles the globe day and compares its SHA-256 with the month manifest's
//    decoded_sha256 (written by the encoder when it built the file);
// 4. with OUT_DIR: writes blobs.bin + tiles.json (spans, wasm output SHA-256 per tile,
//    sample values) for compare_neve_rs.py, which decodes the same bytes natively.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import * as N from "../neve.js";

const here = dirname(fileURLToPath(import.meta.url));
const wasm = await import(join(here, "../wasm/neve_wasm.js"));
wasm.initSync({ module: readFileSync(join(here, "../wasm/neve_wasm_bg.wasm")) });

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const out = argv[0] && !argv[0].startsWith("--") ? argv[0] : null;
const v = opt("var", "t2m"), profile = opt("profile", "standard"), date = opt("date", "1979-01-15");
const conc = +opt("concurrency", 12);
const month = date.slice(0, 7), tier = N.PROFILES[profile][v];
const EUROPE = [-25, 34, 45, 72];

const log = (...a) => console.log(...a);
const ms = (t) => `${t.toFixed(0)} ms`;
const now = () => performance.now();

const f = new N.Fetcher({ followCdn: !argv.includes("--no-cdn") });
let t0 = now();
const cat = await N.discover(f);
const months = await N.monthsOf(f, month.slice(0, 4));
log(`discovery: ${cat.years.length} years (${cat.years[0]}..${cat.years.at(-1)}), ` +
  `${months.length} months published in ${month.slice(0, 4)}, ${f.requests} requests, ${ms(now() - t0)}`);
if (!months.includes(month)) throw new Error(`${month} not published`);

const path = N.packPath(v, tier, month);
let b0 = f.bytes, r0 = f.requests;
t0 = now();
const pack = await N.openPack(f, path);
const tIndex = now() - t0, bIndex = f.bytes - b0;
log(`index: ${path}, ${pack.nDays} days, header+index ${pack.data0} B, fetched ${bIndex} B in ${f.requests - r0} request(s), ${ms(tIndex)}`);
const d = pack.dates.indexOf(date);
if (d < 0) throw new Error(`${date} not in ${path}`);

const decoded = new Map(), timing = new Map(), blobs = new Map();
async function load(tiles) {
  const b0 = f.bytes, r0 = f.requests, t0 = now();
  const queue = tiles.slice();
  const fetched = [];
  await Promise.all(Array.from({ length: conc }, async () => {
    for (let t; (t = queue.shift()) !== undefined;) {
      fetched.push([t, await N.fetchTileDays(f, pack, t, d)]);
    }
  }));
  const tFetch = now() - t0;
  let dec = 0;
  for (const [t, job] of fetched) {
    if (wasm.index_digest(job.keys[0], job.bytes) !== job.digests[0]) throw new Error(`tile ${t}: index digest`);
    const s = now();
    const y = wasm.decode_span(job.bytes, Uint32Array.from(job.lengths), true);
    const e = now() - s;
    dec += e;
    decoded.set(t, y); timing.set(t, e); blobs.set(t, job.bytes);
  }
  return { tiles: tiles.length, bytes: f.bytes - b0, requests: f.requests - r0, fetchMs: tFetch, decodeMs: dec };
}

const eu = N.tilesForBox(...EUROPE);
const rEu = await load(eu);
log(`Europe day (${EUROPE.join(", ")}): ${rEu.tiles} tiles, ${rEu.bytes} B in ${rEu.requests} requests, ` +
  `fetch wall ${ms(rEu.fetchMs)} (concurrency ${conc}), wasm decode ${ms(rEu.decodeMs)} single-thread ` +
  `(${(rEu.decodeMs / rEu.tiles).toFixed(1)} ms per tile-day)`);

const rest = [...Array(N.NTILES).keys()].filter((t) => !decoded.has(t));
const rRest = await load(rest);
const all = { tiles: 256, bytes: rEu.bytes + rRest.bytes, requests: rEu.requests + rRest.requests };
log(`rest of the globe: ${rRest.tiles} tiles, ${rRest.bytes} B in ${rRest.requests} requests, fetch wall ${ms(rRest.fetchMs)}`);
// a cold whole-globe day on its own (fresh fetcher, index included)
const g = new N.Fetcher({ followCdn: !argv.includes("--no-cdn") });
t0 = now();
const pack2 = await N.openPack(g, path);
const q = [...Array(N.NTILES).keys()];
await Promise.all(Array.from({ length: conc }, async () => {
  for (let t; (t = q.shift()) !== undefined;) await N.fetchTileDays(g, pack2, t, d);
}));
const tGlobe = now() - t0;
log(`whole globe, cold (index + 256 tile-days): ${g.bytes} B in ${g.requests} requests, fetch wall ${ms(tGlobe)} (concurrency ${conc})`);

// assemble the day and compare with the manifest
const day = new Float32Array(24 * N.NY * N.NX);
for (const [t, y] of decoded) {
  const b = N.tileBounds(t);
  for (let h = 0; h < 24; h++) for (let r = 0; r < b.ny; r++) {
    day.set(y.subarray((h * b.ny + r) * b.nx, (h * b.ny + r + 1) * b.nx), (h * N.NY + b.y0 + r) * N.NX + b.x0);
  }
}
const sha = createHash("sha256").update(new Uint8Array(day.buffer)).digest("hex");
const man = await f.json(`${N.HF_FILES}manifests/${month.slice(0, 4)}/${month}.json`);
const want = man.days.find((x) => x.var === v && x.tier === tier && x.date === date);
const okDay = want && want.decoded_sha256 === sha;
log(`globe day SHA-256 ${sha} vs manifest decoded_sha256 ${want?.decoded_sha256}: ${okDay ? "MATCH" : "MISMATCH"}`);
const encSha = createHash("sha256");
for (let t = 0; t < 256; t++) encSha.update(blobs.get(t));
const okEnc = want && want.encoded_sha256 === encSha.digest("hex");
log(`fetched blobs vs manifest encoded_sha256: ${okEnc ? "MATCH" : "MISMATCH"}`);

// sample values (London, Paris, Warsaw, Reykjavik, 180E Pacific, Sydney) at hours 0 and 12
const pts = [[51.5, -0.12], [48.85, 2.35], [52.23, 21.01], [64.15, -21.94], [0, 180], [-33.87, 151.21]];
const samples = [];
for (const [lat, lon] of pts) for (const h of [0, 12]) {
  const gi = N.gridIndex(lat, lon), t = N.tileOf(gi.row, gi.col), b = N.tileBounds(t);
  const val = decoded.get(t)[h * b.ny * b.nx + (gi.row - b.y0) * b.nx + (gi.col - b.x0)];
  samples.push({ lat, lon, row: gi.row, col: gi.col, hour: h, tile: t, value: val });
}
for (const s of samples.filter((s) => s.hour === 12)) log(`  ${s.lat},${s.lon} -> row ${s.row} col ${s.col} tile ${s.tile} 12 UTC: ${s.value} ${N.UNITS[v]}`);

if (out) {
  mkdirSync(out, { recursive: true });
  const spans = [], tiles = [];
  let o = 0;
  for (let t = 0; t < 256; t++) {
    const b = blobs.get(t);
    spans.push([o, b.length]); o += b.length;
    tiles.push({ tile: t, eu: eu.includes(t), wasm_sha256: createHash("sha256").update(new Uint8Array(decoded.get(t).buffer)).digest("hex"), wasm_ms: timing.get(t) });
  }
  const buf = Buffer.concat([...Array(256).keys()].map((t) => blobs.get(t)));
  writeFileSync(join(out, "blobs.bin"), buf);
  writeFileSync(join(out, "tiles.json"), JSON.stringify({ path, date, day: d, spans, tiles, samples }, null, 1));
  log(`wrote ${out}/blobs.bin (${buf.length} B) and tiles.json`);
}
process.exit(okDay && okEnc ? 0 : 1);
