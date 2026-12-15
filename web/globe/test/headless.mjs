// Headless check of the globe's data path with the page's own modules (sources.js,
// nvpk.js, net.js, decode-ops.js and the WebAssembly decoder the workers load).
//
//   node web/globe/test/headless.mjs OUT_DIR [--source era5-land|era5] [--var t2m]
//        [--profile compact] [--date 2024-04-08] [--hours 10,14]
//        [--box 35,60,-10,30]            (south,north,west,east in degrees)
//        [--via proxy|hub|local] [--base http://127.0.0.1:8765] [--local DIR]
//
// --via proxy (default) reads through web/globe/serve.py, which must be running;
// --via hub reads from huggingface.co directly (public datasets); --via local reads a
// copy of the repository's files under DIR (no network at all).
//
// ERA5-Land: opens the month pack, reads the 0.4-degree preview of the day from the
// base band, then the box at full resolution (detail blobs decoded on top of the base
// blobs already fetched), and writes preview.f32, region.f32 and meta.json for
// compare_python.py, which reads the same things with neve.cloudpack.CloudPack.
// ERA5: reads the tile-days the box touches and writes region.f32 the same way.
import { readFileSync, writeFileSync, mkdirSync, openSync, readSync, closeSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { Net, Telemetry } from "../net.js";
import { SOURCES } from "../sources.js";
import { runJob } from "../decode-ops.js";

const here = dirname(fileURLToPath(import.meta.url));
const wasm = await import(join(here, "../wasm/neve_wasm.js"));
wasm.initSync({ module: readFileSync(join(here, "../wasm/neve_wasm_bg.wasm")) });

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const out = argv[0] && !argv[0].startsWith("--") ? argv[0] : null;
if (!out) { console.error("usage: node web/globe/test/headless.mjs OUT_DIR [options]"); process.exit(2); }
mkdirSync(out, { recursive: true });
const srcId = opt("source", "era5-land"), v = opt("var", "t2m"), profile = opt("profile", "compact");
const date = opt("date", "2024-04-08"), month = date.slice(0, 7), day = +date.slice(8, 10) - 1;
const [h0, h1] = opt("hours", "10,14").split(",").map(Number);
const [south, north, west, east] = opt("box", "35,60,-10,30").split(",").map(Number);
const via = opt("via", "proxy"), base = opt("base", "http://127.0.0.1:8765"), local = opt("local");

// fetch for Node: absolute URLs for the proxy, or files under --local
const fetchImpl = via === "local" ? async (url, init = {}) => {
  const m = /\/hf\/(resolve|tree)\/[^/]+\/[^/]+\/?(.*)$/.exec(url);
  if (m[1] === "tree") return new Response("[]", { status: 200 });
  const file = join(local, m[2]);
  let size;
  try { size = statSync(file).size; } catch { return new Response("", { status: 404 }); }
  const [, a, b] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range);
  const n = Math.min(+b, size - 1) - +a + 1, buf = Buffer.alloc(n), fd = openSync(file, "r");
  readSync(fd, buf, 0, n, +a); closeSync(fd);
  return new Response(buf, { status: 206, headers: { "content-range": `bytes ${a}-${+a + n - 1}/${size}` } });
} : (url, init) => fetch(url.startsWith("/") ? base + url : url, init);

const tel = new Telemetry(100000), net = new Net(tel, fetchImpl);
const decode = async (job) => {
  const t0 = performance.now();
  const values = runJob(wasm, job);
  return { values, ms: performance.now() - t0 };
};
const src = new SOURCES[srcId]({ net, decode, route: via === "hub" ? "hub" : "proxy" });
if (via === "local") src.months = async () => new Map([[month, profile]]); // no listing without a server

const sha = (a) => createHash("sha256").update(Buffer.from(a.buffer, a.byteOffset, a.byteLength)).digest("hex");
const log = (...a) => console.log(...a);
const cost = (b0, r0) => `${tel.bytes - b0} B in ${tel.requests - r0} request(s)`;
const G = src.grid;

let b0 = tel.bytes, r0 = tel.requests, t0 = performance.now();
if (via !== "local") {
  const cat = await src.catalog(), ms = await src.months(v, profile);
  log(`catalog: profiles ${Object.entries(cat.profiles).map(([p, s]) => `${p} (${s.size} variables)`).join(", ")}; ` +
    `${v}/${profile}: ${ms.size} months, ${[...ms.keys()][0]} to ${[...ms.keys()].at(-1)}; ${cost(b0, r0)}, ${(performance.now() - t0).toFixed(0)} ms`);
}
b0 = tel.bytes; r0 = tel.requests; t0 = performance.now();
const h = await src.open(v, profile, month);
log(`open ${h.path}: profile read ${h.profile}${h.profile !== h.requested ? ` (requested ${h.requested})` : ""}, ` +
  `${h.nDays} days, bound ±${h.eb}, ${cost(b0, r0)}, ${(performance.now() - t0).toFixed(0)} ms`);

const meta = { source: srcId, repo: src.repo, path: h.path, var: v, profile: h.profile, date, day, via };

if (src.coarse) {
  b0 = tel.bytes; r0 = tel.requests; t0 = performance.now();
  const c = await src.loadCoarse(h, day);
  log(`preview of ${date}: ${c.steps} x ${c.ny} x ${c.nx} lattice (every ${c.stepHours} h, ${(G.d * c.stepHours).toFixed(1)} deg), ` +
    `${c.chunks} base blobs, ${cost(b0, r0)}, ${(performance.now() - t0).toFixed(0)} ms wall, decode ${c.decodeMs.toFixed(0)} ms`);
  writeFileSync(join(out, "preview.f32"), Buffer.from(c.values.buffer));
  meta.preview = { shape: [c.steps, c.ny, c.nx], t0: day * 24, t1: day * 24 + 24, sha256: sha(c.values), bytes: tel.bytes - b0, requests: tel.requests - r0 };
}

// the box at full resolution: rows y0..y1 and columns x0..x1 (end exclusive; columns
// may be negative for longitudes west of Greenwich and wrap around)
const y0 = Math.max(0, Math.round((90 - north) / G.d)), y1 = Math.min(G.ny, Math.round((90 - south) / G.d) + 1);
const x0 = Math.round(west / G.d), x1 = Math.round(east / G.d) + 1;
const ny = y1 - y0, nx = x1 - x0, nt = h1 - h0;
const region = new Float32Array(nt * ny * nx).fill(NaN);
const units = src.units.filter((u) => u.y0 < y1 && u.y1 > y0 && [-1, 0, 1].some((k) => u.x0 + k * G.nx < x1 && u.x1 + k * G.nx > x0));
b0 = tel.bytes; r0 = tel.requests; t0 = performance.now();
let decodeMs = 0, empty = 0, reused = 0;
const queue = units.slice();
await Promise.all(Array.from({ length: 16 }, async () => {
  for (let u; (u = queue.shift());) {
    const r = await src.loadUnit(h, day, u);
    if (!r) { empty++; continue; }
    decodeMs += r.decodeMs; reused += r.reusedBase ? 1 : 0;
    const uy = u.y1 - u.y0, ux = u.x1 - u.x0;
    for (let t = h0; t < h1; t++) for (let y = Math.max(y0, u.y0); y < Math.min(y1, u.y1); y++) {
      for (let k = -1; k <= 1; k++) {
        const a = Math.max(x0, u.x0 + k * G.nx), b = Math.min(x1, u.x1 + k * G.nx);
        if (a >= b) continue;
        const s = (t * uy + (y - u.y0)) * ux + (a - k * G.nx - u.x0);
        region.set(r.values.subarray(s, s + (b - a)), ((t - h0) * ny + (y - y0)) * nx + (a - x0));
      }
    }
  }
}));
log(`box ${south}..${north} N, ${west}..${east} E, hours ${h0}..${h1 - 1}: ${nt} x ${ny} x ${nx} values from ${units.length} ${src.unitName}s ` +
  `(${empty} without data${src.coarse ? `, ${reused} decoded on base blobs already in memory` : ""}), ${cost(b0, r0)}, ` +
  `${(performance.now() - t0).toFixed(0)} ms wall, decode ${decodeMs.toFixed(0)} ms`);
writeFileSync(join(out, "region.f32"), Buffer.from(region.buffer));
meta.region = { t0: day * 24 + h0, t1: day * 24 + h1, y0, y1, x0, x1, shape: [nt, ny, nx], sha256: sha(region), bytes: tel.bytes - b0, requests: tel.requests - r0,
  units: units.map((u) => u.id) };
let finite = 0, sum = 0;
for (const x of region) if (x === x) { finite++; sum += x; }
log(`region: ${finite} of ${region.length} values are numbers, mean ${(sum / finite).toFixed(4)}; sha256 ${meta.region.sha256.slice(0, 16)}…`);
meta.telemetry = tel.summary();
writeFileSync(join(out, "meta.json"), JSON.stringify(meta, null, 1));
log(`total: ${tel.bytes} B in ${tel.requests} requests; wrote ${out}/meta.json`);
