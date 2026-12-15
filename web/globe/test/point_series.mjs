// Headless check of the soil profile's data path (soil-data.js with the page's own
// modules): the hourly series of the eight ERA5-Land soil variables at one grid cell.
//
//   node web/globe/test/point_series.mjs OUT_DIR [--lat 48.4] [--lon 23.2]
//        [--date 2024-06-21] [--profile compact] [--base http://127.0.0.1:8765]
//
// Reads through web/globe/serve.py (which must be running). First the day, the way the
// panel does it: every pack opened without its index, one index record, one base blob
// and one detail blob per variable. Then the whole month (packs opened with their
// index). Writes point_day.f32 (8 x 24), point_month.f32 (8 x hours of the month) and
// point.json for compare_point.py, which reads the same cells with CloudPack.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Net, Telemetry } from "../net.js";
import { SOURCES } from "../sources.js";
import { runJob } from "../decode-ops.js";
import { SOIL_LAYERS, SOIL_QUANTITIES, cellOf, snapToLand, pointSeries } from "../soil-data.js";

const here = dirname(fileURLToPath(import.meta.url));
const wasm = await import(join(here, "../wasm/neve_wasm.js"));
wasm.initSync({ module: readFileSync(join(here, "../wasm/neve_wasm_bg.wasm")) });

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const out = argv[0] && !argv[0].startsWith("--") ? argv[0] : null;
if (!out) { console.error("usage: node web/globe/test/point_series.mjs OUT_DIR [options]"); process.exit(2); }
mkdirSync(out, { recursive: true });
const lat = +opt("lat", "48.4"), lon = +opt("lon", "23.2"), date = opt("date", "2024-06-21"), profile = opt("profile", "compact");
const base = opt("base", "http://127.0.0.1:8765"), month = date.slice(0, 7), day = +date.slice(8, 10) - 1;

const tel = new Telemetry(100000), net = new Net(tel, (url, init) => fetch(url.startsWith("/") ? base + url : url, init));
const decode = async (job) => { const t0 = performance.now(); const values = runJob(wasm, job); return { values, ms: performance.now() - t0 }; };
const src = new SOURCES["era5-land"]({ net, decode, route: "proxy" });
const vars = SOIL_QUANTITIES.flatMap((q) => SOIL_LAYERS.map((_, i) => `${q.stem}${i + 1}`));
const cost = (b0, r0) => `${tel.bytes - b0} B in ${tel.requests - r0} request(s)`;

await Promise.all(vars.map((v) => src.months(v, profile))); // listings, not part of the cost below
// the day, with packs opened without their index
let b0 = tel.bytes, r0 = tel.requests, t0 = performance.now();
const lazy = await Promise.all(vars.map((v) => src.open(v, profile, month, { lazy: true })));
const c = cellOf(src.grid, lat, lon), u = src.unitAt(c.row, c.col);
await src.prepare(lazy[0], [day], u);
if (src.unitEmpty(lazy[0], day, u)) { console.error("no soil in this chunk: sea"); process.exit(1); }
const chunk = (await src.loadUnitDays(lazy[0], [day], u, "point"))[0].values;
const cell = snapToLand(chunk, u, src.grid, c.row, c.col);
if (!cell) { console.error("no land cell within reach of this point"); process.exit(1); }
const dayOut = new Float32Array(vars.length * 24);
for (const [i, h] of lazy.entries()) dayOut.set((await pointSeries(src, h, [day], cell.row, cell.col)).values.subarray(day * 24, day * 24 + 24), i * 24);
console.log(`cell row ${cell.row}, column ${cell.col} (${(90 - cell.row * 0.1).toFixed(1)} N, ${(cell.col * 0.1).toFixed(1)} E), ` +
  `${(cell.cells * 0.1).toFixed(2)} deg from ${lat}, ${lon}`);
console.log(`day ${date}, 8 variables x 24 hours, packs opened without their index: ${cost(b0, r0)}, ${(performance.now() - t0).toFixed(0)} ms`);
const dayCost = { bytes: tel.bytes - b0, requests: tel.requests - r0 };

// the month, with whole indexes (a different source object, so nothing is reused)
const src2 = new SOURCES["era5-land"]({ net, decode, route: "proxy" });
b0 = tel.bytes; r0 = tel.requests; t0 = performance.now();
const full = await Promise.all(vars.map((v) => src2.open(v, profile, month)));
const hours = full[0].nDays * 24, days = Array.from({ length: full[0].nDays }, (_, i) => i);
const monthOut = new Float32Array(vars.length * hours);
await Promise.all(full.map(async (h, i) => {
  // a fresh key, so the series cache of the day read above is not what is compared
  monthOut.set((await pointSeries(src2, { ...h, key: `${h.key}|month` }, days, cell.row, cell.col)).values, i * hours);
}));
console.log(`month ${month}, 8 variables x ${hours} hours, packs opened with their index: ${cost(b0, r0)}, ${(performance.now() - t0).toFixed(0)} ms`);
writeFileSync(join(out, "point_day.f32"), Buffer.from(dayOut.buffer));
writeFileSync(join(out, "point_month.f32"), Buffer.from(monthOut.buffer));
writeFileSync(join(out, "point.json"), JSON.stringify({
  repo: src.repo, month, day, row: cell.row, col: cell.col, hours, vars,
  paths: Object.fromEntries(lazy.map((h) => [h.v, h.path])), profiles: Object.fromEntries(lazy.map((h) => [h.v, h.profile])),
  dayCost, monthCost: { bytes: tel.bytes - b0, requests: tel.requests - r0 },
}, null, 1));
const k = vars.indexOf("swvl1"), k2 = vars.indexOf("stl1");
console.log(`swvl1 at 12 UTC: ${dayOut[k * 24 + 12]} m3/m3; stl1 at 12 UTC: ${dayOut[k2 * 24 + 12]} K; wrote ${out}/point.json`);
