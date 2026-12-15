// Numerical check of the "Upscaling" option: upscale.js (the shader's arithmetic in
// JavaScript) run over decoded data.
//
//   node web/globe/test/upscale.mjs OUT_DIR [OUT_DIR ...]
//
// Each OUT_DIR is what test/headless.mjs wrote (meta.json, region.f32 and, for
// ERA5-Land, preview.f32). The preview is a whole-globe lattice, so it exercises the
// wrap at 0/360 and the poles; the region is a box, whose outside counts as "not
// loaded". For bilinear and Catmull-Rom, on every field:
//   1. at every grid point the result is the grid value, bit for bit;
//   2. a place has a value exactly when its nearest grid point has one (the edge of
//      the data does not move), and the value is never below the smallest or above
//      the largest of the surrounding grid points that have a value;
//   3. where all surrounding points are exactly zero the result is exactly zero;
//   4. there is no step in the picture across the edges between grid cells, also
//      where Catmull-Rom gives way to linear next to missing points;
//   5. (whole-globe lattice) the same holds in the last column before 360 degrees and
//      in the rows next to the poles, the picture is continuous across 0/360, and the
//      bilinear result there matches a direct calculation with column 0 as the
//      neighbour of the last column.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { gridCell, sample } from "../upscale.js";

const dirs = process.argv.slice(2);
if (!dirs.length) { console.error("usage: node web/globe/test/upscale.mjs OUT_DIR [OUT_DIR ...]"); process.exit(2); }
let bad = 0;
const fail = (m) => { bad++; if (bad <= 20) console.log(`FAIL ${m}`); };
function rng(seed) { // mulberry32
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const bits = (x) => { const b = new Float32Array([x]); return new Uint32Array(b.buffer)[0]; };

function check(name, values, off, nx, ny, global) {
  const cell = gridCell(values, off, nx, ny, global), rand = rng(12345);
  const corners = (fx, fy) => {
    const x0 = Math.floor(fx), y0 = Math.floor(fy), out = [];
    for (const [a, b] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const c = cell(x0 + a, y0 + b); if (c === c) out.push(c); }
    return out;
  };
  const nearest = (fx, fy) => { const r = (x) => { const k = Math.round(x); return k - x === 0.5 && k % 2 ? k - 1 : k; }; return cell(r(fx), r(fy)); };
  for (const mode of [1, 2]) {
    const label = `${name}, ${mode === 1 ? "bilinear" : "Catmull-Rom"}`, before = bad;
    // 1. grid points
    let points = 0, withValue = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = cell(i, j), s = sample(cell, i, j, mode).value;
      points++;
      if (c === c) withValue++;
      if (!(c !== c ? s !== s : bits(s) === bits(c))) fail(`${label}: grid point ${i},${j} is ${c}, drawn as ${s}`);
    }
    // 2, 3. places in between
    const N = 300000;
    let drawn = 0, edge = 0, zeros = 0, limited = 0, maxOver = 0, cubicUsed = 0, partly = 0, range = 0;
    const one = (fx, fy) => {
      fx = Math.fround(fx); fy = Math.fround(fy);
      const s = sample(cell, fx, fy, mode), n = nearest(fx, fy);
      if ((n === n) !== (s.value === s.value)) return fail(`${label}: at ${fx},${fy} the nearest grid point ${n === n ? "has a" : "has no"} value but ${s.value} is drawn`);
      if (n !== n) return;
      drawn++;
      const cs = corners(fx, fy), lo = Math.min(...cs), hi = Math.max(...cs);
      if (cs.length < 4) edge++;
      if (!(s.value >= lo && s.value <= hi)) fail(`${label}: at ${fx},${fy} drawn ${s.value}, outside ${lo}..${hi}`);
      if (lo === 0 && hi === 0) { zeros++; if (s.value !== 0) fail(`${label}: at ${fx},${fy} all neighbours are 0 but ${s.value} is drawn`); }
      if (s.cubic === 1) cubicUsed++; else if (s.cubic > 0) partly++;
      if (s.plain < lo || s.plain > hi) { limited++; maxOver = Math.max(maxOver, lo - s.plain, s.plain - hi); }
      range = Math.max(range, hi - lo);
    };
    for (let k = 0; k < N; k++) one(rand() * (nx - 1), rand() * (ny - 1));
    if (global) {
      for (let k = 0; k < 20000; k++) one(nx - 1 + rand() * 0.999, rand() * (ny - 1));
      for (let k = 0; k < 20000; k++) one(rand() * nx * 0.9999, rand());
      for (let k = 0; k < 20000; k++) one(rand() * nx * 0.9999, ny - 2 + rand());
    }
    // 4. no step across the edges between cells
    const D = 1 / 1024;
    let crossings = 0, worstStep = 0, changes = 0;
    const across = (i, j, t, alongX) => {
      // alongX: the edge is the grid row j, crossed at column i + t; else the grid column i, crossed at row j + t
      const a = alongX ? sample(cell, i + t, j - D, mode) : sample(cell, i - D, j + t, mode);
      const b = alongX ? sample(cell, i + t, j + D, mode) : sample(cell, i + D, j + t, mode);
      if (a.value !== a.value || b.value !== b.value) return;
      let lo = Infinity, hi = -Infinity;
      for (let q = -2; q <= 2; q++) for (let r = -2; r <= 2; r++) { const c = cell(i + r, j + q); if (c === c) { lo = Math.min(lo, c); hi = Math.max(hi, c); } }
      const step = Math.abs(a.value - b.value), span = hi - lo;
      crossings++; worstStep = Math.max(worstStep, span ? step / span : 0);
      if ((a.cubic === 1) !== (b.cubic === 1)) changes++;
      if (step > 0.03 * span + 1e-5 * Math.max(1, Math.abs(a.value))) fail(`${label}: step across the cell edge at ${i},${j} (+${t}): ${a.value} | ${b.value}, local range ${span}`);
    };
    for (let k = 0; k < 200000; k++) {
      const i = 2 + Math.floor(rand() * (nx - 4)), j = 2 + Math.floor(rand() * (ny - 4));
      across(i, j, Math.fround(rand() * 0.999), rand() < 0.5);
    }
    let extra = "";
    if (global) {
      // 5. the meridian at 0/360
      let seam = 0, worst = 0;
      for (let k = 0; k < 20000; k++) {
        const j = 1 + Math.floor(rand() * (ny - 2)), t = Math.fround(rand() * 0.999);
        across(0, j, t, false); across(nx, j, t, false);
        const fy = j + t;
        const q = [values[off + j * nx + nx - 1], values[off + j * nx], values[off + (j + 1) * nx + nx - 1], values[off + (j + 1) * nx]];
        if (mode !== 1 || q.some((x) => x !== x)) continue;
        seam++;
        const tx = Math.fround(rand() * 0.999);
        const direct = q[0] * (1 - tx) * (1 - t) + q[1] * tx * (1 - t) + q[2] * (1 - tx) * t + q[3] * tx * t;
        const got = sample(cell, nx - 1 + tx, fy, 1).value, scale = Math.max(1, ...q.map(Math.abs));
        worst = Math.max(worst, Math.abs(got - direct) / scale);
        if (Math.abs(got - direct) > 1e-5 * scale) fail(`${label}: across 0/360 at row ${fy}: ${got}, direct ${direct}`);
      }
      extra = "; wrap at 0/360 and pole rows included" + (mode === 1 ? `, ${seam} places across 0/360 match a direct calculation within ${worst.toExponential(1)} (relative)` : "");
    }
    console.log(`${bad > before ? "FAIL" : "ok  "} ${label}: ${withValue} of ${points} grid points have a value, all reproduced bit for bit; ` +
      `${drawn} places in between all inside the surrounding values (${edge} next to a missing point, ${zeros} with all-zero neighbours drawn as exactly 0)` +
      (mode === 2 ? `; fully Catmull-Rom at ${cubicUsed}, partly at ${partly}; plain Catmull-Rom would have left the surrounding values at ${limited} places, by up to ${maxOver.toPrecision(3)} (largest local range ${range.toPrecision(3)})` : "") +
      `; ${crossings} cell-edge crossings` + (mode === 2 ? ` (${changes} of them between full Catmull-Rom and less)` : "") + `, largest step ${(100 * worstStep).toFixed(2)} % of the local range over 1/512 of a cell` + extra);
  }
}

for (const dir of dirs) {
  const meta = JSON.parse(readFileSync(join(dir, "meta.json"), "utf8"));
  const f32 = (name) => { const b = readFileSync(join(dir, name)); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
  const tag = `${meta.source} ${meta.var} ${meta.date}`;
  if (meta.preview) {
    const [steps, ny, nx] = meta.preview.shape, step = Math.min(3, steps - 1);
    check(`${tag}, whole-globe preview lattice ${ny} x ${nx} (step ${step})`, f32("preview.f32"), step * ny * nx, nx, ny, true);
  }
  const [, ny, nx] = meta.region.shape;
  check(`${tag}, box ${ny} x ${nx} at full resolution (first hour)`, f32("region.f32"), 0, nx, ny, false);
}
console.log(bad ? `${bad} check(s) failed` : "all checks passed");
process.exit(bad ? 1 : 0);
