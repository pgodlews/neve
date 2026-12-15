// Upscaling: how the data layer is drawn between grid points when the "Upscaling"
// option is on. This file is the arithmetic of the shader (smoothAt in renderer.js) in
// JavaScript, with the same steps in single precision; test/upscale.mjs runs it over
// decoded data to check what the option promises. Plain ES module, no DOM.
//
// - Values are interpolated, then coloured (never the colours).
// - Whether a place has a value is decided by its nearest grid point alone: the edge
//   of the data (a coast in ERA5-Land, the edge of what is loaded) does not move.
// - "bilinear": the four surrounding grid points; points without a value are left out
//   and the weights of the others scaled up.
// - "bicubic": Catmull-Rom (it passes through the grid values), along each of the four
//   rows around the place and then across the four row results. A row with all four
//   points uses Catmull-Rom, clamped to its two middle points; a row with a point
//   missing falls back to linear between its middle points. Across the rows, the
//   Catmull-Rom result, clamped to the two middle row results, is blended with the
//   linear one by how complete the rows are: fully Catmull-Rom where all sixteen
//   points have a value, fully linear at a place whose row neighbours are missing, so
//   there is no step where the method changes next to missing points.
// - In both modes the result stays between the smallest and largest of the (up to
//   four) surrounding grid points: no overshoot, and four zeros give exactly zero.

const f = Math.fround;
export const MODES = { off: 0, bilinear: 1, bicubic: 2 };
export const MODE_NAMES = { 1: "bilinear", 2: "Catmull-Rom" };

/** What "auto" picks: Catmull-Rom for fields that vary smoothly, bilinear for
 *  everything else (intermittent or zero-bounded fields such as precipitation, snow,
 *  cloud, CAPE and gusts, and fields that follow sharp land properties such as soil
 *  water and albedo). */
export const AUTO_BICUBIC = new Set([
  "t2m", "d2m", "skt", "sst", "msl", "sp", "tcwv",
  "ssrd", "ssr", "strd", "str", "slhf", "sshf",
  "stl1", "stl2", "stl3", "stl4",
  "u10", "v10", "u100", "v100",
]);
/** Shader mode (0, 1, 2) for a setting ("off", "bilinear", "bicubic", "auto") and variable. */
export function resolveMode(setting, variable) {
  if (setting === "auto") return AUTO_BICUBIC.has(variable) ? 2 : 1;
  return MODES[setting] ?? 0;
}

/** Catmull-Rom weights of the four points around t in 0..1. */
export function catmullRom(t) {
  const t2 = f(t * t), t3 = f(t2 * t);
  return [
    f(f(f(-0.5 * t3) + t2) - f(0.5 * t)),
    f(f(f(1.5 * t3) - f(2.5 * t2)) + 1),
    f(f(f(-1.5 * t3) + f(2 * t2)) + f(0.5 * t)),
    f(f(0.5 * t3) - f(0.5 * t2)),
  ];
}
/** A grid as a function (i, j) -> value, NaN where there is none. `values` holds ny
 *  rows of nx from `off`. global: columns wrap around and a row beyond a pole is the
 *  row on the other side of it (the shader's cellAt); otherwise points outside the
 *  array have no value (like data that is not loaded). */
export function gridCell(values, off, nx, ny, global = true) {
  return (i, j) => {
    if (global) {
      if (j < 0) { j = -j; i += nx / 2; }
      if (j > ny - 1) { j = 2 * (ny - 1) - j; i += nx / 2; }
      i = ((i % nx) + nx) % nx;
    } else if (i < 0 || j < 0 || i >= nx || j >= ny) return NaN;
    return values[off + j * nx + i];
  };
}
const roundEven = (x) => { const r = Math.round(x); return r - x === 0.5 && r % 2 ? r - 1 : r; };

/** The value drawn at grid coordinates (fx, fy): {value (NaN: nothing is drawn), lo,
 *  hi (smallest and largest of the surrounding points with a value), cubic (the share
 *  of Catmull-Rom across the rows, 0..1), plain (plain Catmull-Rom without any
 *  clamping, when all sixteen points have a value)}. mode: 1 bilinear, 2 Catmull-Rom. */
export function sample(cell, fx, fy, mode) {
  fx = f(fx); fy = f(fy);
  const near = cell(roundEven(fx), roundEven(fy));
  if (near !== near) return { value: NaN };
  const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = f(fx - x0), ty = f(fy - y0);
  const cubic = mode > 1.5, cx = catmullRom(tx), cy = catmullRom(ty);
  const first = cubic ? 0 : 1, last = cubic ? 4 : 3;
  const dot = (w, p) => f(f(f(f(w[0] * p[0]) + f(w[1] * p[1])) + f(w[2] * p[2])) + f(w[3] * p[3]));
  const clamp = (x, a, b) => Math.min(Math.max(x, Math.min(a, b)), Math.max(a, b));
  let lo = near, hi = near, whole = cubic;
  const r = [0, 0, 0, 0], om = [0, 0, 0, 0], plain = [0, 0, 0, 0];
  for (let b = first; b < last; b++) {
    const p = [0, 0, 0, 0], ok = [0, 0, 0, 0];
    for (let a = first; a < last; a++) {
      const c = cell(x0 - 1 + a, y0 - 1 + b);
      if (c === c) { p[a] = c; ok[a] = 1; } else whole = false;
    }
    const w1 = f(f(1 - tx) * ok[1]), w2 = f(tx * ok[2]);
    let w = f(w1 + w2), v = 0;
    if (w > 0) v = f(f(f(w1 * p[1]) + f(w2 * p[2])) / w);
    if (ok[1] && ok[2]) {
      w = 1;
      if (cubic && ok[0] && ok[3]) v = dot(cx, p);
      plain[b] = v;
      v = clamp(v, p[1], p[2]);
    }
    r[b] = v; om[b] = w;
    if (b === 1 || b === 2) for (const a of [1, 2]) if (ok[a]) { lo = Math.min(lo, p[a]); hi = Math.max(hi, p[a]); }
  }
  const u1 = f(f(1 - ty) * om[1]), u2 = f(ty * om[2]);
  let v = f(f(f(u1 * r[1]) + f(u2 * r[2])) / f(u1 + u2));
  const m = f(f(f(om[0] * om[1]) * om[2]) * om[3]);
  if (cubic && m > 0) v = f(v + f(m * f(clamp(dot(cy, r), r[1], r[2]) - v)));
  return { value: Math.min(Math.max(v, lo), hi), lo, hi, cubic: cubic ? m : 0, plain: whole ? dot(cy, plain) : undefined };
}
