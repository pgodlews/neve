// Soil profile at a point, from ERA5-Land's four soil layers. ERA5-Land has no vertical
// axis: each layer of soil water (swvl1..4, m³/m³) and soil temperature (stl1..4, K) is
// a variable of its own, one NVPK pack per month. A point's time series needs, per
// pack, the chunk that holds the point: its detail blobs for the days wanted (next to
// each other in the file, one request) and each day's base blob. Plain ES module, no
// DOM: also used by the Node check test/point_series.mjs.

/** The model's soil layers, top and bottom in cm below the surface. */
export const SOIL_LAYERS = [{ top: 0, bottom: 7 }, { top: 7, bottom: 28 }, { top: 28, bottom: 100 }, { top: 100, bottom: 289 }];
export const SOIL_QUANTITIES = [
  { stem: "swvl", name: "Soil water", unit: "m³/m³", offset: 0, cmap: "viridis", digits: 3 },
  { stem: "stl", name: "Soil temperature", unit: "°C", offset: -273.15, cmap: "turbo", digits: 1 },
];
/** {stem, n} for swvl1..4 and stl1..4, else null. */
export function soilLayer(v) {
  const m = /^(swvl|stl)([1-4])$/.exec(v);
  return m ? { stem: m[1], n: +m[2] } : null;
}
/** Grid row and column nearest to a place. */
export function cellOf(grid, lat, lon) {
  return {
    row: Math.min(grid.ny - 1, Math.max(0, Math.round((90 - lat) / grid.d))),
    col: ((Math.round((((lon % 360) + 360) % 360) / grid.d) % grid.nx) + grid.nx) % grid.nx,
  };
}
/** The cell with a value nearest to (row, col) within the chunk `u`, looking at most
 *  `reach` cells away (distances with the east-west spacing shrunk by cos latitude);
 *  `values` is one chunk-day (24 x rows x cols). Null when there is none: sea. */
export function snapToLand(values, u, grid, row, col, reach = 5) {
  const nx = u.x1 - u.x0, ny = u.y1 - u.y0;
  const k = Math.cos(((90 - row * grid.d) * Math.PI) / 180);
  let best = null;
  for (let y = Math.max(u.y0, row - reach); y < Math.min(u.y1, row + reach + 1); y++) {
    for (let x = Math.max(u.x0, col - reach); x < Math.min(u.x1, col + reach + 1); x++) {
      const v = values[(y - u.y0) * nx + (x - u.x0)]; // hour 0: the sea mask does not change
      if (v !== v) continue;
      const d = Math.hypot(y - row, (x - col) * k);
      if (d <= reach && (!best || d < best.cells)) best = { row: y, col: x, cells: d };
    }
  }
  return best;
}

const seriesCache = new Map(); // `${handle key}|${row}|${col}` -> {values, have}
/** Hourly values of one variable-month at one grid cell for the days asked: fetches
 *  the days not yet in memory (`cached(h, day, unit)` may supply chunk-days the page
 *  already holds). Returns {values (24 per day of the month, NaN where not loaded or
 *  no data), fetchedDays, memoryDays}. */
export async function pointSeries(source, h, days, row, col, cached) {
  const u = source.unitAt(row, col), key = `${h.key}|${row}|${col}`;
  let s = seriesCache.get(key);
  if (!s) {
    s = { values: new Float32Array(h.nDays * 24).fill(NaN), have: new Set() };
    seriesCache.set(key, s);
    if (seriesCache.size > 200) seriesCache.delete(seriesCache.keys().next().value);
  }
  const nx = u.x1 - u.x0, ny = u.y1 - u.y0, at = (row - u.y0) * nx + (col - u.x0);
  const take = (day, values) => {
    if (values) for (let t = 0; t < 24; t++) s.values[day * 24 + t] = values[t * ny * nx + at];
    s.have.add(day);
  };
  const need = [];
  let memoryDays = 0;
  for (const d of days) {
    if (s.have.has(d)) { memoryDays++; continue; }
    const c = cached?.(h, d, u);
    if (c !== undefined) { take(d, c); memoryDays++; } else need.push(d);
  }
  if (need.length) {
    const got = await source.loadUnitDays(h, need, u, "point");
    need.forEach((d, i) => take(d, got[i]?.values ?? null));
  }
  source.net.telemetry.cache("point", memoryDays, need.length);
  return { values: s.values, fetchedDays: need.length, memoryDays };
}
