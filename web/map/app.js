// Névé ERA5 map overlay: reads month packs from Hugging Face with HTTP range requests
// (index once per month file, then only the tile-days in view), decodes them in a pool
// of WebAssembly workers and draws one hour at a time on a MapLibre map.
import * as N from "./neve.js";
import { DecoderPool } from "./pool.js";
import { GridOverlay, MISSING } from "./overlay.js";
import { lut } from "./colormaps.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

const OSM_STYLE = {
  version: 8,
  sources: {
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors',
    },
  },
  layers: [{ id: "osm", type: "raster", source: "osm" }],
};
const CREDIT =
  'ERA5 via <a href="https://huggingface.co/datasets/pgodlews/neve-era5" target="_blank">Névé</a> ' +
  "(error-bounded compression of ERA5, Hersbach et al. 2020). " +
  "Contains modified Copernicus Climate Change Service information.";

const MAX_CACHED_TILES = 512;  // decoded tile-days kept (about 0.4 MB each)
const FETCH_CONCURRENCY = 16; // concurrent range requests (HTTP/2 to the CDN)

const fetcher = new N.Fetcher();
const pool = new DecoderPool();
const overlay = new GridOverlay();
const grid = new Float32Array(N.NY * N.NX);

const state = {
  v: params.get("var") || "t2m",
  profile: params.get("profile") || "standard",
  year: null, month: null, day: 0, hour: +(params.get("hour") ?? 12),
  range: null, playing: false,
};
let catalog = null;           // {years, vars: {tier: Set}}
const monthsCache = new Map(); // year -> Promise<[YYYY-MM]>
const packs = new Map();       // path -> Promise<pack>
const days = new Map();        // `${path}|${d}` -> Map(tile -> Float32Array), LRU order
let gen = 0, ctrl = null;
let last = null;               // stats of the last view load
let notice = "";               // message to show with the next view load

// --- helpers --------------------------------------------------------------------

const tier = () => N.PROFILES[state.profile][state.v];
const bound = () => N.TIERS[state.v][tier()];
const disp = (x) => N.toDisplay(state.v, x);
const curPath = () => N.packPath(state.v, tier(), state.month);
const fmtBytes = (b) => (b >= 1e6 ? `${(b / 1e6).toFixed(2)} MB` : `${(b / 1e3).toFixed(1)} kB`);
const fmtNum = (x) => {
  const a = Math.abs(x);
  return a >= 100 ? x.toFixed(1) : a >= 1 ? x.toFixed(2) : x.toPrecision(3);
};
function boundText() {
  const V = N.VARS[state.v], eb = bound();
  const d = +(eb * (V.scale ?? 1)).toPrecision(6);
  return V.unit === N.UNITS[state.v] ? `±${d} ${V.unit}` : `±${d} ${V.unit} (${eb} ${N.UNITS[state.v]})`;
}

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}
function getPack(path, signal) {
  if (!packs.has(path)) {
    const t0 = performance.now();
    const p = N.openPack(fetcher, path, signal).then((pk) => {
      pk.openMs = performance.now() - t0; // reported once, with the first view load
      return pk;
    });
    packs.set(path, p);
    p.catch(() => packs.delete(path));
  }
  return packs.get(path);
}
function months(year) {
  if (!monthsCache.has(year)) {
    const p = N.monthsOf(fetcher, year);
    monthsCache.set(year, p);
    p.catch(() => monthsCache.delete(year));
  }
  return monthsCache.get(year);
}
function dayMap(key, create) {
  let m = days.get(key);
  if (m) { days.delete(key); days.set(key, m); } // LRU touch
  else if (create) { m = new Map(); days.set(key, m); }
  return m;
}
function evict(keep) {
  let n = 0;
  for (const m of days.values()) n += m.size;
  for (const [k, m] of days) {
    if (n <= MAX_CACHED_TILES) break;
    if (k === keep) continue;
    n -= m.size;
    days.delete(k);
  }
}

// --- rendering ------------------------------------------------------------------

/** Assemble the current hour from the decoded tile-days into the global grid. */
function compose() {
  grid.fill(MISSING);
  const m = state.month && days.get(`${curPath()}|${state.day}`);
  if (m) {
    for (const [t, vals] of m) {
      const b = N.tileBounds(t), per = b.ny * b.nx, h0 = state.hour * per;
      for (let r = 0; r < b.ny; r++) {
        const src = h0 + r * b.nx, dst = (b.y0 + r) * N.NX + b.x0;
        for (let c = 0; c < b.nx; c++) {
          const v = vals[src + c];
          grid[dst + c] = v === v ? v : MISSING;
        }
      }
    }
  }
  overlay.setGrid(grid);
}
let composePending = false;
function scheduleCompose() {
  if (composePending) return;
  composePending = true;
  requestAnimationFrame(() => { composePending = false; compose(); });
}

function applyRange() {
  const V = N.VARS[state.v];
  const [lo, hi] = state.range ?? V.range;
  overlay.setRange(N.fromDisplay(state.v, lo), N.fromDisplay(state.v, hi));
  $("rmin").value = lo; $("rmax").value = hi;
  drawLegend(lo, hi);
}
function drawLegend(lo, hi) {
  const V = N.VARS[state.v];
  const cv = $("legend-bar"), ctx = cv.getContext("2d");
  const L = lut(V.cmap), img = ctx.createImageData(cv.width, 1);
  for (let x = 0; x < cv.width; x++) {
    const i = Math.round((x / (cv.width - 1)) * 255);
    img.data.set(L.subarray(4 * i, 4 * i + 4), 4 * x);
  }
  for (let y = 0; y < cv.height; y++) ctx.putImageData(img, 0, y);
  $("legend-lo").textContent = fmtNum(lo);
  $("legend-mid").textContent = fmtNum((lo + hi) / 2);
  $("legend-hi").textContent = fmtNum(hi);
  $("legend-title").textContent = `${V.name} [${V.unit}]`;
  $("legend-bound").textContent =
    `error bound ${boundText()} at every grid point and hour (${state.profile} profile, tier ${tier()})`;
}
function fitRange() {
  const s = [];
  for (let i = 0; i < grid.length; i += 7) if (grid[i] < 1e38) s.push(disp(grid[i]));
  if (s.length < 10) return;
  s.sort((a, b) => a - b);
  const q = (p) => s[Math.floor(p * (s.length - 1))];
  const nice = (x) => +x.toPrecision(3);
  state.range = [nice(q(0.01)), nice(q(0.99))];
  applyRange();
}

// --- loading --------------------------------------------------------------------

async function loadView() {
  if (!state.month) return;
  const my = ++gen;
  ctrl?.abort();
  ctrl = new AbortController();
  const signal = ctrl.signal;
  const path = curPath();
  const t0 = performance.now();
  showError(notice);
  notice = "";
  $("status").textContent = `loading ${path} …`;
  let pack;
  try {
    pack = await getPack(path, signal);
  } catch (e) {
    if (e.name === "AbortError" || my !== gen) return;
    compose();
    showError(e.status === 404
      ? `${N.VARS[state.v].name}, ${state.profile} profile, ${state.month}: not published yet (${path} returns 404).`
      : `Could not open ${path}: ${e.message}`);
    $("status").textContent = "";
    return;
  }
  if (my !== gen) return;
  if (state.day >= pack.nDays) state.day = pack.nDays - 1;
  fillDays(pack);
  const key = `${path}|${state.day}`, m = dayMap(key, true);
  const b = map.getBounds();
  const tiles = N.tilesForBox(b.getWest(), Math.max(-90, b.getSouth()), b.getEast(), Math.min(90, b.getNorth()));
  const need = tiles.filter((t) => !m.has(t));
  compose();
  let decodeMs = 0, maxMs = 0, failed = null, tileBytes = 0, tileReqs = 0;
  const queue = need.slice();
  const one = async () => {
    for (let t; (t = queue.shift()) !== undefined;) {
      if (my !== gen) return;
      try {
        const job = await N.fetchTileDays(fetcher, pack, t, state.day, state.day, signal);
        tileBytes += job.bytes.length; tileReqs++;
        const res = await pool.decode(job);
        decodeMs += res.ms; maxMs = Math.max(maxMs, res.ms);
        m.set(t, res.values);
        if (my === gen) scheduleCompose();
      } catch (e) {
        if (e.name !== "AbortError") failed ??= e;
      }
    }
  };
  await Promise.all(Array.from({ length: FETCH_CONCURRENCY }, one));
  if (my !== gen) return;
  evict(key);
  const wall = performance.now() - t0;
  last = {
    path, date: pack.dates[state.day], tiles: tiles.length, fetched: need.length,
    bytes: tileBytes, requests: tileReqs, wallMs: wall,
    decodeMs, maxDecodeMs: maxMs, workers: pool.size, doneAtMs: performance.now(),
  };
  if (pack.openMs !== undefined) {
    last.indexBytes = pack.headBytes; last.indexMs = pack.openMs;
    delete pack.openMs;
  }
  window.neveLast = last;
  const idx = last.indexBytes ? ` Month index: ${fmtBytes(last.indexBytes)} in ${(last.indexMs / 1000).toFixed(2)} s (once per file).` : "";
  $("status").textContent =
    `${pack.dates[state.day]}: ${tiles.length} tiles in view, ${need.length} fetched ` +
    `(${fmtBytes(last.bytes)} in ${last.requests} requests), ${(wall / 1000).toFixed(2)} s wall; ` +
    `decode ${need.length ? (decodeMs / need.length).toFixed(0) : 0} ms per tile-day on ${pool.size} workers ` +
    `(${(decodeMs / 1000).toFixed(2)} s total).${idx} Session: ${fmtBytes(fetcher.bytes)}.`;
  if (failed) showError(`${need.length - [...need].filter((t) => m.has(t)).length} of ${need.length} tiles failed: ${failed.message}`);
}
let moveTimer = null;
const loadSoon = () => { clearTimeout(moveTimer); moveTimer = setTimeout(loadView, 250); };

// --- controls -------------------------------------------------------------------

function option(sel, value, text, selected) {
  const o = document.createElement("option");
  o.value = value; o.textContent = text; o.selected = selected;
  sel.append(o);
}
function fillVars() {
  const sel = $("var");
  sel.replaceChildren();
  const have = (v) => catalog.vars[N.PROFILES[state.profile][v]]?.has(v);
  if (!have(state.v)) state.v = have("t2m") ? "t2m" : Object.keys(N.VARS).find(have);
  for (const v of Object.keys(N.VARS)) if (have(v)) option(sel, v, `${N.VARS[v].name} (${v})`, v === state.v);
}
async function fillMonths() {
  const sel = $("month");
  sel.replaceChildren();
  const ms = await months(state.year);
  if (!ms.includes(state.month)) state.month = ms.at(-1) ?? null;
  for (const m of ms) option(sel, m, m.slice(5), m === state.month);
}
function fillDays(pack) {
  const sel = $("day");
  if (sel.dataset.path === pack.path && sel.options.length === pack.nDays) {
    sel.value = state.day;
  } else {
    sel.replaceChildren();
    pack.dates.forEach((d, i) => option(sel, i, d.slice(8), i === state.day));
    sel.dataset.path = pack.path;
  }
  updateUrl();
}
function setHour(h) {
  state.hour = ((h % 24) + 24) % 24;
  $("hour").value = state.hour;
  $("hour-label").textContent = `${String(state.hour).padStart(2, "0")}:00 UTC`;
  compose();
  updateUrl();
}
function updateUrl() {
  const p = new URLSearchParams(location.search);
  p.set("var", state.v); p.set("profile", state.profile);
  if (state.month) p.set("date", `${state.month}-${String(state.day + 1).padStart(2, "0")}`);
  p.set("hour", state.hour);
  history.replaceState(null, "", `?${p}${location.hash}`);
}
async function stepDay(k) {
  const pack = await getPack(curPath()).catch(() => null);
  const n = pack?.nDays ?? 28;
  let d = state.day + k;
  if (d >= 0 && d < n) { state.day = d; loadView(); return; }
  // cross into the neighbouring published month
  const ys = catalog.years;
  let y = state.year, ms = await months(y), i = ms.indexOf(state.month) + k;
  while (i < 0 || i >= ms.length) {
    const yi = ys.indexOf(y) + k;
    if (yi < 0 || yi >= ys.length) return;
    y = ys[yi]; ms = await months(y); i = k > 0 ? 0 : ms.length - 1;
  }
  state.year = y; state.month = ms[i]; $("year").value = y;
  await fillMonths();
  state.day = k > 0 ? 0 : 99; // clamped to the month length once the index is in
  loadView();
}

function wire() {
  $("var").onchange = (e) => { state.v = e.target.value; state.range = null; overlay.setLut(lut(N.VARS[state.v].cmap)); applyRange(); loadView(); };
  $("profile").onchange = (e) => { state.profile = e.target.value; fillVars(); overlay.setLut(lut(N.VARS[state.v].cmap)); applyRange(); loadView(); };
  $("year").onchange = async (e) => { state.year = e.target.value; await fillMonths(); state.day = 0; loadView(); };
  $("month").onchange = (e) => { state.month = e.target.value; state.day = 0; loadView(); };
  $("day").onchange = (e) => { state.day = +e.target.value; loadView(); };
  $("prev-day").onclick = () => stepDay(-1);
  $("next-day").onclick = () => stepDay(1);
  $("hour").oninput = (e) => setHour(+e.target.value);
  let timer = null;
  $("play").onclick = () => {
    state.playing = !state.playing;
    $("play").textContent = state.playing ? "Pause" : "Play";
    clearInterval(timer);
    if (state.playing) timer = setInterval(() => setHour(state.hour + 1), 400);
  };
  const setR = () => { state.range = [+$("rmin").value, +$("rmax").value]; applyRange(); };
  $("rmin").onchange = setR; $("rmax").onchange = setR;
  $("fit").onclick = fitRange;
  $("reset-range").onclick = () => { state.range = null; applyRange(); };
  $("opacity").oninput = (e) => overlay.setOpacity(+e.target.value);
}

function onClick(e) {
  const { lat, lng } = e.lngLat;
  const g = N.gridIndex(lat, lng), t = N.tileOf(g.row, g.col), b = N.tileBounds(t);
  const vals = state.month && days.get(`${curPath()}|${state.day}`)?.get(t);
  const V = N.VARS[state.v];
  const where = `${Math.abs(g.lat).toFixed(2)}°${g.lat >= 0 ? "N" : "S"} ${(g.lon > 180 ? 360 - g.lon : g.lon).toFixed(2)}°${g.lon > 180 ? "W" : "E"}`;
  let html;
  if (!vals) {
    html = `${where}<br>not loaded yet`;
  } else {
    const v = vals[state.hour * b.ny * b.nx + (g.row - b.y0) * b.nx + (g.col - b.x0)];
    const when = `${$("day").selectedOptions[0] ? state.month + "-" + $("day").selectedOptions[0].textContent : state.month} ${String(state.hour).padStart(2, "0")}:00 UTC`;
    const val = v !== v
      ? "no value here (ERA5 has none, e.g. land for sea variables)"
      : `<b>${fmtNum(disp(v))} ${V.unit}</b> ${boundText()}` +
        (V.unit !== N.UNITS[state.v] ? `<br><span class="dim">${v} ${N.UNITS[state.v]} as decoded (float32)</span>` : "");
    html = `${V.name}<br>${val}<br><span class="dim">${when}, grid point ${where}</span>`;
  }
  new maplibregl.Popup({ maxWidth: "320px" }).setLngLat(e.lngLat).setHTML(html).addTo(map);
}

// --- start ----------------------------------------------------------------------

const map = new maplibregl.Map({
  container: "map",
  style: params.get("style") || OSM_STYLE,
  center: [10, 50], zoom: 3, maxZoom: 10, hash: true,
  dragRotate: false, pitchWithRotate: false, touchPitch: false,
  attributionControl: { compact: false, customAttribution: CREDIT },
});
map.touchZoomRotate.disableRotation();
window.neveApp = { map, state, fetcher, pool, loadView, compose, get last() { return last; } };

async function start() {
  wire();
  $("hour").value = state.hour;
  $("hour-label").textContent = `${String(state.hour).padStart(2, "0")}:00 UTC`;
  if (!N.PROFILES[state.profile]) state.profile = "standard";
  $("profile").value = state.profile;
  try {
    catalog = await N.discover(fetcher);
  } catch (e) {
    showError(`Could not list the dataset on Hugging Face: ${e.message}`);
    return;
  }
  fillVars();
  const ys = catalog.years;
  const want = params.get("date"); // YYYY-MM-DD
  state.year = want && ys.includes(want.slice(0, 4)) ? want.slice(0, 4) : ys.at(-1);
  if (want) state.month = want.slice(0, 7);
  for (const y of ys) option($("year"), y, y, y === state.year);
  await fillMonths();
  if (want && want.slice(0, 7) !== state.month) notice = `${want.slice(0, 7)} is not published yet; showing ${state.month}.`;
  else if (want) state.day = Math.max(0, +want.slice(8, 10) - 1 || 0);
  overlay.setLut(lut(N.VARS[state.v].cmap));
  applyRange();
  getPack(curPath()).catch(() => {}); // index request in parallel with the basemap
  await mapReady;
  loadView();
}
// "style.load", not "load": no need to wait for every basemap tile
const mapReady = new Promise((resolve) => map.once("style.load", () => {
  // above the basemap's land/water, below its labels when the style has symbol layers
  const firstSymbol = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
  map.addLayer(overlay, firstSymbol);
  map.on("moveend", loadSoon);
  map.on("click", onClick);
  resolve();
}));
map.on("error", (e) => console.warn("map:", e.error?.message ?? e));
start();
