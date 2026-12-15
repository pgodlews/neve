// Névé globe: replays weather data on a WebGPU globe with the Sun and the Moon where
// they were. Data comes from Hugging Face with HTTP range requests (sources.js), is
// decoded by a pool of WebAssembly workers and drawn by renderer.js. This file is the
// page: state, controls, what to load for the time and view, and the telemetry panel.
import { Net, Telemetry, Endpoint } from "./net.js";
import { SOURCES, NotPublished } from "./sources.js";
import { DecoderPool } from "./pool.js";
import { GlobeRenderer } from "./renderer.js";
import { Camera, unitVector } from "./camera.js";
import * as A from "./astro.js";
import { lut } from "../map/colormaps.js";
import { SoilPanel, soilLayer, SOIL_LAYERS } from "./soil.js";
import { resolveMode, MODE_NAMES } from "./upscale.js";

const $ = (id) => document.getElementById(id);
function stored(key) { try { return localStorage.getItem(key); } catch { return null; } }
const params = new URLSearchParams(location.search);
const HOUR = 3600000, DAY = 24 * HOUR, RAD = Math.PI / 180;
const DETAIL_BUDGET = 80;          // most ERA5-Land chunks in view for which detail is loaded
const UNIT_CONCURRENCY = 12;       // unit-days being fetched or decoded at once
const UNIT_CACHE_BYTES = 220e6, COARSE_CACHE_BYTES = 120e6;
const BUFFER_S = 4;                // while playing, load this many seconds of playback ahead
const LOW_S = 1.5;                 // below this much in memory, playback eases its speed down
const MAX_DAYS_AHEAD = 8;

const telemetry = new Telemetry(400);
const net = new Net(telemetry);
let pool = null, renderer = null, camera = null, soil = null;
const sources = {};
let source = null, catalog = null, monthsMap = new Map(), monthsReady = false;
let gen = 0;                       // bumped when the source, variable or profile changes

const num = (k, d) => (params.has(k) && isFinite(+params.get(k)) ? +params.get(k) : d);
const state = {
  source: params.get("source") in SOURCES ? params.get("source") : "era5-land",
  v: params.get("var") || "t2m",
  profile: params.get("profile") || params.get("tier") || "compact",
  t: null,                         // replay time, ms UTC
  playing: params.get("play") === "1", speed: num("speed", 2), blend: params.get("blend") !== "0",
  sun: ["indicator", "lighting", "both"].includes(params.get("sun")) ? params.get("sun") : "indicator",
  shade: num("shade", 0.4), opacity: num("opacity", 0.85), lines: num("lines", 0.6),
  twilight: params.get("twilight") === "1", eclipses: params.get("eclipses") !== "0",
  detail: params.get("detail") === "off" ? 0 : num("detail", DETAIL_BUDGET),
  frame: params.get("frame") === "stars" ? "stars" : "earth",
  moonScale: num("moon", 1), orbit: params.get("orbit") !== "0",
  range: null, route: params.get("hf") || "auto",
  // what is drawn: the values, or their change from an earlier time
  diff: ["day", "hour", "date"].includes(params.get("diff")) ? params.get("diff") : "off", diffRange: null,
  // "date": the other time is diffLag hours before the replay time (after it when
  // negative); the gap stays fixed while playing. diffSnap keeps it to whole days.
  diffLag: 24, diffSnap: params.get("snap") !== "0",
  // the panel: "simple" (stories and a few variables) or "all" (every control, in groups)
  mode: ["simple", "all"].includes(params.get("ui")) ? params.get("ui") : (stored("neve-globe-mode") === "all" ? "all" : "simple"),
  preset: null,                    // the story last chosen, until something else is picked
  stopAt: null,                    // replay time at which playing pauses (set by a demo)
  // how the data is drawn between grid points: off (one flat colour per grid cell),
  // bilinear, bicubic (Catmull-Rom) or auto (by variable, see upscale.js)
  upscale: ["bilinear", "bicubic", "auto"].includes(params.get("upscale")) ? params.get("upscale") : "off",
};
let notice = "", loadError = "", dirty = true, texDirty = true, planDirty = true;
const invalidate = () => { dirty = true; };

// --- small helpers ------------------------------------------------------------------

const pad = (n) => String(n).padStart(2, "0");
const iso = (t) => new Date(t).toISOString();
const monthOf = (t) => iso(t).slice(0, 7);
const fmtBytes = (b) => (b >= 1e6 ? `${(b / 1e6).toFixed(2)} MB` : `${(b / 1e3).toFixed(1)} kB`);
const fmtNum = (x) => { const a = Math.abs(x); return a >= 100 ? x.toFixed(1) : a >= 1 ? x.toFixed(2) : x.toPrecision(3); };
const fmtLat = (x) => `${Math.abs(x).toFixed(2)}°${x >= 0 ? "N" : "S"}`;
const fmtLon = (x) => { const l = ((x + 540) % 360) - 180; return `${Math.abs(l).toFixed(2)}°${l >= 0 ? "E" : "W"}`; };
const V = () => source.varInfo(state.v);
const disp = (x) => source.toDisplay(state.v, x);
const scaleOf = () => V().scale ?? 1;
/** How far back the comparison field is, in hours, when a change is shown (else 0). In
 *  the 4-hourly preview the "previous hour" becomes the previous step. */
const lagHours = (stepHours = 1) => {
  if (state.diff === "day") return 24;
  if (state.diff === "hour") return stepHours;
  if (state.diff !== "date") return 0;
  // a chosen gap: in the preview, the nearest whole number of its steps (never none)
  const n = Math.round(state.diffLag / stepHours) * stepHours;
  return n || Math.sign(state.diffLag) * stepHours;
};
/** "3 days earlier", "5 h later": a gap in hours in words. */
function lagText(lag) {
  const a = Math.abs(lag);
  return `${a % 24 ? `${a} h` : a === 24 ? "1 day" : `${a / 24} days`} ${lag > 0 ? "earlier" : "later"}`;
}
/** Colour range in display units: for a change, symmetric about zero. */
function rangeNow() {
  const v = V();
  if (state.diff === "off") return state.range ?? v.range;
  if (state.diffRange) return state.diffRange;
  const w = +((v.range[1] - v.range[0]) * 0.1).toPrecision(1);
  return [-w, w];
}
function showError() {
  const msg = [notice, loadError].filter(Boolean).join(" ");
  $("error").textContent = msg; $("error").hidden = !msg;
  $("error").classList.toggle("note", !loadError); // a hint or a notice, not a failure
  // the same message for when the panel is folded away
  $("toast").textContent = msg; $("toast").hidden = !msg; $("toast").classList.toggle("note", !loadError);
}
// Phones (narrow, or short when held sideways): the panel starts folded into a button
// and folds again once a story or a variable is picked, so the globe stays in view.
const phone = window.matchMedia("(max-width: 700px), (max-height: 500px)");
function setFolded(on) { document.body.classList.toggle("folded", on); }
function option(sel, value, text, selected) {
  const o = document.createElement("option");
  o.value = value; o.textContent = text; o.selected = !!selected;
  sel.append(o);
}

// --- months and packs ---------------------------------------------------------------

const handles = new Map(); // month -> {h} | {error} | {pending}
function handleFor(month) {
  let e = handles.get(month);
  if (e) return e;
  e = { pending: true };
  handles.set(month, e);
  if (!monthsMap.has(month)) {
    e.pending = false; e.error = new NotPublished(`${month} is not published for ${state.v}.`);
    return e;
  }
  const my = gen;
  source.open(state.v, state.profile, month).then((h) => {
    if (my !== gen) return;
    e.pending = false; e.h = h; e.fresh = true;
    planDirty = texDirty = true; invalidate(); updateLegend();
  }, (err) => {
    if (my !== gen) return;
    e.pending = false; e.error = err;
    loadError = err instanceof NotPublished ? err.message : `Could not open ${state.v} ${month}: ${err.message}`;
    showError(); invalidate();
  });
  return e;
}
/** Month, day index, hour of an absolute hour number (hours since 1970). */
function refAt(absHour) {
  const d = new Date(absHour * HOUR);
  const month = d.toISOString().slice(0, 7);
  return { month, day: d.getUTCDate() - 1, hour: d.getUTCHours(), h: handles.get(month)?.h ?? null };
}

// --- cache and loading --------------------------------------------------------------

const cache = new Map();    // key -> {kind, bytes, values, ...}, least recently used first
const cacheBytes = { coarse: 0, unit: 0 };
const inflight = new Map(); // key -> kind
const failed = new Map();   // key -> time of the failure (retried after a while)
let wanted = [], wantedKeys = new Set();
let burst = null, lastBurst = null;

const coarseKey = (h, day) => `${h.key}|${day}|c`;
const unitKey = (h, day, u) => `${h.key}|${day}|u${u.id}`;
function cacheGet(key) {
  const e = cache.get(key);
  if (e) { cache.delete(key); cache.set(key, e); }
  return e;
}
function cachePut(key, e) {
  cache.set(key, e);
  cacheBytes[e.kind] += e.bytes;
  const cap = { coarse: COARSE_CACHE_BYTES, unit: UNIT_CACHE_BYTES };
  for (const [k, old] of cache) {
    if (cacheBytes[old.kind] <= cap[old.kind]) continue;
    if (wantedKeys.has(k) || k === key) continue;
    cache.delete(k); cacheBytes[old.kind] -= old.bytes;
  }
}
function pump() {
  let nUnit = 0, nCoarse = 0;
  for (const k of inflight.values()) k === "coarse" ? nCoarse++ : nUnit++;
  const t = performance.now();
  for (const w of wanted) {
    if (cache.has(w.key) || inflight.has(w.key)) continue;
    if (failed.has(w.key) && t - failed.get(w.key) < 8000) continue;
    if (w.kind === "coarse" ? nCoarse >= 2 : nUnit >= UNIT_CONCURRENCY) continue;
    w.kind === "coarse" ? nCoarse++ : nUnit++;
    startLoad(w);
  }
}
function startLoad(w) {
  if (!inflight.size) burst = { t0: performance.now(), bytes: 0, requests: 0, decodeMs: 0, units: 0, coarse: 0, date: iso(state.t).slice(0, 10) };
  inflight.set(w.key, w.kind);
  telemetry.cache(w.tel, 0, 1);
  const my = gen, b = burst;
  const p = w.kind === "coarse" ? source.loadCoarse(w.h, w.day) : source.loadUnit(w.h, w.day, w.unit);
  p.then((r) => {
    if (r) { b.bytes += r.bytes; b.requests += r.requests; b.decodeMs += r.decodeMs; }
    w.kind === "coarse" ? b.coarse++ : b.units++;
    cachePut(w.key, { kind: w.kind, bytes: r?.values.byteLength ?? 0, ...(r ?? { values: null }) });
    if (my === gen && loadError && !(handles.get(monthOf(state.t))?.error)) { loadError = ""; showError(); }
  }, (e) => {
    failed.set(w.key, performance.now());
    if (my === gen) { loadError = `Loading failed: ${e.message}`; showError(); }
  }).finally(() => {
    inflight.delete(w.key);
    if (!inflight.size) { b.wallMs = performance.now() - b.t0; lastBurst = b; burst = null; }
    texDirty = true; invalidate();
    pump();
  });
}

// --- what is in view ----------------------------------------------------------------

let view = { units: [], detail: false, inView: 0 };
const unitSamples = new WeakMap(); // source -> Float32Array of 9 unit vectors per unit
function samplesOf(src) {
  if (unitSamples.has(src)) return unitSamples.get(src);
  const { d, ny } = src.grid, out = new Float32Array(src.units.length * 27);
  src.units.forEach((u, i) => {
    let k = 0;
    for (const fy of [0, 0.5, 1]) for (const fx of [0, 0.5, 1]) {
      const row = Math.min(ny - 1, u.y0 + fy * (u.y1 - 1 - u.y0)), col = u.x0 + fx * (u.x1 - 1 - u.x0);
      out.set(unitVector(90 - row * d, col * d), i * 27 + 3 * k++);
    }
  });
  unitSamples.set(src, out);
  return out;
}
function computeView() {
  const { centre, radius } = camera.cap(), S = samplesOf(source);
  // a unit is in view when one of its sample points is inside the cap, or close to it
  // (units are at most 11.25° x 22.5°, samples half of that apart)
  const reach = Math.cos(Math.min(Math.PI, radius + 6 * RAD));
  const list = [];
  source.units.forEach((u, i) => {
    let best = -2;
    for (let k = 0; k < 9; k++) {
      const o = i * 27 + 3 * k;
      best = Math.max(best, S[o] * centre[0] + S[o + 1] * centre[1] + S[o + 2] * centre[2]);
    }
    if (best >= reach) list.push([best, u]);
  });
  list.sort((a, b) => b[0] - a[0]);
  let units = list.map((x) => x[1]);
  const cur = refAt(Math.floor(state.t / HOUR));
  const live = cur.h ? units.filter((u) => !source.unitEmpty(cur.h, cur.day, u)) : units;
  const detail = !source.coarse || (state.detail > 0 && live.length <= state.detail);
  const key = `${detail}|${units.map((u) => u.id).join(",")}`;
  if (key !== view.key) { view = { key, units, live: live.length, detail }; planDirty = texDirty = true; }
}

/** The list of things to have in memory for the current time and view, most urgent
 *  first: this day's preview and units, then the next day's when it will be needed. */
function plan() {
  if (!monthsReady) return; // the list of published months is still on its way
  planDirty = false;
  const H = Math.floor(state.t / HOUR), cur = refAt(H);
  const days = [];
  // each time shown and the days after it: the next one to blend across midnight, and
  // as many as BUFFER_S seconds of playback need (and memory allows) when playing
  const lead = source.coarse && !view.detail ? source.coarse.stepHours : 1, part = (state.t % HOUR) / HOUR;
  const lags = [...new Set([lagHours(1), lagHours(source.coarse?.stepHours ?? 1)])].filter(Boolean);
  const reach = Math.max(state.blend ? lead : 0, state.playing ? Math.max(6, state.speed * BUFFER_S) : 0);
  const maxAhead = maxDaysAhead(lags.length ? 2 : 1);
  for (let d = 0; d <= maxAhead; d++) {
    // day by day, so that what is needed soonest is asked for first
    for (const lag of [0, ...lags]) {
      const x = H - lag, hod = ((x % 24) + 24) % 24;
      if (d === 0) days.push(x);
      else if (24 * d - hod - part <= reach) days.push(x - hod + 24 * d);
    }
  }
  const list = [], seen = new Set();
  for (const hh of days) {
    const r = refAt(hh), e = handleFor(r.month);
    if (seen.has(`${r.month}|${r.day}`)) continue;
    seen.add(`${r.month}|${r.day}`);
    if (!e.h) continue;
    if (r.day >= e.h.nDays) continue;
    if (source.coarse) list.push({ key: coarseKey(e.h, r.day), kind: "coarse", tel: "base", h: e.h, day: r.day });
    if (view.detail) {
      for (const u of view.units) {
        if (source.unitEmpty(e.h, r.day, u)) continue;
        list.push({ key: unitKey(e.h, r.day, u), kind: "unit", tel: source.coarse ? "detail" : "tile", h: e.h, day: r.day, unit: u });
      }
    }
  }
  const keys = new Set(list.map((w) => w.key));
  for (const w of list) if (!wantedKeys.has(w.key) && cache.has(w.key)) telemetry.cache(w.tel, 1, 0);
  wanted = list; wantedKeys = keys;
  pump();
}

// --- textures -----------------------------------------------------------------------

const coarseSlot = [null, null];
const detailSlot = [new Map(), new Map()]; // unit id -> what is written there
let frameData = { coarseA: false, coarseB: false, flipCoarse: 0, flipDetail: 0 };
function resetTextures() {
  coarseSlot[0] = coarseSlot[1] = null;
  detailSlot[0].clear(); detailSlot[1].clear();
  texDirty = true;
}
let diffScratch = new Float32Array(0);
/** a[ao + i] - b[bo + i] for n values (NaN where either has none). */
function difference(a, ao, b, bo, n) {
  if (diffScratch.length < n) diffScratch = new Float32Array(n);
  for (let i = 0; i < n; i++) diffScratch[i] = a[ao + i] - b[bo + i];
  return diffScratch;
}
/** The preview lattice at absolute step k: {values, off, id} or null when not in memory. */
function coarseField(k) {
  const sh = source.coarse.stepHours, r = refAt(k * sh), c = r.h && cache.get(coarseKey(r.h, r.day));
  return c ? { values: c.values, off: (r.hour / sh) * c.ny * c.nx, n: c.ny * c.nx, id: `${coarseKey(r.h, r.day)}|${r.hour / sh}`, c, r } : null;
}
/** One unit at absolute hour hh: {values (null: no data there), off, id}, or null when
 *  not in memory. */
function unitField(hh, u) {
  const r = refAt(hh), c = r.h && cache.get(unitKey(r.h, r.day, u));
  const n = (u.x1 - u.x0) * (u.y1 - u.y0);
  return c ? { values: c.values, off: r.hour * n, n, id: `${unitKey(r.h, r.day, u)}|${r.hour}`, r } : null;
}
function syncTextures() {
  texDirty = false;
  const H = Math.floor(state.t / HOUR);
  if (source.coarse) {
    const sh = source.coarse.stepHours, S = Math.floor(H / sh), lag = lagHours(sh) / sh;
    const ok = [S, S + 1].map((k) => {
      const a = coarseField(k), b = lag ? coarseField(k - lag) : null;
      const want = a && (!lag || b) ? a.id + (lag ? `-${b.id}` : "") : null;
      if (want && coarseSlot[k & 1] !== want) {
        if (lag) renderer.writeCoarse(k & 1, difference(a.values, a.off, b.values, b.off, a.n), 0);
        else renderer.writeCoarse(k & 1, a.values, a.off);
        coarseSlot[k & 1] = want;
      }
      return !!want;
    });
    frameData.coarseA = ok[0]; frameData.coarseB = ok[1]; frameData.flipCoarse = S & 1;
  }
  if (view.detail) {
    const lag = lagHours(1);
    for (const k of [H, H + 1]) {
      const slot = k & 1, written = detailSlot[slot];
      const ids = new Set([...written.keys(), ...view.units.map((u) => u.id)]);
      for (const id of ids) {
        const u = source.units[id], nx = u.x1 - u.x0, ny = u.y1 - u.y0;
        const a = unitField(k, u), b = lag ? unitField(k - lag, u) : null;
        if (a?.values && (!lag || b?.values)) {
          const want = a.id + (lag ? `-${b.id}` : "");
          if (written.get(id) !== want) {
            if (lag) renderer.writeDetail(slot, u.x0, u.y0, nx, ny, difference(a.values, a.off, b.values, b.off, a.n), 0);
            else renderer.writeDetail(slot, u.x0, u.y0, nx, ny, a.values, a.off);
            written.set(id, want);
          }
        } else if (written.has(id)) {
          renderer.writeDetail(slot, u.x0, u.y0, nx, ny, null);
          written.delete(id);
        }
      }
    }
    frameData.flipDetail = H & 1;
  }
}

// --- legend, range, picking ---------------------------------------------------------

function boundText(h) {
  if (!h) return "";
  const v = V(), d = +(h.eb * (v.scale ?? 1)).toPrecision(6);
  const native = source.nativeUnit(state.v, h);
  return `±${d} ${v.unit}` + (v.scale && v.scale !== 1 ? ` (${h.eb} ${native})` : "");
}
const DIFF_TEXT = { day: "change from the same hour the day before", hour: "change from the previous hour" };
function diffText() {
  if (state.diff !== "date") return DIFF_TEXT[state.diff];
  return `difference from ${state.diffLag % 24 ? "" : "the same hour "}${lagText(state.diffLag)}`;
}
function updateLegend() {
  const v = V(), [lo, hi] = rangeNow(), isDiff = state.diff !== "off";
  $("rmin").value = lo; $("rmax").value = hi;
  const cv = $("legend-bar"), ctx = cv.getContext("2d"), L = lut(isDiff ? "rdbu" : v.cmap), img = ctx.createImageData(cv.width, 1);
  for (let x = 0; x < cv.width; x++) { const i = 4 * Math.round((x / (cv.width - 1)) * 255); img.data.set(L.subarray(i, i + 4), 4 * x); }
  for (let y = 0; y < cv.height; y++) ctx.putImageData(img, 0, y);
  const sign = (x) => (isDiff && x > 0 ? "+" : "") + fmtNum(x);
  $("legend-lo").textContent = sign(lo); $("legend-mid").textContent = sign((lo + hi) / 2); $("legend-hi").textContent = sign(hi);
  $("legend-title").textContent = `${v.name}${isDiff ? `: ${diffText()}` : ""}${v.unit ? ` [${v.unit}]` : ""}`;
  const h = handles.get(monthOf(state.t))?.h;
  $("legend-bound").textContent = !h ? ""
    : isDiff ? `a difference of two values, each within ${boundText(h)} of the source (${h.profile} profile)` +
      (state.diff === "hour" && source.coarse ? "; in the zoomed-out preview the previous step is 4 h earlier" : "") +
      (state.diff === "date" && source.coarse && state.diffLag % source.coarse.stepHours
        ? `; in the zoomed-out preview the gap is rounded to its ${source.coarse.stepHours} h steps (${lagText(lagHours(source.coarse.stepHours))})` : "")
    : `error bound ${boundText(h)} at every grid point and hour (${h.profile} profile${h.exactZero ? ", zeros exact" : ""})`;
  $("profile-note").textContent = h && h.profile !== h.requested
    ? `${h.requested} is not published for this variable and month: reading ${h.profile}` : "";
  $("fit").disabled = isDiff;
  updateChrome();
  const up = resolveMode(state.upscale, state.v);
  $("legend-upscale").textContent = up
    ? `Drawn interpolated between grid points (${MODE_NAMES[up]}${state.upscale === "auto" ? `, chosen for ${state.v}` : ""}) for display only: ` +
      "the data, the values read by clicking and this scale are unchanged."
    : "";
  if (renderer) renderer.setLut(L);
  invalidate();
}
/** The stored value nearest to a place at the stored step at or before the replay time
 *  (and, when a change is shown, the value it is compared with as `was`). */
function valueAt(lat, lon) {
  const g = source.grid, H = Math.floor(state.t / HOUR);
  const col = ((Math.round((((lon % 360) + 360) % 360) / g.d) % g.nx) + g.nx) % g.nx;
  const row = Math.min(g.ny - 1, Math.max(0, Math.round((90 - lat) / g.d)));
  const u = source.unitAt(row, col), a = view.detail ? unitField(H, u) : null;
  if (a) {
    const nx = u.x1 - u.x0, at = (row - u.y0) * nx + (col - u.x0), lag = lagHours(1), b = lag ? unitField(H - lag, u) : null;
    return {
      v: a.values ? a.values[a.off + at] : NaN, was: lag ? (b ? (b.values ? b.values[b.off + at] : NaN) : undefined) : undefined,
      h: a.r.h, lat: 90 - row * g.d, lon: col * g.d, hour: a.r.hour, lag, what: `${g.d}° grid, hourly`, row, col,
    };
  }
  if (source.coarse) {
    const cs = source.coarse, sh = cs.stepHours, S = Math.floor(H / sh), c = coarseField(S);
    if (!c) return null;
    const kx = Math.round(col / cs.stride) % cs.nx, ky = Math.min(cs.ny - 1, Math.round(row / cs.stride)), at = ky * cs.nx + kx;
    const lag = lagHours(sh), b = lag ? coarseField(S - lag / sh) : null;
    return {
      v: c.values[c.off + at], was: lag ? (b ? b.values[b.off + at] : undefined) : undefined,
      h: c.r.h, lat: 90 - ky * g.d * cs.stride, lon: kx * g.d * cs.stride, hour: c.r.hour, lag,
      what: `preview lattice, ${(g.d * cs.stride).toFixed(1)}° every ${sh} h`, row, col,
    };
  }
  return null;
}
function fitRange() {
  const s = [], H = Math.floor(state.t / HOUR), r = refAt(H);
  if (!r.h || state.diff !== "off") return;
  if (view.detail) {
    for (const u of view.units) {
      const c = cache.get(unitKey(r.h, r.day, u));
      if (!c?.values) continue;
      const n = (u.x1 - u.x0) * (u.y1 - u.y0), o = r.hour * n;
      for (let i = 0; i < n; i += 13) { const v = c.values[o + i]; if (v === v) s.push(disp(v)); }
    }
  } else if (source.coarse) {
    const sh = source.coarse.stepHours, rr = refAt(Math.floor(H / sh) * sh), c = rr.h && cache.get(coarseKey(rr.h, rr.day));
    if (c) { const n = c.ny * c.nx, o = (rr.hour / sh) * n; for (let i = 0; i < n; i += 5) { const v = c.values[o + i]; if (v === v) s.push(disp(v)); } }
  }
  if (s.length < 10) return;
  s.sort((a, b) => a - b);
  const q = (p) => +s[Math.floor(p * (s.length - 1))].toPrecision(3);
  if (q(0.99) > q(0.01)) { state.range = [q(0.01), q(0.99)]; updateLegend(); }
}
let marker = null, popupAt = null;
function onClick(e) {
  const rect = $("globe").getBoundingClientRect();
  const p = camera.pick(e.clientX - rect.left, e.clientY - rect.top);
  const pop = $("popup");
  if (!p) { pop.hidden = true; marker = null; popupAt = null; popupHtml = ""; invalidate(); return; }
  marker = unitVector(p.lat, p.lon); popupAt = { ...p };
  refreshPopup(); pop.hidden = false;
  if (soil?.armed) {
    soil.setPoint(p.lat, p.lon);
    if (/^(Click|Tap) a place on land/.test(notice)) { notice = ""; showError(); }
  }
  invalidate();
}
/** The read-out for the clicked place at the current replay time. */
function popupText(p) {
  const r = valueAt(p.lat, p.lon), v = V();
  let html;
  if (!r) html = `${fmtLat(p.lat)} ${fmtLon(p.lon)}<br>not loaded yet`;
  else {
    const native = source.nativeUnit(state.v, r.h);
    let val = r.v !== r.v
      ? `no value here${source.id === "era5-land" ? " (ERA5-Land has none over sea)" : ""}`
      : `<b>${fmtNum(disp(r.v))} ${v.unit}</b> ${boundText(r.h)}` + (v.scale || v.offset ? `<br><span class="dim">${r.v} ${native} as decoded (float32)</span>` : "");
    if (r.lag && r.v === r.v) {
      const d = (r.v - r.was) * scaleOf();
      const other = iso(state.t - (state.t % DAY) + (r.hour - r.lag) * HOUR);
      val += `<br>${state.diff === "date" ? `${other.slice(0, 10)} ${other.slice(11, 13)}:00 UTC (${lagText(r.lag)})` : `${r.lag} h earlier`}: ` +
        (r.was === undefined ? "not loaded yet" : r.was !== r.was ? "no value"
        : `${fmtNum(disp(r.was))} ${v.unit}, ${state.diff === "date" ? "difference" : "change"} <b>${d > 0 ? "+" : ""}${fmtNum(d)} ${v.unit}</b>`);
    }
    html = `${v.name}<br>${val}<br><span class="dim">${iso(state.t).slice(0, 10)} ${pad(r.hour)}:00 UTC (stored step), ` +
      `grid point ${fmtLat(r.lat)} ${fmtLon(r.lon)}; ${r.what}</span>`;
  }
  return html;
}
/** Rebuild the read-out of the clicked place: called on a click and whenever the stored
 *  step shown changes (playback, the time controls, another variable, data arriving). */
let popupHtml = "";
function refreshPopup() {
  if (!popupAt || !source) return;
  const html = popupText(popupAt);
  if (html !== popupHtml) { popupHtml = html; $("popup").innerHTML = html; }
}

// --- controls -----------------------------------------------------------------------

function fillSourceControls() {
  $("source").replaceChildren();
  for (const [id, S] of Object.entries(SOURCES)) option($("source"), id, (sources[id] ?? { title: new S({ net }).title }).title, id === state.source);
  $("profile").replaceChildren();
  for (const p of source.profileNames) option($("profile"), p, p, p === state.profile);
  $("var").replaceChildren();
  const have = catalog.profiles[state.profile] ?? new Set();
  for (const v of Object.keys(source.vars)) {
    if (have.has(v)) option($("var"), v, `${source.vars[v].name} (${v})`, v === state.v);
  }
  $("credit").innerHTML = source.credit;
  const isLand = source.id === "era5-land";
  $("soil-toggle").hidden = !isLand;
  $("soil-hint").textContent = "";
  fillLayers();
}
function fillLayers() {
  const box = $("layers"), L = source.id === "era5-land" ? soilLayer(state.v) : null;
  box.hidden = !L; box.replaceChildren();
  if (!L) return;
  const label = document.createElement("span");
  label.textContent = "Soil layer"; label.className = "small";
  box.append(label);
  SOIL_LAYERS.forEach((layer, i) => {
    const b = document.createElement("button");
    b.textContent = `${layer.top}–${layer.bottom} cm`;
    b.className = i + 1 === L.n ? "on small" : "small";
    b.onclick = () => setVariable(`${L.stem}${i + 1}`);
    box.append(b);
  });
}
function fillDate() {
  const months = [...monthsMap.keys()], m = monthOf(state.t), years = [...new Set(months.map((x) => x.slice(0, 4)))];
  $("year").replaceChildren(); $("month").replaceChildren(); $("day").replaceChildren();
  for (const y of years) option($("year"), y, y, y === m.slice(0, 4));
  for (const x of months.filter((x) => x.startsWith(m.slice(0, 4)))) option($("month"), x, x.slice(5), x === m);
  const n = new Date(Date.UTC(+m.slice(0, 4), +m.slice(5, 7), 0)).getUTCDate(), d = new Date(state.t).getUTCDate();
  for (let i = 1; i <= n; i++) option($("day"), i, pad(i), i === d);
  $("day").dataset.month = m;
}
function showTime() {
  const d = new Date(state.t), mins = d.getUTCHours() * 60 + d.getUTCMinutes();
  if (document.activeElement !== $("time")) $("time").value = mins;
  $("time-label").textContent = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`;
  $("bar-date").textContent = d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  if ($("day").dataset.month !== monthOf(state.t)) fillDate();
  else if (+$("day").value !== d.getUTCDate()) $("day").value = d.getUTCDate();
  showCompare(); updateChrome();
}
/** The comparison time of "difference from another date": the replay hour less the gap. */
const compareTime = () => Math.floor(state.t / HOUR) * HOUR - state.diffLag * HOUR;
function showCompare() {
  $("cmp-row").hidden = state.diff !== "date";
  if (state.diff !== "date") return;
  const c = iso(compareTime());
  if (document.activeElement !== $("cmp-date") && $("cmp-date").value !== c.slice(0, 10)) $("cmp-date").value = c.slice(0, 10);
  if (document.activeElement !== $("cmp-hour")) $("cmp-hour").value = +c.slice(11, 13);
  $("cmp-hour").disabled = state.diffSnap; $("cmp-snap").checked = state.diffSnap;
}
/** Set the gap (hours; whole days when snapping). The same time twice is refused. */
function setCompareLag(lag) {
  if (state.diffSnap) lag = Math.round(lag / 24) * 24;
  if (!Number.isFinite(lag) || !lag) { notice = "Pick a time other than the one shown: the difference would be zero everywhere."; showError(); showCompare(); return; }
  notice = ""; showError();
  state.diffLag = lag;
  resetTextures(); planDirty = true;
  updateLegend(); showCompare(); refreshPopup(); invalidate();
}
/** Read the comparison controls: the chosen date at the replay hour (snapping) or at the chosen hour. */
function readCompare() {
  const day = Date.parse(`${$("cmp-date").value}T00:00:00Z`), H = Math.floor(state.t / HOUR) * HOUR;
  if (isNaN(day)) { showCompare(); return; }
  const hour = state.diffSnap ? new Date(H).getUTCHours() : Math.min(23, Math.max(0, Math.round(+$("cmp-hour").value || 0)));
  setCompareLag((H - (day + hour * HOUR)) / HOUR);
}
/** Move the replay time; a month that is not published moves to the nearest one that is. */
function setTime(t, { quiet = false } = {}) {
  const months = [...monthsMap.keys()];
  if (months.length && !monthsMap.has(monthOf(t))) {
    const m = monthOf(t), before = months.filter((x) => x < m).at(-1), after = months.find((x) => x > m);
    const to = state.playing || !before ? after ?? before : before;
    if (!quiet) notice = `${V().name} (${state.v}), ${state.profile} profile: ${m} is not published; showing ${to}.`;
    t = Date.parse(`${to}-01T00:00:00Z`) + (to < m ? DAY * (new Date(Date.UTC(+to.slice(0, 4), +to.slice(5, 7), 0)).getUTCDate() - 1) + (t % DAY) : 0);
    showError();
  }
  state.t = t;
  planDirty = texDirty = true; invalidate(); showTime();
  soil?.setTime(state.t);
}
async function refreshMonths() {
  const my = ++gen;
  monthsReady = false;
  handles.clear(); failed.clear(); wanted = []; wantedKeys = new Set();
  resetTextures();
  loadError = ""; notice = ""; showError();
  try {
    const months = await source.months(state.v, state.profile);
    if (my !== gen) return;
    monthsMap = months; monthsReady = true;
  } catch (e) {
    if (my !== gen) return;
    monthsMap = new Map();
    loadError = `Could not list ${source.repo}: ${e.message}`; showError();
    return;
  }
  if (my !== gen) return;
  if (!monthsMap.size) { loadError = `${V().name} (${state.v}): nothing is published for the ${state.profile} profile or a finer one.`; showError(); }
  setTime(state.t ?? Date.parse(`${[...monthsMap.keys()].at(-1) ?? "2024-01"}-01T12:00:00Z`));
  fillDate(); updateLegend();
}
function setVariable(v) {
  state.v = v; state.range = null; state.diffRange = null;
  $("var").value = v;
  fillLayers(); updateLegend();
  return refreshMonths();
}
async function setSource(id) {
  const my = ++gen;
  monthsReady = false;
  state.source = id;
  source = sources[id] ??= new SOURCES[id]({ net, decode: (job, transfer) => pool.run(job, transfer) });
  renderer.setSource(source.grid, source.coarse);
  resetTextures(); view = { units: [], detail: false };
  handles.clear(); monthsMap = new Map(); wanted = []; wantedKeys = new Set();
  loadError = ""; notice = ""; showError();
  $("status").textContent = `listing ${source.repo} …`;
  try {
    await chooseRoute(source);
    catalog = await source.catalog();
  } catch (e) {
    if (my !== gen) return;
    catalog = { profiles: {} };
    loadError = e.userMessage ?? `Could not list ${source.repo} on Hugging Face: ${e.message}`;
    showError(); fillSourceControls();
    return;
  }
  if (my !== gen) return;
  if (!source.profileNames.includes(state.profile)) state.profile = source.profileNames[0];
  const have = catalog.profiles[state.profile] ?? new Set();
  if (!have.has(state.v)) {
    const was = state.v;
    state.v = have.has("t2m") ? "t2m" : [...have][0] ?? Object.keys(source.vars)[0];
    if (was && source.vars[state.v]) notice = `${was} is not in ${source.title}; showing ${state.v}.`;
    state.range = null;
  }
  fillSourceControls();
  soil?.close();
  await refreshMonths();
  if (notice) showError();
}
/** How to reach a dataset: directly when it answers without a token, else through
 *  serve.py when this page is served by it (?hf=direct or ?hf=proxy force one). */
async function chooseRoute(src) {
  if (src.routeChosen) return;
  const proxy = async () => {
    try {
      const r = await fetch("/hf/_status");
      const j = r.ok ? await r.json() : null;
      return !!(j?.proxy && j.repos.includes(src.repo));
    } catch { return false; }
  };
  let route = state.route;
  if (route === "auto") {
    try {
      await net.list(new Endpoint(src.repo, "hub"), "");
      route = "direct";
    } catch {
      route = (await proxy()) ? "proxy" : "none";
    }
  }
  if (route === "none" || (route === "proxy" && !(await proxy()))) {
    const e = new Error("no route");
    e.userMessage = `${src.repo} does not answer without a token (it is private or not published yet) and this page is not served by the ` +
      "local proxy. Run “python web/globe/serve.py” from the repository and open the address it prints.";
    throw e;
  }
  src.setRoute(route === "proxy" ? "proxy" : "hub");
  src.routeChosen = route;
}

function wire() {
  $("source").onchange = (e) => { state.preset = null; setSource(e.target.value); };
  $("var").onchange = (e) => { state.preset = null; setVariable(e.target.value); };
  $("profile").onchange = (e) => { state.preset = null; state.profile = e.target.value; fillSourceControls(); if (!source.vars[state.v] || !catalog.profiles[state.profile]?.has(state.v)) state.v = $("var").value; setVariable(state.v); };
  const dayStart = () => state.t - (state.t % DAY), tod = () => state.t % DAY;
  $("year").onchange = (e) => {
    const months = [...monthsMap.keys()].filter((m) => m.startsWith(e.target.value));
    const want = `${e.target.value}-${monthOf(state.t).slice(5)}`;
    setTime(Date.parse(`${months.includes(want) ? want : months[0]}-01T00:00:00Z`) + tod()); fillDate();
  };
  $("month").onchange = (e) => { setTime(Date.parse(`${e.target.value}-01T00:00:00Z`) + tod()); fillDate(); };
  $("day").onchange = (e) => setTime(Date.parse(`${monthOf(state.t)}-${pad(+e.target.value)}T00:00:00Z`) + tod());
  $("prev-day").onclick = () => { notice = ""; setTime(state.t - DAY); };
  $("next-day").onclick = () => { notice = ""; setTime(state.t + DAY); };
  $("time").oninput = (e) => setTime(dayStart() + +e.target.value * 60000, { quiet: true });
  $("play").onclick = () => setPlaying(!state.playing);
  $("speed").onchange = (e) => setSpeed(+e.target.value);
  for (const b of $("speed-seg").children) b.onclick = () => setSpeed(+b.dataset.speed);
  for (const b of $("mode").children) b.onclick = () => setMode(b.dataset.mode);
  $("menu").onclick = () => setFolded(false);
  $("fold").onclick = () => setFolded(true);
  phone.addEventListener("change", () => setFolded(phone.matches));
  // on a phone a touch on the globe puts the panel away
  $("globe").addEventListener("pointerdown", () => { if (phone.matches) setFolded(true); });
  $("legend").onclick = () => $("legend").classList.toggle("open");
  const SPEEDS = [...$("speed-seg").children].map((b) => +b.dataset.speed);
  $("speed-cycle").onclick = () => setSpeed(SPEEDS[(SPEEDS.indexOf(state.speed) + 1) % SPEEDS.length]);
  for (const b of $("diff-radios").children) b.onclick = () => { state.preset = null; setDiff(b.dataset.diff); };
  $("all-vars").onclick = () => { setMode("all"); $("g-data").open = true; $("var").focus(); };
  buildSimple();
  $("blend").onchange = (e) => { state.blend = e.target.checked; planDirty = true; invalidate(); };
  const setR = () => { state[state.diff === "off" ? "range" : "diffRange"] = [+$("rmin").value, +$("rmax").value]; updateLegend(); };
  $("rmin").onchange = setR; $("rmax").onchange = setR;
  $("fit").onclick = fitRange;
  $("reset-range").onclick = () => { state[state.diff === "off" ? "range" : "diffRange"] = null; updateLegend(); };
  $("diff").onchange = (e) => setDiff(e.target.value);
  $("cmp-date").onchange = readCompare; $("cmp-hour").onchange = readCompare;
  $("cmp-snap").onchange = (e) => {
    state.diffSnap = e.target.checked;
    if (state.diffSnap && state.diffLag % 24) setCompareLag(Math.round(state.diffLag / 24) * 24 || Math.sign(state.diffLag) * 24);
    else showCompare();
  };
  // the other way round: show the comparison time, compare with the one shown now
  $("cmp-swap").onclick = () => { const lag = state.diffLag; state.diffLag = -lag; notice = ""; showError(); resetTextures(); setTime(state.t - lag * HOUR); updateLegend(); refreshPopup(); };
  $("upscale").onchange = (e) => { state.upscale = e.target.value; updateLegend(); };
  $("swap").onclick = () => setSource(state.source === "era5" ? "era5-land" : "era5");
  for (const k of ["opacity", "lines", "shade"]) $(k).oninput = (e) => { state[k] = +e.target.value; invalidate(); };
  $("sun").onchange = (e) => { state.sun = e.target.value; $("shade-wrap").style.opacity = state.sun === "indicator" ? 0.4 : 1; invalidate(); };
  $("twilight").onchange = (e) => { state.twilight = e.target.checked; invalidate(); };
  $("eclipses").onchange = (e) => { state.eclipses = e.target.checked; invalidate(); };
  $("detail").onchange = (e) => { state.detail = e.target.checked ? DETAIL_BUDGET : 0; view.key = null; invalidate(); };
  $("focus").onchange = (e) => { camera.focus = e.target.value; invalidate(); };
  $("far").onclick = () => { camera.focus = "earth"; $("focus").value = "earth"; camera.goal.alt = 260; camera.goal.lat = 60; invalidate(); };
  $("frame").onchange = (e) => { state.frame = e.target.value; };
  $("moon-scale").onchange = (e) => { state.moonScale = +e.target.value; invalidate(); };
  $("orbit").onchange = (e) => { state.orbit = e.target.checked; invalidate(); };
  $("soil-toggle").onclick = () => {
    soil.armed = !soil.armed;
    $("soil-toggle").classList.toggle("on", soil.armed);
    $("soil-hint").textContent = soil.armed ? " and its soil profile" : "";
    if (!soil.armed) soil.close(); else if (popupAt) soil.setPoint(popupAt.lat, popupAt.lon);
  };
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === " ") { e.preventDefault(); setPlaying(!state.playing); }
    if (e.key === "ArrowRight") setTime(state.t + HOUR);
    if (e.key === "ArrowLeft") setTime(state.t - HOUR);
  });
  window.addEventListener("resize", invalidate);
  // controls reflect the state read from the URL
  $("diff").value = state.diff; $("upscale").value = state.upscale;
  setSpeed(state.speed); $("blend").checked = state.blend; $("sun").value = state.sun;
  setMode(state.mode); setPlaying(state.playing); showDiffChoice(); setFolded(phone.matches);
  $("shade").value = state.shade; $("opacity").value = state.opacity; $("lines").value = state.lines;
  $("twilight").checked = state.twilight; $("eclipses").checked = state.eclipses; $("detail").checked = state.detail > 0;
  $("frame").value = state.frame; $("moon-scale").value = state.moonScale; $("orbit").checked = state.orbit;
  $("shade-wrap").style.opacity = state.sun === "indicator" ? 0.4 : 1;
  wireTelemetry();
}
function setDiff(mode) {
  state.diff = mode; $("diff").value = mode;
  showDiffChoice();
  resetTextures(); planDirty = true;
  updateLegend(); showCompare(); refreshPopup(); invalidate();
}
function showDiffChoice() {
  for (const b of $("diff-radios").children) { b.classList.toggle("on", b.dataset.diff === state.diff); b.setAttribute("aria-checked", b.dataset.diff === state.diff); }
}
function setPlaying(on) {
  state.playing = on; playRate = 1;
  $("play").innerHTML = on
    ? '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 18 18"><path d="M4 3h3.5v12H4zM10.5 3H14v12h-3.5z" fill="#141922"/></svg>'
    : '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 18 18"><path d="M5 3l10 6-10 6z" fill="#141922"/></svg>';
  $("play").setAttribute("aria-label", on ? "Pause" : "Play"); $("play").title = on ? "Pause (space bar)" : "Play (space bar)";
  if (on) notice = "";
  planDirty = true; showError(); invalidate(); updateChrome();
}

// --- the panel: simple and full modes, stories, summaries ----------------------------

function setSpeed(v) {
  state.speed = v; $("speed").value = v;
  let label = `${v} h/s`;
  for (const b of $("speed-seg").children) { b.classList.toggle("on", +b.dataset.speed === v); if (+b.dataset.speed === v) label = b.textContent; }
  $("speed-cycle").textContent = label;
}
function setMode(mode) {
  state.mode = mode;
  $("simple").hidden = mode !== "simple"; $("all").hidden = mode !== "all";
  for (const b of $("mode").children) { b.classList.toggle("on", b.dataset.mode === mode); b.setAttribute("aria-pressed", b.dataset.mode === mode); }
  try { localStorage.setItem("neve-globe-mode", mode); } catch { /* private mode: not kept */ }
}
// What the six buttons of the simple panel show: the first source listed that is the one
// in use, else the first that has the variable.
const CHIPS = [
  { label: "Temperature", at: [["era5-land", "t2m"], ["era5", "t2m"]] },
  { label: "Rain", at: [["era5-land", "tp"], ["era5", "tp"]] },
  { label: "Snow", at: [["era5-land", "sde"], ["era5", "sd"]] },
  { label: "Soil water", at: [["era5-land", "swvl1"]] },
  { label: "Sunlight", at: [["era5-land", "ssrd"], ["era5", "ssrd"]] },
  { label: "Wind gusts", at: [["era5", "i10fg"]] },
];
/** Stories: a view of the data set up in one click. */
// The stories of the simple panel. Each event was looked up in the data before it was
// listed (README, "Stories"). `set`: source, variable, start `t` and `stop` (UTC), speed
// in hours of data a second, the eye's place, and either a colour `range` (display
// units) or a difference from another date (`lag` hours back, `diffRange`). The first
// six are shown; "More stories" shows the rest.
const YEAR_H = 8760;
const PRESETS = [
  { id: "day", title: "A day of temperature", sub: "The daily cycle follows the Sun",
    set: { source: "era5-land", v: "t2m", fromMidnight: true, play: true } },
  { id: "rain", title: "Rain as it falls", sub: "Hour by hour; dry stays dry",
    set: { source: "era5-land", v: "tp", fromMidnight: true, play: true } },
  { id: "eclipse2024", title: "Eclipse, 8 April 2024", sub: "The Moon\u2019s shadow cools the ground", demo: "eclipse2024" },
  { id: "katrina", title: "Hurricane Katrina, 2005", sub: "Pressure falls to 935 hPa at landfall",
    set: { source: "era5", v: "msl", t: "2005-08-27T00:00:00Z", stop: "2005-08-30T00:00:00Z", speed: 4, range: [940, 1025],
      view: { lat: 27, lon: -88, alt: 0.5 }, play: true } },
  { id: "nino", title: "El Ni\u00f1o against La Ni\u00f1a", sub: "Dec 1997 minus Dec 1998",
    set: { source: "era5", v: "sst", t: "1997-12-15T12:00:00Z", diff: "date", lag: -YEAR_H, diffRange: [-6, 6], view: { lat: 0, lon: -130, alt: 1.6 },
      speed: 24, play: true } }, // sea temperature changes by the day: slower would look frozen
  { id: "soil", title: "Soil under a point", sub: "Four soil layers, as a profile",
    set: { source: "era5-land", v: "swvl1", soil: true } },
  { id: "eclipse2017", title: "Eclipse, 21 August 2017", sub: "The same effect across the USA", demo: "eclipse2017" },
  { id: "milton", title: "Hurricane Milton\u2019s moisture, 2024", sub: "Water vapour spirals into Florida",
    set: { source: "era5", v: "tcwv", t: "2024-10-07T00:00:00Z", stop: "2024-10-10T12:00:00Z", speed: 4, range: [10, 75],
      view: { lat: 25, lon: -80, alt: 1.1 }, play: true } },
  { id: "uk40", title: "Britain\u2019s 40 \u00b0C day, 2022", sub: "19 July: 37 \u00b0C on the 9 km grid",
    set: { source: "era5-land", v: "t2m", t: "2022-07-19T04:00:00Z", stop: "2022-07-19T15:00:00Z", speed: 1, range: [10, 42],
      view: { lat: 52.8, lon: -1.2, alt: 0.2 }, play: true } },
  { id: "heatdome", title: "Heat dome, June 2021", sub: "Western Canada against a year before",
    set: { source: "era5-land", v: "t2m", t: "2021-06-25T00:00:00Z", stop: "2021-07-01T00:00:00Z", speed: 24, diff: "date", lag: YEAR_H, diffRange: [-20, 20],
      view: { lat: 50, lon: -120, alt: 0.7 }, play: true } },
  { id: "texas", title: "Texas freeze, February 2021", sub: "Arctic air against a year before",
    set: { source: "era5-land", v: "t2m", t: "2021-02-10T00:00:00Z", stop: "2021-02-18T00:00:00Z", speed: 24, diff: "date", lag: YEAR_H, diffRange: [-25, 25],
      view: { lat: 35, lon: -98, alt: 0.9 }, play: true } },
  { id: "storm1987", title: "The Great Storm of 1987", sub: "Gusts near 40 m/s cross England",
    set: { source: "era5", v: "i10fg", t: "1987-10-15T15:00:00Z", stop: "1987-10-16T12:00:00Z", speed: 2, range: [0, 40],
      view: { lat: 51, lon: -1, alt: 0.4 }, play: true } },
  { id: "waves", title: "Atlantic storm waves, 2022", sub: "Seas of 16 m in late February",
    set: { source: "era5", v: "swh", t: "2022-02-19T00:00:00Z", stop: "2022-02-24T00:00:00Z", speed: 8, range: [0, 14],
      view: { lat: 52, lon: -28, alt: 1.0 }, play: true } },
  { id: "cape", title: "Tornado fuel, 27 April 2011", sub: "Storm energy over the US South",
    set: { source: "era5", v: "cape", t: "2011-04-27T06:00:00Z", stop: "2011-04-28T06:00:00Z", speed: 2, range: [0, 3500],
      view: { lat: 33.5, lon: -89, alt: 0.6 }, play: true } },
  { id: "snow", title: "Winter moves in", sub: "Snow cover spreads, Oct to Dec 2025",
    set: { source: "era5-land", v: "sde", t: "2025-10-01T00:00:00Z", stop: "2025-12-31T00:00:00Z", speed: 72, range: [0, 0.6],
      view: { lat: 55, lon: 60, alt: 2.4 }, play: true } },
];
const PRESETS_SHOWN = 6;
async function applyPreset(p) {
  if (phone.matches) setFolded(true);
  if (p.demo) { await runDemo(p.demo); state.preset = p.id; updateChrome(); return; }
  const c = p.set;
  setPlaying(false); state.stopAt = c.stop ? Date.parse(c.stop) : null;
  Object.assign(state, { v: c.v, profile: "compact", blend: true, diff: c.diff ?? "off", range: null, diffRange: null });
  if (c.t) state.t = Date.parse(c.t);
  else if (c.fromMidnight && state.t != null) state.t -= state.t % DAY;
  if (c.lag) { state.diffLag = c.lag; state.diffSnap = c.lag % 24 === 0; }
  if (c.view) { camera.focus = "earth"; $("focus").value = "earth"; camera.goal = { ...c.view }; }
  $("blend").checked = true; setSpeed(c.speed ?? 2);
  await setSource(c.source);
  state.range = c.range ?? null; state.diffRange = c.diffRange ?? null;
  setDiff(state.diff);
  armSoil(!!c.soil);
  if (c.soil) { notice = `${window.matchMedia("(pointer: coarse)").matches ? "Tap" : "Click"} a place on land to see its four soil layers.`; showError(); }
  state.preset = p.id;
  if (c.play) setPlaying(true);
  updateChrome();
}
/** Arm or disarm the soil profile (the button under Tools does the same). */
function armSoil(on) { if (soil && soil.armed !== on) $("soil-toggle").click(); }
/** A variable button of the simple panel: that variable as plain values, compact. */
async function pickChip(chip) {
  if (phone.matches) setFolded(true);
  state.preset = null; state.stopAt = null;
  armSoil(false);
  const [id, v] = chip.at.find((a) => a[0] === state.source) ?? chip.at[0];
  const plain = state.diff === "off" && state.profile === "compact";
  Object.assign(state, { v, profile: "compact", range: null, diffRange: null });
  if (state.diff !== "off") setDiff("off");
  if (id === state.source && plain) return setVariable(v);
  return setSource(id);
}
function buildSimple() {
  for (const p of PRESETS) {
    const b = document.createElement("button");
    b.dataset.id = p.id;
    b.innerHTML = `<span class="t">${p.title}</span><span class="s">${p.sub}</span>`;
    b.onclick = () => applyPreset(p);
    $("presets").append(b);
  }
  const more = $("more-stories"), n = PRESETS.length - PRESETS_SHOWN;
  const showMore = (on) => {
    $("presets").classList.toggle("few", !on);
    more.firstElementChild.textContent = on ? "Fewer stories" : `More stories (${n})`;
    more.setAttribute("aria-expanded", on);
    try { localStorage.setItem("neve-globe-stories", on ? "all" : "few"); } catch { /* not kept */ }
  };
  more.onclick = () => showMore($("presets").classList.contains("few"));
  showMore(stored("neve-globe-stories") === "all");
  CHIPS.forEach((c, i) => {
    const b = document.createElement("button");
    b.textContent = c.label; b.dataset.i = i;
    b.onclick = () => pickChip(c);
    $("chips").append(b);
  });
}
const SPEED_TEXT = { 0.2: "1 hour in 5 seconds", 0.5: "half an hour a second", 1: "1 hour a second", 2: "2 hours a second", 4: "4 hours a second", 8: "8 hours a second", 24: "a day a second", 72: "3 days a second" };
const SUN_TEXT = { indicator: "a beam", lighting: "shading", both: "a beam and shading" };
/** The parts of the page that only repeat the state: one-line summaries of the groups,
 *  "now showing", which story and variable are lit, the buffer on the time slider and
 *  the short status at the top right. Cheap; called a few times a second. */
function updateChrome() {
  if (!source || state.t == null) return;
  const v = V(), where = source.id === "era5-land" ? "ERA5-Land, 0.1\u00b0" : "ERA5, 0.25\u00b0";
  const cap = (x) => x.charAt(0).toUpperCase() + x.slice(1);
  const showing = state.diff === "off" ? "values" : diffText();
  $("now-title").textContent = $("menu-label").textContent = v?.name ?? state.v;
  $("now-detail").textContent = `${where} \u00b7 ${state.profile} \u00b7 ${showing}`;
  $("sum-data").textContent = `${where.split(",")[0]} \u00b7 ${v?.name ?? state.v} \u00b7 ${state.profile}`;
  $("sum-time").textContent = `${$("bar-date").textContent} \u00b7 ${SPEED_TEXT[state.speed] ?? `${state.speed} h/s`}`;
  $("sum-compare").textContent = state.diff === "off" ? "The values themselves" : cap(diffText());
  const [lo, hi] = rangeNow();
  $("sum-look").textContent = `${fmtNum(lo)} to ${fmtNum(hi)}${v?.unit ? ` ${v.unit}` : ""} \u00b7 smoothing ${state.upscale}`;
  $("sum-sky").textContent = `Sun as ${SUN_TEXT[state.sun]} \u00b7 eclipse shadows ${state.eclipses ? "on" : "off"}`;
  $("sum-tools").textContent = `${telemetry.requests} requests \u00b7 ${fmtBytes(telemetry.bytes)}`;
  for (const b of $("presets").children) b.classList.toggle("on", b.dataset.id === state.preset);
  for (const b of $("chips").children) b.classList.toggle("on", CHIPS[+b.dataset.i].at.some((a) => a[0] === state.source && a[1] === state.v));
  // the time slider: played part, then what is in memory ahead
  const b = monthsReady ? (state.playing && buffer ? buffer : bufferState()) : null;
  const hod = (state.t % DAY) / HOUR, f = (x) => (x >= 10 ? x.toFixed(0) : x.toFixed(1));
  $("time").style.setProperty("--pos", `${(100 * hod / 24).toFixed(2)}%`);
  $("time").style.setProperty("--buf", `${Math.min(100, 100 * (hod + (b ? b.ahead : 0)) / 24).toFixed(2)}%`);
  const bits = [];
  if (state.playing && b) {
    bits.push(playRate < 0.85 ? `Playing at ${f(state.speed * playRate)} of ${f(state.speed)} h/s while data loads` : `Buffered ${f(b.ahead)} h ahead`);
  }
  bits.push(`${fmtBytes(telemetry.bytes)} this session`);
  if (phone.matches) bits.length = 1; // room for one of the two
  $("chip").textContent = bits.join(" \u00b7 ");
}

// --- demos --------------------------------------------------------------------------

// The total solar eclipses of 2017 and 2024 over North America, as ERA5 saw them: the
// hour-to-hour change of 2 m temperature, with the Moon's shadow outlined, from 15 to
// 21 UTC.
const DEMOS = {
  // close enough that ERA5-Land, switched to for contrast, loads its hourly data too
  eclipse2017: { date: "2017-08-21", view: { lat: 39, lon: -97, alt: 0.75 } },
  eclipse2024: { date: "2024-04-08", view: { lat: 37, lon: -92, alt: 0.75 } },
};
async function runDemo(name) {
  const d = DEMOS[name];
  if (!d) return;
  setPlaying(false); armSoil(false);
  // the standard profile (within 0.1 K): the compact one (1 K) is coarser than the effect
  Object.assign(state, { v: "t2m", profile: "standard", eclipses: true, speed: 1, blend: true, t: Date.parse(`${d.date}T15:00:00Z`) });
  if (state.sun === "lighting") state.sun = "both";
  camera.focus = "earth"; camera.goal = { ...d.view };
  for (const k of ["eclipses", "blend"]) $(k).checked = true;
  setSpeed(1); $("sun").value = state.sun; $("focus").value = "earth";
  // the change over one hour shows the shadow's cooling most plainly; "change from the
  // day before" is one choice away under Show
  state.diff = "hour"; $("diff").value = "hour";
  await setSource("era5");
  state.diffRange = [-3, 3];
  setDiff("hour");
  state.stopAt = Date.parse(`${d.date}T21:00:00Z`);
  setPlaying(true);
}

// --- telemetry panel ----------------------------------------------------------------

let telDirty = true;
function wireTelemetry() {
  telemetry.listeners.add(() => { telDirty = true; });
  $("tel-clear").onclick = () => telemetry.clear();
  $("tel-copy").onclick = async () => {
    try { await navigator.clipboard.writeText(JSON.stringify(telemetry.toJSON(), null, 1)); $("tel-copy").textContent = "copied"; }
    catch { $("tel-copy").textContent = "copy refused"; }
    setTimeout(() => { $("tel-copy").textContent = "copy JSON"; }, 1500);
  };
  $("tel-save").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(telemetry.toJSON(), null, 1)], { type: "application/json" }));
    a.download = `neve-globe-telemetry-${new Date().toISOString().slice(0, 19).replace(/:/g, "")}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  $("telemetry").ontoggle = () => { telDirty = true; };
  setInterval(drawTelemetry, 400);
}
const KIND_TEXT = { index: "index", base: "base band", detail: "detail band", tile: "tile", point: "point series", listing: "listing" };
function drawTelemetry() {
  if (!telDirty) return;
  telDirty = false;
  const s = telemetry.summary();
  $("tel-brief").textContent = `${s.requests} requests, ${fmtBytes(s.bytes)}, cache ${s.cache.hits} hits / ${s.cache.fetched} fetched`;
  if (!$("telemetry").open) return;
  const kinds = Object.entries(s.byKind).map(([k, v]) =>
    `  ${(KIND_TEXT[k] ?? k).padEnd(12)} ${String(v.requests).padStart(5)} req ${fmtBytes(v.bytes).padStart(10)}` +
    (v.cacheHits || v.fetched ? `  from memory ${v.cacheHits}, fetched ${v.fetched}` : "") + (v.decodeMs ? `  decode ${v.decodeMs.toFixed(0)} ms` : "")).join("\n");
  const routes = Object.entries(s.byRoute).map(([k, v]) => `${k}: ${v.requests} req, ${fmtBytes(v.bytes)}`).join("; ");
  $("tel-totals").textContent =
    `${s.requests} requests (${s.errors} without a good answer: a 404 for a folder that is not published counts), ${fmtBytes(s.bytes)} received\n` +
    `throughput: average ${fmtBytes(s.averageBytesPerSecond)}/s over ${s.busySeconds.toFixed(1)} s with a request in flight, peak ${fmtBytes(s.peakBytesPerSecond)}/s\n` +
    `decode: ${s.decodeMs.toFixed(0)} ms in ${s.decodeJobs} jobs on ${pool.size} workers\n` +
    `pieces served from memory ${s.cache.hits}, fetched ${s.cache.fetched}\n${kinds}\nvia ${routes || "-"}` +
    (s.droppedFromLog ? `\n(log shows the last ${s.logged} requests; ${s.droppedFromLog} older ones are in the totals only)` : "");
  const rows = telemetry.log.slice(-120).reverse().map((e) => {
    const via = e.route + (e.upstream ? ` (${e.upstream})` : "");
    const range = e.start == null ? "" : `${e.start}-${e.end - 1}`;
    const file = e.file.length > 34 ? "…" + e.file.slice(-33) : e.file;
    return `<tr${e.error ? ' class="err"' : ""} title="${e.error ? e.error.replace(/"/g, "&quot;") : e.file}"><td>${(e.t / 1000).toFixed(2)}</td><td>${KIND_TEXT[e.kind] ?? e.kind}</td>` +
      `<td>${file}</td><td>${range}</td><td>${e.bytes}</td><td>${e.status ?? "…"}</td><td>${e.ms ?? ""}</td><td>${via}</td><td>${e.decodeMs ? e.decodeMs.toFixed(1) : ""}</td></tr>`;
  });
  $("tel-log").tBodies[0].innerHTML = rows.join("");
}

// --- status and URL -----------------------------------------------------------------

function drawStatus(eph) {
  const H = Math.floor(state.t / HOUR), cur = refAt(H), e = handles.get(cur.month);
  const parts = [];
  if (e?.pending) parts.push(`opening ${state.v} ${cur.month} …`);
  if (e?.h) {
    const u = source.unitName;
    if (view.detail) {
      const have = view.units.filter((x) => cache.has(unitKey(e.h, cur.day, x))).length;
      const live = view.units.filter((x) => !source.unitEmpty(e.h, cur.day, x)).length;
      parts.push(`Showing ${source.grid.d}° hourly data: ${view.units.length} ${u}s in view` +
        (live < view.units.length ? ` (${view.units.length - live} all sea, nothing to fetch)` : "") + `, ${Math.min(have, live)} of ${live} loaded.`);
    } else if (source.coarse) {
      parts.push(`Showing the ${(source.grid.d * source.coarse.stride).toFixed(1)}° preview (base band, a step every ${source.coarse.stepHours} h` +
        `${state.blend ? ", blended in between" : ""}): one request per day. ` +
        (state.detail ? `${view.live ?? view.units.length} ${u}s with data in view; detail loads at ${state.detail} or fewer.` : "Detail is off."));
      if (state.diff === "hour") parts.push("The change from the previous hour needs the hourly data: zoom in until detail loads. The preview shows the change over 4 hours instead.");
    }
    if (e.fresh) { e.fresh = false; e.indexText = `Month index: ${fmtBytes(e.h.headBytes)} in ${(e.h.openMs / 1000).toFixed(2)} s (once per file).`; }
  }
  if (state.playing && buffer) {
    const rate = state.speed * playRate, f = (x) => (x >= 10 ? x.toFixed(0) : x.toFixed(1));
    parts.push(playRate < 0.85
      ? `Playing at ${f(rate)} h/s instead of ${f(state.speed)} h/s while data loads (${f(buffer.ahead)} h ahead in memory).`
      : `Buffered ${f(buffer.ahead)} h ahead.`);
  }
  const up = resolveMode(state.upscale, state.v);
  if (up) parts.push(`Upscaling: ${state.upscale === "auto" ? `auto, ${MODE_NAMES[up]} for ${state.v}` : MODE_NAMES[up]} (display only; the data are unchanged).`);
  const lag = lagHours(source.coarse && !view.detail ? source.coarse.stepHours : 1);
  if (lag) {
    const was = refAt(H - lag), we = handles.get(was.month);
    if (we?.error) parts.push(`No change can be shown: the ${lag > 0 ? "earlier" : "later"} time (${was.month}) is not published for ${state.v}.`);
  }
  const b = burst ?? lastBurst;
  if (b) {
    parts.push(`${burst ? "Loading" : "Last load"} (${b.date}): ${b.coarse ? `${b.coarse} preview day(s), ` : ""}${b.units} ${source.unitName}-day(s), ` +
      `${fmtBytes(b.bytes)} in ${b.requests} requests` + (b.wallMs ? `, ${(b.wallMs / 1000).toFixed(2)} s wall` : "") +
      `; decode ${(b.decodeMs / 1000).toFixed(2)} s on ${pool.size} workers.`);
  }
  if (e?.indexText) parts.push(e.indexText);
  parts.push(`Session: ${fmtBytes(telemetry.bytes)} in ${telemetry.requests} requests${source.routeChosen === "proxy" ? " (through the local proxy)" : ""}.`);
  $("status").textContent = parts.join(" ");
  $("sky").textContent =
    `Sun overhead at ${fmtLat(eph.subsolar.lat)} ${fmtLon(eph.subsolar.lon)}. ` +
    `Moon overhead at ${fmtLat(eph.sublunar.lat)} ${fmtLon(eph.sublunar.lon)}, ${Math.round(eph.moonDistKm).toLocaleString("en")} km, ` +
    `${(100 * eph.moonLit).toFixed(0)} % lit (${eph.waxing ? "waxing" : "waning"}).`;
}
let urlAt = 0;
function updateUrl(force) {
  const now = performance.now();
  if (!force && now - urlAt < 1500) return;
  urlAt = now;
  const p = new URLSearchParams();
  p.set("source", state.source); p.set("var", state.v); p.set("profile", state.profile);
  const d = new Date(state.t);
  p.set("date", iso(state.t).slice(0, 10)); p.set("hour", (d.getUTCHours() + d.getUTCMinutes() / 60).toFixed(2));
  p.set("sun", state.sun);
  if (state.speed !== 2) p.set("speed", state.speed);
  if (state.mode === "all") p.set("ui", "all");
  if (state.diff !== "off") p.set("diff", state.diff);
  if (state.diff === "date") { p.set("cmp", iso(compareTime()).slice(0, 13)); if (!state.diffSnap) p.set("snap", 0); }
  if (state.upscale !== "off") p.set("upscale", state.upscale);
  if (!state.blend) p.set("blend", 0);
  if (state.twilight) p.set("twilight", 1);
  if (!state.eclipses) p.set("eclipses", 0);
  if (state.shade !== 0.4) p.set("shade", state.shade);
  if (state.opacity !== 0.85) p.set("opacity", state.opacity);
  if (state.lines !== 0.6) p.set("lines", state.lines);
  if (!state.orbit) p.set("orbit", 0);
  if (state.moonScale !== 1) p.set("moon", state.moonScale);
  if (state.frame !== "earth") p.set("frame", state.frame);
  if (camera.focus !== "earth") p.set("focus", camera.focus);
  if (!state.detail) p.set("detail", "off");
  if (state.route !== "auto") p.set("hf", state.route);
  const g = camera.goal;
  history.replaceState(null, "", `?${p}#${g.lat.toFixed(2)}/${(((g.lon + 540) % 360) - 180).toFixed(2)}/${g.alt.toPrecision(3)}`);
}

// --- frame loop ---------------------------------------------------------------------

let lastFrame = 0, lastGmst = null, orbit = null, orbitAt = -1e18, lastView = 0, lastStatus = 0;
function loop(nowMs) { requestAnimationFrame(loop); frame(nowMs); }
function frame(nowMs) {
  const dt = Math.min(0.5, (nowMs - lastFrame) / 1000 || 0);
  lastFrame = nowMs;
  if (!source || state.t == null) return;
  if (state.playing) advance(dt);
  if (!dirty && !state.playing && !camera.frame?.moving && !inflight.size) return;
  dirty = false;

  const eph = A.ephemeris(state.t);
  if (state.frame === "stars" && lastGmst != null) {
    let d = eph.gmst - lastGmst;
    d -= 360 * Math.round(d / 360);
    camera.goal.lon -= d; camera.cur.lon -= d;
  }
  lastGmst = eph.gmst;
  const moonDrawR = A.MOON_R * state.moonScale;
  const cam = camera.update(dt, eph, moonDrawR);
  if (cam.moving || nowMs - lastView > 300 || planDirty) { lastView = nowMs; computeView(); }
  if (planDirty || state.playing) plan();
  const stepChanged = texDirty;
  if (texDirty || state.playing) syncTextures();
  if (stepChanged) refreshPopup();

  // the Moon's orbit: recomputed when the time has moved on by an hour
  if (state.orbit && Math.abs(state.t - orbitAt) > HOUR) { orbit = A.moonOrbit(state.t, 240); orbitAt = state.t; }
  if (state.orbit && orbit) {
    const pts = new Float32Array(orbit.length);
    for (let i = 0; i < orbit.length; i += 3) pts.set(A.eqToEarth([orbit[i], orbit[i + 1], orbit[i + 2]], eph.gmst), i);
    renderer.setOrbit(pts);
  }
  const X = eph.moon.map((x) => -x / eph.moonDist);
  const pd = eph.eclPole[0] * X[0] + eph.eclPole[1] * X[1] + eph.eclPole[2] * X[2];
  const Zr = eph.eclPole.map((x, i) => x - pd * X[i]), zn = Math.hypot(...Zr), Z = Zr.map((x) => x / zn);
  const v = V(), isDiff = state.diff !== "off", [lo, hi] = rangeNow();
  const tH = state.t / HOUR, H = Math.floor(tH);
  const sh = source.coarse?.stepHours ?? 1;
  // where the Sun and the Moon are overhead at the start and the end of this UTC day
  const day0 = state.t - (state.t % DAY), e0 = A.ephemeris(day0), e1 = A.ephemeris(day0 + DAY);
  const trackOf = (a, b) => [((a.lon % 360) + 360) % 360, 360 + ((((a.lon - b.lon) % 360) + 540) % 360) - 180, a.lat, b.lat];
  const eyeDist = Math.hypot(...cam.eye);
  renderer.render({
    camera: cam, sidereal: eph.gmst * RAD,
    sunDir: eph.sunDir, sunDist: eph.sunDist, moon: eph.moon, moonDrawR, moonTrueR: A.MOON_R, moonX: X, moonZ: Z, earthShadowR: A.EARTH_SHADOW_R,
    lo: isDiff ? lo / scaleOf() : source.fromDisplay(state.v, lo), hi: isDiff ? hi / scaleOf() : source.fromDisplay(state.v, hi),
    opacity: state.opacity, shade: state.shade,
    useDetail: view.detail, useCoarse: !!source.coarse,
    fracCoarse: state.blend ? (tH - Math.floor(H / sh) * sh) / sh : 0, fracDetail: state.blend ? tH - H : 0,
    ...frameData, fadeLow: !!v.fadeLow && !isDiff, lines: state.lines, ambient: 0.1, eclipses: state.eclipses, showData: true,
    marker, showOrbit: state.orbit,
    indicator: state.sun !== "lighting", lighting: state.sun !== "indicator", twilight: state.twilight,
    sunTrack: trackOf(e0.subsolar, e1.subsolar), moonTrack: trackOf(e0.sublunar, e1.sublunar),
    hourNow: (state.t % DAY) / HOUR, upscale: resolveMode(state.upscale, state.v),
    beamRadius: Math.min(3, Math.max(0.002, 0.011 * Math.max(0.05, eyeDist - 1))), beamLength: Math.max(0.5, 0.3 + 0.8 * (eyeDist - 1)),
  });
  placeLabels(eph, cam, moonDrawR);
  if (nowMs - lastStatus > 250) { lastStatus = nowMs; drawStatus(eph); showTime(); updateUrl(); }
  if (popupAt) {
    const s = camera.project(unitVector(popupAt.lat, popupAt.lon)), behind = !s || s.z > Math.sqrt(Math.max(0, eyeDist * eyeDist - 1));
    $("popup").style.left = `${s?.x ?? 0}px`; $("popup").style.top = `${s?.y ?? 0}px`;
    $("popup").style.visibility = behind ? "hidden" : "visible";
  }
}
function placeLabels(eph, cam, moonR) {
  const L = $("moon-label"), s = camera.project(eph.moon);
  const sizePx = s ? moonR / (s.z * cam.pixel) : 0;
  // hidden when off screen, behind the Earth, or large enough to be seen as a disc
  const b = eph.moon.map((x, i) => x - cam.eye[i]), dist = Math.hypot(...b), dir = b.map((x) => x / dist);
  const tca = -(cam.eye[0] * dir[0] + cam.eye[1] * dir[1] + cam.eye[2] * dir[2]);
  const h2 = cam.eye[0] ** 2 + cam.eye[1] ** 2 + cam.eye[2] ** 2 - tca * tca;
  const hidden = !s || s.x < 0 || s.y < 0 || s.x > cam.w || s.y > cam.h || sizePx > 14 || (tca > 0 && tca < dist && h2 < 1);
  L.hidden = hidden;
  if (!hidden) { L.style.left = `${s.x}px`; L.style.top = `${s.y}px`; }
}
/** How many days after the current one may be held in memory for the view (per time
 *  stream: two when a change is shown), so that buffering ahead stays inside the cache. */
function maxDaysAhead(streams) {
  let perDay = 0, cap = UNIT_CACHE_BYTES;
  if (view.detail) for (const u of view.units) perDay += (u.x1 - u.x0) * (u.y1 - u.y0) * 24 * 4;
  else if (source.coarse) { const c = source.coarse; perDay = c.nx * c.ny * (24 / c.stepHours) * 4; cap = COARSE_CACHE_BYTES; }
  if (!perDay) return 1;
  return Math.max(1, Math.min(MAX_DAYS_AHEAD, Math.floor((0.7 * cap) / (perDay * streams)) - 1));
}
/** Is the day holding absolute hour hh in memory for the view? must: the time being
 *  shown, which has to be there; other days also pass when they cannot be had at all
 *  (not published, or the month failed to open), so playback reaches them and says so. */
function dayReady(hh, must) {
  const r = refAt(hh), e = handles.get(r.month);
  if (!e?.h) return !must && (!!e?.error || !monthsMap.has(r.month));
  if (r.day >= e.h.nDays) return true;
  if (source.coarse && !view.detail) return cache.has(coarseKey(e.h, r.day));
  if (view.detail) {
    const live = view.units.filter((u) => !source.unitEmpty(e.h, r.day, u));
    return live.filter((u) => cache.has(unitKey(e.h, r.day, u))).length >= 0.6 * live.length;
  }
  return true;
}
/** The playback buffer: hours of data in memory ahead of the replay time (for every time
 *  shown), and whether that is everything the cache may hold ahead (full). */
function bufferState() {
  const H = Math.floor(state.t / HOUR), part = (state.t % HOUR) / HOUR;
  const lag = lagHours(source.coarse && !view.detail ? source.coarse.stepHours : 1);
  const maxAhead = maxDaysAhead(lag ? 2 : 1);
  let ahead = Infinity, full = true;
  for (const g of lag ? [0, lag] : [0]) {
    const x = H - g, hod = ((x % 24) + 24) % 24;
    let d = 0;
    while (d <= maxAhead && dayReady(x - hod + 24 * d, d === 0 && g === 0)) d++;
    if (d <= maxAhead) { full = false; ahead = Math.min(ahead, Math.max(0, 24 * d - hod - part)); }
  }
  if (full) ahead = 24 * maxAhead;
  return { ahead, full, maxAhead };
}
/** Share of the set speed playback is running at (below 1 while data is still loading). */
let playRate = 1, buffer = null;
/** Move the replay time on. Playback never runs past the data in memory: as the buffer
 *  ahead shrinks below LOW_S seconds it eases the speed down to the rate the data
 *  arrives at, and it waits just before a day that is not there yet. */
function advance(dt) {
  const H = Math.floor(state.t / HOUR), b = buffer = bufferState();
  if (b.ahead <= 0) { playRate = 0; return; }
  const need = Math.min(LOW_S * state.speed, 24 * b.maxAhead);
  const target = b.full ? 1 : Math.min(1, b.ahead / need);
  playRate += (target - playRate) * Math.min(1, dt * 4);
  let t = state.t + dt * state.speed * Math.max(playRate, 0.02) * HOUR;
  if (!b.full) t = Math.min(t, Math.max(state.t, state.t + b.ahead * HOUR - 1000));
  if (state.stopAt != null && state.t < state.stopAt && t >= state.stopAt) { t = state.stopAt; state.stopAt = null; setPlaying(false); }
  const m = monthOf(t);
  if (!monthsMap.has(m)) {
    const next = [...monthsMap.keys()].find((x) => x > monthOf(state.t));
    if (!next) { setPlaying(false); notice = `End of the published data for ${state.v} (${monthOf(state.t)}).`; showError(); return; }
    notice = `${m} is not published for ${state.v}; continuing with ${next}.`; showError();
    t = Date.parse(`${next}-01T00:00:00Z`);
  }
  const hourChanged = Math.floor(t / HOUR) !== H;
  state.t = t;
  if (hourChanged) { planDirty = texDirty = true; soil?.setTime(state.t); }
}

// --- start --------------------------------------------------------------------------

async function start() {
  const canvas = $("globe");
  try {
    renderer = await GlobeRenderer.create(canvas);
  } catch (e) {
    $("fatal").hidden = false;
    $("fatal").textContent = `The globe needs WebGPU. ${e.message}`;
    $("panel").hidden = true;
    console.error(e);
    return;
  }
  renderer.onlost = (m) => { $("fatal").hidden = false; $("fatal").textContent = `The GPU device was lost (${m}). Reload the page.`; };
  pool = new DecoderPool();
  camera = new Camera(canvas, invalidate);
  camera.onClick = onClick;
  const fromHash = (jump) => {
    const m = /^#(-?[\d.]+)\/(-?[\d.]+)\/([\d.eE+-]+)/.exec(location.hash);
    if (!m) return;
    camera.goal = { lat: Math.max(-89.5, Math.min(89.5, +m[1])), lon: +m[2], alt: Math.max(0.008, Math.min(500, +m[3])) };
    if (jump) camera.cur = { ...camera.goal };
    invalidate();
  };
  fromHash(true);
  window.addEventListener("hashchange", () => fromHash(false));
  if (params.get("focus") === "moon") camera.focus = "moon";
  $("focus").value = camera.focus;
  soil = new SoilPanel({
    getSource: () => (source?.id === "era5-land" ? source : null), getProfile: () => state.profile,
    cached: (h, day, u) => cache.get(unitKey(h, day, u))?.values, onChange: invalidate,
  });
  const date = params.get("date");
  if (date && !isNaN(Date.parse(`${date}T00:00:00Z`))) state.t = Date.parse(`${date}T00:00:00Z`) + Math.round(num("hour", 12) * 60) * 60000;
  // cmp=YYYY-MM-DDTHH: the other time of diff=date (needs date= as well)
  const cmp = Date.parse(`${params.get("cmp")}:00:00Z`);
  if (state.t != null && !isNaN(cmp) && Math.round((Math.floor(state.t / HOUR) * HOUR - cmp) / HOUR)) {
    state.diffLag = Math.round((Math.floor(state.t / HOUR) * HOUR - cmp) / HOUR);
    if (state.diffLag % 24) state.diffSnap = false;
  }
  wire();
  window.neveGlobe = { state, camera, valueAt, applyPreset, PRESETS, telemetry, invalidate, frame, net, get source() { return source; }, get view() { return view; }, get playRate() { return playRate; }, get buffer() { return buffer; }, bufferState, get renderer() { return renderer; }, cache, handles, A, setTime, valueAt, get soil() { return soil; } };
  requestAnimationFrame(loop);
  // a page that is not on screen gets few animation frames or none: keep loading and
  // the clock going at a low rate
  setInterval(() => { if (performance.now() - lastFrame > 400) frame(performance.now()); }, 250);
  if (params.get("demo") in DEMOS) await runDemo(params.get("demo"));
  else {
    await setSource(state.source);
    if (state.playing) setPlaying(true);
  }
}
start();
