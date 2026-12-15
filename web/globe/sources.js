// Data sources for the globe. A source knows its grid, what is published, how to open
// one variable-month and how to load pieces of a day:
//
//   grid              {nx, ny, d}: rows from 90°N down, columns from 0°E, spacing d degrees
//   coarse            null, or {nx, ny, stride, stepHours}: a whole-globe preview lattice
//   units             the spatial pieces a day is stored in: [{id, y0, y1, x0, x1}]
//   catalog()         -> {profiles: {name: Set(variables)}}
//   months(v, p)      -> published months "YYYY-MM" (requested profile or a finer one)
//   open(v, p, month) -> handle {key, pack, v, profile, requested, month, nDays, eb}
//   loadCoarse(h, d)  -> {values, steps, ny, nx, stepHours}      (sources with `coarse`)
//   loadUnit(h, d, u) -> Float32Array (24 x rows x cols of unit u), or null when the
//                        unit holds no data (all NaN)
//
// `decode(job, transfer)` runs a decode-ops.js job and resolves to {values, ms}: the
// worker pool in the page, the WebAssembly module directly in the Node checks.
// Plain ES module, no DOM.
import * as E5 from "../map/neve.js";
import { Endpoint, HttpError } from "./net.js";
import { openPack, openPackLazy, fetchBlobs, slabCoords } from "./nvpk.js";

export class NotPublished extends Error {}

const C = { unit: "°C", scale: 1, offset: -273.15 };
const MM = { unit: "mm", scale: 1000, fadeLow: true };
const WM2 = { unit: "W/m²" };

class Source {
  constructor({ net, decode, route = "hub" }) {
    this.net = net; this.decode = decode; this.route = route;
    this.listings = new Map();
    this.handles = new Map();
  }
  // made on first use: `repo` is a field of the subclass, set after this constructor
  get endpoint() { return (this._ep ??= new Endpoint(this.repo, this.route)); }
  /** "hub" (straight to huggingface.co) or "proxy" (through serve.py). */
  setRoute(route) { this.route = route; this._ep = null; this.listings.clear(); this.handles.clear(); }
  io(kind) {
    return { range: (path, a, b, opts = {}) => this.net.range(this.endpoint, path, a, b, { kind, ...opts }) };
  }
  ls(dir, recursive = false) {
    const key = recursive ? `${dir}/**` : dir;
    if (!this.listings.has(key)) {
      const p = this.net.list(this.endpoint, dir, { recursive }).catch((e) => {
        if (e.status === 404) return []; // no such folder: remembered, not asked again
        this.listings.delete(key);
        throw e;
      });
      this.listings.set(key, p);
    }
    return this.listings.get(key);
  }
  /** The profiles to try for a request, the requested one first, then finer ones. */
  chain(profile) {
    const i = this.profileNames.indexOf(profile);
    return this.profileNames.slice(Math.max(0, i));
  }
  varInfo(v) { return this.vars[v]; }
  /** The unit the values are stored in (what a decoded number means). */
  nativeUnit(v, h) { return h?.pack.attrs?.units ?? this.native?.[v] ?? ""; }
  toDisplay(v, x) { return x * (this.vars[v].scale ?? 1) + (this.vars[v].offset ?? 0); }
  fromDisplay(v, x) { return (x - (this.vars[v].offset ?? 0)) / (this.vars[v].scale ?? 1); }
  /** Published months of a variable for the requested profile or, where that one has
   *  none, a finer one: Map("YYYY-MM" -> profile that will be read). */
  async months(v, profile) {
    const out = new Map();
    const lists = await Promise.all(this.chain(profile).map(async (p) => [p, await this.monthsOf(v, p)]));
    for (const [p, ms] of lists) for (const m of ms) if (!out.has(m)) out.set(m, p);
    return new Map([...out].sort((a, b) => (a[0] < b[0] ? -1 : 1)));
  }
  /** Open one variable-month (cached). Falls back to a finer profile when the
   *  requested one is not published for that month. */
  open(v, profile, month, { lazy = false } = {}) {
    const key = `${this.id}|${profile}|${v}|${month}`;
    // lazy: without the pack's index when the source can do that (for a few chunks
    // only); an already opened pack is used as it is
    const at = lazy && this.canOpenLazy && !this.handles.has(key) ? `${key}|lazy` : key;
    if (!this.handles.has(at)) {
      const p = this.#open(v, profile, month, key, at !== key);
      this.handles.set(at, p);
      p.catch(() => this.handles.delete(at));
    }
    return this.handles.get(at);
  }
  /** Make sure the index records for these days of a unit are in memory (needed only
   *  for a handle opened lazily). */
  async prepare() {}
  async #open(v, profile, month, key, lazy = false) {
    const have = await this.months(v, profile);
    const used = have.get(month);
    if (!used) {
      throw new NotPublished(`${this.vars[v]?.name ?? v} (${v}), ${profile} profile, ${month}: not published in ${this.repo}` +
        (have.size ? ` (published: ${[...have.keys()][0]} to ${[...have.keys()].at(-1)}, ${have.size} months).` : " (no months at all)."));
    }
    const t0 = performance.now();
    const h = await this.openMonth(v, used, month, lazy);
    return { ...h, key, source: this, v, profile: used, requested: profile, month, openMs: performance.now() - t0 };
  }
}

// --- ERA5-Land, NVPK progressive packs ------------------------------------------------

export class Era5LandSource extends Source {
  id = "era5-land";
  title = "ERA5-Land, 0.1° (NVPK progressive)";
  repo = "pgodlews/neve-era5-land";
  grid = { nx: 3600, ny: 1801, d: 0.1 };
  coarse = { nx: 900, ny: 451, stride: 4, stepHours: 4 };
  profileNames = ["compact", "standard", "fine"];
  unitName = "chunk";
  credit = 'ERA5-Land via <a href="https://huggingface.co/datasets/pgodlews/neve-era5-land" target="_blank">Névé ERA5-Land</a> ' +
    "(error-bounded compression of ERA5-Land, Muñoz Sabater 2019). Contains modified Copernicus Climate Change Service information.";
  vars = {
    t2m: { name: "2 m temperature", ...C, range: [-40, 40], cmap: "turbo" },
    d2m: { name: "2 m dewpoint", ...C, range: [-40, 30], cmap: "turbo" },
    skt: { name: "Skin temperature", ...C, range: [-45, 55], cmap: "turbo" },
    stl1: { name: "Soil temperature, 0-7 cm", ...C, range: [-30, 45], cmap: "turbo" },
    stl2: { name: "Soil temperature, 7-28 cm", ...C, range: [-30, 40], cmap: "turbo" },
    stl3: { name: "Soil temperature, 28-100 cm", ...C, range: [-30, 40], cmap: "turbo" },
    stl4: { name: "Soil temperature, 100-289 cm", ...C, range: [-30, 40], cmap: "turbo" },
    u10: { name: "10 m wind, eastward", unit: "m/s", range: [-12, 12], cmap: "rdbu" },
    v10: { name: "10 m wind, northward", unit: "m/s", range: [-12, 12], cmap: "rdbu" },
    sp: { name: "Surface pressure", unit: "hPa", scale: 0.01, range: [500, 1050], cmap: "viridis" },
    tp: { name: "Precipitation (hourly)", ...MM, range: [0, 4], cmap: "blues" },
    sf: { name: "Snowfall (hourly, water equivalent)", ...MM, range: [0, 2], cmap: "blues" },
    ro: { name: "Runoff (hourly)", ...MM, range: [0, 1], cmap: "blues" },
    sro: { name: "Surface runoff (hourly)", ...MM, range: [0, 1], cmap: "blues" },
    smlt: { name: "Snowmelt (hourly, water equivalent)", ...MM, range: [0, 1], cmap: "blues" },
    e: { name: "Evaporation (hourly; negative = evaporating)", unit: "mm", scale: 1000, range: [-0.6, 0.6], cmap: "rdbu" },
    ssrd: { name: "Solar radiation downwards (hourly mean)", ...WM2, range: [0, 1000], cmap: "magma", fadeLow: true },
    ssr: { name: "Net solar radiation (hourly mean)", ...WM2, range: [0, 900], cmap: "magma", fadeLow: true },
    strd: { name: "Thermal radiation downwards (hourly mean)", ...WM2, range: [100, 480], cmap: "magma" },
    str: { name: "Net thermal radiation (hourly mean)", ...WM2, range: [-220, 0], cmap: "viridis" },
    slhf: { name: "Latent heat flux (hourly mean)", ...WM2, range: [-400, 400], cmap: "rdbu" },
    sshf: { name: "Sensible heat flux (hourly mean)", ...WM2, range: [-400, 400], cmap: "rdbu" },
    swvl1: { name: "Soil water, 0-7 cm", unit: "m³/m³", range: [0, 0.6], cmap: "viridis" },
    swvl2: { name: "Soil water, 7-28 cm", unit: "m³/m³", range: [0, 0.6], cmap: "viridis" },
    swvl3: { name: "Soil water, 28-100 cm", unit: "m³/m³", range: [0, 0.6], cmap: "viridis" },
    swvl4: { name: "Soil water, 100-289 cm", unit: "m³/m³", range: [0, 0.6], cmap: "viridis" },
    sd: { name: "Snow water equivalent", unit: "mm w.e.", scale: 1000, fadeLow: true, range: [0, 400], cmap: "blues" },
    sde: { name: "Snow depth", unit: "m", fadeLow: true, range: [0, 2], cmap: "blues" },
    snowc: { name: "Snow cover", unit: "%", fadeLow: true, range: [0, 100], cmap: "blues" },
    fal: { name: "Albedo", unit: "", range: [0, 0.9], cmap: "greys" },
  };
  units = (() => {
    const out = [];
    for (let iy = 0; iy < 19; iy++) for (let ix = 0; ix < 38; ix++) {
      out.push({ id: iy * 38 + ix, iy, ix, y0: iy * 96, y1: Math.min(1801, iy * 96 + 96), x0: ix * 96, x1: Math.min(3600, ix * 96 + 96) });
    }
    return out;
  })();
  baseBlobs = new Map(); // `${handle key}|${day}` -> Map(slot -> Uint8Array), a few days

  async catalog() {
    const profiles = {};
    await Promise.all(this.profileNames.map(async (p) => {
      profiles[p] = new Set((await this.ls(p)).filter((e) => e.type === "directory").map((e) => e.path.split("/").pop()));
    }));
    return { profiles };
  }
  async monthsOf(v, profile) {
    const re = new RegExp(`^${v}_(\\d{4}-\\d{2})\\.nvpk$`);
    return (await this.ls(`${profile}/${v}`)).map((e) => re.exec(e.path.split("/").pop())?.[1]).filter(Boolean).sort();
  }
  canOpenLazy = true;
  async prepare(h, days, u) { await h.pack.ensure(this.io("index"), days.map((d) => ({ it: d, iy: u.iy, ix: u.ix }))); }
  async openMonth(v, profile, month, lazy = false) {
    const path = `${profile}/${v}/${v}_${month}.nvpk`;
    const [y, m] = month.split("-").map(Number), days = new Date(Date.UTC(y, m, 0)).getUTCDate();
    // header + index of a month is known in advance (48 bytes x 19 x 38 chunks x days):
    // ask for it in one request instead of the generic 192 KiB + remainder
    const pack = lazy ? await openPackLazy(this.io("index"), path)
      : await openPack(this.io("index"), path, { headGuess: 46 + 48 * 722 * days + 12 * 1024 });
    const [T, Y, X] = pack.shape3;
    if (pack.rank !== 3 || Y !== 1801 || X !== 3600 || pack.chunks3[0] !== 24 || T % 24 || !pack.stride) {
      throw new Error(`${path}: not an ERA5-Land month pack as this page expects (shape ${pack.shape3}, chunks ${pack.chunks3})`);
    }
    if (pack.chunks3[1] !== 96 || pack.chunks3[2] !== 96 || pack.stride !== 4) {
      throw new Error(`${path}: chunking ${pack.chunks3} / stride ${pack.stride} differs from the 24 x 96 x 96 / 4 this page is built for`);
    }
    return { pack, path, nDays: T / 24, eb: pack.bound.eb, headBytes: pack.headBytes, exactZero: !!pack.bound.exact_zero };
  }
  unitEmpty(h, day, u) { return h.pack.sparse(day, u.iy, u.ix); }

  /** The 0.4° lattice of one day, every 4 hours: one range request (the base band is
   *  stored time-major). Keeps the base blobs for later full-resolution decodes. */
  async loadCoarse(h, day) {
    const { pack } = h, s = pack.stride;
    const blobs = await fetchBlobs(this.io("base"), pack, slabCoords(pack, day).map((c) => ({ band: "base", ...c })), { kind: "base" });
    const [, pny, pnx] = pack.previewShape;
    const steps = Math.ceil(pack.bounds(day, 0, 0).shape[0] / s);
    const values = new Float32Array(steps * pny * pnx).fill(NaN);
    const keep = new Map();
    // spread the chunks over a few jobs; each job gets its own copy of its bytes
    const nJobs = Math.min(8, Math.max(1, Math.ceil(blobs.length / 16)));
    const per = Math.ceil(blobs.length / nJobs);
    let decodeMs = 0;
    await Promise.all(Array.from({ length: nJobs }, async (_, j) => {
      const part = blobs.slice(j * per, (j + 1) * per);
      if (!part.length) return;
      const buf = new Uint8Array(part.reduce((n, b) => n + b.bytes.length, 0));
      let o = 0;
      const items = part.map((b) => {
        const lat = pack.lattice(b.it, b.iy, b.ix);
        buf.set(b.bytes, o);
        const it = { it: b.it, iy: b.iy, ix: b.ix, shape: pack.bounds(b.it, b.iy, b.ix).shape, off: o, len: b.bytes.length, digest: b.digest, n: lat.shape[0] * lat.shape[1] * lat.shape[2], lat };
        o += b.bytes.length;
        return it;
      });
      const res = await this.decode({ op: "base", shape3: pack.shape3, stride: s, bytes: buf.buffer, items: items.map(({ lat, ...i }) => i) }, [buf.buffer]);
      decodeMs += res.ms;
      this.net.telemetry.decoded(part[0].entry, res.ms, "base");
      let src = 0;
      for (const i of items) {
        const [lt, ly, lx] = i.lat.shape;
        for (let t = 0; t < lt; t++) for (let y = 0; y < ly; y++) {
          values.set(res.values.subarray(src, src + lx), (t * pny + i.lat.y0 + y) * pnx + i.lat.x0);
          src += lx;
        }
      }
    }));
    for (const b of blobs) keep.set(pack.slot(b.it, b.iy, b.ix), b.bytes);
    const bk = `${h.key}|${day}`;
    this.baseBlobs.delete(bk); this.baseBlobs.set(bk, keep);
    while (this.baseBlobs.size > 12) this.baseBlobs.delete(this.baseBlobs.keys().next().value);
    const bytes = blobs.reduce((n, b) => n + b.bytes.length, 0);
    return { values, steps, ny: pny, nx: pnx, stepHours: s, bytes, requests: blobs[0]?.requests ?? 0, chunks: blobs.length, decodeMs };
  }

  unitAt(row, col) { return this.units[Math.floor(row / 96) * 38 + Math.floor(col / 96)]; }

  /** One chunk-day at 0.1°, every hour: the detail blob (one range request), decoded on
   *  top of the base blob already fetched with the preview (fetched too if it is not
   *  in memory any more). */
  async loadUnit(h, day, u) { return (await this.loadUnitDays(h, [day], u, "detail"))[0]; }

  /** Several days of one chunk (for a time series at a point): the detail blobs of
   *  consecutive days are next to each other in the file, so they come in one request;
   *  each day's base blob is fetched unless the preview of that day is in memory.
   *  Returns one entry per day, null where the chunk has no data. */
  async loadUnitDays(h, days, u, kind = "point") {
    const { pack } = h;
    await this.prepare(h, days, u);
    const live = days.filter((d) => !pack.sparse(d, u.iy, u.ix));
    const baseOf = (d) => this.baseBlobs.get(`${h.key}|${d}`)?.get(pack.slot(d, u.iy, u.ix));
    const wants = [];
    for (const d of live) {
      if (!baseOf(d)) wants.push({ band: "base", it: d, iy: u.iy, ix: u.ix });
      wants.push({ band: "detail", it: d, iy: u.iy, ix: u.ix });
    }
    const blobs = live.length ? await fetchBlobs(this.io(kind), pack, wants, { kind }) : [];
    const find = (band, d) => blobs.find((b) => b.band === band && b.it === d);
    const out = new Map();
    const entries = new Set(blobs.map((b) => b.entry));
    const bytes = [...entries].reduce((n, e) => n + e.bytes, 0);
    await Promise.all(live.map(async (d) => {
      const detail = find("detail", d), fetchedBase = find("base", d);
      const bb = (fetchedBase?.bytes ?? baseOf(d)).slice().buffer, db = detail.bytes.slice().buffer;
      const res = await this.decode({
        op: "full", shape3: pack.shape3, it: d, iy: u.iy, ix: u.ix, shape: pack.bounds(d, u.iy, u.ix).shape, base: bb, detail: db,
        baseDigest: pack.digest("base", d, u.iy, u.ix), detailDigest: detail.digest,
      }, [bb, db]);
      this.net.telemetry.decoded(detail.entry, res.ms, kind);
      out.set(d, { values: res.values, decodeMs: res.ms, reusedBase: !fetchedBase });
    }));
    return days.map((d, i) => (out.has(d)
      ? { ...out.get(d), bytes: i === days.indexOf(live[0]) ? bytes : 0, requests: i === days.indexOf(live[0]) ? entries.size : 0 }
      : null));
  }
}

// --- ERA5, 0.25°, E5CM month packs (the dataset web/map reads) -------------------------

// src/neve/tiers.py: the tier each profile uses per variable.
const E5_PROFILES = {
  compact: { ...Object.fromEntries(Object.keys(E5.TIERS).map((v) => [v, 0])), tp: 2, sst: 2, sd: 2, swh: 2 },
  ...E5.PROFILES,
};

export class Era5Source extends Source {
  id = "era5";
  title = "ERA5, 0.25° (month packs, 16 x 16 tiles)";
  repo = E5.HF_REPO;
  grid = { nx: E5.NX, ny: E5.NY, d: 0.25 };
  coarse = null;
  native = E5.UNITS;
  profileNames = ["compact", "standard", "fine"];
  unitName = "tile";
  credit = 'ERA5 via <a href="https://huggingface.co/datasets/pgodlews/neve-era5" target="_blank">Névé</a> ' +
    "(error-bounded compression of ERA5, Hersbach et al. 2020). Contains modified Copernicus Climate Change Service information.";
  vars = Object.fromEntries(Object.entries(E5.VARS).map(([v, o]) => [v, { ...o, fadeLow: ["tp", "sd", "cape", "ssrd"].includes(v) }]));
  units = Array.from({ length: E5.NTILES }, (_, t) => ({ id: t, ...E5.tileBounds(t) }));
  tier(v, profile) { return E5_PROFILES[profile][v]; }

  async catalog() {
    const tiers = (await this.ls("")).filter((e) => e.type === "directory" && /^tier\d$/.test(e.path)).map((e) => +e.path.slice(4));
    const have = {};
    await Promise.all(tiers.map(async (t) => {
      have[t] = new Set((await this.ls(`tier${t}`)).filter((e) => e.type === "directory").map((e) => e.path.split("/").pop()));
    }));
    // a variable is offered under a profile when that profile's tier, or a finer
    // profile's, is published for it (open() then says which one is read)
    const profiles = {};
    for (const p of this.profileNames) {
      profiles[p] = new Set(Object.keys(this.vars).filter((v) => this.chain(p).some((q) => have[this.tier(v, q)]?.has(v))));
    }
    return { profiles };
  }
  async monthsOf(v, profile) {
    const dir = `tier${this.tier(v, profile)}/${v}`;
    // one listing of everything below the variable (a folder per year, a file per month)
    return (await this.ls(dir, true)).map((e) => /^(\d{4}-\d{2})\.e5c$/.exec(e.path.split("/").pop())?.[1]).filter(Boolean).sort();
  }
  #fetcher(kind) {
    const f = { entry: null, range: async (path, a, b, signal) => {
      const r = await this.net.range(this.endpoint, path, a, b, { signal, kind });
      f.entry = r.entry;
      return r.bytes;
    } };
    return f;
  }
  async openMonth(v, profile, month) {
    const tier = this.tier(v, profile), path = E5.packPath(v, tier, month);
    const pack = await E5.openPack(this.#fetcher("index"), path);
    if (pack.hours !== 24) throw new Error(`${path}: ${pack.hours} hours per day`);
    return { pack, path, nDays: pack.nDays, eb: E5.TIERS[v][tier], tier, headBytes: pack.headBytes };
  }
  unitEmpty() { return false; }
  unitAt(row, col) { return this.units[E5.tileOf(row, col)]; }
  /** One tile-day (24 hours of one of the 256 tiles): one range request. */
  async loadUnit(h, day, u) {
    const f = this.#fetcher("tile");
    const job = await E5.fetchTileDays(f, h.pack, u.id, day, day);
    const buf = job.bytes.slice().buffer;
    const res = await this.decode({ op: "tiles", bytes: buf, lengths: job.lengths, keys: job.keys, digests: job.digests }, [buf]);
    this.net.telemetry.decoded(f.entry, res.ms, "tile");
    return { values: res.values, bytes: job.bytes.length, requests: 1, decodeMs: res.ms };
  }
}

export const SOURCES = { "era5-land": Era5LandSource, era5: Era5Source };
export { HttpError };
