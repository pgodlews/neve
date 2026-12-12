// Névé month packs over HTTP range requests: dataset layout, profiles, tile geometry,
// pack header + index parsing. Plain ES module, no DOM: used by the page and by the
// Node checks in test/ (Node 18+ has fetch and crypto.subtle).

export const HF_REPO = "pgodlews/neve-era5";
export const HF_FILES = `https://huggingface.co/datasets/${HF_REPO}/resolve/main/`;
export const HF_TREE = `https://huggingface.co/api/datasets/${HF_REPO}/tree/main`;

export const NY = 721, NX = 1440, TY = 16, TX = 16, NTILES = TY * TX;
export const HEAD_FETCH = 256 * 1024; // one request covers preamble + header + index
const PREAMBLE = 42;

// From src/neve/tiers.py: error bound per tier, tier per profile, units.
const T = [1.0, 0.5, 0.1, 0.05, 0.01];
export const TIERS = {
  t2m: T, d2m: T, skt: T, sst: T,
  u10: T, v10: T, u100: T, v100: T, i10fg: T,
  msl: [100, 50, 10, 5, 1], sp: [100, 50, 10, 5, 1],
  tcc: [0.1, 0.05, 0.01, 0.005, 0.001],
  tp: [1e-3, 5e-4, 1e-4, 5e-5, 1e-5],
  sd: [1e-2, 5e-3, 1e-3, 1e-4, 1e-5],
  tcwv: T,
  ssrd: [36000, 18000, 3600, 1800, 360],
  cape: [50, 20, 10, 5, 1],
  swh: [0.5, 0.2, 0.1, 0.05, 0.01],
};
const allTier = (t) => Object.fromEntries(Object.keys(TIERS).map((v) => [v, t]));
export const PROFILES = {
  standard: { ...allTier(2), msl: 3, sp: 3, sst: 4, swh: 3, sd: 3, tp: 2 },
  fine: allTier(4),
};
export const UNITS = {
  t2m: "K", d2m: "K", skt: "K", sst: "K",
  u10: "m/s", v10: "m/s", u100: "m/s", v100: "m/s", i10fg: "m/s",
  msl: "Pa", sp: "Pa", tcc: "0-1", tp: "m", sd: "m w.e.",
  tcwv: "kg/m²", ssrd: "J/m² per hour", cape: "J/kg", swh: "m",
};

// Display: name, unit shown = native * scale + offset, default colour range, colour map.
const C = { unit: "°C", scale: 1, offset: -273.15 };
export const VARS = {
  t2m: { name: "2 m temperature", ...C, range: [-40, 40], cmap: "turbo" },
  d2m: { name: "2 m dewpoint", ...C, range: [-40, 30], cmap: "turbo" },
  skt: { name: "Skin temperature", ...C, range: [-45, 45], cmap: "turbo" },
  sst: { name: "Sea surface temperature", ...C, range: [-2, 32], cmap: "turbo" },
  u10: { name: "10 m wind, eastward", unit: "m/s", range: [-20, 20], cmap: "rdbu" },
  v10: { name: "10 m wind, northward", unit: "m/s", range: [-20, 20], cmap: "rdbu" },
  u100: { name: "100 m wind, eastward", unit: "m/s", range: [-25, 25], cmap: "rdbu" },
  v100: { name: "100 m wind, northward", unit: "m/s", range: [-25, 25], cmap: "rdbu" },
  i10fg: { name: "10 m wind gust", unit: "m/s", range: [0, 35], cmap: "viridis" },
  msl: { name: "Mean sea-level pressure", unit: "hPa", scale: 0.01, range: [960, 1050], cmap: "viridis" },
  sp: { name: "Surface pressure", unit: "hPa", scale: 0.01, range: [500, 1050], cmap: "viridis" },
  tcc: { name: "Total cloud cover", unit: "%", scale: 100, range: [0, 100], cmap: "greys" },
  tp: { name: "Precipitation (hourly)", unit: "mm", scale: 1000, range: [0, 5], cmap: "blues" },
  sd: { name: "Snow depth", unit: "mm w.e.", scale: 1000, range: [0, 300], cmap: "blues" },
  tcwv: { name: "Total column water vapour", unit: "kg/m²", range: [0, 60], cmap: "viridis" },
  ssrd: { name: "Surface solar radiation (hourly mean)", unit: "W/m²", scale: 1 / 3600, range: [0, 1000], cmap: "magma" },
  cape: { name: "CAPE", unit: "J/kg", range: [0, 2500], cmap: "magma" },
  swh: { name: "Significant wave height", unit: "m", range: [0, 8], cmap: "viridis" },
};
export const toDisplay = (v, x) => x * (VARS[v].scale ?? 1) + (VARS[v].offset ?? 0);
export const fromDisplay = (v, x) => (x - (VARS[v].offset ?? 0)) / (VARS[v].scale ?? 1);

export const packPath = (v, tier, month) =>
  `tier${tier}/${v}/${month.slice(0, 4)}/${month}.e5c`;

// --- tile geometry (neve/pack.py TILES: np.linspace(0, n, k + 1).round()) ---------

function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}
export function split(n, k) {
  const e = [];
  for (let i = 0; i <= k; i++) e.push(roundHalfEven(i * (n / k)));
  e[k] = n;
  return e.slice(0, k).map((a, i) => [a, e[i + 1]]);
}
const YS = split(NY, TY), XS = split(NX, TX);
/** Tile t: rows y0..y1, columns x0..x1 (end exclusive). */
export function tileBounds(t) {
  const [y0, y1] = YS[Math.floor(t / TX)], [x0, x1] = XS[t % TX];
  return { y0, y1, x0, x1, ny: y1 - y0, nx: x1 - x0 };
}

/** Grid row / column of the ERA5 point nearest to (lat, lon); lon in any range. */
export function gridIndex(lat, lon) {
  const row = Math.min(NY - 1, Math.max(0, Math.round((90 - lat) / 0.25)));
  const col = ((Math.round(lon / 0.25) % NX) + NX) % NX;
  return { row, col, lat: 90 - row * 0.25, lon: col * 0.25 };
}
export const tileOf = (row, col) => {
  const ty = YS.findIndex(([a, b]) => row >= a && row < b);
  const tx = XS.findIndex(([a, b]) => col >= a && col < b);
  return ty * TX + tx;
};

/** Tiles whose cells intersect a lon/lat box. west/east may be unwrapped (MapLibre
 *  bounds with world copies) and cross the dateline. */
export function tilesForBox(west, south, east, north) {
  const out = [];
  const all = east - west >= 360;
  for (let t = 0; t < NTILES; t++) {
    const b = tileBounds(t);
    const n = 90 - b.y0 * 0.25 + 0.125, s = 90 - (b.y1 - 1) * 0.25 - 0.125;
    if (s > north || n < south) continue;
    if (!all) {
      const w = b.x0 * 0.25 - 0.125, e = (b.x1 - 1) * 0.25 + 0.125;
      let hit = false;
      for (let k = -2; k <= 2 && !hit; k++) hit = w + 360 * k < east && e + 360 * k > west;
      if (!hit) continue;
    }
    out.push(t);
  }
  return out;
}

// --- HTTP ---------------------------------------------------------------------------

export class HttpError extends Error {
  constructor(msg, status) { super(msg); this.status = status; }
}

/** Range fetcher with byte/request counters. Remembers the CDN URL each file redirects
 *  to, so later ranges of that file skip the redirect hop (falls back on failure). */
export class Fetcher {
  constructor({ base = HF_FILES, fetchImpl = globalThis.fetch.bind(globalThis), followCdn = true } = {}) {
    this.base = base; this.fetch = fetchImpl; this.followCdn = followCdn;
    this.cdn = new Map();
    this.bytes = 0; this.requests = 0;
  }
  async range(path, start, end, signal) {   // end exclusive
    const cdn = this.followCdn && this.cdn.get(path);
    try {
      return await this.#get(cdn || this.base + path, path, start, end, signal);
    } catch (e) {
      if (!cdn || e.name === "AbortError" || e.status === 404) throw e;
      this.cdn.delete(path); // expired signed URL or CDN hiccup: go through the hub again
      return await this.#get(this.base + path, path, start, end, signal);
    }
  }
  async #get(url, path, start, end, signal) {
    this.requests++;
    // cache: "no-store": browsers hold an HTTP-cache lock per URL, which would run
    // concurrent ranges of one file one after another (decoded tiles are cached in memory)
    const r = await this.fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` }, cache: "no-store", signal });
    if (r.status === 404) {
      throw new HttpError(`${path}: not on the server (not published yet?)`, 404);
    }
    if (r.status !== 206) {
      r.body?.cancel?.();
      throw new HttpError(`${path}: HTTP ${r.status} for a range request`, r.status);
    }
    const b = new Uint8Array(await r.arrayBuffer());
    this.bytes += b.length;
    if (this.followCdn && r.redirected && r.url) this.cdn.set(path, r.url);
    return b;
  }
  async json(url, signal) {
    this.requests++;
    const r = await this.fetch(url, { signal });
    if (!r.ok) throw new HttpError(`${url}: HTTP ${r.status}`, r.status);
    const t = await r.text();
    this.bytes += t.length;
    return JSON.parse(t);
  }
}

async function sha256(bytes) {
  return new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes));
}

/** The optional header key `products`: per day "era5" (final) or "era5t" (provisional
 *  ERA5T). Absent (or null, as the Python reader treats it) means all "era5"; anything
 *  but a list of D such strings is refused. */
export function checkProducts(products, D, path = "pack") {
  const p = products ?? Array(D).fill("era5");
  if (!Array.isArray(p) || p.length !== D || !p.every((x) => x === "era5" || x === "era5t")) {
    throw new Error(`${path}: header products must list "era5" or "era5t" per day (${D} days)`);
  }
  return p;
}

/** Open a month pack: one ranged read of the first 256 KiB (more only if the header +
 *  index are longer), SHA-256 of header + index checked. */
export async function openPack(fetcher, path, signal) {
  let b = await fetcher.range(path, 0, HEAD_FETCH, signal);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (b.length < PREAMBLE || String.fromCharCode(...b.subarray(0, 4)) !== "E5CM") {
    throw new Error(`${path}: not a month pack`);
  }
  const ver = dv.getUint16(4, true);
  if (ver !== 2) throw new Error(`${path}: unsupported pack version ${ver}`);
  const hl = dv.getUint32(6, true);
  const header = JSON.parse(new TextDecoder().decode(b.subarray(PREAMBLE, PREAMBLE + hl)));
  const nib = header.index_bytes, D = header.n_days;
  const need = PREAMBLE + hl + nib;
  if (b.length < need) {
    const rest = await fetcher.range(path, b.length, need, signal);
    const all = new Uint8Array(need);
    all.set(b.subarray(0, Math.min(b.length, need)));
    all.set(rest, b.length);
    b = all;
  }
  const hi = b.subarray(PREAMBLE, need);
  const want = b.subarray(10, 42), got = await sha256(hi);
  if (!got.every((x, i) => x === want[i])) throw new Error(`${path}: header/index checksum mismatch`);
  if (nib !== NTILES * D * 24) throw new Error(`${path}: index is ${nib} bytes`);
  if (header.tiles && (header.tiles[0] !== TY || header.tiles[1] !== TX)) throw new Error(`${path}: tiling ${header.tiles}`);
  const products = checkProducts(header.products, D, path);
  const iv = new DataView(b.buffer, b.byteOffset + PREAMBLE + hl, nib);
  const off = new Float64Array(NTILES * D), len = new Float64Array(NTILES * D);
  const dig = new BigInt64Array(NTILES * D);
  for (let k = 0; k < NTILES * D; k++) {
    off[k] = Number(iv.getBigInt64(24 * k, true));
    len[k] = Number(iv.getBigInt64(24 * k + 8, true));
    dig[k] = iv.getBigInt64(24 * k + 16, true);
  }
  return {
    path, header, dates: header.dates, products, nDays: D, hours: header.hours_per_day,
    data0: need, off, len, dig, headBytes: b.length,
  };
}

/** Python json.dumps([var, tier, date, t]): the key of a blob's index digest. */
export const digestKey = (pack, d, t) =>
  `[${JSON.stringify(pack.header.var)}, ${JSON.stringify(pack.header.tier)}, ${JSON.stringify(pack.dates[d])}, ${t}]`;

/** Fetch the blobs of tile t, days d0..d1 (inclusive; contiguous in the file). */
export async function fetchTileDays(fetcher, pack, t, d0, d1 = d0, signal) {
  const k0 = t * pack.nDays + d0, k1 = t * pack.nDays + d1;
  const start = pack.data0 + pack.off[k0], end = pack.data0 + pack.off[k1] + pack.len[k1];
  const bytes = await fetcher.range(pack.path, start, end, signal);
  if (bytes.length !== end - start) throw new Error(`${pack.path}: short read`);
  const lengths = [], keys = [], digests = [];
  for (let d = d0; d <= d1; d++) {
    const k = t * pack.nDays + d;
    lengths.push(pack.len[k]); keys.push(digestKey(pack, d, t)); digests.push(pack.dig[k]);
  }
  return { bytes, lengths, keys, digests };
}

// --- discovery (Hugging Face tree API) ----------------------------------------------
// (no trailing slash: ".../tree/main/" redirects without CORS headers)

/** {years: [...], vars: {tier: Set(var)}}. */
export async function discover(fetcher, signal) {
  const ls = async (p) => (await fetcher.json(p ? `${HF_TREE}/${p}` : HF_TREE, signal)).filter((e) => e.type === "directory").map((e) => e.path.split("/").pop());
  const yearsP = ls("manifests");
  const tiers = (await ls("")).filter((d) => /^tier\d$/.test(d));
  const vars = {};
  await Promise.all(tiers.map(async (d) => { vars[+d.slice(4)] = new Set(await ls(d)); }));
  const years = (await yearsP).filter((y) => /^\d{4}$/.test(y)).sort();
  return { years, vars };
}

/** Published months of a year (a month counts once its manifest is up). */
export async function monthsOf(fetcher, year, signal) {
  const e = await fetcher.json(`${HF_TREE}/manifests/${year}`, signal);
  return e.map((x) => x.path.split("/").pop()).filter((n) => /^\d{4}-\d{2}\.json$/.test(n))
    .map((n) => n.slice(0, 7)).sort();
}
