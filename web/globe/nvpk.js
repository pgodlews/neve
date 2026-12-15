// NVPK v1 cloud packs (CLOUD_PACK.md) over HTTP range requests: header and index
// parsing with the checks of section 8, chunk geometry, and the byte ranges of the
// base band (coarse preview) and the detail band. Decoding is done by the WebAssembly
// decoder (decoder-worker.js). Plain ES module, no DOM: also used by the Node checks.

export const HEAD_READ = 192 * 1024;         // the reference reader's first request
export const MERGE_GAP = 32 * 1024;          // ranges this close become one request
export const MAX_REQUEST = 16 * 1024 * 1024; // unless the request would grow beyond this
const PREAMBLE = 46;
const MAX_HEAD_INDEX = 256 * 1024 * 1024;
const MAX_DIM = 2 ** 32 - 1;
const ORDERS = ["spatial-major", "axis0-major", "morton"];

async function sha256(bytes) {
  return new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes));
}

/** Sorted, merged [start, end) requests covering `ranges` (neve.pack.merge_ranges). */
export function mergeRanges(ranges, gap = MERGE_GAP, maxRequest = MAX_REQUEST) {
  const out = [];
  const sorted = ranges.map(([a, b]) => [a, b]).sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  for (const [a, b] of sorted) {
    const last = out[out.length - 1];
    if (last && a - last[1] <= gap && Math.max(b, last[1]) - last[0] <= maxRequest) last[1] = Math.max(last[1], b);
    else out.push([a, b]);
  }
  return out;
}

export class NvpkPack {
  constructor(path, header, index, data0, headBytes, size) {
    const fail = (m) => { throw new Error(`${path}: ${m}`); };
    this.path = path; this.header = header; this.data0 = data0; this.headBytes = headBytes; this.size = size;
    if (typeof header !== "object" || header === null || Array.isArray(header)) fail("NVPK header is not a JSON object");
    if (header.format !== "nvpk-1" || header.version !== 1) fail("invalid NVPK header metadata");
    if (header.rank !== 2 && header.rank !== 3) fail(`unsupported rank ${header.rank}`);
    if (header.dtype !== "float32") fail(`unsupported dtype ${JSON.stringify(header.dtype)}`);
    const dims = (key, n) => {
      const v = header[key];
      if (!Array.isArray(v) || v.length !== n || !v.every((d) => Number.isInteger(d) && d >= 1 && d <= MAX_DIM)) {
        fail(`header ${key} must be ${n} integers in 1..2^32-1`);
      }
      return v;
    };
    const r = (this.rank = header.rank);
    const shape = dims("shape", r), chunks = dims("chunks", r);
    this.shape3 = r === 2 ? [1, ...shape] : shape;
    this.chunks3 = r === 2 ? [1, ...chunks] : chunks;
    this.grid = dims("grid", 3);
    this.grid.forEach((g, i) => {
      if (g !== Math.ceil(this.shape3[i] / this.chunks3[i])) fail("grid does not match shape/chunks");
    });
    if (!ORDERS.includes(header.order)) fail(`unknown storage order ${JSON.stringify(header.order)}`);
    this.order = header.order;
    // an unknown mode may transform the stored values ("rel" stores logarithms)
    const mode = header.bound?.mode;
    if (mode !== "abs" && mode !== "adaptive") {
      fail(mode === "rel" ? "relative-bound packs (bound.mode \"rel\") are not supported by this reader"
        : `unknown bound.mode ${JSON.stringify(mode)}`);
    }
    this.bound = header.bound; this.attrs = header.attrs ?? {};
    const n = this.grid[0] * this.grid[1] * this.grid[2];
    this.nChunks = n;
    const P = header.progressive;
    if (P != null) {
      if (![2, 4, 8].includes(P.stride)) fail(`unsupported progressive stride ${JSON.stringify(P.stride)}`);
      this.stride = P.stride;
      this.baseOrder = P.base_order ?? this.order;
      if (!ORDERS.includes(this.baseOrder)) fail(`unknown progressive base_order ${JSON.stringify(P.base_order)}`);
      this.chunks3.forEach((c, i) => {
        if (c < this.shape3[i] && c % this.stride) fail(`chunk dimension ${c} is not a multiple of the progressive stride ${this.stride}`);
      });
    } else {
      this.stride = null; this.baseOrder = this.order;
    }
    const rec = (this.rec = this.stride ? 48 : 24);
    // offsets and lengths as doubles (exact below 2^53, checked), digests as int64
    const mk = () => new Float64Array(n), mkd = () => new BigInt64Array(n);
    if (this.stride) {
      this.baseOff = mk(); this.baseLen = mk(); this.baseDig = mkd();
      this.detOff = mk(); this.detLen = mk(); this.detDig = mkd();
    } else {
      this.off = mk(); this.len = mk(); this.dig = mkd();
    }
    if (index === null) {
      // opened without its index (openPackLazy): records arrive with ensure()
      this.known = new Uint8Array(n);
      return;
    }
    if (index.byteLength !== n * rec) fail(`index length ${index.byteLength} != ${n * rec}`);
    this.known = null;
    for (let k = 0; k < n; k++) this.#record(k, index, rec * k);
  }
  /** Index record of chunk k, from `bytes` at offset o. */
  #record(k, bytes, o) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset + o, this.rec);
    const u64 = (at) => {
      const v = dv.getBigUint64(at, true);
      if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`${this.path}: index offset or length beyond 2^53`);
      return Number(v);
    };
    if (this.stride) {
      this.baseOff[k] = u64(0); this.baseLen[k] = u64(8); this.baseDig[k] = dv.getBigInt64(16, true);
      this.detOff[k] = u64(24); this.detLen[k] = u64(32); this.detDig[k] = dv.getBigInt64(40, true);
    } else {
      this.off[k] = u64(0); this.len[k] = u64(8); this.dig[k] = dv.getBigInt64(16, true);
    }
  }
  /** For a pack opened without its index: fetch the index records of these chunks
   *  ({it, iy, ix}) that are not in memory yet. Does nothing on a fully opened pack. */
  async ensure(io, coords, { signal } = {}) {
    if (!this.known) return;
    const ks = [...new Set(coords.map((c) => (c.it * this.grid[1] + c.iy) * this.grid[2] + c.ix))].filter((k) => !this.known[k]);
    if (!ks.length) return;
    const reqs = mergeRanges(ks.map((k) => [this.index0 + this.rec * k, this.index0 + this.rec * (k + 1)]));
    const got = await Promise.all(reqs.map(([a, b]) => io.range(this.path, a, b, { signal, kind: "index" })));
    for (const k of ks) {
      const a = this.index0 + this.rec * k, i = reqs.findIndex((r) => r[0] <= a && a < r[1]);
      this.#record(k, got[i].bytes, a - reqs[i][0]);
      this.known[k] = 1;
    }
  }
  slot(it, iy, ix) {
    const k = (it * this.grid[1] + iy) * this.grid[2] + ix;
    if (this.known && !this.known[k]) throw new Error(`${this.path}: the index record of chunk ${it},${iy},${ix} has not been fetched`);
    return k;
  }
  /** Chunk (it, iy, ix) covers [t0, t1) x [y0, y1) x [x0, x1). */
  bounds(it, iy, ix) {
    const [T, Y, X] = this.shape3, [ct, cy, cx] = this.chunks3;
    const t0 = it * ct, y0 = iy * cy, x0 = ix * cx;
    const t1 = Math.min(T, t0 + ct), y1 = Math.min(Y, y0 + cy), x1 = Math.min(X, x0 + cx);
    return { t0, t1, y0, y1, x0, x1, shape: [t1 - t0, y1 - y0, x1 - x0] };
  }
  /** Shape and position of a chunk's coarse lattice in the preview of the whole array. */
  lattice(it, iy, ix) {
    const s = this.stride, b = this.bounds(it, iy, ix);
    return {
      shape: b.shape.map((d) => Math.ceil(d / s)),
      t0: this.rank === 2 ? 0 : b.t0 / s, y0: b.y0 / s, x0: b.x0 / s,
    };
  }
  get previewShape() {
    return this.stride ? this.shape3.map((d, i) => (this.rank === 2 && i === 0 ? 1 : Math.ceil(d / this.stride))) : null;
  }
  /** All-NaN chunk: nothing is stored for it and nothing needs fetching. */
  sparse(it, iy, ix) {
    const k = this.slot(it, iy, ix);
    return (this.stride ? this.baseLen[k] : this.len[k]) === 0;
  }
  #range(off, len) {
    const a = this.data0 + off, b = a + len;
    if (this.size !== undefined && b > this.size) {
      throw new Error(`${this.path}: truncated or corrupt (bytes ${a}..${b} are outside the ${this.size}-byte file)`);
    }
    return [a, b];
  }
  /** File byte range [start, end) of a chunk's blob. band: "base", "detail" or "std". */
  blobRange(band, it, iy, ix) {
    const k = this.slot(it, iy, ix);
    return band === "base" ? this.#range(this.baseOff[k], this.baseLen[k])
      : band === "detail" ? this.#range(this.detOff[k], this.detLen[k])
      : this.#range(this.off[k], this.len[k]);
  }
  digest(band, it, iy, ix) {
    const k = this.slot(it, iy, ix);
    return band === "base" ? this.baseDig[k] : band === "detail" ? this.detDig[k] : this.dig[k];
  }
  /** Chunk coordinates [iy, ix] whose cells intersect rows [y0, y1) and columns
   *  [x0, x1); x may be negative or run past the last column (it wraps around). */
  spatialChunks(y0, y1, x0, x1) {
    const [, Y, X] = this.shape3, [, cy, cx] = this.chunks3;
    const iy0 = Math.max(0, Math.floor(y0 / cy)), iy1 = Math.min(this.grid[1] - 1, Math.floor((Math.min(Y, y1) - 1) / cy));
    const out = [];
    for (let iy = iy0; iy <= iy1; iy++) {
      for (let ix = 0; ix < this.grid[2]; ix++) {
        const a = ix * cx, b = Math.min(X, a + cx);
        let hit = x1 - x0 >= X;
        for (let k = -1; k <= 1 && !hit; k++) hit = a + k * X < x1 && b + k * X > x0;
        if (hit) out.push([iy, ix]);
      }
    }
    return out;
  }
}

/** Open a pack: one ranged read of `headGuess` bytes (HEAD_READ by default; pass the
 *  expected header + index size to get both in one request), a second one only when
 *  the header and index are longer. `io.range(path, start, end, opts)` -> {bytes, entry,
 *  size}. */
export async function openPack(io, path, { signal, headGuess = HEAD_READ } = {}) {
  // a file shorter than the guess answers with fewer bytes: that is fine here
  const first = await io.range(path, 0, headGuess, { signal, kind: "index", allowShort: true });
  let b = first.bytes;
  if (b.length < PREAMBLE) throw new Error(`${path}: truncated NVPK preamble`);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (String.fromCharCode(...b.subarray(0, 4)) !== "NVPK") throw new Error(`${path}: not an NVPK cloud pack`);
  const ver = dv.getUint16(4, true);
  if (ver !== 1) throw new Error(`${path}: unsupported NVPK version ${ver}`);
  const hl = dv.getUint32(6, true), il = dv.getUint32(10, true);
  if (hl + il > MAX_HEAD_INDEX) throw new Error(`${path}: NVPK header_len + index_len is ${hl + il} bytes, above the limit`);
  const need = PREAMBLE + hl + il;
  if (first.size !== undefined && need > first.size) throw new Error(`${path}: NVPK header and index run past the end of the file`);
  let headBytes = b.length;
  if (b.length < need) {
    const rest = await io.range(path, b.length, need, { signal, kind: "index" });
    const all = new Uint8Array(need);
    all.set(b); all.set(rest.bytes, b.length);
    b = all; headBytes = need;
  }
  const want = b.subarray(14, 46), got = await sha256(b.subarray(PREAMBLE, need));
  if (!got.every((x, i) => x === want[i])) throw new Error(`${path}: header/index SHA-256 mismatch`);
  let header;
  try {
    header = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(b.subarray(PREAMBLE, PREAMBLE + hl)));
  } catch (e) {
    throw new Error(`${path}: malformed NVPK header (${e.message})`);
  }
  // copy the index out so the (possibly much larger) first response can be freed
  const index = b.slice(PREAMBLE + hl, need);
  return new NvpkPack(path, header, index, need, headBytes, first.size);
}

/** Open a pack for a few chunks only: one small request for the preamble and the JSON
 *  header, none for the index; `pack.ensure(io, coords)` then fetches the index
 *  records of the chunks wanted (24 or 48 bytes each). A whole month's index is about
 *  1 MB, a point needs one record per day. The SHA-256 over header and index cannot be
 *  checked this way; each blob is still checked against the digest in its record. */
export async function openPackLazy(io, path, { signal, headGuess = 4 * 1024 } = {}) {
  let first = await io.range(path, 0, headGuess, { signal, kind: "index", allowShort: true });
  let b = first.bytes;
  if (b.length < PREAMBLE) throw new Error(`${path}: truncated NVPK preamble`);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (String.fromCharCode(...b.subarray(0, 4)) !== "NVPK") throw new Error(`${path}: not an NVPK cloud pack`);
  const ver = dv.getUint16(4, true);
  if (ver !== 1) throw new Error(`${path}: unsupported NVPK version ${ver}`);
  const hl = dv.getUint32(6, true), il = dv.getUint32(10, true);
  if (hl + il > MAX_HEAD_INDEX) throw new Error(`${path}: NVPK header_len + index_len is ${hl + il} bytes, above the limit`);
  let headBytes = b.length;
  if (b.length < PREAMBLE + hl) {
    const rest = await io.range(path, b.length, PREAMBLE + hl, { signal, kind: "index" });
    const all = new Uint8Array(PREAMBLE + hl);
    all.set(b); all.set(rest.bytes, b.length);
    b = all; headBytes = b.length;
  }
  let header;
  try {
    header = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(b.subarray(PREAMBLE, PREAMBLE + hl)));
  } catch (e) {
    throw new Error(`${path}: malformed NVPK header (${e.message})`);
  }
  const pack = new NvpkPack(path, header, null, PREAMBLE + hl + il, headBytes, first.size);
  if (il !== pack.nChunks * pack.rec) throw new Error(`${path}: index length ${il} != ${pack.nChunks * pack.rec}`);
  pack.index0 = PREAMBLE + hl;
  return pack;
}

/** Fetch blobs: `wants` is a list of {band, it, iy, ix}; sparse chunks are skipped.
 *  Ranges are merged into as few requests as MERGE_GAP / MAX_REQUEST allow and fetched
 *  `concurrency` at a time. Returns [{band, it, iy, ix, bytes, digest, entry}], where
 *  `bytes` is a view into its request's response and `entry` that request's telemetry
 *  record. */
export async function fetchBlobs(io, pack, wants, { signal, kind, concurrency = 16 } = {}) {
  const items = [];
  for (const w of wants) {
    if (pack.sparse(w.it, w.iy, w.ix)) continue;
    const [a, b] = pack.blobRange(w.band, w.it, w.iy, w.ix);
    items.push({ ...w, a, b, digest: pack.digest(w.band, w.it, w.iy, w.ix) });
  }
  const reqs = mergeRanges(items.map((i) => [i.a, i.b]));
  const got = new Array(reqs.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(concurrency, reqs.length) }, async () => {
    for (let k; (k = next++) < reqs.length;) {
      got[k] = await io.range(pack.path, reqs[k][0], reqs[k][1], { signal, kind });
    }
  }));
  const starts = reqs.map((r) => r[0]);
  return items.map((i) => {
    let k = starts.length - 1;
    while (starts[k] > i.a) k--;
    const { a, b, ...rest } = i;
    return { ...rest, bytes: got[k].bytes.subarray(a - starts[k], b - starts[k]), entry: got[k].entry, requests: reqs.length };
  });
}

/** Coordinates of all chunks of time slab `it` in row-major order. */
export function slabCoords(pack, it) {
  const out = [];
  for (let iy = 0; iy < pack.grid[1]; iy++) for (let ix = 0; ix < pack.grid[2]; ix++) out.push({ it, iy, ix });
  return out;
}
