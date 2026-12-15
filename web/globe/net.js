// HTTP for the globe: range requests to Hugging Face (directly, or through the local
// dev server serve.py while a dataset is private) with a telemetry record of every
// request. Plain ES module, no DOM: also used by the Node checks in test/.

export class HttpError extends Error {
  constructor(msg, status) { super(msg); this.status = status; }
}

const now = () => performance.now();

/** A capped log of requests plus running totals. Cheap enough to leave on. */
export class Telemetry {
  constructor(maxLog = 400) {
    this.maxLog = maxLog;
    this.listeners = new Set();
    this.clear();
  }
  clear() {
    this.log = [];        // newest last, at most maxLog entries
    this.dropped = 0;     // entries pushed out of the log (still in the totals)
    this.seq = 0;
    this.t0 = now();
    this.started = new Date().toISOString();
    this.requests = 0; this.bytes = 0; this.errors = 0;
    this.byKind = {};     // kind -> {requests, bytes, decodeMs, cacheHits, fetched}
    this.byRoute = {};    // route -> {requests, bytes}
    this.decodeMs = 0; this.decodeJobs = 0;
    this.inflight = 0; this.busyMs = 0; this.busySince = 0;
    this.peakBps = 0; this.window = []; // [time, bytes] of the last second
    this.changed();
  }
  kind(k) {
    return (this.byKind[k] ??= { requests: 0, bytes: 0, decodeMs: 0, cacheHits: 0, fetched: 0 });
  }
  begin(init) {
    const e = { id: ++this.seq, t: +(now() - this.t0).toFixed(1), status: null, bytes: 0, ms: null, decodeMs: 0, ...init };
    if (this.inflight++ === 0) this.busySince = now();
    this.log.push(e);
    if (this.log.length > this.maxLog) { this.log.shift(); this.dropped++; }
    this.changed();
    return e;
  }
  end(e, { status, bytes = 0, route, upstream, error }) {
    const t = now();
    e.status = status; e.bytes = bytes; e.ms = +(t - this.t0 - e.t).toFixed(1);
    if (route) e.route = route;
    if (upstream) e.upstream = upstream;
    if (error) { e.error = error; this.errors++; }
    if (--this.inflight === 0) this.busyMs += t - this.busySince;
    this.requests++; this.bytes += bytes;
    const k = this.kind(e.kind); k.requests++; k.bytes += bytes;
    const r = (this.byRoute[e.route] ??= { requests: 0, bytes: 0 }); r.requests++; r.bytes += bytes;
    // peak throughput: most bytes whose responses completed within any one second
    this.window.push([t, bytes]);
    while (this.window.length && this.window[0][0] < t - 1000) this.window.shift();
    this.peakBps = Math.max(this.peakBps, this.window.reduce((s, w) => s + w[1], 0));
    this.changed();
  }
  /** Decode time attributed to the request that brought the bytes. */
  decoded(e, ms, kind) {
    if (e) e.decodeMs = +(e.decodeMs + ms).toFixed(2);
    this.decodeMs += ms; this.decodeJobs++;
    this.kind(kind ?? e?.kind ?? "other").decodeMs += ms;
    this.changed();
  }
  /** Units (chunk-days, base days, tile-days) served from memory or fetched. */
  cache(kind, hits, fetched) {
    const k = this.kind(kind); k.cacheHits += hits; k.fetched += fetched;
    if (hits || fetched) this.changed();
  }
  get busySeconds() {
    return (this.busyMs + (this.inflight ? now() - this.busySince : 0)) / 1000;
  }
  summary() {
    const cache = { hits: 0, fetched: 0 };
    for (const k of Object.values(this.byKind)) { cache.hits += k.cacheHits; cache.fetched += k.fetched; }
    return {
      started: this.started, requests: this.requests, bytes: this.bytes, errors: this.errors,
      busySeconds: +this.busySeconds.toFixed(3),
      averageBytesPerSecond: this.busySeconds > 0 ? Math.round(this.bytes / this.busySeconds) : 0,
      peakBytesPerSecond: this.peakBps,
      decodeMs: +this.decodeMs.toFixed(1), decodeJobs: this.decodeJobs,
      cache, byKind: this.byKind, byRoute: this.byRoute,
      logged: this.log.length, droppedFromLog: this.dropped,
    };
  }
  toJSON() { return { summary: this.summary(), requests: this.log }; }
  changed() { for (const f of this.listeners) f(); }
}

/** One way of reaching the files of a Hugging Face dataset repository. */
export class Endpoint {
  /** route "hub": straight to huggingface.co (public datasets); "proxy": through
   *  serve.py on this origin, which adds the token stored on this machine. */
  constructor(repo, route = "hub", proxyBase = "/hf") {
    this.repo = repo; this.route = route;
    if (route === "proxy") {
      this.files = `${proxyBase}/resolve/${repo}/`;
      this.tree = `${proxyBase}/tree/${repo}`;
    } else {
      this.files = `https://huggingface.co/datasets/${repo}/resolve/main/`;
      this.tree = `https://huggingface.co/api/datasets/${repo}/tree/main`;
    }
    this.cdn = new Map(); // path -> CDN URL the hub redirected to
  }
}

export class Net {
  constructor(telemetry = new Telemetry(), fetchImpl = globalThis.fetch?.bind(globalThis)) {
    this.telemetry = telemetry; this.fetch = fetchImpl;
  }
  /** Bytes [start, end) of a repository file: {bytes, entry} (entry: the telemetry
   *  record, to attach decode time to). Remembers the CDN URL the hub redirects to, so
   *  later ranges of that file skip the redirect (falls back when it has expired). */
  async range(ep, path, start, end, { signal, kind = "other", note, allowShort = false } = {}) {
    const cdn = ep.route === "hub" && ep.cdn.get(path);
    try {
      return await this.#get(ep, path, cdn || ep.files + path, cdn ? "cdn" : ep.route, start, end, signal, kind, note, allowShort);
    } catch (e) {
      if (!cdn || e.name === "AbortError" || e.status === 404) throw e;
      ep.cdn.delete(path); // expired signed URL or CDN hiccup: go through the hub again
      return await this.#get(ep, path, ep.files + path, ep.route, start, end, signal, kind, note, allowShort);
    }
  }
  async #get(ep, path, url, route, start, end, signal, kind, note, allowShort) {
    const T = this.telemetry;
    const entry = T.begin({ kind, repo: ep.repo, file: path, start, end, route, ...(note ? { note } : {}) });
    let r;
    try {
      // cache: "no-store": browsers hold an HTTP-cache lock per URL, which would run
      // concurrent ranges of one file one after another (decoded data is kept in memory)
      r = await this.fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` }, cache: "no-store", signal });
    } catch (e) {
      T.end(entry, { status: e.name === "AbortError" ? "aborted" : "failed", error: String(e.message ?? e) });
      throw e;
    }
    const upstream = r.headers.get("x-neve-upstream") || undefined;
    if (r.status !== 206) {
      r.body?.cancel?.();
      const hint = r.status === 404 ? "not on the server (not published yet?)"
        : r.status === 401 || r.status === 403 ? `HTTP ${r.status} (private dataset? run web/globe/serve.py)`
        : `HTTP ${r.status} for a range request`;
      T.end(entry, { status: r.status, upstream, error: hint });
      throw new HttpError(`${path}: ${hint}`, r.status);
    }
    let bytes;
    try {
      bytes = new Uint8Array(await r.arrayBuffer());
    } catch (e) {
      T.end(entry, { status: e.name === "AbortError" ? "aborted" : "failed", error: String(e.message ?? e) });
      throw e;
    }
    if (route === "hub" && r.redirected && r.url) { ep.cdn.set(path, r.url); route = "hub→cdn"; }
    T.end(entry, { status: 206, bytes: bytes.length, route, upstream });
    if (bytes.length !== end - start && !(allowShort && bytes.length < end - start)) {
      throw new HttpError(`${path}: short read (${bytes.length} of ${end - start} bytes)`, 206);
    }
    // total file size, when the server lets the page see Content-Range
    const m = /\/(\d+)\s*$/.exec(r.headers.get("content-range") || "");
    return { bytes, entry, size: m ? +m[1] : undefined };
  }
  /** A directory listing of the repository (Hugging Face tree API), all pages. */
  async list(ep, dir, { signal, recursive = false } = {}) {
    const T = this.telemetry;
    let url = dir ? `${ep.tree}/${dir}` : ep.tree; // no trailing slash: it redirects without CORS headers
    if (recursive) url += "?recursive=true";       // everything below the directory
    const out = [];
    for (let page = 0; url && page < 50; page++) {
      const entry = T.begin({ kind: "listing", repo: ep.repo, file: dir || "/", start: null, end: null, route: ep.route });
      let r, text;
      try {
        r = await this.fetch(url, { signal });
        text = await r.text();
      } catch (e) {
        T.end(entry, { status: "failed", error: String(e.message ?? e) });
        throw e;
      }
      T.end(entry, { status: r.status, bytes: text.length, error: r.ok ? undefined : `HTTP ${r.status}` });
      if (!r.ok) throw new HttpError(`listing ${ep.repo}/${dir}: HTTP ${r.status}`, r.status);
      out.push(...JSON.parse(text));
      // Link: <...>; rel="next" when a directory has more entries than one page
      const next = /<([^>]+)>;\s*rel="next"/.exec(r.headers.get("link") || "");
      url = next ? next[1] : null;
    }
    return out;
  }
}
