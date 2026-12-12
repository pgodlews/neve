// A small pool of decoder workers (no SharedArrayBuffer, no wasm threads: tiles are
// independent, so each worker decodes whole tile-days on its own).
export class DecoderPool {
  constructor(size = Math.min(navigator.hardwareConcurrency || 4, 8)) {
    this.size = size;
    this.workers = [];
    this.idle = [];
    this.queue = [];
    this.jobs = new Map();
    this.next = 1;
    for (let i = 0; i < size; i++) {
      const w = new Worker(new URL("./decoder-worker.js", import.meta.url), { type: "module" });
      w.onmessage = (e) => this.#done(w, e.data);
      w.onerror = (e) => this.#done(w, { id: w.job, error: e.message || "worker failed to start" });
      this.workers.push(w);
      this.idle.push(w);
    }
  }
  /** Decode {bytes, lengths, keys, digests}; resolves to {values, ms}. */
  decode(job) {
    return new Promise((resolve, reject) => {
      this.queue.push({ job, resolve, reject });
      this.#pump();
    });
  }
  #pump() {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.pop();
      const { job, resolve, reject } = this.queue.shift();
      const id = this.next++;
      w.job = id;
      this.jobs.set(id, { resolve, reject });
      const buf = job.bytes.buffer.slice(job.bytes.byteOffset, job.bytes.byteOffset + job.bytes.byteLength);
      w.postMessage({ id, bytes: buf, lengths: job.lengths, keys: job.keys, digests: job.digests }, [buf]);
    }
  }
  #done(w, msg) {
    const j = this.jobs.get(msg.id);
    this.jobs.delete(msg.id);
    w.job = undefined;
    this.idle.push(w);
    if (j) msg.error ? j.reject(new Error(msg.error)) : j.resolve(msg);
    this.#pump();
  }
}
