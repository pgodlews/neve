// A small pool of decoder workers (no SharedArrayBuffer, no wasm threads: chunks and
// tiles are independent, so each worker decodes whole jobs on its own). Same shape as
// web/map/pool.js, with the job passed through as it is (see decoder-worker.js).
export class DecoderPool {
  constructor(size = Math.min(navigator.hardwareConcurrency || 4, 8)) {
    this.size = size;
    this.idle = [];
    this.queue = [];
    this.jobs = new Map();
    this.next = 1;
    for (let i = 0; i < size; i++) {
      const w = new Worker(new URL("./decoder-worker.js", import.meta.url), { type: "module" });
      w.onmessage = (e) => this.#done(w, e.data);
      w.onerror = (e) => this.#done(w, { id: w.job, error: e.message || "worker failed to start" });
      this.idle.push(w);
    }
  }
  /** Run a job; `transfer` lists the ArrayBuffers to hand over. Resolves to
   *  {values (Float32Array), ms}. */
  run(job, transfer = []) {
    return new Promise((resolve, reject) => {
      this.queue.push({ job, transfer, resolve, reject });
      this.#pump();
    });
  }
  #pump() {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.pop();
      const { job, transfer, resolve, reject } = this.queue.shift();
      const id = this.next++;
      w.job = id;
      this.jobs.set(id, { resolve, reject });
      w.postMessage({ ...job, id }, transfer);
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
