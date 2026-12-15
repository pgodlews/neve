// One WebAssembly decoder per worker. Message in: {id, op, ...} (the jobs of
// decode-ops.js); message out: {id, values (Float32Array), ms} or {id, error}.
import init, * as wasm from "./wasm/neve_wasm.js";
import { runJob } from "./decode-ops.js";

const ready = init();

self.onmessage = async (e) => {
  const m = e.data;
  try {
    await ready;
    const t0 = performance.now();
    const values = runJob(wasm, m);
    const ms = performance.now() - t0;
    self.postMessage({ id: m.id, values, ms }, [values.buffer]);
  } catch (err) {
    self.postMessage({ id: m.id, error: String(err?.message ?? err) });
  }
};
