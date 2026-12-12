// One WebAssembly decoder per worker. Message in: {id, bytes (ArrayBuffer), lengths,
// keys, digests}: a contiguous run of tile-day blobs of one tile. Each blob is checked
// against its month-pack index digest, then decoded (the blob's own digest of the
// decoded values is checked too). Message out: {id, values (Float32Array), ms} or
// {id, error}.
import init, { decode_span, index_digest } from "./wasm/neve_wasm.js";

const ready = init();

self.onmessage = async (e) => {
  const { id, bytes, lengths, keys, digests } = e.data;
  try {
    await ready;
    const t0 = performance.now();
    const b = new Uint8Array(bytes);
    let o = 0;
    for (let i = 0; i < lengths.length; i++) {
      if (index_digest(keys[i], b.subarray(o, o + lengths[i])) !== digests[i]) {
        throw new Error(`blob ${keys[i]} does not match its index digest`);
      }
      o += lengths[i];
    }
    const values = decode_span(b, Uint32Array.from(lengths), true);
    const ms = performance.now() - t0;
    self.postMessage({ id, values, ms }, [values.buffer]);
  } catch (err) {
    self.postMessage({ id, error: String(err?.message ?? err) });
  }
};
