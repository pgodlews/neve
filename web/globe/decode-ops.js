// The decode jobs of decoder-worker.js, as a function of the WebAssembly module's
// exports, so that the Node checks in test/ run exactly the code the workers run.
// Every blob is checked against its index digest before decoding, and the decoder
// checks the digest of the decoded values that the encoder stored in the blob.
//
// * op "base": coarse lattices of progressive NVPK chunks. {shape3, stride, bytes,
//   items: [{it, iy, ix, shape, off, len, n, digest}]} -> the lattices, one after another.
// * op "full": one progressive NVPK chunk at full resolution from its base and detail
//   blobs. {shape3, it, iy, ix, shape, base, detail, baseDigest, detailDigest}.
// * op "chunk": one chunk of a standard NVPK pack. {shape3, it, iy, ix, shape, bytes, digest}.
// * op "tiles": a contiguous run of tile-day blobs of an ERA5 month pack (E5CM), as in
//   web/map. {bytes, lengths, keys, digests}.
// All return a Float32Array (NaN where the data has no value).
const u32 = (a) => Uint32Array.from(a);

export function runJob(w, m) {
  const shape3 = m.shape3 && u32(m.shape3);
  const check = (band, c, blob, want, what) => {
    if (w.nvpk_chunk_digest(band, shape3, u32(c), blob) !== want) {
      throw new Error(`${what} chunk (${c.join(", ")}) does not match its index digest`);
    }
  };
  if (m.op === "base") {
    const b = new Uint8Array(m.bytes);
    const out = new Float32Array(m.items.reduce((s, i) => s + i.n, 0));
    let o = 0;
    for (const i of m.items) {
      const blob = b.subarray(i.off, i.off + i.len);
      check(1, [i.it, i.iy, i.ix], blob, i.digest, "base");
      const y = w.nvpk_decode_base(blob, u32(i.shape), m.stride, true);
      if (y.length !== i.n) throw new Error(`base chunk (${i.it}, ${i.iy}, ${i.ix}) decoded to ${y.length} values, expected ${i.n}`);
      out.set(y, o);
      o += y.length;
    }
    return out;
  }
  if (m.op === "full") {
    const base = new Uint8Array(m.base), detail = new Uint8Array(m.detail), c = [m.it, m.iy, m.ix];
    check(1, c, base, m.baseDigest, "base");
    check(2, c, detail, m.detailDigest, "detail");
    return w.nvpk_decode_full(base, detail, u32(m.shape), true);
  }
  if (m.op === "chunk") {
    const blob = new Uint8Array(m.bytes);
    check(0, [m.it, m.iy, m.ix], blob, m.digest, "");
    return w.nvpk_decode_chunk(blob, u32(m.shape), true);
  }
  if (m.op === "tiles") {
    const b = new Uint8Array(m.bytes);
    let o = 0;
    for (let i = 0; i < m.lengths.length; i++) {
      if (w.index_digest(m.keys[i], b.subarray(o, o + m.lengths[i])) !== m.digests[i]) {
        throw new Error(`blob ${m.keys[i]} does not match its index digest`);
      }
      o += m.lengths[i];
    }
    return w.decode_span(b, u32(m.lengths), true);
  }
  throw new Error(`unknown job ${m.op}`);
}
