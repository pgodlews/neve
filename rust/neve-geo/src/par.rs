//! Splitting an element-wise job over threads.

/// Below this many elements a job runs on the calling thread: starting threads costs more.
pub const MIN_PER_THREAD: usize = 16_384;

/// The number of threads to use when the caller gives none (or 0): all cores.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Run `f(start, out_chunk)` over `out` in contiguous pieces, one per thread. `start` is the
/// index of the chunk's first element, so `f` can read the matching inputs.
pub fn for_chunks<T: Send, F>(out: &mut [T], threads: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let n = out.len();
    let threads = if threads == 0 { default_threads() } else { threads };
    let k = threads.min(n.div_ceil(MIN_PER_THREAD)).max(1);
    if k == 1 || cfg!(target_family = "wasm") {
        f(0, out);
        return;
    }
    let step = n.div_ceil(k);
    std::thread::scope(|s| {
        for (i, chunk) in out.chunks_mut(step).enumerate() {
            let f = &f;
            s.spawn(move || f(i * step, chunk));
        }
    });
}

/// Like [`for_chunks`] for two outputs of the same length (x and y).
pub fn for_chunks2<T: Send, F>(a: &mut [T], b: &mut [T], threads: usize, f: F)
where
    F: Fn(usize, &mut [T], &mut [T]) + Sync,
{
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let threads = if threads == 0 { default_threads() } else { threads };
    let k = threads.min(n.div_ceil(MIN_PER_THREAD)).max(1);
    if k == 1 || cfg!(target_family = "wasm") {
        f(0, a, b);
        return;
    }
    let step = n.div_ceil(k);
    std::thread::scope(|s| {
        for (i, (ca, cb)) in a.chunks_mut(step).zip(b.chunks_mut(step)).enumerate() {
            let f = &f;
            s.spawn(move || f(i * step, ca, cb));
        }
    });
}
