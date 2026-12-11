"""Training-loader throughput: samples per second from neve.training.

    python exp/bench_training.py --cache DIR --mode global --backend rust --workers 0
    python exp/bench_training.py --cache DIR --mode patch  --backend numba --workers 4

Reads the 15 published standard-profile variables of January-February 1979 from Hugging
Face (downloaded into --cache first, not timed; then read once so they are in the page
cache, unless --cold). Every sample is decoded from the month files. Prints one JSON
line: samples/s over the timed samples (after `--warmup` samples, which absorb start-up:
worker processes, numba's cache load, the first units), plus MB/s of float32 delivered.

workers 0: NeveStream in this process (prefetch thread). workers N: torch DataLoader with
N worker processes over NeveDataset, batch_size 8, default collate.
"""
import argparse, json, os, platform, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mode", choices=["global", "patch"], default="global")
    ap.add_argument("--backend", choices=["rust", "numba"], default="rust")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--samples", type=int, default=240, help="timed samples")
    ap.add_argument("--warmup", type=int, default=None,
                    help="untimed samples first (default: one shuffle buffer plus a unit)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--start", default="1979-01-01")
    ap.add_argument("--end", default="1979-02-28")
    ap.add_argument("--patches-per-hour", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--cold", action="store_true", help="do not pre-read the files into the page cache")
    a = ap.parse_args()

    from neve.tiers import PROFILES
    from neve.training import NeveStream
    variables = [v for v in PROFILES["standard"] if v not in ("tp", "sp", "tcc")]   # 15 published
    kw = dict(variables=variables, profile="standard", start=a.start, end=a.end, cache_dir=a.cache,
              shuffle=True, seed=0, backend=a.backend, threads=a.threads)
    if a.mode == "patch":
        kw.update(patch=(128, 256), patches_per_hour=a.patches_per_hour)
    s = NeveStream(**kw)
    s.download()
    if not a.cold:                     # read every file once so it is in the page cache
        for v, t in zip(s.short, s.tiers):
            for m in sorted(set(s.day_month)):
                with open(s.local_path(v, t, m), "rb") as f:
                    while f.read(1 << 24):
                        pass
    if a.warmup is None:
        a.warmup = max(1, a.workers) * (s.shuffle_buffer + 1) * s.H
    load0 = os.getloadavg()[0]
    t_start = time.perf_counter()
    n = n0 = 0
    t0 = None
    if a.workers == 0:
        batches = ((1, x) for x in s)
    else:
        import torch
        from neve.training import NeveDataset
        dl = torch.utils.data.DataLoader(NeveDataset(stream=s), batch_size=a.batch, num_workers=a.workers)
        batches = ((len(b), b) for b in dl)
    for k, _ in batches:
        n += k
        if t0 is None and n >= a.warmup:
            t0, n0 = time.perf_counter(), n
        if n >= n0 + a.samples and t0 is not None:
            break
    t1 = time.perf_counter()
    timed = n - n0
    C, (Y, X) = len(variables), s.sample_hw
    print(json.dumps(dict(
        mode=a.mode, backend=a.backend, workers=a.workers, variables=C, sample=list(s.sample_shape),
        timed_samples=timed, seconds=round(t1 - t0, 2), samples_per_s=round(timed / (t1 - t0), 2),
        MB_per_s=round(timed * C * Y * X * 4 / (t1 - t0) / 1e6, 1),
        warmup_samples=n0, warmup_s=round(t0 - t_start, 2), overall_samples_per_s=round(n / (t1 - t_start), 2),
        shuffle_buffer_units=s.shuffle_buffer,
        # False: the timed samples include the end-of-epoch drain of the workers' shuffle
        # buffers (no decoding), so samples_per_s is too high; use more --patches-per-hour
        steady=n <= s.num_samples_total - max(1, a.workers) * s.shuffle_buffer * s.H,
        threads=s._default_threads(max(1, a.workers)),
        page_cache="cold" if a.cold else "warm", loadavg_before=round(load0, 1),
        loadavg_after=round(os.getloadavg()[0], 1), cpus=os.cpu_count(), machine=platform.machine(),
        python=platform.python_version())))


if __name__ == "__main__":
    main()
