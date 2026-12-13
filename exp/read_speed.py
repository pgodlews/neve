"""Read speed from Hugging Face, as a user sees it: wall time and bytes received for
three typical reads with the published `neve` (pip install "neve[fast]" psutil).

    python exp/read_speed.py OUT.csv [--repeat 3] [--label NAME]

Each read runs in a fresh process (nothing cached in memory; no local file cache is
used by open_dataset), `repeat` times. Bytes are the machine's network receive counter
over the read (psutil), so they include TLS and HTTP overhead and anything else the
machine received meanwhile: run it on an otherwise quiet machine.

    point    2 m temperature at one point (52.25 N, 21.0 E), 10 years hourly (2016-2025)
    region   2 m temperature and rain over Europe (35-70 N, 10 W-40 E), one month (2024-07)
    globe    2 m temperature, whole globe, one day (2024-07-15)

All in the standard profile.
"""
import argparse, csv, json, multiprocessing as mp, platform, socket, statistics, sys, time

READS = {
    "point": dict(variables=["t2m"], start="2016-01-01", end="2025-12-31", lat=(52.25, 52.25), lon=(21.0, 21.0)),
    "region": dict(variables=["t2m", "tp"], start="2024-07-01", end="2024-07-31", lat=(35, 70), lon=(-10, 40)),
    "globe": dict(variables=["t2m"], start="2024-07-15", end="2024-07-15"),
}


def one(name, q):
    import psutil, neve
    rx0 = psutil.net_io_counters().bytes_recv
    t = time.perf_counter()
    ds = neve.open_dataset(**READS[name]).load()
    dt = time.perf_counter() - t
    rx = psutil.net_io_counters().bytes_recv - rx0
    values = sum(v.size for v in ds.data_vars.values())
    q.put(dict(seconds=dt, mb_received=rx / 1e6, values=int(values)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--repeat", type=int, default=3); ap.add_argument("--label", default="")
    a = ap.parse_args()
    import importlib.metadata as md
    ctx = mp.get_context("spawn")
    rows = []
    for name in READS:
        runs = []
        for i in range(a.repeat):
            q = ctx.Queue(); p = ctx.Process(target=one, args=(name, q)); p.start(); r = q.get(); p.join()
            runs.append(r)
            print(name, i, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
        rows.append(dict(label=a.label, read=name, seconds_median=round(statistics.median(r["seconds"] for r in runs), 2),
                         seconds_min=round(min(r["seconds"] for r in runs), 2),
                         mb_received_median=round(statistics.median(r["mb_received"] for r in runs), 1),
                         values=runs[0]["values"], repeats=a.repeat, neve=md.version("neve"),
                         neve_rs=md.version("neve-rs"), python=platform.python_version(), cpus=mp.cpu_count()))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
