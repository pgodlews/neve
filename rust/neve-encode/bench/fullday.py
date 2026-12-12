"""Rust encoder vs the Python/numba encoder on one real day: identity and speed.

    python fullday.py compare DAY_DIR [--vars ...] [--tiers 0,1,2,3,4] [--out JSON]
    python fullday.py pool    DAY_DIR --encoder numba|rust [--workers N] [--tiers ...]
    python fullday.py tiles   DAY_DIR [--vars ...] [--tiers ...]
    python fullday.py threads DAY_DIR [--workers N] [--tiers ...]

DAY_DIR holds <var>.npy, each (24, 721, 1440) float32 (one ARCO-ERA5 day) and
optionally meta.json with "date". Run from the repository root with src/ importable
(uv run).

compare: every variable and tier through neve.build.encode_day with the Python encoder
         (numba kernels, numba decoder for the self-check: the pure reference) and with
         the Rust encoder; compares the SHA-256 of every blob, the per-tier hashes and
         the month-manifest content hash; times both (Rust on 1 thread with and without
         the verifying decode, and on all cores).
pool:    the whole day the way neve.build.build_month runs it: a spawn process pool,
         one job per variable; wall time of the day.
tiles:   per tile-day cost of each encoder on one thread, by variable and tier.
threads: the whole day in one process, variables one after another, each variable's
         tiles on N threads (Rust only), with and without the verifying decode.
"""
import argparse, hashlib, json, os, pathlib, platform, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

VARS = ["t2m", "d2m", "skt", "sst", "u10", "v10", "u100", "v100", "i10fg", "msl", "sp", "tcc",
        "tp", "sd", "tcwv", "ssrd", "cape", "swh"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(day, v):
    return np.ascontiguousarray(np.load(pathlib.Path(day) / f"{v}.npy"), np.float32)


def cpu():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return platform.processor() or platform.machine()


def content_hash(rows):
    # neve.build.build_month: everything that must match between two workers
    return sha(json.dumps(sorted((r["var"], r["tier"], r["date"], r["source_sha256"],
                                  r["encoded_sha256"], r["decoded_sha256"]) for r in rows)).encode())


def compare(a):
    from neve import backend, build, rust_encode
    date = json.loads((pathlib.Path(a.day) / "meta.json").read_text()).get("date", "?") \
        if (pathlib.Path(a.day) / "meta.json").exists() else "?"
    backend.set_backend("numba"); backend.set_encoder("numba")
    nth = os.cpu_count()
    rows_py, rows_rs, out = [], [], []
    n_blobs = n_same = 0
    T = dict(py=0.0, rs1=0.0, rs1nv=0.0, rsN=0.0)
    for v in a.vars:
        x = load(a.day, v)
        src = sha(x.astype("<f4").tobytes())
        t = time.perf_counter(); rp = build.encode_day(v, x, a.tiers); tp = time.perf_counter() - t
        t = time.perf_counter(); rr = rust_encode.encode_day(v, x, a.tiers, threads=1); tr = time.perf_counter() - t
        t = time.perf_counter(); rv = rust_encode.encode_day(v, x, a.tiers, threads=1, verify=False); tv = time.perf_counter() - t
        t = time.perf_counter(); rn = rust_encode.encode_day(v, x, a.tiers, threads=nth); tn = time.perf_counter() - t
        T["py"] += tp; T["rs1"] += tr; T["rs1nv"] += tv; T["rsN"] += tn
        for ti in a.tiers:
            p, r, q, u = rp[ti], rr[ti], rn[ti], rv[ti]
            same = [sha(b1) == sha(b2) == sha(b3) == sha(b4)
                    for b1, b2, b3, b4 in zip(p["blobs"], r["blobs"], q["blobs"], u["blobs"])]
            n_blobs += len(same); n_same += sum(same)
            ok = (all(same) and len(p["blobs"]) == len(r["blobs"]) == 256
                  and all(p[k] == r[k] == q[k] == u[k]
                          for k in ("encoded_sha256", "decoded_sha256", "max_err_over_eb", "bytes")))
            for rows, res in ((rows_py, p), (rows_rs, r)):
                rows.append(dict(var=v, tier=ti, date=date, source_sha256=src,
                                 encoded_sha256=res["encoded_sha256"], decoded_sha256=res["decoded_sha256"]))
            out.append(dict(var=v, tier=ti, identical=ok, blobs_identical=sum(same), bytes=p["bytes"],
                            encoded_sha256=p["encoded_sha256"], max_err_over_eb=p["max_err_over_eb"]))
            if not ok:
                print(f"  DIFFERENT: {v} tier {ti}: {sum(same)}/{len(same)} blobs equal", flush=True)
        print(f"{v:6s} python {tp:6.2f} s   rust 1 thread {tr:5.2f} s ({tp / tr:4.1f}x), "
              f"without verify {tv:5.2f} s ({tp / tv:4.1f}x)   rust {nth} threads {tn:5.2f} s ({tp / tn:4.1f}x)",
              flush=True)
    ch_py, ch_rs = content_hash(rows_py), content_hash(rows_rs)
    res = dict(date=date, cpu=cpu(), cores=nth, tiers=a.tiers, vars=a.vars, blobs=n_blobs,
               blobs_identical=n_same, all_identical=all(o["identical"] for o in out),
               content_sha256_python=ch_py, content_sha256_rust=ch_rs,
               seconds=dict(python_numba=T["py"], rust_1_thread=T["rs1"], rust_1_thread_no_verify=T["rs1nv"],
                            rust_all_threads=T["rsN"]),
               rows=out)
    print(f"blobs identical: {n_same}/{n_blobs}; content hash python {ch_py[:16]} rust {ch_rs[:16]} "
          f"{'EQUAL' if ch_py == ch_rs else 'DIFFERENT'}")
    print(f"total: python {T['py']:.1f} s, rust 1 thread {T['rs1']:.1f} s ({T['py'] / T['rs1']:.1f}x), "
          f"without verify {T['rs1nv']:.1f} s ({T['py'] / T['rs1nv']:.1f}x), "
          f"rust {nth} threads {T['rsN']:.1f} s ({T['py'] / T['rsN']:.1f}x)")
    return res


def _job(day, v, tiers):
    from neve import build
    x = load(day, v)
    t = time.perf_counter()
    r = build.encode_day(v, x, tiers)
    return v, time.perf_counter() - t, {t_: r[t_]["encoded_sha256"] for t_ in tiers}


def pool(a):
    import multiprocessing as mp
    os.environ["NEVE_ENCODER"] = a.encoder
    os.environ["NEVE_ENCODE_THREADS"] = "1"
    os.environ["NEVE_ENCODE_VERIFY"] = "0" if a.no_verify else "1"
    if a.encoder == "numba":
        os.environ["NEVE_BACKEND"] = "numba"
    workers = a.workers or os.cpu_count()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        # warm-up: start the workers and compile/load the numba kernels
        list(ex.map(_warm, range(workers)))
        t = time.perf_counter()
        res = list(ex.map(_job, [a.day] * len(a.vars), a.vars, [a.tiers] * len(a.vars)))
        wall = time.perf_counter() - t
    out = dict(encoder=a.encoder, verify=not a.no_verify, workers=workers, cpu=cpu(), tiers=a.tiers, vars=a.vars, wall_seconds=wall,
               job_seconds={v: s for v, s, _ in res}, encoded_sha256={v: h for v, _, h in res})
    print(f"{a.encoder}{'' if a.encoder == 'numba' or not a.no_verify else ' (no verify)'}: "
          f"{len(a.vars)} variables x tiers {a.tiers}, {workers} processes: {wall:.1f} s wall")
    return out


def _warm(_):
    from neve import build, safe, wetdry
    x = (280 + np.random.default_rng(0).random((24, 45, 90))).astype(np.float32)
    if os.environ.get("NEVE_ENCODER") != "rust":
        safe.compress(x, 0.1, "hier2"); wetdry.compress((x - 280) * 1e-3, 1e-4)
    time.sleep(0.5)
    return os.getpid()


def threads(a):
    from neve import rust_encode
    n = a.workers or os.cpu_count()
    out = dict(cpu=cpu(), threads=n, tiers=a.tiers, vars=a.vars)
    rust_encode.encode_day("t2m", load(a.day, "t2m"), [0], threads=n)        # warm-up
    for verify in (True, False):
        tot = 0.0
        for v in a.vars:
            x = load(a.day, v)
            t = time.perf_counter()
            rust_encode.encode_day(v, x, a.tiers, threads=n, verify=verify)
            tot += time.perf_counter() - t
        out["seconds_verify" if verify else "seconds_no_verify"] = tot
        print(f"rust, 1 process x {n} threads, verify={verify}: {tot:.1f} s for the day", flush=True)
    return out


def tiles(a):
    from neve import backend, build, pack, safe, wetdry
    from neve.tiers import TIERS
    import neve_rs
    backend.set_backend("numba")
    pick = [0, 37, 133, 200, 250]                  # polar, tropics, mid-latitudes
    out = []
    for v in a.vars:
        arr = load(a.day, v)
        lo, hi = build.limits(v)
        for ti in a.tiers:
            eb = TIERS[v][ti]
            tm = dict(py=0.0, rs=0.0, rsnv=0.0)
            for t in pick:
                (y0, y1), (x0, x1) = pack.TILES[t]
                x = np.ascontiguousarray(arr[:, y0:y1, x0:x1])
                if v in build.WETDRY:
                    fs = dict(py=lambda: wetdry.compress(x, eb, "hier2"),
                              rs=lambda: neve_rs.encode_wetdry(x, eb)[0],
                              rsnv=lambda: neve_rs.encode_wetdry(x, eb, verify=False)[0])
                else:
                    fs = dict(py=lambda: safe.compress(x, eb, "hier2", lo, hi),
                              rs=lambda: neve_rs.encode_safe(x, eb, "hier2", lo, hi)[0],
                              rsnv=lambda: neve_rs.encode_safe(x, eb, "hier2", lo, hi, verify=False)[0])
                got = {}
                for k, f in fs.items():
                    f()                                         # warm caches
                    s_ = time.perf_counter(); got[k] = f(); tm[k] += time.perf_counter() - s_
                assert got["py"] == got["rs"] == got["rsnv"], (v, ti, t)
            n = len(pick)
            row = dict(var=v, tier=ti, python_ms=1e3 * tm["py"] / n, rust_ms=1e3 * tm["rs"] / n,
                       rust_no_verify_ms=1e3 * tm["rsnv"] / n)
            out.append(row)
            print(f"{v:6s} tier {ti}: python {row['python_ms']:6.2f} ms/tile  rust {row['rust_ms']:6.2f} "
                  f"({tm['py'] / tm['rs']:4.1f}x)  without verify {row['rust_no_verify_ms']:6.2f} "
                  f"({tm['py'] / tm['rsnv']:4.1f}x)", flush=True)
    return dict(cpu=cpu(), rows=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compare", "pool", "tiles", "threads"])
    ap.add_argument("day")
    ap.add_argument("--vars", default=",".join(VARS))
    ap.add_argument("--tiers", default="0,1,2,3,4")
    ap.add_argument("--encoder", default="rust", choices=["numba", "rust"])
    ap.add_argument("--workers", type=int)
    ap.add_argument("--no-verify", action="store_true", help="pool, rust: NEVE_ENCODE_VERIFY=0")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.vars = a.vars.split(",")
    a.tiers = [int(t) for t in a.tiers.split(",")]
    res = dict(compare=compare, pool=pool, tiles=tiles, threads=threads)[a.mode](a)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
