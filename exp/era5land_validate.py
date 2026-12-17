"""ERA5-Land: check a stratified sample of the published dataset against its source,
and encode the same days again with the code in this tree.

For every sampled variable-day (a variable, one UTC day, the whole globe, 24 hours):

  1. the 24 hours are read from ECMWF's ARCO store (the source the files were built from),
  2. the same day is read from each published profile on Hugging Face (only that day's
     chunks of the month file) and compared with the source: missing-value mask, error
     against the stated bound at every point, limits, dry and wet points, and for the
     total-corrected variables (rain, snowfall) the day's global total, area-weighted
     and as a plain sum over grid points (the sum the encoder keeps per chunk), the
     amount displaced between 10 degree latitude bands, and the number of chunks whose
     total is off by more than the encoder's tolerance,
  3. the day is encoded again with this tree's encoder, with the settings the builder
     uses, and compared with the published chunks: same decoded values, same chunk
     lengths, and the same checks as in 2 where they differ. With an encoder that takes
     `mass_retries`, total-corrected variables are also encoded with `mass_retries=0`,
     which must reproduce the published values: what then differs is the retry alone.

Only variables that ARCO holds are sampled (20 of the 30; the other 10 come from CDS
month requests). The sample is drawn once from the list of published files and kept in
OUT/sample.csv, so later runs and shards use the same days while the dataset grows.
A variable-day with an error (a failed request) is logged in OUT/errors and is not marked
done: running again retries it. Reading ARCO needs a free CDS API token (CDSAPI_KEY or
~/.cdsapirc); the published files are read without a token.

usage:
  python exp/era5land_validate.py list OUT [--share 0.01]
  python exp/era5land_validate.py run OUT [--workers N] [--threads T] [--shard I/N]
                                          [--vars a,b] [--limit K] [--reencode all|mass|none]
  python exp/era5land_validate.py summary OUT
"""
import argparse, csv, datetime as dt, inspect, json, os, pathlib, re, subprocess, sys, tempfile, time
import traceback, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

REPO = "pgodlews/neve-era5-land"
HUB = f"https://huggingface.co/datasets/{REPO}/resolve/main"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true&limit=1000"
SEASONS = ((12, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
MASS_RTOL, MASS_NOISE = 1e-4, 0.5          # the encoder's tolerance for a chunk total
FIELDS = ["date", "var", "profile", "eb", "error", "code", "n_values", "mask_diff",
          "max_over_eb", "n_over", "rmse", "bias", "below_lo", "above_hi",
          "n_dry", "dry_to_wet", "wet_to_dry",
          "total_src", "total_rel", "total_grid_rel", "band_abs_rel", "chunks_wet", "chunks_off", "day_bytes",
          "re_same", "re_chunks_diff", "re_day_bytes", "re_max_over_eb", "re_n_over",
          "re_mask_diff", "re_dry_to_wet", "re_wet_to_dry", "re_total_rel", "re_chunks_off",
          "old_same", "t_src", "t_pub", "t_enc"]


# ---- what is published, and the sample

def published():
    """{var: {"YYYY-MM": [profiles]}} from the dataset's file list (no token needed)."""
    out, url = {}, TREE
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}),
                                    timeout=120) as r:
            rows = json.load(r)
            link = r.headers.get("Link", "")
        for e in rows:
            m = re.match(r"(compact|standard|fine)/([^/]+)/\2_(\d{4}-\d{2})\.nvpk$", e["path"])
            if e["type"] == "file" and m:
                out.setdefault(m.group(2), {}).setdefault(m.group(3), []).append(m.group(1))
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def stratified_sample(pub, share=0.01, seed=2026):
    """Every ARCO variable x decade x season (DJF, MAM, JJA, SON) gets round(share x its
    published days) days, at least one, drawn without replacement with PCG64(seed).
    Returns [(date, var, [profiles])] sorted by date, then variable."""
    from neve import era5land_ingest as ing
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for v in sorted(set(pub) & set(ing.ARCO_GROUPS)):
        days = []
        for ym in sorted(pub[v]):
            m0 = np.datetime64(ym)
            days.append(np.arange(m0.astype("datetime64[D]"), (m0 + np.timedelta64(1, "M")).astype("datetime64[D]")))
        days = np.concatenate(days)
        yr = days.astype("datetime64[Y]").astype(int) + 1970
        mo = days.astype("datetime64[M]").astype(int) % 12 + 1
        for dec in sorted(set(yr // 10)):
            for s in SEASONS:
                pool = days[(yr // 10 == dec) & np.isin(mo, s)]
                if len(pool):
                    k = max(1, round(share * len(pool)))
                    out += [(str(d), v, sorted(pub[v][str(d)[:7]])) for d in rng.choice(pool, k, replace=False)]
    return sorted(out)


def load_sample(out, share=None, seed=2026):
    f = out / "sample.csv"
    if not f.exists():
        out.mkdir(parents=True, exist_ok=True)
        pub = published()
        (out / "published.json").write_text(json.dumps(pub, sort_keys=True))
        rows = stratified_sample(pub, share or 0.01, seed)
        with open(f.with_suffix(".tmp"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["date", "var", "profiles"])
            w.writerows([d, v, "+".join(p)] for d, v, p in rows)
        os.replace(f.with_suffix(".tmp"), f)
    with open(f) as fh:
        return [(r["date"], r["var"], r["profiles"].split("+")) for r in csv.DictReader(fh)]


def code_version():
    here = pathlib.Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(["git", "-C", str(here), "describe", "--always", "--dirty"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        f = here / "CODE_VERSION"
        return f.read_text().strip() if f.exists() else "unknown"


def cdn_url(url, tries=8):
    """The address a Hub file redirects to. The Hub allows 3,000 resolves per 5 minutes
    from one address without a token and a day read is several hundred range requests, so
    the file is resolved once and the ranges are read from the address it points to."""
    import requests
    for k in range(tries):
        r = requests.get(url, allow_redirects=False, headers={"Range": "bytes=0-0"}, timeout=60)
        if r.status_code in (301, 302, 303, 307, 308):
            loc = requests.compat.urljoin(url, r.headers["Location"])
            if requests.compat.urlparse(loc).netloc == requests.compat.urlparse(url).netloc:
                url = loc                                   # main -> commit: resolve again
                continue
            return loc
        if r.status_code in (200, 206):
            return url
        if r.status_code == 429 or r.status_code >= 500:
            m = re.search(r"t=(\d+)", r.headers.get("ratelimit", ""))
            time.sleep(min(310, int(m.group(1)) + 2) if m else 15 * (k + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"could not resolve {url}")


# ---- the checks

def _blocks(a, cy, cx):
    """Sum a (Y, X) array over cy x cx chunks."""
    return np.add.reduceat(np.add.reduceat(a, np.arange(0, a.shape[0], cy), 0), np.arange(0, a.shape[1], cx), 1)


def compare(x, y, eb, spec, chunks, prefix=""):
    """`y` (decoded) against `x` (source), hour by hour so no float64 copy of the day is made."""
    lo, hi = float(spec["lo"]), float(spec["hi"])
    zero = bool(spec.get("exact_zero", False))
    mass = zero and bool(spec.get("mass_correct", False))
    n = mask_diff = n_over = below = above = n_dry = d2w = w2d = 0
    amax = se = sq = 0.0
    if mass:
        sx = np.zeros(x.shape[1:], np.float64); sy = np.zeros_like(sx); nw = np.zeros_like(sx)
    for h in range(x.shape[0]):
        xd, yd = x[h].astype(np.float64), y[h].astype(np.float64)
        m = np.isfinite(xd)
        mask_diff += int((m != np.isfinite(yd)).sum())
        m &= np.isfinite(yd)
        e = (yd - xd)[m]
        a = np.abs(e)
        if a.size:
            n += a.size; amax = max(amax, float(a.max())); n_over += int((a > eb).sum())
            se += float(e.sum()); sq += float((e * e).sum())
        ym = yd[m]
        below += int((ym < lo).sum()); above += int((ym > hi).sum())
        if zero:
            xm = xd[m]
            dry = xm <= 0
            n_dry += int(dry.sum()); d2w += int((ym[dry] != 0).sum()); w2d += int((ym[~dry] == 0).sum())
        if mass:
            wet = m & (xd > 0)
            sx += np.where(wet, xd, 0.0); sy += np.where(wet, yd, 0.0); nw += wet
    r = {"n_values": n, "mask_diff": mask_diff, "max_over_eb": amax / eb, "n_over": n_over,
         "rmse": (sq / n) ** 0.5 if n else 0.0, "bias": se / n if n else 0.0,
         "below_lo": below, "above_hi": above}
    if zero:
        r.update(n_dry=n_dry, dry_to_wet=d2w, wet_to_dry=w2d)
    if mass:
        w = np.cos(np.deg2rad(np.linspace(90, -90, x.shape[1])))[:, None]
        tx, ty = float((sx * w).sum()), float((sy * w).sum())
        cx_, cy_, cn = _blocks(sx, *chunks[1:]), _blocks(sy, *chunks[1:]), _blocks(nw, *chunks[1:])
        tol = np.maximum(MASS_RTOL * np.abs(cx_), MASS_NOISE * eb * np.sqrt(cn))
        gx, gy = float(sx.sum()), float(sy.sum())                 # grid-point sums, no weights
        bx = np.add.reduceat(sx.sum(1), np.arange(0, sx.shape[0], 100))   # 10 degree latitude bands
        by = np.add.reduceat(sy.sum(1), np.arange(0, sx.shape[0], 100))
        r.update(total_src=tx, total_rel=(ty - tx) / tx if tx else 0.0,
                 total_grid_rel=(gy - gx) / gx if gx else 0.0,
                 band_abs_rel=float(np.abs(by - bx).sum() / gx) if gx else 0.0,
                 chunks_wet=int((cn > 0).sum()), chunks_off=int(((np.abs(cy_ - cx_) > tol) & (cn > 0)).sum()))
    if prefix:
        keep = ("max_over_eb", "n_over", "mask_diff", "dry_to_wet", "wet_to_dry", "total_rel", "chunks_off")
        return {prefix + k: v for k, v in r.items() if k in keep}
    return r


def _lengths(pk, it):
    ix = pk.index[it]
    names = [n for n in ix.dtype.names if n.endswith("length")]
    return np.stack([ix[n] for n in names]).astype(np.int64)


def _encode_day(x, var, prof, tmp, threads, **kw):
    from neve import cloudpack, era5land
    era5land.pack_era5land(tmp, x, var, profile=prof, chunks=era5land.DEFAULT_CHUNKS, order="spatial-major",
                           progressive=era5land.DEFAULT_PROGRESSIVE, deaccumulate=False, threads=threads, **kw)
    with cloudpack.CloudPack(tmp) as pk:
        return pk.read(slice(None)), _lengths(pk, 0)


_SRC = None


def pair_job(date, var, profiles, out, threads, reencode, code):
    """One variable-day: all its published profiles. Writes OUT/rows/<date>_<var>.csv."""
    global _SRC
    from neve import backend, cloudpack, era5land, era5land_ingest as ing
    try:
        backend.set_encoder("rust")
    except Exception:
        pass
    if _SRC is None:
        _SRC = ing.ECMWFArcoSource(dl_threads=16)
    short, spec = era5land.resolve_var(var)
    day = dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc)
    it = day.day - 1
    t = time.perf_counter()
    x = _SRC.load_hours(short, day, 24)
    t_src = time.perf_counter() - t
    mass = bool(spec.get("exact_zero")) and bool(spec.get("mass_correct"))
    retry = "mass_retries" in inspect.signature(era5land.pack_era5land).parameters
    rows = []
    for prof in profiles:
        eb = float(spec["eb"][prof])
        r = dict(date=date, var=short, profile=prof, eb=eb, error="", code=code, t_src=round(t_src, 1))
        try:
            t = time.perf_counter()
            with cloudpack.CloudPack(cdn_url(f"{HUB}/{prof}/{short}/{short}_{date[:7]}.nvpk")) as pk:
                if tuple(pk.shape[1:]) != x.shape[1:] or pk.shape[0] % 24 or it >= pk.shape[0] // 24:
                    raise ValueError(f"published shape {pk.shape}")
                if pk.bound.get("mode", "abs") != "abs" or abs(float(pk.bound["eb"]) - eb) > 1e-12 * eb:
                    raise ValueError(f"published bound {pk.bound}, expected {eb}")
                chunks = tuple(pk.chunks)
                y = pk.read(slice(24 * it, 24 * it + 24))
                plen = _lengths(pk, it)
            r["t_pub"] = round(time.perf_counter() - t, 1)
            r["day_bytes"] = int(plen.sum())
            r.update(compare(x, y, eb, spec, chunks))
            if reencode == "all" or (reencode == "mass" and mass):
                t = time.perf_counter()
                with tempfile.TemporaryDirectory(dir=out / "tmp") as d:
                    z, zlen = _encode_day(x, short, prof, pathlib.Path(d) / "new.nvpk", threads)
                    r["re_same"] = int(np.array_equal(z, y, equal_nan=True))
                    r["re_chunks_diff"] = int((zlen != plen).any(0).sum())
                    r["re_day_bytes"] = int(zlen.sum())
                    if not r["re_same"]:
                        r.update(compare(x, z, eb, spec, chunks, prefix="re_"))
                    del z
                    if mass and retry:
                        o, olen = _encode_day(x, short, prof, pathlib.Path(d) / "old.nvpk", threads, mass_retries=0)
                        r["old_same"] = int(np.array_equal(o, y, equal_nan=True) and (olen == plen).all())
                        del o
                r["t_enc"] = round(time.perf_counter() - t, 1)
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"[:300]
            traceback.print_exc()
        rows.append(r)
    bad = [r for r in rows if r["error"]]
    if bad:
        with open(out / "errors" / f"{date}_{short}.txt", "a") as fh:
            fh.writelines(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {r['profile']}: {r['error']}\n" for r in bad)
        return len(bad)
    f = out / "rows" / f"{date}_{short}.csv"
    with open(f.with_suffix(".tmp"), "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
    os.replace(f.with_suffix(".tmp"), f)
    return sum(1 for r in rows if r["error"])


# ---- summary

def read_rows(out):
    rows = []
    for f in sorted((out / "rows").glob("*.csv")):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    return rows


def summary(out):
    rows = read_rows(out)
    ok = [r for r in rows if not r["error"]]
    num = lambda r, k: float(r[k]) if r.get(k) not in ("", None) else 0.0
    L = [f"# ERA5-Land sample check\n",
         f"{len({(r['date'], r['var']) for r in rows})} variable-days, {len(rows)} published day-profiles, "
         f"{len(rows) - len(ok)} with an error. Code: {', '.join(sorted({r['code'] for r in rows}))}.\n",
         "## Published files against the source\n",
         "| Variable | Profile | Days | Worst error / bound | Points over the bound | Mask differences | "
         "Outside limits | Dry made wet | Wet made dry |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    keys = sorted({(r["var"], r["profile"]) for r in ok}, key=lambda k: (k[0], ("compact", "standard", "fine").index(k[1])))
    for v, p in keys:
        g = [r for r in ok if (r["var"], r["profile"]) == (v, p)]
        L.append(f"| {v} | {p} | {len(g)} | {max(num(r, 'max_over_eb') for r in g):.6f} | "
                 f"{sum(int(num(r, 'n_over')) for r in g)} | {sum(int(num(r, 'mask_diff')) for r in g)} | "
                 f"{sum(int(num(r, 'below_lo') + num(r, 'above_hi')) for r in g)} | "
                 f"{sum(int(num(r, 'dry_to_wet')) for r in g)} | {sum(int(num(r, 'wet_to_dry')) for r in g)} |")
    re_ = [r for r in ok if r.get("re_same") not in ("", None)]
    if re_:
        L += ["\n## Encoded again with this code\n",
              "| Variable | Profile | Days | Days with the same values | Chunks changed | Bytes, published | "
              "Bytes, new | Change | Worst error / bound, new |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for v, p in keys:
            g = [r for r in re_ if (r["var"], r["profile"]) == (v, p)]
            if not g:
                continue
            b0, b1 = sum(num(r, "day_bytes") for r in g), sum(num(r, "re_day_bytes") for r in g)
            changed = [num(r, "re_max_over_eb") for r in g if r["re_same"] == "0"]
            worst = f"{max(changed):.6f}" if changed else "as published"
            L.append(f"| {v} | {p} | {len(g)} | {sum(r['re_same'] == '1' for r in g)} | "
                     f"{sum(int(num(r, 're_chunks_diff')) for r in g)} | {b0 / 1e6:.1f} MB | {b1 / 1e6:.1f} MB | "
                     f"{100 * (b1 / b0 - 1):+.2f} % | {worst} |")
    tot = [r for r in ok if r.get("total_src") not in ("", None)]
    if tot:
        L += ["\n## Totals of the total-corrected variables\n",
              "Per day, decoded against source. Area-weighted: the global total with cos(latitude) weights. "
              "Grid sum: the plain sum over grid points, which the encoder keeps per chunk. Bands: the sum over "
              "10 degree latitude bands of the absolute difference of their grid sums, as a share of the global "
              "sum (how much is displaced north or south). New: the same day encoded with this code.\n",
              "| Variable | Profile | Days | Area-weighted: mean | worst | Grid sum: mean | Bands: mean | Chunks off | "
              "New, area-weighted: mean | worst | Chunks off | mass_retries=0 gives the published values |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for v, p in keys:
            g = [r for r in tot if (r["var"], r["profile"]) == (v, p)]
            if not g:
                continue
            a = np.array([num(r, "total_rel") for r in g]) * 100
            new = lambda r, k: num(r, "re_" + k) if r.get("re_same") == "0" else num(r, k)
            b = np.array([new(r, "total_rel") for r in g]) * 100
            cw = sum(int(num(r, "chunks_wet")) for r in g)
            olds = [r["old_same"] for r in g if r.get("old_same") not in ("", None)]
            has = [r for r in g if r.get("total_grid_rel") not in ("", None)]
            grid = f"{100 * np.mean([num(r, 'total_grid_rel') for r in has]):+.4f} %" if has else "n/a"
            band = f"{100 * np.mean([num(r, 'band_abs_rel') for r in has]):.3f} %" if has else "n/a"
            L.append(f"| {v} | {p} | {len(g)} | {a.mean():+.4f} % | {a[np.abs(a).argmax()]:+.4f} % | {grid} | {band} | "
                     f"{sum(int(num(r, 'chunks_off')) for r in g)} of {cw} | {b.mean():+.4f} % | "
                     f"{b[np.abs(b).argmax()]:+.4f} % | {sum(int(new(r, 'chunks_off')) for r in g)} | "
                     f"{str(olds.count('1')) + ' of ' + str(len(olds)) if olds else 'n/a'} |")
    bad = [r for r in rows if r["error"]]
    if bad:
        L += ["\n## Errors\n"] + [f"- {r['date']} {r['var']} {r['profile']}: {r['error']}" for r in bad[:50]]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    with open(out / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "summary"])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--share", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shard", default="0/1", help="I/N: every N-th pair starting at I")
    ap.add_argument("--vars", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reencode", choices=["all", "mass", "none"], default="all")
    a = ap.parse_args()
    if a.cmd == "summary":
        return summary(a.out)
    pairs = load_sample(a.out, a.share)
    if a.cmd == "list":
        by = {}
        for d, v, p in pairs:
            by[v] = by.get(v, 0) + 1
        print(len(pairs), "variable-days,", sum(len(p) for _, _, p in pairs), "day-profiles;", by)
        return
    i, n = map(int, a.shard.split("/"))
    todo = [(k, p) for k, p in enumerate(pairs) if k % n == i]
    if a.vars:
        todo = [(k, p) for k, p in todo if p[1] in set(a.vars.split(","))]
    (a.out / "rows").mkdir(parents=True, exist_ok=True); (a.out / "tmp").mkdir(exist_ok=True); (a.out / "errors").mkdir(exist_ok=True)
    todo = [p for _, p in todo if not (a.out / "rows" / f"{p[0]}_{p[1]}.csv").exists()]
    if a.limit:
        todo = todo[:a.limit]
    code = code_version()
    print(f"{len(pairs)} pairs in the sample, shard {a.shard}: {len(todo)} to do, code {code}", flush=True)
    t0, done, errs = time.time(), 0, 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(pair_job, d, v, p, a.out, a.threads, a.reencode, code): (d, v) for d, v, p in todo}
        for f in as_completed(futs):
            done += 1
            try:
                errs += f.result()
            except Exception as e:
                errs += 1
                print(f"FAILED {futs[f]}: {type(e).__name__}: {e}", flush=True)
            if done % 10 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"{done}/{len(todo)} done, {errs} errors, {el / 60:.0f} min, "
                      f"about {el / done * (len(todo) - done) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
