"""Build one month: fetch every day from ARCO-ERA5, encode each variable and tier
tile by tile through safe.py, decode and verify every tile, hash everything, and
write month packs plus a provenance manifest.

usage: python -m neve.build YYYY-MM OUT_DIR [--tiers 2] [--vars t2m,u10] [--days N]
                             [--workers N] [--label NAME]

OUT_DIR gets the same layout as the published dataset:
    tier<k>/<var>/<YYYY>/<YYYY-MM>.e5c
    manifests/<YYYY>/<YYYY-MM>.json   (an add-on pass: <YYYY-MM>.<group>.json)
"""
import argparse, calendar, datetime as dt, hashlib, json, os, pathlib, platform, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

from . import pack
from .tiers import TIERS, NONNEG, UNIT_INTERVAL

STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO = {
    "t2m": "2m_temperature", "d2m": "2m_dewpoint_temperature", "skt": "skin_temperature",
    "sst": "sea_surface_temperature", "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind", "u100": "100m_u_component_of_wind",
    "v100": "100m_v_component_of_wind", "i10fg": "instantaneous_10m_wind_gust",
    "msl": "mean_sea_level_pressure", "sp": "surface_pressure", "tcc": "total_cloud_cover",
    "tp": "total_precipitation", "sd": "snow_depth", "tcwv": "total_column_water_vapour",
    "ssrd": "surface_solar_radiation_downwards",
    "cape": "convective_available_potential_energy",
    "swh": "significant_height_of_combined_wind_waves_and_swell",
}
FORMAT = "e5cm-4"
CODEC = "hier2"
# Rain goes through wetdry.py: wet/dry map + per-tile mass correction (README, "Rain
# totals"): exact rain occurrence and global totals within 0.02 % at tier 2.
WETDRY = {"tp"}


def codec_for(var):
    return f"wetdry+{CODEC}" if var in WETDRY else CODEC


def sha(b):
    return hashlib.sha256(b).hexdigest()


def limits(var):
    return (0.0 if var in NONNEG else -np.inf), (1.0 if var in UNIT_INTERVAL else np.inf)


def code_commit():
    here = pathlib.Path(__file__).resolve().parents[2]
    f = here / "VERSION"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def encode_day(var, x, tiers):
    """x: (24, 721, 1440) float32. Encode every tile at every tier, decode, verify.
    Returns {tier: dict(blobs, encoded_sha256, decoded_sha256, max_err_over_eb, bytes)}."""
    from . import safe, wetdry
    lo, hi = limits(var)
    out = {}
    nan = np.isnan(x)
    for ti in tiers:
        eb = TIERS[var][ti]
        blobs, dec = [], np.empty_like(x)
        for (y0, y1), (x0, x1) in pack.TILES:
            t = np.ascontiguousarray(x[:, y0:y1, x0:x1])
            if var in WETDRY:
                b, y = wetdry.compress(t, eb, CODEC, return_decoded=True)
            else:
                b, y = safe.compress(t, eb, CODEC, lo, hi, return_decoded=True)   # y = decompress(b)
            dec[:, y0:y1, x0:x1] = y
            blobs.append(b)
        if not np.array_equal(np.isnan(dec), nan):
            raise RuntimeError(f"{var} tier {ti}: missing-value mask changed")
        m = ~nan
        err = np.abs(dec[m].astype(np.float64) - x[m].astype(np.float64))
        worst = float(err.max() / eb) if err.size else 0.0
        if worst > 1.0:
            raise RuntimeError(f"{var} tier {ti}: bound broken, worst {worst:.6f} x bound")
        out[ti] = dict(blobs=blobs, encoded_sha256=sha(b"".join(blobs)),
                       decoded_sha256=sha(np.ascontiguousarray(dec, "<f4").tobytes()),
                       max_err_over_eb=worst, bytes=sum(map(len, blobs)))
    return out


class Source:
    def __init__(self, store=STORE):
        import xarray as xr
        self.ds = xr.open_zarr(store, chunks=None, storage_options=dict(token="anon"))
        self.store = store
        self.final_until = np.datetime64(self.ds.attrs.get("valid_time_stop", "1900-01-01"))
        self.t5_until = np.datetime64(self.ds.attrs.get("valid_time_stop_era5t", "1900-01-01"))

    def day(self, var, date):
        t0 = np.datetime64(date, "h")
        sel = self.ds[ARCO[var]].sel(time=slice(t0, t0 + np.timedelta64(23, "h")))
        want = t0 + np.arange(24).astype("timedelta64[h]")
        got = sel["time"].values.astype("datetime64[h]")
        if got.shape != want.shape or (got != want).any():
            raise RuntimeError(f"{var} {date}: hours {got.tolist()} are not the 24 hours of the day")
        a = sel.values
        if a.shape != (24, pack.NY, pack.NX):
            raise RuntimeError(f"{var} {date}: got shape {a.shape}")
        return np.ascontiguousarray(a, np.float32)

    def product(self, date):
        d = np.datetime64(date)
        if d <= self.final_until:
            return "era5"
        if d <= self.t5_until:
            return "era5t"
        raise RuntimeError(f"{date} is not in the store yet (ERA5T until {self.t5_until})")


def build_month(month, out, tiers=(2,), vars_=None, days=None, workers=None, label="local",
                heartbeat=None, log=print):
    # month is "YYYY-MM", or "YYYY-MM.<group>" for an add-on pass (say, one more
    # variable later): same data files, its own manifest manifests/YYYY/YYYY-MM.<group>.json
    unit, month = month, month.split(".")[0]
    year, mon = map(int, month.split("-"))
    vars_ = list(vars_ or ARCO)
    # tiers: one list for every variable, or {var: [tiers]} (from publishing profiles)
    want = {v: tuple(int(t) for t in (tiers[v] if isinstance(tiers, dict) else tiers)) for v in vars_}
    n_days = days or calendar.monthrange(year, mon)[1]
    dates = [dt.date(year, mon, d).isoformat() for d in range(1, n_days + 1)]
    out = pathlib.Path(out)
    src = Source()
    blobs = {(v, t): [] for v in vars_ for t in want[v]}
    rows = []
    workers = workers or os.cpu_count()
    t_start = time.time()
    fetch_pool = ThreadPoolExecutor(6)

    def fetch(date):
        return date, {v: fetch_pool.submit(src.day, v, date) for v in vars_}

    import multiprocessing as mp
    # spawn: the parent holds network threads (ARCO reads); forking those is unsafe
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        nxt = fetch(dates[0])
        for i, date in enumerate(dates):
            date, futs = nxt
            data = {v: f.result() for v, f in futs.items()}
            if i + 1 < len(dates):
                nxt = fetch(dates[i + 1])       # prefetch while this day encodes
            prod = src.product(date)
            jobs = {v: pool.submit(encode_day, v, data[v], want[v]) for v in vars_}
            for v in vars_:
                res = jobs[v].result()
                src_sha = sha(data[v].astype("<f4").tobytes())
                for t in want[v]:
                    r = res[t]
                    blobs[(v, t)].append(r.pop("blobs"))
                    rows.append(dict(var=v, tier=t, eb=TIERS[v][t], date=date, product=prod,
                                     source_sha256=src_sha, **r))
            if heartbeat:
                heartbeat()
            log(f"{month}: {date} done ({prod}), {time.time() - t_start:.0f}s")
    fetch_pool.shutdown()

    files = []
    for (v, t), day_blobs in blobs.items():
        rel = pathlib.Path(f"tier{t}/{v}/{year:04d}/{month}.e5c")
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        lo, hi = limits(v)
        header = dict(format=FORMAT, var=v, arco_name=ARCO[v], tier=t, eb=TIERS[v][t], codec=codec_for(v),
                      month=month, dates=dates, lo=None if np.isinf(lo) else lo,
                      hi=None if np.isinf(hi) else hi, hours_per_day=24,
                      source="ARCO-ERA5 " + STORE,
                      licence="CC-BY-4.0; contains modified Copernicus Climate Change Service information")
        pack.write(p, header, day_blobs)
        files.append(dict(path=str(rel), sha256=sha(p.read_bytes()), bytes=p.stat().st_size))
    # content hash: everything that must match between two workers, nothing else
    core = sha(json.dumps(sorted((r["var"], r["tier"], r["date"], r["source_sha256"],
                                  r["encoded_sha256"], r["decoded_sha256"]) for r in rows)).encode())
    import numba
    manifest = dict(
        unit=unit, format=FORMAT, codec=CODEC, codecs={v: codec_for(v) for v in vars_},
        code_commit=code_commit(),
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        source=dict(store=STORE, final_until=str(src.final_until), era5t_until=str(src.t5_until)),
        worker=dict(label=label, machine=platform.machine(), python=platform.python_version(),
                    numpy=np.__version__, numba=numba.__version__),
        tiles=[pack.TY, pack.TX], content_sha256=core, files=files, days=rows,
        seconds=round(time.time() - t_start, 1))
    mp = out / f"manifests/{year:04d}/{unit}.json"
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=1))
    return manifest, mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("month"); ap.add_argument("out")
    ap.add_argument("--tiers", default="2"); ap.add_argument("--vars")
    ap.add_argument("--profiles", help="e.g. compact,standard,fine (overrides --tiers)")
    ap.add_argument("--days", type=int); ap.add_argument("--workers", type=int)
    ap.add_argument("--label", default="local")
    a = ap.parse_args()
    from .tiers import profile_tiers
    tiers = profile_tiers(a.profiles.split(",")) if a.profiles else [int(t) for t in a.tiers.split(",")]
    m, p = build_month(a.month, a.out, tiers,
                       a.vars.split(",") if a.vars else None, a.days, a.workers, a.label)
    tot = sum(f["bytes"] for f in m["files"])
    print(f"wrote {p}: {len(m['files'])} files, {tot / 1e6:.1f} MB, {m['seconds']} s, content {m['content_sha256'][:12]}")


if __name__ == "__main__":
    main()
