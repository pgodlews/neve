"""The numbers behind the MCP tools, independent of MCP: coverage, point time series,
fields, frames for animations, storm tracks and climatologies.

Everything reads through neve.open_dataset (eager, box only), month by month so a
long request never holds more than one month in memory. `root` reads a local Névé
tree instead of Hugging Face (the tests use it).
"""
import datetime as dt
import hashlib
import json
import os
import pathlib
import time

import threading

import numpy as np

import neve
from .. import dataset, pack
from ..build import ARCO
from ..products import PROVISIONAL
from ..tiers import PROFILES, TIERS, UNITS

REPO = dataset.REPO

# Derived: wind speed from its two components. |speed error| <= |vector error|
# <= sqrt(2) * component bound (triangle inequality).
DERIVED = {"ws10": ("u10", "v10", "10 m wind speed"),
           "ws100": ("u100", "v100", "100 m wind speed")}

# How values are shown (plots, summaries): (unit label, scale, offset); data stay in
# the native unit (K, Pa, J/m2 per hour, ...).
DISPLAY = {
    "K": ("°C", 1.0, -273.15),
    "Pa": ("hPa", 0.01, 0.0),
    "J/m2 per hour": ("W/m²", 1 / 3600, 0.0),
}

LIMITS = (
    "Values are ERA5 reanalysis (0.25°, hourly) within the stated error bound, not "
    "observations. At 0.25° ERA5 under-resolves small intense features: hurricane cores "
    "(minimum pressure too high, peak wind too low), and it cannot show tornadoes or "
    "single thunderstorms. ERA5 SST is a daily analysis: hourly steps barely change. "
    "Not every variable, profile and month may be published yet: list_coverage says what "
    "is, and a call for months that are not published fails before downloading anything. "
    "Recent months (after final ERA5, about 2-3 months behind) exist only as provisional "
    "ERA5T, read with provisional=true and labelled as such in the result. "
    "Box means are area-weighted (cos latitude)."
)


# ---------------------------------------------------------------- cancellation
# The server runs one call at a time; the call holding its lock sets `_active` to its
# cancel event. Long reads call checkpoint() between months, so a cancelled call stops
# there and releases the lock.

class Cancelled(Exception):
    pass


_active = None


def checkpoint():
    ev = _active
    if ev is not None and ev.is_set():
        raise Cancelled("the call was cancelled")


def short_name(var):
    v = var.strip()
    if v in DERIVED or v in ARCO:
        return v
    for s, long in ARCO.items():
        if v == long:
            return s
    aliases = {"wind10": "ws10", "wind100": "ws100", "wind_speed_100m": "ws100", "wind_speed_10m": "ws10"}
    if v in aliases:
        return aliases[v]
    raise ValueError(f"unknown variable {var!r}; use one of {sorted(ARCO) + sorted(DERIVED)}")


def root_url(root=None):
    """The tree the tools read: a local Névé folder / fsspec URL, or the Hugging Face dataset."""
    return str(root).rstrip("/") if root else f"hf://datasets/{REPO}"


def available(root=None, provisional=False):
    """{(tier, var)} whose folder exists in the published tree (directory listings,
    cached for dataset.LISTING_TTL seconds); provisional: also the era5t/ copy's."""
    out = set()
    for base in [root_url(root)] + ([f"{root_url(root)}/{PROVISIONAL}"] if provisional else []):
        top = dataset.listdir(base)
        for t in sorted({t for sel in PROFILES.values() for t in sel.values()}):
            if f"tier{t}" in top:
                out |= {(t, v) for v in dataset.listdir(f"{base}/tier{t}") if v in TIERS}
    return out


def check_profile(profile):
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)} "
                         "(list_coverage says which are published)")


def check_published(var, profile, root=None, provisional=False):
    """Refuse a variable (or a component of a derived one) whose files for this profile
    are not in the published tree. Months are checked by check_months."""
    check_profile(profile)
    have = available(root, provisional)
    missing = [v for v in components(var) if (PROFILES[profile][v], v) not in have]
    if missing:
        v = missing[0]
        others = sorted(p for p in PROFILES if (PROFILES[p][v], v) in have)
        raise ValueError(f"{v} ({ARCO[v]}) is not published yet in the {profile!r} profile"
                         + (f" (it is in: {', '.join(others)})" if others else "")
                         + "; list_coverage shows what is published")


def check_months(var, profile, months, root=None, provisional=False):
    """Raise before any download if a needed month is not published: months are
    'YYYY-MM' strings; one cached listing per (tier, variable, year). provisional: a
    month only in the provisional ERA5T copy (era5t/) counts. Returns the months that
    will be read from that copy."""
    base = root_url(root)
    t5 = set()
    for v in components(var):
        t = PROFILES[profile][v]
        miss = [m for m in sorted(set(months))
                if f"{m}.e5c" not in dataset.listdir(f"{base}/tier{t}/{v}/{m[:4]}")]
        only_t5 = [m for m in miss if f"{m}.e5c" in dataset.listdir(f"{base}/{PROVISIONAL}/tier{t}/{v}/{m[:4]}")]
        if provisional:
            t5 |= set(only_t5)
            miss = [m for m in miss if m not in only_t5]
        if miss:
            hint = (f"; {', '.join(month_ranges(only_t5)[:3])} exist as provisional ERA5T: pass "
                    "provisional=true to read them") if only_t5 and not provisional else ""
            raise ValueError(f"{v} ({profile} profile): {len(miss)} month(s) not published (yet): "
                             f"{', '.join(month_ranges(miss)[:6])}"
                             + (" ..." if len(month_ranges(miss)) > 6 else "")
                             + hint + "; list_coverage shows the published months. Nothing was downloaded.")
    return sorted(t5)


def components(var):
    return DERIVED[var][:2] if var in DERIVED else (var,)


def units(var):
    return "m/s" if var in DERIVED else UNITS[var]


def long_name(var):
    return DERIVED[var][2] if var in DERIVED else ARCO[var].replace("_", " ")


def bound(var, profile):
    """Absolute error bound of each value, native units."""
    if var in DERIVED:
        u, v, _ = DERIVED[var]
        return float(np.hypot(TIERS[u][PROFILES[profile][u]], TIERS[v][PROFILES[profile][v]]))
    return float(TIERS[var][PROFILES[profile][var]])


def display(var):
    """(unit label, function native -> display, bound scale)."""
    lab, sc, off = DISPLAY.get(units(var), (units(var), 1.0, 0.0))
    return lab, (lambda a: np.asarray(a) * sc + off), sc


# ---------------------------------------------------------------- geometry

def parse_bbox(bbox):
    """[west, south, east, north] in degrees (longitude -180..180 or 0..360; west > east
    crosses the antimeridian; east - west >= 360, e.g. [-180, s, 180, n], is the whole
    circle). Returns (south, north, west, east) with east = west + the eastward span
    (0 < span <= 360), so east may exceed 180 or 360: the span is never lost."""
    if bbox is None or len(bbox) != 4:
        raise ValueError("bbox is [west, south, east, north] in degrees, e.g. [-98, 18, -80, 32]")
    try:
        w, s, e, n = (float(x) for x in bbox)
    except (TypeError, ValueError):
        raise ValueError(f"bbox {bbox} must be four numbers [west, south, east, north]") from None
    if not all(np.isfinite([w, s, e, n])):
        raise ValueError(f"bbox {bbox} has a value that is not a finite number")
    if not (-360 <= w <= 360 and -360 <= e <= 720):
        raise ValueError(f"bbox longitudes {w}, {e} are out of range: use -180..180 (or 0..360)")
    if not (-90 <= s < n <= 90):
        raise ValueError(f"bbox south {s} must be below north {n}, both within -90..90")
    if e - w >= 360:
        span = 360.0                                   # the whole circle
    else:
        span = (e - w) % 360
        if span == 0:
            raise ValueError(f"bbox west and east are both {w}: give a box at least 0.5° wide "
                             "(or [-180, south, 180, north] for the whole circle)")
    if span * (n - s) > 120 * 80:
        raise ValueError(f"bbox is {span:g}° x {n - s:g}°: keep it under about 120° x 80° "
                         "(a whole-globe hour is 256 tile-days)")
    return s, n, w, w + span


def box_lon(w, e):
    """(west, east) from parse_bbox -> the longitude interval to read, in plot order from
    west. The whole circle starts at the first grid longitude at or east of `west`."""
    if e - w >= 360:
        w0 = np.ceil(w * 4 - 1e-9) / 4
        return (w0, w0 + 359.75)
    return (w, e)


def box_points(lat, lon):
    """(rows, columns) of grid points in the box (lat (s, n), lon from box_lon)."""
    yi = np.flatnonzero((pack.LAT >= min(lat)) & (pack.LAT <= max(lat)))
    return len(yi), len(pack.lon_index(lon))


def tiles_touched(lat, lon):
    """Number of 16x16 tiles the box touches."""
    yi = np.flatnonzero((pack.LAT >= min(lat)) & (pack.LAT <= max(lat)))
    xi = pack.lon_index(lon)
    if not len(yi) or not len(xi):
        return 0
    ty = {k for k, (a, b) in enumerate(pack.YT) if np.any((yi >= a) & (yi < b))}
    tx = {k for k, (a, b) in enumerate(pack.XT) if np.any((xi >= a) & (xi < b))}
    return len(ty) * len(tx)


def area_mean(a, lats):
    """Area-weighted mean over the last two axes (lat, lon) of a field or a stack:
    weights cos(latitude), NaN (land, missing) left out. A scalar for a field."""
    a = np.asarray(a, np.float64)
    w = np.broadcast_to(np.cos(np.radians(np.asarray(lats, np.float64)))[:, None], a.shape[-2:])
    ok = np.isfinite(a)
    num = np.where(ok, a * w, 0.0).sum(axis=(-2, -1))
    den = np.where(ok, w, 0.0).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return float(m) if np.ndim(m) == 0 else m


def plot_lons(lons, west):
    """Grid longitudes (0..360) as continuous plot x starting at `west` (any convention)."""
    return west + (np.asarray(lons) - west) % 360


def nearest(lat, lon):
    """The grid point nearest to (lat, lon): (grid lat, grid lon 0..360)."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        raise ValueError(f"lat {lat!r} and lon {lon!r} must be numbers") from None
    if not (np.isfinite(lat) and np.isfinite(lon)):
        raise ValueError(f"lat {lat} and lon {lon} must be finite numbers")
    if not -90 <= lat <= 90:
        raise ValueError(f"latitude {lat} is outside -90..90")
    i = int(round((90 - lat) * 4))
    j = int(round((lon % 360) * 4)) % pack.NX
    return float(pack.LAT[i]), float(pack.LON[j])


def lon180(lon):
    return (lon + 180) % 360 - 180


# ---------------------------------------------------------------- time

def ts(x):
    """A time as a naive UTC Timestamp; a UTC offset is converted ('...T12:00+02:00' is 10 UTC)."""
    return dataset.utc(x)


def hour_range(start, end):
    """Inclusive hours as naive UTC Timestamps; a date-only end means the whole day
    ('YYYY-MM' the whole month, 'YYYY' the year). Offsets are converted to UTC; a mixture
    of times with and without an offset is refused."""
    return dataset._time_range(start, end)


def months_between(s, e):
    m, out = dt.date(s.year, s.month, 1), []
    while (m.year, m.month) <= (e.year, e.month):
        out.append(m)
        m = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return out


def step_times(s, e, step, hour=12, day_stride=1):
    """The hours to read for a step, as a list of (label, hours) groups.

    step: "hourly", "3h", "6h" (every N hours), "daily" (one hour a day, `hour` UTC),
    "daily_mean" (mean of the 24 hours), "monthly" (mean of every hour of every
    `day_stride`-th day of each month).
    """
    import pandas as pd
    step = str(step).strip()
    if not (isinstance(hour, (int, np.integer)) and 0 <= hour <= 23):
        raise ValueError(f"hour {hour!r} must be a whole hour 0..23 (UTC)")
    if not (isinstance(day_stride, (int, np.integer)) and day_stride >= 1):
        raise ValueError(f"day_stride {day_stride!r} must be a whole number >= 1")
    hours = pd.date_range(s, e, freq="h")
    if step == "hourly" or (step.endswith("h") and step[:-1].isdigit()):
        k = 1 if step == "hourly" else int(step[:-1])
        if k < 1:
            raise ValueError(f"step {step!r}: use 1h or more")
        return [(t, [t]) for t in hours[::k]]
    days = pd.date_range(s.normalize(), e.normalize(), freq="D")
    if step == "daily":
        out = [d + pd.Timedelta(hours=hour) for d in days]
        return [(t, [t]) for t in out if s <= t <= e]
    if step == "daily_mean":
        by_day = {}
        for h, d in zip(hours, hours.normalize()):          # one pass: linear in hours
            by_day.setdefault(d, []).append(h)
        return [(d, by_day.get(d, [])) for d in days]
    if step == "monthly":
        out = []
        for m in months_between(s, e):
            m0 = pd.Timestamp(m)
            m1 = m0 + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)
            sel = hours[(hours >= m0) & (hours <= m1)]
            sel = sel[((sel.day - 1) % max(1, day_stride)) == 0]
            if len(sel):
                out.append((m0, list(sel)))
        return out
    raise ValueError(f"step {step!r}: use hourly, 3h, 6h, daily, daily_mean or monthly")


# ---------------------------------------------------------------- reading

def _open(var, profile, times, lat, lon, root, provisional=False, seen=None):
    """One variable (or the components of a derived one) at the given hours, box only:
    (array (T, ny, nx) float32, times, lats, lons 0..360). provisional: read months not
    published as final ERA5 from the ERA5T copy; their hours are added to `seen` (a set)."""
    import warnings
    parts = []
    for v in components(var):
        with warnings.catch_warnings():
            # hours absent from the data are counted as missing by read_groups
            warnings.simplefilter("ignore", dataset.MissingTimesWarning)
            ds = neve.open_dataset("era5", profile=profile, variables=[v], times=times,
                                   lat=lat, lon=lon, root=root, lazy=False, provisional=provisional)
        if seen is not None and provisional:
            seen.update(pd_ts(t) for t in ds.time.values[ds["product"].values == "era5t"])
        parts.append(ds[ARCO[v]].values)
    a = parts[0] if len(parts) == 1 else np.hypot(parts[0], parts[1]).astype(np.float32)
    return a, ds.time.values, ds.latitude.values, ds.longitude.values


def group_months(groups):
    """{(year, month): [(group index, hour)]} for the hours in `groups`."""
    by_month = {}
    for g, (_, hours) in enumerate(groups):
        for h in hours:
            by_month.setdefault((h.year, h.month), []).append((g, h))
    return by_month


def pd_ts(t):
    import pandas as pd
    return pd.Timestamp(t)


def read_groups(var, profile, groups, lat, lon, root=None, reduce="mean", progress=None,
                provisional=False, seen=None):
    """Read `groups` (from step_times) month by month and reduce each group over time.
    Returns (stack (G, ny, nx) float32, labels, lats, lons). One-hour groups (hourly,
    3h, daily ...) are written straight into the float32 result; longer groups are
    reduced in float64 (mean, min or max). Stops at the next month if the call is cancelled.
    provisional / seen: as _open (hours read from provisional ERA5T go into `seen`)."""
    from concurrent.futures import ThreadPoolExecutor
    checkpoint()
    by_month = group_months(groups)
    months = sorted(by_month.items())
    G = len(groups)
    if reduce not in ("mean", "min", "max"):
        raise ValueError(f"reduce {reduce!r}: use mean, min or max")
    single = all(len(h) == 1 for _, h in groups)
    out = acc = cnt = lats = lons = None

    def fetch(item):
        checkpoint()
        hs = sorted({h for _, h in item[1]})
        if provisional:          # each month's provisional hours, merged in this thread below
            got = set()
            return _open(var, profile, hs, lat, lon, root, provisional=True, seen=got) + (got,)
        return _open(var, profile, hs, lat, lon, root) + (set(),)

    # Months are fetched up to READERS at a time (each opens its own files), reduced in order.
    ex = ThreadPoolExecutor(READERS)
    try:
        futures = [ex.submit(fetch, it) for it in months[:READERS]]
        for k, ((y, m), items) in enumerate(months):
            a, t, lats, lons, got = futures[k].result()
            futures[k] = None
            if seen is not None:
                seen |= got
            checkpoint()
            if k + READERS < len(months):
                futures.append(ex.submit(fetch, months[k + READERS]))
            pos = {np.datetime64(x, "ns"): i for i, x in enumerate(t)}
            if single:
                if out is None:
                    out = np.full((G,) + a.shape[1:], np.nan, np.float32)
                for g, h in items:
                    i = pos.get(np.datetime64(h.to_datetime64(), "ns"))
                    if i is not None:
                        out[g] = a[i]
            else:
                acc, cnt = _reduce_into(acc, cnt, a, pos, items, G, reduce)
            del a
            if progress:
                progress(k + 1, len(months))
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    labels = [label for label, _ in groups]
    if single:
        if out is None:
            raise ValueError("no hours to read")
        return out, labels, lats, lons
    if acc is None:
        raise ValueError("no hours to read")
    with np.errstate(invalid="ignore", divide="ignore"):
        res = acc / cnt if reduce == "mean" else acc
    return np.where(cnt > 0, res, np.nan).astype(np.float32), labels, lats, lons


READERS = 4


def _reduce_into(acc, cnt, a, pos, items, G, reduce):
    """Add month `a` (hour -> row in `pos`) into the running per-group sum, min or max, and count."""
    if acc is None:
        acc = np.zeros((G,) + a.shape[1:], np.float64)
        cnt = np.zeros((G,) + a.shape[1:], np.int32)
        if reduce == "max":
            acc[:] = -np.inf
        elif reduce == "min":
            acc[:] = np.inf
    for g, h in items:
        i = pos.get(np.datetime64(h.to_datetime64(), "ns"))
        if i is None:
            continue
        x = a[i]
        ok = np.isfinite(x)
        if reduce == "max":
            acc[g] = np.where(ok, np.maximum(acc[g], np.where(ok, x, -np.inf)), acc[g])
        elif reduce == "min":
            acc[g] = np.where(ok, np.minimum(acc[g], np.where(ok, x, np.inf)), acc[g])
        else:
            acc[g] += np.where(ok, x, 0)
        cnt[g] += ok
    return acc, cnt


# ---------------------------------------------------------------- limits
# Every tool estimates its cost before reading (estimate) and refuses a request over
# these caps (enforce). Override with NEVE_MCP_MAX_TILE_DAYS, NEVE_MCP_MAX_MB,
# NEVE_MCP_MAX_MEMORY_MB and NEVE_MCP_MAX_FRAMES.
LIMIT_DEFAULTS = {"tile_days": 50_000, "mb": 1_000, "memory_mb": 1_024, "frames": 500}
# Rough bytes per tile-day (one 16x16 tile, one day, 24 hours) for the estimate; measured
# about 21 kB for t2m standard (Europe, August), and fine costs 2-3x standard.
BYTES_PER_TILE_DAY = {"compact": 10_000, "standard": 25_000, "fine": 75_000}


def limits():
    env = {"tile_days": "NEVE_MCP_MAX_TILE_DAYS", "mb": "NEVE_MCP_MAX_MB",
           "memory_mb": "NEVE_MCP_MAX_MEMORY_MB", "frames": "NEVE_MCP_MAX_FRAMES"}
    return {k: int(os.environ.get(env[k]) or LIMIT_DEFAULTS[k]) for k in LIMIT_DEFAULTS}


def estimate(var, profile, groups, lat, lon, copies=1, keep=1):
    """What reading `groups` of `var` over the box will take, before reading: tile-days,
    an estimate of the bytes downloaded and of the peak memory. copies: how many times
    the same hours are read (e.g. 1 + reference years); keep: how many results of this
    size are held at once (storm_track keeps two variables)."""
    nc = len(components(var))
    by_month = group_months(groups)
    days = {h.normalize() for items in by_month.values() for _, h in items}
    tiles = tiles_touched(lat, lon)
    ny, nx = box_points(lat, lon)
    npts = ny * nx
    G = len(groups)
    single = all(len(h) == 1 for _, h in groups)
    tile_days = tiles * len(days) * nc * copies
    index_bytes = len(by_month) * nc * copies * pack.HEAD_READ
    est_bytes = tile_days * BYTES_PER_TILE_DAY[profile] + index_bytes
    # result: float32 per group (one-hour groups) or float64 sum + int32 count + float32
    result = G * npts * (4 if single else 16) * keep
    # in flight: READERS months, each read as whole days (24 h) per component, plus copies
    max_days = max((len({h.normalize() for _, h in items}) for items in by_month.values()), default=0)
    in_flight = min(READERS, len(by_month)) * max_days * 24 * npts * 4 * (nc + 2)
    return {"tile_days": int(tile_days), "tiles": tiles, "days": len(days), "months": len(by_month),
            "est_mb": round(est_bytes / 1e6, 1), "est_memory_mb": round((result + in_flight) / 1e6, 1),
            "grid": [ny, nx], "groups": G}


def enforce(est, frames=None):
    """Refuse a request over the caps, saying how to narrow it. Nothing is downloaded yet."""
    lim = limits()
    how = ("make the box smaller, the period shorter, use a coarser step (6h, daily, monthly) "
           "or day_stride, or fewer reference years")
    if frames is not None and frames > lim["frames"]:
        raise ValueError(f"{frames} frames is over the limit of {lim['frames']}: use a coarser step "
                         "(6h, daily, monthly) or a shorter period")
    if est["tile_days"] > lim["tile_days"]:
        raise ValueError(f"this needs about {est['tile_days']:,} tile-days (limit {lim['tile_days']:,}, "
                         f"about {est['est_mb']:,.0f} MB): {how}. Nothing was downloaded.")
    if est["est_mb"] > lim["mb"]:
        raise ValueError(f"this would download about {est['est_mb']:,.0f} MB (limit {lim['mb']:,} MB): "
                         f"{how}. Nothing was downloaded.")
    if est["est_memory_mb"] > lim["memory_mb"]:
        raise ValueError(f"this needs about {est['est_memory_mb']:,.0f} MB of memory (limit "
                         f"{lim['memory_mb']:,} MB; {est['groups']} values of a {est['grid'][0]} x "
                         f"{est['grid'][1]} grid): {how}. Nothing was downloaded.")
    return est


# ---------------------------------------------------------------- coverage

_COVERAGE = {}
_cov_lock = threading.Lock()


def _manifest_months(root):
    """Months with a main manifest (manifests/YYYY/YYYY-MM.json); add-on pass manifests
    (YYYY-MM.<group>.json) are not counted."""
    if root is None:
        from huggingface_hub import HfApi
        paths = [p.path for p in HfApi().list_repo_tree(REPO, repo_type="dataset",
                                                         path_in_repo="manifests", recursive=True)]
    else:
        base = root_url(root)
        paths = [f"{y}/{f}" for y in dataset.listdir(f"{base}/manifests") if y.isdigit()
                 for f in dataset.listdir(f"{base}/manifests/{y}")]
    return sorted(p.rsplit("/", 1)[-1][:7] for p in paths if p.endswith(".json") and p.rsplit("/", 1)[-1].count(".") == 1)


def coverage(root=None, max_age_s=600):
    """What is published, from the tree itself (cached max_age_s seconds):
    months with a manifest, the (tier, variable) folders and the years in each, and per
    profile the variables published and missing. Hugging Face: one listing of manifests/,
    one per tier folder and one per (tier, variable) folder."""
    key = root_url(root)
    with _cov_lock:
        hit = _COVERAGE.get(key)
        if hit and time.time() - hit[0] < max_age_s:
            return hit[1]
    from concurrent.futures import ThreadPoolExecutor
    have = sorted(available(root))
    with ThreadPoolExecutor(8) as ex:
        years = dict(zip(have, ex.map(
            lambda tv: sorted(y for y in dataset.listdir(f"{key}/tier{tv[0]}/{tv[1]}") if y.isdigit()), have)))
        months = _manifest_months(root)
    if not months and root is not None:       # a local tree without manifests: list the packs
        months = sorted({f[:7] for (t, v), ys in years.items() for y in ys
                         for f in dataset.listdir(f"{key}/tier{t}/{v}/{y}") if f.endswith(".e5c")})
    all_years = sorted({m[:4] for m in months})
    profiles = {}
    for p, sel in PROFILES.items():
        pub = {v: years[(t, v)] for v, t in sel.items() if years.get((t, v))}
        profiles[p] = {
            "published_variables": sorted(pub),
            "missing_variables": sorted(set(sel) - set(pub)),
            "years": {v: ys[0] + (f"..{ys[-1]}" if len(ys) > 1 else "") for v, ys in sorted(pub.items())},
            "partial_variables": sorted(v for v, ys in pub.items() if ys != all_years),
        }
    v = {"months": months, "tiers": {t: sorted(x for (tt, x) in have if tt == t) for t in sorted({t for t, _ in have})},
         "profiles": profiles, "provisional": provisional_coverage(root)}
    with _cov_lock:
        _COVERAGE[key] = (time.time(), v)
    return v


def provisional_coverage(root=None):
    """The provisional ERA5T copy (era5t/): None if there is none, else {"months",
    "first_date", "last_date"} plus, from era5t/STATUS.json (written by neve.refresh
    with every change), upstream's "final_until" / "era5t_until" and "updated_utc".
    Costs one small read, or without STATUS.json a listing and the last month's manifest."""
    base = f"{root_url(root)}/{PROVISIONAL}"
    if not dataset.listdir(base):
        return None
    fs, path = pack.url_to_fs(base)
    try:
        st = json.loads(fs.cat_file(f"{path}/STATUS.json"))
        months = sorted(st.get("months") or {})
        if not months:
            return None
        return {"months": months, "first_date": st["months"][months[0]]["first_date"],
                "last_date": st["months"][months[-1]]["last_date"],
                **{k: st.get(k) for k in ("final_until", "era5t_until", "updated_utc")}}
    except (FileNotFoundError, OSError, ValueError, KeyError, TypeError):
        pass
    months = sorted(f[:7] for y in dataset.listdir(f"{base}/manifests") if y.isdigit()
                    for f in dataset.listdir(f"{base}/manifests/{y}") if f.endswith(".json"))
    if not months:
        return None
    try:
        last = json.loads(fs.cat_file(f"{path}/manifests/{months[-1][:4]}/{months[-1]}.json"))["provisional"]["last_date"]
    except (FileNotFoundError, OSError, ValueError, KeyError, TypeError):
        last = None
    return {"months": months, "first_date": f"{months[0]}-01", "last_date": last}


def month_ranges(months):
    """['1979-01', '1979-02', '1980-05'] -> ['1979-01..1979-02', '1980-05']."""
    out, run = [], []
    def key(m):
        return int(m[:4]) * 12 + int(m[5:7]) - 1
    for m in months:
        if run and key(m) == key(run[-1]) + 1:
            run.append(m)
        else:
            if run:
                out.append(run)
            run = [m]
    if run:
        out.append(run)
    return [r[0] if len(r) == 1 else f"{r[0]}..{r[-1]}" for r in out]


def variable_table(published=None):
    """One row per variable: units, the bound in every profile, and the profiles it is
    published in (from `published`: {(tier, var)} as from available())."""
    rows = []
    for v in list(ARCO) + list(DERIVED):
        lab, _, sc = display(v)
        row = {"var": v, "long_name": long_name(v), "units": units(v), "display_units": lab}
        for p in PROFILES:
            row[f"bound_{p}"] = bound(v, p)
        if published is not None:
            row["published_in"] = [p for p in PROFILES
                                   if all((PROFILES[p][c], c) in published for c in components(v))]
            row["published"] = bool(row["published_in"])
        rows.append(row)
    return rows


# ---------------------------------------------------------------- storm track

def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def track(msl, gust, times, lats, xs, search_km=400.0, gust_km=300.0):
    """Pressure minimum followed hour by hour. Anchored at the deepest minimum of the
    whole period (the storm, not a heat low elsewhere in the box), then followed
    backwards and forwards in time, each hour taking the minimum within `search_km` of
    the previous position. gust: max i10fg within `gust_km` of the centre (or None)."""
    LA, LO = np.meshgrid(lats, xs, indexing="ij")
    T = msl.shape[0]
    pos = [None] * T
    k0, i0, j0 = np.unravel_index(np.nanargmin(msl), msl.shape)
    pos[k0] = (int(i0), int(j0))
    for order in (range(k0 + 1, T), range(k0 - 1, -1, -1)):
        prev = pos[k0]
        for k in order:
            near = haversine_km(lats[prev[0]], xs[prev[1]], LA, LO) <= search_km
            f = np.where(near, msl[k].astype(np.float64), np.nan)
            if not np.isfinite(f).any():
                f = msl[k].astype(np.float64)
            prev = pos[k] = tuple(int(x) for x in np.unravel_index(np.nanargmin(f), f.shape))
    rows = []
    for k, (i, j) in enumerate(pos):
        row = {"time": str(times[k])[:16], "lat": float(lats[i]), "lon": float(lon180(xs[j])),
               "msl_hpa": round(float(msl[k, i, j]) / 100, 2)}
        if gust is not None:
            ring = haversine_km(lats[i], xs[j], LA, LO) <= gust_km
            g = np.where(ring, gust[k], np.nan)
            row["max_gust_ms"] = round(float(np.nanmax(g)), 2) if np.isfinite(g).any() else None
        rows.append(row)
    for a, b in zip(rows, rows[1:]):
        b["step_km"] = round(float(haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])), 1)
    return rows


# ---------------------------------------------------------------- climatology

def cache_dir():
    d = pathlib.Path(os.environ.get("NEVE_MCP_CACHE") or pathlib.Path.home() / ".cache" / "neve-mcp")
    (d / "clim").mkdir(parents=True, exist_ok=True)
    return d


def out_dir():
    d = pathlib.Path(os.environ.get("NEVE_MCP_OUT") or cache_dir() / "out")
    d.mkdir(parents=True, exist_ok=True)
    return d


def shift_years(t, years):
    """Timestamp moved by whole years; 29 Feb becomes 28 Feb in a non-leap year."""
    import pandas as pd
    y = t.year + years
    day = min(t.day, 28) if (t.month == 2 and t.day == 29) else t.day
    return pd.Timestamp(year=y, month=t.month, day=day, hour=t.hour)


def parse_years(ref):
    """'1979-2002' or [1979, 2002] (inclusive range), '1990,1995,2001' or a list of years."""
    bad = ValueError(f"reference_years {ref!r}: use a range '1981-2010', a list '1990,1995,2001' "
                     "or [1981, 2010]")
    try:
        if isinstance(ref, str):
            r = ref.strip()
            if "," in r:
                ys = [int(x) for x in r.split(",") if x.strip()]
            else:
                a, _, b = r.partition("-")
                ys = list(range(int(a), int(b or a) + 1))
        else:
            ys = [int(x) for x in ref]
            if len(ys) == 2 and ys[1] - ys[0] > 1:
                ys = list(range(ys[0], ys[1] + 1))
    except (TypeError, ValueError):
        raise bad from None
    if not ys:
        raise ValueError("reference_years is empty")
    if any(y < 1900 or y > 2200 for y in ys):
        raise bad
    return sorted(set(ys))


def window_mean(var, profile, s, e, lat, lon, day_stride, root, provisional=False, seen=None):
    """Mean over every hour of every `day_stride`-th day in [s, e]: (field, hours used).
    provisional / seen: as read_groups (the climatology never passes them)."""
    groups = window_groups(s, e, day_stride)
    f, _, lats, lons = read_groups(var, profile, groups, lat, lon, root, provisional=provisional, seen=seen)
    return f[0], len(groups[0][1]), lats, lons


def _neve_version():
    try:
        from importlib.metadata import version
        return version("neve")
    except Exception:
        return "unknown"


def clim_key(var, profile, s, e, lat, lon, years, day_stride, root):
    """Cache key of one reference year's window mean: the request, the tiers (files) it
    reads, the tree (Hugging Face repo or root) and the neve version."""
    tiers = [PROFILES[profile][c] for c in components(var)]
    k = json.dumps([var, profile, tiers, s.strftime("%m-%d %H"), e.strftime("%m-%d %H"), (e - s).days,
                    [float(x) for x in lat], [float(x) for x in lon], years, day_stride,
                    root_url(root), _neve_version()])
    return hashlib.sha256(k.encode()).hexdigest()[:20]


def window_groups(s, e, day_stride=1):
    """The one group of window_mean: every hour of every `day_stride`-th day in [s, e]."""
    import pandas as pd
    hours = pd.date_range(s, e, freq="h")
    d0 = s.normalize()
    hours = hours[((hours.normalize() - d0).days % max(1, day_stride)) == 0]
    return [("all", list(hours))]


def year_windows(s, e, years):
    """(start, end) of the same calendar window in each reference year."""
    return [(shift_years(s, y - s.year), shift_years(e, y - s.year)) for y in years]


def climatology(var, profile, s, e, lat, lon, years, day_stride=1, root=None, use_cache=True):
    """Per reference year, the window mean for the same calendar window shifted to that
    year; cached on disk per year; up to READERS years read at once. Returns (per-year
    fields (Y, ny, nx), years, lats, lons, cached years)."""
    from concurrent.futures import ThreadPoolExecutor
    d = cache_dir() / "clim"

    def one(y):
        checkpoint()
        off = y - s.year
        ys, ye = shift_years(s, off), shift_years(e, off)
        key = clim_key(var, profile, ys, ye, lat, lon, [y], day_stride, root)
        p = d / f"{var}-{profile}-{y}-{key}.npz"
        if use_cache and p.exists():
            z = np.load(p)
            return z["f"], z["lats"], z["lons"], True
        f, _, lats, lons = window_mean(var, profile, ys, ye, lat, lon, day_stride, root)
        if use_cache:
            tmp = p.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, f=f, lats=lats, lons=lons)
            os.replace(tmp, p)
        return f, lats, lons, False

    ex = ThreadPoolExecutor(READERS)
    try:
        res = list(ex.map(one, years))
    finally:                                   # on an error or cancel, start no more years
        ex.shutdown(wait=True, cancel_futures=True)
    cached = [y for y, r in zip(years, res) if r[3]]
    return np.stack([r[0] for r in res]), years, res[0][1], res[0][2], cached
