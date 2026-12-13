"""Open Névé ERA5 as an xarray Dataset, the way ARCO-ERA5 is opened.

    import neve
    ds = neve.open_dataset(
        "era5", profile="standard",
        variables=["2m_temperature", "surface_pressure"],
        start="2020-01-01", end="2020-01-31",
    )
    ds["2m_temperature"].sel(latitude=52.25, longitude=21.0).plot()

Variables use ARCO-ERA5's long names (short ERA5 names like "t2m" work too); the
coordinates are `time`, `latitude` (90 to -90) and `longitude` (0 to 359.75; a box crossing 0 is
labelled from negative west, e.g. -10 to 10), as in ARCO-ERA5, so code written for it needs only the opening line changed.

Loading is lazy when dask is installed: opening costs one small request per
variable-month, and data is fetched and decoded only for what is computed, one
(month, tile) block at a time; a tile is about 45 x 90 grid points. Without dask the
requested box is read at once.

Every variable carries its guarantee in `attrs["error_bound"]`: each decoded value is
within that much of ERA5, in the variable's units.

Final ERA5 and provisional ERA5T: by default only final ERA5 is read. With
`provisional=True`, months that final ERA5 does not cover yet are read from the
provisional ERA5T copy (era5t/, the days released so far; a month published both ways
is read from the final copy). The `product` coordinate says, per hour, "era5" or
"era5t"; attrs "era5_time_range" and "era5t_time_range" give the span of each.
"""
import datetime as dt
import hashlib
import os
import threading
import time

import numpy as np

from . import pack
from .build import ARCO
from .tiers import PROFILES, TIERS, UNITS

REPO = "pgodlews/neve-era5"
SHORT = {long: short for short, long in ARCO.items()}

# Units as ARCO-ERA5 writes them (CF-style strings).
CF_UNITS = {
    "K": "K", "m/s": "m s**-1", "Pa": "Pa", "0-1": "(0 - 1)", "m": "m", "m w.e.": "m of water equivalent",
    "kg/m2": "kg m**-2", "J/m2 per hour": "J m**-2", "J/kg": "J kg**-1",
}


def _short(name):
    if name in ARCO:
        return name
    if name in SHORT:
        return SHORT[name]
    raise KeyError(f"unknown variable {name!r}; known: {sorted(SHORT)} (or short names {sorted(ARCO)})")


def utc(x, what="time"):
    """x as a naive pandas Timestamp in UTC. A time with a UTC offset ("2016-01-01T12:00+02:00")
    is converted to UTC; a time without one is taken as UTC."""
    import pandas as pd
    if isinstance(x, str) and not x.strip():
        raise ValueError(f"{what} is empty")
    try:
        t = pd.Timestamp(x)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{what} {x!r} is not a time (use e.g. '2016-01-01' or '2016-01-01T12')") from e
    if t is pd.NaT:
        raise ValueError(f"{what} is NaT (not a time)")
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def _aware(x):
    """True if x carries a UTC offset (a string with one, or a tz-aware time)."""
    import pandas as pd
    try:
        return pd.Timestamp(x).tzinfo is not None
    except (ValueError, TypeError):
        return False


def _check_mixture(named):
    """Refuse a mixture of times with and without a UTC offset: say which is which."""
    given = {k: v for k, v in named.items() if v is not None}
    aware = sorted(k for k, v in given.items() if _aware(v))
    naive = sorted(k for k, v in given.items() if not _aware(v))
    if aware and naive:
        raise ValueError(f"times mix UTC offsets ({', '.join(aware)}) with plain UTC times "
                         f"({', '.join(naive)}): give all with an offset or all in UTC without one")


def _end_of(end, e):
    """A date-only, month-only or year-only `end` covers that whole day, month or year."""
    import pandas as pd
    if isinstance(end, str):
        x = end.strip()
        if len(x) == 4 and x.isdigit():                                  # "2016"
            return e + pd.offsets.YearEnd(0) + pd.Timedelta(hours=23)
        if len(x) == 7 and x[4] == "-" and x[:4].isdigit() and x[5:].isdigit():   # "2016-01"
            return e + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)
        if len(x) <= 10:                                                 # "2016-01-31"
            return e + pd.Timedelta(hours=23)
        return e
    if isinstance(end, dt.date) and not isinstance(end, dt.datetime):
        return e + pd.Timedelta(hours=23)
    return e


def _time_range(start, end):
    """Inclusive [start, end] as naive UTC pandas Timestamps. A date-only `end` means the
    whole day ("2016-01" the whole month, "2016" the whole year). Times with a UTC offset
    are converted to UTC; mixing them with times without one is refused."""
    end = start if end is None else end
    _check_mixture({"start": start, "end": end})
    s, e = utc(start, "start"), _end_of(end, utc(end, "end"))
    if e < s:
        raise ValueError(f"end {end} is before start {start}")
    return s, e


def parse_times(times):
    """`times` (a list of times) -> sorted unique numpy datetime64[ns], UTC. Refuses a
    single string, NaT, mixtures of times with and without a UTC offset, and times that
    are not on the hour (the data are hourly)."""
    import pandas as pd
    if isinstance(times, (str, bytes, dt.date, pd.Timestamp, np.datetime64)):
        raise TypeError("times must be a list of times, e.g. ['2016-01-01T06', '2016-01-02T18'], "
                        "not a single time")
    times = list(times)
    if not times:
        raise ValueError("times is empty")
    aware = [_aware(t) for t in times]
    if any(aware) and not all(aware):
        bad = [str(t) for t, a in zip(times, aware) if not a][:3]
        raise ValueError(f"times mix values with a UTC offset and without one (e.g. {bad}): "
                         "give all with an offset or all in UTC without one")
    ts = [utc(t, "a value in times") for t in times]
    off = [str(t) for t in ts if t != t.floor("h")]
    if off:
        raise ValueError(f"times must be on the hour (the data are hourly): {off[:3]}")
    return np.unique(np.array([t.to_datetime64() for t in ts], dtype="datetime64[ns]"))


# ---------------------------------------------------------------- caches shared by calls
# Directory listings (which months exist) and opened packs (header + index, ~190 kB
# each) are kept for LISTING_TTL / PACK_TTL seconds, so follow-up calls on the same
# months do not fetch them again; a month published meanwhile shows up after the TTL.
LISTING_TTL = 600.0
PACK_TTL = 600.0
PACK_CACHE = 64
_cache_lock = threading.Lock()
_listings = {}            # (fs protocol, folder) -> (time, set of names)
_pack_cache = {}          # key -> (time, Pack), in insertion (LRU) order


def listdir(url):
    """Names in a folder (fsspec URL or path), cached LISTING_TTL seconds; empty if the
    folder does not exist."""
    fs, p = pack.url_to_fs(url)
    key = (str(fs.protocol), p.rstrip("/"))
    now = time.monotonic()
    with _cache_lock:
        hit = _listings.get(key)
        if hit and now - hit[0] < LISTING_TTL:
            return hit[1]
    try:
        # refresh: fsspec file systems (Hugging Face's included) keep their own listing
        # cache for the life of the process; ours expires.
        names = {x.rstrip("/").rsplit("/", 1)[-1] for x in fs.ls(key[1], detail=False, refresh=True)}
    except (FileNotFoundError, OSError):
        names = set()
    with _cache_lock:
        _listings[key] = (now, names)
    return names


def _pack_key(path):
    lp = pack._local_file(path)
    if lp:
        st = os.stat(lp)
        return (lp, st.st_mtime_ns, st.st_size, pack._backend.resolve())
    return (str(path), None, None, pack._backend.resolve())


def open_pack(path):
    """pack.Pack(path), reused from a small cache (PACK_CACHE packs, PACK_TTL seconds; a
    local file is reopened when it changes)."""
    key = _pack_key(path)
    now = time.monotonic()
    with _cache_lock:
        hit = _pack_cache.pop(key, None)
        if hit and now - hit[0] < PACK_TTL:
            _pack_cache[key] = hit
            return hit[1]
    P = pack.Pack(path)
    with _cache_lock:
        _pack_cache[key] = (now, P)
        while len(_pack_cache) > PACK_CACHE:
            _pack_cache.pop(next(iter(_pack_cache)))
    return P


def clear_caches():
    """Forget cached listings and packs (e.g. after new months were published)."""
    with _cache_lock:
        _listings.clear()
        _pack_cache.clear()


class MissingTimesWarning(UserWarning):
    """Some hours in `times` are not in the data (left out of the result)."""


class _Source:
    """Where the packs are: the Hugging Face dataset (default) or any fsspec root."""

    def __init__(self, root=None, repo=REPO, revision=None):
        if root is None:
            self.root = f"hf://datasets/{repo}" + (f"@{revision}" if revision else "")
            self.repo, self.revision = repo, revision
        else:
            self.root, self.repo, self.revision = str(root).rstrip("/"), None, None
        self._packs, self._dirs = {}, {}
        self._lock = threading.Lock()

    def path(self, var, tier, month, provisional=False):
        from .products import PROVISIONAL
        pre = f"{PROVISIONAL}/" if provisional else ""
        return f"{self.root}/{pre}tier{tier}/{var}/{month[:4]}/{month}.e5c"

    def exists(self, path):
        """One directory listing per (tier, variable, year), not one request per file;
        listings are shared between calls for LISTING_TTL seconds."""
        parent, name = path.rsplit("/", 1)
        return name in listdir(parent)

    def open(self, var, tier, month, provisional=False):
        key = (var, tier, month, bool(provisional))
        with self._lock:
            if key not in self._packs:
                self._packs[key] = open_pack(self.path(var, tier, month, provisional))
            return self._packs[key]

    def tile_block(self, var, tier, month, t, provisional=False, days=None):
        """Decode tile t for the given days of the month (indexes; None: every day):
        (hours, ty, tx) float32. Only those tile-days are fetched."""
        P = self.open(var, tier, month, provisional)  # thread-safe; the Rust backend decodes in parallel
        (y0, y1), (x0, x1) = pack.TILES[t]
        return P.read_index(None if days is None else np.asarray(days), np.arange(y0, y1), np.arange(x0, x1))


def _months(s, e):
    m, out = dt.date(s.year, s.month, 1), []
    while (m.year, m.month) <= (e.year, e.month):
        out.append(f"{m.year:04d}-{m.month:02d}")
        m = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return out


def _var_array(src, var, tier, months, lazy, prov=None, keep=None):
    """(time, 721, 1440) array for one variable over the months, its time axis and each
    hour's product ("era5" / "era5t"). prov: {month: True} for months read from the
    provisional copy. keep: a function of an array of hours -> bool mask; when lazy, only
    the days holding a kept hour are on the axis and in the chunks (tile x those days), so
    one day of a month fetches that day's bytes, not the month's. Eager reads (lazy False)
    return the whole months' axis and read exactly what is selected later (_eager)."""
    prov = prov or {}
    times, blocks, prods = [], [], []
    for month in months:
        pv = bool(prov.get(month))
        P = src.open(var, tier, month, pv)
        H = P.H
        step = np.timedelta64(24 // H if H else 1, "h")
        days = list(range(len(P.dates)))
        if lazy and keep is not None:
            days = [d for d in days if keep(np.datetime64(P.dates[d], "h") + np.arange(H) * step).any()]
            if not days:
                continue
        for d in days:
            times.extend(np.datetime64(P.dates[d], "h") + np.arange(H) * step)
            prods.extend([P.products[d]] * H)
        n = len(days) * H
        if lazy:
            import dask
            import dask.array as da
            sub = None if len(days) == len(P.dates) else tuple(days)
            tag = "" if sub is None else "-d" + hashlib.blake2b(repr(sub).encode(), digest_size=6).hexdigest()
            rows = []
            for yi, (y0, y1) in enumerate(pack.YT):
                row = []
                for xi, (x0, x1) in enumerate(pack.XT):
                    t = yi * len(pack.XT) + xi
                    d = dask.delayed(src.tile_block, pure=True)(
                        var, tier, month, t, pv, sub,
                        dask_key_name=f"neve-{var}-{tier}-{month}{'-era5t' if pv else ''}-{t}{tag}")
                    row.append(da.from_delayed(d, (n, y1 - y0, x1 - x0), np.float32))
                rows.append(row)
            blocks.append(da.block(rows))
        else:
            blocks.append(None)
    times = np.array(times, dtype="datetime64[ns]")
    prods = np.array(prods, dtype=object)
    if lazy:
        import dask.array as da
        return (da.concatenate(blocks, axis=0) if blocks else None), times, prods
    return None, times, prods


def _eager(src, var, tier, months, tsel, yi, xi, prov=None):
    """Read exactly the requested box (no dask): only the tiles it touches and only the
    days that hold a selected hour."""
    parts, base = [], 0
    prov = prov or {}
    for month in months:
        P = src.open(var, tier, month, bool(prov.get(month)))
        n = len(P.dates) * P.H
        sel = tsel[(tsel >= base) & (tsel < base + n)] - base
        if len(sel):
            days = np.unique(sel // P.H)
            a = P.read_index(days, yi, xi)                 # (len(days) * H, ny, nx)
            pos = {int(d): k for k, d in enumerate(days)}
            rows = [pos[int(h // P.H)] * P.H + int(h % P.H) for h in sel]
            parts.append(a[rows])
        base += n
    return np.concatenate(parts, axis=0)


def _span(times):
    """'YYYY-MM-DDTHH .. YYYY-MM-DDTHH' of a time axis, or "none"."""
    return f"{str(times[0])[:13]} .. {str(times[-1])[:13]}" if len(times) else "none"


def open_dataset(source="era5", profile="standard", variables=None, start=None, end=None,
                 lat=None, lon=None, *, times=None, root=None, repo=REPO, revision=None, lazy=None,
                 provisional=False):
    """Open Névé ERA5 as an xarray.Dataset.

    source:    "era5" (the only dataset so far).
    profile:   "compact", "standard" or "fine": the error bound per variable
               (see `neve.profiles()`); each variable's bound is in attrs["error_bound"].
    variables: ARCO-ERA5 long names ("2m_temperature") or ERA5 short names ("t2m");
               default all 18.
    start/end: anything pandas.Timestamp understands; both inclusive, and a date-only
               `end` includes that whole day. Hourly data, 1979-01-01 onwards.
    lat, lon:  optional box, (south, north) and (west, east) in degrees; longitude is
               0-360 and the box may cross 0 (e.g. lon=(350, 10) or (-10, 10)); such a
               box comes back labelled -10 .. 10, so `longitude` always increases.
    times:     optional list of hours to keep instead of every hour from start to end
               (start/end default to the first and last, and clip the list); only the
               months and days that hold one are opened and fetched (eager reads). A day
               costs the same whatever hours are kept. Times must be on the hour.
    Times are UTC. A time with a UTC offset ("2016-01-01T12:00+02:00") is converted to
    UTC; mixing times with and without an offset is refused. A date-only `end` covers
    that day, "YYYY-MM" that month and "YYYY" that year.
    root:      read from a local folder or another fsspec URL instead of Hugging Face.
    revision:  a Hugging Face revision (tag, branch or commit) to pin a version.
    lazy:      default: lazy (dask) if dask is installed, else read now.
    provisional: False (default): final ERA5 only. True: months not yet published as
               final ERA5 are read from the provisional ERA5T copy (era5t/; the latest
               month holds only the days released so far, about 5 days behind real
               time). Final ERA5 wins where a month exists both ways. ERA5T is
               preliminary: final ERA5 replaces it about 2-3 months later, normally
               with identical values.
    The `product` coordinate (along time) is "era5" or "era5t" for each hour; attrs
    "era5_time_range" / "era5t_time_range" give their spans ("none" if absent).
    """
    import xarray as xr
    if source != "era5":
        raise ValueError(f"unknown source {source!r}; only 'era5' exists")
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    want = None
    if times is not None:
        import pandas as pd
        tl = list(times) if not isinstance(times, (str, bytes)) else times
        want = parse_times(tl)
        if start is not None or end is not None:
            # offsets in start/end and in times must agree too
            _check_mixture({"start": start, "end": end, "times": tl[0]})
        start = start if start is not None else pd.Timestamp(want[0])
        end = end if end is not None else pd.Timestamp(want[-1])
    if start is None:
        raise ValueError("give start (and end): the full record is 400,000+ hours")
    names = list(variables) if variables is not None else [ARCO[v] for v in ARCO]
    if isinstance(variables, str):
        names = [variables]
    if lazy is None:
        try:
            import dask  # noqa: F401
            lazy = True
        except ImportError:
            lazy = False
    s, e = _time_range(start, end)
    if want is not None:
        want = want[(want >= np.datetime64(s)) & (want <= np.datetime64(e))]
        if not len(want):
            raise ValueError(f"no time in `times` falls in {s} .. {e}")
        # only the months that hold a wanted hour: a gap between two of them is not read
        months = sorted({str(t)[:7] for t in want.astype("datetime64[M]")})
    else:
        months = _months(s, e)
    src = _Source(root, repo, revision)

    # per variable, the months read from the provisional copy (final wins where both exist)
    prov, missing, t5_only = {}, [], []
    for n in names:
        v = _short(n)
        t = PROFILES[profile][v]
        for m in months:
            if src.exists(src.path(v, t, m)):
                continue
            if src.exists(src.path(v, t, m, True)):
                if provisional:
                    prov.setdefault(v, {})[m] = True
                    continue
                t5_only.append(m)
            missing.append(src.path(v, t, m))
    if missing:
        more = f" (and {len(missing) - 3} more)" if len(missing) > 3 else ""
        hint = (f"; provisional ERA5T data exist for {', '.join(sorted(set(t5_only))[:3])}: "
                "pass provisional=True to read them") if t5_only else ""
        raise FileNotFoundError(f"not published (yet): {', '.join(missing[:3])}{more}{hint}")

    yi = np.arange(pack.NY) if lat is None else \
        np.flatnonzero((pack.LAT >= min(lat)) & (pack.LAT <= max(lat)))
    xi = np.arange(pack.NX) if lon is None else pack.lon_index(lon)
    if len(yi) == 0 or len(xi) == 0:
        raise ValueError(f"the box lat={lat} lon={lon} contains no grid points")

    def hour_kept(h):
        h = np.asarray(h, dtype="datetime64[ns]")
        k = (h >= np.datetime64(s)) & (h <= np.datetime64(e))
        return k & np.isin(h, want) if want is not None else k

    data_vars, time, product = {}, None, None
    for n in names:
        v = _short(n)
        tier = PROFILES[profile][v]
        arr, times, prods = _var_array(src, v, tier, months, lazy, prov.get(v), keep=hour_kept)
        keep = (times >= np.datetime64(s)) & (times <= np.datetime64(e))
        if want is not None:
            keep &= np.isin(times, want)
        tsel = np.flatnonzero(keep)
        if not len(tsel):
            raise ValueError(f"no hour of the data falls in {s} .. {e}" + (" and in `times`" if want is not None else ""))
        if want is not None and len(tsel) < len(want):
            absent = want[~np.isin(want, times[tsel])]
            import warnings
            warnings.warn(f"{ARCO[v]}: {len(absent)} of the times are not in the data and are "
                          f"left out: {[str(t)[:13] for t in absent[:3]]}", MissingTimesWarning, stacklevel=2)
        if time is None:
            time, product = times[tsel], prods[tsel]
        elif not np.array_equal(time, times[tsel]):
            raise ValueError(f"{ARCO[v]}: time axis differs from the other variables")
        else:       # an hour is provisional if any variable's value for it is
            product = np.where(prods[tsel] == "era5t", "era5t", product).astype(object)
        if lazy:
            arr = arr[tsel]
            if lat is not None:
                arr = arr[:, yi]
            if lon is not None:
                arr = arr[:, :, xi]
        else:
            arr = _eager(src, v, tier, months, tsel, yi, xi, prov.get(v))
        eb = TIERS[v][tier]
        data_vars[ARCO[v]] = (("time", "latitude", "longitude"), arr, {
            "units": CF_UNITS.get(UNITS[v], UNITS[v]),
            "long_name": ARCO[v].replace("_", " "),
            "short_name": v,
            "error_bound": eb,
            "error_bound_note": f"every value is within {eb:g} {UNITS[v]} of ERA5 (absolute, guaranteed)",
            "neve_tier": tier,
        })
    is_t5 = product == "era5t"
    ds = xr.Dataset(
        data_vars,
        coords={"time": time, "latitude": pack.LAT[yi], "longitude": pack.lon_labels(xi),
                "product": ("time", product.astype(str))},
        attrs={
            "title": f"Névé ERA5, profile '{profile}'",
            "source": "ERA5 (ECMWF / Copernicus C3S) via ARCO-ERA5, compressed with error bounds by Névé",
            "profile": profile,
            "repository": src.repo and f"https://huggingface.co/datasets/{src.repo}",
            "revision": src.revision or "main",
            "licence": "CC-BY-4.0; contains modified Copernicus Climate Change Service information",
            "provisional": int(bool(is_t5.any())),
            "era5_time_range": _span(time[~is_t5]),
            "era5t_time_range": _span(time[is_t5]),
        })
    if is_t5.any():
        ds.attrs["provisional_note"] = ("hours with product 'era5t' are provisional ERA5T: preliminary data "
                                        "that final ERA5 replaces about 2-3 months later, normally unchanged")
    ds["product"].attrs.update(long_name="ERA5 product of each hour",
                               description="era5: final ERA5; era5t: provisional ERA5T")
    ds["latitude"].attrs.update(units="degrees_north", long_name="latitude")
    ds["longitude"].attrs.update(units="degrees_east", long_name="longitude")
    return ds


def profiles():
    """{profile: {ARCO name: error bound}} for every published profile."""
    return {p: {ARCO[v]: TIERS[v][t] for v, t in tiers.items()} for p, tiers in PROFILES.items()}
