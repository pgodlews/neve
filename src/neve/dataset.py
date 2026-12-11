"""Open Névé ERA5 as an xarray Dataset, the way ARCO-ERA5 is opened.

    import neve
    ds = neve.open_dataset(
        "era5", profile="standard",
        variables=["2m_temperature", "surface_pressure"],
        start="2020-01-01", end="2020-01-31",
    )
    ds["2m_temperature"].sel(latitude=52.25, longitude=21.0).plot()

Variables use ARCO-ERA5's long names (short ERA5 names like "t2m" work too); the
coordinates are `time`, `latitude` (90 to -90) and `longitude` (0 to 359.75), as in
ARCO-ERA5, so code written for it needs only the opening line changed.

Loading is lazy when dask is installed: opening costs one small request per
variable-month, and data is fetched and decoded only for what is computed, one
(month, tile) block at a time; a tile is about 45 x 90 grid points. Without dask the
requested box is read at once.

Every variable carries its guarantee in `attrs["error_bound"]`: each decoded value is
within that much of ERA5, in the variable's units.
"""
import datetime as dt
import threading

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


def _time_range(start, end):
    """Inclusive [start, end] as pandas Timestamps. A date-only `end` means the whole day."""
    import pandas as pd
    end = start if end is None else end
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    date_only = (isinstance(end, str) and len(end.strip()) <= 10) or \
        (isinstance(end, dt.date) and not isinstance(end, dt.datetime))
    if date_only:
        e = e + pd.Timedelta(hours=23)
    if e < s:
        raise ValueError(f"end {end} is before start {start}")
    return s, e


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

    def path(self, var, tier, month):
        return f"{self.root}/tier{tier}/{var}/{month[:4]}/{month}.e5c"

    def exists(self, path):
        """One directory listing per (tier, variable, year), not one request per file."""
        import fsspec
        fs, p = fsspec.core.url_to_fs(path)
        parent = p.rsplit("/", 1)[0]
        with self._lock:
            if parent not in self._dirs:
                try:
                    self._dirs[parent] = {x.rsplit("/", 1)[-1] for x in fs.ls(parent, detail=False)}
                except (FileNotFoundError, OSError):
                    self._dirs[parent] = set()
            return p.rsplit("/", 1)[-1] in self._dirs[parent]

    def open(self, var, tier, month):
        key = (var, tier, month)
        with self._lock:
            if key not in self._packs:
                self._packs[key] = (pack.Pack(self.path(var, tier, month)), threading.Lock())
            return self._packs[key]

    def tile_block(self, var, tier, month, t):
        """Decode tile t for every day of the month: (hours, ty, tx) float32."""
        P, lock = self.open(var, tier, month)
        with lock:                       # one file handle per pack: reads must not interleave
            days = P.tile_days(t, range(len(P.dates)))
        return np.concatenate(days, axis=0)


def _months(s, e):
    m, out = dt.date(s.year, s.month, 1), []
    while (m.year, m.month) <= (e.year, e.month):
        out.append(f"{m.year:04d}-{m.month:02d}")
        m = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return out


def _var_array(src, var, tier, months, lazy):
    """(time, 721, 1440) array for one variable over whole months, plus its time axis."""
    times, blocks = [], []
    for month in months:
        P, _ = src.open(var, tier, month)
        H = P.H
        for d in P.dates:
            day = np.datetime64(d, "h")
            times.extend(day + np.arange(H) * np.timedelta64(24 // H if H else 1, "h"))
        n = len(P.dates) * H
        if lazy:
            import dask
            import dask.array as da
            rows = []
            for yi, (y0, y1) in enumerate(pack.YT):
                row = []
                for xi, (x0, x1) in enumerate(pack.XT):
                    t = yi * len(pack.XT) + xi
                    d = dask.delayed(src.tile_block, pure=True)(var, tier, month, t,
                                                                 dask_key_name=f"neve-{var}-{tier}-{month}-{t}")
                    row.append(da.from_delayed(d, (n, y1 - y0, x1 - x0), np.float32))
                rows.append(row)
            blocks.append(da.block(rows))
        else:
            blocks.append(None)
    times = np.array(times, dtype="datetime64[ns]")
    if lazy:
        import dask.array as da
        return da.concatenate(blocks, axis=0), times
    return None, times


def _eager(src, var, tier, months, tsel, yi, xi):
    """Read exactly the requested box (no dask)."""
    parts = []
    for month in months:
        P, lock = src.open(var, tier, month)
        with lock:
            a, _, _ = P.read()
        parts.append(a)
    a = np.concatenate(parts, axis=0)
    return a[tsel][:, yi][:, :, xi]


def open_dataset(source="era5", profile="standard", variables=None, start=None, end=None,
                 lat=None, lon=None, *, root=None, repo=REPO, revision=None, lazy=None):
    """Open Névé ERA5 as an xarray.Dataset.

    source:    "era5" (the only dataset so far).
    profile:   "compact", "standard" or "fine": the error bound per variable
               (see `neve.profiles()`); each variable's bound is in attrs["error_bound"].
    variables: ARCO-ERA5 long names ("2m_temperature") or ERA5 short names ("t2m");
               default all 18.
    start/end: anything pandas.Timestamp understands; both inclusive, and a date-only
               `end` includes that whole day. Hourly data, 1979-01-01 onwards.
    lat, lon:  optional box, (south, north) and (west, east) in degrees; longitude is
               0-360 and the box may cross 0 (e.g. lon=(350, 10)).
    root:      read from a local folder or another fsspec URL instead of Hugging Face.
    revision:  a Hugging Face revision (tag, branch or commit) to pin a version.
    lazy:      default: lazy (dask) if dask is installed, else read now.
    """
    import xarray as xr
    if source != "era5":
        raise ValueError(f"unknown source {source!r}; only 'era5' exists")
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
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
    months = _months(s, e)
    src = _Source(root, repo, revision)

    missing = [src.path(_short(n), PROFILES[profile][_short(n)], m)
               for n in names for m in months if not src.exists(src.path(_short(n), PROFILES[profile][_short(n)], m))]
    if missing:
        more = f" (and {len(missing) - 3} more)" if len(missing) > 3 else ""
        raise FileNotFoundError(f"not published (yet): {', '.join(missing[:3])}{more}")

    yi = np.arange(pack.NY) if lat is None else \
        np.flatnonzero((pack.LAT >= min(lat)) & (pack.LAT <= max(lat)))
    xi = np.arange(pack.NX) if lon is None else pack.lon_index(lon)
    if len(yi) == 0 or len(xi) == 0:
        raise ValueError(f"the box lat={lat} lon={lon} contains no grid points")

    data_vars, time = {}, None
    for n in names:
        v = _short(n)
        tier = PROFILES[profile][v]
        arr, times = _var_array(src, v, tier, months, lazy)
        tsel = np.flatnonzero((times >= np.datetime64(s)) & (times <= np.datetime64(e)))
        if time is None:
            time = times[tsel]
        elif not np.array_equal(time, times[tsel]):
            raise ValueError(f"{ARCO[v]}: time axis differs from the other variables")
        if lazy:
            arr = arr[tsel]
            if lat is not None:
                arr = arr[:, yi]
            if lon is not None:
                arr = arr[:, :, xi]
        else:
            arr = _eager(src, v, tier, months, tsel, yi, xi)
        eb = TIERS[v][tier]
        data_vars[ARCO[v]] = (("time", "latitude", "longitude"), arr, {
            "units": CF_UNITS.get(UNITS[v], UNITS[v]),
            "long_name": ARCO[v].replace("_", " "),
            "short_name": v,
            "error_bound": eb,
            "error_bound_note": f"every value is within {eb:g} {UNITS[v]} of ERA5 (absolute, guaranteed)",
            "neve_tier": tier,
        })
    ds = xr.Dataset(
        data_vars,
        coords={"time": time, "latitude": pack.LAT[yi], "longitude": pack.LON[xi]},
        attrs={
            "title": f"Névé ERA5, profile '{profile}'",
            "source": "ERA5 (ECMWF / Copernicus C3S) via ARCO-ERA5, compressed with error bounds by Névé",
            "profile": profile,
            "repository": src.repo and f"https://huggingface.co/datasets/{src.repo}",
            "revision": src.revision or "main",
            "licence": "CC-BY-4.0; contains modified Copernicus Climate Change Service information",
        })
    ds["latitude"].attrs.update(units="degrees_north", long_name="latitude")
    ds["longitude"].attrs.update(units="degrees_east", long_name="longitude")
    return ds


def profiles():
    """{profile: {ARCO name: error bound}} for every published profile."""
    return {p: {ARCO[v]: TIERS[v][t] for v, t in tiers.items()} for p, tiers in PROFILES.items()}
