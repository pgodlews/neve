"""Unified ERA5-Land (0.1° global, 1801 × 3600) ingest & one-pass multi-tier NVPK builder.

Routes each variable to its best lossless full-globe source (with Antarctica):
  * `arco` (ECMWF official ARCO Zarr, `arco.datastores.ecmwf.int`, CDS API token):
    20 lossless variables (`t2m`, `d2m`, `skt`, `sp`, `tp`, `u10`, `v10`, `ssrd`, `strd`,
    `swvl1-4`, `stl1-4`, `sde`, `sf`, `snowc`), already hourly de-accumulated!
  * `eodc` (EODC Icechunk, `objects.eodc.eu`, anonymous / zero quota):
    4-5 variables (`t2m`, `stl1`, `swvl1`, `sde`, `tp`), already hourly de-accumulated.
  * `cds` (ECMWF CDS native GRIB via `cdsapi`, CDS API token, zero monthly cap):
    All 30 hourly variables + 1-year static LAI (`lai_hv`, `lai_lv`); primary source for
    the 10 non-ARCO variables (`e`, `sd`, `ssr`, `str`, `ro`, `sro`, `slhf`, `sshf`,
    `smlt`, `fal`). Automatically fetches the preceding day's 23:00 UTC boundary seed
    so 00:00 UTC on day 1 of every month de-accumulates cleanly with zero NaN gap.

All sources are normalized to canonical CDS grid orientation:
  * `latitude`:  +90.0 -> -90.0 (1801 rows, north-to-south)
  * `longitude`:   0.0 -> 359.9 (3600 cols, 0..360)
  * energy fluxes (`ssrd`, `strd`, `ssr`, `str`, `slhf`, `sshf`): hourly mean `W m-2`
  * water fluxes (`tp`, `e`, `ro`, `sro`, `sf`, `smlt`): hourly increment `m`

Every written `.nvpk` carries mandatory Copernicus C3S license & attribution metadata,
is verified before atomic rename, and is resumable across restarts.
"""
from __future__ import annotations

import argparse
import calendar
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import time
from typing import Any
import zipfile

import numpy as np

from . import backend as _backend
from . import cloudpack
from . import era5land

COPERNICUS_LICENSE = "Copernicus C3S License (CC-BY-4.0 compatible)"
COPERNICUS_ATTRIBUTION = (
    "Contains modified Copernicus Climate Change Service Information [2026]. "
    "Neither the European Commission nor ECMWF is responsible for any use that "
    "may be made of the Copernicus information or data it contains."
)

# Official ECMWF ARCO ERA5-Land Zarr groups (filters=None, blosc+lz4, 1801x3600, 1950-01-02..present)
ARCO_BASE_URL = "https://arco.datastores.ecmwf.int"
ARCO_EPOCH = datetime(1950, 1, 2, 0, 0, tzinfo=timezone.utc)
ARCO_GROUPS: dict[str, tuple[str, str]] = {
    "swvl1": ("cadl-arco-time-005", "sfc-soil-water"),
    "swvl2": ("cadl-arco-time-005", "sfc-soil-water"),
    "swvl3": ("cadl-arco-time-005", "sfc-soil-water"),
    "swvl4": ("cadl-arco-time-005", "sfc-soil-water"),
    "stl1": ("cadl-arco-time-006", "sfc-soil-temperature"),
    "stl2": ("cadl-arco-time-006", "sfc-soil-temperature"),
    "stl3": ("cadl-arco-time-006", "sfc-soil-temperature"),
    "stl4": ("cadl-arco-time-006", "sfc-soil-temperature"),
    "t2m": ("cadl-arco-time-007", "sfc-2m-temperature"),
    "d2m": ("cadl-arco-time-007", "sfc-2m-temperature"),
    "u10": ("cadl-arco-time-008", "sfc-wind"),
    "v10": ("cadl-arco-time-008", "sfc-wind"),
    "sp": ("cadl-arco-time-009", "sfc-pressure-precipitation"),
    "tp": ("cadl-arco-time-009", "sfc-pressure-precipitation"),
    "ssrd": ("cadl-arco-time-010", "sfc-radiation-heat"),
    "strd": ("cadl-arco-time-010", "sfc-radiation-heat"),
    "sde": ("cadl-arco-time-030", "sfc-snow"),
    "sf": ("cadl-arco-time-030", "sfc-snow"),
    "snowc": ("cadl-arco-time-030", "sfc-snow"),
    "skt": ("cadl-arco-time-043", "sfc-skin-temperature"),
}

EODC_GROUPS: dict[str, str] = {
    "t2m": "2m_temperature",
    "stl1": "soil_temperature",
    "swvl1": "soil_water",
    "sde": "snow",
    "tp": "pressure_precipitation",
}

# Canonical CDS long names for all 30 hourly + 2 static variables
CDS_LONG_NAMES: dict[str, str] = {
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "skt": "skin_temperature",
    "stl1": "soil_temperature_level_1",
    "stl2": "soil_temperature_level_2",
    "stl3": "soil_temperature_level_3",
    "stl4": "soil_temperature_level_4",
    "swvl1": "volumetric_soil_water_layer_1",
    "swvl2": "volumetric_soil_water_layer_2",
    "swvl3": "volumetric_soil_water_layer_3",
    "swvl4": "volumetric_soil_water_layer_4",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "sp": "surface_pressure",
    "tp": "total_precipitation",
    "ssrd": "surface_solar_radiation_downwards",
    "strd": "surface_thermal_radiation_downwards",
    "ssr": "surface_net_solar_radiation",
    "str": "surface_net_thermal_radiation",
    "slhf": "surface_latent_heat_flux",
    "sshf": "surface_sensible_heat_flux",
    "fal": "forecast_albedo",
    "e": "total_evaporation",
    "ro": "runoff",
    "sro": "surface_runoff",
    "sd": "snow_depth_water_equivalent",
    "sde": "snow_depth",
    "snowc": "snow_cover",
    "sf": "snowfall",
    "smlt": "snowmelt",
    "lai_hv": "leaf_area_index_high_vegetation",
    "lai_lv": "leaf_area_index_low_vegetation",
}

# GRIB `shortName` (as eccodes reports it) -> catalogue short name, for the four variables
# where the two differ. Every other catalogue name is its GRIB shortName.
GRIB_SHORT_NAMES: dict[str, str] = {"2t": "t2m", "2d": "d2m", "10u": "u10", "10v": "v10"}


def default_source_for(var: str, *, prefer_eodc: bool = False) -> str:
    """Return the recommended lossless full-globe source (`arco`, `eodc`, or `cds`) for `var`."""
    short, _ = era5land.resolve_var(var)
    if prefer_eodc and short in ("t2m", "stl1", "swvl1", "sde"):
        return "eodc"
    if short in ARCO_GROUPS:
        return "arco"
    return "cds"


def resolve_cds_token(token: str | None = None) -> str:
    """Resolve CDS API token from explicit arg, `CDSAPI_KEY`, `~/.cdsapirc`, or macOS Keychain."""
    if token:
        return token.strip()
    env_tok = os.environ.get("CDSAPI_KEY", "").strip()
    if env_tok:
        return env_tok
    rc = pathlib.Path.home() / ".cdsapirc"
    if rc.exists():
        for line in rc.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("key:"):
                val = line.split(":", 1)[1].strip()
                if val:
                    return val
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["security", "find-generic-password", "-s", "cds-api-token", "-w"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    raise RuntimeError(
        "CDS API token not found; set CDSAPI_KEY, configure ~/.cdsapirc, or store "
        "'cds-api-token' in macOS Keychain"
    )


def canonicalize_grid(
    arr: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize `(..., Y, X)` ERA5-Land array to canonical CDS orientation.

    Canonical orientation:
      * `lat`: descending `+90.0 .. -90.0` (north-to-south)
      * `lon`: ascending `0.0 .. 359.9` (`lon % 360`, zero meridian at index 0)

    Inspects the actual coordinate arrays rather than assuming a hard-coded roll offset
    (e.g., ECMWF ARCO stores `lon = -179.9..180.0` with `0.0°` at index `1799`, NOT `1800`).
    """
    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = np.asarray(lon, dtype=np.float64)
    out = np.asarray(arr)
    if out.shape[-2:] != (lat_a.size, lon_a.size):
        raise ValueError(f"array spatial shape {out.shape[-2:]} != {(lat_a.size, lon_a.size)}")

    # Flip latitude to descending (+90 -> -90) if ascending
    if lat_a[0] < lat_a[-1]:
        out = out[..., ::-1, :]
        lat_a = lat_a[::-1]

    # Roll longitude so 0.0° lands at index 0 and values are ascending in [0, 360)
    lon_mod = np.mod(lon_a, 360.0)
    # Handle tiny floating-point wrap like 359.99999999 -> 0.0
    dist_zero = np.minimum(lon_mod, 360.0 - lon_mod)
    i0 = int(np.argmin(dist_zero))
    if dist_zero[i0] > 0.05:
        raise ValueError(f"cannot find 0.0° meridian in longitude axis (closest={lon_a[i0]:.4f})")
    if i0 != 0:
        out = np.roll(out, -i0, axis=-1)
        lon_mod = np.roll(lon_mod, -i0)
    # Normalize exact-zero wrap
    if lon_mod[0] > 359.95:
        lon_mod[0] = 0.0

    if not (abs(lat_a[0] - 90.0) < 0.05 and abs(lat_a[-1] - (-90.0)) < 0.05):
        raise ValueError(f"unexpected global latitude endpoints [{lat_a[0]:.3f}, {lat_a[-1]:.3f}]")
    if not (lon_mod[0] < 0.05 and abs(lon_mod[-1] - 359.9) < 0.05):
        raise ValueError(f"unexpected longitude endpoints [{lon_mod[0]:.3f}, {lon_mod[-1]:.3f}]")

    return np.ascontiguousarray(out), lat_a, lon_mod


def month_hours(year: int, month: int) -> tuple[datetime, datetime, int]:
    """Return `(start_utc, end_utc_inclusive, n_hours)` for a calendar month."""
    n_days = calendar.monthrange(year, month)[1]
    t0 = datetime(year, month, 1, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(year, month, n_days, 23, 0, tzinfo=timezone.utc)
    return t0, t1, n_days * 24


def _valid_int(t: datetime) -> int:
    """A validity time as the `YYYYMMDDHHMM` integer the GRIB index uses."""
    return int(t.strftime("%Y%m%d%H%M"))


def _valid_str(v: int) -> str:
    s = f"{int(v):012d}"
    return f"{s[:4]}-{s[4:6]}-{s[6:8]} {s[8:10]}:{s[10:12]} UTC"


def check_month_entries(var: str, entries: list[tuple[int, int, int]], year: int, month: int) -> None:
    """Raise `ValueError` unless `entries` are exactly the hours of the month, in order.

    `entries` is one variable's list from `CDSGribSource._index_grib_offsets`:
    `(valid_dt_int, step_h, byte_offset)`. De-accumulation takes the hour of day from the
    position in this list, so a missing, extra or misplaced message would shift every later
    hour without any error. A complete month is `n_days * 24` messages whose validity times
    are `YYYY-MM-01 00:00 UTC + k hours`.
    """
    t0, t1, n_hours = month_hours(year, month)
    expected = [_valid_int(t0 + timedelta(hours=k)) for k in range(n_hours)]
    found = [int(e[0]) for e in entries]
    if found == expected:
        return
    found_set, expected_set = set(found), set(expected)
    missing = [v for v in expected if v not in found_set]
    extra = [v for v in found if v not in expected_set]
    if missing:
        detail = f"first gap at {_valid_str(missing[0])} ({len(missing)} hours missing)"
    elif extra:
        detail = f"first message outside the month at {_valid_str(extra[0])} ({len(extra)} such messages)"
    else:
        detail = "the messages are not in hourly order"
    raise ValueError(
        f"CDS GRIB for {var} {year:04d}-{month:02d} is not a complete, contiguous month: "
        f"expected {n_hours} hourly messages ({_valid_str(expected[0])} to {_valid_str(_valid_int(t1))}), "
        f"found {len(found)}; {detail}"
    )


def iter_months(start_ym: str, end_ym: str) -> list[tuple[int, int]]:
    """Expand inclusive `YYYY-MM` bounds into a list of `(year, month)` tuples."""
    y0, m0 = (int(x) for x in start_ym.split("-"))
    y1, m1 = (int(x) for x in end_ym.split("-"))
    if (y0, m0) > (y1, m1):
        raise ValueError(f"start {start_ym} > end {end_ym}")
    out: list[tuple[int, int]] = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


# ----------------------------------------------------------------------
# Source 1: ECMWF official ARCO ERA5-Land Zarr (20 lossless variables)
# ----------------------------------------------------------------------

class ECMWFArcoSource:
    """Direct HTTP/1.1 + Blosc reader for ECMWF's official ARCO ERA5-Land `timeChunked.zarr`.

    Uses `requests.Session` + `ThreadPoolExecutor` + `numcodecs.Blosc` directly instead of
    `aiohttp`/`dask` to avoid async connection stalls observed on `arco.datastores.ecmwf.int`.
    Accumulated ARCO variables (`tp`, `sf`, `ssrd`, `strd`) are ALREADY 1-hour increments!
    """

    def __init__(self, token: str | None = None, *, dl_threads: int = 16, retries: int = 5, timeout: tuple[float, float] | float = (10.0, 20.0)):
        self._token = resolve_cds_token(token)
        self.dl_threads = max(1, int(dl_threads))
        self.retries = max(1, int(retries))
        self.timeout = timeout
        self._meta_cache: dict[str, dict[str, Any]] = {}
        self._coord_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _session(self):
        import requests
        from requests.adapters import HTTPAdapter

        s = requests.Session()
        s.headers.update({"Authorization": f"Bearer {self._token}"})
        adapter = HTTPAdapter(pool_connections=self.dl_threads + 4, pool_maxsize=self.dl_threads + 4)
        s.mount("https://", adapter)
        return s

    def _get_bytes(self, session, url: str) -> bytes:
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = session.get(url, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(20.0, 0.5 * (2 ** attempt)))
                    continue
                r.raise_for_status()
                return r.content
            except Exception as e:
                last_err = e
                time.sleep(min(20.0, 0.5 * (2 ** attempt)))
        raise RuntimeError(f"ECMWF ARCO fetch failed after {self.retries} retries for {url}: {last_err}")

    def _group_url(self, var: str) -> str:
        bucket, group = ARCO_GROUPS[var]
        return f"{ARCO_BASE_URL}/{bucket}/arco/reanalysis_era5_land/{group}/timeChunked.zarr"

    def _load_coords(self, session, var: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        gurl = self._group_url(var)
        if gurl not in self._meta_cache:
            md = json.loads(self._get_bytes(session, f"{gurl}/.zmetadata"))["metadata"]
            self._meta_cache[gurl] = md
        md = self._meta_cache[gurl]
        if gurl not in self._coord_cache:
            import numcodecs

            def _read_1d(name: str) -> np.ndarray:
                arr_md = md[f"{name}/.zarray"]
                comp = arr_md.get("compressor")
                codec = numcodecs.get_codec(comp) if comp else None
                raw = self._get_bytes(session, f"{gurl}/{name}/0")
                buf = codec.decode(raw) if codec is not None else raw
                return np.frombuffer(buf, dtype=arr_md["dtype"])[: arr_md["shape"][0]].copy()

            lat = _read_1d("latitude")
            lon = _read_1d("longitude")
            self._coord_cache[gurl] = (lat, lon)
        lat, lon = self._coord_cache[gurl]
        return lat, lon, md

    def load_hours(self, var: str, start_utc: datetime, n_hours: int) -> np.ndarray:
        """Fetch `n_hours` starting at `start_utc` as canonical `(T, 1801, 3600)` `float32`."""
        import numcodecs

        short, spec = era5land.resolve_var(var)
        if short not in ARCO_GROUPS:
            raise ValueError(f"{short!r} is not available in ECMWF ARCO Zarr")
        if start_utc.tzinfo is None:
            start_utc = start_utc.replace(tzinfo=timezone.utc)
        t0_idx = int(round((start_utc - ARCO_EPOCH).total_seconds() / 3600.0))
        if t0_idx < 0:
            raise ValueError(f"ECMWF ARCO starts at {ARCO_EPOCH.isoformat()}, requested {start_utc.isoformat()}")

        session = self._session()
        lat, lon, md = self._load_coords(session, short)
        arr_md = md[f"{short}/.zarray"]
        n_total_t, ny, nx = arr_md["shape"]
        ct, cy, cx = arr_md["chunks"]
        if ct != 1:
            raise ValueError(f"unexpected ARCO time chunk size {ct} for {short}")
        if t0_idx + n_hours > n_total_t:
            raise ValueError(f"requested {n_hours}h from idx {t0_idx} exceeds ARCO length {n_total_t}")
        comp = arr_md.get("compressor")
        codec = numcodecs.get_codec(comp) if comp else None
        dtype = np.dtype(arr_md["dtype"])
        gurl = self._group_url(short)
        ny_tiles = (ny + cy - 1) // cy
        nx_tiles = (nx + cx - 1) // cx

        # Build canonical lat flip & lon roll indices once
        flip_lat = bool(lat[0] < lat[-1])
        lon_mod = np.mod(lon, 360.0)
        lon_roll = int(np.argmin(np.minimum(lon_mod, 360.0 - lon_mod)))

        raw_out = np.empty((n_hours, ny, nx), dtype=np.float32)

        def _fetch_tile(task: tuple[int, int, int]) -> tuple[int, int, int, np.ndarray]:
            h_rel, iy, ix = task
            t_idx = t0_idx + h_rel
            b = self._get_bytes(session, f"{gurl}/{short}/{t_idx}.{iy}.{ix}")
            buf = codec.decode(b) if codec is not None else b
            tile = np.frombuffer(buf, dtype=dtype).reshape(cy, cx)
            y0, y1 = iy * cy, min(ny, (iy + 1) * cy)
            x0, x1 = ix * cx, min(nx, (ix + 1) * cx)
            return h_rel, y0, x0, tile[: y1 - y0, : x1 - x0].astype(np.float32, copy=False)

        tasks = [
            (h, iy, ix)
            for h in range(n_hours)
            for iy in range(ny_tiles)
            for ix in range(nx_tiles)
        ]
        with ThreadPoolExecutor(max_workers=self.dl_threads) as pool:
            for h_rel, y0, x0, tile in pool.map(_fetch_tile, tasks):
                raw_out[h_rel, y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]] = tile

        # Normalize to canonical CDS orientation (+90..-90, 0..359.9) in-place per hour
        # to avoid allocating a second 19 GB full-month array during np.roll / ascontiguousarray.
        if flip_lat or lon_roll != 0:
            tmp_frame = np.empty((ny, nx), dtype=np.float32)
            for h in range(n_hours):
                f = raw_out[h]
                if flip_lat:
                    f = f[::-1, :]
                if lon_roll != 0:
                    cut = nx - lon_roll
                    tmp_frame[:, :cut] = f[:, lon_roll:]
                    tmp_frame[:, cut:] = f[:, :lon_roll]
                    raw_out[h] = tmp_frame
                else:
                    np.copyto(tmp_frame, f)
                    raw_out[h] = tmp_frame
            del tmp_frame

        # ARCO accumulated energy fluxes (`ssrd`, `strd`) are ALREADY 1-hour J m-2 increments -> W m-2
        if spec.get("energy_flux"):
            raw_out *= np.float32(1.0 / 3600.0)
        # Clamp tiny GRIB packing micro-negatives on non-negative fluxes in-place
        if not spec["signed"] and spec["accumulated"]:
            thr = np.float32(spec.get("dry_below", 0.0))
            with np.errstate(invalid="ignore"):
                for h in range(n_hours):
                    f = raw_out[h]
                    mask = (f <= thr)
                    if mask.any():
                        f[mask] = np.float32(0.0)
        return raw_out


# ----------------------------------------------------------------------
# Source 2: EODC Icechunk (anonymous, 270 MB/s, 4-5 vars, 1801x3600)
# ----------------------------------------------------------------------

class EODCSource:
    """Anonymous public EODC Icechunk reader (`objects.eodc.eu/era5land/v1`)."""

    def __init__(self, *, dl_threads: int = 16):
        self.dl_threads = max(1, int(dl_threads))

    def load_hours(self, var: str, start_utc: datetime, n_hours: int) -> np.ndarray:
        import icechunk
        import xarray as xr

        short, _ = era5land.resolve_var(var)
        if short not in EODC_GROUPS:
            raise ValueError(f"{short!r} is not in EODC Icechunk ({sorted(EODC_GROUPS)})")
        end_utc = start_utc + timedelta(hours=n_hours - 1)
        storage = icechunk.s3_storage(
            bucket="era5land",
            prefix="v1",
            region="default",
            endpoint_url="https://objects.eodc.eu",
            force_path_style=True,
            anonymous=True,
        )
        repo = icechunk.Repository.open(storage)
        session = repo.readonly_session(branch="main")
        ds = xr.open_zarr(session.store, group=f"space/{EODC_GROUPS[short]}/0", consolidated=False)
        t0_str = start_utc.replace(tzinfo=None).isoformat()
        t1_str = end_utc.replace(tzinfo=None).isoformat()
        da = ds[short].sel(time=slice(t0_str, t1_str))
        if da.sizes["time"] != n_hours:
            raise ValueError(f"EODC returned {da.sizes['time']} hours for {short}, expected {n_hours}")
        ny, nx = da.sizes["latitude"], da.sizes["longitude"]
        out = np.empty((n_hours, ny, nx), dtype=np.float32)
        blocks = [(i, min(n_hours, i + 24)) for i in range(0, n_hours, 24)]

        def _fetch(b):
            i0, i1 = b
            return i0, i1, da.isel(time=slice(i0, i1)).values.astype(np.float32, copy=False)

        with ThreadPoolExecutor(max_workers=min(self.dl_threads, len(blocks))) as pool:
            for i0, i1, blk in pool.map(_fetch, blocks):
                out[i0:i1] = blk
        out, _, _ = canonicalize_grid(out, ds["latitude"].values, ds["longitude"].values)
        return out


# ----------------------------------------------------------------------
# Source 3: ECMWF CDS native GRIB (all 30 hourly + static LAI, zero cap)
# ----------------------------------------------------------------------

class CDSGribSource:
    """Authoritative CDS API (`reanalysis-era5-land`) bundled-month native GRIB loader.

    Bundles multiple variables into a single monthly GRIB request (fast tape/disk retrieval,
    zero monthly download quota cap), fetches the preceding day's 23:00 UTC boundary seed
    for accumulated variables, and de-accumulates at float64 precision.
    """

    def __init__(self, token: str | None = None, *, scratch_dir: pathlib.Path | None = None):
        self._token = resolve_cds_token(token)
        self.scratch_dir = pathlib.Path(scratch_dir or "/tmp/neve_cds_scratch")
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def _client(self):
        import cdsapi

        return cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=self._token, quiet=True)

    @staticmethod
    def _unwrap_grib(path: pathlib.Path) -> pathlib.Path:
        """New CDS API wraps multi-variable GRIB downloads in a .zip by default; unwrap if needed."""
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                grib_members = [n for n in zf.namelist() if n.endswith((".grib", ".grib2", ".grb"))] or zf.namelist()
                out = path.with_suffix(".unpacked.grib")
                out.write_bytes(zf.read(grib_members[0]))
                return out
        return path

    @staticmethod
    def _extract_var(dsets, short: str) -> np.ndarray:
        for d in dsets:
            if short in d:
                vt = d["valid_time"].values
                arr = d[short].values
                vt_f = vt.reshape(-1)
                arr_f = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
                keep = ~np.isnat(vt_f) & ~np.all(np.isnan(arr_f), axis=(1, 2))
                vt_f, arr_f = vt_f[keep], arr_f[keep]
                order = np.argsort(vt_f)
                arr_c, _, _ = canonicalize_grid(arr_f[order], d["latitude"].values, d["longitude"].values)
                return arr_c
        raise KeyError(f"variable {short!r} not found in CDS GRIB datasets")

    @staticmethod
    def _index_grib_offsets(path: pathlib.Path) -> dict[str, list[tuple[int, int, int]]]:
        """Fast seek-only GRIB1/GRIB2 header indexer (~0.7 s on a 50 GB GRIB, <2 MB disk I/O).

        Returns `{short: [(valid_dt_int, step_h, byte_offset), ...]}` sorted
        chronologically by validity timestamp (preferring step 24 over step 0 on ties).
        `short` is the catalogue name: GRIB's `2t`, `2d`, `10u`, `10v` are returned as
        `t2m`, `d2m`, `u10`, `v10` (`GRIB_SHORT_NAMES`).
        """
        import eccodes

        raw_by_key: dict[Any, list[tuple[int, int, int]]] = {}
        with open(path, "rb") as f:
            while True:
                off = f.tell()
                hdr = f.read(64)
                if len(hdr) < 8:
                    break
                if hdr[:4] != b"GRIB":
                    # Fallback to eccodes scan if padding/trailing bytes appear
                    f.seek(off)
                    gid = eccodes.codes_grib_new_from_file(f, headers_only=True)
                    if gid is None:
                        break
                    try:
                        sn = str(eccodes.codes_get(gid, "shortName"))
                        vdate = int(eccodes.codes_get(gid, "validityDate"))
                        vtime = int(eccodes.codes_get(gid, "validityTime"))
                        step = int(eccodes.codes_get(gid, "step"))
                        raw_by_key.setdefault(("sn", sn), []).append((vdate * 10000 + vtime, step, off))
                    finally:
                        eccodes.codes_release(gid)
                    continue

                ed = hdr[7]
                if ed == 1 and len(hdr) >= 36:
                    raw_len = int.from_bytes(hdr[4:7], "big")
                    if not (raw_len & 0x800000) and raw_len >= 64:
                        s1 = hdr[8:]
                        table = s1[3]
                        param = s1[8]
                        yoc = s1[12]
                        mon = s1[13]
                        day = s1[14]
                        hr = s1[15]
                        mn = s1[16]
                        unit = s1[17]
                        p1 = s1[18]
                        p2 = s1[19]
                        tri = s1[20]
                        cent = s1[24]
                        # Time unit 1 = hours, time range indicator 0/1/10 -> step = p1 (or p2 if tri==4)
                        if unit == 1 and tri in (0, 1, 2, 4, 10):
                            step_h = p2 if tri == 4 else p1
                            yr = (cent - 1) * 100 + yoc
                            vdt = datetime(yr, mon, day, hr, mn) + timedelta(hours=step_h)
                            v_int = int(vdt.strftime("%Y%m%d%H%M"))
                            raw_by_key.setdefault(("g1", table, param), []).append((v_int, step_h, off))
                            f.seek(off + raw_len)
                            continue

                # GRIB2 or large GRIB1 (>8 MB) or uncommon time-range fallback
                f.seek(off)
                gid = eccodes.codes_grib_new_from_file(f, headers_only=True)
                if gid is None:
                    break
                try:
                    sn = str(eccodes.codes_get(gid, "shortName"))
                    vdate = int(eccodes.codes_get(gid, "validityDate"))
                    vtime = int(eccodes.codes_get(gid, "validityTime"))
                    step = int(eccodes.codes_get(gid, "step"))
                    raw_by_key.setdefault(("sn", sn), []).append((vdate * 10000 + vtime, step, off))
                finally:
                    eccodes.codes_release(gid)

        # Resolve (table, param) -> shortName via 1 eccodes header read per unique variable
        by_var: dict[str, list[tuple[int, int, int]]] = {}
        with open(path, "rb") as f:
            for key, entries in raw_by_key.items():
                if key[0] == "sn":
                    sn = key[1]
                else:
                    f.seek(entries[0][2])
                    gid = eccodes.codes_grib_new_from_file(f, headers_only=True)
                    try:
                        sn = str(eccodes.codes_get(gid, "shortName"))
                    finally:
                        eccodes.codes_release(gid)
                by_var.setdefault(GRIB_SHORT_NAMES.get(sn, sn), []).extend(entries)

        for sn, entries in by_var.items():
            entries.sort(key=lambda x: (x[0], x[1]))
            dedup: dict[int, tuple[int, int, int]] = {}
            for e in entries:
                dedup[e[0]] = e
            by_var[sn] = [dedup[k] for k in sorted(dedup)]
        return by_var

    @staticmethod
    def _read_grib_var_by_offsets(path: pathlib.Path, entries: list[tuple[int, int, int]]) -> np.ndarray:
        """Read exactly one variable's messages directly by byte offset into a single contiguous float32 array.

        Avoids cfgrib/xarray 4-D sparse padding and multi-variable memory blowup:
        peak RAM is strictly `T * 1801 * 3600 * 4` bytes (~18.7 GB for a 744h month).
        """
        import eccodes

        n = len(entries)
        out: np.ndarray | None = None
        flip_lat = False
        lon_roll = 0
        tmp_frame: np.ndarray | None = None

        with open(path, "rb") as f:
            for i, (_, _, off) in enumerate(entries):
                f.seek(off)
                gid = eccodes.codes_grib_new_from_file(f, headers_only=False)
                if gid is None:
                    raise EOFError(f"unexpected EOF reading {path} at offset {off}")
                try:
                    if out is None:
                        ny = int(eccodes.codes_get(gid, "Nj"))
                        nx = int(eccodes.codes_get(gid, "Ni"))
                        lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                        lat1 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                        lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                        flip_lat = lat0 < lat1
                        if abs(lon0 % 360.0) > 1e-3:
                            lon_step = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
                            lons = np.mod(lon0 + np.arange(nx) * lon_step, 360.0)
                            lon_roll = int(np.argmin(np.minimum(lons, 360.0 - lons)))
                        out = np.empty((n, ny, nx), dtype=np.float32)
                        if flip_lat or lon_roll != 0:
                            tmp_frame = np.empty((ny, nx), dtype=np.float32)
                    miss = float(eccodes.codes_get(gid, "missingValue"))
                    vals = eccodes.codes_get_values(gid).astype(np.float32, copy=False).reshape(out.shape[1], out.shape[2])
                    if np.isfinite(miss):
                        vals = np.where(vals == miss, np.float32(np.nan), vals)
                    if flip_lat:
                        vals = vals[::-1, :]
                    if lon_roll != 0:
                        assert tmp_frame is not None
                        cut = out.shape[2] - lon_roll
                        tmp_frame[:, :cut] = vals[:, lon_roll:]
                        tmp_frame[:, cut:] = vals[:, :lon_roll]
                        out[i] = tmp_frame
                    else:
                        out[i] = vals
                finally:
                    eccodes.codes_release(gid)
        assert out is not None
        return out

    def iter_month_bundle(self, vars_list: list[str], year: int, month: int):
        """Download a multi-variable month GRIB once and yield `(short, array)` one variable at a time.

        Uses direct `eccodes` header-only offset indexing + per-variable seek decode
        so peak RAM stays strictly ~19 GB (zero cfgrib/xarray 4-D blowup) and a 50 GB
        multi-variable GRIB decodes in minutes instead of hours. That holds only while the
        caller drops each array before asking for the next one (`del arr` in the loop body).

        Before anything is decoded, every requested variable must be present with exactly
        the month's hours in order (`check_month_entries`), and every accumulated variable
        must have its seed valid at 23:00 UTC of the previous day; otherwise this raises.
        """
        import gc

        shorts = [era5land.resolve_var(v)[0] for v in vars_list]
        cds_names = [CDS_LONG_NAMES[s] for s in shorts]
        n_days = calendar.monthrange(year, month)[1]
        client = self._client()

        grib_main = self.scratch_dir / f"era5l_{year:04d}-{month:02d}_{len(shorts)}v.grib"
        if not (grib_main.exists() and grib_main.stat().st_size > 0):
            part = grib_main.with_suffix(".grib.part")
            part.unlink(missing_ok=True)
            req = {
                "variable": cds_names,
                "year": f"{year:04d}",
                "month": f"{month:02d}",
                "day": [f"{d:02d}" for d in range(1, n_days + 1)],
                "time": [f"{h:02d}:00" for h in range(24)],
                "data_format": "grib",
                "download_format": "unarchived",
            }
            client.retrieve("reanalysis-era5-land", req, str(part))
            part.replace(grib_main)
        grib_main_u = self._unwrap_grib(grib_main)

        acc_shorts = [s for s in shorts if era5land.VARIABLES[s]["accumulated"]]
        seeds: dict[str, np.ndarray] = {}
        grib_seed = None
        grib_seed_u = None
        try:
            if acc_shorts:
                prev_day = date(year, month, 1) - timedelta(days=1)
                grib_seed = self.scratch_dir / f"era5l_seed_{prev_day.isoformat()}_23z.grib"
                if not (grib_seed.exists() and grib_seed.stat().st_size > 0):
                    spart = grib_seed.with_suffix(".grib.part")
                    spart.unlink(missing_ok=True)
                    seed_req = {
                        "variable": [CDS_LONG_NAMES[s] for s in acc_shorts],
                        "year": f"{prev_day.year:04d}",
                        "month": f"{prev_day.month:02d}",
                        "day": f"{prev_day.day:02d}",
                        "time": ["23:00"],
                        "data_format": "grib",
                        "download_format": "unarchived",
                    }
                    client.retrieve("reanalysis-era5-land", seed_req, str(spart))
                    spart.replace(grib_seed)
                grib_seed_u = self._unwrap_grib(grib_seed)
                seed_idx = self._index_grib_offsets(grib_seed_u)
                seed_valid = _valid_int(datetime(prev_day.year, prev_day.month, prev_day.day, 23, 0))
                for s in acc_shorts:
                    if s not in seed_idx:
                        raise KeyError(f"seed variable {s!r} missing in {grib_seed_u}; found {sorted(seed_idx)}")
                    seed_entries = [e for e in seed_idx[s] if e[0] == seed_valid]
                    if not seed_entries:
                        raise ValueError(
                            f"CDS seed GRIB for {s} has no message valid at {_valid_str(seed_valid)}; "
                            f"found {[_valid_str(e[0]) for e in seed_idx[s][:4]]}"
                        )
                    seeds[s] = self._read_grib_var_by_offsets(grib_seed_u, seed_entries)[0]

            t_idx0 = time.perf_counter()
            main_idx = self._index_grib_offsets(grib_main_u)
            print(
                f"[cds] {year:04d}-{month:02d}: indexed {len(main_idx)} vars "
                f"in {time.perf_counter() - t_idx0:.2f}s",
                flush=True,
            )
            # Fail before decoding anything: de-accumulation reads the hour of day from the
            # position in the month, so the month must be whole and in order.
            for s in shorts:
                if s not in main_idx:
                    raise KeyError(f"variable {s!r} missing in {grib_main_u}; found {sorted(main_idx)}")
                check_month_entries(s, main_idx[s], year, month)
            for idx_v, s in enumerate(shorts, 1):
                spec = era5land.VARIABLES[s]
                t_v0 = time.perf_counter()
                arr = self._read_grib_var_by_offsets(grib_main_u, main_idx[s])
                if spec["accumulated"]:
                    scale = (1.0 / 3600.0) if spec.get("energy_flux") else 1.0
                    nonneg = not bool(spec["signed"])
                    thr = float(spec.get("dry_below", 0.0)) if nonneg else 0.0
                    arr = era5land.deaccumulate_hourly(
                        arr,
                        start_hour=0,
                        prev_23utc=seeds.get(s),
                        nonneg=nonneg,
                        clip_threshold=thr,
                        scale=scale,
                        inplace=True,
                    )
                else:
                    arr = arr.astype(np.float32, copy=False)
                print(
                    f"[cds] {year:04d}-{month:02d}: decoded {s} ({idx_v}/{len(shorts)}) "
                    f"shape={arr.shape} in {time.perf_counter() - t_v0:.1f}s",
                    flush=True,
                )
                yield s, arr
                del arr
                gc.collect()
        finally:
            for p in (grib_main, grib_main_u, grib_seed, grib_seed_u):
                if p is not None and p.exists():
                    p.unlink(missing_ok=True)

    def load_static_lai_year(self, leap_year: int = 2020) -> dict[str, np.ndarray]:
        """Download daily 12:00 UTC `lai_hv` & `lai_lv` across one leap year (366 days) in ONE CDS request."""
        import cfgrib

        grib_lai = self.scratch_dir / f"era5l_lai_static_{leap_year}.grib"
        grib_lai_u = None
        client = self._client()
        req = {
            "variable": [CDS_LONG_NAMES["lai_hv"], CDS_LONG_NAMES["lai_lv"]],
            "year": f"{leap_year:04d}",
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": ["12:00"],
            "data_format": "grib",
            "download_format": "unarchived",
        }
        try:
            client.retrieve("reanalysis-era5-land", req, str(grib_lai))
            grib_lai_u = self._unwrap_grib(grib_lai)
            dsets = cfgrib.open_datasets(str(grib_lai_u), backend_kwargs={"indexpath": ""})
            return {
                "lai_hv": self._extract_var(dsets, "lai_hv").astype(np.float32, copy=False),
                "lai_lv": self._extract_var(dsets, "lai_lv").astype(np.float32, copy=False),
            }
        finally:
            for p in (grib_lai, grib_lai_u):
                if p is not None:
                    p.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# Resumable private/public Hugging Face dataset uploader
# ----------------------------------------------------------------------

def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


class HFUploader:
    """Resumable, verified batch uploader to a Hugging Face dataset repository."""

    def __init__(self, repo_id: str, *, require_private: bool = False):
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.api = HfApi()
        info = self.api.dataset_info(repo_id)
        self.private = bool(getattr(info, "private", False))
        if require_private and not self.private:
            raise RuntimeError(f"refusing to upload: HF repo {repo_id!r} is NOT private")
        self.existing: set[str] = set(self.api.list_repo_files(repo_id, repo_type="dataset"))

    def has_all(self, rel_paths: list[str]) -> bool:
        return all(p in self.existing for p in rel_paths)

    def upload_files(
        self,
        local_to_repo: list[tuple[pathlib.Path, str]],
        *,
        commit_message: str,
        delete_local: bool = False,
    ) -> str:
        from huggingface_hub import CommitOperationAdd

        ops = [
            CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path))
            for local_path, repo_path in local_to_repo
        ]
        info = self.api.create_commit(
            repo_id=self.repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message=commit_message,
        )
        for local_path, repo_path in local_to_repo:
            self.existing.add(repo_path)
            if delete_local and local_path.exists():
                local_path.unlink()
        return str(getattr(info, "oid", "ok"))


def build_static_lai(
    out_dir: pathlib.Path,
    *,
    leap_year: int = 2020,
    profiles: list[str] = ("standard",),
    threads: int = 8,
    cds_source: CDSGribSource | None = None,
    uploader: HFUploader | None = None,
    delete_after_upload: bool = False,
) -> list[dict[str, Any]]:
    """Download 1 leap year of daily `lai_hv`/`lai_lv` and pack 366-day static NVPK tables."""
    _backend.set_encoder("rust")
    src = cds_source or CDSGribSource()
    profs = [p for p in profiles if p in era5land.PROFILES] or ["standard"]
    wanted_rels = [f"static/{prof}/{v}_366d.nvpk" for v in era5land.STATIC_VARS for prof in profs]
    if uploader is not None and uploader.has_all(wanted_rels):
        return [{"path": r, "status": "skipped_remote"} for r in wanted_rels]

    lai_map = src.load_static_lai_year(leap_year=leap_year)
    out_rows: list[dict[str, Any]] = []
    to_upload: list[tuple[pathlib.Path, str]] = []
    for var, arr in lai_map.items():
        for prof in profs:
            rel = f"static/{prof}/{var}_366d.nvpk"
            dest = pathlib.Path(out_dir) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".nvpk.tmp")
            meta = era5land.pack_static_lai(
                tmp, arr, var, profile=prof, threads=threads,
                attrs={
                    "leap_year_source": int(leap_year),
                    "source_provider": "cds-grib",
                    "grid_orientation": "lat:+90..-90,lon:0..359.9",
                    "license": COPERNICUS_LICENSE,
                    "attribution": COPERNICUS_ATTRIBUTION,
                },
            )
            with cloudpack.CloudPack(tmp, backend="rust") as pk:
                pk.verify()
            tmp.replace(dest)
            to_upload.append((dest, rel))
            out_rows.append({
                "var": var, "profile": prof, "rel_path": rel,
                "bytes": int(dest.stat().st_size), "base_bytes": int(meta.get("base_bytes", 0)),
                "sha256": _sha256_file(dest), "status": "built",
            })
    if uploader is not None and to_upload:
        manifest_path = pathlib.Path(out_dir) / "manifests" / "static_lai.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"leap_year": leap_year, "files": out_rows}, indent=2) + "\n")
        to_upload.append((manifest_path, "manifests/static_lai.json"))
        commit_id = uploader.upload_files(
            to_upload, commit_message=f"Add 366-day static LAI ({leap_year})", delete_local=delete_after_upload
        )
        for row in out_rows:
            row["commit"] = commit_id
    return out_rows


# ----------------------------------------------------------------------
# Resumable one-pass multi-tier NVPK month builder
# ----------------------------------------------------------------------

def profiles_for_var(var: str, requested: tuple[str, ...] | list[str]) -> list[str]:
    """Resolve profiles to pack for `var`.

    Pass `"auto"` in `requested` to emit `compact` + `standard` for every variable plus
    `fine` exclusively for the 5 recommended threshold/gradient variables
    (`t2m`, `d2m`, `tp`, `swvl1`, `stl1`).
    """
    short, spec = era5land.resolve_var(var)
    if "auto" in requested:
        out = ["compact", "standard"]
        if spec.get("recommended_fine"):
            out.append("fine")
        return out
    return [p for p in requested if p in era5land.PROFILES]


def manifest_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows as they are published in a manifest: without `path`, the builder's local
    absolute path, which is only needed to find the file for upload."""
    return [{k: v for k, v in row.items() if k != "path"} for row in rows]


def _month_rel_path(short: str, prof: str, year: int, month: int) -> str:
    return f"{prof}/{short}/{short}_{year:04d}-{month:02d}.nvpk"


def _existing_pack_row(dest: pathlib.Path, short: str, prof: str, year: int, month: int) -> dict[str, Any]:
    """The row of a month pack that is already on disk (status `skipped_exists`).

    Opens the pack header to refuse one that does not hold the month's hours (it would
    otherwise be uploaded and listed as a full month), and hashes the file.
    """
    n_hours = month_hours(year, month)[2]
    with cloudpack.CloudPack(dest, backend="rust") as pk:
        shape = tuple(pk.shape)
        base_bytes = None
        if pk.progressive_stride is not None and "base_length" in (pk.index.dtype.names or ()):
            base_bytes = int(pk.index["base_length"].sum())
    if len(shape) != 3 or shape[0] != n_hours:
        raise ValueError(
            f"existing pack {dest.name} ({prof}) has shape {shape}, expected {n_hours} hours for "
            f"{year:04d}-{month:02d}; delete it or rebuild with overwrite"
        )
    row: dict[str, Any] = {
        "var": short,
        "profile": prof,
        "rel_path": _month_rel_path(short, prof, year, month),
        "path": str(dest),
        "status": "skipped_exists",
        "bytes": int(dest.stat().st_size),
        "sha256": _sha256_file(dest),
    }
    if base_bytes is not None:
        row["base_bytes"] = base_bytes
    return row


def local_month_rows(
    var: str,
    year: int,
    month: int,
    out_dir: pathlib.Path,
    profiles: list[str],
) -> list[dict[str, Any]] | None:
    """Rows for a variable-month whose packs are all in `out_dir` already, else `None`.

    The rows are the ones `pack_month_array` would return without building anything
    (status `skipped_exists`), so a month that is packed but not yet uploaded can be
    uploaded, with a manifest of all its tiers, without downloading the source again.
    """
    short, _ = era5land.resolve_var(var)
    dests = [pathlib.Path(out_dir) / _month_rel_path(short, prof, year, month) for prof in profiles]
    if not dests or not all(d.is_file() for d in dests):
        return None
    return [_existing_pack_row(d, short, prof, year, month) for d, prof in zip(dests, profiles)]


def pack_month_array(
    arr: np.ndarray,
    var: str,
    year: int,
    month: int,
    out_dir: pathlib.Path,
    *,
    profiles: list[str],
    source_name: str,
    threads: int = 8,
    verify: bool = True,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Pack one canonical hourly `(T, 1801, 3600)` array into all requested tiers in ONE pass.

    `T` must be the number of hours in `year`-`month`: a shorter or longer array is refused,
    so a truncated month is never written under a full month's name. A tier whose pack is
    already in `out_dir` is not rebuilt (unless `overwrite`); its row has status
    `skipped_exists` and the same `rel_path`, `path`, `bytes` and `sha256` as a built one.
    """
    short, _ = era5land.resolve_var(var)
    n_hours = month_hours(year, month)[2]
    shape = np.shape(arr)
    if len(shape) != 3 or shape[0] != n_hours:
        raise ValueError(
            f"{short} {year:04d}-{month:02d}: expected an hourly (T, Y, X) array with T={n_hours} "
            f"(the hours in that month), got shape {tuple(shape)}"
        )
    written: list[dict[str, Any]] = []
    _backend.set_encoder("rust")

    for prof in profiles:
        dest = pathlib.Path(out_dir) / prof / short / f"{short}_{year:04d}-{month:02d}.nvpk"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not overwrite:
            written.append(_existing_pack_row(dest, short, prof, year, month))
            continue

        tmp = dest.with_suffix(".nvpk.tmp")
        t0 = time.perf_counter()
        meta = era5land.pack_era5land(
            tmp,
            arr,
            short,
            profile=prof,
            chunks=era5land.DEFAULT_CHUNKS,
            order="spatial-major",
            progressive=era5land.DEFAULT_PROGRESSIVE,
            deaccumulate=False,  # already de-accumulated by source loader
            threads=threads,
            attrs={
                "year": int(year),
                "month": int(month),
                "source_provider": source_name,
                "grid_orientation": "lat:+90..-90,lon:0..359.9",
                "license": COPERNICUS_LICENSE,
                "attribution": COPERNICUS_ATTRIBUTION,
            },
        )
        if verify:
            with cloudpack.CloudPack(tmp, backend="rust") as pk:
                pk.verify()
        tmp.replace(dest)
        dt = time.perf_counter() - t0
        written.append({
            "var": short,
            "profile": prof,
            "rel_path": _month_rel_path(short, prof, year, month),
            "path": str(dest),
            "status": "built",
            "bytes": int(dest.stat().st_size),
            "base_bytes": int(meta.get("base_bytes", 0)),
            "sha256": _sha256_file(dest),
            "encode_s": round(dt, 2),
        })
    return written


def build_plan(
    vars_list: list[str],
    start_ym: str,
    end_ym: str,
    *,
    profiles: list[str],
    prefer_eodc: bool = False,
) -> dict[str, Any]:
    """Dry-run plan showing exact source routing, month count, and CDS request count."""
    months = iter_months(start_ym, end_ym)
    routing: dict[str, list[str]] = {"arco": [], "eodc": [], "cds": []}
    tier_counts: dict[str, int] = {}
    for v in vars_list:
        short, spec = era5land.resolve_var(v)
        if spec.get("static_climatology"):
            continue
        src = default_source_for(short, prefer_eodc=prefer_eodc)
        routing[src].append(short)
        for p in profiles_for_var(short, profiles):
            tier_counts[p] = tier_counts.get(p, 0) + len(months)
    return {
        "start": start_ym,
        "end": end_ym,
        "months": len(months),
        "routing": routing,
        "cds_bundled_requests": len(months) * (2 if routing["cds"] else 0),  # 1 month + 1 23z seed
        "packs_to_build": tier_counts,
        "total_packs": sum(tier_counts.values()),
    }


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description="ERA5-Land unified ingest & one-pass multi-tier NVPK builder")
    p.add_argument("--vars", nargs="+", default=list(era5land.TIER1_VARS + era5land.TIER2_VARS))
    p.add_argument("--start", required=True, help="Start month YYYY-MM (e.g. 1979-01)")
    p.add_argument("--end", required=True, help="End month YYYY-MM (e.g. 2026-11)")
    p.add_argument("--profiles", nargs="+", default=["auto"], help="compact standard fine, or 'auto'")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("era5land_packs"))
    p.add_argument("--source", choices=("auto", "arco", "eodc", "cds"), default="auto")
    p.add_argument("--prefer-eodc", action="store_true", help="Route t2m/stl1/swvl1/sde to anonymous EODC")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    p.add_argument("--dl-threads", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--hf-repo", default=None, help="Optional HF dataset repo id (e.g. pgodlews/neve-era5-land)")
    p.add_argument("--allow-public-hf", action="store_true", help="Allow upload to a non-private HF repo")
    p.add_argument("--delete-after-upload", action="store_true", help="Delete local .nvpk after confirmed HF commit")
    p.add_argument("--static-lai", action="store_true", help="Also build 366-day static lai_hv/lai_lv tables")
    p.add_argument("--plan", action="store_true", help="Print dry-run ingest plan and exit")
    args = p.parse_args(argv)

    if args.plan:
        print(json.dumps(build_plan(args.vars, args.start, args.end, profiles=args.profiles, prefer_eodc=args.prefer_eodc), indent=2))
        return

    uploader = HFUploader(args.hf_repo, require_private=not args.allow_public_hf) if args.hf_repo else None
    if uploader is not None:
        print(f"HF uploader ready: {uploader.repo_id} (private={uploader.private}, existing_files={len(uploader.existing)})", flush=True)

    months = iter_months(args.start, args.end)
    arco_src: ECMWFArcoSource | None = None
    eodc_src: EODCSource | None = None
    cds_src: CDSGribSource | None = None

    if args.static_lai:
        cds_src = cds_src or CDSGribSource()
        lai_res = build_static_lai(
            args.out, profiles=["compact", "standard"] if "auto" in args.profiles else args.profiles,
            threads=args.threads, cds_source=cds_src, uploader=uploader,
            delete_after_upload=args.delete_after_upload,
        )
        print("Static LAI:", lai_res, flush=True)

    def _is_done(v: str, year: int, month: int, profs: list[str]) -> bool:
        """Nothing is owed for this variable-month: with an uploader, the Hub has every
        pack; without one, the output directory has."""
        if args.overwrite:
            return False
        rels = [_month_rel_path(v, prof, year, month) for prof in profs]
        if uploader is not None:
            return uploader.has_all(rels)
        return all((args.out / r).exists() for r in rels)

    def _upload_batch(v: str, year: int, month: int, res: list[dict[str, Any]], source_name: str) -> None:
        """Upload every pack of `res` that was built in this run or that the Hub lacks,
        with a manifest listing all of `res` (every tier of the variable-month)."""
        if uploader is None:
            return
        to_up: list[tuple[pathlib.Path, str]] = []
        for item in res:
            if item["status"] == "built" or item["rel_path"] not in uploader.existing:
                to_up.append((pathlib.Path(item["path"]), item["rel_path"]))
        if not to_up:
            return
        man_rel = f"manifests/{v}/{v}_{year:04d}-{month:02d}.json"
        man_local = args.out / man_rel
        man_local.parent.mkdir(parents=True, exist_ok=True)
        man_local.write_text(json.dumps({
            "dataset": "era5-land", "var": v, "year": year, "month": month,
            "source_provider": source_name, "license": COPERNICUS_LICENSE,
            "attribution": COPERNICUS_ATTRIBUTION, "files": manifest_rows(res),
        }, indent=2) + "\n")
        to_up.append((man_local, man_rel))
        oid = uploader.upload_files(
            to_up, commit_message=f"Add {v} {year:04d}-{month:02d} ({len(res)} tiers)",
            delete_local=args.delete_after_upload,
        )
        print(f"  uploaded {v} {year:04d}-{month:02d} -> HF commit {oid[:10]}", flush=True)

    def _upload_owed(v: str, year: int, month: int, profs: list[str], source_name: str) -> bool:
        """If every pack of this variable-month is already in the output directory and only
        the upload is owed, upload them (no download) and return True."""
        if uploader is None or args.overwrite:
            return False
        rows = local_month_rows(v, year, month, args.out, profs)
        if rows is None:
            return False
        # The packs say where they came from, which may not be today's routing.
        with cloudpack.CloudPack(rows[0]["path"], backend="rust") as pk:
            source_name = str(pk.attrs.get("source_provider", source_name))
        print(f"[{year:04d}-{month:02d}] {v}: packed locally, upload owed (no download)", flush=True)
        _upload_batch(v, year, month, rows, source_name)
        return True

    for year, month in months:
        t0_utc, _, n_hours = month_hours(year, month)
        # Group variables by resolved source for this month
        by_src: dict[str, list[str]] = {"arco": [], "eodc": [], "cds": []}
        for v in args.vars:
            short, spec = era5land.resolve_var(v)
            if spec.get("static_climatology"):
                continue
            src = default_source_for(short, prefer_eodc=args.prefer_eodc) if args.source == "auto" else args.source
            by_src[src].append(short)

        # 1. Bundled CDS GRIB variables (one multi-var request per month!)
        cds_todo: list[str] = []
        for v in by_src["cds"]:
            profs = profiles_for_var(v, args.profiles)
            if _is_done(v, year, month, profs) or _upload_owed(v, year, month, profs, "cds-grib"):
                continue
            cds_todo.append(v)
        if cds_todo:
            if cds_src is None:
                cds_src = CDSGribSource()
            print(f"[{year:04d}-{month:02d}] CDS GRIB bundle ({len(cds_todo)} vars): {cds_todo}", flush=True)
            # One variable in memory at a time: the iterator decodes the next variable only
            # after this loop body has dropped the previous array.
            for v, arr in cds_src.iter_month_bundle(cds_todo, year, month):
                res = pack_month_array(
                    arr, v, year, month, args.out,
                    profiles=profiles_for_var(v, args.profiles),
                    source_name="cds-grib",
                    threads=args.threads,
                    overwrite=args.overwrite,
                )
                del arr
                print(f"  packed {v}: {[(r['profile'], r['status'], r.get('bytes')) for r in res]}", flush=True)
                _upload_batch(v, year, month, res, "cds-grib")

        # 2. ECMWF ARCO & EODC variables (streamed one variable-month at a time -> pack all tiers)
        for src_key in ("eodc", "arco"):
            for v in by_src[src_key]:
                profs = profiles_for_var(v, args.profiles)
                src_label = f"ecmwf-{src_key}" if src_key == "arco" else "eodc-icechunk"
                if _is_done(v, year, month, profs):
                    print(f"[{year:04d}-{month:02d}] {v} ({src_key}): already complete, skipping", flush=True)
                    continue
                if _upload_owed(v, year, month, profs, src_label):
                    continue
                t_dl = time.perf_counter()
                if src_key == "arco":
                    if arco_src is None:
                        arco_src = ECMWFArcoSource(dl_threads=args.dl_threads)
                    arr = arco_src.load_hours(v, t0_utc, n_hours)
                else:
                    if eodc_src is None:
                        eodc_src = EODCSource(dl_threads=args.dl_threads)
                    arr = eodc_src.load_hours(v, t0_utc, n_hours)
                dl_s = time.perf_counter() - t_dl
                res = pack_month_array(
                    arr, v, year, month, args.out,
                    profiles=profs,
                    source_name=src_label,
                    threads=args.threads,
                    overwrite=args.overwrite,
                )
                del arr
                print(
                    f"[{year:04d}-{month:02d}] {v:5s} ({src_key}) dl={dl_s:.1f}s -> "
                    f"{[(r['profile'], round(r.get('bytes', 0)/1e6, 1), r.get('encode_s')) for r in res]}",
                    flush=True,
                )
                _upload_batch(v, year, month, res, src_label)


if __name__ == "__main__":
    main()
