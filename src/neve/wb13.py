"""WeatherBench 2 / WeatherNext 2 (13-level, 0.25 deg, 6-hourly) ERA5 NVPK pipeline.

Packs the exact 14 time-varying variables (6 atmospheric x 13 pressure levels = 78
channels + 8 surface variables including 100m winds) and 2 static fields required
by Google DeepMind's WeatherNext 2 (Hugging Face Transformers) and WeatherBench 2.

Sources (both public GCS buckets in `us-central1`, CC-BY-4.0 / Copernicus C3S):
  - WeatherBench 2 Zarr:
      gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr
      (6 atmospheric vars x 13 levels, 6 surface vars, 2 static fields)
  - Google ARCO-ERA5 Zarr:
      gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3
      (100m_u_component_of_wind, 100m_v_component_of_wind — required by
      weathernext-community/weathernext2/config.json but absent from WB2)

Per-level error bounds are calibrated directly to WeatherNext 2's own
`diffs_stddev_by_level` (6-hour step standard deviation from
`weathernext-community/weathernext2/preprocessor_config.json`), guaranteeing
uniform normalized precision across all 86 channels despite 4+ orders of
magnitude vertical dynamic range in specific humidity and vertical velocity.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import gc
import json
import math
import os
import pathlib
import time
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from . import backend as _backend, cloudpack as _cp
from .era5land_ingest import COPERNICUS_ATTRIBUTION as C3S_ATTRIBUTION, HFUploader, _sha256_file

WB2_HTTPS = (
    "https://storage.googleapis.com/weatherbench2/datasets/era5/"
    "1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
)
ARCO_HTTPS = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3"
)

WB2_EPOCH = dt.datetime(1959, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
ARCO_EPOCH = dt.datetime(1900, 1, 1, 0, 0, tzinfo=dt.timezone.utc)

GRID_SHAPE = (721, 1440)  # lat 90.0..-90.0 step -0.25, lon 0.0..359.75 step 0.25
CHUNKS_3D = (8, 256, 256)  # 183 x 18 = 3,294 chunks/yr -> 154 KiB index -> 1-GET open & 1-GET 2-frame read
CHUNKS_2D = (256, 256)
PROGRESSIVE_STRIDE = 4

PRESSURE_LEVELS: tuple[int, ...] = (
    50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000
)

ATMOSPHERIC_VARS: tuple[str, ...] = (
    "temperature",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_humidity",
)

WB2_SURFACE_VARS: tuple[str, ...] = (
    "2m_temperature",
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "sea_surface_temperature",
    "total_precipitation_6hr",
)

ARCO_SURFACE_VARS: tuple[str, ...] = (
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
)

SURFACE_VARS: tuple[str, ...] = WB2_SURFACE_VARS + ARCO_SURFACE_VARS

STATIC_VARS: tuple[str, ...] = (
    "geopotential_at_surface",
    "land_sea_mask",
)

# Exact 6-hour difference standard deviations from weathernext-community/weathernext2/preprocessor_config.json
WN2_DIFFS_STDDEV_BY_LEVEL: dict[str, list[float] | float] = {
    "temperature": [
        1.2651878840541229, 1.0789105561930832, 1.1282617300622761,
        1.5405761676649259, 1.5081619943983546, 1.239358283160938,
        1.335626602751505, 1.4027901056018761, 1.3721788518852183,
        1.3738485486921121, 1.6144387398522824, 1.7438315300334615,
        1.8471319863115858,
    ],
    "geopotential": [
        206.88442396928045, 189.8381035111522, 212.54846403275388,
        258.096555936811, 305.433700108044, 321.67797653429494,
        287.5500853017669, 239.3412680255088, 206.08297299899954,
        189.48475010808139, 189.59518717026674, 198.7134607578307,
        210.54082143481966,
    ],
    "u_component_of_wind": [
        2.6892472402651473, 2.7285660846360744, 3.2043343161120483,
        4.190904529894584, 5.315607396208148, 5.742644770378758,
        5.036749760180084, 4.016421627568388, 3.3735121650295445,
        3.052916893601753, 3.0694188284039616, 3.1904707868983384,
        2.439142802673995,
    ],
    "v_component_of_wind": [
        2.9728879786316855, 3.014730331328867, 3.6121010246572154,
        4.912630407837334, 6.362866406225139, 6.891528904266095,
        6.035505599468126, 4.779611657158412, 3.9406896719882454,
        3.48184678020705, 3.4309960485424966, 3.6038215166961316,
        2.719821133740157,
    ],
    "vertical_velocity": [
        0.016622444962875193, 0.03279800343481829, 0.06485680797519774,
        0.099686194524111, 0.13318656691716832, 0.16992798136446097,
        0.22968228479149413, 0.25544030962378106, 0.26666977444672557,
        0.27335643727809705, 0.2506542768758355, 0.18982759329980023,
        0.08671152419431256,
    ],
    "specific_humidity": [
        4.6648426263989086e-08, 1.6358086270252938e-07, 1.471214517401307e-06,
        9.761340576329602e-06, 3.410155411034937e-05, 7.351664717275939e-05,
        0.0002151321707813298, 0.00042616843128736594, 0.000646339009346108,
        0.0008848491883248863, 0.0011419059623143967, 0.0009328165278634082,
        0.000740506846072479,
    ],
    "2m_temperature": 2.5883234840491407,
    "mean_sea_level_pressure": 267.0929164007011,
    "10m_u_component_of_wind": 2.2499901294404236,
    "10m_v_component_of_wind": 2.477609082148393,
    "100m_u_component_of_wind": 2.8724644772751793,
    "100m_v_component_of_wind": 3.1648334389975545,
    "sea_surface_temperature": 0.08692196775243116,
    "total_precipitation_6hr": 0.0018540753884510068,
}

UNITS: dict[str, str] = {
    "temperature": "K",
    "geopotential": "m**2 s**-2",
    "u_component_of_wind": "m s**-1",
    "v_component_of_wind": "m s**-1",
    "vertical_velocity": "Pa s**-1",
    "specific_humidity": "kg kg**-1",
    "2m_temperature": "K",
    "mean_sea_level_pressure": "Pa",
    "10m_u_component_of_wind": "m s**-1",
    "10m_v_component_of_wind": "m s**-1",
    "100m_u_component_of_wind": "m s**-1",
    "100m_v_component_of_wind": "m s**-1",
    "sea_surface_temperature": "K",
    "total_precipitation_6hr": "m",
    "geopotential_at_surface": "m**2 s**-2",
    "land_sea_mask": "(0 - 1)",
}

TIER_DIFF_FRACTION: dict[str, float] = {
    "standard": 0.04,  # max err = 4% of 6h step sigma (RMS ~2.3% of 6h sigma)
    "compact": 0.12,   # max err = 12% of 6h step sigma (RMS ~6.9% of 6h sigma)
}

SURFACE_BOUNDS: dict[str, dict[str, dict[str, Any]]] = {
    "2m_temperature": {
        "standard": {"eb": 0.05},
        "compact": {"eb": 0.15},
    },
    "mean_sea_level_pressure": {
        "standard": {"eb": 10.0},
        "compact": {"eb": 30.0},
    },
    "10m_u_component_of_wind": {
        "standard": {"eb": 0.10},
        "compact": {"eb": 0.25},
    },
    "10m_v_component_of_wind": {
        "standard": {"eb": 0.10},
        "compact": {"eb": 0.25},
    },
    "100m_u_component_of_wind": {
        "standard": {"eb": 0.12},
        "compact": {"eb": 0.35},
    },
    "100m_v_component_of_wind": {
        "standard": {"eb": 0.12},
        "compact": {"eb": 0.35},
    },
    "sea_surface_temperature": {
        "standard": {"eb": 0.02},
        "compact": {"eb": 0.05},
    },
    "total_precipitation_6hr": {
        "standard": {"eb": 5e-5, "lo": 0.0, "exact_zero": True, "mass_correct": True},
        "compact": {"eb": 2e-4, "lo": 0.0, "exact_zero": True, "mass_correct": True},
    },
}

STATIC_BOUNDS: dict[str, dict[str, Any]] = {
    "geopotential_at_surface": {"eb": 1.0},
    "land_sea_mask": {"eb": 1e-4, "lo": 0.0, "hi": 1.0},
}


def _round_sig(x: float, sig: int = 2) -> float:
    if x == 0.0:
        return 0.0
    exp = math.floor(math.log10(abs(x)))
    return round(x, sig - 1 - exp)


def preset_for(var: str, tier: str, level_hpa: int | None = None) -> dict[str, Any]:
    """Return CloudPack encoding preset dict for a WB13 variable/level/tier."""
    if var in STATIC_BOUNDS:
        return dict(STATIC_BOUNDS[var])
    if tier not in TIER_DIFF_FRACTION:
        raise ValueError(f"unknown tier {tier!r}; expected {tuple(TIER_DIFF_FRACTION)}")
    if var in SURFACE_BOUNDS:
        return dict(SURFACE_BOUNDS[var][tier])
    if var in ATMOSPHERIC_VARS:
        if level_hpa is None:
            raise ValueError(f"level_hpa is required for atmospheric variable {var!r}")
        idx = PRESSURE_LEVELS.index(int(level_hpa))
        sigma6 = float(WN2_DIFFS_STDDEV_BY_LEVEL[var][idx])  # type: ignore[index]
        eb = _round_sig(TIER_DIFF_FRACTION[tier] * sigma6, sig=2)
        out: dict[str, Any] = {"eb": eb}
        if var == "specific_humidity":
            out["lo"] = 0.0
        return out
    raise ValueError(f"unknown WB13 variable {var!r}")


def year_time_range(year: int, *, include_next_00z: bool = True) -> tuple[dt.datetime, int]:
    """Return `(start_utc, n_frames)` for 6-hourly frames covering `year`.

    With `include_next_00z=True`, a non-leap year has 1,461 frames
    (`YYYY-01-01T00:00Z` through `(YYYY+1)-01-01T00:00Z` inclusive) so every
    6h/24h step inside `year` has a target frame.
    """
    t0 = dt.datetime(year, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    t1 = dt.datetime(year + 1, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    hours = int((t1 - t0).total_seconds() // 3600)
    n_frames = hours // 6 + (1 if include_next_00z else 0)
    return t0, n_frames


def wb2_time_indices(year: int, *, include_next_00z: bool = True) -> list[int]:
    t0, n = year_time_range(year, include_next_00z=include_next_00z)
    start_idx = int((t0 - WB2_EPOCH).total_seconds() // 3600) // 6
    return [start_idx + i for i in range(n)]


def arco_time_indices(year: int, *, include_next_00z: bool = True) -> list[int]:
    t0, n = year_time_range(year, include_next_00z=include_next_00z)
    start_hr = int((t0 - ARCO_EPOCH).total_seconds() // 3600)
    return [start_hr + 6 * i for i in range(n)]


def repo_relpath(var: str, tier: str, year: int, level_hpa: int | None = None) -> str:
    if var in STATIC_VARS:
        return f"static/{var}.nvpk"
    if level_hpa is not None:
        return f"{tier}/{var}/{var}_{int(level_hpa)}hPa_{year}.nvpk"
    return f"{tier}/{var}/{var}_{year}.nvpk"


# ----------------------------------------------------------------------
# Direct HTTP/1.1 Blosc GCS Zarr Reader (zero zarr/aiohttp overhead)
# ----------------------------------------------------------------------

class GCSZarrSource:
    """Fast parallel reader for public GCS Zarr v2 stores (`weatherbench2`, `arco-era5`)."""

    def __init__(self, base_url: str, *, workers: int = 32, timeout: float = 30.0):
        import numcodecs

        self.base_url = base_url.rstrip("/")
        self.workers = int(workers)
        self.timeout = float(timeout)
        self.session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=max(64, workers * 2),
            pool_maxsize=max(64, workers * 2),
            max_retries=3,
        )
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        r = self.session.get(f"{self.base_url}/.zmetadata", timeout=self.timeout)
        r.raise_for_status()
        self.meta: dict[str, Any] = r.json()["metadata"]
        self._numcodecs = numcodecs

    def _codec(self, var: str):
        za = self.meta[f"{var}/.zarray"]
        comp = za.get("compressor")
        return self._numcodecs.get_codec(comp) if comp else None

    def _fetch_chunk(self, url: str, codec, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                r = self.session.get(url, timeout=self.timeout)
                r.raise_for_status()
                raw = r.content
                if codec is not None:
                    raw = codec.decode(raw)
                return np.frombuffer(raw, dtype=dtype).reshape(shape)
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"failed fetching {url}: {last_err}")

    def read_static_2d(self, var: str) -> np.ndarray:
        za = self.meta[f"{var}/.zarray"]
        dtype = np.dtype(za["dtype"])
        shape = tuple(int(d) for d in za["shape"])
        codec = self._codec(var)
        arr = self._fetch_chunk(f"{self.base_url}/{var}/0.0", codec, dtype, shape)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def read_surface_series(self, var: str, t_indices: list[int]) -> np.ndarray:
        za = self.meta[f"{var}/.zarray"]
        dtype = np.dtype(za["dtype"])
        chunk_shape = tuple(int(d) for d in za["chunks"])  # (1, 721, 1440)
        assert chunk_shape == (1, *GRID_SHAPE), f"unexpected chunk shape {chunk_shape} for {var}"
        codec = self._codec(var)
        out = np.empty((len(t_indices), *GRID_SHAPE), dtype=np.float32)

        def _one(pos: int, tidx: int) -> None:
            url = f"{self.base_url}/{var}/{tidx}.0.0"
            arr = self._fetch_chunk(url, codec, dtype, chunk_shape)
            out[pos] = arr[0]

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futs = [pool.submit(_one, pos, tidx) for pos, tidx in enumerate(t_indices)]
            for f in as_completed(futs):
                f.result()
        return out

    def read_atmospheric_all_levels(
        self,
        var: str,
        t_indices: list[int],
        *,
        memmap_dir: pathlib.Path | None = None,
    ) -> list[np.ndarray]:
        """Download all 13 levels of `var` in ONE single GCS pass.

        Returns a list of 13 arrays, each shape `(len(t_indices), 721, 1440)` float32,
        ordered by `PRESSURE_LEVELS`.
        """
        za = self.meta[f"{var}/.zarray"]
        dtype = np.dtype(za["dtype"])
        chunk_shape = tuple(int(d) for d in za["chunks"])  # (1, 13, 721, 1440)
        assert chunk_shape == (1, len(PRESSURE_LEVELS), *GRID_SHAPE), (
            f"unexpected chunk shape {chunk_shape} for {var}"
        )
        codec = self._codec(var)
        n_t = len(t_indices)
        bufs: list[np.ndarray] = []
        for lvl in PRESSURE_LEVELS:
            if memmap_dir is not None:
                mm_path = memmap_dir / f"{var}_{lvl}hPa.f32"
                buf = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n_t, *GRID_SHAPE))
            else:
                buf = np.empty((n_t, *GRID_SHAPE), dtype=np.float32)
            bufs.append(buf)

        def _one(pos: int, tidx: int) -> None:
            url = f"{self.base_url}/{var}/{tidx}.0.0.0"
            arr = self._fetch_chunk(url, codec, dtype, chunk_shape)[0]  # (13, 721, 1440)
            for li in range(len(PRESSURE_LEVELS)):
                bufs[li][pos] = arr[li]

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futs = [pool.submit(_one, pos, tidx) for pos, tidx in enumerate(t_indices)]
            for f in as_completed(futs):
                f.result()
        return bufs


# ----------------------------------------------------------------------
# Packing helpers
# ----------------------------------------------------------------------

def pack_wb13_channel(
    data: np.ndarray,
    path: str | pathlib.Path,
    *,
    var: str,
    tier: str,
    year: int,
    level_hpa: int | None = None,
    include_next_00z: bool = True,
    source_url: str = WB2_HTTPS,
    threads: int | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Encode one 3-D `(T, 721, 1440)` or 2-D `(721, 1440)` WB13 channel into NVPK."""
    _backend.set_encoder("rust")
    spec = preset_for(var, tier, level_hpa=level_hpa)
    is_static = var in STATIC_VARS

    t0_utc, _ = year_time_range(year, include_next_00z=include_next_00z)
    attrs: dict[str, Any] = {
        "variable": var,
        "units": UNITS.get(var, ""),
        "dataset": "ERA5-WB13 (WeatherBench 2 / WeatherNext 2)",
        "tier": "static" if is_static else tier,
        "source_url": source_url,
        "license": "Copernicus C3S License (CC-BY-4.0 compatible)",
        "attribution": C3S_ATTRIBUTION,
        "lat_start": 90.0,
        "lat_step": -0.25,
        "lon_start": 0.0,
        "lon_step": 0.25,
    }
    if not is_static:
        attrs["year"] = int(year)
        attrs["time_start"] = t0_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        attrs["time_step_hours"] = 6
        attrs["n_frames"] = int(data.shape[0])
    if level_hpa is not None:
        attrs["level_hpa"] = int(level_hpa)
        idx = PRESSURE_LEVELS.index(int(level_hpa))
        sigma6 = float(WN2_DIFFS_STDDEV_BY_LEVEL[var][idx])  # type: ignore[index]
        attrs["wn2_diffs_stddev_6h"] = sigma6
        attrs["eb_fraction_of_6h_sigma"] = float(spec["eb"]) / sigma6
    elif var in WN2_DIFFS_STDDEV_BY_LEVEL:
        sigma6 = float(WN2_DIFFS_STDDEV_BY_LEVEL[var])  # type: ignore[arg-type]
        attrs["wn2_diffs_stddev_6h"] = sigma6
        attrs["eb_fraction_of_6h_sigma"] = float(spec["eb"]) / sigma6

    arr = np.asarray(data, dtype=np.float32)
    if spec.get("exact_zero"):
        # Clean tiny negative GRIB/interpolation noise before EWD2 wet/dry masking
        arr = np.where(arr < 0.0, 0.0, arr).astype(np.float32, copy=False)

    n_threads = int(threads) if threads is not None else max(1, os.cpu_count() or 1)
    t_enc = time.perf_counter()
    if is_static:
        summary = _cp.write_pack(
            path,
            arr,
            eb=float(spec["eb"]),
            lo=float(spec.get("lo", -np.inf)),
            hi=float(spec.get("hi", np.inf)),
            chunks=CHUNKS_2D,
            order="spatial-major",
            axes=("latitude", "longitude"),
            attrs=attrs,
            encoder="rust",
            threads=n_threads,
            verify=verify,
        )
    else:
        summary = _cp.write_pack(
            path,
            arr,
            eb=float(spec["eb"]),
            lo=float(spec.get("lo", -np.inf)),
            hi=float(spec.get("hi", np.inf)),
            exact_zero=bool(spec.get("exact_zero", False)),
            mass_correct=bool(spec.get("mass_correct", True)),
            chunks=CHUNKS_3D,
            order="axis0-major",
            base_order="axis0-major",
            progressive=PROGRESSIVE_STRIDE,
            axes=("time", "latitude", "longitude"),
            attrs=attrs,
            encoder="rust",
            threads=n_threads,
            verify=verify,
        )
    summary["encode_seconds"] = round(time.perf_counter() - t_enc, 3)
    summary["variable"] = var
    summary["tier"] = "static" if is_static else tier
    if level_hpa is not None:
        summary["level_hpa"] = int(level_hpa)
    summary["eb"] = float(spec["eb"])
    summary["sha256"] = _sha256_file(pathlib.Path(path))
    return summary


# ----------------------------------------------------------------------
# WeatherNext 2 Drop-in xarray Loader (live HF / local NVPK)
# ----------------------------------------------------------------------

def open_weathernext2(
    root: str = "hf://datasets/pgodlews/neve-era5-wb13",
    *,
    tier: str = "standard",
    year: int = 2022,
    time_slice: slice | int = slice(0, 2),
    ascending_lat: bool = True,
    include_precip: bool = True,
    workers: int = 16,
):
    """Load WeatherNext 2 initial conditions directly from remote HF or local NVPK packs.

    Returns an `xarray.Dataset` containing all 6 atmospheric variables stacked across
    the 13 `level` coordinates `[50..1000]` hPa, all 7 input surface variables
    (+ optional `total_precipitation_6hr`), and the 2 static fields
    (`geopotential_at_surface`, `land_sea_mask`).

    When `ascending_lat=True` (default), latitude is flipped to `-90..+90` to match
    Hugging Face `WeatherNext2FeatureExtractor`.
    """
    import xarray as xr

    root = root.rstrip("/")
    if isinstance(time_slice, int):
        ts = slice(time_slice, time_slice + 1)
    else:
        ts = time_slice

    t0_utc, n_total = year_time_range(year, include_next_00z=True)
    idx_list = range(*ts.indices(n_total))
    times = np.array(
        [np.datetime64(t0_utc.replace(tzinfo=None) + dt.timedelta(hours=6 * i), "ns") for i in idx_list]
    )

    surf_vars = list(SURFACE_VARS) if include_precip else [v for v in SURFACE_VARS if v != "total_precipitation_6hr"]
    tasks: list[tuple[str, int | None, str]] = []
    for v in ATMOSPHERIC_VARS:
        for lvl in PRESSURE_LEVELS:
            tasks.append((v, lvl, f"{root}/{repo_relpath(v, tier, year, lvl)}"))
    for v in surf_vars:
        tasks.append((v, None, f"{root}/{repo_relpath(v, tier, year)}"))
    for v in STATIC_VARS:
        tasks.append((v, None, f"{root}/{repo_relpath(v, 'static', year)}"))

    def _read_one(item: tuple[str, int | None, str]) -> tuple[str, int | None, np.ndarray]:
        v, lvl, uri = item
        with _cp.CloudPack(uri) as p:
            if v in STATIC_VARS:
                arr = p[:]
            else:
                arr = p[ts, :, :]
        return v, lvl, arr

    results: dict[tuple[str, int | None], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_read_one, item) for item in tasks]
        for f in as_completed(futs):
            v, lvl, arr = f.result()
            results[(v, lvl)] = arr

    lat = np.linspace(90.0, -90.0, GRID_SHAPE[0], dtype=np.float32)
    lon = np.linspace(0.0, 359.75, GRID_SHAPE[1], dtype=np.float32)
    if ascending_lat:
        lat = lat[::-1].copy()

    def _orient(a: np.ndarray) -> np.ndarray:
        if not ascending_lat:
            return a
        return a[..., ::-1, :].copy()

    data_vars: dict[str, Any] = {}
    for v in ATMOSPHERIC_VARS:
        # Stack to (time, level, latitude, longitude)
        stacked = np.stack([results[(v, lvl)] for lvl in PRESSURE_LEVELS], axis=1)
        data_vars[v] = (("time", "level", "latitude", "longitude"), _orient(stacked), {"units": UNITS[v]})
    for v in surf_vars:
        data_vars[v] = (("time", "latitude", "longitude"), _orient(results[(v, None)]), {"units": UNITS[v]})
    for v in STATIC_VARS:
        data_vars[v] = (("latitude", "longitude"), _orient(results[(v, None)]), {"units": UNITS[v]})

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": times,
            "level": np.array(PRESSURE_LEVELS, dtype=np.int64),
            "latitude": lat,
            "longitude": lon,
        },
        attrs={
            "source": root,
            "tier": tier,
            "year": year,
            "attribution": C3S_ATTRIBUTION,
        },
    )


class StreamingWB13Reader:
    """Persistent-handle streaming reader for real-time WeatherNext 2 inference/training.

    Keeps all 88 `CloudPack` handles open across reads (zero re-open latency) and
    caches decoded 8-frame (`CHUNKS_3D[0]`) slabs in an LRU dict so sequential
    6-hourly frames stream directly over HTTP Range GETs with real-time wire
    telemetry (`wire_bytes`, `http_gets`, `decode_s`, `cache_hit`).
    """

    def __init__(
        self,
        root: str = "hf://datasets/pgodlews/neve-era5-wb13",
        *,
        tier: str = "compact",
        year: int = 2022,
        ascending_lat: bool = True,
        include_precip: bool = True,
        workers: int = 24,
        max_cached_slabs: int = 2,
    ):
        from collections import OrderedDict
        from . import pack as _e5pack

        self.root = root.rstrip("/")
        self.tier = tier
        self.year = int(year)
        self.ascending_lat = bool(ascending_lat)
        self.workers = int(workers)
        self.max_cached_slabs = max(1, int(max_cached_slabs))
        self.surf_vars = list(SURFACE_VARS) if include_precip else [
            v for v in SURFACE_VARS if v != "total_precipitation_6hr"
        ]
        self.t0_utc, self.n_frames = year_time_range(self.year, include_next_00z=True)
        self.slab_len = CHUNKS_3D[0]
        self._e5pack = _e5pack
        self._slabs: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()
        self._chan_slabs: OrderedDict[tuple[str, int | None, int], np.ndarray] = OrderedDict()
        self.total_wire_bytes = 0
        self.total_http_gets = 0
        self.total_decode_s = 0.0

        tasks: list[tuple[str, int | None, str]] = []
        for v in ATMOSPHERIC_VARS:
            for lvl in PRESSURE_LEVELS:
                tasks.append((v, lvl, f"{self.root}/{repo_relpath(v, tier, year, lvl)}"))
        for v in self.surf_vars:
            tasks.append((v, None, f"{self.root}/{repo_relpath(v, tier, year)}"))
        for v in STATIC_VARS:
            tasks.append((v, None, f"{self.root}/{repo_relpath(v, 'static', year)}"))

        self._packs: dict[tuple[str, int | None], _cp.CloudPack] = {}
        self.static: dict[str, np.ndarray] = {}

        t0 = time.perf_counter()
        st = self._measure(lambda: self._open_all(tasks))
        self.open_seconds = time.perf_counter() - t0
        self.open_wire_bytes = st["bytes"]
        self.open_http_gets = st["gets"]

    def _measure(self, fn):
        st = {"gets": 0, "bytes": 0, "decode_s": 0.0}
        orig = self._e5pack._note

        def hooked(kind, **kw):
            if kind == "read":
                st["gets"] += int(kw.get("requests", 0))
                st["bytes"] += int(kw.get("bytes", 0))
            elif kind == "decode":
                st["decode_s"] += float(kw.get("seconds", 0.0))
            return orig(kind, **kw)

        self._e5pack._note = hooked
        try:
            st["result"] = fn()
        finally:
            self._e5pack._note = orig
        self.total_wire_bytes += st["bytes"]
        self.total_http_gets += st["gets"]
        self.total_decode_s += st["decode_s"]
        return st

    def _open_all(self, tasks: list[tuple[str, int | None, str]]) -> None:
        def _one(item):
            v, lvl, uri = item
            p = _cp.CloudPack(uri)
            static_arr = p[:] if v in STATIC_VARS else None
            return v, lvl, p, static_arr

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for v, lvl, p, static_arr in pool.map(_one, tasks):
                if v in STATIC_VARS:
                    assert static_arr is not None
                    self.static[v] = (static_arr[::-1, :].copy() if self.ascending_lat else static_arr.copy())
                    p.close()
                else:
                    self._packs[(v, lvl)] = p

    def close(self) -> None:
        for p in self._packs.values():
            p.close()
        self._packs.clear()
        self._slabs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def frame_timestamp(self, idx: int) -> dt.datetime:
        return self.t0_utc + dt.timedelta(hours=6 * int(idx))

    def _get_slab(self, slab_id: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if slab_id in self._slabs:
            self._slabs.move_to_end(slab_id)
            return self._slabs[slab_id], {"cache_hit": True, "bytes": 0, "gets": 0, "decode_s": 0.0, "wall_s": 0.0}

        t_start = slab_id * self.slab_len
        t_stop = min(self.n_frames, t_start + self.slab_len)
        ts = slice(t_start, t_stop)

        def _fetch_slab():
            def _one(kv):
                (v, lvl), p = kv
                return v, lvl, p[ts, :, :]

            raw: dict[tuple[str, int | None], np.ndarray] = {}
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for v, lvl, arr in pool.map(_one, self._packs.items()):
                    raw[(v, lvl)] = arr

            out: dict[str, np.ndarray] = {}
            for v in ATMOSPHERIC_VARS:
                stacked = np.stack([raw[(v, lvl)] for lvl in PRESSURE_LEVELS], axis=1)
                out[v] = stacked[..., ::-1, :].copy() if self.ascending_lat else stacked
            for v in self.surf_vars:
                a = raw[(v, None)]
                out[v] = a[..., ::-1, :].copy() if self.ascending_lat else a
            return out

        t0 = time.perf_counter()
        st = self._measure(_fetch_slab)
        wall_s = time.perf_counter() - t0
        slab = st["result"]
        self._slabs[slab_id] = slab
        while len(self._slabs) > self.max_cached_slabs:
            self._slabs.popitem(last=False)
        return slab, {
            "cache_hit": False,
            "bytes": st["bytes"],
            "gets": st["gets"],
            "decode_s": st["decode_s"],
            "wall_s": wall_s,
            "frames_in_slab": t_stop - t_start,
        }

    def read_frame(self, idx: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Read one 6-hourly frame `(all 86 channels)` + static fields and wire telemetry."""
        slab_id = idx // self.slab_len
        off = idx - slab_id * self.slab_len
        slab, meta = self._get_slab(slab_id)
        frame: dict[str, np.ndarray] = {k: v[off] for k, v in slab.items()}
        frame.update(self.static)
        return frame, meta

    def read_state(self, idx_t: int) -> tuple[dict[str, np.ndarray], int, dict[str, Any]]:
        """Read WeatherNext 2 2-frame conditioning state `(idx_t - 1, idx_t)` + target valid_time (epoch s)."""
        f0, m0 = self.read_frame(idx_t - 1)
        f1, m1 = self.read_frame(idx_t)
        state: dict[str, np.ndarray] = {}
        for v in ATMOSPHERIC_VARS:
            state[v] = np.stack([f0[v], f1[v]], axis=0)
        for v in self.surf_vars:
            state[v] = np.stack([f0[v], f1[v]], axis=0)
        for v in STATIC_VARS:
            state[v] = self.static[v]
        valid_epoch = int(self.frame_timestamp(idx_t + 1).timestamp())
        meta = {
            "bytes": m0["bytes"] + m1["bytes"],
            "gets": m0["gets"] + m1["gets"],
            "decode_s": m0["decode_s"] + m1["decode_s"],
            "wall_s": m0["wall_s"] + m1["wall_s"],
            "cache_hit": m0["cache_hit"] and m1["cache_hit"],
        }
        return state, valid_epoch, meta

    def read_channel_frame(self, var: str, idx: int, level_hpa: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Stream a single channel's 8-frame slab (cached in LRU so each 2-day slab fetches once)."""
        slab_id = idx // self.slab_len
        off = idx - slab_id * self.slab_len
        key = (var, level_hpa, slab_id)
        if key in self._chan_slabs:
            self._chan_slabs.move_to_end(key)
            return self._chan_slabs[key][off], {"cache_hit": True, "bytes": 0, "gets": 0, "decode_s": 0.0, "wall_s": 0.0}
        p = self._packs[(var, level_hpa)]
        t_start = slab_id * self.slab_len
        t_stop = min(self.n_frames, t_start + self.slab_len)
        t0 = time.perf_counter()
        st = self._measure(lambda: p[t_start:t_stop, :, :])
        arr = st["result"]
        if self.ascending_lat:
            arr = arr[..., ::-1, :].copy()
        self._chan_slabs[key] = arr
        while len(self._chan_slabs) > 16:
            self._chan_slabs.popitem(last=False)
        return arr[off], {
            "cache_hit": False,
            "bytes": st["bytes"],
            "gets": st["gets"],
            "decode_s": st["decode_s"],
            "wall_s": time.perf_counter() - t0,
        }


# ----------------------------------------------------------------------
# End-to-end CLI builder (GCP / OVH / local)
# ----------------------------------------------------------------------

def build_year(
    *,
    year: int = 2022,
    tiers: tuple[str, ...] = ("standard", "compact"),
    out_dir: pathlib.Path,
    repo_id: str | None = None,
    require_private: bool = True,
    delete_after_upload: bool = True,
    download_workers: int = 32,
    encode_threads: int | None = None,
    memmap_dir: pathlib.Path | None = None,
    variables: list[str] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if memmap_dir is not None:
        memmap_dir.mkdir(parents=True, exist_ok=True)

    uploader = HFUploader(repo_id, require_private=require_private) if repo_id else None
    wb_src = GCSZarrSource(WB2_HTTPS, workers=download_workers)
    arco_src = GCSZarrSource(ARCO_HTTPS, workers=download_workers)

    wb_idx = wb2_time_indices(year, include_next_00z=True)
    arco_idx = arco_time_indices(year, include_next_00z=True)
    print(
        f"[wb13] year={year} frames={len(wb_idx)} tiers={tiers} "
        f"repo={repo_id} private={uploader.private if uploader else None}",
        flush=True,
    )

    manifest_entries: list[dict[str, Any]] = []
    manifest_path = out_dir / f"wb13_{year}_summary.json"
    if manifest_path.exists():
        try:
            manifest_entries = json.loads(manifest_path.read_text()).get("files", [])
        except Exception:
            manifest_entries = []
    seen_rel = {e["repo_path"] for e in manifest_entries if "repo_path" in e}

    def _record(summary: dict[str, Any], rel: str) -> None:
        rec = dict(summary)
        rec["repo_path"] = rel
        if rel in seen_rel:
            manifest_entries[:] = [e for e in manifest_entries if e.get("repo_path") != rel]
        manifest_entries.append(rec)
        seen_rel.add(rel)

    selected = set(variables) if variables else None

    # 1. Static 2-D fields
    static_todo = [v for v in STATIC_VARS if selected is None or v in selected]
    if static_todo:
        rels = [repo_relpath(v, "static", year) for v in static_todo]
        if uploader and uploader.has_all(rels):
            print("[wb13] static fields already on HF, skipping", flush=True)
        else:
            batch: list[tuple[pathlib.Path, str]] = []
            for v in static_todo:
                rel = repo_relpath(v, "static", year)
                if uploader and uploader.has_all([rel]):
                    continue
                arr = wb_src.read_static_2d(v)
                local_p = out_dir / rel
                local_p.parent.mkdir(parents=True, exist_ok=True)
                s = pack_wb13_channel(
                    arr, local_p, var=v, tier="static", year=year,
                    source_url=WB2_HTTPS, threads=encode_threads, verify=True,
                )
                _record(s, rel)
                batch.append((local_p, rel))
                print(f"[wb13] static {v}: {s['total_bytes']/1e6:.2f} MB ({s['ratio']:.1f}x)", flush=True)
            if uploader and batch:
                cid = uploader.upload_files(
                    batch,
                    commit_message=f"Add WB13 static fields ({', '.join(static_todo)})",
                    delete_local=delete_after_upload,
                )
                print(f"[wb13] uploaded static batch -> commit {cid[:10]}", flush=True)

    # 2. Surface variables (6 WB2 + 2 ARCO)
    surf_todo = [v for v in SURFACE_VARS if selected is None or v in selected]
    for v in surf_todo:
        rels = [repo_relpath(v, tier, year) for tier in tiers]
        if uploader and uploader.has_all(rels):
            print(f"[wb13] surface {v} already on HF for {tiers}, skipping", flush=True)
            continue
        t_dl = time.perf_counter()
        if v in WB2_SURFACE_VARS:
            arr = wb_src.read_surface_series(v, wb_idx)
            src_url = WB2_HTTPS
        else:
            arr = arco_src.read_surface_series(v, arco_idx)
            src_url = ARCO_HTTPS
        dl_s = time.perf_counter() - t_dl
        print(f"[wb13] downloaded surface {v} {arr.shape} in {dl_s:.1f}s", flush=True)

        batch = []
        for tier in tiers:
            rel = repo_relpath(v, tier, year)
            if uploader and uploader.has_all([rel]):
                continue
            local_p = out_dir / rel
            local_p.parent.mkdir(parents=True, exist_ok=True)
            s = pack_wb13_channel(
                arr, local_p, var=v, tier=tier, year=year,
                source_url=src_url, threads=encode_threads, verify=True,
            )
            _record(s, rel)
            batch.append((local_p, rel))
            print(
                f"  {tier:8s} {v}: {s['total_bytes']/1e6:7.2f} MB "
                f"({s['ratio']:5.1f}x, {s['encode_seconds']:.1f}s, eb={s['eb']})",
                flush=True,
            )
        del arr
        gc.collect()
        if uploader and batch:
            cid = uploader.upload_files(
                batch,
                commit_message=f"Add WB13 {year} surface {v} ({', '.join(tiers)})",
                delete_local=delete_after_upload,
            )
            print(f"[wb13] uploaded {v} ({len(batch)} files) -> commit {cid[:10]}", flush=True)

    # 3. Atmospheric variables (6 vars x 13 pressure levels = 78 channels)
    atmo_todo = [v for v in ATMOSPHERIC_VARS if selected is None or v in selected]
    for v in atmo_todo:
        all_rels = [repo_relpath(v, tier, year, lvl) for lvl in PRESSURE_LEVELS for tier in tiers]
        if uploader and uploader.has_all(all_rels):
            print(f"[wb13] atmospheric {v} (13 levels) already on HF, skipping", flush=True)
            continue
        t_dl = time.perf_counter()
        lvl_bufs = wb_src.read_atmospheric_all_levels(v, wb_idx, memmap_dir=memmap_dir)
        dl_s = time.perf_counter() - t_dl
        print(f"[wb13] downloaded atmospheric {v} (13 x {lvl_bufs[0].shape}) in {dl_s:.1f}s", flush=True)

        batch = []
        for li, lvl in enumerate(PRESSURE_LEVELS):
            arr = lvl_bufs[li]
            for tier in tiers:
                rel = repo_relpath(v, tier, year, lvl)
                if uploader and uploader.has_all([rel]):
                    continue
                local_p = out_dir / rel
                local_p.parent.mkdir(parents=True, exist_ok=True)
                s = pack_wb13_channel(
                    arr, local_p, var=v, tier=tier, year=year, level_hpa=lvl,
                    source_url=WB2_HTTPS, threads=encode_threads, verify=True,
                )
                _record(s, rel)
                batch.append((local_p, rel))
                print(
                    f"  {tier:8s} {v}@{lvl:4d}hPa: {s['total_bytes']/1e6:7.2f} MB "
                    f"({s['ratio']:5.1f}x, {s['encode_seconds']:.1f}s, eb={s['eb']})",
                    flush=True,
                )
            # Release memory/memmap immediately after both tiers are encoded for this level
            lvl_bufs[li] = None  # type: ignore[assignment]
            del arr
            if memmap_dir is not None:
                (memmap_dir / f"{v}_{lvl}hPa.f32").unlink(missing_ok=True)
            gc.collect()

        if uploader and batch:
            cid = uploader.upload_files(
                batch,
                commit_message=f"Add WB13 {year} atmospheric {v} 13 levels ({', '.join(tiers)})",
                delete_local=delete_after_upload,
            )
            print(f"[wb13] uploaded {v} ({len(batch)} files) -> commit {cid[:10]}", flush=True)

    # 4. Write and upload summary manifest
    totals_by_tier: dict[str, dict[str, Any]] = {}
    for e in manifest_entries:
        t = e["tier"]
        d = totals_by_tier.setdefault(t, {"files": 0, "total_bytes": 0, "raw_bytes": 0})
        d["files"] += 1
        d["total_bytes"] += int(e["total_bytes"])
        d["raw_bytes"] += int(e["raw_bytes"])
    for d in totals_by_tier.values():
        d["total_gb"] = round(d["total_bytes"] / 1e9, 3)
        d["raw_gb"] = round(d["raw_bytes"] / 1e9, 3)
        d["ratio"] = round(d["raw_bytes"] / d["total_bytes"], 2) if d["total_bytes"] else 0.0

    manifest = {
        "dataset": "ERA5-WB13 (WeatherBench 2 / WeatherNext 2)",
        "year": year,
        "frames": len(wb_idx),
        "grid_shape": list(GRID_SHAPE),
        "pressure_levels_hpa": list(PRESSURE_LEVELS),
        "chunks_3d": list(CHUNKS_3D),
        "order": "axis0-major",
        "base_order": "axis0-major",
        "progressive_stride": PROGRESSIVE_STRIDE,
        "attribution": C3S_ATTRIBUTION,
        "totals_by_tier": totals_by_tier,
        "files": sorted(manifest_entries, key=lambda x: x["repo_path"]),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if uploader:
        rel_m = f"manifests/wb13_{year}_summary.json"
        cid = uploader.upload_files(
            [(manifest_path, rel_m)],
            commit_message=f"Add WB13 {year} summary manifest",
            delete_local=False,
        )
        print(f"[wb13] uploaded manifest {rel_m} -> commit {cid[:10]}", flush=True)
    print("[wb13] DONE totals:", json.dumps(totals_by_tier, indent=2), flush=True)
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build & upload ERA5-WB13 / WeatherNext 2 NVPK dataset.")
    p.add_argument("--year", type=int, default=2022)
    p.add_argument("--tiers", default="standard,compact")
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/neve_wb13"))
    p.add_argument("--memmap-dir", type=pathlib.Path, default=None)
    p.add_argument("--repo-id", default=None)
    p.add_argument("--allow-public", action="store_true")
    p.add_argument("--keep-local", action="store_true")
    p.add_argument("--download-workers", type=int, default=32)
    p.add_argument("--encode-threads", type=int, default=None)
    p.add_argument("--vars", default=None, help="Optional comma-separated variable filter.")
    args = p.parse_args(argv)

    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    variables = [v.strip() for v in args.vars.split(",") if v.strip()] if args.vars else None
    build_year(
        year=args.year,
        tiers=tiers,
        out_dir=args.out_dir,
        repo_id=args.repo_id,
        require_private=not args.allow_public,
        delete_after_upload=not args.keep_local,
        download_workers=args.download_workers,
        encode_threads=args.encode_threads,
        memmap_dir=args.memmap_dir,
        variables=variables,
    )


if __name__ == "__main__":
    main()
