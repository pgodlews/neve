"""Fetch a contiguous week of global hourly ERA5 single-level fields from
Google's public ARCO-ERA5 store (anonymous) into one float32 .npy per variable.

usage: fetch_week.py OUT_DIR [START] [HOURS] [var,var,...]
"""
import sys, time, json, pathlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, xarray as xr, pandas as pd

STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
# short name -> ARCO name. Chosen to cover different kinds of field:
# smooth (t2m, msl), rough (wind, gust), bounded (tcc), sparse/skewed (tp, sd),
# masked (sst, swh), accumulated + diurnal (ssrd), heavy-tailed (cape).
VARS = {
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "skt": "skin_temperature",
    "sst": "sea_surface_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "u100": "100m_u_component_of_wind",
    "v100": "100m_v_component_of_wind",
    "i10fg": "instantaneous_10m_wind_gust",
    "msl": "mean_sea_level_pressure",
    "sp": "surface_pressure",
    "tcc": "total_cloud_cover",
    "tp": "total_precipitation",
    "sd": "snow_depth",
    "tcwv": "total_column_water_vapour",
    "ssrd": "surface_solar_radiation_downwards",
    "cape": "convective_available_potential_energy",
    "swh": "significant_height_of_combined_wind_waves_and_swell",
}

def main():
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2025-01-20T00")
    hours = int(sys.argv[3]) if len(sys.argv) > 3 else 168
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else list(VARS)
    end = start + pd.Timedelta(hours=hours - 1)
    ds = xr.open_zarr(STORE, chunks=None, storage_options=dict(token="anon"))
    ds = ds.sel(time=slice(start, end))
    meta = dict(source=STORE, start=str(start), hours=hours,
                lat=ds.latitude.values.tolist()[:1] + ds.latitude.values.tolist()[-1:],
                lon=ds.longitude.values.tolist()[:1] + ds.longitude.values.tolist()[-1:],
                shape=None, vars={})

    def one(item):
        short, name = item
        f = out / f"{short}.npy"
        if f.exists():
            return short, "cached"
        t = time.time()
        a = ds[name].values.astype(np.float32)
        tmp = out / f".{short}.npy"
        np.save(tmp, a); tmp.rename(f)
        attrs = {k: str(v) for k, v in ds[name].attrs.items() if k in ("units", "long_name")}
        meta["vars"][short] = dict(arco=name, nan_frac=float(np.isnan(a).mean()), **attrs)
        meta["shape"] = list(a.shape)
        return short, f"{a.nbytes/1e6:.0f} MB in {time.time()-t:.0f}s"

    with ThreadPoolExecutor(6) as ex:
        for short, msg in ex.map(one, [(k, VARS[k]) for k in only]):
            print(short, msg, flush=True)
    m = out / "meta.json"
    old = json.loads(m.read_text()) if m.exists() else {"vars": {}}
    old["vars"].update(meta["vars"]); meta["vars"] = old["vars"]
    m.write_text(json.dumps(meta, indent=1))

if __name__ == "__main__":
    main()
