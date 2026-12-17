# Fetch one day of ERA5-Land tp from EODC exactly as exp/era5land_pilot.py does (float64 -> float32).
import sys, time, numpy as np, icechunk, xarray as xr
from concurrent.futures import ThreadPoolExecutor
day, out = sys.argv[1], sys.argv[2]
t0 = time.time()
storage = icechunk.s3_storage(bucket="era5land", prefix="v1", region="default",
    endpoint_url="https://objects.eodc.eu", force_path_style=True, anonymous=True)
repo = icechunk.Repository.open(storage)
session = repo.readonly_session(branch="main")
ds = xr.open_zarr(session.store, group="space/pressure_precipitation/0", consolidated=False)
da = ds["tp"].sel(time=slice(f"{day}T00:00:00", f"{day}T23:00:00"))
n = da.sizes["time"]
arr = np.empty((n, da.sizes["latitude"], da.sizes["longitude"]), np.float32)
def f(i):
    arr[i:i+4] = da.isel(time=slice(i, i+4)).values.astype(np.float32, copy=False)
with ThreadPoolExecutor(6) as p:
    list(p.map(f, range(0, n, 4)))
np.save(out, arr)
print(day, arr.shape, "valid frac", float((~np.isnan(arr)).mean()), "secs", round(time.time()-t0, 1))
