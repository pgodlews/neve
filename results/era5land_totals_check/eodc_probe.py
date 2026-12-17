import icechunk, xarray as xr, time
t0=time.time()
storage = icechunk.s3_storage(bucket="era5land", prefix="v1", region="default",
    endpoint_url="https://objects.eodc.eu", force_path_style=True, anonymous=True)
repo = icechunk.Repository.open(storage)
session = repo.readonly_session(branch="main")
ds = xr.open_zarr(session.store, group="space/pressure_precipitation/0", consolidated=False)
print(ds)
print(ds["tp"].encoding)
print(ds["tp"].attrs)
print(ds.latitude.values[:3], ds.latitude.values[-3:], ds.longitude.values[:3], ds.longitude.values[-3:])
print(time.time()-t0)
