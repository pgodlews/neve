"""Lazy Dask/xarray adapter for generic `NVPK` cloud packs (`neve.cloudpack.CloudPack`).

Supports both:
  * `preview=True`  -> eager 1-GET coarse preview `xarray.DataArray` for fast browsing
  * `preview=False` -> lazy chunk-aligned Dask `xarray.DataArray` where `.isel`/`.sel`
                       fetches only touched chunks over HTTP Range and reuses any
                       progressive base blobs cached during preview.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .cloudpack import CloudPack


class _CloudPackArray:
    """Minimal array-like adapter exposing `shape`, `ndim`, `dtype`, `__getitem__` to Dask."""

    def __init__(self, pack: CloudPack):
        self.pack = pack
        self.shape = pack.shape
        self.ndim = pack.rank
        self.dtype = np.dtype(np.float32)

    def __getitem__(self, key):
        return self.pack.read(key)


def to_xarray(
    pack: CloudPack,
    *,
    preview: bool = False,
    name: str | None = None,
    coords: dict[str, Any] | None = None,
):
    """Wrap an open `CloudPack` as an `xarray.DataArray`.

    If `preview=True` (progressive packs only), decodes the 1-GET coarse preview
    and strides any supplied coordinates by `pack.progressive_stride`.
    If `preview=False`, returns a lazy Dask-backed `DataArray` aligned to `pack.chunks`.
    """
    import dask.array as da
    import xarray as xr

    dims = pack.axes
    if coords is None and pack.geo is not None:  # place coordinates from attrs["geo"]
        g = pack.geo.grid
        coords = {dims[-1]: g.x, dims[-2]: g.y}
        if g.levels is not None and len(dims) == 3:
            coords[dims[0]] = g.levels.centres
    var_name = name or pack.attrs.get("var") or pack.attrs.get("name") or "data"
    attrs = dict(pack.attrs)
    attrs.setdefault("neve_format", pack.header.get("format", "nvpk-1"))
    attrs.setdefault("neve_order", pack.order)
    attrs.setdefault("neve_bound", pack.bound)

    if preview:
        stride = pack.progressive_stride
        if stride is None:
            raise ValueError("preview=True requires a progressive NVPK pack")
        data = pack.read_preview()
        xr_coords = {}
        if coords:
            for dim, vals in coords.items():
                arr_c = np.asarray(vals)
                xr_coords[dim] = arr_c[::stride]
        attrs["neve_preview_stride"] = stride
        return xr.DataArray(data, dims=dims, coords=xr_coords or None, name=var_name, attrs=attrs)

    lazy = da.from_array(_CloudPackArray(pack), chunks=pack.chunks, name=f"nvpk-{id(pack)}")
    return xr.DataArray(lazy, dims=dims, coords=coords, name=var_name, attrs=attrs)


def open_pack_xarray(
    src,
    *,
    preview: bool = False,
    name: str | None = None,
    coords: dict[str, Any] | None = None,
    backend: str | None = None,
):
    """Open an `NVPK` pack (local path or HTTP/S3/R2/HF URL) directly as an `xarray.DataArray`."""
    pk = CloudPack(src, backend=backend)
    return to_xarray(pk, preview=preview, name=name, coords=coords)
