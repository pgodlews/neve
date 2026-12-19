"""Névé: error-bounded compression of ERA5. Reading: neve.open_dataset(...); training
data: neve.training (NeveDataset for PyTorch, NeveStream for NumPy/JAX)."""
from .backend import get_backend, set_backend  # noqa: F401  (decoder: "rust" or "numba")


def open_dataset(*args, **kwargs):
    """Open Névé ERA5 as an xarray.Dataset; see neve.dataset.open_dataset."""
    from .dataset import open_dataset as _open
    return _open(*args, **kwargs)


def profiles():
    """{profile: {variable: error bound}} for every published profile."""
    from .dataset import profiles as _profiles
    return _profiles()


def write_pack(*args, **kwargs):
    """Write a 2-D or 3-D array to a generic NVPK cloud pack; see neve.cloudpack.write_pack."""
    from .cloudpack import write_pack as _write_pack
    return _write_pack(*args, **kwargs)


def open_pack(*args, **kwargs):
    """Open a generic NVPK cloud pack (local or HTTP/S3/R2/HF); see neve.cloudpack.CloudPack."""
    from .cloudpack import CloudPack
    return CloudPack(*args, **kwargs)


def open_pack_xarray(*args, **kwargs):
    """Open an NVPK cloud pack directly as an xarray.DataArray (eager preview or lazy Dask)."""
    from .xarray_io import open_pack_xarray as _open_pack_xarray
    return _open_pack_xarray(*args, **kwargs)


def profile_array(*args, **kwargs):
    """Inspect a 2-D or 3-D grid and report compression & retrieval trade-offs."""
    from .profile import profile_array as _profile_array
    return _profile_array(*args, **kwargs)


def profile_network(*args, **kwargs):
    """What serving a pack costs on each host (Hugging Face by default), and how to read and lay it out there."""
    from .netprofile import profile_network as _profile_network
    return _profile_network(*args, **kwargs)
