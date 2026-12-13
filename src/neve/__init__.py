"""Névé compresses scientific grids and provides access to the Névé ERA5 dataset."""
from .backend import get_backend, set_backend  # noqa: F401  (decoder: "rust" or "numba")
from .array import array_info, compress_array, decompress_array  # noqa: F401
from .precision import spectral_bounds, surface_bounds, surface_change  # noqa: F401


def open_dataset(*args, **kwargs):
    """Open Névé ERA5 as an xarray.Dataset; see neve.dataset.open_dataset."""
    from .dataset import open_dataset as _open
    return _open(*args, **kwargs)


def profiles():
    """{profile: {variable: error bound}} for every published profile."""
    from .dataset import profiles as _profiles
    return _profiles()
