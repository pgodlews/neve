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
