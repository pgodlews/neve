"""The land mask drawn on the maps: where ERA5 sea-surface temperature is undefined
(land and inland water) on the 0.25° grid, packed into landmask.npz (about 20 kB).
Coastlines are its 0.5 contour, so they are ERA5's own 0.25° coastline: blocky up
close, but no extra download or mapping library.

Rebuild (reads one global SST hour from Hugging Face):
    python -m neve.mcp.landmask
"""
import pathlib

import numpy as np

PATH = pathlib.Path(__file__).with_name("landmask.npz")
_MASK = None


def load():
    """(721, 1440) bool, True on land; rows 90..-90 N, columns 0..359.75 E."""
    global _MASK
    if _MASK is None:
        z = np.load(PATH)
        _MASK = np.unpackbits(z["bits"])[: 721 * 1440].reshape(721, 1440).astype(bool)
    return _MASK


def build(day="2010-01-01T00"):
    import neve
    ds = neve.open_dataset("era5", variables=["sst"], start=day, end=day, lazy=False)
    land = ~np.isfinite(ds["sea_surface_temperature"].values[0])
    np.savez_compressed(PATH, bits=np.packbits(land), source=f"ERA5 SST undefined, {day} UTC")
    return land


if __name__ == "__main__":
    m = build()
    print(f"{PATH}: {PATH.stat().st_size} bytes, land fraction {m.mean():.3f}")
