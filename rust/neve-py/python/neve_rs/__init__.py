"""Fast decoder for Névé ERA5 month packs: Python bindings to the Rust `neve-decode`.

    import neve_rs
    p = neve_rs.Pack("tier2/t2m/1979/1979-01.e5c")
    day = p.read(days=[0])                                   # (24, 721, 1440) float32
    box = p.read(hours=(30, 54), lat=(35, 72), lon=(350, 40))  # crosses 0 E
    t = p.tile(133, 0)                                       # (24, 46, 90)
    month = p.tile_days(133, range(p.n_days))                # one place, whole month

Every call releases the GIL and decodes its (tile, day) blobs in parallel on
`threads` threads (default: all cores). Values are bit-identical to the Python
reference decoder (`neve.pack.Pack`), NaN where ERA5 has no value.

`neve` uses this module automatically when it is installed (`pip install "neve[fast]"`).
"""
import json

import numpy as np

from ._neve_rs import (HAS_VOXEL_BOUNDS, NX, NY, CloudPack, IntegrityError, Pack as _Pack, __version__,
                       decode_blobs, decode_into, decode_progressive_bases, decode_progressive_full,
                       default_threads, tiles)

try:                                    # the encoder (neve-encode), in builds that have it
    from ._neve_rs import (encode_day, encode_progressive, encode_safe, encode_wetdry,
                           zstd_compress19, zstd_version)
    HAS_ENCODER = True
except ImportError:
    HAS_ENCODER = False

try:                                    # coordinate helpers (neve-geo), from 0.5.0
    from ._neve_rs import (HAS_GEO, GeoTileIndex, geo_bng_parse, geo_bng_refs, geo_bng_tiles,
                           geo_supported, geo_transform)
except ImportError:
    HAS_GEO = False

__all__ = ["Pack", "CloudPack", "decode_into", "decode_blobs", "decode_progressive_bases",
           "decode_progressive_full", "default_threads", "tiles", "IntegrityError",
           "HAS_VOXEL_BOUNDS", "LAT", "LON", "lat_rows", "lon_cols", "NY", "NX", "__version__",
           "HAS_ENCODER"]
if HAS_GEO:
    __all__ += ["HAS_GEO", "GeoTileIndex", "geo_transform", "geo_supported", "geo_bng_refs",
                "geo_bng_tiles", "geo_bng_parse"]
if HAS_ENCODER:
    __all__ += ["encode_safe", "encode_progressive", "encode_wetdry", "encode_day",
                "zstd_version", "zstd_compress19"]

LAT = np.linspace(90.0, -90.0, NY)
LON = np.arange(NX) * 0.25


def lat_rows(lat=None):
    """(south, north) in degrees -> (y0, y1) grid rows, end exclusive (90 N is row 0)."""
    if lat is None:
        return 0, NY
    yi = np.flatnonzero((LAT >= min(lat)) & (LAT <= max(lat)))
    if len(yi) == 0:
        raise ValueError(f"lat={lat} contains no grid rows")
    return int(yi[0]), int(yi[-1]) + 1


def lon_cols(lon=None):
    """(west, east) in degrees -> grid column indexes going east from `west`, wrapping at
    0/360 (e.g. (350, 10)). A span of 360 degrees or more is the whole circle."""
    if lon is None:
        return np.arange(NX)
    a, b = float(lon[0]), float(lon[1])
    if abs(b - a) >= 360:
        return np.arange(NX)
    lo = a % 360
    span = (b - a) % 360
    idx = np.flatnonzero(((LON - lo) % 360) <= span + 1e-9)
    return idx[np.argsort((LON[idx] - lo) % 360, kind="stable")]


class Pack(_Pack):
    """A month pack (.e5c) on the local file system: Pack(path, check_digest=True)."""

    @property
    def header(self):
        return json.loads(self.header_json)

    def read(self, days=None, hours=None, lat=None, lon=None, threads=None):
        """Decode days (indexes in the month, default all) or hours ((start, end) month-hour
        indexes, end exclusive) over the whole globe or a lat/lon box in degrees.
        Returns (hours, rows, cols) float32; see `coords` for the latitudes/longitudes."""
        rows = lat_rows(lat)
        cols = lon_cols(lon)
        return self.read_index(days=None if days is None else [int(d) for d in days],
                               hours=None if hours is None else (int(hours[0]), int(hours[1])),
                               rows=rows, cols=[int(c) for c in cols], threads=threads)

    @staticmethod
    def coords(lat=None, lon=None):
        """(latitudes, longitudes) of `read(lat=..., lon=...)`."""
        y0, y1 = lat_rows(lat)
        return LAT[y0:y1], LON[lon_cols(lon)]

    def tile_days(self, t, days, threads=None):
        return super().tile_days(int(t), [int(d) for d in days], threads)

    def read_tiles(self, tiles, days=None, threads=None):
        return super().read_tiles([int(t) for t in tiles],
                                  None if days is None else [int(d) for d in days], threads)
