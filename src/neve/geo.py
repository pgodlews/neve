"""Geospatial helpers for NVPK packs: where each cell is on the ground, and reading by place.

A pack stores an array; `attrs["geo"]` says where its last two axes lie (see CLOUD_PACK.md,
section 9). With it:

    pk = neve.open_pack(url)
    pk.geo.sample([530425], [180800])                          # easting, northing
    pk.geo.sample([-0.1219], [51.5111], crs="EPSG:4326")         # longitude, latitude
    w = pk.geo.read((530000, 180350, 531000, 181350))            # a box, NaN where not covered
    pk.geo.plan((530000, 180350, 531000, 181350))                # requests and bytes, no download

A point or box outside the pack costs no request: the reader knows the pack's extent from
the header it already has. Inside the pack, an empty chunk (all NaN) costs no request
either. Results say which of the three happened (`OK`, `NODATA`, `NOT_COVERED`).

A `Catalog` does the same over many packs (for example one per 10 km square). Its
manifest, one small JSON file, lists the tiles that exist, so a place with no tile is
answered from the manifest instead of by a 404 from the server.

Coordinates: British National Grid references (`bng_ref`, `bng_parse`, `bng_tile`) and
conversion between longitude/latitude and projected grids (`transform`). Built in:
EPSG:4326 / 4258 (longitude, latitude), 27700 (British National Grid), 2157 (Irish
Transverse Mercator), 32601-32660 / 32701-32760 (UTM) and 3857 (web maps). With pyproj
installed, `engine="auto"` uses it, and so any CRS it knows.

Accuracy of the built-in British National Grid: the projection is exact (well under 1 mm),
but the datum shift from WGS84/ETRS89 to OSGB36 is the Ordnance Survey's 7-parameter
Helmert, which is a few metres out in places. For metre-level grids where that matters,
install pyproj and let it fetch the OSTN15 grid (`pyproj.network.set_network_enabled(True)`,
or `projsync --file uk_os_OSTN15_NTv2_OSGBtoETRS.tif`); it is then within about 0.1 m.
Eastings and northings themselves never go through a datum shift.

Speed: with neve-rs 0.5 or later installed (`pip install "neve[fast]"`), the built-in
engine, the array forms of grid references (`bng_refs`, `bng_tiles`, `bng_parse_many`)
and catalogue lookups run in Rust on all cores, 5-40x faster on large arrays. Without
it they run in NumPy and agree with the Rust results to rounding (well under a
micrometre). NEVE_GEO_RUST=0 in the environment turns the Rust path off.
"""
from __future__ import annotations

import json
import math
import os
import posixpath
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "OK", "NODATA", "NOT_COVERED", "STATUS_NAMES", "NotCovered",
    "Grid", "Levels", "Samples", "Window", "GeoPack", "Catalog",
    "transform", "to_lonlat", "from_lonlat", "transform_bbox", "supported_crs",
    "bng_ref", "bng_parse", "bng_tile", "bng_refs", "bng_tiles", "bng_parse_many",
    "write_catalog", "open_catalog", "read_geotiff",
]

OK, NODATA, NOT_COVERED = 0, 1, 2
STATUS_NAMES = {OK: "ok", NODATA: "nodata", NOT_COVERED: "not_covered"}

_USE_RUST = os.environ.get("NEVE_GEO_RUST", "1").strip() != "0"


def _rs():
    """neve_rs when it has the geo functions (neve-rs 0.5 or later) and they are not
    turned off (NEVE_GEO_RUST=0), else None."""
    if not _USE_RUST:
        return None
    from . import backend
    m = backend.neve_rs()
    return m if m is not None and getattr(m, "HAS_GEO", False) else None


def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).ravel()


class NotCovered(LookupError):
    """The requested place is outside every pack asked; raised before any data request."""

    def __init__(self, message: str, *, covered_fraction: float = 0.0):
        super().__init__(message)
        self.covered_fraction = covered_fraction


# --------------------------------------------------------------------------------------
# Coordinate reference systems
# --------------------------------------------------------------------------------------

_WGS84 = (6378137.0, 1 / 298.257223563)
_GRS80 = (6378137.0, 1 / 298.257222101)
_AIRY1830 = (6377563.396, (6377563.396 - 6356256.909) / 6377563.396)
_ARCSEC = math.pi / (180 * 3600)
# Ordnance Survey, "A guide to coordinate systems in Great Britain": WGS84 -> OSGB36,
# position-vector convention (tx, ty, tz in m; rx, ry, rz in arc-seconds; s in ppm).
_HELMERT_WGS84_TO_OSGB36 = (-446.448, 125.157, -542.060, -0.1502, -0.2470, -0.8421, 20.4894)


class _TransverseMercator:
    """Krüger series to sixth order in n (Karney 2011): far below 1 mm within 3,900 km of the
    central meridian."""

    def __init__(self, ellipsoid, lat0, lon0, k0, e0, n0):
        a, f = ellipsoid
        n = f / (2 - f)
        self.e = math.sqrt(f * (2 - f))
        self.lon0, self.k0, self.E0, self.N0 = math.radians(lon0), k0, e0, n0
        self.A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64 + n**6 / 256)
        self.alpha = [
            n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16 + 41 * n**4 / 180 - 127 * n**5 / 288 + 7891 * n**6 / 37800,
            13 * n**2 / 48 - 3 * n**3 / 5 + 557 * n**4 / 1440 + 281 * n**5 / 630 - 1983433 * n**6 / 1935360,
            61 * n**3 / 240 - 103 * n**4 / 140 + 15061 * n**5 / 26880 + 167603 * n**6 / 181440,
            49561 * n**4 / 161280 - 179 * n**5 / 168 + 6601661 * n**6 / 7257600,
            34729 * n**5 / 80640 - 3418889 * n**6 / 1995840,
            212378941 * n**6 / 319334400,
        ]
        self.beta = [
            n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96 - n**4 / 360 - 81 * n**5 / 512 + 96199 * n**6 / 604800,
            n**2 / 48 + n**3 / 15 - 437 * n**4 / 1440 + 46 * n**5 / 105 - 1118711 * n**6 / 3870720,
            17 * n**3 / 480 - 37 * n**4 / 840 - 209 * n**5 / 4480 + 5569 * n**6 / 90720,
            4397 * n**4 / 161280 - 11 * n**5 / 504 - 830251 * n**6 / 7257600,
            4583 * n**5 / 161280 - 108847 * n**6 / 3991680,
            20648693 * n**6 / 638668800,
        ]
        xi0 = math.atan(self._tau_prime(math.tan(math.radians(lat0))))
        self.M0 = self.A * (xi0 + sum(al * math.sin(2 * j * xi0) for j, al in enumerate(self.alpha, 1)))

    def _tau_prime(self, tau):
        e = self.e
        sigma = np.sinh(e * np.arctanh(e * tau / np.sqrt(1 + tau * tau)))
        return tau * np.sqrt(1 + sigma * sigma) - sigma * np.sqrt(1 + tau * tau)

    def forward(self, lon, lat):
        lam = np.radians(lon) - self.lon0
        taup = self._tau_prime(np.tan(np.radians(lat)))
        xip = np.arctan2(taup, np.cos(lam))
        etap = np.arcsinh(np.sin(lam) / np.sqrt(taup * taup + np.cos(lam) ** 2))
        xi, eta = xip.copy(), etap.copy()
        for j, al in enumerate(self.alpha, 1):
            xi += al * np.sin(2 * j * xip) * np.cosh(2 * j * etap)
            eta += al * np.cos(2 * j * xip) * np.sinh(2 * j * etap)
        return self.E0 + self.k0 * self.A * eta, self.N0 + self.k0 * (self.A * xi - self.M0)

    def inverse(self, x, y):
        xi = ((np.asarray(y, float) - self.N0) / self.k0 + self.M0) / self.A
        eta = (np.asarray(x, float) - self.E0) / (self.k0 * self.A)
        xip, etap = xi.copy(), eta.copy()
        for j, be in enumerate(self.beta, 1):
            xip -= be * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
            etap -= be * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        taup = np.sin(xip) / np.sqrt(np.sinh(etap) ** 2 + np.cos(xip) ** 2)
        lam = np.arctan2(np.sinh(etap), np.cos(xip))
        e2 = self.e**2
        tau = taup.copy()
        for _ in range(6):  # Newton on tau'(tau) = taup; converges in 2-3 steps
            ti = self._tau_prime(tau)
            tau += (taup - ti) / np.sqrt(1 + ti * ti) * (1 + (1 - e2) * tau * tau) / ((1 - e2) * np.sqrt(1 + tau * tau))
        return np.degrees(lam + self.lon0), np.degrees(np.arctan(tau))


def _to_ecef(lon, lat, ellipsoid):
    a, f = ellipsoid
    e2 = f * (2 - f)
    lam, phi = np.radians(lon), np.radians(lat)
    nu = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    return np.stack([nu * np.cos(phi) * np.cos(lam), nu * np.cos(phi) * np.sin(lam), nu * (1 - e2) * np.sin(phi)])


def _from_ecef(xyz, ellipsoid):
    a, f = ellipsoid
    e2 = f * (2 - f)
    x, y, z = xyz
    p = np.hypot(x, y)
    phi = np.arctan2(z, p * (1 - e2))
    for _ in range(8):
        nu = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
        phi = np.arctan2(z + e2 * nu * np.sin(phi), p)
    return np.degrees(np.arctan2(y, x)), np.degrees(phi)


def _helmert_matrix(params):
    tx, ty, tz, rx, ry, rz, s = params
    rx, ry, rz, s = rx * _ARCSEC, ry * _ARCSEC, rz * _ARCSEC, s * 1e-6
    m = (1 + s) * np.array([[1, -rz, ry], [rz, 1, -rx], [-ry, rx, 1]])
    return m, np.array([tx, ty, tz])[:, None]


def _wgs84_to_osgb36(lon, lat):
    m, t = _helmert_matrix(_HELMERT_WGS84_TO_OSGB36)
    xyz = _to_ecef(lon, lat, _WGS84).reshape(3, -1)
    return _from_ecef(m @ xyz + t, _AIRY1830)


def _osgb36_to_wgs84(lon, lat):
    m, t = _helmert_matrix(_HELMERT_WGS84_TO_OSGB36)
    xyz = _to_ecef(lon, lat, _AIRY1830).reshape(3, -1)
    return _from_ecef(np.linalg.solve(m, xyz - t), _WGS84)


_BNG = _TransverseMercator(_AIRY1830, 49.0, -2.0, 0.9996012717, 400000.0, -100000.0)
_ITM = _TransverseMercator(_GRS80, 53.5, -8.0, 0.99982, 600000.0, 750000.0)
_R_WEB = 6378137.0


def _norm_crs(crs) -> str:
    if crs is None:
        raise ValueError("no CRS given")
    if isinstance(crs, (int, np.integer)):
        return f"EPSG:{int(crs)}"
    s = str(crs).strip().upper().replace("EPSG::", "EPSG:")
    if s.isdigit():
        return f"EPSG:{s}"
    if s in ("WGS84", "CRS84", "OGC:CRS84"):
        return "EPSG:4326"
    if s in ("BNG", "OSGB", "BRITISH NATIONAL GRID"):
        return "EPSG:27700"
    return s


def _utm(code: int) -> _TransverseMercator | None:
    if 32601 <= code <= 32660 or 32701 <= code <= 32760:
        zone = code % 100
        north = code < 32700
        return _TransverseMercator(_WGS84, 0.0, -183.0 + 6 * zone, 0.9996, 500000.0, 0.0 if north else 10000000.0)
    return None


def supported_crs(crs) -> bool:
    """True if the built-in engine converts this CRS (no pyproj needed)."""
    s = _norm_crs(crs)
    if s in ("EPSG:4326", "EPSG:4258", "EPSG:27700", "EPSG:2157", "EPSG:3857"):
        return True
    return s.startswith("EPSG:") and s[5:].isdigit() and _utm(int(s[5:])) is not None


def _builtin_to_lonlat(x, y, crs: str):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if crs in ("EPSG:4326", "EPSG:4258"):
        return x, y
    if crs == "EPSG:27700":
        lon, lat = _BNG.inverse(x, y)
        lon, lat = _osgb36_to_wgs84(lon.ravel(), lat.ravel())
        return lon.reshape(x.shape), lat.reshape(x.shape)
    if crs == "EPSG:2157":
        return _ITM.inverse(x, y)
    if crs == "EPSG:3857":
        return np.degrees(x / _R_WEB), np.degrees(2 * np.arctan(np.exp(y / _R_WEB)) - math.pi / 2)
    tm = _utm(int(crs[5:])) if crs.startswith("EPSG:") and crs[5:].isdigit() else None
    if tm is None:
        raise ValueError(f"{crs} is not built in; install pyproj for it")
    return tm.inverse(x, y)


def _builtin_from_lonlat(lon, lat, crs: str):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if crs in ("EPSG:4326", "EPSG:4258"):
        return lon, lat
    if crs == "EPSG:27700":
        lo, la = _wgs84_to_osgb36(lon.ravel(), lat.ravel())
        x, y = _BNG.forward(lo, la)
        return x.reshape(lon.shape), y.reshape(lon.shape)
    if crs == "EPSG:2157":
        return _ITM.forward(lon, lat)
    if crs == "EPSG:3857":
        return _R_WEB * np.radians(lon), _R_WEB * np.log(np.tan(math.pi / 4 + np.radians(lat) / 2))
    tm = _utm(int(crs[5:])) if crs.startswith("EPSG:") and crs[5:].isdigit() else None
    if tm is None:
        raise ValueError(f"{crs} is not built in; install pyproj for it")
    return tm.forward(lon, lat)


def _epsg_code(crs: str) -> int | None:
    if crs.startswith("EPSG:") and crs[5:].isdigit() and int(crs[5:]) < 2**32:
        return int(crs[5:])
    return None


def _rust_transform(x, y, src: str, dst: str):
    """The built-in engine in Rust, or None when neve_rs lacks it or a CRS is not built in."""
    rs = _rs()
    a, b = _epsg_code(src), _epsg_code(dst)
    if rs is None or a is None or b is None or not (rs.geo_supported(a) and rs.geo_supported(b)):
        return None
    shape = np.broadcast_shapes(x.shape, y.shape)
    ox, oy = rs.geo_transform(_f64(np.broadcast_to(x, shape)), _f64(np.broadcast_to(y, shape)), a, b)
    if shape == ():
        return ox[0], oy[0]
    return ox.reshape(shape), oy.reshape(shape)


def _pyproj():
    try:
        import pyproj  # noqa: F401
        return pyproj
    except ImportError:
        return None


def transform(x, y, src, dst, *, engine: str = "auto"):
    """Convert coordinates between CRSs. Axis order is always (x, y): (easting, northing) or
    (longitude, latitude).

    engine: "builtin" (no dependency; see the module docstring for accuracy), "pyproj", or
    "auto" (pyproj when it is installed, otherwise built in)."""
    src, dst = _norm_crs(src), _norm_crs(dst)
    x, y = np.asarray(x, float), np.asarray(y, float)
    if src == dst:
        return x.copy(), y.copy()
    if engine not in ("auto", "builtin", "pyproj"):
        raise ValueError(f"engine must be auto, builtin or pyproj, not {engine!r}")
    pp = _pyproj() if engine != "builtin" else None
    if engine == "pyproj" and pp is None:
        raise ImportError("engine='pyproj' needs pyproj installed")
    if pp is not None:
        t = pp.Transformer.from_crs(src, dst, always_xy=True)
        ox, oy = t.transform(x, y)
        return np.asarray(ox, float), np.asarray(oy, float)
    fast = _rust_transform(x, y, src, dst)
    if fast is not None:
        return fast
    lon, lat = _builtin_to_lonlat(x, y, src)
    return _builtin_from_lonlat(lon, lat, dst)


def to_lonlat(x, y, crs, *, engine: str = "auto"):
    """(longitude, latitude) in WGS84 of points given in `crs`."""
    return transform(x, y, crs, "EPSG:4326", engine=engine)


def from_lonlat(lon, lat, crs, *, engine: str = "auto"):
    """(x, y) in `crs` of WGS84 longitude/latitude points."""
    return transform(lon, lat, "EPSG:4326", crs, engine=engine)


def transform_bbox(bbox, src, dst, *, densify: int = 21, engine: str = "auto"):
    """Smallest (xmin, ymin, xmax, ymax) in `dst` containing the `src` box: each edge is
    sampled at `densify` points, since straight edges bend under projection."""
    x0, y0, x1, y1 = map(float, bbox)
    if _norm_crs(src) == _norm_crs(dst):
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    t = np.linspace(0, 1, densify)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full(densify, x1), x1 + (x0 - x1) * t, np.full(densify, x0)])
    ys = np.concatenate([np.full(densify, y0), y0 + (y1 - y0) * t, np.full(densify, y1), y1 + (y0 - y1) * t])
    X, Y = transform(xs, ys, src, dst, engine=engine)
    return (float(X.min()), float(Y.min()), float(X.max()), float(Y.max()))


# --------------------------------------------------------------------------------------
# British National Grid references
# --------------------------------------------------------------------------------------

_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # no I
_QUADRANTS = {"SW": (0, 0), "SE": (1, 0), "NW": (0, 1), "NE": (1, 1)}


def _bng_letters(e100k: int, n100k: int) -> str:
    if not (0 <= e100k < 7 and 0 <= n100k < 13):
        raise ValueError("outside the British National Grid (0-700 km east, 0-1300 km north)")
    l1 = (19 - n100k) - (19 - n100k) % 5 + (e100k + 10) // 5
    l2 = (19 - n100k) * 5 % 25 + e100k % 5
    return _LETTERS[l1] + _LETTERS[l2]


def bng_ref(easting, northing, digits: int = 10, sep: str = " ") -> str:
    """Grid reference of the square of 10**(5 - digits/2) metres containing the point, e.g.
    bng_ref(530425, 180800) == "TQ 30425 80800", digits=6 gives "TQ 304 808"."""
    if digits not in (0, 2, 4, 6, 8, 10):
        raise ValueError("digits must be 0, 2, 4, 6, 8 or 10")
    e, n = int(math.floor(float(easting))), int(math.floor(float(northing)))
    letters = _bng_letters(e // 100000, n // 100000)
    if digits == 0:
        return letters
    k = digits // 2
    q = 10 ** (5 - k)
    es, ns = f"{(e % 100000) // q:0{k}d}", f"{(n % 100000) // q:0{k}d}"
    return sep.join([letters, es, ns]) if sep else letters + es + ns


def bng_parse(ref: str) -> tuple[float, float, float]:
    """South-west corner and size of a grid reference's square: "TQ2979" -> (529000, 179000,
    1000); "TQ 30425 80800" -> (530425, 180800, 1); "TQ38SW" -> (530000, 180000, 5000)."""
    s = "".join(str(ref).split()).upper()
    if len(s) < 2 or s[0] not in _LETTERS or s[1] not in _LETTERS:
        raise ValueError(f"not a British National Grid reference: {ref!r}")
    l1, l2 = _LETTERS.index(s[0]), _LETTERS.index(s[1])
    e100k = ((l1 - 2) % 5) * 5 + l2 % 5
    n100k = (19 - (l1 // 5) * 5) - l2 // 5
    if not (0 <= e100k < 7 and 0 <= n100k < 13):
        raise ValueError(f"{ref!r} is outside the British National Grid")
    rest, quad = s[2:], None
    if len(rest) >= 2 and rest[-2:] in _QUADRANTS:
        rest, quad = rest[:-2], rest[-2:]
    if len(rest) % 2 or not (rest.isdigit() or rest == "") or len(rest) > 10:
        raise ValueError(f"not a British National Grid reference: {ref!r}")
    k = len(rest) // 2
    size = 10 ** (5 - k)
    e = e100k * 100000 + (int(rest[:k]) * size if k else 0)
    n = n100k * 100000 + (int(rest[k:]) * size if k else 0)
    if quad:
        if size != 10000:
            raise ValueError(f"{ref!r}: quadrants (NE, NW, SE, SW) only follow a 10 km square")
        size //= 2
        e += _QUADRANTS[quad][0] * size
        n += _QUADRANTS[quad][1] * size
    return float(e), float(n), float(size)


def bng_tile(easting, northing, size: int = 10000) -> str:
    """Name of the square of `size` metres containing the point, without spaces:
    100000 -> "TQ", 10000 -> "TQ38", 5000 -> "TQ38SW", 1000 -> "TQ3080"."""
    if size == 5000:
        e, n = float(easting), float(northing)
        quad = ("N" if (n % 10000) >= 5000 else "S") + ("E" if (e % 10000) >= 5000 else "W")
        return bng_ref(e, n, 2, sep="") + quad
    digits = {100000: 0, 10000: 2, 1000: 4, 100: 6, 10: 8, 1: 10}.get(int(size))
    if digits is None:
        raise ValueError("size must be 100000, 10000, 5000, 1000, 100, 10 or 1")
    return bng_ref(easting, northing, digits, sep="")


def _each_point(f, n):
    out = []
    for i in range(n):
        try:
            out.append(f(i))
        except ValueError as e:
            raise ValueError(f"point {i}: {e}") from None
    return out


def bng_refs(eastings, northings, digits: int = 10, sep: str = " ") -> list[str]:
    """`bng_ref` for many points: a list of references. Raises ValueError naming the first
    point outside the grid."""
    e, n = np.broadcast_arrays(np.asarray(eastings, float), np.asarray(northings, float))
    rs = _rs()
    if rs is not None:
        return rs.geo_bng_refs(_f64(e), _f64(n), int(digits), str(sep))
    if digits not in (0, 2, 4, 6, 8, 10):
        raise ValueError("digits must be 0, 2, 4, 6, 8 or 10")
    e, n = e.ravel(), n.ravel()
    return _each_point(lambda i: bng_ref(e[i], n[i], digits, sep), e.size)


def bng_tiles(eastings, northings, size: int = 10000) -> list[str]:
    """`bng_tile` for many points: a list of square names."""
    e, n = np.broadcast_arrays(np.asarray(eastings, float), np.asarray(northings, float))
    rs = _rs()
    if rs is not None:
        if int(size) not in (100000, 10000, 5000, 1000, 100, 10, 1):
            raise ValueError("size must be 100000, 10000, 5000, 1000, 100, 10 or 1")
        return rs.geo_bng_tiles(_f64(e), _f64(n), int(size))
    e, n = e.ravel(), n.ravel()
    return _each_point(lambda i: bng_tile(e[i], n[i], size), e.size)


def bng_parse_many(refs: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`bng_parse` for many references: arrays of south-west eastings, northings and square
    sizes. (The Rust path reads ASCII digits only.)"""
    refs = [str(r) for r in refs]
    rs = _rs()
    if rs is not None:
        return rs.geo_bng_parse(refs)
    v = _each_point(lambda i: bng_parse(refs[i]), len(refs))
    a = np.array(v, float).reshape(-1, 3)
    return a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy()


# --------------------------------------------------------------------------------------
# Grids and height levels
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Levels:
    """Layer edges along a pack's first axis, for example height above ground. Layer i spans
    edges[i] .. edges[i+1]; layers may be uneven."""

    edges: tuple[float, ...]
    units: str = "m"
    reference: str = ""

    def __post_init__(self):
        e = np.asarray(self.edges, float)
        if e.ndim != 1 or e.size < 2 or not np.all(np.diff(e) > 0):
            raise ValueError("level edges must be at least two strictly increasing values")
        object.__setattr__(self, "edges", tuple(float(v) for v in e))

    def __len__(self):
        return len(self.edges) - 1

    @property
    def centres(self) -> np.ndarray:
        e = np.asarray(self.edges)
        return (e[:-1] + e[1:]) / 2

    def index(self, z) -> np.ndarray:
        """Layer holding each height; -1 below the first edge, len(self) at or above the last."""
        e = np.asarray(self.edges)
        i = np.searchsorted(e, np.asarray(z, float), side="right") - 1
        return np.where(np.asarray(z, float) >= e[-1], len(self), i)

    def slice(self, lo=None, hi=None) -> slice:
        """Layers overlapping lo <= z < hi."""
        e = np.asarray(self.edges)
        a = 0 if lo is None else int(np.clip(np.searchsorted(e, lo, side="right") - 1, 0, len(self)))
        b = len(self) if hi is None else int(np.clip(np.searchsorted(e, hi, side="left"), 0, len(self)))
        return slice(a, max(a, b))

    def to_attrs(self) -> dict:
        return {"edges": list(self.edges), "units": self.units, "reference": self.reference}

    @classmethod
    def from_attrs(cls, d: dict) -> "Levels":
        return cls(tuple(d["edges"]), d.get("units", "m"), d.get("reference", ""))


@dataclass(frozen=True)
class Grid:
    """A north-up grid: cell (row, col) covers x0 + col*dx .. x0 + (col+1)*dx and
    y0 + row*dy .. y0 + (row+1)*dy (dy is negative when row 0 is the north edge, as in
    GeoTIFFs). Coordinates are in `crs`. `levels` describes axis 0 of a 3-D pack."""

    crs: str
    x0: float
    y0: float
    dx: float
    dy: float
    shape: tuple[int, int]
    levels: Levels | None = None

    def __post_init__(self):
        object.__setattr__(self, "crs", _norm_crs(self.crs))
        object.__setattr__(self, "shape", (int(self.shape[0]), int(self.shape[1])))
        if self.dx == 0 or self.dy == 0:
            raise ValueError("cell size cannot be zero")

    # construction -------------------------------------------------------------------
    @classmethod
    def from_bounds(cls, xmin, ymin, xmax, ymax, shape, crs, *, north_up: bool = True, levels=None) -> "Grid":
        ny, nx = shape
        dx = (xmax - xmin) / nx
        dy = (ymax - ymin) / ny
        return cls(crs, xmin, ymax if north_up else ymin, dx, -dy if north_up else dy, (ny, nx), levels)

    @classmethod
    def from_attrs(cls, d: dict) -> "Grid":
        t = d["transform"]
        if len(t) != 6 or t[2] != 0 or t[4] != 0:
            raise ValueError("geo transform must be [x0, dx, 0, y0, 0, dy] (rotated grids are not supported)")
        lv = Levels.from_attrs(d["levels"]) if d.get("levels") else None
        return cls(d["crs"], float(t[0]), float(t[3]), float(t[1]), float(t[5]), tuple(d["shape"]), lv)

    def to_attrs(self) -> dict:
        d = {"crs": self.crs, "transform": [self.x0, self.dx, 0.0, self.y0, 0.0, self.dy],
             "shape": list(self.shape), "pixel": "area"}
        if self.levels is not None:
            d["levels"] = self.levels.to_attrs()
        return d

    # geometry -------------------------------------------------------------------------
    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xa, xb = self.x0, self.x0 + self.dx * self.shape[1]
        ya, yb = self.y0, self.y0 + self.dy * self.shape[0]
        return (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))

    @property
    def x(self) -> np.ndarray:
        """Cell-centre x of every column."""
        return self.x0 + (np.arange(self.shape[1]) + 0.5) * self.dx

    @property
    def y(self) -> np.ndarray:
        """Cell-centre y of every row."""
        return self.y0 + (np.arange(self.shape[0]) + 0.5) * self.dy

    def cell(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """(row, col) holding each point; may be outside the grid (see `contains`). A point on
        a shared edge belongs to the cell east/south of it, so each point is in one cell."""
        col = np.floor((np.asarray(x, float) - self.x0) / self.dx).astype(np.int64)
        row = np.floor((np.asarray(y, float) - self.y0) / self.dy).astype(np.int64)
        return row, col

    def centre(self, row, col) -> tuple[np.ndarray, np.ndarray]:
        return (self.x0 + (np.asarray(col) + 0.5) * self.dx, self.y0 + (np.asarray(row) + 0.5) * self.dy)

    def contains(self, x, y) -> np.ndarray:
        r, c = self.cell(x, y)
        return (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])

    def window(self, bbox, *, clip: bool = True) -> tuple[slice, slice]:
        """Rows and columns of every cell overlapping the box (xmin, ymin, xmax, ymax). With
        clip, cut to the grid; the slices may then be empty."""
        x0, y0, x1, y1 = map(float, bbox)
        if x1 < x0 or y1 < y0:
            raise ValueError("bbox must be (xmin, ymin, xmax, ymax)")
        ca, cb = sorted([(x0 - self.x0) / self.dx, (x1 - self.x0) / self.dx])
        ra, rb = sorted([(y0 - self.y0) / self.dy, (y1 - self.y0) / self.dy])
        r0, r1 = math.floor(ra), max(math.floor(ra) + 1, math.ceil(rb))
        c0, c1 = math.floor(ca), max(math.floor(ca) + 1, math.ceil(cb))
        if clip:
            r0, r1 = max(r0, 0), min(r1, self.shape[0])
            c0, c1 = max(c0, 0), min(c1, self.shape[1])
            r1, c1 = max(r1, r0), max(c1, c0)
        return slice(r0, r1), slice(c0, c1)

    def sub(self, rows: slice, cols: slice) -> "Grid":
        """The grid of a window (which may extend past this grid)."""
        return Grid(self.crs, self.x0 + cols.start * self.dx, self.y0 + rows.start * self.dy,
                    self.dx, self.dy, (rows.stop - rows.start, cols.stop - cols.start), self.levels)

    def lonlat_bounds(self, *, engine: str = "auto") -> tuple[float, float, float, float]:
        return transform_bbox(self.bounds, self.crs, "EPSG:4326", engine=engine)

    def bng_ref(self, row, col, digits: int = 10) -> str:
        if self.crs != "EPSG:27700":
            raise ValueError("grid references need a British National Grid (EPSG:27700) grid")
        x, y = self.centre(row, col)
        return bng_ref(float(x), float(y), digits)


def read_geotiff(path) -> tuple[np.ndarray, Grid]:
    """Read a north-up GeoTIFF (needs `tifffile`) as float32 with nodata as NaN, and its Grid.
    Handles tie point + pixel scale or a ModelTransformation matrix, pixel-is-area and
    pixel-is-point rasters, and an EPSG-coded CRS."""
    import tifffile

    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        tags = {t.code: t.value for t in page.tags.values()}
        arr = page.asarray().astype(np.float32)
    if 34264 in tags:  # ModelTransformation: a 4x4 matrix, as the EA's WCS writes
        m = tags[34264]
        if m[1] != 0 or m[4] != 0:
            raise ValueError(f"{path}: rotated or sheared grids are not supported")
        sx, tx, sy, ty = float(m[0]), float(m[3]), -float(m[5]), float(m[7])
    else:
        try:
            sx, sy = tags[33550][:2]
            _, _, _, tx, ty, _ = tags[33922][:6]
        except KeyError as e:
            raise ValueError(f"{path}: no ModelPixelScale/ModelTiepoint or ModelTransformation tag") from e
    keys = tags.get(34735, ())
    geokeys = {keys[i]: keys[i + 3] for i in range(4, len(keys), 4)} if len(keys) >= 4 else {}
    epsg = geokeys.get(3072) or geokeys.get(2048)
    if not epsg or epsg == 32767:
        raise ValueError(f"{path}: CRS is not an EPSG code")
    if geokeys.get(1025) == 2:  # pixel is point: the tie point is a cell centre
        tx, ty = tx - sx / 2, ty + sy / 2
    nd = tags.get(42113)
    if nd not in (None, ""):
        ndv = float(str(nd).strip("\x00 "))
        bad = arr == np.float32(ndv)
        if abs(ndv) > 1e30:  # e.g. -3.4e38, which float32 rounding can shift slightly
            bad |= np.abs(arr) > 1e30
        arr[bad] = np.nan
    return arr, Grid(f"EPSG:{epsg}", float(tx), float(ty), float(sx), -float(sy), arr.shape[-2:])


# --------------------------------------------------------------------------------------
# Reading packs by place
# --------------------------------------------------------------------------------------

@dataclass
class Samples:
    """Values at points. `values` has one row per point (and one column per layer in a 3-D
    pack); `status` is OK, NODATA (inside the data's extent, but no value there: NaN) or
    NOT_COVERED (no pack covers the point; no request was made for it)."""

    values: np.ndarray
    status: np.ndarray
    requests: int = 0
    bytes: int = 0

    @property
    def ok(self) -> np.ndarray:
        return self.status == OK

    def counts(self) -> dict[str, int]:
        return {name: int((self.status == code).sum()) for code, name in STATUS_NAMES.items()}


@dataclass
class Window:
    """An array read for a box, with its Grid. `covered` is the fraction of the requested
    cells inside some pack (the rest are NaN, or cut off with on_missing="clip")."""

    data: np.ndarray
    grid: Grid
    covered: float
    requests: int = 0
    bytes: int = 0
    tiles: list[str] = field(default_factory=list)


def _layer_slice(grid: Grid, rank: int, nz: int, z, layers) -> slice | None:
    if rank == 2:
        if z is not None or layers is not None:
            raise ValueError("z and layers apply to 3-D packs only")
        return None
    if z is not None and layers is not None:
        raise ValueError("give z or layers, not both")
    if z is not None:
        if grid.levels is None:
            raise ValueError("this pack has no levels; select layers by index with layers=")
        lo, hi = (z, None) if np.isscalar(z) else z
        if hi is None:
            i = int(grid.levels.index(lo))
            if not 0 <= i < nz:
                raise NotCovered(f"height {lo} is outside the pack's levels {grid.levels.edges[0]}..{grid.levels.edges[-1]}")
            return slice(i, i + 1)
        return grid.levels.slice(lo, hi)
    if layers is None:
        return slice(0, nz)
    if isinstance(layers, slice):
        return slice(*layers.indices(nz)[:2])
    return slice(int(layers), int(layers) + 1)


class _Meter:
    """Count the requests and bytes the pack reader reports while a block runs. Reads made
    at the same time by other threads are counted too. A local file read by the Rust
    decoder reports no requests."""

    def __enter__(self):
        from . import pack as _e5pack
        self._mod, self.requests, self.bytes = _e5pack, 0, 0
        _e5pack.add_observer(self._see)
        return self

    def _see(self, kind, **info):
        if kind == "read":
            self.requests += int(info.get("requests", 0))
            self.bytes += int(info.get("bytes", 0))

    def __exit__(self, *exc):
        self._mod.remove_observer(self._see)
        return False


class GeoPack:
    """Place-based access to one open pack (`pack.geo`)."""

    def __init__(self, pack, grid: Grid):
        self.pack, self.grid = pack, grid
        if tuple(pack.shape[-2:]) != grid.shape:
            raise ValueError(f"geo shape {grid.shape} does not match the pack's last two axes {tuple(pack.shape[-2:])}")

    def __repr__(self):
        b = ", ".join(f"{v:g}" for v in self.grid.bounds)
        return f"<GeoPack {self.grid.crs} bounds=({b}) cell={abs(self.grid.dx):g}x{abs(self.grid.dy):g}>"

    @property
    def bounds(self):
        return self.grid.bounds

    def _native(self, x, y, crs, engine):
        if crs is None or _norm_crs(crs) == self.grid.crs:
            return np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        return transform(np.atleast_1d(x), np.atleast_1d(y), crs, self.grid.crs, engine=engine)

    def _native_bbox(self, bbox, crs, engine):
        if isinstance(bbox, str):
            e, n, s = bng_parse(bbox)
            if crs is not None and _norm_crs(crs) != "EPSG:27700":
                raise ValueError("a grid reference is already in EPSG:27700")
            return transform_bbox((e, n, e + s, n + s), "EPSG:27700", self.grid.crs, engine=engine)
        if crs is None or _norm_crs(crs) == self.grid.crs:
            return tuple(map(float, bbox))
        return transform_bbox(bbox, crs, self.grid.crs, engine=engine)

    def contains(self, x, y, *, crs=None, engine: str = "auto") -> np.ndarray:
        """Which points the pack covers. No request."""
        return self.grid.contains(*self._native(x, y, crs, engine))

    def key(self, bbox, *, crs=None, z=None, layers=None, engine: str = "auto"):
        """The pack index (slices) for a box, cut to the pack. Raises NotCovered if empty."""
        rows, cols = self.grid.window(self._native_bbox(bbox, crs, engine))
        if rows.stop <= rows.start or cols.stop <= cols.start:
            raise NotCovered(f"box {bbox} is outside the pack (bounds {self.grid.bounds} in {self.grid.crs})")
        ls = _layer_slice(self.grid, self.pack.rank, self.pack.shape[0], z, layers)
        return (rows, cols) if ls is None else (ls, rows, cols)

    def plan(self, bbox, *, crs=None, z=None, layers=None, engine: str = "auto") -> dict:
        """What reading the box would cost (requests, bytes, chunks), without downloading.
        A box outside the pack costs nothing and says so."""
        try:
            key = self.key(bbox, crs=crs, z=z, layers=layers, engine=engine)
        except NotCovered as e:
            return {"covered": 0.0, "http_requests": 0, "wire_bytes": 0, "chunks_touched": 0, "note": str(e)}
        p = dict(self.pack.query_plan(key))
        p["covered"] = self._covered_fraction(bbox, crs, engine)
        return p

    def _covered_fraction(self, bbox, crs, engine) -> float:
        nb = self._native_bbox(bbox, crs, engine)
        full_r, full_c = self.grid.window(nb, clip=False)
        r, c = self.grid.window(nb)
        tot = (full_r.stop - full_r.start) * (full_c.stop - full_c.start)
        return 0.0 if tot <= 0 else (r.stop - r.start) * (c.stop - c.start) / tot

    def read(self, bbox, *, crs=None, z=None, layers=None, on_missing: str = "nan", engine: str = "auto") -> Window:
        """Read the cells overlapping a box (xmin, ymin, xmax, ymax in `crs`, default the pack's;
        or a grid reference such as "TQ3080"). In another CRS the box is the native box that
        contains it. on_missing: "nan" returns the whole requested window with NaN outside the
        pack, "clip" only the covered part, "raise" raises NotCovered unless fully covered.
        A box entirely outside never makes a request."""
        if on_missing not in ("nan", "clip", "raise"):
            raise ValueError("on_missing must be nan, clip or raise")
        nb = self._native_bbox(bbox, crs, engine)
        full_r, full_c = self.grid.window(nb, clip=False)
        r, c = self.grid.window(nb)
        tot = (full_r.stop - full_r.start) * (full_c.stop - full_c.start)
        covered = 0.0 if tot <= 0 else (r.stop - r.start) * (c.stop - c.start) / tot
        if on_missing == "raise" and covered < 1.0:
            raise NotCovered(f"box {bbox} is {covered:.0%} inside the pack (bounds {self.grid.bounds})",
                             covered_fraction=covered)
        ls = _layer_slice(self.grid, self.pack.rank, self.pack.shape[0], z, layers)
        lead = () if ls is None else (ls.stop - ls.start,)
        empty = r.stop <= r.start or c.stop <= c.start
        if on_missing == "clip":
            if empty:
                raise NotCovered(f"box {bbox} is outside the pack (bounds {self.grid.bounds})")
            with _Meter() as m:
                data = self.pack.read((r, c) if ls is None else (ls, r, c))
            return Window(data, self.grid.sub(r, c), covered, m.requests, m.bytes)
        out = np.full(lead + (full_r.stop - full_r.start, full_c.stop - full_c.start), np.nan, np.float32)
        req = by = 0
        if not empty:
            with _Meter() as m:
                data = self.pack.read((r, c) if ls is None else (ls, r, c))
            req, by = m.requests, m.bytes
            out[..., r.start - full_r.start:r.stop - full_r.start, c.start - full_c.start:c.stop - full_c.start] = data
        return Window(out, self.grid.sub(full_r, full_c), covered, req, by)

    def sample(self, x, y, *, crs=None, z=None, layers=None, engine: str = "auto") -> Samples:
        """Values at points (x, y in `crs`, default the pack's). Points outside the pack are
        NOT_COVERED and cost nothing; the rest are read chunk by chunk, one request per chunk
        holding points (empty chunks cost none). A 3-D pack gives each point's column, or the
        layers picked by z (a height, or a (lo, hi) range) or layers (index or slice)."""
        X, Y = self._native(x, y, crs, engine)
        rows, cols = self.grid.cell(X, Y)
        inside = self.grid.contains(X, Y)
        ls = _layer_slice(self.grid, self.pack.rank, self.pack.shape[0], z, layers)
        nl = None if ls is None else ls.stop - ls.start
        vals = np.full((X.size,) if nl is None else (X.size, nl), np.nan, np.float32)
        status = np.full(X.size, NOT_COVERED, np.int8)
        idx = np.flatnonzero(inside)
        with _Meter() as m:
            self._sample_into(idx, rows, cols, ls, nl, vals, status)
        return Samples(vals, status, m.requests, m.bytes)

    def _sample_into(self, idx, rows, cols, ls, nl, vals, status):
        cy, cx = self.pack.chunks[-2], self.pack.chunks[-1]
        if idx.size:
            keys = (rows[idx] // cy) * (10**9) + cols[idx] // cx
            order = np.argsort(keys, kind="stable")
            idx, keys = idx[order], keys[order]
            bounds = np.flatnonzero(np.diff(keys)) + 1
            for grp in np.split(idx, bounds):
                r0, r1 = int(rows[grp].min()), int(rows[grp].max()) + 1
                c0, c1 = int(cols[grp].min()), int(cols[grp].max()) + 1
                sl = (slice(r0, r1), slice(c0, c1)) if ls is None else (ls, slice(r0, r1), slice(c0, c1))
                block = self.pack.read(sl)
                if ls is None:
                    vals[grp] = block[rows[grp] - r0, cols[grp] - c0]
                else:
                    vals[grp] = block[:, rows[grp] - r0, cols[grp] - c0].T
            got = vals[idx]
            has = np.isfinite(got) if nl is None else np.isfinite(got).any(axis=1)
            status[idx] = np.where(has, OK, NODATA)

    def chunks(self, bbox=None, *, crs=None, engine: str = "auto") -> list[dict]:
        """The chunks (over y and x) a box touches, with their ground bounds and stored bytes
        (0 for an empty chunk, which is never fetched). No request."""
        g, pk = self.grid, self.pack
        cy, cx = pk.chunks[-2], pk.chunks[-1]
        if bbox is None:
            r, c = slice(0, g.shape[0]), slice(0, g.shape[1])
        else:
            r, c = g.window(self._native_bbox(bbox, crs, engine))
        out = []
        if r.stop <= r.start or c.stop <= c.start:
            return out
        nz_chunks = pk.grid[0]
        for iy in range(r.start // cy, (r.stop - 1) // cy + 1):
            for ix in range(c.start // cx, (c.stop - 1) // cx + 1):
                rr = slice(iy * cy, min((iy + 1) * cy, g.shape[0]))
                cc = slice(ix * cx, min((ix + 1) * cx, g.shape[1]))
                nbytes = sum(int(pk.index[(iz, iy, ix)]["length"]) for iz in range(nz_chunks))
                out.append({"chunk": (iy, ix), "bounds": g.sub(rr, cc).bounds, "bytes": nbytes, "empty": nbytes == 0})
        return out


# --------------------------------------------------------------------------------------
# Catalogues: many packs, one manifest
# --------------------------------------------------------------------------------------

CATALOG_VERSION = 1


def write_catalog(path, packs: dict[str, Any], *, attrs: dict | None = None) -> dict:
    """Write a catalogue manifest (JSON) for packs that share a CRS and cell size.

    packs: tile name -> pack path (local), stored relative to the manifest when it sits
    below it. Each pack must carry attrs["geo"]. The manifest records every tile's bounds,
    shape and size, so readers know what exists without asking the server."""
    from .cloudpack import CloudPack

    base = posixpath.dirname(str(path))
    tiles, crs, cell = {}, None, None
    for name, src in sorted(packs.items()):
        with CloudPack(src) as pk:
            if "geo" not in pk.attrs:
                raise ValueError(f"{src}: pack has no attrs['geo']")
            g = Grid.from_attrs(pk.attrs["geo"])
            size = pk._size
        if crs is None:
            crs, cell = g.crs, (g.dx, g.dy)
        if g.crs != crs or (g.dx, g.dy) != cell:
            raise ValueError(f"{name}: CRS/cell {g.crs} {(g.dx, g.dy)} differs from {crs} {cell}")
        href = str(src)
        if base and href.startswith(base.rstrip("/") + "/"):
            href = href[len(base.rstrip("/")) + 1:]
        tiles[name] = {"href": href, "bounds": list(g.bounds), "shape": list(g.shape), "bytes": size,
                       "geo": g.to_attrs()}
    manifest = {"neve_catalog": CATALOG_VERSION, "crs": crs, "cell": list(cell), "tiles": tiles,
                "attrs": dict(attrs or {})}
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def open_catalog(src, *, backend: str | None = None) -> "Catalog":
    """Open a catalogue manifest from a path or URL (one request)."""
    from . import pack as _e5pack

    fs, p = _e5pack.url_to_fs(str(src))
    manifest = json.loads(fs.cat_file(p))  # one GET
    return Catalog(manifest, src=str(src), backend=backend)


class Catalog:
    """Many packs as one surface. Places with no tile are answered from the manifest
    (NOT_COVERED), never by asking the server for a file that does not exist."""

    def __init__(self, manifest: dict, *, src: str = "", backend: str | None = None):
        if manifest.get("neve_catalog") != CATALOG_VERSION:
            raise ValueError("not a Névé catalogue manifest (neve_catalog: 1)")
        self.manifest, self.src, self.backend = manifest, src, backend
        self.crs = _norm_crs(manifest["crs"])
        self.names = sorted(manifest["tiles"])
        b = np.array([manifest["tiles"][n]["bounds"] for n in self.names], float).reshape(-1, 4)
        self._b = b
        # A point on a shared edge belongs to the cell east/south of it (Grid.cell), so to the
        # tile east/south too. The lookups take the lower edge as inside and the upper one as
        # outside, so on north-up tiles they work in -y, where the north edge is the lower one.
        self._flip = manifest.get("cell", (1, -1))[1] < 0
        q = b[:, [0, 3, 2, 1]] * [1, -1, 1, -1] if self._flip else b
        self._q = q
        self._open: dict[str, Any] = {}
        # regular, aligned tiles (the usual case) are found by arithmetic; others by a scan
        self._lookup = None
        self._keys = None
        self._rs_index = None
        if len(b):
            w, h = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
            ox, oy = q[:, 0].min(), q[:, 1].min()
            if np.allclose(w, w[0]) and np.allclose(h, h[0]):
                kx, ky = (q[:, 0] - ox) / w[0], (q[:, 1] - oy) / h[0]
                if np.allclose(kx, np.round(kx)) and np.allclose(ky, np.round(ky)):
                    self._lookup = (ox, oy, w[0], h[0],
                                    {(int(round(a)), int(round(c))): i for i, (a, c) in enumerate(zip(kx, ky))})
                    self._keys = (np.array([int(round(a)) for a in kx], np.int64),
                                  np.array([int(round(c)) for c in ky], np.int64))

    def __repr__(self):
        return f"<Catalog {len(self.names)} tiles, {self.crs}>"

    @property
    def bounds(self):
        b = self._b
        return (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()) if len(b) else None

    def _href(self, name: str) -> str:
        h = self.manifest["tiles"][name]["href"]
        if "://" in h or h.startswith("/") or not self.src:
            return h
        return posixpath.join(posixpath.dirname(self.src), h)

    def pack(self, name: str):
        """The open pack of a tile (opened on first use: one request)."""
        if name not in self._open:
            from .cloudpack import CloudPack
            try:
                self._open[name] = CloudPack(self._href(name), backend=self.backend,
                                             size=self.manifest["tiles"][name].get("bytes"))
            except Exception as e:  # a 404: FileNotFoundError, or the HTTP client's own error
                if not isinstance(e, FileNotFoundError) and getattr(e, "status", None) != 404:
                    raise
                raise FileNotFoundError(f"tile {name} is in the catalogue but missing at {self._href(name)}; "
                                        "the manifest is out of date") from e
        return self._open[name]

    def _tile_index(self, X, Y) -> np.ndarray:
        out = np.full(X.size, -1, np.int64)
        if not len(self._b):
            return out
        if self._flip:
            Y = -Y
        rs = _rs()
        if rs is not None:
            if self._rs_index is None:
                if self._lookup is not None:
                    ox, oy, w, h, _ = self._lookup
                    self._rs_index = rs.GeoTileIndex.regular(float(ox), float(oy), float(w), float(h), *self._keys)
                else:
                    self._rs_index = rs.GeoTileIndex.irregular(np.ascontiguousarray(self._q, np.float64))
            return self._rs_index.lookup(_f64(X), _f64(Y))
        if self._lookup is not None:
            ox, oy, w, h, table = self._lookup
            fx, fy = np.floor((X - ox) / w), np.floor((Y - oy) / h)
            # NaN or infinite coordinates are in no tile (casting them to int is undefined)
            ok = np.flatnonzero(np.isfinite(fx) & np.isfinite(fy) & (np.abs(fx) < 9e15) & (np.abs(fy) < 9e15))
            kx, ky = fx[ok].astype(np.int64), fy[ok].astype(np.int64)
            for j, i in enumerate(ok):
                out[i] = table.get((int(kx[j]), int(ky[j])), -1)
            return out
        b = self._q
        for i in range(len(b)):
            m = (out < 0) & (X >= b[i, 0]) & (X < b[i, 2]) & (Y >= b[i, 1]) & (Y < b[i, 3])
            out[m] = i
        return out

    def _native(self, x, y, crs, engine):
        if crs is None or _norm_crs(crs) == self.crs:
            return np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        return transform(np.atleast_1d(x), np.atleast_1d(y), crs, self.crs, engine=engine)

    def tiles_at(self, x, y, *, crs=None, engine: str = "auto") -> list[str | None]:
        """Tile name per point, None where there is no tile. No request."""
        t = self._tile_index(*self._native(x, y, crs, engine))
        return [self.names[i] if i >= 0 else None for i in t]

    def tiles_in(self, bbox, *, crs=None, engine: str = "auto") -> list[str]:
        """Tiles overlapping a box. No request."""
        if isinstance(bbox, str):
            e, n, s = bng_parse(bbox)
            bbox, crs = (e, n, e + s, n + s), "EPSG:27700"
        x0, y0, x1, y1 = bbox if crs is None or _norm_crs(crs) == self.crs else \
            transform_bbox(bbox, crs, self.crs, engine=engine)
        b = self._b
        m = (b[:, 0] < x1) & (b[:, 2] > x0) & (b[:, 1] < y1) & (b[:, 3] > y0)
        return [self.names[i] for i in np.flatnonzero(m)]

    def covered(self, x, y, *, crs=None, engine: str = "auto") -> np.ndarray:
        return self._tile_index(*self._native(x, y, crs, engine)) >= 0

    def sample(self, x, y, *, crs=None, z=None, layers=None, engine: str = "auto") -> Samples:
        """Values at points across tiles; NOT_COVERED where no tile exists (no request)."""
        X, Y = self._native(x, y, crs, engine)
        t = self._tile_index(X, Y)
        res_vals, status = None, np.full(X.size, NOT_COVERED, np.int8)
        req = by = 0
        for i in np.unique(t[t >= 0]):
            m = t == i
            pk = self.pack(self.names[i])
            # the tile's own arithmetic can round a point on its edge to the row or column
            # outside: move such points in by a millionth of a cell
            g = pk.geo.grid
            w, so, e, no = g.bounds
            px, py = (np.where(np.abs(v - lo) < eps, lo + eps, np.where(np.abs(v - hi) < eps, hi - eps, v))
                      for v, lo, hi, eps in ((X[m], w, e, 1e-6 * abs(g.dx)), (Y[m], so, no, 1e-6 * abs(g.dy))))
            s = pk.geo.sample(px, py, z=z, layers=layers)
            if res_vals is None:
                res_vals = np.full((X.size,) + s.values.shape[1:], np.nan, np.float32)
            res_vals[m] = s.values
            status[m] = s.status
            req, by = req + s.requests, by + s.bytes
        if res_vals is None:
            res_vals = np.full(X.size, np.nan, np.float32)
        return Samples(res_vals, status, req, by)

    def read(self, bbox, *, crs=None, z=None, layers=None, on_missing: str = "nan", engine: str = "auto") -> Window:
        """A mosaic of the box over every tile it touches; NaN where no tile exists.
        on_missing="raise" raises NotCovered (before any request) unless tiles cover it all."""
        if isinstance(bbox, str):
            e, n, s = bng_parse(bbox)
            bbox, crs = (e, n, e + s, n + s), "EPSG:27700"
        nb = tuple(map(float, bbox)) if crs is None or _norm_crs(crs) == self.crs else \
            transform_bbox(bbox, crs, self.crs, engine=engine)
        names = self.tiles_in(nb)
        dx, dy = self.manifest["cell"]
        # the mosaic grid: aligned to the first tile's cells
        ref = Grid.from_attrs(self.manifest["tiles"][names[0]]["geo"]) if names else \
            Grid(self.crs, 0.0, 0.0, dx, dy, (1, 1))
        rows, cols = ref.window(nb, clip=False)
        out_grid = ref.sub(rows, cols)
        mask = np.zeros(out_grid.shape, bool)
        for nme in names:
            g = Grid.from_attrs(self.manifest["tiles"][nme]["geo"])
            r, c = out_grid.window(g.bounds)
            mask[r, c] = True
        covered = float(mask.mean()) if mask.size else 0.0
        if on_missing == "raise" and covered < 1.0:
            raise NotCovered(f"box {bbox}: {covered:.0%} covered by tiles", covered_fraction=covered)
        if not names:
            if on_missing == "clip":
                raise NotCovered(f"box {bbox}: no tile there")
            return Window(np.full(out_grid.shape, np.nan, np.float32), out_grid, 0.0, 0, 0, [])
        out = None
        req = by = 0
        for nme in names:
            pk = self.pack(nme)
            w = pk.geo.read(nb, z=z, layers=layers, on_missing="clip")
            if out is None:
                out = np.full(w.data.shape[:-2] + out_grid.shape, np.nan, np.float32)
            r, c = out_grid.window(w.grid.bounds)
            out[..., r, c] = w.data
            req, by = req + w.requests, by + w.bytes
        win = Window(out, out_grid, covered, req, by, names)
        if on_missing == "clip":
            rr = np.flatnonzero(mask.any(1))
            cc = np.flatnonzero(mask.any(0))
            r, c = slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1)
            win = Window(out[..., r, c], out_grid.sub(r, c), covered, req, by, names)
        return win

    def plan(self, bbox, *, crs=None, z=None, layers=None, engine: str = "auto") -> dict:
        """Requests and bytes to read a box: opening each tile not yet open (one request of up
        to 192 KiB) plus its chunks. Tiles must be opened to plan their chunks, so this costs
        those opening requests."""
        names = self.tiles_in(bbox, crs=crs, engine=engine)
        from .cloudpack import HEAD_READ
        total = {"tiles": names, "open_requests": sum(n not in self._open for n in names),
                 "open_bytes_max": sum(n not in self._open for n in names) * HEAD_READ,
                 "http_requests": 0, "wire_bytes": 0, "chunks_touched": 0}
        for n in names:
            p = self.pack(n).geo.plan(bbox, crs=crs, z=z, layers=layers, engine=engine)
            for k in ("http_requests", "wire_bytes", "chunks_touched"):
                total[k] += int(p.get(k, 0))
        return total

    def to_geojson(self, *, engine: str = "auto") -> dict:
        """Tile outlines as GeoJSON in longitude/latitude, for a web map of coverage."""
        b = self._b
        if not len(b):
            return {"type": "FeatureCollection", "features": []}
        # every outline at once: 11 points per edge, one conversion for all tiles
        t = np.linspace(0, 1, 11)[None, :]
        x0, y0, x1, y1 = (b[:, i:i + 1] for i in range(4))
        one = np.ones_like(t)
        xs = np.concatenate([x0 + (x1 - x0) * t, x1 * one, x1 + (x0 - x1) * t, x0 * one], axis=1)
        ys = np.concatenate([y0 * one, y0 + (y1 - y0) * t, y1 * one, y1 + (y0 - y1) * t], axis=1)
        lon, lat = to_lonlat(xs, ys, self.crs, engine=engine)
        rings = np.stack([np.round(lon, 7), np.round(lat, 7)], axis=-1).tolist()
        feats = []
        for n, ring in zip(self.names, rings):
            ring.append(ring[0])
            feats.append({"type": "Feature", "properties": {"tile": n, "bytes": self.manifest["tiles"][n].get("bytes")},
                          "geometry": {"type": "Polygon", "coordinates": [ring]}})
        return {"type": "FeatureCollection", "features": feats}
