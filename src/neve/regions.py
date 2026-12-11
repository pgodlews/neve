"""Areas of interest on the ERA5 0.25 deg grid: box, circle/ellipse, polygon.

Each returns a boolean mask (721 x 1440), True inside. A region is described by
a few numbers (stored with the data as JSON), and the decoder rebuilds the same
mask from them, so the shape costs nothing in the compressed stream.

Longitudes are degrees east; negative values (west) are fine. Shapes that cross
the 0 deg meridian (the UK) or the date line work.
"""
import numpy as np

LAT = np.linspace(90, -90, 721)
LON = np.arange(1440) * 0.25
R_KM = 6371.0


def _grid():
    return np.meshgrid(LAT, LON, indexing="ij")


def _dlon(lon, lon0):
    """Signed longitude difference in (-180, 180]."""
    return (lon - lon0 + 180.0) % 360.0 - 180.0


def box(lat_min, lat_max, lon_min, lon_max):
    la, lo = _grid()
    if lon_max - lon_min >= 360.0:          # a full turn is the whole circle, not 0 deg
        return (la >= lat_min) & (la <= lat_max)
    w = (lon_max - lon_min) % 360.0
    return (la >= lat_min) & (la <= lat_max) & (((lo - lon_min) % 360.0) <= w)


def ellipse(lat0, lon0, a_km, b_km=None, angle_deg=0.0):
    """Ellipse on the local tangent plane: semi-axes in km, angle from east,
    counter-clockwise. b_km=None gives a circle."""
    b_km = a_km if b_km is None else b_km
    la, lo = _grid()
    dx = np.radians(_dlon(lo, lon0)) * R_KM * np.cos(np.radians(lat0))
    dy = np.radians(la - lat0) * R_KM
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (u / a_km) ** 2 + (v / b_km) ** 2 <= 1.0


def polygon(vertices):
    """vertices: [(lat, lon), ...], e.g. a hand-drawn outline or a country border
    (for a country with several parts, OR the masks of each part)."""
    from matplotlib.path import Path
    v = np.asarray(vertices, float)
    lon0 = v[0, 1]
    px = _dlon(v[:, 1], lon0)                  # unwrap around the first vertex
    path = Path(np.c_[px, v[:, 0]])
    la, lo = _grid()
    pts = np.c_[_dlon(lo, lon0).ravel(), la.ravel()]
    return path.contains_points(pts).reshape(la.shape)


def describe(kind, **params):
    """The JSON-able description stored alongside compressed data."""
    return {"kind": kind, **params}


def build(desc):
    d = dict(desc); kind = d.pop("kind")
    return {"box": box, "ellipse": ellipse, "polygon": polygon}[kind](**d)


# A rough hand-drawn outline of Great Britain, for demos.
GREAT_BRITAIN = [
    (50.0, -5.8), (50.6, -1.2), (50.8, 1.4), (51.4, 1.5), (52.9, 1.8), (53.6, 0.2),
    (55.0, -1.3), (56.0, -2.5), (57.7, -1.7), (58.7, -3.0), (58.6, -5.1), (57.6, -6.5),
    (56.3, -6.4), (55.3, -5.8), (54.6, -3.6), (53.3, -4.7), (52.0, -5.3), (51.6, -5.2),
    (51.2, -4.3), (50.0, -5.8),
]
