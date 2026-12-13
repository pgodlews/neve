"""NVR1 pointwise relative bounds around one ordinary NVA1 log grid."""
import math
from numbers import Real
import struct
import zlib

import numpy as np

from . import safe

MAGIC = b"NVR1"
_HEADER = struct.Struct("<4sBddH")  # magic, signed, rtol, log offset, planes
_CRC = struct.Struct("<I")
_MAX = float(np.finfo("f").max)
_MIN = float(np.finfo("f").smallest_subnormal)


def forward(x, rtol):
    """Reserve log input casting error and final float32 rounding."""
    if not isinstance(rtol, Real) or not 0 < float(rtol) < 1:
        raise ValueError("rtol must be a finite fraction strictly between 0 and 1")
    rtol = float(rtol)
    signed = bool(np.any(x <= 0))
    smallest = math.inf
    for plane in x:
        a = np.abs(plane[(plane != 0) & ~np.isnan(plane)]).astype(float)
        if a.size:
            smallest = min(smallest, a.min())
            if a.max() > _MAX or smallest < _MIN:
                raise ValueError("nonzero magnitude outside the finite float32 range")
    # Separate zero from both signs even for rtol near one.
    offset = 2. - math.log(smallest) if signed and np.isfinite(smallest) else 0.
    encoded = np.zeros(x.shape, dtype="f")
    cast = 0.
    for plane, dest in zip(x, encoded):
        valid = (plane != 0) & ~np.isnan(plane)
        a = plane[valid].astype(float)
        logs = np.log(np.abs(a))
        if signed:
            logs = np.copysign(logs+offset, a)
        dest[np.isnan(plane)] = np.nan
        dest[valid] = logs
        cast = max(cast, np.max(np.abs(logs-dest[valid]), initial=0.))
    eb = math.log1p(rtol)-float(cast)-float(np.finfo("f").eps)
    if eb <= 0:
        raise ValueError("rtol too small for float32 log values")
    return encoded, eb, (signed, rtol, offset)


def inverse(z, params):
    signed, _, offset = params
    values = z.astype(float)
    if np.isinf(values).any():
        raise ValueError("invalid infinite log value")
    if signed:
        values = np.abs(values)-offset
    # Clamp at the representable endpoints. Subnormal rounding is checked
    # explicitly by seal(), as is the delivered error for every other value.
    values = np.exp(np.clip(values, math.log(_MIN), math.log(_MAX))).astype("f")
    if signed:
        np.copysign(values, z, out=values)
        values[np.abs(z) < 1] = 0.
    values[np.isnan(z)] = np.nan
    return values


def seal(data, params, original, decoded):
    """Verify the actual delivered samples and bind each plane to its digest."""
    signed, rtol, offset = params
    digests = []
    for plane, z in zip(original, decoded, strict=True):
        y = inverse(z, params)
        valid = ~np.isnan(plane)
        if not np.array_equal(valid, ~np.isnan(y)):
            raise ValueError("relative reconstruction changed missing values")
        a = plane[valid].astype(float)
        if not np.all(np.abs(y[valid]-a) <= rtol*np.abs(a)):
            raise ValueError("float32 reconstruction cannot meet rtol")
        digests.append(safe._digest(y))
    header = _HEADER.pack(MAGIC, signed, rtol, offset, len(digests)) + b"".join(digests)
    return header + _CRC.pack(zlib.crc32(header)) + data


def unwrap(data):
    if len(data) < _HEADER.size:
        raise ValueError("truncated relative header")
    magic, signed, rtol, offset, count = _HEADER.unpack_from(data)
    end = _HEADER.size+8*count
    inner = end + _CRC.size
    if (magic != MAGIC or signed > 1 or not 0 < rtol < 1 or not count
            or not -87 <= offset <= 106 or (not signed and offset != 0)
            or len(data) < inner+12 or data[inner:inner+4] != b"NVA1"
            or struct.unpack_from("<H", data, inner+6)[0] != count):
        raise ValueError("invalid relative header")
    if _CRC.unpack_from(data, end)[0] != zlib.crc32(memoryview(data)[:end]):
        raise ValueError("relative header checksum mismatch")
    return data[inner:], (signed, rtol, offset), data[_HEADER.size:end]


def restore(z, params, digests, index):
    if index is not None:
        start = 8*index
        digests = digests[start:start+8]
    planes = z if z.ndim == 3 else z[None]
    result = np.empty(planes.shape, dtype="f")
    for i, plane in enumerate(planes):
        result[i] = inverse(plane, params)
        if safe._digest(result[i]) != digests[8*i:8*i+8]:
            raise ValueError("relative output digest mismatch")
    return result.reshape(z.shape)
