"""Drop-in Zarr v3 `ArrayBytesCodec` backed by Névé's error-bounded `hier2` / `varbound`.

Usage:
    import zarr
    from neve.zarr_codec import NeveHier2Codec

    arr = zarr.create_array(
        "out.zarr", shape=(64, 128, 128), chunks=(16, 32, 32),
        dtype="float32", serializer=NeveHier2Codec(eb=0.05), compressors=[], overwrite=True,
    )
    arr[:] = data

Supports 2-D and 3-D float16/float32/float64 Zarr chunks, uniform `eb`,
physical limits `lo`/`hi`, value-interval `rules`, and native NaN masks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from zarr.abc.codec import ArrayBytesCodec
from zarr.core.array_spec import ArraySpec
from zarr.core.buffer import Buffer, NDBuffer
from zarr.core.common import JSON, parse_named_configuration
from zarr.registry import register_codec

from . import backend as _backend, safe

CODEC_NAME = "neve.hier2"


@dataclass(frozen=True)
class NeveHier2Codec(ArrayBytesCodec):
    """Zarr v3 ArrayBytesCodec wrapping Névé's verified `E5C1` (`hier2`/`varbound`)."""

    eb: float
    lo: float | None = None
    hi: float | None = None
    rules: tuple[tuple[float, float, float], ...] = field(default_factory=tuple)
    strict: bool = True

    is_fixed_size: bool = False

    def __post_init__(self):
        eb = float(self.eb)
        if not (math.isfinite(eb) and eb > 0.0):
            raise ValueError(f"NeveHier2Codec requires finite positive eb, got {self.eb}")
        object.__setattr__(self, "eb", eb)
        lo = None if self.lo is None or not math.isfinite(float(self.lo)) else float(self.lo)
        hi = None if self.hi is None or not math.isfinite(float(self.hi)) else float(self.hi)
        if lo is not None and hi is not None and not lo < hi:
            raise ValueError(f"lo ({lo}) must be less than hi ({hi})")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        rules_t = tuple(tuple(float(v) for v in r) for r in self.rules)
        object.__setattr__(self, "rules", rules_t)

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        arr = np.asarray(chunk_array.as_numpy_array())
        if arr.ndim not in (2, 3):
            raise ValueError(f"NeveHier2Codec supports 2-D or 3-D chunks, got shape {arr.shape}")
        arr3 = arr[None] if arr.ndim == 2 else arr
        if arr3.dtype.itemsize <= 4:
            arr3 = arr3.astype(np.float32, copy=False)
        lo = -np.inf if self.lo is None else self.lo
        hi = np.inf if self.hi is None else self.hi
        enc = _backend.encoder(None)
        if enc == "rust" and not self.rules and arr3.dtype == np.float32:
            from . import rust_encode
            blob = rust_encode.compress(arr3, self.eb, method="hier2", lo=lo, hi=hi, strict=self.strict)
        else:
            blob = safe.compress(arr3, self.eb, method="hier2", lo=lo, hi=hi, rules=self.rules, strict=self.strict)
        return chunk_spec.prototype.buffer.from_bytes(blob)

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        return self._encode_sync(chunk_array, chunk_spec)

    def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        raw = chunk_bytes.to_bytes()
        if _backend.resolve(None) == "rust":
            arr3 = _backend.neve_rs().decode_blobs(raw, [(0, len(raw))], threads=1)[0]
        else:
            arr3 = safe.decompress(raw)
        out = arr3[0] if len(chunk_spec.shape) == 2 else arr3
        if out.shape != chunk_spec.shape:
            raise ValueError(f"decoded chunk shape {out.shape} != expected {chunk_spec.shape}")
        if out.dtype != chunk_spec.dtype.to_native_dtype():
            out = out.astype(chunk_spec.dtype.to_native_dtype(), copy=False)
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(np.ascontiguousarray(out))

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._decode_sync(chunk_bytes, chunk_spec)

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        raise NotImplementedError("NeveHier2Codec produces variable-sized chunks")

    def to_dict(self) -> dict[str, JSON]:
        cfg: dict[str, Any] = {"eb": self.eb, "strict": self.strict}
        if self.lo is not None:
            cfg["lo"] = self.lo
        if self.hi is not None:
            cfg["hi"] = self.hi
        if self.rules:
            cfg["rules"] = [list(r) for r in self.rules]
        return {"name": CODEC_NAME, "configuration": cfg}

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> NeveHier2Codec:
        _, cfg = parse_named_configuration(data, CODEC_NAME, require_configuration=True)
        cfg = dict(cfg or {})
        if "rules" in cfg and cfg["rules"] is not None:
            cfg["rules"] = tuple(tuple(float(v) for v in r) for r in cfg["rules"])
        return cls(**cfg)


register_codec(CODEC_NAME, NeveHier2Codec)
