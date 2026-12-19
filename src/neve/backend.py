"""Which decoder (and encoder) neve uses.

Two decoders give bit-identical values:

* "rust":  the `neve_rs` extension (`pip install "neve[fast]"`), multi-threaded with the
           GIL released; used automatically when it can be imported.
* "numba": the pure-Python reference decoder (compiled by numba); installed everywhere
           except Intel Macs, where numba has no current wheels (`neve[reference]`).

Choose with the environment variable NEVE_BACKEND=auto|rust|numba (read when a pack is
opened), with `neve.set_backend(...)` (overrides the variable for this process), or per
pack with `pack.Pack(src, backend=...)`. "rust" fails loudly if the extension is missing.
"""
import os

CHOICES = ("auto", "rust", "numba")
_forced = None
_rs = None
_rs_error = None


def neve_rs():
    """The neve_rs module, or None if it cannot be imported."""
    global _rs, _rs_error
    if _rs is None and _rs_error is None:
        try:
            import neve_rs as m
            _rs = m
        except ImportError as e:            # not installed, or built for another platform
            _rs_error = e
    return _rs


def set_backend(name):
    """Force "rust" or "numba" for this process; "auto" or None restores the default
    (NEVE_BACKEND, else rust when importable)."""
    global _forced
    if name is not None and name not in CHOICES:
        raise ValueError(f"backend {name!r}: choose from {CHOICES}")
    if name == "rust":
        _require_rust()
    _forced = None if name in (None, "auto") else name


def _require_rust():
    if neve_rs() is None:
        raise ImportError(f'the Rust decoder (neve_rs) is not importable ({_rs_error}); '
                          f'install it with: pip install "neve[fast]"')


def resolve(name=None):
    """The backend to use now: "rust" or "numba"."""
    name = name or _forced or os.environ.get("NEVE_BACKEND", "auto").strip().lower() or "auto"
    if name not in CHOICES:
        raise ValueError(f"NEVE_BACKEND={name!r}: choose from {CHOICES}")
    if name == "numba":
        return "numba"
    if name == "rust":
        _require_rust()
        return "rust"
    if neve_rs() is not None:
        return "rust"
    if not _have_numba():
        raise ImportError('no decoder: install the Rust one with pip install "neve[fast]" '
                          '(or numba for the reference decoder)')
    return "numba"


def _have_numba():
    import importlib.util
    return importlib.util.find_spec("numba") is not None


def get_backend():
    """The backend packs opened now would use: "rust" or "numba"."""
    return resolve()


# ---------------------------------------------------------------- encoder

ENCODERS = ("numba", "rust")
_forced_enc = None


def set_encoder(name):
    """Force "numba" or "rust" for this process; None restores NEVE_ENCODER (default numba)."""
    global _forced_enc
    if name is not None and name not in ENCODERS:
        raise ValueError(f"encoder {name!r}: choose from {ENCODERS}")
    if name == "rust":
        _require_rust_encoder()
    _forced_enc = name


def zstd_golden_payloads():
    """Fixed inputs shaped like what the encoders give zstd: packbits masks XOR the
    previous hour (land, a moving storm), exception lists (int64 index deltas then
    float32 values), a bound-map index, incompressible bytes, a payload of several
    128 KiB blocks, and tiny ones. Built from SHAKE-256 and integer arithmetic only,
    so every platform and NumPy version makes the same bytes."""
    import hashlib
    import numpy as np

    def raw(tag, n):
        return np.frombuffer(hashlib.shake_256(tag.encode()).digest(n), np.uint8)

    out = []
    yy, xx = np.mgrid[0:45, 0:90]
    for T, r in ((24, 9), (24, 30), (6, 3)):
        noise = raw(f"mask{T}{r}", T * 45 * 90).reshape(T, 45, 90)
        m = np.stack([((yy - 20 - t // 3) ** 2 + (xx - 30 - t) ** 2 < r * r) | (noise[t] < 3)
                      for t in range(T)])
        pk = np.packbits(m.reshape(T, -1), axis=1)
        pk[1:] ^= pk[:-1]
        out.append(pk.tobytes())
    for n in (1, 37, 4000, 40000):
        d = raw(f"exc{n}", 2 * n).astype(np.int64)
        idx = np.cumsum(1 + d[:n] * (d[n:] % 7))
        vals = (np.cumsum(d[n:].astype(np.int32) - 127) * 0.25 + 280).astype("<f4")
        out.append(np.diff(idx, prepend=0).astype("<i8").tobytes() + vals.tobytes())
    out.append((raw("ebmap", 45 * 90) // 86).astype(np.uint8).tobytes())
    out.append(raw("random", 3000).tobytes())
    ramp = (np.arange(600_000) // 977 % 251).astype(np.uint8)
    ramp[::1013] = raw("big", ramp[::1013].size)
    out.append(ramp.tobytes())
    out += [b"", b"\0" * 7, b"neve"]
    return out


# zstd_golden_digest(lambda p: pyzstd.compress(p, 19)) with the zstd the published
# data were written with: 1.5.7 (CPython 3.14) and 1.6.0 (backports.zstd 1.8.1 on
# 3.12) both give it. tests/test_backend.py checks the installed pyzstd against it.
ZSTD_GOLDEN_SHA256 = "21fdca8e9a53ebe7e65916493da27799ea7a148ac9a94b295e5ea7bf4defcf9d"


def zstd_golden_digest(compress):
    """SHA-256 over the SHA-256 of compress(p) for each golden payload."""
    import hashlib
    h = hashlib.sha256()
    for p in zstd_golden_payloads():
        h.update(hashlib.sha256(compress(p)).digest())
    return h.hexdigest()

_zstd_check = {}


def zstd_problem(m):
    """None if neve_rs's zstd level 19 writes the same bytes as pyzstd's on the golden
    payloads, else why not. The bytes, not the version strings, decide: zstd 1.5.7
    (CPython 3.14, neve_rs) and 1.6.0 (backports.zstd on 3.11-3.13) agree at level 19
    on these inputs, so the Rust encoder is usable there; a zstd that writes other
    bytes would change masks and exception lists, and the Rust encoder is refused."""
    import pyzstd
    key = (id(m), pyzstd.zstd_version)
    if key not in _zstd_check:
        if not hasattr(m, "zstd_compress19"):
            _zstd_check[key] = f"this neve_rs ({m.__version__}) predates the zstd golden check; rebuild it"
        else:
            bad = [i for i, p in enumerate(zstd_golden_payloads())
                   if m.zstd_compress19(p) != pyzstd.compress(p, 19)]
            _zstd_check[key] = None if not bad else (
                f"neve_rs zstd {m.zstd_version()} and pyzstd zstd {pyzstd.zstd_version} write "
                f"different level-19 bytes (golden payloads {bad})")
    return _zstd_check[key]


def python_zstd_problem():
    """None if pyzstd's level 19 writes the golden bytes (those of the published data),
    else why not. Decoding never depends on it; encoding with another zstd gives valid
    files whose bytes differ from the published ones (e.g. a Python built against an
    older system libzstd: zstd 1.5.5 on Ubuntu 24.04)."""
    key = "python"
    if key not in _zstd_check:
        import pyzstd
        ok = zstd_golden_digest(lambda p: pyzstd.compress(p, 19)) == ZSTD_GOLDEN_SHA256
        _zstd_check[key] = None if ok else (
            f"pyzstd (zstd {pyzstd.zstd_version}) does not write the golden level-19 bytes; "
            f"use a Python whose zstd is 1.5.7 or 1.6.0 (e.g. a uv-managed CPython, or "
            f"backports.zstd 1.8.1 on 3.11-3.13)")
    return _zstd_check[key]


def measuring_encoder(name=None):
    """The encoder for code that only measures sizes (the profiler): as `encoder()`, but
    when nothing is chosen (no name, set_encoder or NEVE_ENCODER) "rust" wherever it
    works, since both encoders write the same bytes and Rust releases the GIL."""
    if name or _forced_enc or os.environ.get("NEVE_ENCODER", "").strip():
        return encoder(name)
    return "rust" if rust_encoder_problem() is None else encoder(None)


def rust_encoder_problem():
    """Why the Rust encoder cannot be used here (a string), or None if it can."""
    m = neve_rs()
    if m is None:
        return f"neve_rs is not importable ({_rs_error})"
    if not getattr(m, "HAS_ENCODER", False):
        return f"this neve_rs ({m.__version__}) has no encoder; build rust/neve-py from this source"
    if tuple(int(p) for p in str(m.__version__).split(".")[:2]) < (0, 3):
        return (f"this neve_rs ({m.__version__}) encodes rain with dry at 0 only; "
                "neve_rs >= 0.3.0 is needed (build rust/neve-py from this source)")
    return zstd_problem(m)


def _require_rust_encoder():
    p = rust_encoder_problem()
    if p:
        raise ImportError(f"the Rust encoder cannot be used: {p}")


def encoder(name=None):
    """The encoder to use now: "numba" (default) or "rust" (also the default where numba is
    not installed, e.g. Intel Macs; both write the same bytes)."""
    default = "numba" if _have_numba() or rust_encoder_problem() else "rust"
    name = name or _forced_enc or os.environ.get("NEVE_ENCODER", default).strip().lower() or default
    if name not in ENCODERS:
        raise ValueError(f"NEVE_ENCODER={name!r}: choose from {ENCODERS}")
    if name == "rust":
        _require_rust_encoder()
    return name
