"""Which decoder neve uses.

Two decoders give bit-identical values:

* "rust":  the `neve_rs` extension (`pip install "neve[fast]"`), multi-threaded with the
           GIL released; used automatically when it can be imported.
* "numba": the pure-Python reference decoder (compiled by numba), always available.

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
    return "rust" if neve_rs() is not None else "numba"


def get_backend():
    """The backend packs opened now would use: "rust" or "numba"."""
    return resolve()
