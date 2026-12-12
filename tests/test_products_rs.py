"""The per-day `products` header key (era5 / era5t) through the Rust bindings: neve_rs.Pack
reads and checks it as neve.pack does, and Pack._rs refuses a file whose products changed
after the Python open. Skipped when neve_rs is not installed."""
import pathlib

import numpy as np
import pytest

from neve import build, pack
from neve.tiers import TIERS

neve_rs = pytest.importorskip("neve_rs")
FIXTURE = pathlib.Path(__file__).parents[1] / "rust/neve-decode/tests/fixtures/products/mixed.e5c"


def _write(path, dates, products=None):
    blobs = [build.encode_day("t2m", np.full((1, pack.NY, pack.NX), 280 + k, np.float32), (0,))[0]["blobs"]
             for k in range(len(dates))]
    h = dict(var="t2m", tier=0, eb=TIERS["t2m"][0], hours_per_day=1, dates=dates)
    if products is not None:
        h["products"] = products
    pack.write(path, h, blobs)


def test_neve_rs_products(tmp_path):
    dates = ["2026-11-29", "2026-11-30"]
    _write(tmp_path / "final.e5c", dates)
    _write(tmp_path / "mixed.e5c", dates, ["era5", "era5t"])
    assert neve_rs.Pack(str(tmp_path / "final.e5c")).products == ["era5", "era5"]
    assert neve_rs.Pack(str(tmp_path / "mixed.e5c")).products == ["era5", "era5t"]
    # the committed fixture (written by neve.pack.write) reads the same in both readers
    assert neve_rs.Pack(str(FIXTURE)).products == pack.Pack(str(FIXTURE)).products == ["era5", "era5", "era5t"]
    p = pack.Pack(str(tmp_path / "mixed.e5c"), backend="rust")
    assert p._rs.products == p.products == ["era5", "era5t"]


def test_neve_rs_refuses_bad_products(tmp_path):
    # pack.write refuses these, so patch the header of a valid pack (and its checksum)
    import hashlib, json, struct
    _write(tmp_path / "ok.e5c", ["2026-11-30"], ["era5t"])
    b = (tmp_path / "ok.e5c").read_bytes()
    hl = struct.unpack("<I", b[6:10])[0]
    h = json.loads(b[42:42 + hl])
    ib = b[42 + hl:42 + hl + h["index_bytes"]]
    for bad in (["era5", "era5t"], ["final"], "era5t", [1]):
        hb = json.dumps(dict(h, products=bad), separators=(",", ":"), sort_keys=True).encode()
        f = tmp_path / "bad.e5c"
        f.write_bytes(b[:6] + struct.pack("<I", len(hb)) + hashlib.sha256(hb + ib).digest() + hb + b[42 + hl:])
        with pytest.raises(ValueError, match="products"):
            pack.Pack(str(f))
        with pytest.raises(ValueError, match="products"):
            neve_rs.Pack(str(f))


def test_rs_cross_check_sees_changed_products(tmp_path):
    """Same dates and hours, products changed between the Python and the Rust open."""
    f = tmp_path / "m.e5c"
    _write(f, ["2026-11-29", "2026-11-30"], ["era5", "era5t"])
    p = pack.Pack(str(f), backend="rust")
    _write(f, ["2026-11-29", "2026-11-30"], ["era5t", "era5t"])
    with pytest.raises(ValueError, match="changed while open"):
        p._rs
