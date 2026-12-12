"""Write mixed.e5c: a small month pack with the optional `products` header key, made by
the Python writer (neve.pack.write) as the ERA5T builder does. Three days of t2m tier 0,
one hour a day, every tile constant (280, 281, 282 K on days 0, 1, 2); days 0-1 final
ERA5, day 2 provisional ERA5T. Run from the repository root:

    PYTHONPATH=src python rust/neve-decode/tests/fixtures/products/make.py
"""
import pathlib

import numpy as np

from neve import build, pack
from neve.tiers import TIERS

OUT = pathlib.Path(__file__).with_name("mixed.e5c")
DATES = ["2026-11-28", "2026-11-29", "2026-11-30"]
PRODUCTS = ["era5", "era5", "era5t"]

blobs = [build.encode_day("t2m", np.full((1, pack.NY, pack.NX), 280 + k, np.float32), (0,))[0]["blobs"]
         for k in range(len(DATES))]
pack.write(OUT, dict(var="t2m", tier=0, eb=TIERS["t2m"][0], hours_per_day=1, month="2026-11",
                     dates=DATES, products=PRODUCTS), blobs)
assert pack.Pack(str(OUT)).products == PRODUCTS
print(OUT, OUT.stat().st_size, "bytes")
