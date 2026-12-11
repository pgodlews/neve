"""Shared fixture: a small local Névé tree (synthetic fields, 2 hours a day, no network)."""
import pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import build, pack
from neve.tiers import PROFILES, TIERS

H = 2
# 2020-01-30 .. 2020-02-02: four days across a month boundary
MONTHS = {"2020-01": ["2020-01-30", "2020-01-31"], "2020-02": ["2020-02-01", "2020-02-02"]}
VARS = ("t2m", "msl", "sst", "tp")


def synthetic(v, T, seed):
    r = np.random.default_rng(seed)
    y = np.linspace(0, 3, pack.NY)[:, None]
    x = np.linspace(0, 6, pack.NX)[None, :]
    if v == "tp":                                    # rain: mostly dry, some wet patches
        w = np.stack([np.maximum(0, np.sin(3 * x + t) * np.cos(2 * y) - 0.3 + r.normal(0, 0.05, (pack.NY, pack.NX)))
                      for t in range(T)])
        return (w * 2e-3).astype(np.float32)
    off = {"t2m": 270.0, "msl": 101000.0, "sst": 285.0}[v]
    amp = 200.0 if v == "msl" else 20.0
    base = off + amp * np.cos(y) + 5 * np.sin(x)
    a = np.stack([base + t * 0.3 + r.normal(0, 0.2, base.shape) for t in range(T)]).astype(np.float32)
    if v == "sst":
        a[:, 200:330, 300:520] = np.nan              # "land"
        a[:, :, 1400:] = np.nan                      # across the 0 E seam
    if v == "t2m":
        a[:, 300:310, 100:120] = np.nan
    return a


@pytest.fixture(scope="session")
def neve_root(tmp_path_factory):
    """Month packs for VARS at their 'standard' tiers; returns (root, truth) where truth
    maps (var, date) -> the encoder's input (H, 721, 1440)."""
    root = tmp_path_factory.mktemp("neve-root")
    truth = {}
    for i, v in enumerate(VARS):
        tier = PROFILES["standard"][v]
        for month, dates in MONTHS.items():
            blobs = []
            for k, d in enumerate(dates):
                x = synthetic(v, H, seed=100 * i + 10 * int(month[-1]) + k)
                blobs.append(build.encode_day(v, x, (tier,))[tier]["blobs"])
                truth[(v, d)] = x
            p = root / f"tier{tier}/{v}/{month[:4]}/{month}.e5c"
            p.parent.mkdir(parents=True, exist_ok=True)
            pack.write(p, dict(var=v, tier=tier, eb=TIERS[v][tier], hours_per_day=H, dates=dates), blobs)
    return root, truth


def pack_path(root, v, month):
    return root / f"tier{PROFILES['standard'][v]}/{v}/{month[:4]}/{month}.e5c"
