"""Plain safe.py rain vs the wet/dry encoding, whole days, production 16 x 16 tiles.
usage: python exp/wetdry_measure.py OUT.csv"""
import csv, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from neve import pack, safe, wetdry           # noqa: E402
from neve.tiers import TIERS                  # noqa: E402

DATES = ["1980-01-15", "2000-04-15", "2015-07-15", "2024-10-15"]
from neve.paths import DATA as _D            # noqa: E402
DATA = _D / "rivals"
W = np.cos(np.deg2rad(np.linspace(90, -90, 721)))[None, :, None]


def run(args):
    date, ti = args
    x = np.load(DATA / date / "tp.npy")
    eb = TIERS["tp"][ti]
    rows = []
    for name in ("plain", "wetdry"):
        n, y = 0, np.empty_like(x)
        for (y0, y1), (x0, x1) in pack.TILES:
            t = np.ascontiguousarray(x[:, y0:y1, x0:x1])
            if name == "plain":
                b = safe.compress(t, eb, "hier2", 0.0); d = safe.decompress(b)
            else:
                b = wetdry.compress(t, eb); d = wetdry.decompress(b)
            n += len(b); y[:, y0:y1, x0:x1] = d
        e = np.abs(y.astype(np.float64) - x)
        rows.append(dict(date=date, tier=ti, eb_mm=eb * 1000, codec=name, mb=n / 1e6, bpv=8 * n / x.size,
                         total_pct=100 * ((y * W).sum() / (x * W).sum() - 1), max_over_eb=e.max() / eb,
                         rmse_mm=1000 * np.sqrt((e ** 2).mean()),
                         dry_to_wet=int(((x == 0) & (y > 0)).sum()), wet_to_dry=int(((x > 0) & (y == 0)).sum()),
                         neg=int((y < 0).sum())))
    return rows


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(d, t) for d in DATES for t in range(5)]
    with ProcessPoolExecutor(10, mp_context=mp.get_context("spawn")) as ex:
        rows = [r for rs in ex.map(run, jobs) for r in rs]
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
