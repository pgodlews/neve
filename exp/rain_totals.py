"""Rain totals and the wet/dry pattern on the dataset card's sample: every rain (tp)
variable-day of exp/rivals.py's 1 % stratified sample (171 days, 1979-2026), at the
published bounds (0.1 mm: compact and standard; 0.01 mm: fine).

    python exp/rain_totals.py OUT_DIR [--workers 6]

Per day, bound and codec, one row in OUT_DIR/<date>.csv (resumes: finished days are
skipped):
    neve     the published coding (wet/dry map, wetdry.py), 16 x 16 tiles
    plain    the same hier2 coding without the wet/dry map (safe.py)
    sz3      SZ3, default settings, absolute bound
total_pct is the area-weighted (cos latitude) global rain total of the day relative to
ERA5's, in percent. ERA5 stores dry as 0, -1.86e-9 m or +1.86e-9 m depending on the day
(a packing offset; the smallest real rain is about 5e-7 m), so dry means <= DRY = 1e-8 m
and wet > DRY, in the source and in the decoded field. dry_to_wet / wet_to_dry count
point-hours whose state changed; dry_max_mm is the largest decoded value on a dry
point; neg counts values below -DRY; era5_dry is how the day stores dry.
"""
import argparse, csv, os, pathlib, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from neve import build, pack, safe, wetdry    # noqa: E402
from neve.tiers import TIERS                  # noqa: E402

W = np.cos(np.deg2rad(np.linspace(90, -90, 721)))[None, :, None]
DRY = 1e-8
TIER_IDX = (2, 4)
FIELDS = ["date", "tier", "eb_mm", "codec", "bpv", "total_pct", "max_over_eb", "rmse_mm",
          "dry_to_wet", "wet_to_dry", "dry_max_mm", "neg", "wet_share", "era5_dry", "error"]


def code(name, x, eb):
    if name == "sz3":
        from neve import codecs
        c = codecs.BY_NAME["sz3"]; c.var = "tp"
        blobs = c.encode(x, eb)
        return sum(map(len, blobs)), np.asarray(c.decode(blobs, x.shape, eb), np.float32)
    n, y = 0, np.empty_like(x)
    for (y0, y1), (x0, x1) in pack.TILES:
        t = np.ascontiguousarray(x[:, y0:y1, x0:x1])
        if name == "plain":
            b = safe.compress(t, eb, "hier2", 0.0); d = safe.decompress(b)
        else:                                    # the production encoder and the reader's decoder
            from neve import rust_encode
            b = rust_encode.wetdry_compress(t, eb, dry_below=build.DRY_BELOW); d = wetdry.decode_any(b)
        n += len(b); y[:, y0:y1, x0:x1] = d
    return n, y


def day(date, out):
    import rivals
    try:
        x = rivals.load(date, "tp")
        dry = x <= DRY
        lv = np.unique(x[dry]) if dry.any() else np.array([])
        era5_dry = "none" if not len(lv) else "/".join(f"{v:.3g}" for v in lv[:3]) + ("/..." if len(lv) > 3 else "")
        rows = []
        for ti in TIER_IDX:
            eb = TIERS["tp"][ti]
            for name in ("neve", "plain", "sz3"):
                r = dict(date=date, tier=ti, eb_mm=eb * 1000, codec=name, error="")
                try:
                    n, y = code(name, x, eb)
                    e = np.abs(y.astype(np.float64) - x)
                    r.update(bpv=8 * n / x.size, total_pct=100 * ((y * W).sum() / (x * W).sum() - 1),
                             max_over_eb=e.max() / eb, rmse_mm=1000 * np.sqrt((e ** 2).mean()),
                             dry_to_wet=int((dry & (y > DRY)).sum()), wet_to_dry=int((~dry & (y <= DRY)).sum()),
                             dry_max_mm=1000 * float(y[dry].max()) if dry.any() else 0.0,
                             neg=int((y < -DRY).sum()), wet_share=float((~dry).mean()), era5_dry=era5_dry)
                except Exception as ex:
                    r["error"] = f"{type(ex).__name__}: {ex}"[:200]
                rows.append(r)
        f = out / f"{date}.csv"
        with open(f.with_suffix(".tmp"), "w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
        os.replace(f.with_suffix(".tmp"), f)
        return sum(1 for r in rows if r["error"])
    finally:
        (rivals.data_dir() / date / "tp.npy").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    import rivals
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dates = [d for d, v in rivals.stratified_sample(0.01) if v == "tp"]
    todo = [d for d in dates if not (out / f"{d}.csv").exists()]
    print(f"{len(dates)} rain days in the sample, {len(todo)} to do", flush=True)
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(day, d, out): d for d in todo}
        for f in as_completed(futs):
            try:
                print(futs[f], "done", f.result(), "errors", flush=True)
            except Exception as e:
                print(futs[f], "FAILED", type(e).__name__, str(e)[:200], flush=True)


if __name__ == "__main__":
    main()
