"""Materialize 3-hourly native 0.25-deg (90 x 270) Leeds/UK 6-tile archive via open_dataset range reads.

Fetches ONLY the 6 Névé tiles [32, 46, 47, 48, 62, 63] over HTTP byte-range reads,
computes exact static land-sea mask & barometric orography proxy from ERA5 itself,
normalizes in float32, and saves compact float16 yearly shards + exact wet/dry masks.
"""
import argparse
import calendar
import concurrent.futures
import gc
import json
import os
import shutil
import time
from pathlib import Path

import dask
import numpy as np
import neve

from config import (
    DATA_ROOT,
    FINAL_ERA5_END,
    GRID_HW,
    LAT_BOX,
    LON_BOX,
    MSL_IDX,
    NAN_IDXS,
    SP_IDX,
    SST_IDX,
    STEP_HOURS,
    TP_IDX,
    VARS_LONG,
)


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def load_span(profile: str, start: str, end: str, dask_workers: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Range-read [start, end] at 3-hourly cadence -> (raw_f32, hours_i64, lats, lons, attrs)."""
    with dask.config.set(scheduler="threads", num_workers=dask_workers):
        ds = neve.open_dataset(
            "era5",
            profile=profile,
            variables=VARS_LONG,
            start=start,
            end=end,
            lat=LAT_BOX,
            lon=LON_BOX,
        )
        ds = ds.isel(time=slice(None, None, STEP_HOURS)).compute()
    raw = np.stack([ds[v].values for v in VARS_LONG], axis=1).astype(np.float32)  # (T, 18, 90, 270)
    assert raw.shape[2:] == GRID_HW, f"Unexpected grid shape {raw.shape[2:]} != {GRID_HW}"
    hours = ds.time.values.astype("datetime64[h]").astype(np.int64)
    lats = ds.latitude.values.astype(np.float32)
    lons = ds.longitude.values.astype(np.float32)
    meta = {
        "units": {v: ds[v].attrs.get("units", "") for v in VARS_LONG},
        "error_bounds": {v: float(ds[v].attrs.get("error_bound", 0.0)) for v in VARS_LONG},
        "revision": ds.attrs.get("revision", ""),
    }
    return raw, hours, lats, lons, meta


def compute_stats_and_static(out_dir: Path, profile: str) -> tuple[dict, dict]:
    stats_path = out_dir / "stats.json"
    static_path = out_dir / "static_fields.npz"
    if stats_path.exists() and static_path.exists():
        return json.loads(stats_path.read_text()), dict(np.load(static_path))

    print(f"[stats] Sampling 12 multi-decade months on profile={profile} for stats & static terrain...", flush=True)
    t0 = time.time()
    sample_years = [1980, 1984, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]
    C = len(VARS_LONG)
    n_cnt = np.zeros(C, np.float64)
    s1 = np.zeros(C, np.float64)
    s2 = np.zeros(C, np.float64)
    orog_sum = np.zeros(GRID_HW, np.float64)
    orog_n = 0
    land_mask = None
    lats = lons = meta_last = None

    for m_idx, yr in enumerate(sample_years, start=1):
        start = f"{yr}-{m_idx:02d}-01"
        end = f"{yr}-{m_idx:02d}-10"
        raw, _, lats, lons, meta_last = load_span(profile, start, end)
        if land_mask is None:
            land_mask = np.isnan(raw[0, SST_IDX]).astype(np.float32)
        z_m = np.clip(-8400.0 * np.log(np.clip(raw[:, SP_IDX] / np.clip(raw[:, MSL_IDX], 8e4, 1.1e5), 0.5, 1.05)), 0.0, 5000.0)
        orog_sum += z_m.mean(axis=0, dtype=np.float64)
        orog_n += 1

        raw[:, TP_IDX] = np.log1p(np.clip(raw[:, TP_IDX] * 1000.0, 0.0, None))
        for c in range(C):
            vals = raw[:, c]
            vals = vals[np.isfinite(vals)].astype(np.float64)
            n_cnt[c] += vals.size
            s1[c] += vals.sum()
            s2[c] += (vals * vals).sum()

    mean = s1 / np.maximum(n_cnt, 1.0)
    std = np.sqrt(np.maximum(s2 / np.maximum(n_cnt, 1.0) - mean * mean, 1e-12))
    orog_m = (orog_sum / orog_n).astype(np.float32)
    orog_norm = (orog_m / max(float(orog_m.max()), 1.0)).astype(np.float32)

    stats = {
        "profile": profile,
        "channels": VARS_LONG,
        "units": meta_last["units"],
        "error_bounds": meta_last["error_bounds"],
        "revision": meta_last["revision"],
        "tp_transform": "log1p(tp_m * 1000.0)",
        "mean": [float(m) for m in mean],
        "std": [float(s) for s in std],
    }
    save_json(stats_path, stats)
    np.savez(static_path, land_mask=land_mask, orography_m=orog_m, orography_norm=orog_norm, lats=lats, lons=lons)
    print(f"[stats] Done in {time.time() - t0:.1f}s | land={land_mask.mean()*100:.1f}% | max orog={orog_m.max():.0f}m", flush=True)
    return stats, {"land_mask": land_mask, "orography_m": orog_m, "orography_norm": orog_norm, "lats": lats, "lons": lons}


def materialize_year(out_dir_str: str, profile: str, year: int, mean_list: list[float], std_list: list[float]) -> str:
    out_dir = Path(out_dir_str)
    npy_path = out_dir / f"{year}.npy"
    wet_path = out_dir / f"{year}_wet.npy"
    hrs_path = out_dir / f"{year}_hours.npy"
    if npy_path.exists() and wet_path.exists() and hrs_path.exists():
        return f"[{profile}] {year}: cached"

    mean = np.asarray(mean_list, dtype=np.float32)
    std = np.asarray(std_list, dtype=np.float32)
    max_month = 8 if year == 2026 else 12
    quarters = [(m, min(m + 2, max_month)) for m in range(1, max_month + 1, 3)]

    t0 = time.time()
    fp16_chunks, wet_chunks, hrs_chunks = [], [], []
    for m0, m1 in quarters:
        last_day = calendar.monthrange(year, m1)[1]
        s_str, e_str = f"{year}-{m0:02d}-01", f"{year}-{m1:02d}-{last_day:02d}"
        for attempt in range(4):
            try:
                raw, hours, _, _, _ = load_span(profile, s_str, e_str, dask_workers=6)
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                wait = 15 * (attempt + 1)
                print(f"[{profile}] {year} Q{m0}-{m1} retry {attempt+1}/3: {exc} (sleeping {wait}s)", flush=True)
                time.sleep(wait)
        wet = (raw[:, TP_IDX] > 0.0).astype(np.uint8)
        raw[:, TP_IDX] = np.log1p(np.clip(raw[:, TP_IDX] * 1000.0, 0.0, None))
        raw -= mean[None, :, None, None]
        raw /= std[None, :, None, None]
        for c in NAN_IDXS:
            np.nan_to_num(raw[:, c], copy=False, nan=0.0)
        fp16_chunks.append(np.clip(raw, -30.0, 30.0).astype(np.float16))
        wet_chunks.append(wet)
        hrs_chunks.append(hours)
        del raw
        gc.collect()

    fp16 = np.concatenate(fp16_chunks, axis=0)
    wet_all = np.concatenate(wet_chunks, axis=0)
    hrs_all = np.concatenate(hrs_chunks, axis=0)

    for target, arr in [(npy_path, fp16), (wet_path, wet_all), (hrs_path, hrs_all)]:
        tmp = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, target)

    dt = time.time() - t0
    msg = f"[{profile}] {year}: {fp16.shape} ({fp16.nbytes/1e9:.2f} GB fp16) | wet={wet_all.mean()*100:.1f}% | {dt:.1f}s"
    print(msg, flush=True)
    return msg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["fine", "standard", "compact"], default="fine")
    ap.add_argument("--start-year", type=int, default=1979)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=3, help="Concurrent year worker processes")
    ap.add_argument("--stats-from", type=str, default=None, help="Reuse stats.json from another profile dir (e.g. fine)")
    args = ap.parse_args()

    out_dir = DATA_ROOT / args.profile
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stats_from:
        src = Path(args.stats_from)
        stats = json.loads((src / "stats.json").read_text())
        save_json(out_dir / "stats.json", stats)
        if not (out_dir / "static_fields.npz").exists():
            shutil.copy(src / "static_fields.npz", out_dir / "static_fields.npz")
    else:
        stats, _ = compute_stats_and_static(out_dir, args.profile)

    mean_list = list(stats["mean"])
    std_list = list(stats["std"])
    years = [y for y in range(args.start_year, args.end_year + 1) if not (out_dir / f"{y}.npy").exists()]
    print(f"[{args.profile}] Materializing {len(years)} remaining years ({args.start_year}..{args.end_year}) with {args.workers} workers...", flush=True)

    t_all = time.time()
    if args.workers <= 1:
        for y in years:
            materialize_year(str(out_dir), args.profile, y, mean_list, std_list)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(materialize_year, str(out_dir), args.profile, y, mean_list, std_list) for y in years]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    print(f"[{args.profile}] Completed {args.start_year}..{args.end_year} in {(time.time() - t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
