#!/usr/bin/env python3
"""Multi-season 0.1° ERA5-Land NVPK pilot benchmark (EODC Icechunk or Earth Data Hub Zarr).

Measures real download throughput, multi-threaded neve-rs encode speed across all 3 tiers
in one download pass, exact 0.1° land-bpv, EWD2 dry-zero & rainfall mass accuracy,
1-GET 0.4° preview latency, and 48-year (1979–2026) archive projections.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import neve
from neve import era5land

EODC_FAMILIES = {
    "t2m": "2m_temperature",
    "tp": "pressure_precipitation",
    "swvl1": "soil_water",
    "stl1": "soil_temperature",
    "sde": "snow",
}

DEFAULT_WINDOWS = [
    ("2022-01-01", "2022-01-07"),  # NH winter / peak snow
    ("2022-04-01", "2022-04-07"),  # Spring snowmelt / freeze-thaw
    ("2022-07-01", "2022-07-07"),  # NH summer / convection
    ("2022-10-01", "2022-10-07"),  # Autumn transition
]


def load_eodc_window(var: str, start_date: str, end_date: str, *, dl_threads: int = 16) -> tuple[np.ndarray, float]:
    """Download one inclusive date window `[start_date 00:00, end_date 23:00]` from EODC Icechunk."""
    import icechunk
    import xarray as xr

    fam = EODC_FAMILIES[var]
    t0 = time.perf_counter()
    storage = icechunk.s3_storage(
        bucket="era5land",
        prefix="v1",
        region="default",
        endpoint_url="https://objects.eodc.eu",
        force_path_style=True,
        anonymous=True,
    )
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session(branch="main")
    ds = xr.open_zarr(session.store, group=f"space/{fam}/0", consolidated=False)
    da = ds[var].sel(time=slice(f"{start_date}T00:00:00", f"{end_date}T23:00:00"))
    n_t = da.sizes["time"]
    ny, nx = da.sizes["latitude"], da.sizes["longitude"]
    out = np.empty((n_t, ny, nx), dtype=np.float32)

    # Parallel slice load in 24-hour blocks to saturate NIC without excessive memory
    blocks = [(i, min(n_t, i + 24)) for i in range(0, n_t, 24)]

    def _fetch(b):
        i0, i1 = b
        return i0, i1, da.isel(time=slice(i0, i1)).values.astype(np.float32, copy=False)

    with ThreadPoolExecutor(max_workers=min(dl_threads, len(blocks))) as pool:
        for i0, i1, blk in pool.map(_fetch, blocks):
            out[i0:i1] = blk

    dt = time.perf_counter() - t0
    return out, dt


def load_edh_window(
    var: str, start_date: str, end_date: str, *, url: str = "https://data.earthdatahub.destine.eu/era5/era5-land-v0.zarr"
) -> tuple[np.ndarray, float]:
    """Download one inclusive date window from Earth Data Hub Zarr v3 (uses ~/.netrc or EDH_TOKEN)."""
    import xarray as xr

    t0 = time.perf_counter()
    tok = os.environ.get("EDH_TOKEN")
    open_url = url.replace("https://", f"https://edh:{tok}@") if tok else url
    ds = xr.open_dataset(open_url, engine="zarr", chunks={})
    da = ds[var].sel(valid_time=slice(f"{start_date}T00:00:00", f"{end_date}T23:00:00"))
    arr = da.values.astype(np.float32, copy=False)
    dt = time.perf_counter() - t0
    return arr, dt


def eval_pack(
    arr: np.ndarray,
    var: str,
    profile: str,
    out_path: pathlib.Path,
    *,
    freeze_rules: bool = False,
    threads: int = 16,
    years: int = 48,
) -> dict:
    spec = era5land.VARIABLES[var]
    valid = ~np.isnan(arr)
    land_frac = float(valid.mean())

    t0 = time.perf_counter()
    meta = era5land.pack_era5land(
        out_path,
        arr,
        var,
        profile=profile,
        chunks=(24, 96, 96),
        order="spatial-major",
        progressive=4,
        freeze_rules=freeze_rules,
        deaccumulate=False,  # EODC is already de-accumulated hourly
        threads=threads,
    )
    enc_s = time.perf_counter() - t0

    fp = era5land.estimate_archive_footprint(
        meta, sample_land_fraction=land_frac, global_land_fraction=land_frac, years=years
    )

    # Decode preview + full with Rust backend & check scientific invariants
    with neve.open_pack(out_path, backend="rust") as pk:
        tp0 = time.perf_counter()
        prev = pk.read_preview(threads=threads)
        prev_ms = (time.perf_counter() - tp0) * 1000.0
        tf0 = time.perf_counter()
        dec = pk.read(threads=threads)
        full_ms = (time.perf_counter() - tf0) * 1000.0

    err = np.abs(dec[valid].astype(np.float64) - arr[valid].astype(np.float64))
    max_err = float(err.max())
    mean_bias = float(np.mean(dec[valid].astype(np.float64) - arr[valid].astype(np.float64)))
    eb_target = float(spec["eb"][profile])
    assert max_err <= eb_target + 1e-7, f"{var}/{profile}: max_err {max_err} > {eb_target}"

    row = {
        "var": var,
        "profile": f"{profile}+freeze" if freeze_rules else profile,
        "eb": eb_target,
        "exact_zero": bool(spec.get("exact_zero", False)) and not freeze_rules,
        "hours": int(arr.shape[0]),
        "land_frac": round(land_frac, 5),
        "raw_mb": round(arr.nbytes / 1e6, 2),
        "pack_mb": round(out_path.stat().st_size / 1e6, 3),
        "preview_mb": round(meta["base_bytes"] / 1e6, 3),
        "global_ratio": round(fp["global_ratio"], 2),
        "bpv_land": round(fp["bpv_land"], 4),
        "est_48y_gb": round(fp["est_archive_gb"], 2),
        "est_month_mb": round(fp["est_month_mb"], 2),
        "est_month_preview_mb": round(fp["est_month_preview_mb"], 2),
        "enc_s": round(enc_s, 2),
        "enc_hours_per_s": round(arr.shape[0] / max(enc_s, 1e-6), 2),
        "prev_dec_ms": round(prev_ms, 1),
        "full_dec_ms": round(full_ms, 1),
        "max_err": round(max_err, 7),
        "mean_bias": float(f"{mean_bias:.3e}"),
        "mass_err_pct": None,
        "false_wet_pct": None,
        "freeze_max_err": None,
    }

    if spec.get("exact_zero") and not freeze_rules:
        dry_thr = float(spec.get("dry_below", 0.0))
        dry = valid & (arr.astype(np.float64) <= dry_thr)
        if dry.any():
            row["false_wet_pct"] = round(100.0 * float((dec[dry] > 0.0).mean()), 6)
        tot_src = float(arr[valid].astype(np.float64).sum())
        tot_dec = float(dec[valid].astype(np.float64).sum())
        if tot_src > 0:
            row["mass_err_pct"] = round(100.0 * (tot_dec - tot_src) / tot_src, 5)

    if freeze_rules:
        in_f = valid & (arr >= 271.15) & (arr <= 275.15)
        if in_f.any():
            row["freeze_max_err"] = round(
                float(np.max(np.abs(dec[in_f].astype(np.float64) - arr[in_f].astype(np.float64)))), 6
            )

    # Remove pack file immediately to keep scratch disk small
    out_path.unlink(missing_ok=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=("eodc", "edh"), default="eodc")
    p.add_argument("--vars", nargs="+", default=["t2m", "tp", "swvl1", "stl1", "sde"])
    p.add_argument("--profiles", nargs="+", default=["compact", "standard", "fine"])
    p.add_argument("--windows", type=int, default=4, help="Number of 7-day seasonal windows (1..4)")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    p.add_argument("--dl-threads", type=int, default=16)
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("pilot_out"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    windows = DEFAULT_WINDOWS[: args.windows]
    rows: list[dict] = []
    dl_stats: list[dict] = []

    print(f"Pilot source={args.source} vars={args.vars} windows={windows} threads={args.threads}", flush=True)

    for var in args.vars:
        for w_idx, (s_date, e_date) in enumerate(windows):
            print(f"\n>>> Downloading {var} [{s_date}..{e_date}] ...", flush=True)
            if args.source == "eodc":
                arr, dl_s = load_eodc_window(var, s_date, e_date, dl_threads=args.dl_threads)
            else:
                arr, dl_s = load_edh_window(var, s_date, e_date)
            raw_mb = arr.nbytes / 1e6
            dl_mbps = raw_mb / max(dl_s, 1e-6)
            print(
                f"    Loaded {var} {arr.shape} ({raw_mb:.0f} MB raw) in {dl_s:.1f}s ({dl_mbps:.1f} MB/s raw equiv)",
                flush=True,
            )
            dl_stats.append({"var": var, "window": f"{s_date}..{e_date}", "raw_mb": round(raw_mb, 1), "dl_s": round(dl_s, 2), "raw_mbps": round(dl_mbps, 1)})

            for prof in args.profiles:
                out_p = args.out_dir / f"{var}_{s_date}_{prof}.nvpk"
                r = eval_pack(arr, var, prof, out_p, freeze_rules=False, threads=args.threads)
                r["window"] = f"{s_date}..{e_date}"
                rows.append(r)
                print(
                    f"    [{var:5s} {r['profile']:15s}] ratio={r['global_ratio']:6.1f}x "
                    f"bpv={r['bpv_land']:.3f} 48y={r['est_48y_gb']:6.1f} GB "
                    f"enc={r['enc_s']:5.1f}s ({r['enc_hours_per_s']:5.1f} h/s) "
                    f"prev={r['prev_dec_ms']:5.1f}ms mass_err={r['mass_err_pct']} false_wet={r['false_wet_pct']}",
                    flush=True,
                )

            # Also test standard+freeze on t2m & stl1 on first two windows (48h slice; varbound is Numba-encoded)
            if var in ("t2m", "stl1") and w_idx < 2 and "standard" in args.profiles:
                out_p = args.out_dir / f"{var}_{s_date}_standard_freeze.nvpk"
                r = eval_pack(arr[:48], var, "standard", out_p, freeze_rules=True, threads=args.threads)
                r["window"] = f"{s_date}..{e_date}"
                rows.append(r)
                print(
                    f"    [{var:5s} {r['profile']:15s}] ratio={r['global_ratio']:6.1f}x "
                    f"bpv={r['bpv_land']:.3f} 48y={r['est_48y_gb']:6.1f} GB "
                    f"enc={r['enc_s']:5.1f}s freeze_max_err={r['freeze_max_err']}",
                    flush=True,
                )

            del arr

    csv_path = args.out_dir / f"era5land_pilot_{args.source}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate seasonal averages per (var, profile)
    summary: dict[str, dict] = {}
    for r in rows:
        k = f"{r['var']}:{r['profile']}"
        summary.setdefault(k, []).append(r)
    agg = []
    for k, items in summary.items():
        var, prof = k.split(":", 1)
        agg.append({
            "var": var,
            "profile": prof,
            "windows": len(items),
            "avg_bpv_land": round(float(np.mean([i["bpv_land"] for i in items])), 4),
            "avg_48y_gb": round(float(np.mean([i["est_48y_gb"] for i in items])), 1),
            "min_48y_gb": round(float(np.min([i["est_48y_gb"] for i in items])), 1),
            "max_48y_gb": round(float(np.max([i["est_48y_gb"] for i in items])), 1),
            "avg_month_mb": round(float(np.mean([i["est_month_mb"] for i in items])), 1),
            "avg_month_preview_mb": round(float(np.mean([i["est_month_preview_mb"] for i in items])), 2),
            "avg_enc_h_per_s": round(float(np.mean([i["enc_hours_per_s"] for i in items])), 2),
            "avg_prev_dec_ms": round(float(np.mean([i["prev_dec_ms"] for i in items])), 1),
            "max_abs_mass_err_pct": (
                round(max(abs(i["mass_err_pct"]) for i in items if i["mass_err_pct"] is not None), 5)
                if any(i["mass_err_pct"] is not None for i in items) else None
            ),
            "max_false_wet_pct": (
                round(max(i["false_wet_pct"] for i in items if i["false_wet_pct"] is not None), 6)
                if any(i["false_wet_pct"] is not None for i in items) else None
            ),
        })

    json_path = args.out_dir / f"era5land_pilot_{args.source}_summary.json"
    json_path.write_text(json.dumps({"dl_stats": dl_stats, "summary": agg}, indent=2) + "\n")
    print(f"\nWrote {csv_path} and {json_path}", flush=True)
    print(json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
