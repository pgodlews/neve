"""Benchmark NVPK (sparse ocean + progressive stride=4 + Rust parallel encode)
on REAL global 0.1° (1801 × 3600) ERA5-Land hourly data!

Reads a local Open-Meteo Copernicus ERA5-Land `.om` chunk (504 hours × 1801 × 3600),
extracts `hours` global 0.1° frames, and measures:
  * Empty all-ocean chunks skipped (0 payload bytes, 0 encode work)
  * Compression ratio (global & land-only) across compact / standard / fine profiles
  * Progressive stride=4 (0.4° global overview) 1-GET base-band size
  * Encode throughput (Rust parallel) and Rust decode time (full & 1-GET preview)
  * Extrapolated 77-year (1950–2026) global archive footprint vs raw float32 & Open-Meteo `.om`

Usage:
    uv run --with omfiles python exp/era5land_bench.py \
        /path/to/era5-land/t2m_chunk_905.om \
        --var t2m --hours 48 --threads 8
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import omfiles

import neve
from neve import era5land


def main():
    parser = argparse.ArgumentParser(description="Benchmark NVPK on real global 0.1° ERA5-Land hourly data.")
    parser.add_argument("om_file", type=Path, help="Local Open-Meteo ERA5-Land .om file (1801x3600x504)")
    parser.add_argument("--var", default="t2m", help="ERA5-Land variable short name (default: t2m)")
    parser.add_argument("--hours", type=int, default=48, help="Hours to extract globally (default: 48)")
    parser.add_argument("--chunks", default="24,96,96", help="Chunk shape ct,cy,cx (default: 24,96,96)")
    parser.add_argument("--threads", type=int, default=8, help="Parallel Rust threads (default: 8)")
    args = parser.parse_args()

    chunks = tuple(int(c) for c in args.chunks.split(","))
    om_size = args.om_file.stat().st_size

    t0 = time.perf_counter()
    with omfiles.OmFileReader(str(args.om_file)) as r:
        total_hours_in_om = r.shape[2]
        # Read (1801, 3600, hours) -> transpose to (hours, 1801, 3600)
        raw = np.asarray(r[:, :, :args.hours], dtype=np.float32)
    arr = np.ascontiguousarray(np.transpose(raw, (2, 0, 1)))
    dt_load = time.perf_counter() - t0

    # Open-Meteo stores temperature_2m in Celsius; convert to Kelvin if var is temperature and max < 100
    short, spec = era5land.resolve_var(args.var)
    if spec["units"] == "K" and np.nanmax(arr) < 100.0:
        arr = (arr + np.float32(273.15)).astype(np.float32)

    nan_frac = float(np.isnan(arr).mean())
    land_frac = 1.0 - nan_frac
    om_per_hour = om_size / total_hours_in_om
    om_77y_gb = (om_per_hour * 77 * 8765.8125) / 1e9

    print(f"# Real Global 0.1° ERA5-Land Benchmark (`{short}` — {spec['long_name']})\n")
    print(f"- **Loaded slice:** `{arr.shape}` ({arr.nbytes / 1e6:.1f} MB raw float32) in {dt_load:.2f}s")
    print(f"- **Ocean/NaN fraction:** `{nan_frac * 100:.2f}%` | **Land fraction:** `{land_frac * 100:.2f}%`")
    print(f"- **Value range:** `[{np.nanmin(arr):.2f}, {np.nanmax(arr):.2f}] {spec['units']}`")
    print(f"- **Open-Meteo `.om` reference:** `{om_size / 1e6:.1f} MB` for `{total_hours_in_om}h` "
          f"-> **~{om_77y_gb:.0f} GB** for 77 years (1950–2026), `{chunks}` NVPK chunks\n")

    print("| Profile | Mode | Bound | Empty chunks | Slice size | Global ratio | Land bpv | 1-GET 0.4° preview | Encode s | Preview ms | Est. 77y archive | Est. 1-month pack |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        for prof in ("compact", "standard", "fine"):
            for prog in (None, 4):
                p = td / f"{short}_{prof}_p{prog}.nvpk"
                t0 = time.perf_counter()
                meta = era5land.pack_era5land(
                    p, arr, short, profile=prof, chunks=chunks,
                    order="spatial-major", progressive=prog, threads=args.threads,
                )
                dt_enc = time.perf_counter() - t0

                prev_ms_str = "—"
                prev_mb_str = "—"
                with neve.open_pack(p, backend="rust") as pk:
                    if prog is not None:
                        tp0 = time.perf_counter()
                        prev = pk.read_preview()
                        dt_prev = (time.perf_counter() - tp0) * 1000.0
                        prev_ms_str = f"{dt_prev:.0f} ms"
                        # Spot-check preview bound
                        truth_c = arr[::prog, ::prog, ::prog]
                        ok = np.isfinite(truth_c)
                        assert np.max(np.abs(prev[ok].astype(float) - truth_c[ok].astype(float))) <= spec["eb"][prof]

                fp = era5land.estimate_archive_footprint(
                    meta, sample_land_fraction=land_frac, global_land_fraction=land_frac, years=77,
                )
                if prog is not None:
                    prev_mb_str = f"{meta['base_bytes'] / 1e6:.2f} MB ({meta['preview_fraction'] * 100:.1f}%)"
                mode_lbl = f"prog(s={prog})" if prog else "standard"
                print(
                    f"| `{prof}` | `{mode_lbl}` | `{spec['eb'][prof]}` | "
                    f"{meta['empty_chunks']}/{meta['n_chunks']} ({meta['empty_chunks']/meta['n_chunks']*100:.0f}%) | "
                    f"{meta['total_bytes'] / 1e6:.2f} MB | {meta['ratio']:.1f}× | {fp['bpv_land']:.2f} | "
                    f"{prev_mb_str} | {dt_enc:.2f}s | {prev_ms_str} | "
                    f"**{fp['est_archive_gb']:.0f} GB** | {fp['est_month_mb']:.1f} MB |"
                )


if __name__ == "__main__":
    main()
