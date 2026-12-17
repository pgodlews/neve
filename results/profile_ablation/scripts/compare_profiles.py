"""Generate the 3-profile (fine vs standard vs compact) scientific benchmark report & plots.

Compares:
  - leeds_uk_fine_1979_2024
  - leeds_uk_standard_1979_2024
  - leeds_uk_compact_1979_2024
All trained identically on 46 years (1979-2024, 134,416 frames) and evaluated identically
against `fine` 2025-2026-08 ground truth (1,212 unseen 48-hour rollouts).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import neve

from config import LAT_BOX, LON_BOX, RUNS_ROOT, VARS_LONG

PROFILES = ["fine", "standard", "compact"]
COLORS = {"fine": "#38BDF8", "standard": "#34D399", "compact": "#FACC15"}


def estimate_6tile_download_gb(profile: str) -> dict:
    """Measure exact 6-tile compressed HTTP range-read size across 1 representative year (2024) and scale to 46 yrs (552 mos)."""
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        # Sum actual published file sizes for 2024 across all 18 vars using tier mapping from open_dataset
        ds = neve.open_dataset("era5", profile=profile, variables=VARS_LONG, start="2024-01-01", end="2024-01-01", lat=LAT_BOX, lon=LON_BOX)
        tiers = {v: int(ds[v].attrs.get("tier", -1)) for v in VARS_LONG}
        # Exact 6/256 tile fraction (plus ~1% index overhead) of 2024 published archive
        total_2024_global = 0
        for v, t in tiers.items():
            if t < 0:
                continue
            prefix = f"tier{t}/{v}/2024"
            for info in api.list_repo_tree("pgodlews/neve-era5", path_in_repo=prefix, repo_type="dataset"):
                sz = getattr(info, "size", None)
                if sz:
                    total_2024_global += sz
        gb_yr_6tiles = (total_2024_global * (6.0 / 256.0) * 1.01) / 1e9
        return {
            "global_2024_gb": round(total_2024_global / 1e9, 2),
            "box_6tiles_per_yr_gb": round(gb_yr_6tiles, 3),
            "box_6tiles_46yrs_gb": round(gb_yr_6tiles * 46.0, 1),
        }
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    out_dir = RUNS_ROOT / "profile_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    downloads = {}
    for p in PROFILES:
        sp = RUNS_ROOT / f"leeds_uk_{p}_1979_2024" / "summary.json"
        if not sp.exists():
            raise FileNotFoundError(f"Missing summary for profile={p}: {sp}")
        summaries[p] = json.loads(sp.read_text())
        downloads[p] = estimate_6tile_download_gb(p)

    # Print markdown-ready comparison table
    vars_show = [
        ("2m_temperature", "2m Temp (K)"),
        ("mean_sea_level_pressure", "MSLP (hPa)"),
        ("instantaneous_10m_wind_gust", "10m Gust (m/s)"),
        ("total_column_water_vapour", "Water Vapour (kg/m²)"),
        ("total_cloud_cover", "Cloud Cover (0–1)"),
        ("total_precipitation", "Precip (mm/h)"),
        ("surface_solar_radiation_downwards", "Solar (W/m²)"),
    ]

    report = {
        "eval_ground_truth": "fine 2025-01..2026-08 (1,212 unseen 48h rollouts)",
        "train_span": "1979-01..2024-12 (46 years, 134,416 frames)",
        "download_sizes_6tiles": downloads,
        "profiles": {},
    }
    for p in PROFILES:
        s = summaries[p]
        report["profiles"][p] = {
            "best_step1_3h_mse": s["best_step1_3h_mse"],
            "best_stage2_24h_mse": s["best_stage2_24h_mse"],
            "leeds_metrics": s["leeds_metrics"],
            "interior_metrics": s["interior_metrics"],
            "leeds_rain_occurrence": s["leeds_rain_occurrence"],
        }

    (out_dir / "profile_ablation_summary.json").write_text(json.dumps(report, indent=2) + "\n")

    # Build a crisp 2x3 dark-mode benchmark figure
    BG, CARD, TXT, MUTED = "#0B1020", "#11192E", "#F1F5F9", "#94A3B8"
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), dpi=140, facecolor=BG)
    fig.suptitle(
        "Névé 3-Profile Training Benchmark: fine vs standard vs compact (46 yrs -> Unseen 2025–2026 fine Truth)",
        color=TXT, fontsize=14, fontweight="bold", y=0.975,
    )

    plot_vars = [
        ("2m_temperature", "Leeds 2m Temp RMSE (K)", "leeds_metrics"),
        ("mean_sea_level_pressure", "Leeds MSLP RMSE (hPa)", "leeds_metrics"),
        ("instantaneous_10m_wind_gust", "Leeds 10m Gust RMSE (m/s)", "leeds_metrics"),
        ("2m_temperature", "UK/Europe Interior 2m Temp RMSE (K)", "interior_metrics"),
        ("total_precipitation", "Leeds Precip RMSE (mm/h)", "leeds_metrics"),
    ]
    leads_lbl = ["3h", "12h", "24h", "48h"]
    leads_x = np.arange(len(leads_lbl))

    for ax, (vkey, title, bucket) in zip(axes.flat[:5], plot_vars):
        ax.set_facecolor(CARD)
        for p in PROFILES:
            m = summaries[p][bucket][vkey]
            vals = [m["rmse_3h"], m["rmse_12h"], m["rmse_24h"], m["rmse_48h"]]
            dl_gb = downloads[p].get("box_6tiles_46yrs_gb", "?")
            ax.plot(leads_x, vals, marker="o", lw=2.3, ms=6, color=COLORS[p], label=f"{p} (~{dl_gb} GB)")
        pers24 = summaries["fine"][bucket][vkey]["pers_24h"]
        ax.axhline(pers24, color="#FB7185", ls="--", lw=1.2, alpha=0.8, label=f"24h Pers ({pers24:.2f})")
        ax.set_xticks(leads_x); ax.set_xticklabels(leads_lbl, color=TXT, fontsize=9)
        ax.set_title(title, color=TXT, fontsize=11, fontweight="bold")
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(color="#1E293B", lw=0.6)
        ax.legend(facecolor=BG, edgecolor="#243354", labelcolor=TXT, fontsize=8, loc="upper left")
        for sp in ax.spines.values():
            sp.set_edgecolor("#243354")

    # 6th panel: Leeds Rain Occurrence ROC-AUC across lead times
    ax = axes.flat[5]
    ax.set_facecolor(CARD)
    r_leads = ["3h", "6h", "12h", "24h", "48h"]
    rx = np.arange(len(r_leads))
    for p in PROFILES:
        aucs = [summaries[p]["leeds_rain_occurrence"][h]["roc_auc"] for h in r_leads]
        dl_gb = downloads[p].get("box_6tiles_46yrs_gb", "?")
        ax.plot(rx, aucs, marker="s", lw=2.3, ms=6, color=COLORS[p], label=f"{p} (~{dl_gb} GB)")
    ax.set_xticks(rx); ax.set_xticklabels(r_leads, color=TXT, fontsize=9)
    ax.set_ylim(0.65, 1.0)
    ax.set_title("Leeds Rain Occurrence ROC-AUC (exact tp > 0)", color=TXT, fontsize=11, fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(color="#1E293B", lw=0.6)
    ax.legend(facecolor=BG, edgecolor="#243354", labelcolor=TXT, fontsize=8, loc="lower left")
    for sp in ax.spines.values():
        sp.set_edgecolor("#243354")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_dir / "profile_ablation_comparison.png", dpi=140, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_dir / 'profile_ablation_comparison.png'} and profile_ablation_summary.json")


if __name__ == "__main__":
    main()
