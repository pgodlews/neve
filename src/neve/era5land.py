"""ERA5-Land hourly (0.1° global, 1950–present) presets, NVPK packer, and physics helpers.

ERA5-Land covers ~675,000 hourly frames (1950–present) or ~420,768 hourly frames
(1979–2026) on a 0.1° regular lat-lon grid (1801 × 3600 = 6.48M cells/hour), of
which 65.87% is ocean/missing (NaN) and 34.13% is valid land.

Combining:
  * zero-byte sparse all-NaN chunks (`sparse_nan=True`),
  * NaN-aware exact-zero / wet-dry masking (`EWD2`, `exact_zero=True`) on sparse
    non-negative fluxes and states (eliminating false drizzle / nighttime leakage
    while preserving coastal ocean NaNs),
  * spatial-major chunk layout + progressive stride=4 (1-GET 0.4° preview -> 0.1° zoom),
  * source-precision de-accumulation respecting CDS 00 UTC = step-24 and signed
    fluxes (never zero-clamping `e`, `slhf`, `sshf`, `str`),
  * adaptive 0 °C freeze-band tightening (`freeze_rules`) on temperatures, and
  * 366-day static climatology deduplication for `lai_hv` / `lai_lv`,
brings all 29–30 Tier 1+2 ERA5-Land variables (1979–2026) into ~2.0 TB (`standard`)
or ~3.8 TB across all three tiers (`standard` + `compact` + 5 selective `fine` vars).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import cloudpack

NY = 1801
NX = 3600
DEFAULT_CHUNKS = (24, 96, 96)
DEFAULT_PROGRESSIVE = 4
PROFILES = ("compact", "standard", "fine")

# Standard ERA5/ERA5-Land GRIB packing dry threshold in meters (covers ±1.86e-9 m dry offsets).
DRY_BELOW_M = 1e-8

_TEMP_FREEZE_RULES = {
    "compact": [(271.15, 275.15, 0.1)],
    "standard": [(271.15, 275.15, 0.02)],
    "fine": [],
}

# 30 hourly Tier 1 + Tier 2 variables + 2 static 366-day LAI climatology variables.
# Synthesized from cross-domain benchmark usage (Caravan, Google FloodHub, FAO-56,
# Canadian FWI, pvlib/atlite, LandBench, DeepExtremeCubes, ECMWF ARCO-ERA5-Land)
# and verified against ECMWF Confluence ERA5-Land documentation.
VARIABLES: dict[str, dict[str, Any]] = {
    # ------------------------------------------------------------------
    # Tier 1 — Essential core (16 variables)
    # ------------------------------------------------------------------
    "t2m": {
        "long_name": "2m temperature",
        "tier": 1,
        "units": "K",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.01},
        "recommended_fine": True,
        "freeze_rules": _TEMP_FREEZE_RULES,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "No dedicated ERA5-Land uncertainty ensemble (use 62 km ERA5 EDA as second-order proxy). "
            "Compact (±0.5 K) degrades derived RH/VPD beyond station RMSE; use standard or fine for humidity/freeze."
        ),
    },
    "tp": {
        "long_name": "Total precipitation (hourly increment)",
        "tier": 1,
        "units": "m",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.0005, "standard": 0.0001, "fine": 0.00001},
        "recommended_fine": True,
        "accumulated": True,
        "signed": False,
        "exact_zero": True,
        "mass_correct": True,
        "dry_below": DRY_BELOW_M,
        "cf_cell_methods": "time: sum (interval: 1 hour)",
        "quality_caveat": (
            "Not gauge-calibrated: exhibits excess light drizzle, underestimates convective/extreme "
            "return-period peaks (~30-35%) and inherits ERA5 multi-decadal wet/drying trend biases. "
            "De-accumulated from CDS 00 UTC forecast ramps with exact dry-zero mask."
        ),
    },
    "d2m": {
        "long_name": "2m dewpoint temperature",
        "tier": 1,
        "units": "K",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.01},
        "recommended_fine": True,
        "freeze_rules": _TEMP_FREEZE_RULES,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Compute RH/VPD hourly using ECMWF liquid-water Tetens parameters and clamp d2m <= t2m "
            "to prevent >100% RH under lossy compression."
        ),
    },
    "u10": {
        "long_name": "10m u-component of wind",
        "tier": 1,
        "units": "m s-1",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.02},
        "recommended_fine": False,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "ERA5-Land provides 10m wind only (no 100m hub-height wind) and under-represents "
            "wind speeds in complex/open terrain relative to masts; validate before wind-resource siting."
        ),
    },
    "v10": {
        "long_name": "10m v-component of wind",
        "tier": 1,
        "units": "m s-1",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.02},
        "recommended_fine": False,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Paired symmetrically with u10. Direction is undefined near calm (mask speed < 0.25 m/s). "
            "No 100m wind available in ERA5-Land."
        ),
    },
    "ssrd": {
        "long_name": "Surface solar radiation downwards (hourly mean)",
        "tier": 1,
        "units": "W m-2",
        "source_units": "J m-2",
        "energy_flux": True,
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 10.0, "standard": 2.0, "fine": 0.5},
        "recommended_fine": False,
        "accumulated": True,
        "signed": False,
        "exact_zero": True,
        "mass_correct": False,
        "dry_below": 0.0,
        "sign_convention": "positive_downward",
        "cf_cell_methods": "time: mean (interval: 1 hour)",
        "quality_caveat": (
            "De-accumulated from CDS J m-2 and divided by 3600 s to hourly mean W m-2 over [T-1h, T] "
            "(midpoint T-30 min for PV solar-geometry alignment). Direct beam (fdir) is absent; use DISC/DIRINT."
        ),
    },
    "sp": {
        "long_name": "Surface pressure",
        "tier": 1,
        "units": "Pa",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 200.0, "standard": 50.0, "fine": 10.0},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Reflects ERA5-Land 0.1° model orography; apply hypsometric altitude adjustment "
            "when comparing directly against point station barometers in steep terrain."
        ),
    },
    "strd": {
        "long_name": "Surface thermal radiation downwards (hourly mean)",
        "tier": 1,
        "units": "W m-2",
        "source_units": "J m-2",
        "energy_flux": True,
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 10.0, "standard": 2.0, "fine": 0.5},
        "recommended_fine": False,
        "accumulated": True,
        "signed": False,
        "exact_zero": False,
        "sign_convention": "positive_downward",
        "cf_cell_methods": "time: mean (interval: 1 hour)",
        "quality_caveat": (
            "De-accumulated hourly mean W m-2 over [T-1h, T]. Cannot be derived from t2m/d2m alone "
            "because cloud-base emissivity is absent; high-elevation plateaus show cold bias."
        ),
    },
    "swvl1": {
        "long_name": "Volumetric soil water layer 1 (0-7 cm)",
        "tier": 1,
        "units": "m3 m-3",
        "lo": 0.0,
        "hi": 1.0,
        "eb": {"compact": 0.01, "standard": 0.002, "fine": 0.0005},
        "recommended_fine": True,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "H-TESSEL omits agricultural irrigation and keeps land cover fixed (no urbanization). "
            "Bounded to [0, 1]; fine tier preserves subtle hourly dry-down gradients for ML emulators."
        ),
    },
    "ssr": {
        "long_name": "Surface net solar radiation (hourly mean)",
        "tier": 1,
        "units": "W m-2",
        "source_units": "J m-2",
        "energy_flux": True,
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 10.0, "standard": 2.0, "fine": 0.5},
        "recommended_fine": False,
        "accumulated": True,
        "signed": False,
        "exact_zero": True,
        "mass_correct": False,
        "dry_below": 0.0,
        "sign_convention": "positive_downward",
        "cf_cell_methods": "time: mean (interval: 1 hour)",
        "quality_caveat": (
            "De-accumulated hourly mean W m-2. Cannot be derived accurately as ssrd*(1-fal) "
            "because fal is diffuse-only and instantaneous."
        ),
    },
    "str": {
        "long_name": "Surface net thermal radiation (hourly mean)",
        "tier": 1,
        "units": "W m-2",
        "source_units": "J m-2",
        "energy_flux": True,
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 10.0, "standard": 2.0, "fine": 0.5},
        "recommended_fine": False,
        "accumulated": True,
        "signed": True,
        "exact_zero": False,
        "sign_convention": "positive_downward",
        "cf_cell_methods": "time: mean (interval: 1 hour)",
        "quality_caveat": (
            "Signed flux (ECMWF positive-downward convention; typically negative upward). "
            "Cannot be derived from strd and grid-mean skt due to sub-grid tile emissivities."
        ),
    },
    "skt": {
        "long_name": "Skin temperature",
        "tier": 1,
        "units": "K",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.02},
        "recommended_fine": False,
        "freeze_rules": _TEMP_FREEZE_RULES,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Grid-box effective radiative skin temperature across H-TESSEL tiles; "
            "shows ~3.8 K global RMSE against MODIS LST due to sub-grid heterogeneity."
        ),
    },
    "stl1": {
        "long_name": "Soil temperature level 1 (0-7 cm)",
        "tier": 1,
        "units": "K",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.01},
        "recommended_fine": True,
        "freeze_rules": _TEMP_FREEZE_RULES,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Single-layer snow scheme produces warm winter soil biases in permafrost regions "
            "(overestimating active-layer thickness); compression accuracy does not fix structural bias."
        ),
    },
    "e": {
        "long_name": "Total evaporation (hourly increment)",
        "tier": 1,
        "units": "m",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.0001, "standard": 0.00001, "fine": 0.000002},
        "recommended_fine": False,
        "accumulated": True,
        "signed": True,
        "exact_zero": False,
        "sign_convention": "positive_downward",
        "cf_cell_methods": "time: sum (interval: 1 hour)",
        "quality_caveat": (
            "Signed ECMWF positive-downward convention: evaporation is negative, condensation/dew is positive. "
            "Equals evatc + evabs + evaow + evavt (es is separate); avoids upstream 3-way ET-component label swap."
        ),
    },
    "sd": {
        "long_name": "Snow depth water equivalent (SWE)",
        "tier": 1,
        "units": "m",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.002, "standard": 0.001, "fine": 0.0001},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": True,
        "mass_correct": False,
        "dry_below": 0.0,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "CDS short name 'sd' (paramId 141) is Snow Water Equivalent in m w.e., NOT physical depth ('sde'). "
            "Values >=10 m w.e. are glacier/ice-sheet sentinels; spring mountain SWE is strongly overestimated."
        ),
    },
    "swvl2": {
        "long_name": "Volumetric soil water layer 2 (7-28 cm)",
        "tier": 1,
        "units": "m3 m-3",
        "lo": 0.0,
        "hi": 1.0,
        "eb": {"compact": 0.01, "standard": 0.002, "fine": 0.0005},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": "H-TESSEL omits irrigation and uses fixed land cover; bounded to [0, 1].",
    },
    # ------------------------------------------------------------------
    # Tier 2 — High-value domain packs (14 variables: 13 core + sro)
    # ------------------------------------------------------------------
    "ro": {
        "long_name": "Runoff (hourly increment)",
        "tier": 2,
        "units": "m",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.0001, "standard": 0.00001, "fine": 0.000002},
        "recommended_fine": False,
        "accumulated": True,
        "signed": False,
        "exact_zero": True,
        "mass_correct": True,
        "dry_below": DRY_BELOW_M,
        "cf_cell_methods": "time: sum (interval: 1 hour)",
        "quality_caveat": (
            "Official identity ro = sro + ssro. Derive sub-surface runoff as ssro = ro - sro "
            "when exact closure is required (worst-case diff bound eb_ro + eb_sro)."
        ),
    },
    "sro": {
        "long_name": "Surface runoff (hourly increment)",
        "tier": 2,
        "units": "m",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.0001, "standard": 0.00001, "fine": 0.000002},
        "recommended_fine": False,
        "accumulated": True,
        "signed": False,
        "exact_zero": True,
        "mass_correct": True,
        "dry_below": DRY_BELOW_M,
        "cf_cell_methods": "time: sum (interval: 1 hour)",
        "quality_caveat": "Quick overland runoff component; pair with ro to derive ssro = ro - sro.",
    },
    "slhf": {
        "long_name": "Surface latent heat flux (hourly mean)",
        "tier": 2,
        "units": "W m-2",
        "source_units": "J m-2",
        "energy_flux": True,
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 10.0, "standard": 2.0, "fine": 0.5},
        "recommended_fine": False,
        "accumulated": True,
        "signed": True,
        "exact_zero": False,
        "sign_convention": "positive_downward",
        "cf_cell_methods": "time: mean (interval: 1 hour)",
        "quality_caveat": (
            "Signed ECMWF positive-downward convention (upward latent heat is negative). "
            "Diverges ~13% from rho_w*L_v*e over snow due to latent heat of fusion/sublimation."
        ),
    },
    "sshf": {
        "long_name": "Surface sensible heat flux (hourly mean)",
        "tier": 2,
        "units": "W m-2",
        "source_units": "J m-2",
        "energy_flux": True,
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 10.0, "standard": 2.0, "fine": 0.5},
        "recommended_fine": False,
        "accumulated": True,
        "signed": True,
        "exact_zero": False,
        "sign_convention": "positive_downward",
        "cf_cell_methods": "time: mean (interval: 1 hour)",
        "quality_caveat": (
            "Signed ECMWF positive-downward convention (upward sensible heat is negative). "
            "Ground heat flux G is not output separately."
        ),
    },
    "swvl3": {
        "long_name": "Volumetric soil water layer 3 (28-100 cm)",
        "tier": 2,
        "units": "m3 m-3",
        "lo": 0.0,
        "hi": 1.0,
        "eb": {"compact": 0.01, "standard": 0.002, "fine": 0.0005},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": "Deep root-zone layer (28-100 cm); non-irrigated H-TESSEL, bounded [0, 1].",
    },
    "swvl4": {
        "long_name": "Volumetric soil water layer 4 (100-289 cm)",
        "tier": 2,
        "units": "m3 m-3",
        "lo": 0.0,
        "hi": 1.0,
        "eb": {"compact": 0.01, "standard": 0.002, "fine": 0.0005},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": "Deep long-memory layer (100-289 cm); slow hourly dynamics, bounded [0, 1].",
    },
    "stl2": {
        "long_name": "Soil temperature level 2 (7-28 cm)",
        "tier": 2,
        "units": "K",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.02},
        "recommended_fine": False,
        "freeze_rules": _TEMP_FREEZE_RULES,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": "Subject to permafrost warm winter bias from single-layer snow scheme.",
    },
    "stl3": {
        "long_name": "Soil temperature level 3 (28-100 cm)",
        "tier": 2,
        "units": "K",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.02},
        "recommended_fine": False,
        "freeze_rules": _TEMP_FREEZE_RULES,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": "Subject to permafrost warm winter bias and overestimated active-layer thickness.",
    },
    "stl4": {
        "long_name": "Soil temperature level 4 (100-289 cm)",
        "tier": 2,
        "units": "K",
        "lo": -np.inf,
        "hi": np.inf,
        "eb": {"compact": 0.5, "standard": 0.1, "fine": 0.02},
        "recommended_fine": False,
        "freeze_rules": _TEMP_FREEZE_RULES,
        "accumulated": False,
        "signed": True,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": "Seasonal-scale deep soil temperature; permafrost warm winter bias applies.",
    },
    "snowc": {
        "long_name": "Snow cover",
        "tier": 2,
        "units": "%",
        "lo": 0.0,
        "hi": 100.0,
        "eb": {"compact": 2.0, "standard": 0.5, "fine": 0.1},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Stored in CDS native percent [0, 100]% (Google Earth Engine rescales to [0, 1]). "
            "Outdated eastern Antarctic glacier mask causes unrealistically low values there."
        ),
    },
    "sde": {
        "long_name": "Snow depth (physical depth)",
        "tier": 2,
        "units": "m",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.02, "standard": 0.005, "fine": 0.001},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": True,
        "mass_correct": False,
        "dry_below": 0.0,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Physical snow depth in m (paramId 3066), distinct from SWE 'sd' (paramId 141). "
            "Lacks in-situ SYNOP snow assimilation; mountain snow depth is strongly overestimated."
        ),
    },
    "sf": {
        "long_name": "Snowfall (hourly increment, water equivalent)",
        "tier": 2,
        "units": "m",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.0005, "standard": 0.0001, "fine": 0.00001},
        "recommended_fine": False,
        "accumulated": True,
        "signed": False,
        "exact_zero": True,
        "mass_correct": True,
        "dry_below": DRY_BELOW_M,
        "cf_cell_methods": "time: sum (interval: 1 hour)",
        "quality_caveat": "Frozen component of tp (liquid rain approx tp - sf); high-altitude biases apply.",
    },
    "smlt": {
        "long_name": "Snowmelt (hourly increment, water equivalent)",
        "tier": 2,
        "units": "m",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.0001, "standard": 0.00002, "fine": 0.000005},
        "recommended_fine": False,
        "accumulated": True,
        "signed": False,
        "exact_zero": True,
        "mass_correct": True,
        "dry_below": DRY_BELOW_M,
        "cf_cell_methods": "time: sum (interval: 1 hour)",
        "quality_caveat": "Single-layer snow scheme delays spring melt onset by ~2-3 weeks in mountains.",
    },
    "fal": {
        "long_name": "Forecast albedo",
        "tier": 2,
        "units": "1",
        "lo": 0.0,
        "hi": 1.0,
        "eb": {"compact": 0.02, "standard": 0.005, "fine": 0.001},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "cf_cell_methods": "time: point",
        "quality_caveat": (
            "Valid for diffuse radiation only (not all-sky broadband albedo = (ssrd-ssr)/ssrd); "
            "snow-free baseline is a static monthly climatology."
        ),
    },
    # ------------------------------------------------------------------
    # Static 366-day climatology (2 variables — zero interannual variability)
    # ------------------------------------------------------------------
    "lai_hv": {
        "long_name": "Leaf area index, high vegetation (static 366-day climatology)",
        "tier": "static",
        "units": "m2 m-2",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.05, "standard": 0.01, "fine": 0.002},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "static_climatology": True,
        "cf_cell_methods": "time: mean within years",
        "quality_caveat": (
            "Prescribed IFS CY45R1 monthly climatology interpolated across the calendar year with ZERO "
            "interannual variability. Store once as a 366-day table; do not use for crop/drought anomalies."
        ),
    },
    "lai_lv": {
        "long_name": "Leaf area index, low vegetation (static 366-day climatology)",
        "tier": "static",
        "units": "m2 m-2",
        "lo": 0.0,
        "hi": np.inf,
        "eb": {"compact": 0.05, "standard": 0.01, "fine": 0.002},
        "recommended_fine": False,
        "accumulated": False,
        "signed": False,
        "exact_zero": False,
        "static_climatology": True,
        "cf_cell_methods": "time: mean within years",
        "quality_caveat": (
            "Prescribed IFS CY45R1 monthly climatology interpolated across the calendar year with ZERO "
            "interannual variability. Store once as a 366-day table; do not use for crop/drought anomalies."
        ),
    },
}

TIER1_VARS: tuple[str, ...] = tuple(k for k, v in VARIABLES.items() if v["tier"] == 1)
TIER2_VARS: tuple[str, ...] = tuple(k for k, v in VARIABLES.items() if v["tier"] == 2)
STATIC_VARS: tuple[str, ...] = tuple(k for k, v in VARIABLES.items() if v["tier"] == "static")
RECOMMENDED_FINE_VARS: tuple[str, ...] = tuple(k for k, v in VARIABLES.items() if v.get("recommended_fine"))

# Friendly aliases (Open-Meteo / CDS long names -> short names)
ALIASES = {
    "temperature_2m": "t2m",
    "2m_temperature": "t2m",
    "dew_point_2m": "d2m",
    "2m_dewpoint_temperature": "d2m",
    "skin_temperature": "skt",
    "soil_temperature_0_to_7cm": "stl1",
    "soil_temperature_level_1": "stl1",
    "soil_temperature_7_to_28cm": "stl2",
    "soil_temperature_level_2": "stl2",
    "soil_temperature_28_to_100cm": "stl3",
    "soil_temperature_level_3": "stl3",
    "soil_temperature_100_to_255cm": "stl4",
    "soil_temperature_level_4": "stl4",
    "soil_moisture_0_to_7cm": "swvl1",
    "volumetric_soil_water_layer_1": "swvl1",
    "soil_moisture_7_to_28cm": "swvl2",
    "volumetric_soil_water_layer_2": "swvl2",
    "soil_moisture_28_to_100cm": "swvl3",
    "volumetric_soil_water_layer_3": "swvl3",
    "soil_moisture_100_to_255cm": "swvl4",
    "volumetric_soil_water_layer_4": "swvl4",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "surface_pressure": "sp",
    "total_precipitation": "tp",
    "surface_solar_radiation_downwards": "ssrd",
    "surface_thermal_radiation_downwards": "strd",
    "surface_net_solar_radiation": "ssr",
    "surface_net_thermal_radiation": "str",
    "surface_latent_heat_flux": "slhf",
    "surface_sensible_heat_flux": "sshf",
    "forecast_albedo": "fal",
    "total_evaporation": "e",
    "runoff": "ro",
    "surface_runoff": "sro",
    "snow_depth_water_equivalent": "sd",
    "snow_depth": "sde",
    "snow_cover": "snowc",
    "snowfall": "sf",
    "snowmelt": "smlt",
    "leaf_area_index_high_vegetation": "lai_hv",
    "leaf_area_index_low_vegetation": "lai_lv",
}


def resolve_var(var: str) -> tuple[str, dict[str, Any]]:
    key = ALIASES.get(var, var)
    if key not in VARIABLES:
        raise ValueError(f"unknown ERA5-Land variable {var!r}; known: {sorted(VARIABLES)}")
    return key, VARIABLES[key]


def deaccumulate_hourly(
    x: np.ndarray,
    *,
    start_hour: int = 1,
    prev_23utc: np.ndarray | None = None,
    nonneg: bool = True,
    clip_threshold: float = 0.0,
    scale: float = 1.0,
    inplace: bool = False,
) -> np.ndarray:
    """Convert CDS ERA5-Land daily-accumulated series `(T, Y, X)` into true hourly increments.

    ECMWF ERA5-Land forecasts start daily at 00:00 UTC and accumulate through steps 01..24:
      * Valid time `01:00 UTC` (step 1) is the 1-hour increment `[00:00, 01:00]` — kept as-is.
      * Valid times `02:00..23:00 UTC` (steps 2..23) are differenced against the previous hour.
      * Valid time `00:00 UTC` on day D+1 (step 24) holds day D's full 24-hour total, so its
        1-hour increment `[23:00, 00:00]` is `x[D+1 00:00] - x[D 23:00]`.

    Computes every frame difference and scaling at `float64` precision one `(Y, X)` slice at a
    time so peak scratch memory is O(Y*X) (~52 MB for 0.1° global) instead of O(T*Y*X*8)
    (~112+ GB for a full month). Pass `inplace=True` on a writable `float32` array to reuse `x`
    with zero extra full-month allocation (~19 GB total peak RAM).
    """
    arr = np.asarray(x)
    if arr.ndim != 3:
        raise ValueError(f"expected (T, Y, X), got {arr.shape}")
    if not 0 <= int(start_hour) < 24:
        raise ValueError(f"start_hour must be in 0..23, got {start_hour}")
    t_len, ny, nx = arr.shape
    if prev_23utc is not None:
        seed = np.asarray(prev_23utc, dtype=np.float64)
        if seed.shape != (ny, nx):
            raise ValueError(f"prev_23utc shape {seed.shape} != {(ny, nx)}")
    else:
        seed = None

    if inplace and arr.dtype == np.float32 and arr.flags.writeable:
        out = arr
    else:
        out = np.empty((t_len, ny, nx), dtype=np.float32)

    hours = (np.arange(t_len) + int(start_hour)) % 24
    scale_f = float(scale)
    thr_f = float(clip_threshold)
    buf = np.empty((ny, nx), dtype=np.float64)
    prev_buf = np.empty((ny, nx), dtype=np.float64)

    # Iterate backwards so `inplace=True` safely reads `arr[t - 1]` before overwriting `out[t]`.
    for t in range(t_len - 1, -1, -1):
        h = int(hours[t])
        if h == 1:
            # Step 1 (00:00-01:00 UTC): already a 1-hour increment
            np.copyto(buf, arr[t], casting="unsafe")
        elif t > 0:
            # Steps 2..23 (h = 2..23) and Step 24 (h = 0, i.e., 23:00-00:00 UTC)
            np.copyto(buf, arr[t], casting="unsafe")
            np.copyto(prev_buf, arr[t - 1], casting="unsafe")
            buf -= prev_buf
        elif seed is not None:
            np.copyto(buf, arr[t], casting="unsafe")
            buf -= seed
        else:
            # Do not silently pass a 24h cumulative total as a 1h increment
            buf.fill(np.nan)

        if scale_f != 1.0:
            buf *= scale_f

        if nonneg:
            with np.errstate(invalid="ignore"):
                # IEEE 754: `NaN <= thr_f` is False, so NaNs are preserved untouched
                buf[buf <= thr_f] = 0.0

        out[t] = buf.astype(np.float32, copy=False)

    return out


def pack_era5land(
    path,
    x,
    var: str,
    *,
    profile: str = "standard",
    chunks=DEFAULT_CHUNKS,
    order: str = "spatial-major",
    base_order: str | None = "axis0-major",
    progressive: int | None = DEFAULT_PROGRESSIVE,
    freeze_rules: bool = False,
    exact_zero: bool | None = None,
    deaccumulate: bool = False,
    start_hour: int = 1,
    prev_23utc: np.ndarray | None = None,
    convert_energy_to_wm2: bool = True,
    threads: int = 4,
    attrs: dict[str, Any] | None = None,
    mass_retries: int | None = None,
) -> dict[str, Any]:
    """Pack an ERA5-Land `(T, Y, X)` array into a sparse, progressive `NVPK` pack.

    `mass_retries` is `write_pack`'s (its default when None): for the variables written
    with `mass_correct`, a chunk whose decoded total is off is encoded again with half
    the bound, at most that many times. `0` gives the bytes of files written before the
    check existed."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    short, spec = resolve_var(var)
    if spec.get("static_climatology"):
        raise ValueError(f"{short!r} is a static climatology; use pack_static_lai() instead")

    if deaccumulate and spec["accumulated"]:
        is_energy = bool(spec.get("energy_flux", False))
        scale = (1.0 / 3600.0) if (is_energy and convert_energy_to_wm2) else 1.0
        nonneg = not bool(spec["signed"])
        # Apply dry_below threshold in stored units (only for water fluxes in meters)
        clip_thr = float(spec.get("dry_below", 0.0)) if nonneg else 0.0
        arr = deaccumulate_hourly(
            x,
            start_hour=start_hour,
            prev_23utc=prev_23utc,
            nonneg=nonneg,
            clip_threshold=clip_thr,
            scale=scale,
        )
    else:
        arr = np.asarray(x)

    eb = float(spec["eb"][profile])
    rules = spec.get("freeze_rules", {}).get(profile, ()) if freeze_rules else ()
    use_exact_zero = bool(spec.get("exact_zero", False)) if exact_zero is None else bool(exact_zero)
    if rules:
        use_exact_zero = False
    dry_below = float(spec.get("dry_below", 0.0)) if use_exact_zero else 0.0
    mass_correct = bool(spec.get("mass_correct", False)) if use_exact_zero else False

    meta_attrs: dict[str, Any] = {
        "dataset": "era5-land",
        "var": short,
        "long_name": spec["long_name"],
        "tier": spec["tier"],
        "units": spec["units"],
        "profile": profile,
        "resolution_deg": 0.1,
        "cf_cell_methods": spec["cf_cell_methods"],
        "accumulated_in_cds": bool(spec["accumulated"]),
        "deaccumulated_hourly": bool(deaccumulate and spec["accumulated"]),
        "quality_caveat": spec["quality_caveat"],
    }
    if "sign_convention" in spec:
        meta_attrs["sign_convention"] = spec["sign_convention"]
    if attrs:
        meta_attrs.update(attrs)

    return cloudpack.write_pack(
        path,
        arr,
        eb=eb,
        chunks=chunks,
        order=order,
        base_order=base_order,
        progressive=progressive,
        sparse_nan=True,
        exact_zero=use_exact_zero,
        dry_below=dry_below,
        mass_correct=mass_correct,
        **({} if mass_retries is None else {"mass_retries": int(mass_retries)}),
        rules=rules,
        lo=float(spec["lo"]),
        hi=float(spec["hi"]),
        axes=("time", "lat", "lon"),
        attrs=meta_attrs,
        threads=threads,
    )


def pack_static_lai(
    path,
    x,
    var: str = "lai_hv",
    *,
    profile: str = "standard",
    chunks=(366, 96, 96),
    progressive: int | None = DEFAULT_PROGRESSIVE,
    threads: int = 4,
    attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack a deduplicated 366-day static climatology `(D, Y, X)` for `lai_hv` or `lai_lv`.

    ERA5-Land LAI fields have zero interannual variability (IFS CY45R1 monthly climatology),
    so storing one 366-day table (~0.15 GB per variable) replaces 48 years of duplicate hourly files.
    """
    short, spec = resolve_var(var)
    if not spec.get("static_climatology"):
        raise ValueError(f"pack_static_lai() is only for static climatology vars {STATIC_VARS}, got {short!r}")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3 or not (12 <= arr.shape[0] <= 366):
        raise ValueError(f"expected (D, Y, X) climatology with 12..366 steps, got {arr.shape}")
    meta_attrs: dict[str, Any] = {
        "dataset": "era5-land",
        "var": short,
        "long_name": spec["long_name"],
        "tier": "static",
        "static_climatology": True,
        "units": spec["units"],
        "profile": profile,
        "resolution_deg": 0.1,
        "cf_cell_methods": spec["cf_cell_methods"],
        "quality_caveat": spec["quality_caveat"],
    }
    if attrs:
        meta_attrs.update(attrs)
    c_t = min(arr.shape[0], chunks[0])
    if progressive is not None and c_t < arr.shape[0]:
        c_t = max(progressive, (c_t // progressive) * progressive)
    return cloudpack.write_pack(
        path,
        arr,
        eb=float(spec["eb"][profile]),
        chunks=(c_t, chunks[1], chunks[2]),
        order="spatial-major",
        progressive=progressive,
        sparse_nan=True,
        lo=0.0,
        hi=np.inf,
        axes=("dayofyear", "lat", "lon"),
        attrs=meta_attrs,
        threads=threads,
    )


# ----------------------------------------------------------------------
# Reference client physics helpers (ECMWF IFS & FAO-56 conventions)
# ----------------------------------------------------------------------

def saturation_vapor_pressure_water(temp_k: np.ndarray) -> np.ndarray:
    """ECMWF IFS Tetens saturation vapor pressure over liquid water (Pa).

    Matches ECMWF's official RH convention (`a1=611.21 Pa`, `a3=17.502`, `a4=32.19 K`).
    """
    t = np.asarray(temp_k, dtype=np.float64)
    return 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))


def relative_humidity(t2m: np.ndarray, d2m: np.ndarray, *, clamp: bool = True) -> np.ndarray:
    """Relative humidity (%) from hourly `t2m` and `d2m` (K) using ECMWF liquid-water Tetens.

    When `clamp=True` (default), enforces `d2m <= t2m` so lossy compression noise cannot
    produce supersaturated RH > 100%.
    """
    t = np.asarray(t2m, dtype=np.float64)
    td = np.asarray(d2m, dtype=np.float64)
    if clamp:
        with np.errstate(invalid="ignore"):
            td = np.minimum(td, t)
    rh = 100.0 * saturation_vapor_pressure_water(td) / saturation_vapor_pressure_water(t)
    if clamp:
        with np.errstate(invalid="ignore"):
            rh = np.clip(rh, 0.0, 100.0)
    return rh.astype(np.float32)


def vapor_pressure_deficit(t2m: np.ndarray, d2m: np.ndarray, *, clamp: bool = True) -> np.ndarray:
    """Vapor pressure deficit VPD (Pa) from hourly `t2m` and `d2m` (K)."""
    t = np.asarray(t2m, dtype=np.float64)
    td = np.asarray(d2m, dtype=np.float64)
    if clamp:
        with np.errstate(invalid="ignore"):
            td = np.minimum(td, t)
    vpd = saturation_vapor_pressure_water(t) - saturation_vapor_pressure_water(td)
    if clamp:
        with np.errstate(invalid="ignore"):
            vpd = np.maximum(vpd, 0.0)
    return vpd.astype(np.float32)


def specific_humidity(d2m: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """Specific humidity (kg kg-1) from `d2m` (K) and surface pressure `sp` (Pa)."""
    e = saturation_vapor_pressure_water(d2m)
    p = np.asarray(sp, dtype=np.float64)
    eps = 0.621981
    q = (eps * e) / (p - (1.0 - eps) * e)
    return q.astype(np.float32)


def wind_speed_dir(
    u10: np.ndarray,
    v10: np.ndarray,
    *,
    calm_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(speed_m_s, met_direction_deg)` from `(u10, v10)`.

    Meteorological direction is degrees clockwise from North from which the wind blows
    (`[0, 360)`). Cells with `speed < calm_threshold` have direction masked to `NaN`
    because vector-component compression error makes calm angles unstable.
    """
    u = np.asarray(u10, dtype=np.float64)
    v = np.asarray(v10, dtype=np.float64)
    speed = np.hypot(u, v)
    direction = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    with np.errstate(invalid="ignore"):
        direction = np.where(speed < float(calm_threshold), np.nan, direction)
    return speed.astype(np.float32), direction.astype(np.float32)


def fao56_et0_hourly(
    t2m: np.ndarray,
    d2m: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    sp: np.ndarray,
    ssr: np.ndarray,
    str_net: np.ndarray,
    *,
    g_day_frac: float = 0.1,
    g_night_frac: float = 0.5,
    cd_day: float = 0.24,
    cd_night: float = 0.96,
) -> np.ndarray:
    """Hourly ASCE / FAO-56 Penman-Monteith reference evapotranspiration ET0 (mm h-1).

    Replaces ERA5-Land's deprecated open-water `pev`. Follows Allen et al. (1998, FAO-56),
    ASCE standardized hourly short-grass (`Cd=0.24` daytime, `0.96` nighttime), and
    Singer et al. (2021) hPET:
      * `t2m`, `d2m` in K; `u10`, `v10` in m s-1 (adjusted to 2m via `u2 = 0.748 * u10`);
      * `sp` in Pa; `ssr` and `str_net` in hourly mean W m-2 (ECMWF positive-downward, so
        net radiation `Rn = ssr + str_net` in W m-2 -> `0.0036 * Rn` MJ m-2 h-1);
      * soil heat flux `G = g_day_frac * Rn` when `Rn > 0`, `g_night_frac * Rn` otherwise.
    """
    tc = np.asarray(t2m, dtype=np.float64) - 273.15
    td = np.minimum(np.asarray(d2m, dtype=np.float64), np.asarray(t2m, dtype=np.float64)) - 273.15
    u2 = 0.748 * np.hypot(np.asarray(u10, dtype=np.float64), np.asarray(v10, dtype=np.float64))
    p_kpa = np.asarray(sp, dtype=np.float64) * 1e-3

    # FAO-56 saturation vapor pressure (kPa) & slope Delta (kPa C-1)
    es = 0.6108 * np.exp((17.27 * tc) / (tc + 237.3))
    ea = 0.6108 * np.exp((17.27 * td) / (td + 237.3))
    delta = (4098.0 * es) / ((tc + 237.3) ** 2)
    gamma = 0.000665 * p_kpa

    # Net radiation Rn in MJ m-2 h-1 (1 W m-2 * 3600 s / 1e6 = 0.0036 MJ m-2 h-1)
    rn_wm2 = np.asarray(ssr, dtype=np.float64) + np.asarray(str_net, dtype=np.float64)
    rn = rn_wm2 * 0.0036
    with np.errstate(invalid="ignore"):
        daytime = rn > 0.0
        g = np.where(daytime, g_day_frac * rn, g_night_frac * rn)
        cd = np.where(daytime, cd_day, cd_night)

    num = 0.408 * delta * (rn - g) + gamma * (37.0 / (tc + 273.0)) * u2 * np.maximum(es - ea, 0.0)
    den = delta + gamma * (1.0 + cd * u2)
    with np.errstate(invalid="ignore"):
        et0 = np.maximum(num / den, 0.0)
        et0 = np.where(np.isnan(num) | np.isnan(den), np.nan, et0)
    return et0.astype(np.float32)


def nearest_valid_land(
    valid_mask: np.ndarray,
    iy: int,
    ix: int,
    *,
    max_radius: int = 5,
) -> tuple[int, int] | None:
    """Return `(iy_land, ix_land)` of the nearest valid land cell within `max_radius` pixels.

    Useful for coastal stations and small islands that fall on ERA5-Land NaN ocean cells.
    Wraps longitude (`axis 1`) across the antimeridian and clamps latitude (`axis 0`).
    """
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"expected 2-D boolean valid_mask (Y, X), got {mask.shape}")
    ny, nx = mask.shape
    iy = int(np.clip(iy, 0, ny - 1))
    ix = int(ix) % nx
    if mask[iy, ix]:
        return (iy, ix)
    best: tuple[int, int] | None = None
    best_d2 = max_radius * max_radius + 1
    for dy in range(-max_radius, max_radius + 1):
        y = iy + dy
        if not 0 <= y < ny:
            continue
        for dx in range(-max_radius, max_radius + 1):
            d2 = dy * dy + dx * dx
            if d2 == 0 or d2 >= best_d2:
                continue
            x = (ix + dx) % nx
            if mask[y, x]:
                best_d2 = d2
                best = (y, x)
    return best


def estimate_archive_footprint(
    sample_summary: dict[str, Any],
    *,
    sample_land_fraction: float,
    global_land_fraction: float = 0.3413,
    years: int = 48,
    hours_per_year: float = 8766.0,
) -> dict[str, float]:
    """Extrapolate a regional/short-window ERA5-Land pack summary to a global 0.1° archive (1 variable).

    Scales payload bytes by land-cell count (since all-ocean chunks are 0 bytes
    in sparse NVPK) and adds exact monthly NVPK index overhead.
    """
    t_s, y_s, x_s = sample_summary["shape"]
    sample_land_vals = max(1.0, t_s * y_s * x_s * sample_land_fraction)
    bytes_per_land_val = sample_summary["payload_bytes"] / sample_land_vals

    total_hours = years * hours_per_year
    global_land_vals = total_hours * NY * NX * global_land_fraction
    est_payload_bytes = global_land_vals * bytes_per_land_val

    # Monthly index overhead: 12 * years months, ~722 spatial tiles * 31 days * (48B prog or 24B std)
    entry_b = 48 if "progressive_stride" in sample_summary else 24
    est_index_bytes = (years * 12) * (19 * 38 * 31 * entry_b)
    est_total_bytes = est_payload_bytes + est_index_bytes
    raw_global_bytes = total_hours * NY * NX * 4.0
    raw_land_bytes = global_land_vals * 4.0

    out = {
        "years": float(years),
        "raw_global_tb": raw_global_bytes / 1e12,
        "raw_land_tb": raw_land_bytes / 1e12,
        "est_archive_gb": est_total_bytes / 1e9,
        "est_month_mb": (est_total_bytes / (years * 12)) / 1e6,
        "global_ratio": raw_global_bytes / est_total_bytes,
        "land_ratio": raw_land_bytes / est_total_bytes,
        "bpv_land": bytes_per_land_val * 8.0,
    }
    if "preview_fraction" in sample_summary:
        out["est_month_preview_mb"] = out["est_month_mb"] * sample_summary["preview_fraction"]
    return out
