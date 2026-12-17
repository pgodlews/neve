"""Shared configuration for the Leeds / UK 0.25-deg regional forecaster."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("LEEDS_WEATHER_ROOT", "leeds-weather"))   # working folder: data/ and runs/
DATA_ROOT = ROOT / "data"
RUNS_ROOT = ROOT / "runs"

# 3x2 Névé tile quad: tiles [32, 46, 47, 48, 62, 63] -> exact (90, 270) native 0.25 deg grid
LAT_BOX = (45.25, 67.50)
LON_BOX = (315.0, 22.25)
GRID_HW = (90, 270)
LEEDS_LAT, LEEDS_LON = 53.75, -1.50
LEEDS_ROW, LEEDS_COL = 55, 174

# All 18 Névé ERA5 surface variables in fixed channel order
VARS_LONG = [
    "2m_temperature",                                       # 0: K
    "2m_dewpoint_temperature",                              # 1: K
    "skin_temperature",                                     # 2: K
    "sea_surface_temperature",                              # 3: K (NaN over land)
    "10m_u_component_of_wind",                              # 4: m/s
    "10m_v_component_of_wind",                              # 5: m/s
    "100m_u_component_of_wind",                             # 6: m/s
    "100m_v_component_of_wind",                             # 7: m/s
    "instantaneous_10m_wind_gust",                          # 8: m/s (non-neg)
    "mean_sea_level_pressure",                              # 9: Pa
    "surface_pressure",                                     # 10: Pa
    "total_cloud_cover",                                    # 11: 0-1 (unit interval)
    "total_precipitation",                                  # 12: m/h -> log1p(mm/h) (non-neg)
    "snow_depth",                                           # 13: m w.e. (non-neg)
    "total_column_water_vapour",                            # 14: kg/m2 (non-neg)
    "surface_solar_radiation_downwards",                    # 15: J/m2/h (non-neg)
    "convective_available_potential_energy",                # 16: J/kg (non-neg)
    "significant_height_of_combined_wind_waves_and_swell",  # 17: m (NaN over land, non-neg)
]

SST_IDX = 3
MSL_IDX = 9
SP_IDX = 10
TCC_IDX = 11
TP_IDX = 12
SSRD_IDX = 15
SWH_IDX = 17
GUST_IDX = 8

NAN_IDXS = [SST_IDX, SWH_IDX]
NONNEG_IDXS = [GUST_IDX, TP_IDX, 13, 14, SSRD_IDX, 16, SWH_IDX]
UNIT_IDXS = [TCC_IDX]

STEP_HOURS = 3   # 3-hourly cadence (8 frames/day)
FINAL_ERA5_END = "2026-08-31"
