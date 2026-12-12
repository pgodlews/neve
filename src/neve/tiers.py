"""Acceptable maximum absolute error per variable: the "pick and mix" menu.

Each variable has five tiers, from coarse (index 0) to near the precision ERA5
itself is distributed at (index 4). A tier is a hard bound: every decoded value
must be within it of the original, at every grid point and hour.
"""

UNITS = {
    "t2m": "K", "d2m": "K", "skt": "K", "sst": "K",
    "u10": "m/s", "v10": "m/s", "u100": "m/s", "v100": "m/s", "i10fg": "m/s",
    "msl": "Pa", "sp": "Pa",
    "tcc": "0-1",
    "tp": "m", "sd": "m w.e.",
    "tcwv": "kg/m2",
    "ssrd": "J/m2 per hour",
    "cape": "J/kg",
    "swh": "m",
}

_T = [1.0, 0.5, 0.1, 0.05, 0.01]
_W = [1.0, 0.5, 0.1, 0.05, 0.01]
TIERS = {
    **{v: _T for v in ("t2m", "d2m", "skt", "sst")},
    **{v: _W for v in ("u10", "v10", "u100", "v100", "i10fg")},
    "msl": [100.0, 50.0, 10.0, 5.0, 1.0],          # 1 hPa ... 0.01 hPa
    "sp": [100.0, 50.0, 10.0, 5.0, 1.0],
    "tcc": [0.1, 0.05, 0.01, 0.005, 0.001],
    "tp": [1e-3, 5e-4, 1e-4, 5e-5, 1e-5],         # 1 mm ... 0.01 mm per hour
    "sd": [1e-2, 5e-3, 1e-3, 1e-4, 1e-5],
    "tcwv": [1.0, 0.5, 0.1, 0.05, 0.01],
    "ssrd": [36000.0, 18000.0, 3600.0, 1800.0, 360.0],  # 10 ... 0.1 W/m2 mean over the hour
    "cape": [50.0, 20.0, 10.0, 5.0, 1.0],
    "swh": [0.5, 0.2, 0.1, 0.05, 0.01],
}

# Human-readable form of each tier, for the report.
def label(var, eb):
    if var == "ssrd":
        return f"{eb/3600:g} W/m2"
    if var in ("msl", "sp"):
        return f"{eb/100:g} hPa"
    if var == "tp":
        return f"{eb*1000:g} mm"
    if var == "tcc":
        return f"{eb:g} (fraction)"
    if var == "sd":
        return f"{eb*1000:g} mm w.e."
    return f"{eb:g} {UNITS[var]}"

# Physical limits: enforced when encoding (build.limits passes them to safe.compress,
# which applies them in the predictor and clamps), and checked by the benchmark.
NONNEG = {"tp", "sd", "tcc", "tcwv", "ssrd", "cape", "swh", "i10fg"}
UNIT_INTERVAL = {"tcc"}


# Published profiles: one tier per variable. Files are per (variable, tier), so
# profiles that pick the same tier for a variable share its files.
# Rain is stored with wetdry.py (build.WETDRY): plain coarse tiers lose rain mass in
# one direction (drizzle rounds to 0 and nothing can balance it from below: tier 2
# -5.4 to -6.0 % of the global total). With the wet/dry map, tier 2 keeps the total
# within 0.02 % and rain occurrence exactly, at about half the size of plain tier 4.
PROFILES = {
    "compact": {**{v: 0 for v in TIERS}, "tp": 2, "sst": 2, "sd": 2, "swh": 2},
    "standard": {**{v: 2 for v in TIERS}, "msl": 3, "sp": 3, "sst": 4, "swh": 3, "sd": 3, "tp": 2},
    "fine": {v: 4 for v in TIERS},
}


def profile_tiers(names):
    """Tiers to build per variable so that every named profile can be served."""
    out = {}
    for n in names:
        for v, t in PROFILES[n].items():
            out.setdefault(v, set()).add(t)
    return {v: sorted(ts) for v, ts in out.items()}
