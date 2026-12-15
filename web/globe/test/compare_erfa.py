"""Sun and Moon positions of astro.js against ERFA (the IAU SOFA routines).

    node web/globe/test/astro.mjs --json positions.json
    uv run --with pyerfa --with numpy python web/globe/test/compare_erfa.py positions.json

For each instant written by astro.mjs: the Earth-fixed direction and distance of the Sun
and the Moon from astro.js, against ERFA: `epv00` (Earth's heliocentric position, with
the light time to the Sun taken off, which is where the Sun is seen) and `moon98` (the
Moon, GCRS), rotated to the Earth-fixed frame with `c2t06a` (IAU 2006/2000A precession,
nutation and Earth rotation; UT1 = UTC, no polar motion). Prints the largest and the
RMS angular differences in arc seconds, and the largest distance differences.
"""
import json
import sys

import erfa
import numpy as np

RE_KM = 6378.137
AU_KM = 149597870.7
rows = json.load(open(sys.argv[1]))
ds, dm, rs, rm = [], [], [], []
for r in rows:
    jd_utc = r["ms"] / 86400000.0 + 2440587.5
    d1, d2 = 2400000.5, jd_utc - 2400000.5
    tt2 = d2 + r["deltaT"] / 86400.0
    c2t = erfa.c2t06a(d1, tt2, d1, d2, 0.0, 0.0)
    # Sun: where it is seen, i.e. its direction one light time ago
    ph, _ = erfa.epv00(d1, tt2)
    tau = np.linalg.norm(ph[0]) * 499.004784 / 86400.0
    ph, _ = erfa.epv00(d1, tt2 - tau)
    sun = c2t @ (-ph[0]) * (AU_KM / RE_KM)
    moon = c2t @ erfa.moon98(d1, tt2)["p"] * (AU_KM / RE_KM)
    for mine, ref, da, dr in ((np.array(r["sun"]), sun, ds, rs), (np.array(r["moon"]), moon, dm, rm)):
        c = np.linalg.norm(np.cross(mine, ref)) / (np.linalg.norm(mine) * np.linalg.norm(ref))
        da.append(np.degrees(np.arcsin(c)) * 3600.0)
        dr.append((np.linalg.norm(mine) - np.linalg.norm(ref)) * RE_KM)
for name, da, dr in (("Sun", ds, rs), ("Moon", dm, rm)):
    da, dr = np.array(da), np.array(dr)
    print(f"{name}: direction max {da.max():.1f}\" rms {np.sqrt((da**2).mean()):.1f}\" "
          f"({len(da)} instants, {rows[0]['ms']//31557600000 + 1970}-{rows[-1]['ms']//31557600000 + 1970}); "
          f"distance max |diff| {np.abs(dr).max():.1f} km")
