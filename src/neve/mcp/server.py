"""neve-mcp: an MCP server (stdio) that answers questions about ERA5 weather from the
Névé dataset on Hugging Face (pgodlews/neve-era5), and says what each answer cost.

    uvx neve-mcp                 # or: pip install neve-mcp (or "neve[mcp]")
    neve-mcp                     # speaks MCP on stdin/stdout

Environment: NEVE_MCP_OUT (pictures, animations, CSV; default ~/.cache/neve-mcp/out),
NEVE_MCP_CACHE (climatology cache; default ~/.cache/neve-mcp), NEVE_ROOT (read a local
Névé tree instead of Hugging Face), HF_TOKEN (optional, higher rate limits), and the caps
NEVE_MCP_MAX_TILE_DAYS, NEVE_MCP_MAX_MB, NEVE_MCP_MAX_MEMORY_MB, NEVE_MCP_MAX_FRAMES
(see data.LIMIT_DEFAULTS).

Every tool checks its arguments and estimates its cost (tile-days, bytes, memory) before
reading anything, and refuses a request over the caps with a message saying how to narrow
it. Calls run one at a time; a cancelled call stops at the next month it reads and
releases the server.
"""
import contextvars
import functools
import json
import os
import threading
import time
from typing import Annotated, Literal
import warnings

import numpy as np

from . import data, meter, render

try:
    from pydantic import Field as _Field
except ImportError:  # pragma: no cover - optional when imported without the [mcp] extra
    def _Field(*_args, **_kwargs):  # type: ignore[misc]
        return None


_Var = Annotated[str, _Field(description="ERA5 variable short name (e.g. t2m, d2m, skt, sst, u10, v10, u100, v100, ws10, ws100, i10fg, msl, sp, tcc, tp, tcwv, ssrd, cape, sd, swh) or ARCO-ERA5 long name.")]
_Profile = Annotated[Literal["standard", "fine", "compact"], _Field(description="Error-bound profile: standard (default), fine (finer bounds, 2-3x bytes), or compact (coarser, smallest).")]
_Bbox = Annotated[list[float], _Field(min_length=4, max_length=4, description="Bounding box [west, south, east, north] in degrees (lon -180..180; west > east crosses the dateline; [-180, s, 180, n] is the whole circle; at least 0.5° each way).")]
_OptBbox = Annotated[list[float] | None, _Field(min_length=4, max_length=4, description="Optional bounding box [west, south, east, north] in degrees. Provide either bbox or lat+lon.")]
_Lat = Annotated[float, _Field(ge=-90.0, le=90.0, description="Latitude in degrees north (-90..90).")]
_Lon = Annotated[float, _Field(ge=-360.0, le=360.0, description="Longitude in degrees east (-180..180 or 0..360).")]
_OptLat = Annotated[float | None, _Field(ge=-90.0, le=90.0, description="Latitude in degrees north (-90..90). Provide either lat+lon or bbox.")]
_OptLon = Annotated[float | None, _Field(ge=-360.0, le=360.0, description="Longitude in degrees east (-180..180 or 0..360). Provide either lat+lon or bbox.")]
_Step = Annotated[str, _Field(description="Time step: hourly, 3h, 6h (or <N>h), daily (one hour a day at `hour` UTC), daily_mean, or monthly.")]
_Hour = Annotated[int, _Field(ge=0, le=23, description="UTC hour of day (0..23), used when step='daily'.")]
_DayStride = Annotated[int, _Field(ge=1, description="Read every Nth day (>=1) to save bytes; applies to monthly, climatology, and anomaly.")]
_Provisional = Annotated[bool, _Field(description="If true, also read recent months available only as provisional ERA5T (labelled in the result).")]
_Start = Annotated[str, _Field(description="Start time in UTC ('YYYY-MM-DD' or 'YYYY-MM-DDTHH'; offsets are converted to UTC).")]
_End = Annotated[str, _Field(description="Inclusive end time in UTC ('YYYY-MM-DD' includes the whole day, or 'YYYY-MM-DDTHH').")]

SERVER_TITLE = "Névé ERA5"
SERVER_DESCRIPTION = (
    "Query, map, animate, and analyse hourly 0.25° global ERA5 weather and climate "
    "reanalysis (1979 onward) from the Névé dataset on Hugging Face, with guaranteed "
    "error bounds and measured download cost."
)
WEBSITE_URL = "https://github.com/pgodlews/neve"

INSTRUCTIONS = f"""Névé ERA5: hourly ERA5 reanalysis, 0.25° global grid, 1979 onward, 18 surface
variables, compressed with a guaranteed error bound per value, read straight from Hugging Face
(only the 16x16-tile x day pieces a question needs; a tile-day holds all 24 hours).
Start with list_coverage to see which months, variables and profiles are published: the upload
is still in progress, so this list changes and a snapshot in a skill can be behind it.
timeseries is one grid point; region_series is the area-weighted mean, minimum and maximum
of a box over time. field_map is one hour, or with end and reduce=mean|min|max one map of
that period (the mean, or the lowest or highest value at each grid point). Variables (short names): t2m d2m skt sst (K), u10 v10 u100 v100 i10fg (m/s), msl sp (Pa),
tcc (0-1), tp (m per hour), tcwv (kg/m2), ssrd (J/m2 per hour), cape (J/kg), sd (m w.e.),
swh (m); derived ws10, ws100 (wind speed from u/v). Profiles: standard (default), fine
(finer bounds, 2-3x the bytes) and compact (coarser, smallest).
Times are UTC ('YYYY-MM-DDTHH'); a time with a UTC offset is converted to UTC.
Final ERA5 runs about 2-3 months behind real time; later days (to about 5 days ago) exist as
provisional ERA5T: pass provisional=true to read them (list_coverage gives the range). Results
that used ERA5T say so under "provisional": tell the user those values are preliminary.
Every result includes its measured cost (bytes from Hugging Face, requests, wall and decode time)
and the pre-read estimate: report the cost to the user.
Limits: {data.LIMITS}"""

mcp_server = None
_lock = threading.Lock()
LOCK_WAIT_S = 600.0
_CANCEL = contextvars.ContextVar("neve_mcp_cancel", default=None)


class _call:
    """`with _call() as m:` runs a tool's reading under the server lock, with its cancel
    event active (data.checkpoint) and a Meter. The lock is always released, also when
    the call is cancelled or fails."""

    def __enter__(self):
        self.ev = _CANCEL.get() or threading.Event()
        if not _lock.acquire(timeout=LOCK_WAIT_S):
            raise TimeoutError(f"another call has been running for over {LOCK_WAIT_S:.0f} s; try again later")
        try:
            if self.ev.is_set():
                raise data.Cancelled("the call was cancelled before it started")
            data._active = self.ev
            self.m = meter.Meter().__enter__()
        except BaseException:
            data._active = None
            _lock.release()
            raise
        return self.m

    def __exit__(self, *exc):
        try:
            self.m.__exit__(*exc)
        finally:
            data._active = None
            _lock.release()


def _root():
    return os.environ.get("NEVE_ROOT") or None


def _provisional(seen):
    """What a result read from provisional ERA5T: None if nothing."""
    if not seen:
        return None
    hs = sorted(seen)
    iso = lambda t: str(t)[:13].replace(" ", "T")
    return {"hours": len(hs), "first": iso(hs[0]), "last": iso(hs[-1]),
            "note": "these hours are provisional ERA5T: preliminary values that final ERA5 replaces "
                    "about 2-3 months later, normally unchanged"}


def _result(summary, payload, m, images=(), files=(), cache_hit=False, prov=None):
    """Text (JSON) first, then images. Cost is measured, never estimated. prov: hours
    read from provisional ERA5T (labelled in the summary and under "provisional")."""
    from mcp.server.mcpserver import Image
    if (pv := _provisional(prov)) is not None:
        summary += (f" PROVISIONAL: {pv['hours']} hour(s) ({pv['first']} .. {pv['last']} UTC) are "
                    "ERA5T, preliminary data that final ERA5 replaces about 2-3 months later.")
        payload = {**payload, "provisional": pv}
    cost = m.cost(cache_hit=cache_hit)
    body = {"summary": summary, **payload, "cost": cost, "cost_text": meter.fmt(cost),
            "files": [str(f) for f in files], "limits": data.LIMITS}
    out = [json.dumps(body, indent=1, default=str)]
    out += [Image(data=b, format="png") for b in images]
    return out


def _stem(tool, *parts):
    import hashlib
    h = hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:8]
    return data.out_dir() / f"{tool}-{h}"


def _box(bbox):
    """bbox -> (lat (s, n), lon interval to read (unreduced, so a 360° or dateline span
    survives), west for plotting). At least 2 x 2 grid points."""
    s, n, w, e = data.parse_bbox(bbox)
    lat, lon = (s, n), data.box_lon(w, e)
    ny, nx = data.box_points(lat, lon)
    if ny < 2 or nx < 2:
        raise ValueError(f"bbox {bbox} holds {ny} x {nx} grid points: make it at least 0.5° tall "
                         "and wide (the grid is 0.25°), or use timeseries for a point")
    return lat, lon, w


def _months(groups):
    return [f"{y:04d}-{m:02d}" for y, m in sorted(data.group_months(groups))]


def _preflight(var, profile, months, root, provisional=False):
    """Inside the meter, before any pack is read: the variable and every month needed
    must be published (directory listings only); with provisional, as ERA5T will do."""
    if not isinstance(provisional, bool):
        raise ValueError(f"provisional {provisional!r} must be true or false")
    data.check_published(var, profile, root, provisional)
    return data.check_months(var, profile, months, root, provisional)


def _fmt(var, x):
    lab, conv, _ = data.display(var)
    return None if x is None or not np.isfinite(x) else f"{float(conv(x)):.2f} {lab}"


def _where(var, stack, labels, lats, lons, fn):
    """Value and place of the extreme over the whole stack."""
    if not np.isfinite(stack).any():
        return None
    k, i, j = np.unravel_index((np.nanargmax if fn == "max" else np.nanargmin)(stack), stack.shape)
    return {"value": _fmt(var, stack[k, i, j]), "time": str(labels[k])[:16],
            "lat": float(lats[i]), "lon": float(data.lon180(lons[j]))}


# ---------------------------------------------------------------- tools

def list_coverage() -> list:
    """What is published: months (from the dataset's manifests), the variables available per
    profile with the years they cover, each variable's units and guaranteed error bound.
    Call this first: some variables or profiles may still be uploading (partial_variables),
    and a call for an unpublished month fails before downloading anything. Costs a few
    dozen small Hugging Face listing requests (~0.1-0.2 MB); cached for 10 minutes."""
    with _call() as m:
        cov = data.coverage(_root())
        pub = data.available(_root())
    months = cov["months"]
    prof = cov["profiles"]
    parts = []
    for p, v in prof.items():
        n = len(v["published_variables"])
        tot = n + len(v["missing_variables"])
        if not n:
            parts.append(f"{p}: not published yet")
            continue
        t = f"{p}: {n} of {tot} variables"
        if v["missing_variables"]:
            t += f" (not yet: {', '.join(v['missing_variables'])})"
        if v["partial_variables"]:
            t += "; still uploading: " + ", ".join(f"{x} ({v['years'][x]})" for x in v["partial_variables"])
        parts.append(t)
    summary = ((f"{len(months)} months published, {months[0]} to {months[-1]} "
                f"(ranges: {', '.join(data.month_ranges(months))}). ") if months else "No month manifest found. ") \
        + "Profiles: " + "; ".join(parts) + "."
    pv = cov.get("provisional")
    if pv:
        summary += (f" Provisional ERA5T (preliminary; read with provisional=true): {pv['first_date']} to "
                    f"{pv['last_date']} ({', '.join(data.month_ranges(pv['months']))}).")
    return _result(summary, {
        "provisional": pv and {**pv, "note": "ERA5T is preliminary: final ERA5 replaces it about 2-3 months "
                                             "later, normally unchanged; tools read it only with provisional=true"},
        "month_ranges": data.month_ranges(months), "first": months[0] if months else None,
        "last": months[-1] if months else None,
        "profiles": prof,
        "variables": data.variable_table(pub),
        "units_note": "Temperatures are Kelvin (°C = K - 273.15), pressure Pa (hPa = Pa/100), "
                      "ssrd is J/m2 accumulated over the hour (W/m2 = /3600), tp metres of water "
                      "per hour (mm = m x 1000). Bounds are absolute, native units.",
    }, m)


def timeseries(var: _Var, lat: _Lat, lon: _Lon, start: _Start, end: _End,
               profile: _Profile = "standard", step: _Step = "hourly", hour: _Hour = 12,
               day_stride: _DayStride = 1, provisional: _Provisional = False) -> list:
    """Values of one variable at the grid point nearest to (lat, lon), with units and the
    ±error bound, plus a chart. var: short name (t2m, msl, i10fg, sst, ws100, ...).
    start/end: dates or 'YYYY-MM-DDTHH' (UTC, inclusive; a date-only end includes the day).
    step: hourly | 3h | 6h | daily (at `hour` UTC) | daily_mean | monthly (mean; `day_stride`
    reads every Nth day to save bytes). A point costs one tile-day per day (~10-50 kB) plus
    a ~190 kB index per month, whatever the step: a day's 24 hours come together.
    provisional: also read recent months that exist only as provisional ERA5T."""
    v = data.short_name(var)
    data.check_profile(profile)
    s, e = data.hour_range(start, end)
    glat, glon = data.nearest(lat, lon)
    groups = data.step_times(s, e, step, hour, day_stride)
    if len(groups) > 20000:
        raise ValueError(f"{len(groups)} values: use a coarser step or a shorter period")
    if not groups:
        raise ValueError(f"no {step} value falls in {s} .. {e}")
    la, lo = (glat, glat), (glon, glon)
    est = data.enforce(data.estimate(v, profile, groups, la, lo))
    seen = set()
    with _call() as m:
        _preflight(v, profile, _months(groups), _root(), provisional)
        stack, labels, _, _ = data.read_groups(v, profile, groups, la, lo, _root(),
                                               provisional=provisional, seen=seen)
    vals = stack[:, 0, 0]
    lab, conv, sc = data.display(v)
    eb = data.bound(v, profile)
    rows = [{"time": str(t)[:16], "value": None if not np.isfinite(x) else round(float(x), 4),
             "display": None if not np.isfinite(x) else round(float(conv(x)), 3)} for t, x in zip(labels, vals)]
    stem = _stem("timeseries", v, glat, glon, str(s), str(e), profile, step, hour, day_stride)
    csv = stem.with_suffix(".csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write(f"time_utc,{v}_{data.units(v).replace(' ', '_')},{v}_{lab}\n")
        for r in rows:
            val = "" if r["value"] is None else r["value"]
            disp = "" if r["display"] is None else r["display"]
            f.write(f"{r['time']},{val},{disp}\n")
    ok = np.isfinite(vals)
    stats = {}
    if ok.any():
        stats = {"min": _fmt(v, np.nanmin(vals)), "min_time": rows[int(np.nanargmin(vals))]["time"],
                 "max": _fmt(v, np.nanmax(vals)), "max_time": rows[int(np.nanargmax(vals))]["time"],
                 "mean": _fmt(v, np.nanmean(vals))}
    img = render.curve_png(
        f"{data.long_name(v)} at {glat:.2f}°N {data.lon180(glon):.2f}°E ({step})",
        [r["time"] for r in rows], [(data.long_name(v), conv(vals), lab, "C0", 0)],
        f"Nearest 0.25° grid point. {render.note(v, profile)}.")
    png = stem.with_suffix(".png"); png.write_bytes(img)
    summary = (f"{data.long_name(v)} at grid point {glat:.2f}°N {data.lon180(glon):.2f}°E "
               f"(nearest to {lat}, {lon}), {len(rows)} {step} values {rows[0]['time']} .. {rows[-1]['time']}"
               + (f": min {stats['min']} ({stats['min_time']}), max {stats['max']} ({stats['max_time']}), "
                  f"mean {stats['mean']}" if stats else ": no data (land/sea mask?)")
               + f". Each value within ±{eb * sc:g} {lab} of ERA5.")
    stride = 1 if len(rows) <= 400 else int(np.ceil(len(rows) / 400))
    shown = rows if stride == 1 else rows[::stride]
    return _result(summary, {
        "var": v, "units": data.units(v), "display_units": lab, "error_bound": eb,
        "grid_point": {"lat": glat, "lon": data.lon180(glon)}, "step": step, "stats": stats, "estimate": est,
        "values": shown, "values_note": None if stride == 1 else f"every {stride}th value shown; all in the CSV",
    }, m, [img], [csv, png], prov=seen)


def region_series(var: _Var, bbox: _Bbox, start: _Start, end: _End, profile: _Profile = "standard",
                  step: _Step = "hourly", hour: _Hour = 12, day_stride: _DayStride = 1,
                  provisional: _Provisional = False) -> list:
    """Area-weighted mean of one variable over a box, and the minimum and maximum grid
    point, at each step: a chart and a CSV, no animation. Use this for a region ("how
    warm was France that week"). timeseries is one grid point; field_map is one map.
    bbox: [west, south, east, north]. step: hourly | 3h | 6h | daily (at `hour` UTC) |
    daily_mean | monthly (mean; `day_stride` reads every Nth day). For daily_mean and
    monthly the minimum and maximum are of that averaged field, not of a single hour.
    Cost is the tiles the box touches times the days: the same as animate for those
    days, without drawing a frame per step.
    provisional: also read recent months that exist only as provisional ERA5T."""
    v = data.short_name(var)
    data.check_profile(profile)
    lat, lon, _west = _box(bbox)
    s, e = data.hour_range(start, end)
    groups = data.step_times(s, e, step, hour, day_stride)
    if len(groups) > 20000:
        raise ValueError(f"{len(groups)} values: use a coarser step or a shorter period")
    if not groups:
        raise ValueError(f"no {step} value falls in {s} .. {e}")
    est = data.enforce(data.estimate(v, profile, groups, lat, lon))
    seen = set()
    with _call() as m:
        _preflight(v, profile, _months(groups), _root(), provisional)
        stack, labels, lats, _lons = data.read_groups(v, profile, groups, lat, lon, _root(),
                                                      provisional=provisional, seen=seen)
    lab, conv, sc = data.display(v)
    means = np.asarray(data.area_mean(stack, lats), np.float64)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mins = np.nanmin(stack, axis=(1, 2)).astype(np.float64)
        maxs = np.nanmax(stack, axis=(1, 2)).astype(np.float64)

    def cell(x, nd):
        x = float(x)
        return None if not np.isfinite(x) else round(x, nd)

    rows = [{"time": str(t)[:16], "mean": cell(mean, 4), "min": cell(lo, 4), "max": cell(hi, 4),
             "mean_display": cell(conv(mean), 3), "min_display": cell(conv(lo), 3),
             "max_display": cell(conv(hi), 3)}
            for t, mean, lo, hi in zip(labels, means, mins, maxs)]
    stem = _stem("region", v, bbox, str(s), str(e), profile, step, hour, day_stride)
    csv = stem.with_suffix(".csv")
    native = data.units(v).replace(" ", "_")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write(f"time_utc,mean_{native},min_{native},max_{native},"
                f"mean_{lab},min_{lab},max_{lab}\n")
        for r in rows:
            vals_csv = ["" if r[k] is None else r[k] for k in
                        ("mean", "min", "max", "mean_display", "min_display", "max_display")]
            f.write(f"{r['time']},{','.join(str(x) for x in vals_csv)}\n")
    ok = np.isfinite(means)
    stats = {}
    if ok.any():
        imin, imax = int(np.nanargmin(means)), int(np.nanargmax(means))
        stats = {"mean": _fmt(v, np.nanmean(means)),
                 "min_mean": _fmt(v, means[imin]), "min_mean_time": rows[imin]["time"],
                 "max_mean": _fmt(v, means[imax]), "max_mean_time": rows[imax]["time"]}
    img = render.curve_png(
        f"{data.long_name(v)} over {bbox} ({step})",
        [r["time"] for r in rows],
        [("area-weighted mean", conv(means), lab, "C0", 0),
         ("minimum in the box", conv(mins), lab, "0.45", 0),
         ("maximum in the box", conv(maxs), lab, "C3", 0)],
        f"Mean is area-weighted (cos latitude). Min and max are grid points of each {step} field"
        + (" (already a time mean)" if step in ("daily_mean", "monthly") else "")
        + f". {render.note(v, profile)}.")
    png = stem.with_suffix(".png")
    png.write_bytes(img)
    summary = (f"{data.long_name(v)} over {bbox}, {len(rows)} {step} values "
               f"{rows[0]['time']} .. {rows[-1]['time']}"
               + (f": area-weighted mean {stats['mean']} "
                  f"(lowest mean {stats['min_mean']} at {stats['min_mean_time']}, "
                  f"highest mean {stats['max_mean']} at {stats['max_mean_time']})" if stats
                  else ": no data (land/sea mask?)")
               + f". Each value within ±{data.bound(v, profile) * sc:g} {lab} of ERA5.")
    stride = 1 if len(rows) <= 400 else int(np.ceil(len(rows) / 400))
    shown = rows if stride == 1 else rows[::stride]
    return _result(summary, {
        "var": v, "units": data.units(v), "display_units": lab, "error_bound": data.bound(v, profile),
        "bbox": bbox, "step": step, "stats": stats, "estimate": est,
        "min": _where(v, stack, labels, lats, _lons, "min"),
        "max": _where(v, stack, labels, lats, _lons, "max"),
        "values": shown,
        "values_note": None if stride == 1 else f"every {stride}th value shown; all in the CSV",
        "mean_note": "area-weighted (cos latitude). min and max are the extreme grid points of that step's field",
    }, m, [img], [csv, png], prov=seen)


def field_map(
    var: _Var,
    time: Annotated[str, _Field(description="Hour in UTC ('YYYY-MM-DDTHH' or 'YYYY-MM-DD'), or period start when `end` is given.")],
    bbox: _Bbox,
    profile: _Profile = "standard",
    provisional: _Provisional = False,
    end: Annotated[str | None, _Field(description="Optional inclusive period end in UTC ('YYYY-MM-DD' includes that day). When given, reduces every hour from `time` through `end`.")] = None,
    reduce: Annotated[Literal["mean", "min", "max"], _Field(description="Reduction over the period (only valid with `end`): mean (default), min, or max.")] = "mean",
) -> list:
    """Map of one variable over a box, with legend, units and the ±bound. One hour, or
    with `end` every hour from `time` through `end` reduced to one field. reduce: mean
    (default) | min | max, and only with `end`. max is the highest value at each grid
    point over the period (a gust swath); min is the lowest (where it was coldest).
    time/end: 'YYYY-MM-DDTHH' UTC; a date-only end includes that day. bbox: [west, south,
    east, north] (longitude -180..180; west > east crosses the dateline). Cost: one
    tile-day per 16x16 tile the box touches (a tile is 11.25° lat x 22.5° lon), for
    every day in the period, plus a ~190 kB index. [-180, s, 180, n] is the whole circle
    of longitude. provisional: also read hours that exist only as provisional ERA5T."""
    v = data.short_name(var)
    data.check_profile(profile)
    if reduce not in ("mean", "min", "max"):
        raise ValueError(f"reduce {reduce!r}: use mean, min or max")
    if end is None and reduce != "mean":
        raise ValueError("reduce applies to a period: pass end as well as time")
    lat, lon, west = _box(bbox)
    if end is None:
        t = data.ts(time).floor("h")
        groups = [(t, [t])]
        how = None
    else:
        s, e = data.hour_range(time, end)
        s, e = s.floor("h"), e.floor("h")
        hours = [h for _, hs in data.step_times(s, e, "hourly") for h in hs]
        if not hours:
            raise ValueError(f"no hour falls in {s} .. {e}")
        groups = [(s, hours)]
        how = {"mean": "mean", "min": "minimum", "max": "maximum"}[reduce]
        t = s
    est = data.enforce(data.estimate(v, profile, groups, lat, lon))
    seen = set()
    with _call() as m:
        _preflight(v, profile, _months(groups), _root(), provisional)
        stack, labels, lats, lons = data.read_groups(v, profile, groups, lat, lon, _root(),
                                                     reduce=reduce, provisional=provisional, seen=seen)
    f = stack[0]
    if how is None:
        title = f"{data.long_name(v)}, {str(t)[:16]} UTC"
        note = "area-weighted (cos latitude)"
    else:
        title = f"{data.long_name(v)}, {how} {str(s)[:16]} .. {str(e)[:16]} UTC"
        note = ("area-weighted mean of the " + how + " field (cos latitude). "
                + ("Each grid point is the highest value there over the period." if reduce == "max"
                   else "Each grid point is the lowest value there over the period." if reduce == "min"
                   else "Each grid point is the mean of its hours."))
    img = render.field_png(v, profile, f, lats, lons, west, title, contour_hpa=(v == "msl"))
    png = _stem("field", v, str(t), None if end is None else str(e), bbox, profile, reduce).with_suffix(".png")
    png.write_bytes(img)
    hi = _where(v, stack, labels, lats, lons, "max"); lo = _where(v, stack, labels, lats, lons, "min")
    if how is not None:
        span = f"{str(s)[:16]} .. {str(e)[:16]}"
        for place in (lo, hi):
            if place:
                place["time"] = span
    summary = (f"{title} over {bbox}: min {lo and lo['value']} at {lo and (lo['lat'], lo['lon'])}, "
               f"max {hi and hi['value']} at {hi and (hi['lat'], hi['lon'])}, "
               f"area-weighted mean {_fmt(v, data.area_mean(f, lats))}.")
    body = {"var": v, "time": str(t)[:16], "bbox": bbox, "min": lo, "max": hi,
            "mean": _fmt(v, data.area_mean(f, lats)), "mean_note": note,
            "grid": [len(lats), len(lons)], "error_bound": data.bound(v, profile),
            "estimate": est}
    if how is not None:
        body["end"] = str(e)[:16]
        body["reduce"] = reduce
    return _result(summary, body, m, [img], [png], prov=seen)


def animate(
    var: _Var,
    start: _Start,
    end: _End,
    bbox: _Bbox,
    profile: _Profile = "standard",
    step: _Step = "hourly",
    hour: _Hour = 12,
    day_stride: _DayStride = 1,
    fps: Annotated[int, _Field(ge=1, le=30, description="Frames per second (1..30).")] = 6,
    format: Annotated[Literal["gif", "mp4"], _Field(description="Output animation format: gif (default) or mp4 (uses ffmpeg if installed, else falls back to gif).")] = "gif",
    max_frames: Annotated[int, _Field(ge=1, description="Maximum number of frames to render (also capped by server NEVE_MCP_MAX_FRAMES).")] = 240,
    provisional: _Provisional = False,
) -> list:
    """Animation (GIF, or MP4 if ffmpeg is installed) of one variable over a box, saved to
    a file; the reply shows a 6-frame film strip. step: hourly | 3h | 6h | daily (one hour a
    day, `hour` UTC) | daily_mean | monthly (monthly mean; every `day_stride`th day).
    Hourly suits storms (a few days); daily suits seasons; monthly suits years (e.g. the
    Gulf Stream in sst). Cost is per tile-day touched: daily and daily_mean cost the same
    as hourly for the same days; monthly reads every (strided) day of every month.
    max_frames is capped by the server (NEVE_MCP_MAX_FRAMES, default 500); fps 1..30.
    provisional: also read recent months that exist only as provisional ERA5T."""
    v = data.short_name(var)
    data.check_profile(profile)
    lat, lon, west = _box(bbox)
    if not (isinstance(fps, (int, float)) and 1 <= fps <= 30):
        raise ValueError(f"fps {fps!r} must be between 1 and 30")
    if format not in ("gif", "mp4"):
        raise ValueError(f"format {format!r}: use gif or mp4")
    s, e = data.hour_range(start, end)
    groups = data.step_times(s, e, step, hour, day_stride)
    if not groups:
        raise ValueError(f"no {step} frame falls in {s} .. {e}")
    if len(groups) > max_frames:
        raise ValueError(f"{len(groups)} frames > max_frames={max_frames}: use a coarser step "
                         f"(6h, daily, monthly) or a shorter period")
    est = data.enforce(data.estimate(v, profile, groups, lat, lon), frames=len(groups))
    seen = set()
    with _call() as m:
        _preflight(v, profile, _months(groups), _root(), provisional)
        stack, labels, lats, lons = data.read_groups(v, profile, groups, lat, lon, _root(),
                                                     provisional=provisional, seen=seen)
    t0 = time.perf_counter()
    stem = _stem("animate", v, str(s), str(e), bbox, profile, step, hour, day_stride)
    path = render.animation(v, profile, stack, labels, lats, lons, west, step, stem, fps, format)
    strip = render.filmstrip_png(v, profile, stack, labels, lats, lons, west, step)
    sp = stem.with_name(stem.name + "-strip.png"); sp.write_bytes(strip)
    render_s = round(time.perf_counter() - t0, 2)
    _, conv, _ = data.display(v)
    per = []
    means = data.area_mean(stack, lats)
    for k, t in enumerate(labels):
        f = stack[k]
        if np.isfinite(f).any():
            per.append({"t": render.label_of(t, step), "min": round(float(conv(np.nanmin(f))), 2),
                        "max": round(float(conv(np.nanmax(f))), 2), "mean": round(float(conv(means[k])), 2)})
    hi = _where(v, stack, labels, lats, lons, "max")
    lo = _where(v, stack, labels, lats, lons, "min")
    summary = (f"{len(labels)} {step} frames of {data.long_name(v)}, {render.label_of(labels[0], step)} .. "
               f"{render.label_of(labels[-1], step)}, saved to {path.name} ({path.stat().st_size / 1e6:.2f} MB). "
               f"Overall max {hi and hi['value']} at {hi and hi['time']} ({hi and hi['lat']}, {hi and hi['lon']}); "
               f"min {lo and lo['value']}.")
    shown = per if len(per) <= 120 else per[:: int(np.ceil(len(per) / 120))]
    return _result(summary, {"var": v, "frames": len(labels), "file": str(path), "render_s": render_s,
                             "per_frame_display_units": shown, "per_frame_note": "mean is area-weighted (cos latitude)",
                             "max": hi, "min": lo, "error_bound": data.bound(v, profile), "estimate": est},
                   m, [strip], [path, sp], prov=seen)


def storm_track(
    start: _Start,
    end: _End,
    bbox: _Bbox,
    profile: _Profile = "standard",
    search_km: Annotated[float, _Field(gt=0.0, le=3000.0, description="Radius in km around the previous hour's centre to search for the next pressure minimum (0..3000).")] = 400.0,
    gust_km: Annotated[float, _Field(gt=0.0, le=3000.0, description="Radius in km around the centre to report max 10 m gust i10fg (0..3000).")] = 300.0,
    provisional: _Provisional = False,
) -> list:
    """Track a cyclone: hourly minimum mean-sea-level pressure (msl) inside the box, followed
    from hour to hour (each hour searches within `search_km` of the last position), with the
    maximum 10 m gust (i10fg) within `gust_km` of the centre. Returns the table, a pressure
    and gust curve, and the track on a map of the period's maximum gust. ERA5 at 0.25°
    under-resolves hurricane cores: its minimum pressure is higher and its peak gusts lower
    than observed (e.g. best-track minima), so compare shapes and timing, not peak values.
    The track is anchored at the period's deepest minimum and followed backwards and forwards
    from there: make the box hold the storm's whole path and no deeper low.
    bbox: [west, south, east, north]. Cost: two variables x tiles x days.
    provisional: also read recent days that exist only as provisional ERA5T."""
    data.check_profile(profile)
    lat, lon, west = _box(bbox)
    for x, name in ((search_km, "search_km"), (gust_km, "gust_km")):
        if not (isinstance(x, (int, float)) and np.isfinite(x) and 0 < x <= 3000):
            raise ValueError(f"{name} {x!r} must be a distance in km between 0 and 3000")
    s, e = data.hour_range(start, end)
    groups = data.step_times(s, e, "hourly")
    if len(groups) > 24 * 31:
        raise ValueError("storm_track handles up to 31 days")
    est = data.enforce(data.estimate("msl", profile, groups, lat, lon, copies=2, keep=2))
    seen = set()
    with _call() as m:
        for var in ("msl", "i10fg"):
            _preflight(var, profile, _months(groups), _root(), provisional)
        msl, labels, lats, lons = data.read_groups("msl", profile, groups, lat, lon, _root(),
                                                   provisional=provisional, seen=seen)
        gust, _, _, _ = data.read_groups("i10fg", profile, groups, lat, lon, _root(),
                                         provisional=provisional, seen=seen)
    have = [k for k in range(len(labels)) if np.isfinite(msl[k]).any()]   # hours that exist
    if not have:
        raise ValueError("no msl data in the box and period")
    msl, gust, labels = msl[have], gust[have], [labels[k] for k in have]
    rows = data.track(msl, gust, labels, lats, lons, search_km, gust_km)
    deep = min(rows, key=lambda r: r["msl_hpa"])
    gmax = max((r for r in rows if r.get("max_gust_ms") is not None), key=lambda r: r["max_gust_ms"], default=None)
    curve = render.curve_png(
        f"Track minimum pressure and nearby max gust, {rows[0]['time'][:10]} .. {rows[-1]['time'][:10]}",
        [r["time"] for r in rows],
        [("minimum msl", [r["msl_hpa"] for r in rows], "hPa", "C0", 0),
         ("max i10fg near centre", [r.get("max_gust_ms") for r in rows], "m/s", "C3", 1)],
        f"ERA5 0.25° under-resolves intense cores. msl ±{data.bound('msl', profile) / 100:g} hPa, "
        f"i10fg ±{data.bound('i10fg', profile):g} m/s.")
    swath = np.nanmax(gust, axis=0)
    trk = [dict(r) for r in rows[::3]] + [rows[-1]]
    mp = render.field_png("i10fg", profile, swath, lats, lons, west,
                          f"Track (every 3 h) over the period's max 10 m gust", track=trk)
    stem = _stem("storm", str(s), str(e), bbox, profile, search_km, gust_km)
    (c1 := stem.with_name(stem.name + "-pressure.png")).write_bytes(curve)
    (c2 := stem.with_name(stem.name + "-track.png")).write_bytes(mp)
    csv = stem.with_suffix(".csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write("time_utc,lat,lon,msl_hpa,max_gust_ms,step_km\n")
        for r in rows:
            g = "" if r.get("max_gust_ms") is None else r["max_gust_ms"]
            f.write(f"{r['time']},{r['lat']},{r['lon']},{r['msl_hpa']},{g},{r.get('step_km', '')}\n")
    jumps = [r for r in rows if r.get("step_km", 0) > 150]
    summary = (f"Deepest ERA5 minimum {deep['msl_hpa']} hPa at {deep['time']} ({deep['lat']}, {deep['lon']}); "
               f"strongest nearby gust {gmax and gmax['max_gust_ms']} m/s at {gmax and gmax['time']}. "
               f"{len(rows)} hourly positions" + (f"; {len(jumps)} hourly steps over 150 km (check the box)" if jumps else "")
               + ". ERA5 under-resolves the core: observed minima are lower and gusts higher.")
    shown = rows if len(rows) <= 200 else rows[::3]
    return _result(summary, {"deepest": deep, "max_gust": gmax, "track": shown, "estimate": est,
                             "track_note": None if shown is rows else "every 3rd hour shown; all in the CSV"},
                   m, [curve, mp], [csv, c1, c2], prov=seen)


def _clim_common(var, period_start, period_end, reference_years, bbox, lat, lon, profile, day_stride,
                 with_period):
    v = data.short_name(var)
    data.check_profile(profile)
    s, e = data.hour_range(period_start, period_end)
    if (e - s).days > 366:
        raise ValueError("the period is at most a year (the reference uses the same calendar window)")
    years = data.parse_years(reference_years)
    if bbox is not None:
        la, lo, west = _box(bbox)
        point = None
    elif lat is not None and lon is not None:
        g = data.nearest(lat, lon)
        la, lo, west, point = (g[0], g[0]), (g[1], g[1]), g[1], g
    else:
        raise ValueError("give bbox, or lat and lon")
    groups = data.window_groups(s, e, day_stride)          # validates day_stride
    if not groups[0][1]:
        raise ValueError(f"no hour falls in {s} .. {e}")
    copies = len(years) + (1 if with_period else 0)
    est = data.estimate(v, profile, groups, la, lo, copies=copies)
    est["tile_days_per_year"] = est["tile_days"] // copies
    est["years"] = copies
    data.enforce(est)
    windows = data.year_windows(s, e, years) + ([(s, e)] if with_period else [])
    months = sorted({m for ws, we in windows for m in _months(data.window_groups(ws, we, day_stride))})
    return v, s, e, years, la, lo, west, point, est, months


def climatology(
    var: _Var,
    period_start: _Start,
    period_end: _End,
    reference_years: Annotated[str, _Field(description="Reference years as an inclusive range ('1981-2010') or comma-separated list ('1990,1995,2001').")] = "1981-2010",
    bbox: _OptBbox = None,
    lat: _OptLat = None,
    lon: _OptLon = None,
    profile: _Profile = "standard",
    day_stride: _DayStride = 1,
) -> list:
    """Mean of a variable over the same calendar window (e.g. 1-31 Aug) in each reference year
    (default 1981-2010; any published years, e.g. '1979-2002'), for a box or a point. Costs
    one window of data per reference year: many more bytes than one period (see the
    estimate and the measured cost); results are cached on disk, so repeats are cheap.
    day_stride N reads every Nth day only (e.g. 3 for SST, a daily analysis)."""
    v, s, e, years, la, lo, west, point, est, months = _clim_common(
        var, period_start, period_end, reference_years, bbox, lat, lon, profile, day_stride, False)
    with _call() as m:
        _preflight(v, profile, months, _root())
        per, years, lats, lons, cached = data.climatology(v, profile, s, e, la, lo, years, day_stride, _root())
    clim = np.nanmean(per, axis=0)
    yearly = [{"year": y, "mean": _fmt(v, data.area_mean(per[k], lats))} for k, y in enumerate(years)]
    imgs, files = [], []
    if point is None:
        img = render.field_png(v, profile, clim, lats, lons, west,
                               f"{data.long_name(v)}: mean {s:%d %b}..{e:%d %b}, {years[0]}-{years[-1]}")
        p = _stem("clim", v, str(s), str(e), years, bbox, profile, day_stride).with_suffix(".png")
        p.write_bytes(img); imgs, files = [img], [p]
    summary = (f"Reference mean of {data.long_name(v)} for {s:%d %b %H}h..{e:%d %b %H}h over "
               f"{years[0]}-{years[-1]} ({len(years)} years, every {day_stride} day(s)): "
               f"{_fmt(v, data.area_mean(clim, lats))} ({'point' if point else 'area-weighted box mean'}). "
               f"{len(cached)} of {len(years)} years came from the local cache.")
    return _result(summary, {"var": v, "reference_years": [years[0], years[-1]], "n_years": len(years),
                             "estimate": est, "yearly_means": yearly, "cached_years": cached,
                             "point": point and {"lat": point[0], "lon": data.lon180(point[1])}},
                   m, imgs, files, cache_hit=bool(cached))


def anomaly(
    var: _Var,
    period_start: _Start,
    period_end: _End,
    reference_years: Annotated[str, _Field(description="Reference years as an inclusive range ('1981-2010') or comma-separated list ('1990,1995,2001').")] = "1981-2010",
    bbox: _OptBbox = None,
    lat: _OptLat = None,
    lon: _OptLon = None,
    profile: _Profile = "standard",
    day_stride: _DayStride = 1,
    provisional: _Provisional = False,
) -> list:
    """How unusual was a period? Mean of the period minus the mean of the same calendar window
    over the reference years (default 1981-2010; state the years you chose), for a box (map
    of the anomaly + box mean) or a point (each reference year's value and the period's rank).
    Reads the period plus one window per reference year: many more bytes than the period
    alone; reference years are cached on disk. day_stride N reads every Nth day (fine for SST).
    provisional: the period (never the reference years) may use provisional ERA5T."""
    v, s, e, years, la, lo, west, point, est, months = _clim_common(
        var, period_start, period_end, reference_years, bbox, lat, lon, profile, day_stride, True)
    seen = set()
    with _call() as m:
        # reference years: final ERA5 only; the period: ERA5T too if asked
        rmonths = sorted({x for ws, we in data.year_windows(s, e, years)
                          for x in _months(data.window_groups(ws, we, day_stride))})
        _preflight(v, profile, rmonths, _root())
        _preflight(v, profile, _months(data.window_groups(s, e, day_stride)), _root(), provisional)
        target, nh, lats, lons = data.window_mean(v, profile, s, e, la, lo, day_stride, _root(),
                                                  provisional=provisional, seen=seen)
        per, years, _, _, cached = data.climatology(v, profile, s, e, la, lo, years, day_stride, _root())
    clim = np.nanmean(per, axis=0)
    anom = target - clim
    lab, conv, sc = data.display(v)
    ymeans = np.asarray(data.area_mean(per, lats), np.float64)        # area-weighted (cos latitude)
    tmean, cmean = data.area_mean(target, lats), data.area_mean(clim, lats)
    if not np.isfinite(tmean) or not np.isfinite(ymeans).any():
        raise ValueError(f"{data.long_name(v)} has no values at this "
                         f"{'point' if point else 'box'} (land/sea mask: e.g. sea surface "
                         f"temperature over land); choose a point or box over "
                         f"{'water' if v in ('sst', 'swh', 'siconc') else 'valid data'}")
    sd = float(np.nanstd(ymeans, ddof=1)) if len(ymeans) > 1 else float("nan")
    rank = int(np.sum(ymeans > tmean)) + 1
    below = int(np.sum(ymeans < tmean))
    an_txt = f"{(tmean - cmean) * sc:+.2f} {lab}"
    imgs, files = [], []
    stem = _stem("anomaly", v, str(s), str(e), years, bbox, lat, lon, profile, day_stride)
    if point is None:
        img = render.field_png(v, profile, anom * sc, lats, lons, west,
                               f"{data.long_name(v)} anomaly, {s:%Y-%m-%d}..{e:%Y-%m-%d} vs {years[0]}-{years[-1]}",
                               unit_label=lab, diverging=True,
                               cbar_label=f"anomaly vs {years[0]}-{years[-1]} ({lab})")
        (p := stem.with_suffix(".png")).write_bytes(img); imgs.append(img); files.append(p)
    else:
        img = _year_bars(v, conv(ymeans), years, tmean, s, e, lab, profile)
        (p := stem.with_suffix(".png")).write_bytes(img); imgs.append(img); files.append(p)
    where = f"point {point[0]:.2f}°N {data.lon180(point[1]):.2f}°E" if point else \
        f"box {bbox} (area-weighted mean over the box)"
    summary = (f"{data.long_name(v)}, {s:%Y-%m-%d}..{e:%Y-%m-%d} at {where}: {_fmt(v, tmean)} vs "
               f"{_fmt(v, cmean)} on average over {years[0]}-{years[-1]}, anomaly {an_txt}"
               + (f" ({(tmean - cmean) / sd:+.1f} standard deviations of the yearly means)" if sd == sd and sd > 0 else "")
               + f"; above {below} of the {len(years)} reference years' means. "
               f"{len(cached)} of {len(years)} reference years came from the local cache.")
    extra = {}
    if point is None and np.isfinite(anom).any():
        extra["anomaly_max"] = _where(v, anom[None] + 0, ["period"], lats, lons, "max")
        extra["anomaly_min"] = _where(v, anom[None] + 0, ["period"], lats, lons, "min")
        for k in ("anomaly_max", "anomaly_min"):          # anomalies are differences: no offset
            if extra[k]:
                a = anom[np.unravel_index((np.nanargmax if k.endswith("max") else np.nanargmin)(anom), anom.shape)]
                extra[k]["value"] = f"{float(a) * sc:+.2f} {lab}"
    return _result(summary, {
        "var": v, "period": [str(s)[:16], str(e)[:16]], "reference_years": [years[0], years[-1]],
        "period_mean": _fmt(v, tmean), "reference_mean": _fmt(v, cmean), "anomaly": an_txt,
        "yearly_reference_means": [{"year": y, "mean": _fmt(v, x)} for y, x in zip(years, ymeans)],
        "rank_from_top": rank, "reference_years_below": below, "n_reference_years": len(years), "estimate": est, "cached_years": cached,
        "error_bound": data.bound(v, profile),
        "mean_note": None if point else "box means are area-weighted (cos latitude)",
        "bound_note": "the bound applies to each value; means of many values are far closer to ERA5's",
        **extra}, m, imgs, files, cache_hit=bool(cached), prov=seen)


@render.locked
def _year_bars(v, ydisp, years, tmean, s, e, lab, profile):
    plt = render._plt()
    _, conv, _ = data.display(v)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.bar([str(y) for y in years], ydisp, color="0.6", label="reference years")
    ax.axhline(float(np.mean(ydisp)), color="k", lw=1, ls="--", label="reference mean")
    ax.axhline(float(conv(tmean)), color="C3", lw=2, label=f"{s:%Y}")
    lo, hi = min(np.min(ydisp), conv(tmean)), max(np.max(ydisp), conv(tmean))
    ax.set_ylim(lo - 0.15 * (hi - lo + 0.1), hi + 0.15 * (hi - lo + 0.1))
    ax.set_ylabel(f"{data.long_name(v)} ({lab})")
    ax.set_title(f"Mean {s:%d %b}..{e:%d %b}: {s:%Y} vs each reference year", fontsize=11)
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.legend(fontsize=8)
    fig.text(0.01, 0.005, f"{render.note(v, profile)}. {render.CREDIT}", fontsize=6.5, color="0.3")
    return render.png(fig)


TOOLS = (list_coverage, timeseries, region_series, field_map, animate, storm_track,
        climatology, anomaly)


def cancellable(fn):
    """The tool as an async function for MCP: the work runs in a worker thread; if the
    request is cancelled (or times out on the client), the call is abandoned at once and
    its cancel event set, so the thread stops at the next month it reads and releases the
    server lock."""
    @functools.wraps(fn)
    async def run(**kw):
        import anyio
        ev = threading.Event()

        def work():
            from mcp.server.mcpserver.exceptions import ToolError
            _CANCEL.set(ev)
            try:
                return fn(**kw)
            except (ValueError, TimeoutError, data.Cancelled) as exc:
                # The model has to read this (what is not published, how to narrow a
                # request). Any other exception stays a crash: its text is not sent on.
                raise ToolError(str(exc)) from exc
        try:
            return await anyio.to_thread.run_sync(work, abandon_on_cancel=True)
        except anyio.get_cancelled_exc_class():
            ev.set()
            raise
    return run


def build():
    from mcp.server.mcpserver import MCPServer
    from mcp_types import ToolAnnotations
    srv = MCPServer(
        "neve-mcp",
        title=SERVER_TITLE,
        version=data._neve_version(),
        description=SERVER_DESCRIPTION,
        instructions=INSTRUCTIONS,
        website_url=WEBSITE_URL,
    )
    annotations = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    )
    for fn in TOOLS:
        srv.add_tool(cancellable(fn), structured_output=False, annotations=annotations)
    return srv


def main(argv=None):
    import argparse
    import logging
    import sys

    args = sys.argv[1:] if argv is None else argv
    if args:
        parser = argparse.ArgumentParser(
            prog="neve-mcp",
            description=SERVER_DESCRIPTION,
        )
        parser.add_argument("-V", "--version", action="version", version=f"neve-mcp {data._neve_version()}")
        parser.parse_args(args)
        return
    warnings.filterwarnings("ignore", message="Mean of empty slice")       # land in SST, etc.
    warnings.filterwarnings("ignore", message="All-NaN slice")
    logging.basicConfig(level=logging.WARNING)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    meter.install()
    build().run("stdio")


if __name__ == "__main__":
    main()
