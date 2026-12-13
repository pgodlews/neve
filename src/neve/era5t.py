"""Final ERA5 and provisional ERA5T upstream: what ARCO-ERA5 holds, read cheaply.

ARCO-ERA5's root attributes say how far each product reaches:
    valid_time_stop         last day of final ERA5 (e.g. "2026-08-31")
    valid_time_stop_era5t   last day of provisional ERA5T (e.g. "2026-12-05")
    last_updated            when the store last changed (moves daily)
Reading them is one small request (the store's .zattrs, about 200 bytes). ECMWF
releases ERA5T about 5 days behind real time; final ERA5 replaces it about 2-3 months
later, normally with identical values.

A month is final when its last day is on or before valid_time_stop. Every later month
that ERA5T has reached is provisional: it is published under era5t/ (products.PROVISIONAL)
with the days released so far, from the 1st.
"""
import calendar, datetime as dt, json
from typing import NamedTuple

from .build import STORE


class Upstream(NamedTuple):
    final_until: str            # "YYYY-MM-DD": last day of final ERA5
    era5t_until: str            # "YYYY-MM-DD": last day of ERA5T
    last_updated: str = ""


def _day(s):
    """'2026-08-31' or '2026-08-31T23:00:00' -> '2026-08-31'."""
    return dt.date.fromisoformat(str(s)[:10]).isoformat()


def from_attrs(attrs):
    """Upstream from a store's attribute dict (missing ERA5T: none beyond final)."""
    final = _day(attrs.get("valid_time_stop") or "1900-01-01")
    t5 = _day(attrs.get("valid_time_stop_era5t") or final)
    return Upstream(final, max(final, t5), str(attrs.get("last_updated") or ""))


def read_attrs(store=STORE):
    """Upstream of the ARCO-ERA5 store: its root attributes (.zattrs, or zarr.json for a
    zarr v3 store), anonymous, one small request."""
    import fsspec
    opts = dict(token="anon") if store.startswith(("gs://", "gcs://")) else {}
    fs, root = fsspec.core.url_to_fs(store, **opts)
    root = root.rstrip("/")
    try:
        attrs = json.loads(fs.cat_file(f"{root}/.zattrs"))
    except FileNotFoundError:
        attrs = json.loads(fs.cat_file(f"{root}/zarr.json")).get("attributes", {})
    return from_attrs(attrs)


def from_source(src):
    """Upstream as an opened build.Source (or a stand-in) sees it."""
    return Upstream(_day(str(src.final_until)), _day(str(src.t5_until)), "")


def complete_until(up, src, start, log=print):
    """Upstream with era5t_until moved back to the end of the unbroken run of days that
    hold values. ARCO-ERA5 has listed ERA5T days that were still empty (2026-12-06, all
    variables NaN, while valid_time_stop_era5t said 2026-12-07), so every day from `start`
    ("YYYY-MM-DD", normally the day after the last one published) to era5t_until is
    probed with src.has_day (a few hours of one variable). A source without has_day is
    trusted as is. Returns (upstream, first empty day or None)."""
    has_day = getattr(src, "has_day", None)
    if has_day is None:
        return up, None
    d = dt.date.fromisoformat(max(start, (dt.date.fromisoformat(up.final_until) + dt.timedelta(days=1)).isoformat()))
    end = dt.date.fromisoformat(up.era5t_until)
    while d <= end:
        if not has_day(d.isoformat()):
            last = (d - dt.timedelta(days=1)).isoformat()
            return up._replace(era5t_until=max(last, up.final_until)), d.isoformat()
        d += dt.timedelta(days=1)
    return up, None


def month_end(month):
    y, m = map(int, month[:7].split("-"))
    return f"{month[:7]}-{calendar.monthrange(y, m)[1]:02d}"


def is_final(month, up):
    """Every day of month "YYYY-MM" is final ERA5 upstream."""
    return month_end(month) <= up.final_until


def days_held(month, up):
    """Days of the month, from the 1st, that upstream holds (final or ERA5T)."""
    return sum(1 for d in range(1, int(month_end(month)[8:]) + 1) if f"{month[:7]}-{d:02d}" <= up.era5t_until)


def day_products(month, n, up):
    """"era5" or "era5t" for each of the first n days of the month."""
    return ["era5" if f"{month[:7]}-{d:02d}" <= up.final_until else "era5t" for d in range(1, n + 1)]


def next_month(month):
    y, m = map(int, month[:7].split("-"))
    return f"{y + (m == 12):04d}-{m % 12 + 1:02d}"


def provisional_months(up):
    """[(month, days held)] of every month that is not final but has ERA5T days, oldest
    first: the months published under era5t/."""
    out = []
    m = (dt.date.fromisoformat(up.final_until) + dt.timedelta(days=1)).isoformat()[:7]
    while f"{m}-01" <= up.era5t_until:
        out.append((m, days_held(m, up)))
        m = next_month(m)
    return out
