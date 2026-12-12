"""Products: what the dataset is made of, and where each one lives.

A product is one (variable, tier, format version). For every month it is one month
pack, at the path given by `path` (the only place that knows the layout):

    tier<k>/<var>/<YYYY>/<YYYY-MM>.e5c                 format e5cm-4 (the first one)
    <format>/tier<k>/<var>/<YYYY>/<YYYY-MM>.e5c        any later format version

Profiles (tiers.PROFILES) map to products: a profile is one tier per variable, and
profiles that pick the same tier for a variable share that product's files. Adding a
tier, a profile or a format version therefore only adds products; the planner
(neve.plan) builds the ones that are missing.

Provisional data (ERA5T, the preliminary ERA5 that ECMWF releases about 5 days behind
real time) lives under `era5t/` with the same layout:

    era5t/tier<k>/<var>/<YYYY>/<YYYY-MM>.e5c
    era5t/manifests/<YYYY>/<YYYY-MM>.json

Only there may a pack hold part of a month (the days released so far, from the 1st).
A provisional unit is named "YYYY-MM.era5t" (or "YYYY-MM.era5t-<tag>"); its files map
to era5t/ paths. When final ERA5 covers the month, neve.refresh builds it at the
final paths and removes the month's era5t/ files in the same commit.
"""
import calendar, re
from typing import NamedTuple

# The pack format the builder writes now. A new value here (with the code that writes
# it) is a new format version: its products get new paths and the planner queues them.
FORMAT = "e5cm-4"
# The first format: what a unit config or manifest without a "format" key means.
FIRST_FORMAT = "e5cm-4"
# Formats published at the original, unprefixed paths. Only the first one.
UNPREFIXED = frozenset({FIRST_FORMAT})


# Top-level folder of provisional (ERA5T) data, and the unit suffix that builds into it.
PROVISIONAL = "era5t"
_PROV_UNIT = re.compile(r"^\d{4}-\d{2}\.era5t(-[a-z0-9_-]{1,25})?$")


def is_provisional(unit):
    """True for a provisional unit name: "YYYY-MM.era5t" or "YYYY-MM.era5t-<tag>"."""
    return bool(_PROV_UNIT.match(str(unit)))


class Product(NamedTuple):
    var: str
    tier: int
    fmt: str = FORMAT


def path(p, month, provisional=None):
    """Path (relative to the dataset root) of product p's pack for month "YYYY-MM" (or
    a unit "YYYY-MM.<suffix>"). provisional: the era5t/ copy; None: as the unit name
    says (a provisional unit, is_provisional, maps to era5t/)."""
    if provisional is None:
        provisional = is_provisional(month)
    month = month.split(".")[0]
    pre = "" if p.fmt in UNPREFIXED else f"{p.fmt}/"
    return (f"{PROVISIONAL}/" if provisional else "") + f"{pre}tier{int(p.tier)}/{p.var}/{month[:4]}/{month}.e5c"


def manifest_path(unit):
    """Path of a unit's manifest: manifests/YYYY/<unit>.json; a provisional unit's is
    era5t/manifests/YYYY/YYYY-MM.json (one per provisional month, whatever its tag)."""
    if is_provisional(unit):
        return f"{PROVISIONAL}/manifests/{unit[:4]}/{unit[:7]}.json"
    return f"manifests/{unit[:4]}/{unit}.json"


_PATH = re.compile(r"^(?:(?P<fmt>e5cm-\d+)/)?tier(?P<tier>\d+)/(?P<var>[a-z0-9]+)/(?P<y>\d{4})/(?P<m>\d{4}-\d{2})\.e5c$")


def parse(rel):
    """Inverse of path for final packs: (Product, month) for a pack path, None for
    anything else (provisional era5t/ packs included: see parse_any)."""
    m = _PATH.match(rel.strip("/"))
    if not m or m["m"][:4] != m["y"]:
        return None
    fmt = m["fmt"] or FIRST_FORMAT
    if m["fmt"] and fmt in UNPREFIXED:
        return None                      # e5cm-4 lives only at the unprefixed path
    return Product(m["var"], int(m["tier"]), fmt), m["m"]


def parse_any(rel):
    """(Product, month, provisional) for a final or era5t/ pack path, else None."""
    rel = rel.strip("/")
    prov = rel.startswith(f"{PROVISIONAL}/")
    r = parse(rel[len(PROVISIONAL) + 1:] if prov else rel)
    return (r[0], r[1], prov) if r else None


def for_profiles(names, vars_=None, fmt=FORMAT):
    """Products needed to serve every named profile (optionally only some variables)."""
    from .tiers import PROFILES
    out = set()
    for n in names:
        if n not in PROFILES:
            raise ValueError(f"unknown profile {n!r} (known: {', '.join(PROFILES)})")
        out |= {Product(v, t, fmt) for v, t in PROFILES[n].items() if not vars_ or v in vars_}
    return out


def from_spec(spec, fmt=FORMAT):
    """'t2m:0,tp:2:4,sst:2' -> products (var:tier[:tier...], comma separated)."""
    from .tiers import TIERS
    out = set()
    for item in filter(None, (s.strip() for s in spec.split(","))):
        v, *ts = item.split(":")
        if v not in TIERS or not ts:
            raise ValueError(f"bad product {item!r}: want var:tier[:tier...] with a known variable")
        for t in ts:
            if not 0 <= int(t) < len(TIERS[v]):
                raise ValueError(f"{v}: no tier {t}")
            out.add(Product(v, int(t), fmt))
    return out


def tiers_by_var(products):
    """{var: [tiers]} (sorted), the form unit configs and build_month take."""
    out = {}
    for p in products:
        out.setdefault(p.var, set()).add(int(p.tier))
    return {v: sorted(ts) for v, ts in out.items()}


def config_format(cfg):
    """The pack format a dispatcher unit config asks for. A config without "format"
    predates the field: the first format."""
    return cfg.get("format") or FIRST_FORMAT


def from_config(cfg):
    """Products a dispatcher unit config asks for ({"tiers": [..] | {var: [..]}, "vars": ..,
    optional "format"}). A config without "format" predates the field: e5cm-4."""
    tiers = cfg.get("tiers", [2])
    if cfg.get("vars"):
        vars_ = cfg["vars"]
    elif isinstance(tiers, dict):
        vars_ = list(tiers)
    else:
        from .build import ARCO
        vars_ = list(ARCO)
    fmt = config_format(cfg)
    return {Product(v, int(t), fmt) for v in vars_
            for t in (tiers.get(v, []) if isinstance(tiers, dict) else tiers)}


def month_dates(month):
    """Every date of month "YYYY-MM" (or a unit "YYYY-MM.<suffix>"), ISO strings."""
    y, m = map(int, month.split(".")[0].split("-"))
    return [f"{y:04d}-{m:02d}-{d:02d}" for d in range(1, calendar.monthrange(y, m)[1] + 1)]


def first_days(month, n):
    """The first n dates of month "YYYY-MM" (what a provisional pack holds)."""
    d = month_dates(month)
    if not 1 <= n <= len(d):
        raise ValueError(f"{month}: {n} days asked for, the month has {len(d)}")
    return d[:n]


def covered(manifest):
    """{Product: path} of the final packs a build manifest lists that hold every day of
    the unit's month (per its "days" rows). A short build (fewer days) covers nothing,
    and neither does a provisional (era5t/) one."""
    month = str(manifest.get("unit", "")).split(".")[0]
    try:
        want = set(month_dates(month))
    except ValueError:
        return {}
    days = {}
    for r in manifest.get("days") or ():
        if isinstance(r, dict):
            days.setdefault((r.get("var"), r.get("tier")), set()).add(r.get("date"))
    out = {}
    for f in manifest.get("files") or ():
        r = parse(f.get("path", "")) if isinstance(f, dict) and isinstance(f.get("path"), str) else None
        if r and r[1] == month and days.get((r[0].var, r[0].tier), set()) >= want:
            out[r[0]] = f["path"]
    return out


def provisional_covered(manifest):
    """{Product: era5t/ path} of the packs a provisional unit's manifest lists, if they
    all hold the same first N days of the month (N >= 1) per its "days" rows; else {}."""
    unit = str(manifest.get("unit", ""))
    if not is_provisional(unit):
        return {}
    month = unit[:7]
    days = {}
    for r in manifest.get("days") or ():
        if isinstance(r, dict):
            days.setdefault((r.get("var"), r.get("tier")), set()).add(r.get("date"))
    out, n = {}, None
    for f in manifest.get("files") or ():
        r = parse_any(f.get("path", "")) if isinstance(f, dict) and isinstance(f.get("path"), str) else None
        if not r or not r[2] or r[1] != month:
            return {}
        got = days.get((r[0].var, r[0].tier), set())
        try:
            if got != set(first_days(month, len(got))) or (n is not None and len(got) != n):
                return {}
        except ValueError:
            return {}
        n = len(got)
        out[r[0]] = f["path"]
    return out
