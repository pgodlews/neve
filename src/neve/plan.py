"""Planner: which products each month still needs.

    wanted (profiles or an explicit product list)
  - published (the Hugging Face dataset, or a local/remote directory with its layout;
               from a directory, only packs whose header holds the whole month)
  - queued (units already in a dispatcher's state DB: for a done unit, the packs its
            manifest lists with every day of the month; for a pending, leased or held
            unit, what its config asks for; failed and conflict units count for nothing)
  = missing, per month

`python -m neve.dispatch plan` prints the result and (without --dry-run) queues one
unit per month, "YYYY-MM.<suffix>", whose config has the same schema as every unit
before it ({"tiers": {var: [tiers]}, "vars": [...]}), so workers on older code run
it; the extra keys ("profiles", "format", "products") are ignored by them.
"""
import json, re, struct

from .products import FORMAT, Product, parse, path, tiers_by_var, from_config, covered, month_dates, is_provisional

HF_REPO = "pgodlews/neve-era5"


def months(a, b):
    y, m = map(int, a.split("-")); y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield f"{y:04d}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _tops(want):
    """Top-level folders that can hold the wanted products (tier2, e5cm-5/tier2, ...)."""
    return sorted({path(p, "2000-01").rsplit("/", 3)[0] for p in want})


def list_hf(repo, tops, revision=None):
    """Paths under the given top-level folders of a Hugging Face dataset (tree API)."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    api, out = HfApi(), []
    for top in tops:
        try:
            out += [e.path for e in api.list_repo_tree(repo, path_in_repo=top, recursive=True,
                                                       repo_type="dataset", revision=revision)]
        except EntryNotFoundError:
            pass                                    # nothing published under it yet
    return out


def list_dir(root, tops):
    """Paths (relative to root) under the given folders of a local path or fsspec URL."""
    import fsspec
    fs, base = fsspec.core.url_to_fs(str(root))
    base = base.rstrip("/")
    out = []
    for top in tops:
        d = f"{base}/{top}"
        if fs.exists(d):
            out += [p[len(base) + 1:] if p.startswith(base + "/") else p for p in fs.find(d)]
    return out


def pack_dates(f):
    """The dates in a month pack's header (f: a binary file object at its start)."""
    head = f.read(1 << 16)               # one request holds preamble and header
    if len(head) < 42 or head[:4] != b"E5CM":
        raise ValueError("not a month pack")
    n = struct.unpack("<I", head[6:10])[0]
    hb = head[42:42 + n]
    if len(hb) < n:
        hb += f.read(n - len(hb))
    return list(json.loads(hb).get("dates") or [])


def full_month(rel, opener):
    """True if the pack at rel (opener(rel) -> binary file) holds every day of its month."""
    r = parse(rel)
    try:
        with opener(rel) as f:
            return r is not None and pack_dates(f) == month_dates(r[1])
    except (OSError, ValueError):
        return False


def published(paths, month_set=None, is_full=None):
    """{month: {Product}} from a file listing (other files are ignored). is_full(rel):
    optional check that a listed pack holds the whole month (a short build does not
    count)."""
    out = {}
    for rel in paths:
        r = parse(rel)
        if r and (month_set is None or r[1] in month_set) and (is_full is None or is_full(rel)):
            out.setdefault(r[1], set()).add(r[0])
    return out


def published_from(source, want, month_set=None, check_days=None):
    """source: "hf", "hf:<owner>/<repo>[@revision]", or a directory / fsspec URL.
    check_days: read every pack's header and count only whole months (default: on
    for a directory or URL; off for Hugging Face, where only the dispatcher, which
    refuses partial months, publishes)."""
    is_hf = source == "hf" or source.startswith("hf:")
    if is_hf:
        repo, _, rev = (source[3:] or HF_REPO).partition("@")
        paths = list_hf(repo, _tops(want), rev or None)
        root = f"hf://datasets/{repo}" + (f"@{rev}" if rev else "")
    else:
        paths = list_dir(source, _tops(want))
        root = str(source)
    if check_days is None:
        check_days = not is_hf
    is_full = None
    if check_days:
        import fsspec
        fs, base = fsspec.core.url_to_fs(root)
        base = base.rstrip("/")
        is_full = lambda rel: full_month(rel, lambda r: fs.open(f"{base}/{r}", "rb", cache_type="none"))
    return published(paths, month_set, is_full)


def queued(conn, month_set=None, main_config=None):
    """{month: {Product}} covered by units already in a dispatcher state DB: a done unit
    by the whole-month packs its (primary copy's) manifest lists; a pending, leased or
    held unit by what its config asks for. Failed and conflict units cover nothing:
    they will not run again and were never uploaded."""
    if main_config is None:
        row = conn.execute("select v from meta where k='config'").fetchone()
        main_config = json.loads(row[0]) if row else None
    out = {}
    has_cfg = "config" in [r[1] for r in conn.execute("pragma table_info(units)")]
    rows = conn.execute(f"""select u.unit, u.state, {'u.config' if has_cfg else 'null'},
                              (select r.manifest from results r where r.unit = u.unit
                               order by r.primary_copy desc limit 1)
                            from units u""")
    for unit, state, cfg, manifest in rows:
        if state in ("failed", "conflict") or is_provisional(unit):
            continue            # a provisional unit builds era5t/ copies, never final products
        month = unit.split(".")[0]
        if month_set is not None and month not in month_set:
            continue
        if state == "done" and manifest:
            if built := covered(json.loads(manifest)):
                out.setdefault(month, set()).update(built)
            continue
        c = json.loads(cfg) if cfg else main_config
        if c:
            out.setdefault(month, set()).update(from_config(c))
    return out


def attention(conn, month_set=None, want=None):
    """Units an operator should know about when planning: {"held": [units whose
    products count as queued but wait for `dispatch release`], "conflict": [units
    whose two copies differed]} (only those touching the wanted products, if given)."""
    row = conn.execute("select v from meta where k='config'").fetchone()
    main_config = json.loads(row[0]) if row else None
    has_cfg = "config" in [r[1] for r in conn.execute("pragma table_info(units)")]
    out = {"held": [], "conflict": []}
    for unit, state, cfg in conn.execute(f"select unit, state, {'config' if has_cfg else 'null'} from units "
                                         "where state in ('held', 'conflict') order by unit"):
        if (month_set is not None and unit.split(".")[0] not in month_set) or is_provisional(unit):
            continue
        c = json.loads(cfg) if cfg else main_config
        if want is None or (c and from_config(c) & set(want)):
            out[state].append(unit)
    return out


def missing(month_list, want, have=None, busy=None):
    """{month: sorted [Product]} still to build: wanted, not published, not queued.
    Months with nothing missing are left out."""
    have, busy = have or {}, busy or {}
    out = {}
    for m in month_list:
        need = set(want) - have.get(m, set()) - busy.get(m, set())
        if need:
            out[m] = sorted(need)
    return out


def unit_config(products, profiles=None):
    """Dispatcher unit config for these products (one format), runnable by older workers:
    "tiers" {var: [tiers]} and "vars" are all they read."""
    from .build import ARCO
    fmts = {p.fmt for p in products}
    if len(fmts) != 1:
        raise ValueError(f"one format per unit, got {sorted(fmts)}")
    tiers = tiers_by_var(products)
    vars_ = [v for v in ARCO if v in tiers]
    return dict(tiers={v: tiers[v] for v in vars_}, profiles=profiles, vars=vars_,
                format=fmts.pop(), products=[[p.var, p.tier] for p in sorted(products)])


def describe(products):
    """'t2m:0 tp:2,4 ...' (grouped by variable, in ARCO order)."""
    from .build import ARCO
    t = tiers_by_var(products)
    fmts = {p.fmt for p in products}
    s = " ".join(f"{v}:{','.join(map(str, t[v]))}" for v in sorted(t, key=lambda v: list(ARCO).index(v)))
    return s if fmts == {FORMAT} else f"[{','.join(sorted(fmts))}] {s}"


UNIT_SUFFIX = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
